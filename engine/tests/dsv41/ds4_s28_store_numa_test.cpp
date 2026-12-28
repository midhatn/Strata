// Wave S28 pure-CPU unit tests:
//   1. Strict per-stage NUMA-local ExpertStore (chunk MPOL_BIND callback, local slot placement, local-first eviction, fallback)
//   2. KvHostCache::find_by_rid() for background PREFETCH <rid>
//   3. hybrid_allocate_spipe() scaled to DS4_MSCR_MAX_T=64 / row_budget=64 across 25 concurrent agents (98-agent swarm micro-batch!)
#include "ds4_store.hpp"
#include "ds4_kv_host_pool.hpp"
#include "ds4_sched_s20.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

static void test_expert_store_dual_numa() {
    using strata::ds4::ExpertStore;
    // 4 layers: layers 0,1 on NUMA 0; layers 2,3 on NUMA 1.
    std::vector<ExpertStore::LayerGeo> geo(4);
    for (int l = 0; l < 4; ++l) {
        geo[(size_t) l].n_exp = 16;
        geo[(size_t) l].blob = 64 * 1024;   // 64 KiB synthetic blob
        geo[(size_t) l].tr[0] = 0;
        geo[(size_t) l].tr[1] = 16384;
        geo[(size_t) l].tr[2] = 32768;
    }

    std::map<int, int> bind_calls;
    ExpertStore::Cfg cfg;
    cfg.threads = 1;
    // With default kChunk=64 and ~81 KiB slot_bytes -> 192 slots (~3 chunks = 15.6 MiB)
    cfg.budget_bytes = 256ULL * 100 * 1024;
    cfg.floor_bytes = 0;
    cfg.policy = ExpertStore::kLru;
    cfg.layer_numa = {0, 0, 1, 1};
    cfg.bind_chunk = [&](void* /*p*/, size_t /*bytes*/, int nd) -> bool {
        bind_calls[nd]++;
        return true;
    };

    ExpertStore store;
    std::vector<strata::ds4::os::fd_t> no_fds;
    CHECK(store.init(cfg, geo, no_fds, no_fds), "ExpertStore::init with dual NUMA should succeed");
    CHECK(store.numa_enabled(), "numa_enabled() must be true with 2 distinct NUMA nodes");
    CHECK(store.chunk_count() == 1 && store.chunk_numa(0) == 0, "initial chunk bound to layer 0 NUMA node 0");

    // Put experts for layer 0 (NUMA 0) and layer 2 (NUMA 1): layer 2 MUST grow a dedicated NUMA-1 chunk!
    uint8_t* p0 = store.put_begin(0, 0);
    CHECK(p0 != nullptr, "put_begin(0, 0) succeeded");
    store.put_done(0, 0, true);
    int s0 = store.find(0, 0);
    CHECK(s0 >= 0 && store.slot_numa(s0) == 0, "layer 0 expert placed on NUMA 0 chunk");

    uint8_t* p2 = store.put_begin(2, 0);
    CHECK(p2 != nullptr, "put_begin(2, 0) succeeded");
    store.put_done(2, 0, true);
    int s2 = store.find(2, 0);
    CHECK(s2 >= 0 && store.slot_numa(s2) == 1, "layer 2 expert placed strictly on NUMA 1 chunk");
    CHECK(store.chunk_count() == 2, "second chunk grown specifically for NUMA 1");
    CHECK(bind_calls[0] == 1 && bind_calls[1] == 1, "bind_chunk called once for NUMA 0 and once for NUMA 1");

    // Put 10 more experts across layers 1 (NUMA 0) and 3 (NUMA 1): verify 100% socket-local placement!
    for (int e = 1; e <= 10; ++e) {
        uint8_t* a = store.put_begin(1, e);
        CHECK(a != nullptr, "put_begin(1, e)");
        store.put_done(1, e, true);
        int sa = store.find(1, e);
        CHECK(sa >= 0 && store.slot_numa(sa) == 0, "layer 1 stays strictly on NUMA 0");

        uint8_t* b = store.put_begin(3, e);
        CHECK(b != nullptr, "put_begin(3, e)");
        store.put_done(3, e, true);
        int sb = store.find(3, e);
        CHECK(sb >= 0 && store.slot_numa(sb) == 1, "layer 3 stays strictly on NUMA 1");
    }
    CHECK(store.stats().numa_local_fills.load() == 22, "all 22 fills should be 100% NUMA-local");
    CHECK(store.stats().numa_remote_fills.load() == 0, "zero remote-NUMA fills");
}

static void test_kv_host_find_by_rid() {
    using strata::ds4::KvHostCache;
    using strata::ds4::PinnedHugeBuf;
    KvHostCache cache;
    cache.configure(64ULL << 20, nullptr, nullptr);
    std::vector<int32_t> t1 = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<int32_t> t2 = {1, 2, 3, 4, 9, 10, 11, 12};
    std::vector<strata::ds4::SlotPic> pics;
    std::vector<int64_t> cks;

    PinnedHugeBuf b1, b2;
    CHECK(cache.acquire_buf(1024, b1) && b1.ptr != nullptr, "acquire_buf b1 succeeded");
    cache.commit(t1, pics, cks, std::move(b1), 1024, /*closed=*/false, /*last_rid=*/42);
    CHECK(cache.acquire_buf(1024, b2) && b2.ptr != nullptr, "acquire_buf b2 succeeded");
    cache.commit(t2, pics, cks, std::move(b2), 1024, /*closed=*/false, /*last_rid=*/99);

    const int i42 = cache.find_by_rid(42);
    const int i99 = cache.find_by_rid(99);
    const int i0 = cache.find_by_rid(777);
    CHECK(i42 >= 0 && cache.entry((size_t) i42).last_rid == 42, "find_by_rid(42) finds exact entry");
    CHECK(i99 >= 0 && cache.entry((size_t) i99).last_rid == 99, "find_by_rid(99) finds exact entry");
    CHECK(i0 == -1, "find_by_rid(missing) returns -1");
}

static void test_spipe_mscr_max_t_64_at_98_agents() {
    using namespace strata::ds4::s20;
    // Simulate 1 pipeline micro-batch of a 98-agent swarm: nn = 25 agents in one stage!
    PipeSpecHybridCfg cfg;
    cfg.enabled = true;
    cfg.max_slots = 128;
    cfg.row_budget = 64;     // DS4_PIPE_SPEC_HYBRID_BUDGET=64
    cfg.dspark_cap = 8;
    cfg.k_lo = 2;
    cfg.rest_k = 6;

    std::vector<HybridSlotInput> in(25);
    for (int i = 0; i < 25; ++i) {
        in[(size_t) i].want_spec = true;
        in[(size_t) i].raw_room = 64;
        in[(size_t) i].spec_ema = 0.85f;
        in[(size_t) i].has_probed = true;
        if (i < 4) in[(size_t) i].rest_draft_len = 6;   // 4 agents hit 0-GPU-cost REST
    }
    // With ma_max_t=64 (Wave S28), 64 - 25 = 39 spare verify rows (vs only 7 at max_t=32)!
    const auto r64 = hybrid_allocate_spipe(in, /*row_budget=*/64, /*multi_attn_max_t=*/64, /*draft_block=*/8, /*spec_depth=*/8, cfg);
    const auto r32 = hybrid_allocate_spipe(in, /*row_budget=*/32, /*multi_attn_max_t=*/32, /*draft_block=*/8, /*spec_depth=*/8, cfg);
    CHECK(r64.eff_budget == 64, "eff_budget must unlock full 64 with DS4_MSCR_MAX_T=64");
    CHECK(r64.total_rows <= 64, "total_rows must stay <= 64");
    CHECK(r64.total_rows > r32.total_rows + 20, "max_t=64 unlocks >20 extra verify rows per 25-agent micro-batch vs max_t=32");
    CHECK(r64.n_dspark >= 4 && r64.n_rest == 4, "both REST and selective DSpark active at 98-agent scale");
}

int main() {
    test_expert_store_dual_numa();
    test_kv_host_find_by_rid();
    test_spipe_mscr_max_t_64_at_98_agents();
    if (g_fail == 0) {
        std::printf("ds4_s28_store_numa_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
