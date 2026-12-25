// Wave S18-H pure-CPU policy & invariant unit tests for ds4_sync_s17.cuh (zero GPU required).
#define STRATA_DS4_SYNC_S17_HOST_ONLY 1
#include "ds4_sync_s17.cuh"

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond, msg)                                                                                   \
    do {                                                                                                   \
        if (!(cond)) {                                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

static strata::ds4::sync_s17::FusedDsparkMultiGateInput make_valid_multi_gate() {
    strata::ds4::sync_s17::FusedDsparkMultiGateInput in{};
    in.colocated_head = true;
    in.mk_split = true;
    in.has_erows = true;
    in.mtp_graph_on = true;
    in.head_graph_on = true;
    in.fused_graph_on = true;
    in.any_failed = false;
    in.has_dump_or_prof = false;
    in.dp_async = true;
    in.multi_attn = true;
    in.has_head_bufs = true;
    in.has_workers = true;
    in.all_layers_ok = true;
    in.all_devs_ready = true;
    in.n_mtp = 3;
    in.max_mtp_layers = 4;
    in.dnm = 2;
    in.n = 4;
    in.max_multi_seqs = 8;
    in.nr = 20;
    in.win_cap = 64;
    in.win_len = 128;
    in.min_seq_pos = 128;
    return in;
}

static void test_fused_dspark_multi_gate() {
    using namespace strata::ds4::sync_s17;
    const auto base = make_valid_multi_gate();
    CHECK(fused_dspark_multi_eligible(base), "baseline valid multi gate must pass");

    // Regression: par4_spec1 pos=64 < g.win=128 MUST be rejected so attn_multi never bakes stale ar.nwin!
    {
        auto t = base; t.min_seq_pos = 64;
        CHECK(!fused_dspark_multi_eligible(t), "pos=64 < win=128 must be rejected");
        t.min_seq_pos = 127;
        CHECK(!fused_dspark_multi_eligible(t), "pos=127 < win=128 must be rejected");
        t.min_seq_pos = 128;
        CHECK(fused_dspark_multi_eligible(t), "pos=128 == win=128 must pass");
        t.min_seq_pos = 4096;
        CHECK(fused_dspark_multi_eligible(t), "pos=4096 > win=128 must pass");
    }

    // Verify every individual boolean / numeric guard.
    { auto t = base; t.colocated_head = false; CHECK(!fused_dspark_multi_eligible(t), "!colocated_head"); }
    { auto t = base; t.mk_split = false; CHECK(!fused_dspark_multi_eligible(t), "!mk_split"); }
    { auto t = base; t.has_erows = false; CHECK(!fused_dspark_multi_eligible(t), "!has_erows"); }
    { auto t = base; t.mtp_graph_on = false; CHECK(!fused_dspark_multi_eligible(t), "!mtp_graph_on"); }
    { auto t = base; t.head_graph_on = false; CHECK(!fused_dspark_multi_eligible(t), "!head_graph_on"); }
    { auto t = base; t.fused_graph_on = false; CHECK(!fused_dspark_multi_eligible(t), "!fused_graph_on"); }
    { auto t = base; t.any_failed = true; CHECK(!fused_dspark_multi_eligible(t), "any_failed"); }
    { auto t = base; t.has_dump_or_prof = true; CHECK(!fused_dspark_multi_eligible(t), "has_dump_or_prof"); }
    { auto t = base; t.dp_async = false; CHECK(!fused_dspark_multi_eligible(t), "!dp_async"); }
    { auto t = base; t.multi_attn = false; CHECK(!fused_dspark_multi_eligible(t), "!multi_attn"); }
    { auto t = base; t.has_head_bufs = false; CHECK(!fused_dspark_multi_eligible(t), "!has_head_bufs"); }
    { auto t = base; t.all_layers_ok = false; CHECK(!fused_dspark_multi_eligible(t), "!all_layers_ok"); }
    { auto t = base; t.all_devs_ready = false; CHECK(!fused_dspark_multi_eligible(t), "!all_devs_ready"); }
    { auto t = base; t.has_workers = false; CHECK(!fused_dspark_multi_eligible(t), "dnm=2 && !has_workers"); }
    { auto t = base; t.dnm = 1; t.has_workers = false; CHECK(fused_dspark_multi_eligible(t), "dnm=1 without workers ok"); }
    { auto t = base; t.dnm = 4; CHECK(!fused_dspark_multi_eligible(t), "dnm=4 rejected"); }
    { auto t = base; t.n_mtp = 0; CHECK(!fused_dspark_multi_eligible(t), "n_mtp=0"); }
    { auto t = base; t.n_mtp = 5; CHECK(!fused_dspark_multi_eligible(t), "n_mtp>max"); }
    { auto t = base; t.n = 0; CHECK(!fused_dspark_multi_eligible(t), "n=0"); }
    { auto t = base; t.n = 9; CHECK(!fused_dspark_multi_eligible(t), "n>8"); }
    { auto t = base; t.nr = 65; CHECK(!fused_dspark_multi_eligible(t), "nr>win_cap"); }
    { auto t = base; t.win_len = 0; CHECK(!fused_dspark_multi_eligible(t), "win_len=0"); }
    std::printf("[S18-1] fused_dspark_multi_eligible() 24-case gate & pos>=g.win guard PASS\n");
}

static void test_defaults_and_vmm_guard() {
    using namespace strata::ds4::sync_s17;
    if (std::getenv("DS4_STREAM_MEMOPS") == nullptr) CHECK(!stream_memops_env_enabled(), "DS4_STREAM_MEMOPS default=0");
    if (std::getenv("DS4_PREFILL_PEER_CE") == nullptr) CHECK(!prefill_peer_ce_enabled(), "DS4_PREFILL_PEER_CE default=0");
    if (std::getenv("DS4_PREFILL_PEER_KV") == nullptr) CHECK(!prefill_peer_kv_enabled(), "DS4_PREFILL_PEER_KV default=0");
    if (std::getenv("DS4_PREFILL_CE_KV") == nullptr) CHECK(!prefill_ce_kv_enabled(), "DS4_PREFILL_CE_KV default=0");
    if (std::getenv("DS4_PREFILL_TBO") == nullptr) CHECK(!prefill_tbo_enabled(), "DS4_PREFILL_TBO default=0");
    if (std::getenv("DS4_DSPARK_FUSED_GRAPH") == nullptr) CHECK(dspark_fused_graph_enabled(), "DS4_DSPARK_FUSED_GRAPH default=1");
    CHECK(peer_kv_vmm_safe(false, false), "vmm safe (0,0)");
    CHECK(peer_kv_vmm_safe(false, true),  "vmm safe (0,1)");
    CHECK(peer_kv_vmm_safe(true,  false), "vmm safe (1,0)");
    CHECK(!peer_kv_vmm_safe(true, true),  "vmm unsafe (1,1)");
    std::printf("[S18-2] opt-in defaults + peer_kv_vmm_safe() truth table PASS\n");
}

static void test_slice_math_and_cache() {
    using namespace strata::ds4::sync_s17;
    const int Ts[] = {1, 17, 63, 64, 96, 127, 128, 256, 376, 1024, 2048, 4096};
    for (int T : Ts) {
        const int ha = tbo_half_a(T);
        for (int nsl : {1, 2, 4, 8}) {
            int prev = 0;
            for (int si = 0; si < nsl; ++si) {
                int rb = -1, re = -1;
                xfer_slice_rows(T, nsl, si, rb, re);
                CHECK(rb == prev && re >= rb && re <= T, "slice partition contiguous");
                if (nsl >= 2 && si + 1 == nsl / 2) CHECK(re == ha, "half-slice boundary must match tbo_half_a");
                const int fidx = xfer_slice_flag_idx(si, nsl);
                if (si + 1 == nsl) CHECK(fidx == 0, "final slice must use flag slot 0");
                else CHECK(fidx == si + 1, "intermediate slice must use slot si+1");
                prev = re;
            }
            CHECK(prev == T, "slices must cover [0, T)");
        }
    }
    FusedDsparkGraphCache<int*> cache;
    std::vector<int> vals(6, 0);
    int destroyed = 0;
    auto kill = [&](int* p) { if (p != nullptr) ++destroyed; };
    for (int i = 0; i < 6; ++i) {
        FusedDsparkGraphKey k{};
        k.mode = 1; k.n = i + 1; k.T_run = 5 * (i + 1);
        cache.store(k, &vals[(size_t) i], (unsigned) (i + 10), kill, 3);
    }
    CHECK(cache.size() == 3u && destroyed == 3, "LRU cap=3 must evict 3 oldest entries");
    FusedDsparkGraphKey k_hit{};
    k_hit.mode = 1; k_hit.n = 6; k_hit.T_run = 30;
    unsigned ar = 0;
    CHECK(cache.lookup(k_hit, &ar) == &vals[5] && ar == 15u, "LRU hit + ar_count round-trip");
    cache.clear(kill);
    CHECK(cache.size() == 0u && destroyed == 6, "cache clear must destroy all remaining entries");
    std::printf("[S18-3] slice partition invariants + FusedDsparkGraphCache LRU PASS\n");
}

int main() {
    test_fused_dspark_multi_gate();
    test_defaults_and_vmm_guard();
    test_slice_math_and_cache();
    std::printf("ALL ds4_s18_sync_policy_test CHECKS PASSED!\n");
    return 0;
}
