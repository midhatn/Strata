// Host-only unit tests for Wave S15B Pinned 2 MiB-Hugepage Host-RAM L2 KV Cache Pool.
// Zero CUDA/GPU dependency.
#include "ds4_kv_host_pool.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <vector>

using namespace strata::ds4;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

namespace {

void test_budget_clamp() {
    constexpr uint64_t GiB = 1ULL << 30;
    constexpr uint64_t MiB = 1ULL << 20;

    // 1. Typical 376 GiB host with 189 GiB Engram + 16 GiB avail headroom -> ~161 GiB avail, 12 GiB pinned.
    // Requesting 100 GiB -> full 100 GiB (rounded to 2 MiB).
    const uint64_t b1 = compute_kv_host_budget_bytes(100.0, 161 * GiB, 376 * GiB, 12 * GiB);
    CHECK(b1 == 100 * GiB);
    CHECK((b1 & ((2 * MiB) - 1)) == 0);

    // 2. Requesting 200 GiB when only 161 GiB avail -> clamped to 161 - 16 = 145 GiB.
    const uint64_t b2 = compute_kv_host_budget_bytes(200.0, 161 * GiB, 376 * GiB, 12 * GiB);
    CHECK(b2 == 145 * GiB);

    // 3. Respects 70% driver pinned ceiling when existing_pinned_bytes is high:
    // total=200 GiB -> 70% = 140 GiB; existing_pinned = 110 GiB -> cap = 30 GiB even if 150 GiB avail.
    const uint64_t b3 = compute_kv_host_budget_bytes(80.0, 150 * GiB, 200 * GiB, 110 * GiB);
    CHECK(b3 == 30 * GiB);

    // 4. Low available RAM <= margin -> 0 bytes (safe fail-closed, never triggers OOM).
    CHECK(compute_kv_host_budget_bytes(50.0, 12 * GiB, 376 * GiB, 0) == 0u);
    CHECK(compute_kv_host_budget_bytes(0.0, 161 * GiB, 376 * GiB, 0) == 0u);
    CHECK(compute_kv_host_budget_bytes(-5.0, 161 * GiB, 376 * GiB, 0) == 0u);

    // 5. Fractional GiB rounded DOWN to exact 2 MiB boundary.
    const uint64_t b5 = compute_kv_host_budget_bytes(0.005, 161 * GiB, 376 * GiB, 0);  // ~5.12 MiB -> 4 MiB
    CHECK(b5 == 4 * MiB);

    // 6. Auto-skip dead RAM store policy.
    CHECK(kv_host_should_skip_store(/*explicit_store=*/false, /*uncopied=*/0, /*all_tp2=*/true, /*ec=*/true, 0.0));
    CHECK(!kv_host_should_skip_store(/*explicit_store=*/true, /*uncopied=*/0, /*all_tp2=*/true, /*ec=*/true, 100.0));
    CHECK(!kv_host_should_skip_store(/*explicit_store=*/false, /*uncopied=*/12, /*all_tp2=*/true, /*ec=*/true, 100.0));
    CHECK(!kv_host_should_skip_store(/*explicit_store=*/false, /*uncopied=*/0, /*all_tp2=*/false, /*ec=*/true, 0.0));
    CHECK(kv_host_should_skip_store(/*explicit_store=*/false, /*uncopied=*/0, /*all_tp2=*/false, /*ec=*/true, 100.0));
    CHECK(kv_host_should_skip_store(/*explicit_store=*/false, /*uncopied=*/0, /*all_tp2=*/false, /*ec=*/false, 0.0));

    // 7. GPU SharedKvPrefix vs Host-RAM L2 tie-breaker (par128_27k zero-copy preservation).
    CHECK(kv_host_prefer_gpu_clone(27299, 27299, 0));     // tie: GPU zero-copy MUST win!
    CHECK(kv_host_prefer_gpu_clone(27299, 10000, 0));     // GPU longer: GPU wins
    CHECK(kv_host_prefer_gpu_clone(27299, 0, 0));         // L2 miss: GPU wins
    CHECK(!kv_host_prefer_gpu_clone(10000, 80000, 0));    // L2 strictly longer: L2 wins
    CHECK(!kv_host_prefer_gpu_clone(0, 27299, 0));        // no GPU prefix: L2 wins
    CHECK(!kv_host_prefer_gpu_clone(1000, 1000, 1000));   // not > local_floor: neither
}

void test_multimodal_prefix_cap() {
    std::vector<int32_t> saved(1000, 7);
    std::vector<int32_t> prompt(1200, 7);
    // Saved has two screenshots: [100, 356) and [500, 756) using DSI2 (hash_kind=1).
    const std::vector<SlotPic> sp = {
        {100, 256, 0x1111ULL, 1u, 0u},
        {500, 256, 0x2222ULL, 1u, 0u},
    };

    // 1. Exact lazy DSI2 hit: incoming prompt pics have len==0 (not yet vision-encoded!), matching (start, hash, hash_kind=1).
    const std::vector<SlotPic> pp_dsi2_hit = {
        {100, 0, 0x1111ULL, 1u, 0u},
        {500, 0, 0x2222ULL, 1u, 0u},
        {1050, 0, 0x3333ULL, 1u, 0u},  // new screenshot after saved prefix
    };
    CHECK(multimodal_prefix_cap(saved, sp, prompt, pp_dsi2_hit, 1000) == 1000u);

    // 2. Hash_kind mismatch (DSI1=0 vs DSI2=1) on second image -> clamps cleanly to start=500.
    const std::vector<SlotPic> pp_kind_miss = {
        {100, 0, 0x1111ULL, 1u, 0u},
        {500, 256, 0x2222ULL, 0u, 0u},
    };
    CHECK(multimodal_prefix_cap(saved, sp, prompt, pp_kind_miss, 1000) == 500u);

    // 3. Different screenshot hash at start=100 -> clamps to 100.
    const std::vector<SlotPic> pp_hash_miss = {
        {100, 0, 0x9999ULL, 1u, 0u},
        {500, 0, 0x2222ULL, 1u, 0u},
    };
    CHECK(multimodal_prefix_cap(saved, sp, prompt, pp_hash_miss, 1000) == 100u);

    // 4. Token divergence INSIDE image 2 [500, 756) at token 600 -> must clamp BEFORE image 2 (500), never split!
    std::vector<int32_t> prompt_mid = prompt;
    prompt_mid[600] = 99;
    CHECK(multimodal_prefix_cap(saved, sp, prompt_mid, pp_dsi2_hit, 1000) == 500u);

    // 5. Extra prompt image inside prefix where saved had none -> clamps to prompt image start.
    const std::vector<SlotPic> pp_extra = {
        {100, 0, 0x1111ULL, 1u, 0u},
        {400, 0, 0x4444ULL, 1u, 0u},
        {500, 0, 0x2222ULL, 1u, 0u},
    };
    CHECK(multimodal_prefix_cap(saved, sp, prompt, pp_extra, 1000) == 400u);

    // 6. Plain text (empty pics on both) -> full match up to max_len.
    CHECK(multimodal_prefix_cap(saved, {}, prompt, {}, 900) == 900u);
}

void test_pinned_huge_buf() {
    constexpr size_t MiB = 1ULL << 20;
    CHECK(PinnedHugeBuf::round_huge(0) == 2 * MiB);
    CHECK(PinnedHugeBuf::round_huge(1) == 2 * MiB);
    CHECK(PinnedHugeBuf::round_huge(2 * MiB) == 2 * MiB);
    CHECK(PinnedHugeBuf::round_huge(2 * MiB + 1) == 4 * MiB);
    CHECK(PinnedHugeBuf::round_huge(std::numeric_limits<size_t>::max()) == 0u);

    std::unordered_set<void*> pinned_set;
    auto mock_pin = [&](void* p, size_t n) -> bool {
        CHECK((uintptr_t) p % (2 * MiB) == 0);
        CHECK(n % (2 * MiB) == 0);
        pinned_set.insert(p);
        return true;
    };
    auto mock_unpin = [&](void* p) {
        CHECK(pinned_set.erase(p) == 1);
    };

    PinnedHugeBuf b;
    CHECK(b.allocate(3 * MiB, mock_pin));
    CHECK(b.ptr != nullptr);
    CHECK(b.cap == 4 * MiB);
    CHECK(b.pinned);
    CHECK(((uintptr_t) b.ptr % (2 * MiB)) == 0);
    b.ptr[0] = 0x5A;
    b.ptr[b.cap - 1] = 0xA5;
    b.release(mock_unpin);
    CHECK(b.ptr == nullptr && b.cap == 0 && !b.pinned);
    CHECK(pinned_set.empty());

    // Pin failure fallback: still allocates valid unpinned buffer without calling unpin on release.
    int unpin_calls = 0;
    PinnedHugeBuf b2;
    CHECK(b2.allocate(2 * MiB, [](void*, size_t) { return false; }));
    CHECK(b2.ptr != nullptr && !b2.pinned);
    b2.release([&](void*) { ++unpin_calls; });
    CHECK(unpin_calls == 0);
}

void test_kv_host_cache_lifecycle() {
    constexpr size_t MiB = 1ULL << 20;
    std::unordered_set<void*> pinned;
    auto pin_fn = [&](void* p, size_t) -> bool {
        pinned.insert(p);
        return true;
    };
    auto unpin_fn = [&](void* p) {
        CHECK(pinned.erase(p) == 1);
    };

    // Budget = 48 MiB -> fits three 16 MiB slabs exactly.
    KvHostCache cache;
    cache.configure(48 * MiB, pin_fn, unpin_fn);
    CHECK(cache.enabled());

    auto make_toks = [](int seed, size_t n) {
        std::vector<int32_t> t(n);
        for (size_t i = 0; i < n; ++i) t[i] = seed * 10000 + (int32_t) i;
        return t;
    };

    // Commit 3 conversations (16 MiB bucket each -> 48 MiB live == budget).
    for (int id = 1; id <= 3; ++id) {
        PinnedHugeBuf buf;
        CHECK(cache.acquire_buf(10 * MiB, buf));
        CHECK(buf.cap == 16 * MiB);
        buf.ptr[0] = (uint8_t) id;
        cache.commit(make_toks(id, 5000), {}, {2500, 4999}, std::move(buf), 10 * MiB, false, 100 + id);
    }
    CHECK(cache.entry_count() == 3);
    CHECK(cache.live_alloc_bytes() == 48 * MiB);
    CHECK(cache.total_alloc_bytes() <= cache.budget_bytes());
    CHECK(cache.stats().slab_allocs == 3);

    // has_exact dedup skips redundant D2H and bumps clock for id=1.
    CHECK(cache.has_exact(make_toks(1, 5000), {}));
    CHECK(cache.stats().dedup_skips == 1);

    // Mark id=3 (most recently created!) as closed via rid=103 -> must be evicted BEFORE active id=2,
    // and its matching 16 MiB pinned slab must be stolen directly without unpin/remap churn!
    CHECK(cache.mark_closed_rid(103) == 1);
    {
        PinnedHugeBuf buf;
        CHECK(cache.acquire_buf(10 * MiB, buf));
        buf.ptr[0] = 4;
        cache.commit(make_toks(4, 5000), {}, {4999}, std::move(buf), 10 * MiB, false, 104);
    }
    CHECK(cache.entry_count() == 3);
    CHECK(cache.stats().evictions == 1);
    CHECK(cache.stats().direct_victim_reuses == 1);
    CHECK(cache.stats().slab_reuses == 1);
    CHECK(cache.stats().slab_allocs == 3);
    CHECK(cache.total_alloc_bytes() <= cache.budget_bytes());
    // Verify id=3 was evicted while id=1, id=2, id=4 remain.
    size_t out_len = 0;
    auto p3 = make_toks(3, 5100);
    CHECK(cache.pick(p3, {}, 0, out_len) == SIZE_MAX);
    auto p2 = make_toks(2, 5100);
    CHECK(cache.pick(p2, {}, 0, out_len) != SIZE_MAX && out_len == 5000u);

    // Drop id=2 to test free-list reuse directly!
    {
        PinnedHugeBuf buf;
        auto p1 = make_toks(1, 5100);
        const size_t idx1 = cache.pick(p1, {}, 0, out_len);
        CHECK(idx1 != SIZE_MAX);
        cache.touch(idx1);
        const size_t idx2 = cache.pick(p2, {}, 0, out_len);
        CHECK(idx2 != SIZE_MAX);
        cache.drop(idx2);
        CHECK(cache.free_alloc_bytes() == 16 * MiB);
        const uint64_t reuses_before = cache.stats().slab_reuses;
        CHECK(cache.acquire_buf(12 * MiB, buf));
        CHECK(cache.stats().slab_reuses == reuses_before + 1);
        CHECK(cache.free_alloc_bytes() == 0);
        cache.commit(make_toks(2, 6000), {}, {3000, 5999}, std::move(buf), 12 * MiB, false, 102);
    }
    CHECK(cache.total_alloc_bytes() <= cache.budget_bytes());

    // Interior checkpoint restore + never splitting a saved picture span!
    {
        cache.clear();
        CHECK(pinned.empty());
        PinnedHugeBuf buf;
        CHECK(cache.acquire_buf(8 * MiB, buf));
        std::vector<SlotPic> sp = {{2000, 512, 0xABCDULL, 1u, 0u}};
        // Checkpoints: 1000 (safe), 2200 (splits image [2000,2512)!), 4999 (after divergence).
        cache.commit(make_toks(9, 5000), sp, {1000, 2200, 4999}, std::move(buf), 8 * MiB, false, 109);

        // Prompt matches up to 3000 with matching lazy DSI2 pic -> picks 1000 (must NOT pick 2200!).
        auto pr = make_toks(9, 4000);
        pr[3000] = -777;
        std::vector<SlotPic> pp = {{2000, 0, 0xABCDULL, 1u, 0u}};
        size_t len = 0;
        const size_t idx = cache.pick(pr, pp, 0, len);
        CHECK(idx != SIZE_MAX);
        CHECK(len == 1000u);

        // Prompt matches whole 5000 with matching lazy DSI2 pic -> full 5000 restore!
        auto pr_full = make_toks(9, 5200);
        const size_t idx_f = cache.pick(pr_full, pp, 0, len);
        CHECK(idx_f != SIZE_MAX && len == 5000u);
    }

    // Budget edge case: 24 MiB budget with 20 MiB request (bucket would be 32 MiB > 24 MiB, rounded is 20 MiB <= 24 MiB).
    {
        KvHostCache tight;
        tight.configure(24 * MiB, pin_fn, unpin_fn);
        PinnedHugeBuf buf;
        CHECK(tight.acquire_buf(20 * MiB, buf));
        CHECK(buf.cap == 20 * MiB);
        tight.recycle_buf(std::move(buf));
        CHECK(tight.free_alloc_bytes() == 20 * MiB);
    }

    cache.clear();
    CHECK(pinned.empty());
}

}  // namespace

void test_swa_boundaries() {
    // Ring valid rows
    CHECK(swa_valid_ring_rows(0, 128) == 0);
    CHECK(swa_valid_ring_rows(50, 128) == 50);
    CHECK(swa_valid_ring_rows(128, 128) == 128);
    CHECK(swa_valid_ring_rows(5000, 128) == 128);

    // Partial compressor group used rows (tail [rem, ratio) must be zeroed)
    CHECK(swa_comp_used_rows(0, 4) == 0);
    CHECK(swa_comp_used_rows(1, 4) == 1);
    CHECK(swa_comp_used_rows(3, 4) == 3);
    CHECK(swa_comp_used_rows(4, 4) == 0);
    CHECK(swa_comp_used_rows(17, 4) == 1);
    CHECK(swa_comp_used_rows(17, 1) == 0);

    // Live prefix alignment with both power-of-2 and non-divisor ratios (exact LCM!)
    CHECK(swa_live_prefix_align(50, {1, 2, 4}) == 48);
    CHECK(swa_live_prefix_align(50, {2, 3, 4}) == 48);   // lcm(2,3,4)=12 -> 48
    CHECK(swa_live_prefix_align(55, {2, 3, 4}) == 48);   // lcm=12 -> 48, NOT 52!
    CHECK(swa_live_prefix_align(11, {2, 3, 4}) == 0);
    CHECK(swa_live_prefix_align(60, {1, 1}) == 60);
}

void test_weighted_numa_slabs() {
    constexpr uint64_t kGiB = 1ULL << 30;
    constexpr size_t kMiB = 1ULL << 20;
    constexpr size_t k2M = 2ULL << 20;

    // 1. parse_numa_weights edge cases
    {
        auto w1 = kv_host_detail::parse_numa_weights("2,3");
        CHECK(w1.size() == 2 && w1[0] == 2 && w1[1] == 3);
        auto w2 = kv_host_detail::parse_numa_weights(" 40 : 60 ");
        CHECK(w2.size() == 2 && w2[0] == 40 && w2[1] == 60);
        auto w3 = kv_host_detail::parse_numa_weights("1,2,3");
        CHECK(w3.size() == 3 && w3[0] == 1 && w3[1] == 2 && w3[2] == 3);
        CHECK(kv_host_detail::parse_numa_weights("").empty());
        CHECK(kv_host_detail::parse_numa_weights("0,3").empty());
        CHECK(kv_host_detail::parse_numa_weights("abc").empty());
    }

    // 2. Explicit 2:3 (40:60) weights with uniform sysfs (1:1) -> unprivileged 2-slice mbind (20% N1 + 80% 1:1 = 40:60!)
    {
        std::vector<kv_host_detail::NodeAvail> nodes = {
            {0, 54 * kGiB, 157 * kGiB, 1},
            {1, 55 * kGiB, 189 * kGiB, 1},
        };
        auto sl = kv_host_detail::plan_slab_numa_slices(nodes, 500 * kMiB, -2, 16 * kGiB, k2M, true, {2, 3});
        CHECK(sl.size() == 2);
        CHECK(sl[0].off == 0 && sl[0].len == 100 * kMiB && sl[0].mode == 2 && sl[0].mask[0] == (1ul << 1));
        CHECK(sl[1].off == 100 * kMiB && sl[1].len == 400 * kMiB && sl[1].mode == 3 &&
              sl[1].mask[0] == ((1ul << 0) | (1ul << 1)));
    }

    // 3. Explicit 2:3 when kernel sysfs already matches 2:3 -> single 1-VMA MPOL_WEIGHTED_INTERLEAVE (mode=6)
    {
        std::vector<kv_host_detail::NodeAvail> nodes = {
            {0, 54 * kGiB, 157 * kGiB, 2},
            {1, 55 * kGiB, 189 * kGiB, 3},
        };
        auto sl = kv_host_detail::plan_slab_numa_slices(nodes, 500 * kMiB, -2, 16 * kGiB, k2M, true, {2, 3});
        CHECK(sl.size() == 1 && sl[0].mode == 6 && sl[0].len == 500 * kMiB &&
              sl[0].mask[0] == ((1ul << 0) | (1ul << 1)));
    }

    // 4. Auto-weighted from asymmetric total_bytes (157 GiB vs 189 GiB) -> proportional excess on N1 + interleave rest
    {
        std::vector<kv_host_detail::NodeAvail> nodes = {
            {0, 54 * kGiB, 157 * kGiB, 1},
            {1, 55 * kGiB, 189 * kGiB, 1},
        };
        auto sl = kv_host_detail::plan_slab_numa_slices(nodes, 220 * kMiB, -2, 16 * kGiB, k2M, true, {});
        CHECK(sl.size() == 2);
        CHECK(sl[0].mode == 2 && sl[0].mask[0] == (1ul << 1) && sl[0].len >= 18 * kMiB && sl[0].len <= 22 * kMiB);
        CHECK(sl[1].mode == 3 && sl[0].len + sl[1].len == 220 * kMiB);
    }

    // 5. 3-node 1:2:3 weighted decomposition on 600 MiB -> 100 MiB N2 + 200 MiB {N2,N1} + 300 MiB {N2,N1,N0}
    {
        std::vector<kv_host_detail::NodeAvail> nodes = {
            {0, 60 * kGiB, 120 * kGiB, 0},
            {1, 60 * kGiB, 120 * kGiB, 0},
            {2, 60 * kGiB, 120 * kGiB, 0},
        };
        auto sl = kv_host_detail::plan_slab_numa_slices(nodes, 600 * kMiB, -2, 16 * kGiB, k2M, true, {1, 2, 3});
        CHECK(sl.size() == 3);
        CHECK(sl[0].off == 0 && sl[0].len == 100 * kMiB && sl[0].mode == 2 && sl[0].mask[0] == (1ul << 2));
        CHECK(sl[1].off == 100 * kMiB && sl[1].len == 200 * kMiB && sl[1].mode == 3 &&
              sl[1].mask[0] == ((1ul << 1) | (1ul << 2)));
        CHECK(sl[2].off == 300 * kMiB && sl[2].len == 300 * kMiB && sl[2].mode == 3 &&
              sl[2].mask[0] == ((1ul << 0) | (1ul << 1) | (1ul << 2)));
    }

    // 6. Safety floor overrides explicit weights when Node 0 < 16 GiB; rollback when weighted_enabled=false
    {
        std::vector<kv_host_detail::NodeAvail> low_n0 = {
            {0, 10 * kGiB, 157 * kGiB, 1},
            {1, 80 * kGiB, 189 * kGiB, 1},
        };
        auto sl = kv_host_detail::plan_slab_numa_slices(low_n0, 128 * kMiB, -2, 16 * kGiB, k2M, true, {2, 3});
        CHECK(sl.size() == 1 && sl[0].mode == 2 && sl[0].mask[0] == (1ul << 1));

        std::vector<kv_host_detail::NodeAvail> both_ok = {
            {0, 54 * kGiB, 157 * kGiB, 1},
            {1, 55 * kGiB, 189 * kGiB, 1},
        };
        auto rb = kv_host_detail::plan_slab_numa_slices(both_ok, 128 * kMiB, -2, 16 * kGiB, k2M, false, {2, 3});
        CHECK(rb.size() == 1 && rb[0].mode == 3 && rb[0].len == 128 * kMiB);
    }

    // 7. Live Linux 100 MiB PinnedHugeBuf allocation with DS4_KV_HOST_NUMA_WEIGHTS=2,3 (CPU-only mock pin_fn)
#if defined(__linux__)
    {
        const auto live_nodes = kv_host_detail::query_numa_avail();
        if (live_nodes.size() >= 2 && live_nodes[0].avail_bytes >= (16ULL << 30) &&
            live_nodes[1].avail_bytes >= (16ULL << 30)) {
            ::setenv("DS4_KV_HOST_NUMA_WEIGHTED", "1", 1);
            ::setenv("DS4_KV_HOST_NUMA_WEIGHTS", "2,3", 1);
            PinnedHugeBuf hb;
            CHECK(hb.allocate(100 * kMiB, [](void*, size_t) { return true; }, -2));
            CHECK(hb.pinned && hb.cap == 100 * kMiB);
            CHECK(hb.numa_policy_mode == 6 && hb.numa_slices_applied >= 1);
            // Verify physical page placement via /proc/self/numa_maps (tiny test process < 200 MiB)
            uint64_t p0 = 0, p1 = 0;
            const uintptr_t lo = (uintptr_t) hb.ptr;
            const uintptr_t hi = lo + hb.cap;
            if (std::FILE* mf = std::fopen("/proc/self/numa_maps", "r")) {
                char line[512] = {};
                while (std::fgets(line, (int) sizeof(line), mf)) {
                    unsigned long long addr = 0;
                    if (std::sscanf(line, "%llx ", &addr) == 1 && addr >= lo && addr < hi) {
                        unsigned long long v = 0;
                        if (const char* s0 = std::strstr(line, "N0="))
                            if (std::sscanf(s0 + 3, "%llu", &v) == 1) p0 += v;
                        if (const char* s1 = std::strstr(line, "N1="))
                            if (std::sscanf(s1 + 3, "%llu", &v) == 1) p1 += v;
                    }
                }
                std::fclose(mf);
            }
            if (p0 + p1 > 0) {
                const double frac0 = (double) p0 / (double) (p0 + p1);
                std::printf("  live weighted 2:3 100 MiB slab: N0=%.1f%% N1=%.1f%% (slices=%d, mode=%d)\n",
                            frac0 * 100.0, (1.0 - frac0) * 100.0, hb.numa_slices_applied, hb.numa_policy_mode);
                CHECK(frac0 >= 0.35 && frac0 <= 0.45);
            }
            hb.release([](void*) {});
            ::unsetenv("DS4_KV_HOST_NUMA_WEIGHTS");
            ::unsetenv("DS4_KV_HOST_NUMA_WEIGHTED");
        }
    }
#endif
}

void test_four_tier_eviction_and_slab_reuse() {
    constexpr size_t MiB = 1ULL << 20;
    std::unordered_set<void*> pinned;
    uint64_t pin_calls = 0;
    uint64_t unpin_calls = 0;
    auto pin_fn = [&](void* p, size_t) -> bool {
        ++pin_calls;
        pinned.insert(p);
        return true;
    };
    auto unpin_fn = [&](void* p) {
        ++unpin_calls;
        CHECK(pinned.erase(p) == 1);
    };
    auto make_toks = [](int seed, size_t n) {
        std::vector<int32_t> t(n);
        for (size_t i = 0; i < n; ++i) t[i] = seed * 100000 + (int32_t) i;
        return t;
    };
    auto has_conv = [](const KvHostCache& c, const std::vector<int32_t>& base) {
        std::vector<int32_t> pr = base;
        pr.push_back(999999);
        size_t len = 0;
        const size_t idx = c.pick(pr, {}, 0, len);
        return idx != SIZE_MAX && len == base.size();
    };

    // 1. Stale Turn-T evicts BEFORE unrelated older active agents, while Closed beats Outdated.
    {
        KvHostCache cache;
        cache.configure(64 * MiB, pin_fn, unpin_fn);  // 4 x 16 MiB slabs
        for (int id = 1; id <= 4; ++id) {
            PinnedHugeBuf buf;
            CHECK(cache.acquire_buf(10 * MiB, buf));
            cache.commit(make_toks(id, 5000), {}, {2500, 4999}, std::move(buf), 10 * MiB, false, 200 + id);
        }
        CHECK(pin_calls == 4 && unpin_calls == 0);

        // id=4 (newest!) is restored onto GPU -> Outdated (tier 2) with newest clock.
        size_t out_len = 0;
        auto p4 = make_toks(4, 5100);
        const size_t idx4 = cache.pick(p4, {}, 0, out_len);
        CHECK(idx4 != SIZE_MAX);
        cache.mark_outdated(idx4, 304);
        CHECK(cache.entry(idx4).stale && !cache.entry(idx4).closed);

        // id=3 is closed -> Closed (tier 1).
        CHECK(cache.mark_closed_rid(203) == 1);

        // Park id=5 -> must evict id=3 (Closed, tier 1) first with 0 unpin/pin churn!
        {
            PinnedHugeBuf buf;
            CHECK(cache.acquire_buf(10 * MiB, buf));
            cache.commit(make_toks(5, 5000), {}, {4999}, std::move(buf), 10 * MiB, false, 205);
        }
        CHECK(!has_conv(cache, make_toks(3, 5000)));
        CHECK(has_conv(cache, make_toks(1, 5000)));
        CHECK(has_conv(cache, make_toks(2, 5000)));
        CHECK(has_conv(cache, make_toks(4, 5000)));
        CHECK(has_conv(cache, make_toks(5, 5000)));
        CHECK(pin_calls == 4 && unpin_calls == 0);
        CHECK(cache.stats().direct_victim_reuses == 1);

        // Park id=6 -> must evict id=4 (Outdated, tier 2, newest clock!) BEFORE active id=1 (oldest clock!).
        {
            PinnedHugeBuf buf;
            CHECK(cache.acquire_buf(10 * MiB, buf));
            cache.commit(make_toks(6, 5000), {}, {4999}, std::move(buf), 10 * MiB, false, 206);
        }
        CHECK(!has_conv(cache, make_toks(4, 5000)));
        CHECK(has_conv(cache, make_toks(1, 5000)));
        CHECK(has_conv(cache, make_toks(2, 5000)));
        CHECK(has_conv(cache, make_toks(5, 5000)));
        CHECK(has_conv(cache, make_toks(6, 5000)));
        CHECK(pin_calls == 4 && unpin_calls == 0);
        CHECK(cache.stats().direct_victim_reuses == 2);

        // Park id=7 -> all remaining are Active (tier 3); oldest active id=1 evicts last.
        {
            PinnedHugeBuf buf;
            CHECK(cache.acquire_buf(10 * MiB, buf));
            cache.commit(make_toks(7, 5000), {}, {4999}, std::move(buf), 10 * MiB, false, 207);
        }
        CHECK(!has_conv(cache, make_toks(1, 5000)));
        CHECK(has_conv(cache, make_toks(2, 5000)));
        CHECK(has_conv(cache, make_toks(5, 5000)));
        CHECK(has_conv(cache, make_toks(6, 5000)));
        CHECK(has_conv(cache, make_toks(7, 5000)));
        CHECK(pin_calls == 4 && unpin_calls == 0);
        cache.clear();
        CHECK(pinned.empty());
    }

    // 2. Multi-agent full-budget park: Superseded (tier 0) beats Closed (tier 1), Outdated (tier 2), and Active (tier 3),
    //    and steals the conversation's own earlier slab directly with 0 unpin/pin churn!
    {
        pin_calls = unpin_calls = 0;
        KvHostCache cache;
        cache.configure(48 * MiB, pin_fn, unpin_fn);  // 3 x 16 MiB slabs

        // B (oldest active), C (closed), A1 (newest active, Session A Turn 1).
        void* ptr_a1 = nullptr;
        {
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(10 * MiB, b));
            cache.commit(make_toks(20, 5000), {}, {4999}, std::move(b), 10 * MiB, false, 320);
        }
        {
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(10 * MiB, b));
            cache.commit(make_toks(30, 5000), {}, {4999}, std::move(b), 10 * MiB, true, 330);
        }
        {
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(10 * MiB, b));
            ptr_a1 = b.ptr;
            cache.commit(make_toks(10, 5000), {}, {4999}, std::move(b), 10 * MiB, false, 310);
        }
        CHECK(pin_calls == 3 && unpin_calls == 0);

        // Session A advances to Turn 2 (6000 tok strict extension of A1) and parks at full 48 MiB budget.
        auto a2 = make_toks(10, 6000);
        {
            KvHostCache::ScopedSupersede guard(cache, a2, {});
            PinnedHugeBuf buf;
            CHECK(cache.acquire_buf(12 * MiB, buf));
            // Must steal A1's exact slab directly (0 unpin, 0 new pin), keeping both B (active) and C (closed)!
            CHECK(buf.ptr == ptr_a1);
            CHECK(pin_calls == 3 && unpin_calls == 0);
            CHECK(cache.stats().direct_victim_reuses == 1);
            cache.commit(a2, {}, {5999}, std::move(buf), 12 * MiB, false, 311);
        }
        CHECK(cache.entry_count() == 3);
        CHECK(has_conv(cache, a2));
        CHECK(has_conv(cache, make_toks(20, 5000)));
        CHECK(has_conv(cache, make_toks(30, 5000)));
        // Multimodal isolation: same token IDs with different pic hash must NOT be marked superseded.
        cache.clear();
        CHECK(pinned.empty());
    }

    // 3. Non-destructive pre-marking rollback on failed slot_save_buf() or failed acquire_buf().
    {
        pin_calls = unpin_calls = 0;
        KvHostCache cache;
        cache.configure(64 * MiB, pin_fn, unpin_fn);  // 4 x 16 MiB slabs (headroom available)
        auto a1 = make_toks(40, 5000);
        void* ptr_a1 = nullptr;
        {
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(10 * MiB, b));
            ptr_a1 = b.ptr;
            cache.commit(a1, {}, {4999}, std::move(b), 10 * MiB, false, 410);
        }
        {
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(10 * MiB, b));
            cache.commit(make_toks(41, 5000), {}, {4999}, std::move(b), 10 * MiB, false, 411);
        }

        // Case 3a: slot_save_buf fails -> recycle_buf + ScopedSupersede exit leaves A1 100% intact & non-superseded.
        auto a2 = make_toks(40, 6000);
        {
            KvHostCache::ScopedSupersede guard(cache, a2, {});
            size_t len = 0;
            const size_t idx_a1 = cache.pick(a2, {}, 0, len);
            CHECK(idx_a1 != SIZE_MAX && cache.entry(idx_a1).superseded);
            PinnedHugeBuf buf;
            CHECK(cache.acquire_buf(12 * MiB, buf));
            // Simulate slot_save_buf() returning 0 (failure):
            cache.recycle_buf(std::move(buf));
        }
        {
            size_t len = 0;
            const size_t idx_a1 = cache.pick(a2, {}, 0, len);
            CHECK(idx_a1 != SIZE_MAX && len == 5000u);
            CHECK(!cache.entry(idx_a1).superseded && !cache.entry(idx_a1).stale);
            CHECK(cache.entry(idx_a1).buf.ptr == ptr_a1);
        }

        // Case 3b: acquire_buf fails (request > budget) -> A1 remains intact & non-superseded.
        {
            KvHostCache::ScopedSupersede guard(cache, a2, {});
            PinnedHugeBuf buf;
            CHECK(!cache.acquire_buf(80 * MiB, buf));
        }
        {
            size_t len = 0;
            const size_t idx_a1 = cache.pick(a2, {}, 0, len);
            CHECK(idx_a1 != SIZE_MAX && len == 5000u && !cache.entry(idx_a1).superseded);
        }
        cache.clear();
        CHECK(pinned.empty());
    }

    // 4. Rewind/compaction stale branch eviction & has_exact() un-stale restoration.
    {
        pin_calls = unpin_calls = 0;
        KvHostCache cache;
        cache.configure(48 * MiB, pin_fn, unpin_fn);  // 3 x 16 MiB slabs

        // B_old (oldest Active) + A_long (8000 tok with interior checkpoint 4000).
        {
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(10 * MiB, b));
            cache.commit(make_toks(50, 5000), {}, {4999}, std::move(b), 10 * MiB, false, 550);
        }
        auto a_long = make_toks(60, 8000);
        {
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(10 * MiB, b));
            cache.commit(a_long, {}, {4000, 7999}, std::move(b), 10 * MiB, false, 560);
        }

        // Turn T+1 rewinds A_long to 4000 -> mark_outdated sets stale=true; then shorter A_short (4500 tok) commits.
        // commit() strict-prefix drop cannot drop longer A_long, so stale=true MUST keep A_long in Outdated tier.
        auto a_short = make_toks(60, 4500);
        a_short[4000] = -12345;
        {
            size_t len = 0;
            const size_t idx_al = cache.pick(a_short, {}, 0, len);
            CHECK(idx_al != SIZE_MAX && len == 4000u);
            cache.mark_outdated(idx_al, 561);
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(10 * MiB, b));
            cache.commit(a_short, {}, {4000, 4499}, std::move(b), 10 * MiB, false, 561);
        }
        CHECK(cache.entry_count() == 3);

        // Next active session C parks -> A_long (Outdated, newer clock) must evict BEFORE B_old (Active, older clock)!
        {
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(10 * MiB, b));
            cache.commit(make_toks(70, 5000), {}, {4999}, std::move(b), 10 * MiB, false, 570);
        }
        CHECK(!has_conv(cache, a_long));
        CHECK(has_conv(cache, make_toks(50, 5000)));
        CHECK(has_conv(cache, a_short));
        CHECK(has_conv(cache, make_toks(70, 5000)));

        // has_exact() un-stale: restore B_old to GPU (stale=true), then re-park unchanged via has_exact() -> Active!
        auto b_toks = make_toks(50, 5000);
        {
            auto b_pr = b_toks;
            b_pr.push_back(1);
            size_t len = 0;
            const size_t idx_b = cache.pick(b_pr, {}, 0, len);
            CHECK(idx_b != SIZE_MAX);
            cache.mark_outdated(idx_b, 551);
            CHECK(cache.entry(idx_b).stale);
            CHECK(cache.has_exact(b_toks, {}, 551));
            CHECK(!cache.entry(idx_b).stale && !cache.entry(idx_b).closed);
        }
        // Now park D -> oldest remaining active (a_short) evicts, NOT re-activated B_old!
        {
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(10 * MiB, b));
            cache.commit(make_toks(80, 5000), {}, {4999}, std::move(b), 10 * MiB, false, 580);
        }
        CHECK(has_conv(cache, b_toks));
        CHECK(!has_conv(cache, a_short));
        cache.clear();
        CHECK(pinned.empty());
    }

    // 5. Direct victim-slab reuse boundaries (undersized victim released + next matching victim stolen; oversized not stolen)
    //    and multimodal supersede isolation.
    {
        pin_calls = unpin_calls = 0;
        KvHostCache cache;
        cache.configure(80 * MiB, pin_fn, unpin_fn);  // 16 MiB + 32 MiB + 32 MiB = 80 MiB

        // E1 (16 MiB, closed), E2 (32 MiB, outdated), E3 (32 MiB, active).
        void* ptr_e2 = nullptr;
        {
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(10 * MiB, b));
            CHECK(b.cap == 16 * MiB);
            cache.commit(make_toks(90, 5000), {}, {4999}, std::move(b), 10 * MiB, true, 900);
        }
        {
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(24 * MiB, b));
            CHECK(b.cap == 32 * MiB);
            ptr_e2 = b.ptr;
            cache.commit(make_toks(91, 5000), {}, {4999}, std::move(b), 24 * MiB, false, 901);
            size_t len = 0;
            auto pr = make_toks(91, 5100);
            const size_t idx = cache.pick(pr, {}, 0, len);
            CHECK(idx != SIZE_MAX);
            cache.mark_outdated(idx, 902);
        }
        {
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(24 * MiB, b));
            CHECK(b.cap == 32 * MiB);
            cache.commit(make_toks(92, 5000), {}, {4999}, std::move(b), 24 * MiB, false, 903);
        }
        CHECK(pin_calls == 3 && unpin_calls == 0);

        // Acquire 24 MiB (bucket 32 MiB): E1 (16 MiB) is too small -> released (unpin=1);
        // next victim E2 (32 MiB) fits [24 MiB, 48 MiB] -> stolen directly (pin stays 3, unpin stays 1), E3 survives!
        {
            PinnedHugeBuf buf;
            CHECK(cache.acquire_buf(24 * MiB, buf));
            CHECK(buf.ptr == ptr_e2 && buf.cap == 32 * MiB);
            CHECK(unpin_calls == 1 && pin_calls == 3);
            CHECK(cache.stats().direct_victim_reuses == 1);
            cache.commit(make_toks(93, 5000), {}, {4999}, std::move(buf), 24 * MiB, false, 904);
        }
        CHECK(has_conv(cache, make_toks(92, 5000)));
        CHECK(has_conv(cache, make_toks(93, 5000)));
        cache.clear();
        CHECK(pinned.empty());

        // Oversized victim (64 MiB) is NOT stolen for a small 10 MiB (16 MiB bucket, max_steal 24 MiB) request.
        pin_calls = unpin_calls = 0;
        const uint64_t dv_before = cache.stats().direct_victim_reuses;
        cache.configure(64 * MiB, pin_fn, unpin_fn);
        {
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(50 * MiB, b));
            CHECK(b.cap == 64 * MiB);
            cache.commit(make_toks(94, 5000), {}, {4999}, std::move(b), 50 * MiB, true, 905);
        }
        {
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(10 * MiB, b));
            CHECK(b.cap == 16 * MiB);
            CHECK(unpin_calls == 1 && pin_calls == 2);
            CHECK(cache.stats().direct_victim_reuses == dv_before);
            cache.recycle_buf(std::move(b));
        }

        // Multimodal supersede isolation: identical tokens with different picture hash are NOT superseded.
        cache.clear();
        cache.configure(32 * MiB, pin_fn, unpin_fn);
        auto base_toks = make_toks(95, 5000);
        std::vector<SlotPic> pic_a = {{100, 256, 0x1111ULL, 1u, 0u}};
        std::vector<SlotPic> pic_b = {{100, 256, 0x2222ULL, 1u, 0u}};
        {
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(10 * MiB, b));
            cache.commit(base_toks, pic_b, {4999}, std::move(b), 10 * MiB, false, 951);
        }
        {
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(10 * MiB, b));
            cache.commit(base_toks, pic_a, {4999}, std::move(b), 10 * MiB, false, 950);
        }
        auto ext_toks = make_toks(95, 6000);
        {
            KvHostCache::ScopedSupersede guard(cache, ext_toks, pic_a);
            CHECK(!cache.entry(0).superseded);  // pic_b untouched
            CHECK(cache.entry(1).superseded);   // pic_a marked
            PinnedHugeBuf b;
            CHECK(cache.acquire_buf(10 * MiB, b));
            cache.commit(ext_toks, pic_a, {5999}, std::move(b), 10 * MiB, false, 952);
        }
        size_t len = 0;
        auto pr_b = make_toks(95, 5100);
        CHECK(cache.pick(pr_b, pic_b, 0, len) != SIZE_MAX && len == 5000u);
        cache.clear();
        CHECK(pinned.empty());
    }
}

int main() {
    test_budget_clamp();
    test_multimodal_prefix_cap();
    test_pinned_huge_buf();
    test_kv_host_cache_lifecycle();
    test_four_tier_eviction_and_slab_reuse();
    test_swa_boundaries();
    test_weighted_numa_slabs();
    std::printf("ds4_kv_host_pool_test: ALL PASS\n");
    return 0;
}
