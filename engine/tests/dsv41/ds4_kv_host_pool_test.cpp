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

    // Mark id=3 (most recently created!) as closed via rid=103 -> must be evicted BEFORE active id=2!
    CHECK(cache.mark_closed_rid(103) == 1);
    {
        PinnedHugeBuf buf;
        CHECK(cache.acquire_buf(10 * MiB, buf));
        buf.ptr[0] = 4;
        cache.commit(make_toks(4, 5000), {}, {4999}, std::move(buf), 10 * MiB, false, 104);
    }
    CHECK(cache.entry_count() == 3);
    CHECK(cache.stats().evictions == 1);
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
        CHECK(cache.acquire_buf(12 * MiB, buf));
        CHECK(cache.stats().slab_reuses == 1);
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

int main() {
    test_budget_clamp();
    test_multimodal_prefix_cap();
    test_pinned_huge_buf();
    test_kv_host_cache_lifecycle();
    test_swa_boundaries();
    std::printf("ds4_kv_host_pool_test: ALL PASS\n");
    return 0;
}
