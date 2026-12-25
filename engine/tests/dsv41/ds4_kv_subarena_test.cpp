// Host-only unit tests for shared VMM KV sub-chunk arena & TP=2 twin-skew balancer.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include "ds4_kv_subarena.hpp"

using namespace strata::ds4;

static void test_twin_vmm_split() {
    const size_t gran = 2ULL << 20;  // 2 MiB

    // 1. Edge: zero chunks
    {
        size_t n0 = 99, n1 = 99;
        compute_twin_vmm_split(0, gran, 1e9, -1e9, n0, n1);
        assert(n0 == 0 && n1 == 0);
    }

    // 2. Edge: zero granularity -> 50/50 split (ceil to rank 0)
    {
        size_t n0 = 0, n1 = 0;
        compute_twin_vmm_split(281, 0, 5e8, 0.0, n0, n1);
        assert(n0 == 141 && n1 == 140);
        compute_twin_vmm_split(280, 0, -5e8, 0.0, n0, n1);
        assert(n0 == 140 && n1 == 140);
    }

    // 3. Equal slack -> exact 50/50 (or +1 on rank 0 for odd)
    {
        size_t n0 = 0, n1 = 0;
        compute_twin_vmm_split(280, gran, 500e6, 500e6, n0, n1);
        assert(n0 == 140 && n1 == 140);
        compute_twin_vmm_split(281, gran, 500e6, 500e6, n0, n1);
        assert(n0 == 141 && n1 == 140);
    }

    // 4. Asymmetric slack (rank 0 is 160 MiB heavier -> rank 1 absorbs +80 more chunks)
    {
        size_t n0 = 0, n1 = 0;
        const double s0 = -160.0 * (double) (1ULL << 20);
        const double s1 = 0.0;
        compute_twin_vmm_split(280, gran, s0, s1, n0, n1);
        assert(n0 == 100 && n1 == 180);
        const double rem0 = s0 - (double) n0 * (double) gran;
        const double rem1 = s1 - (double) n1 * (double) gran;
        assert(std::fabs(rem0 - rem1) <= (double) gran);
    }

    // 5. Rank 0 has +100 MiB more slack -> rank 0 absorbs +50 more chunks
    {
        size_t n0 = 0, n1 = 0;
        const double s0 = 100.0 * (double) (1ULL << 20);
        const double s1 = 0.0;
        compute_twin_vmm_split(200, gran, s0, s1, n0, n1);
        assert(n0 == 125 && n1 == 75);
        const double rem0 = s0 - (double) n0 * (double) gran;
        const double rem1 = s1 - (double) n1 * (double) gran;
        assert(std::fabs(rem0 - rem1) <= (double) gran);
    }

    // 6. Extreme skew clamping
    {
        size_t n0 = 0, n1 = 0;
        compute_twin_vmm_split(100, gran, -1e10, 0.0, n0, n1);
        assert(n0 == 0 && n1 == 100);
        compute_twin_vmm_split(100, gran, 1e10, 0.0, n0, n1);
        assert(n0 == 100 && n1 == 0);
    }

    // 7. Exhaustive single-step rounding invariant sweep: |rem0 - rem1| <= gran whenever unclamped
    for (size_t tot : {1u, 2u, 3u, 7u, 15u, 64u, 281u, 512u}) {
        for (int diff_kb = -200000; diff_kb <= 200000; diff_kb += 7331) {
            const double s0 = (double) diff_kb * 1024.0;
            const double s1 = 0.0;
            size_t n0 = 0, n1 = 0;
            compute_twin_vmm_split(tot, gran, s0, s1, n0, n1);
            assert(n0 + n1 == tot);
            assert(n0 <= tot && n1 <= tot);
            if (n0 > 0 && n1 > 0) {
                const double rem0 = s0 - (double) n0 * (double) gran;
                const double rem1 = s1 - (double) n1 * (double) gran;
                assert(std::fabs(rem0 - rem1) <= (double) gran + 1.0);
            }
        }
    }
    std::printf("[PASS] test_twin_vmm_split\n");
}

static void test_interleaved_twin_order() {
    const std::vector<std::pair<size_t, size_t>> cases = {
        {0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 1}, {1, 2},
        {140, 140}, {100, 180}, {180, 100}, {1, 279}, {279, 1},
        {37, 89}, {123, 45}
    };
    for (const auto& [n0, n1] : cases) {
        const std::vector<uint8_t> ord = build_interleaved_twin_order(n0, n1);
        assert(ord.size() == n0 + n1);
        size_t c0 = 0, c1 = 0;
        const size_t tot = n0 + n1;
        for (size_t k = 0; k < tot; ++k) {
            assert(ord[k] == 0u || ord[k] == 1u);
            if (ord[k] == 0u) ++c0;
            else ++c1;
            const double ideal0 = (double) (k + 1) * (double) n0 / (double) tot;
            assert(std::fabs((double) c0 - ideal0) <= 1.0001);
        }
        assert(c0 == n0 && c1 == n1);
    }
    std::printf("[PASS] test_interleaved_twin_order\n");
}

static void test_subarena_and_pool_regressions() {
    const size_t gran = 2ULL << 20;
    {
        const size_t ch = compute_vmm_pool_chunks(100, 4, 128, gran, false, true, true, 0, 0, 0, 0);
        assert(ch == 100);
        const size_t ch_eager = compute_vmm_pool_chunks(100, 4, 128, gran, false, false, false, 0, 0, 0, 0);
        assert(ch_eager == 100 + 4 * 127);
    }
    {
        SubChunkArena a;
        assert(SubChunkArena::class_for(1, gran) == 0);
        assert(SubChunkArena::class_for(16 * 1024, gran) == 0);
        assert(SubChunkArena::class_for(16 * 1024 + 1, gran) == 1);
        assert(SubChunkArena::class_for(1024 * 1024, gran) == 6);
        assert(SubChunkArena::class_for(1024 * 1024 + 1, gran) == -1);

        int page = -1, slot = -1;
        uint64_t va = 0;
        assert(!a.try_alloc_existing(0, page, slot, va));
        assert(a.add_page(0, gran, 0x10000000ULL, 42ULL, page, slot, va));
        assert(page == 0 && slot == 0 && va == 0x10000000ULL);
        int page2 = -1, slot2 = -1;
        uint64_t va2 = 0;
        assert(a.try_alloc_existing(0, page2, slot2, va2));
        assert(page2 == 0 && slot2 == 1 && va2 == 0x10000000ULL + (16ULL << 10));
        uint64_t fva = 0, fh = 0;
        assert(!a.free_slot(page2, slot2, fva, fh));
        assert(a.free_slot(page, slot, fva, fh));
        assert(fva == 0x10000000ULL && fh == 42ULL);
    }
    {
        const std::vector<size_t> items = {300000, 700000, 1200000, 400000};
        std::vector<size_t> offs;
        size_t chunks = 0;
        const size_t tot_bytes = pack_prefix_layout(items, gran, offs, chunks);
        assert(offs.size() == items.size());
        assert(chunks >= 2 && tot_bytes == chunks * gran);
        for (size_t i = 0; i < items.size(); ++i) {
            assert((offs[i] & 255u) == 0u);
            assert(offs[i] + items[i] <= tot_bytes);
        }
    }
    std::printf("[PASS] test_subarena_and_pool_regressions\n");
}

int main() {
    test_twin_vmm_split();
    test_interleaved_twin_order();
    test_subarena_and_pool_regressions();
    std::printf("ALL ds4_kv_subarena_test CHECKS PASSED!\n");
    return 0;
}
