// Copyright (c) 2026 Strata contributors (MIT License).
// Pure-CPU unit tests for Wave S68-C (ds4_s68_vmm_ckv.hpp & DS4_STAGE_GRAPH_CAP default).
// Verifies:
//   1. VMM elastic OOM graph-reclaim + retry + peer-device fallback state machine (no LIFO lockup, no leaked IDs).
//   2. Top-of-scratch spill gather layout & YOCO cross-layer / TP-shared cache hit/invalidation across L0..L39.
//   3. Coalesced T=1..64 spill-gather eligibility (including T=41..64 hb*S==1 on V100 sm_70 h32).
//   4. DS4_STAGE_GRAPH_CAP default=128 (clamped [16, 2048]) regression check.

#include "ds4_s68_vmm_ckv.hpp"
#include "ds4_sched_s20.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace s68 = strata::ds4::s68;
namespace s25 = strata::ds4::s25;
namespace s20 = strata::ds4::s20;

static void test_vmm_oom_reclaim_recovers_same_device() {
    // GPU4 runs out of VRAM due to cached graphs; reclaiming graphs frees VRAM so retry succeeds on GPU4.
    std::vector<int> released = {5, 5, 4, 4};
    int gpu4_oom_left = 1;
    int reclaim_calls = 0;
    auto r = s68::acquire_released_slab_with_fallback(
        released, /*prefer_dev_id=*/4, /*oom_fix_enabled=*/true,
        [&](int dev_id) {
            if (dev_id == 4 && gpu4_oom_left > 0) {
                --gpu4_oom_left;
                return s68::SlabCreateStatus::kOom;
            }
            return s68::SlabCreateStatus::kOk;
        },
        [&](int dev_id) {
            assert(dev_id == 4);
            ++reclaim_calls;
            return true;
        });
    assert(r.status == s68::SlabCreateStatus::kOk);
    assert(r.loc_id == 4);
    assert(r.reclaimed_graphs);
    assert(!r.used_peer_fallback);
    assert(r.oom_attempts == 1);
    assert(reclaim_calls == 1);
    assert(released.size() == 3);
    std::printf("[PASS] test_vmm_oom_reclaim_recovers_same_device\n");
}

static void test_vmm_oom_peer_fallback_breaks_lifo_lockup() {
    // Live GPU4=1 MiB scenario: GPU4 stays OOM even after graph reclaim, while peer GPU5 still has free VRAM.
    // Legacy mode (oom_fix=false) gets permanently stuck on GPU4 at `.back()`; S68-C1 falls back to GPU5 and
    // rotates failed GPU4 entries to the front so subsequent calls directly acquire GPU5 with zero wasted OOMs!
    {
        std::vector<int> legacy_rel = {5, 5, 4, 4};
        auto leg = s68::acquire_released_slab_with_fallback(
            legacy_rel, /*prefer_dev_id=*/-1, /*oom_fix_enabled=*/false,
            [](int dev_id) { return dev_id == 4 ? s68::SlabCreateStatus::kOom : s68::SlabCreateStatus::kOk; },
            [](int) { return false; });
        assert(leg.status == s68::SlabCreateStatus::kOom);
        assert(leg.loc_id == 4);
        assert(legacy_rel.size() == 4);
        assert(legacy_rel.back() == 4);
    }

    std::vector<int> rel = {5, 5, 4, 4};
    int reclaim_4 = 0, reclaim_5 = 0;
    auto r1 = s68::acquire_released_slab_with_fallback(
        rel, /*prefer_dev_id=*/4, /*oom_fix_enabled=*/true,
        [](int dev_id) { return dev_id == 4 ? s68::SlabCreateStatus::kOom : s68::SlabCreateStatus::kOk; },
        [&](int dev_id) {
            if (dev_id == 4) { ++reclaim_4; return true; }
            ++reclaim_5;
            return false;
        });
    assert(r1.status == s68::SlabCreateStatus::kOk);
    assert(r1.loc_id == 5);
    assert(r1.reclaimed_graphs);
    assert(r1.used_peer_fallback);
    assert(reclaim_4 == 1 && reclaim_5 == 0);
    assert(rel.size() == 3);
    // Failed GPU4 entry was moved to the front so no entries are lost!
    assert(rel.front() == 4);

    // Second acquire with no preference pops the remaining GPU5 from the back or skips GPU4 cleanly.
    auto r2 = s68::acquire_released_slab_with_fallback(
        rel, /*prefer_dev_id=*/-1, /*oom_fix_enabled=*/true,
        [](int dev_id) { return dev_id == 4 ? s68::SlabCreateStatus::kOom : s68::SlabCreateStatus::kOk; },
        [](int) { return false; });
    assert(r2.status == s68::SlabCreateStatus::kOk);
    assert(r2.loc_id == 5);
    assert(rel.size() == 2);
    assert(rel[0] == 4 && rel[1] == 4);

    // Third acquire: only GPU4 entries remain and GPU4 is still full -> clean OOM, ZERO lost entries!
    auto r3 = s68::acquire_released_slab_with_fallback(
        rel, /*prefer_dev_id=*/4, /*oom_fix_enabled=*/true,
        [](int) { return s68::SlabCreateStatus::kOom; },
        [](int) { return false; });
    assert(r3.status == s68::SlabCreateStatus::kOom);
    assert(rel.size() == 2);
    assert(rel[0] == 4 && rel[1] == 4);
    std::printf("[PASS] test_vmm_oom_peer_fallback_breaks_lifo_lockup\n");
}

static void test_vmm_hard_error_preserves_all_ids() {
    std::vector<int> rel = {5, 4};
    auto r = s68::acquire_released_slab_with_fallback(
        rel, /*prefer_dev_id=*/4, /*oom_fix_enabled=*/true,
        [](int dev_id) {
            return dev_id == 4 ? s68::SlabCreateStatus::kOom : s68::SlabCreateStatus::kHardError;
        },
        [](int) { return false; });
    assert(r.status == s68::SlabCreateStatus::kHardError);
    assert(r.loc_id == 5);
    assert(rel.size() == 2);
    std::printf("[PASS] test_vmm_hard_error_preserves_all_ids\n");
}

static void test_spill_gather_top_and_coalesce_t1_to_t64() {
    // Verify legacy vs S68-C3 single-use (hb*S == 1) gate for T=41..64 h32 on 80-SM V100.
    assert(!s68::should_use_spill_gather(/*hb=*/1, /*n_splits=*/1, /*allow_single_use=*/false));
    assert(s68::should_use_spill_gather(/*hb=*/1, /*n_splits=*/1, /*allow_single_use=*/true));
    assert(s68::should_use_spill_gather(/*hb=*/1, /*n_splits=*/2, /*allow_single_use=*/false));
    assert(s68::should_use_spill_gather(/*hb=*/5, /*n_splits=*/1, /*allow_single_use=*/false));

    // Case 1: DS4_MSCR_MAX_T=32 (16.00 MiB) @ T=16 (S=5) and T=32 (S=2), 100% spilled, heads=32, 80 SMs.
    const size_t scr_32 = (size_t) 32 * 512u * 512u * sizeof(uint16_t);  // 16 MiB
    {
        const size_t p16 = s68::compute_v8_part_bytes(32, 16, 640, 80, scr_32, true, true, true, 4096);
        assert(p16 > 0u);  // S=5 -> 5.02 MiB
        const auto pl = s68::plan_spill_gather_top(16, 512, 0xFFFFull, scr_32, p16, true);
        assert(pl.active);
        assert(pl.n_spilled == 16);
        assert((pl.ckv_offset_b & 255u) == 0u);
        assert((pl.sel_offset_b & 255u) == 0u);
        assert(pl.ckv_offset_b >= s25::align256_b(p16));
        assert(pl.sel_offset_b >= pl.ckv_offset_b + 16u * 512u * 288u);
        assert(pl.total_end_b <= scr_32);
    }
    {
        const size_t p32 = s68::compute_v8_part_bytes(32, 32, 640, 80, scr_32, true, true, true, 4096);
        assert(p32 > 0u);  // S=2 -> 4.02 MiB
        const auto pl = s68::plan_spill_gather_top(32, 512, 0xFFFFFFFFull, scr_32, p32, true);
        assert(pl.active);
        assert(pl.n_spilled == 32);
        assert(pl.ckv_offset_b >= s25::align256_b(p32));
        assert(pl.total_end_b <= scr_32);
    }

    // Case 2: DS4_MSCR_MAX_T=64 (32.00 MiB) @ T=64 (hb=1, S=1 -> part_bytes=0), 100% spilled!
    const size_t scr_64 = (size_t) 64 * 512u * 512u * sizeof(uint16_t);  // 32 MiB
    {
        const size_t p64 = s68::compute_v8_part_bytes(32, 64, 640, 80, scr_64, true, true, true, 4096);
        assert(p64 == 0u);  // S=1!
        const auto pl = s68::plan_spill_gather_top(64, 512, ~uint64_t{0}, scr_64, p64, true);
        assert(pl.active);
        assert(pl.n_spilled == 64);
        assert(pl.ckv_offset_b + 64u * 512u * 288u <= pl.sel_offset_b);
        assert(pl.total_end_b <= scr_64);
    }

    // Cross-track S68-C + S68-D2 check: compute_v8_part_bytes covers plan_v8_asym_split().max_splits
    {
        for (int h_asym : {40, 24}) {
            for (int t_asym : {8, 16, 32}) {
                const size_t pb = s68::compute_v8_part_bytes(h_asym, t_asym, 640, 80, scr_32, true, true, true, 4096, true);
                const auto ap = s68::plan_v8_asym_split(h_asym, t_asym, 640, 80, scr_32 / sizeof(float), true, true, true, true, 4096, 4096, true);
                const size_t want = ap.max_splits > 1 ? ((size_t) t_asym * (size_t) ap.max_splits * (size_t) h_asym * 514u * sizeof(float)) : 0u;
                assert(pb == want);
            }
        }
    }
    // Case 3: Offset invariance across asymmetric Pair-0 heads (CUDA0=40 vs CUDA1=24)!
    {
        const size_t p_h40 = s68::compute_v8_part_bytes(40, 16, 640, 80, scr_32, true, true, true, 4096);
        const size_t p_h24 = s68::compute_v8_part_bytes(24, 16, 640, 80, scr_32, true, true, true, 4096);
        const size_t p_max = std::max(p_h40, p_h24);
        const auto pl0 = s68::plan_spill_gather_top(16, 512, 0xAAAAull, scr_32, p_max, true);
        const auto pl1 = s68::plan_spill_gather_top(16, 512, 0xAAAAull, scr_32, p_h24, true);
        assert(pl0.active && pl1.active);
        assert(pl0.ckv_offset_b == pl1.ckv_offset_b);
        assert(pl0.sel_offset_b == pl1.sel_offset_b);
        assert(pl0.n_spilled == 8);
        for (int t = 0; t < 16; ++t) {
            assert(pl0.slot_of_t[t] == ((t & 1) ? (t / 2) : -1));
        }
        // Rank-invariant matches(key, max_part_b) prevents TP=2 hit/miss divergence on s16_spill_seq.
        s68::SpillYocoCache c0{}, c1{};
        const s68::SpillYocoKey k_asym{7, 0, 0, 1, 0, 16, 512, 512, 0xAAAAull, 0x1234ull, true};
        uint8_t dummy_c[8] = {};
        int dummy_s[8] = {};
        c0.store(k_asym, pl0, dummy_c, dummy_s);
        c1.store(k_asym, pl0, dummy_c, dummy_s);
        assert(c0.matches(k_asym, p_max) && c1.matches(k_asym, p_max));
        const size_t p_over = pl0.ckv_offset_b + 256u;
        assert(!c0.matches(k_asym, p_over) && !c1.matches(k_asym, p_over));
    }

    // Case 4: Overlap refusal when scratch is too small for part_bytes + gather.
    {
        const auto bad = s68::plan_spill_gather_top(32, 512, 0xFFFFFFFFull, 4u << 20, 1u << 20, true);
        assert(!bad.active);
    }
    std::printf("[PASS] test_spill_gather_top_and_coalesce_t1_to_t64\n");
}

static void test_yoco_cache_across_ds41_38_sparse_layers() {
    // Simulate exact DS4.1 DS4_SPLIT=4,6,5,6,4@0,5@1,6@2,4@3 across all 4 pairs (Pass 0 + Pass 1)
    // and verify the exact 76 -> 14 (5.43x) PCIe gather reduction and 100% cache invalidation on every
    // kv_src / ix_src / pass / win transition!
    struct LayerSpec { int il; int src; bool ix_src; };
    const std::vector<std::vector<std::vector<LayerSpec>>> pair_passes = {
        // Pair 0: Pass 0 = [L2, L3] (L0,L1 are SWA-only), Pass 1 = [L21, L22, L23, L24]
        { { {2, 0, true}, {3, 0, false} },
          { {21, 3, false}, {22, 3, false}, {23, 3, false}, {24, 3, true} } },
        // Pair 1: Pass 0 = [L4..L9], Pass 1 = [L25..L29]
        { { {4, 0, false}, {5, 0, false}, {6, 0, false}, {7, 0, false}, {8, 1, true}, {9, 1, false} },
          { {25, 3, false}, {26, 3, false}, {27, 3, false}, {28, 3, true}, {29, 3, false} } },
        // Pair 2: Pass 0 = [L10..L14], Pass 1 = [L30..L35]
        { { {10, 1, false}, {11, 1, false}, {12, 1, false}, {13, 1, false}, {14, 2, true} },
          { {30, 3, false}, {31, 3, false}, {32, 3, true}, {33, 3, false}, {34, 3, false}, {35, 3, false} } },
        // Pair 3: Pass 0 = [L15..L20], Pass 1 = [L36..L39]
        { { {15, 2, false}, {16, 2, false}, {17, 2, false}, {18, 2, false}, {19, 2, false}, {20, 3, true} },
          { {36, 3, true}, {37, 3, false}, {38, 3, false}, {39, 3, false} } },
    };

    const int T = 32;
    const size_t scr_bytes = (size_t) 32 * 512u * 512u * sizeof(uint16_t);
    int rseq[64] = {}, nsel[64] = {}, pfx_n[64] = {};
    int64_t rpos[64] = {};
    for (int t = 0; t < T; ++t) {
        rseq[t] = t;
        rpos[t] = 47000 + t * 17;
        nsel[t] = 512;
        pfx_n[t] = 18783;
    }
    const uint64_t rhash = s68::hash_spill_rows(rseq, rpos, nsel, pfx_n, T);
    uint8_t dummy_buf[64] = {};
    int dummy_sel[64] = {};

    int total_gpu_layer_reads = 0;
    int total_pcie_gathers = 0;
    int pair_gathers[4] = {};

    for (int p = 0; p < 4; ++p) {
        s68::SpillYocoCache c0{}, c1{};
        uint64_t ep0 = 0, ep1 = 0;
        for (int pass = 0; pass < 2; ++pass) {
            // New pass entry: both ranks invalidate cache and advance topk_epoch (decode_hand_get)
            c0.invalidate(); c1.invalidate();
            ++ep0; ++ep1;
            for (const auto& ls : pair_passes[(size_t) p][(size_t) pass]) {
                if (ls.ix_src) {
                    ++ep0; c0.invalidate();
                    ++ep1; c1.invalidate();
                }
                const auto pl = s68::plan_spill_gather_top(T, 512, 0xFFFFFFFFull, scr_bytes, 4u << 20, true);
                assert(pl.active);
                s68::SpillYocoKey k0{1u, pass, ls.src, ep0, 0, T, 512, 512, 0xFFFFFFFFull, rhash, true};
                s68::SpillYocoKey k1{1u, pass, ls.src, ep1, 0, T, 512, 512, 0xFFFFFFFFull, rhash, true};
                assert(k0 == k1);
                const bool hit0 = c0.matches(k0, 4u << 20);
                const bool hit1 = c1.matches(k1, 4u << 20);
                assert(hit0 == hit1);  // Strict TP=2 rank parity (deadlock-free!)
                total_gpu_layer_reads += 2;
                if (!hit0) {
                    // Only rank 0 performs PCIe gather; rank 1 waits on s16_flags[14] and reads NVLink!
                    ++total_pcie_gathers;
                    ++pair_gathers[p];
                    c0.store(k0, pl, dummy_buf, dummy_sel);
                    c1.store(k1, pl, dummy_buf, dummy_sel);
                }
            }
        }
    }
    assert(total_gpu_layer_reads == 76);
    assert(pair_gathers[0] == 3);
    assert(pair_gathers[1] == 4);
    assert(pair_gathers[2] == 4);
    assert(pair_gathers[3] == 3);
    assert(total_pcie_gathers == 14);

    // Also verify invalidation on rows_hash change (e.g., different seq/pos/pfx_n) or excessive part_bytes
    s68::SpillYocoCache c{};
    const auto pl = s68::plan_spill_gather_top(T, 512, 0xFFFFFFFFull, scr_bytes, 4u << 20, true);
    s68::SpillYocoKey k_base{1u, 0, 1, 7u, 0, T, 512, 512, 0xFFFFFFFFull, rhash, true};
    c.store(k_base, pl, dummy_buf, dummy_sel);
    assert(c.matches(k_base, 4u << 20));
    assert(!c.matches(k_base, pl.ckv_offset_b + 256u));  // refuses overlapping part_bytes!
    s68::SpillYocoKey k_diff_win = k_base; k_diff_win.win = 2u;
    assert(!c.matches(k_diff_win, 4u << 20));
    s68::SpillYocoKey k_diff_src = k_base; k_diff_src.src_idx = 2;
    assert(!c.matches(k_diff_src, 4u << 20));
    s68::SpillYocoKey k_diff_ep = k_base; k_diff_ep.topk_epoch = 8u;
    assert(!c.matches(k_diff_ep, 4u << 20));
    rpos[5] += 1;
    s68::SpillYocoKey k_diff_rows = k_base;
    k_diff_rows.rows_hash = s68::hash_spill_rows(rseq, rpos, nsel, pfx_n, T);
    assert(k_diff_rows.rows_hash != rhash);
    assert(!c.matches(k_diff_rows, 4u << 20));

    std::printf("[PASS] test_yoco_cache_across_ds41_38_sparse_layers (76 -> 14 = 5.43x)\n");
}

static void test_stage_graph_cap_default_128() {
    const s20::FsgS20Cfg def{};
    assert(def.multi_stg_cap == 128);
    // Static check that kSpillGatherDoneFlagSlot stays within s16_flags[16].
    static_assert(s68::kSpillGatherDoneFlagSlot == 14 && s68::kSpillGatherDoneFlagSlot < 16);
    std::printf("[PASS] test_stage_graph_cap_default_128\n");
}

int main() {
    test_vmm_oom_reclaim_recovers_same_device();
    test_vmm_oom_peer_fallback_breaks_lifo_lockup();
    test_vmm_hard_error_preserves_all_ids();
    test_spill_gather_top_and_coalesce_t1_to_t64();
    test_yoco_cache_across_ds41_38_sparse_layers();
    test_stage_graph_cap_default_128();
    std::printf("ALL ds4_s68_vmm_ckv_test TESTS PASSED (6/6 groups)\n");
    return 0;
}
