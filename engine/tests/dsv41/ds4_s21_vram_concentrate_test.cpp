// Cleanroom Wave S21 Track 1 unit tests:
//   - DS4_CPU_EXP_CONCENTRATE env parser (default 0, modes 1 and 2)
//   - 4-tier FSG classification across full 40-layer multi-pass 4-group topology
//   - Mode 1 (min-victim): 37/40 (92.5%) full 384/384 layers + 9 multi-layer FSG spans (27L),
//     exact per-member TP=2 budget fit, min_vram_floor preservation for tail borrowing
//   - Mode 2 (non-FSG min-mass): identical 9 FSG spans (27L), strictly lower CPU routing mass,
//     and tighter asymmetric TP twin balance
//   - Multi-victim spill (tight VRAM / 7-GPU scenario) + floor->0 extreme-deficit budget safety
//   - Zero/null routing profile fallback & zero-deficit surplus group no-op
//   - Slab OOM-trim victim priority (already-partial -> non-FSG -> trunk -> MTP)
// Zero GPU required.

#include "ds4_vram_s21.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int g_fail = 0;

#define EXPECT_TRUE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fail; \
    } \
} while (0)

// Build realistic deterministic power-law routing profile for 40 layers x 384 experts.
std::vector<uint32_t> make_powerlaw_profile(int nl, int n_exp) {
    std::vector<uint32_t> p(static_cast<size_t>(nl) * static_cast<size_t>(n_exp), 0u);
    for (int il = 0; il < nl; ++il) {
        const double alpha = 1.6 + 0.02 * static_cast<double>(il % 10);
        for (int e = 0; e < n_exp; ++e) {
            const int rank = (e * 17 + il * 31) % n_exp;
            const double w = 100000.0 / std::pow(static_cast<double>(rank + 1), alpha);
            p[static_cast<size_t>(il) * static_cast<size_t>(n_exp) + static_cast<size_t>(e)] =
                static_cast<uint32_t>(std::max(1.0, std::round(w)));
        }
    }
    return p;
}

bool is_dsv41_non_fsg(int il) {
    // Engram: {1, 14}; kv_src: {2, 8, 14, 20}; ix_src: {2, 8, 14, 20, 24, 28, 32, 36}
    return il == 1 || il == 2 || il == 8 || il == 14 || il == 20 ||
           il == 24 || il == 28 || il == 32 || il == 36;
}

void test_env_parser_and_cold_cum() {
    using namespace strata::ds4::vram_s21;
    EXPECT_TRUE(parse_concentrate_mode(nullptr) == 0);
    EXPECT_TRUE(parse_concentrate_mode("") == 0);
    EXPECT_TRUE(parse_concentrate_mode("0") == 0);
    EXPECT_TRUE(parse_concentrate_mode("-1") == 0);
    EXPECT_TRUE(parse_concentrate_mode("1") == 1);
    EXPECT_TRUE(parse_concentrate_mode("2") == 2);
    EXPECT_TRUE(parse_concentrate_mode("9") == 2);

    // Null / all-zero profile falls back cleanly to uniform mass.
    const auto u_null = build_cold_cum(nullptr, 4);
    EXPECT_TRUE(u_null.size() == 5u);
    EXPECT_TRUE(std::abs(u_null[0] - 0.0) < 1e-12);
    EXPECT_TRUE(std::abs(u_null[2] - 0.5) < 1e-12);
    EXPECT_TRUE(std::abs(u_null[4] - 1.0) < 1e-12);

    const uint32_t zeros[4] = {0, 0, 0, 0};
    const auto u_zero = build_cold_cum(zeros, 4);
    EXPECT_TRUE(std::abs(u_zero[1] - 0.25) < 1e-12);
    EXPECT_TRUE(std::abs(u_zero[3] - 0.75) < 1e-12);

    // Non-uniform sorted cumulative sums.
    const uint32_t counts[4] = {50, 10, 30, 10};
    const auto cc = build_cold_cum(counts, 4);
    EXPECT_TRUE(std::abs(cc[0] - 0.0) < 1e-12);
    EXPECT_TRUE(std::abs(cc[1] - 0.10) < 1e-12);
    EXPECT_TRUE(std::abs(cc[2] - 0.20) < 1e-12);
    EXPECT_TRUE(std::abs(cc[3] - 0.50) < 1e-12);
    EXPECT_TRUE(std::abs(cc[4] - 1.00) < 1e-12);
}

void test_4tier_fsg_classification() {
    using namespace strata::ds4::vram_s21;
    // Group 0 in 5,5,5,6,6@0,3@1,6@2,4@3:
    //   pass 0: L0 (iso -> T1), L1 (eg -> T0), L2 (kv+ix -> T0), L3 (bdry -> T2), L4 (bdry -> T2)
    //   pass 1: L21 (bdry -> T2), L22 (int -> T3), L23 (bdry -> T2), L24 (ix -> T0), L25 (bdry -> T2), L26 (bdry -> T2)
    const int ils[11] = {0, 1, 2, 3, 4, 21, 22, 23, 24, 25, 26};
    const int exp_t[11] = {1, 0, 0, 2, 2, 2, 3, 2, 0, 2, 2};
    std::vector<ConcLayerInput> g0;
    for (int il : ils) {
        ConcLayerInput ci;
        ci.il = il;
        ci.pass = (il < 21) ? 0 : 1;
        ci.n_exp = 384;
        ci.non_fsg = is_dsv41_non_fsg(il);
        g0.push_back(ci);
    }
    const auto tiers = classify_fsg_tiers(g0);
    EXPECT_TRUE(tiers.size() == 11u);
    for (size_t i = 0; i < 11u; ++i) {
        EXPECT_TRUE(tiers[i] == exp_t[i]);
    }
}

void test_40layer_mode1_vs_mode2_and_fsg_spans() {
    using namespace strata::ds4::vram_s21;
    constexpr int kNL = 40;
    constexpr int kExp = 384;
    const auto prof = make_powerlaw_profile(kNL, kExp);

    // 5,5,5,6,6@0,3@1,6@2,4@3 group & pass assignment with realistic TP=2 5/9 vs 4/9 frot skew.
    const std::vector<std::vector<int>> grp_ils = {
        {0, 1, 2, 3, 4, 21, 22, 23, 24, 25, 26},   // P0 (11L)
        {5, 6, 7, 8, 9, 27, 28, 29},               // P1 (8L)
        {10, 11, 12, 13, 14, 30, 31, 32, 33, 34, 35}, // P2 (11L)
        {15, 16, 17, 18, 19, 20, 36, 37, 38, 39},  // P3 (10L, surplus)
    };
    // Fractional deficit matching 80, 105, 120, 0 CPU experts across groups 0..3.
    const double keep_frac[4] = {
        (11.0 * 384.0 - 80.0) / (11.0 * 384.0),
        (8.0 * 384.0 - 105.0) / (8.0 * 384.0),
        (11.0 * 384.0 - 120.0) / (11.0 * 384.0),
        1.05,   // surplus -> 0 evictions
    };
    const int borrow_floor[4] = {31, 37, 30, 30};

    auto run_all = [&](int mode, FsgStats& out_fsg, double& out_mass_sum, int& out_partial, int& out_cpu) {
        std::vector<FsgLayerSummary> all_sum;
        out_mass_sum = 0.0;
        out_partial = 0;
        out_cpu = 0;
        for (int gi = 0; gi < 4; ++gi) {
            std::vector<ConcLayerInput> cin;
            double full0 = 0.0, full1 = 0.0;
            for (size_t idx = 0; idx < grp_ils[static_cast<size_t>(gi)].size(); ++idx) {
                const int il = grp_ils[static_cast<size_t>(gi)][idx];
                ConcLayerInput ci;
                ci.il = il;
                ci.pass = (il < 21) ? 0 : 1;
                ci.n_exp = kExp;
                ci.non_fsg = is_dsv41_non_fsg(il);
                const double base_b = (il % 4 == 0) ? 8.0e6 : 7.2e6;
                const bool r0 = ((idx + static_cast<size_t>(gi)) % 2u == 0u);
                const double u0 = base_b * (r0 ? (5.0 / 9.0) : (4.0 / 9.0));
                const double u1 = base_b * (r0 ? (4.0 / 9.0) : (5.0 / 9.0));
                ci.unit = {u0, u1};
                ci.cold_cum = build_cold_cum(prof.data() + static_cast<size_t>(il) * kExp, kExp);
                full0 += u0 * kExp;
                full1 += u1 * kExp;
                cin.push_back(std::move(ci));
            }
            const std::vector<double> rem = {full0 * keep_frac[gi], full1 * keep_frac[gi]};
            const auto res = concentrate_group_experts(cin, rem, borrow_floor[gi], mode);
            EXPECT_TRUE(res.mem_used[0] <= rem[0] + 1e-5);
            EXPECT_TRUE(res.mem_used[1] <= rem[1] + 1e-5);
            if (gi == 3) {
                EXPECT_TRUE(res.total_evicted == 0);
                EXPECT_TRUE(res.partial_layers == 0);
            }
            for (size_t i = 0; i < cin.size(); ++i) {
                EXPECT_TRUE(res.n_vram[i] >= borrow_floor[gi]);
                EXPECT_TRUE(res.n_vram[i] <= kExp);
                if (res.n_vram[i] < kExp) {
                    // Every victim in this deficit regime must be Tier 0 (non-FSG).
                    EXPECT_TRUE(cin[i].non_fsg);
                }
                all_sum.push_back({cin[i].il, gi, cin[i].pass, cin[i].non_fsg, res.n_vram[i] == kExp});
            }
            out_mass_sum += res.est_cpu_mass_sum;
            out_partial += res.partial_layers;
            out_cpu += res.total_evicted;
        }
        out_fsg = compute_fsg_stats(all_sum);
    };

    FsgStats st1{}, st2{};
    double mass1 = 0.0, mass2 = 0.0;
    int part1 = 0, part2 = 0, cpu1 = 0, cpu2 = 0;
    run_all(1, st1, mass1, part1, cpu1);
    run_all(2, st2, mass2, part2, cpu2);

    // Mode 1: strictly 1 victim per deficit pair -> 37/40 full VRAM layers, 9 FSG spans (27 layers).
    EXPECT_TRUE(st1.full_trunk == 37);
    EXPECT_TRUE(st1.total_trunk == 40);
    EXPECT_TRUE(part1 == 3);
    EXPECT_TRUE(st1.multi_spans == 9);
    EXPECT_TRUE(st1.multi_span_layers == 27);

    // Mode 2: identical 9 FSG spans (27 layers), strictly lower CPU routing mass than Mode 1.
    EXPECT_TRUE(st2.multi_spans == 9);
    EXPECT_TRUE(st2.multi_span_layers == 27);
    EXPECT_TRUE(mass2 < mass1);
    EXPECT_TRUE(cpu2 <= cpu1);
}

void test_heavy_deficit_spill_and_floor_fallback() {
    using namespace strata::ds4::vram_s21;
    // 5-layer group: L0 (iso T1), L1 (eg T0), L2 (kv+ix T0), L3 (bdry T2), L4 (bdry T2)
    const int ils[5] = {0, 1, 2, 3, 4};
    std::vector<ConcLayerInput> cin;
    for (int il : ils) {
        ConcLayerInput ci;
        ci.il = il;
        ci.pass = 0;
        ci.n_exp = 100;
        ci.non_fsg = (il == 1 || il == 2);
        ci.unit = {1.0e6, 1.0e6};
        ci.cold_cum = build_cold_cum(nullptr, 100);
        cin.push_back(std::move(ci));
    }

    // Deficit = 160 experts (each layer has 100, floor = 30 -> 1 victim holds at most 70 evictions).
    // Must drain L1 & L2 down to floor=30 (140 evicted), then spill remaining 20 to T1 (L0),
    // leaving FSG span [L3, L4] 100% intact (100/100)!
    {
        const std::vector<double> rem = {340.0e6, 340.0e6};
        const auto res = concentrate_group_experts(cin, rem, 30, 1);
        EXPECT_TRUE(res.mem_used[0] <= rem[0] + 1e-6);
        EXPECT_TRUE(res.n_vram[1] == 30 && res.n_vram[2] == 30);
        EXPECT_TRUE(res.n_vram[0] == 80);
        EXPECT_TRUE(res.n_vram[3] == 100 && res.n_vram[4] == 100);
        EXPECT_TRUE(res.total_evicted == 160);
    }

    // Extreme deficit: budget holds only 80 experts total (< 5 * floor=30 = 150).
    // Must gracefully drop floor->0 so mem_used <= rem still holds strictly!
    {
        const std::vector<double> rem = {80.0e6, 80.0e6};
        const auto res = concentrate_group_experts(cin, rem, 30, 1);
        EXPECT_TRUE(res.mem_used[0] <= rem[0] + 1e-6);
        EXPECT_TRUE(res.mem_used[1] <= rem[1] + 1e-6);
        int sum_v = 0;
        for (int v : res.n_vram) {
            EXPECT_TRUE(v >= 0 && v <= 100);
            sum_v += v;
        }
        EXPECT_TRUE(sum_v == 80);
    }
}

void test_slab_trim_victim_priority() {
    using namespace strata::ds4::vram_s21;
    // Pass 0: prefer already-partial trunk layer over full FSG layer even if full layer has larger nm_main.
    {
        std::vector<SlabTrimCand> cs = {
            {3, false, false, false, 358},  // full FSG
            {24, false, true, true, 270},   // already-partial non-FSG victim
            {40, true, false, true, 128},   // MTP
        };
        EXPECT_TRUE(pick_slab_trim_victim(cs, 4) == 24);
    }
    // Pass 1: if no partial trunk exists, prefer non-FSG trunk over FSG trunk.
    {
        std::vector<SlabTrimCand> cs = {
            {3, false, false, false, 358},
            {24, false, false, true, 350},
            {40, true, false, true, 128},
        };
        EXPECT_TRUE(pick_slab_trim_victim(cs, 4) == 24);
    }
    // Pass 2: if all partial/non-FSG are <= min_main (4), fall back to FSG trunk before MTP.
    {
        std::vector<SlabTrimCand> cs = {
            {3, false, false, false, 10},
            {24, false, true, true, 4},
            {40, true, false, true, 128},
        };
        EXPECT_TRUE(pick_slab_trim_victim(cs, 4) == 3);
    }
    // Pass 3: MTP fallback when all trunk layers are <= min_main.
    {
        std::vector<SlabTrimCand> cs = {
            {3, false, false, false, 4},
            {40, true, false, true, 20},
        };
        EXPECT_TRUE(pick_slab_trim_victim(cs, 4) == 40);
    }
    // Returns -1 when nothing exceeds min_main.
    {
        std::vector<SlabTrimCand> cs = {{3, false, true, true, 4}, {40, true, false, true, 4}};
        EXPECT_TRUE(pick_slab_trim_victim(cs, 4) == -1);
    }
}

}   // namespace

int main() {
    test_env_parser_and_cold_cum();
    test_4tier_fsg_classification();
    test_40layer_mode1_vs_mode2_and_fsg_spans();
    test_heavy_deficit_spill_and_floor_fallback();
    test_slab_trim_victim_priority();
    if (g_fail == 0) {
        std::printf("ds4_s21_vram_concentrate_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "ds4_s21_vram_concentrate_test: %d FAILED\n", g_fail);
    return 1;
}
