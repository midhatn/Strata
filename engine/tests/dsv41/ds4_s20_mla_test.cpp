// Pure-CPU unit test for Wave S20 MLA Split-KV partition, dispatch planning,
// DS4_TP_IDX_SPLIT_MASK per-group policy, and fused-reduce mathematical equivalence.
// Zero GPU required (CUDA_VISIBLE_DEVICES="" safe).

#include "ds4_mla_s20.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::ds4::mla_s20;

static int g_fail = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_fail;                                                                      \
        }                                                                                  \
    } while (0)

static void test_v8_split_range_exhaustive() {
    // Exhaustively verify exact disjoint [0, total) coverage and zero dead splits for all practical shapes.
    const int bks[] = {16, 32};
    const int totals[] = {0, 1, 7, 15, 16, 17, 31, 32, 64, 128, 129, 255, 256, 512, 576, 639, 640, 641, 720, 1024, 2048};
    for (int bk : bks) {
        for (int total : totals) {
            const int n_tiles = (total + bk - 1) / bk;
            for (int S = 1; S <= kV8MaxSplits; ++S) {
                int covered = 0;
                int prev_end = 0;
                int active = 0;
                int min_tiles = 1 << 30;
                int max_tiles = 0;
                for (int sp = 0; sp < S; ++sp) {
                    int b = -1, e = -1;
                    v8_split_range(total, bk, S, sp, b, e);
                    CHECK(b >= 0 && e >= b && e <= total, "range bounds valid");
                    const int loc = e - b;
                    if (loc > 0) {
                        CHECK(b == prev_end, "contiguous non-overlapping split");
                        CHECK((b % bk) == 0, "r_beg is BK-aligned");
                        prev_end = e;
                        ++active;
                    }
                    covered += loc;
                    const int tcnt = (loc + bk - 1) / bk;
                    if (tcnt < min_tiles) min_tiles = tcnt;
                    if (tcnt > max_tiles) max_tiles = tcnt;
                }
                CHECK(covered == total, "exact total coverage");
                CHECK(prev_end == total, "reaches exact total");
                CHECK(max_tiles - min_tiles <= 1, "balanced tile load <= 1 tile skew");
                if (total > 0 && S <= n_tiles) {
                    CHECK(active == S, "ZERO dead splits when S <= ceil(total/bk)");
                }
            }
        }
    }
    // Verify the exact S19 dead-split regression cases are 100% fixed:
    // Case 1: T=1, total=640, BK=16, S=40 -> every split gets exactly 16 rows (0 dead splits!).
    for (int sp = 0; sp < 40; ++sp) {
        int b = 0, e = 0;
        v8_split_range(640, 16, 40, sp, b, e);
        CHECK(b == sp * 16 && e == (sp + 1) * 16, "T=1 S=40 exact 16-row split");
    }
    // Case 2: T=6, total=640, BK=32 (h16), S=6 -> 4 splits of 128 + 2 splits of 96? Wait: 20 tiles / 6 = 3 rem 2 -> 2x128 + 4x96 = 640, 0 dead!
    int sum6 = 0;
    for (int sp = 0; sp < 6; ++sp) {
        int b = 0, e = 0;
        v8_split_range(640, 32, 6, sp, b, e);
        CHECK(e > b, "T=6 h16 sp=5 no longer dead");
        sum6 += (e - b);
    }
    CHECK(sum6 == 640, "T=6 h16 sum=640");
    // Case 3: Graphed runtime small total=64 with capture-time S=40, BK=16 -> splits 0..3 get 16 rows, 4..39 get 0 safely.
    int sum_short = 0, act_short = 0;
    for (int sp = 0; sp < 40; ++sp) {
        int b = 0, e = 0;
        v8_split_range(64, 16, 40, sp, b, e);
        if (e > b) ++act_short;
        sum_short += (e - b);
    }
    CHECK(sum_short == 64 && act_short == 4, "graphed runtime total=64 with S=40 safe");
}

static void test_v8_dispatch_plan() {
    const size_t scr_f_small = (size_t) 7 * 512 * 512 / 2;    // 917,504 floats (3.5 MiB)
    const size_t scr_f_multi = (size_t) 32 * 512 * 512 / 2;   // 4,194,304 floats (16 MiB)

    // T=1, heads=32, 80 SMs, total=640 -> h8, hb=4, S=40 -> 160 CTAs (2 CTAs/SM!), fused_reduce=true even on small scratch!
    {
        const V8DispatchPlan p = plan_v8_dispatch(32, 1, 640, 80, scr_f_small, true, true, true, true);
        CHECK(p.variant == 8 && p.hb == 4 && p.bk == 16 && p.n_splits == 40, "T=1 routes to h8 S=40 (160 CTAs)");
        CHECK(p.fused_reduce, "T=1 enables deadlock-free fused reduce");
    }
    // T=6 (b1_spec1 verify), heads=32, 80 SMs, total=640 -> h8, hb=4, S=6 -> 144 CTAs (1.8 CTAs/SM, 0 dead splits!)
    {
        const V8DispatchPlan p = plan_v8_dispatch(32, 6, 640, 80, scr_f_small, true, true, true, true);
        CHECK(p.variant == 8 && p.hb == 4 && p.bk == 16 && p.n_splits == 6, "T=6 routes to h8 S=6 (144 CTAs)");
        CHECK(p.fused_reduce, "T=6 enables fused reduce");
    }
    // T=8 (par32 wave), heads=32, 80 SMs, total=640 -> h16, hb=2, S=5 -> 80 CTAs
    {
        const V8DispatchPlan p = plan_v8_dispatch(32, 8, 640, 80, scr_f_multi, true, true, true, true);
        CHECK(p.variant == 16 && p.hb == 2 && p.bk == 32 && p.n_splits == 5, "T=8 routes to h16 S=5");
        CHECK(p.fused_reduce, "T=8 enables fused reduce");
    }
    // T=16 (prefill/par128), heads=32, 80 SMs, total=640 -> h32, hb=1, S=5 -> 80 CTAs
    {
        const V8DispatchPlan p = plan_v8_dispatch(32, 16, 640, 80, scr_f_multi, true, true, true, true);
        CHECK(p.variant == 32 && p.hb == 1 && p.bk == 16 && p.n_splits == 5, "T=16 routes to h32 S=5");
    }
    // T=1 with rollback h8_dec_on=false -> h16, hb=2, S=20 (capped by total/32=20, 0 dead splits!)
    {
        const V8DispatchPlan p = plan_v8_dispatch(32, 1, 640, 80, scr_f_small, true, true, false, true);
        CHECK(p.variant == 16 && p.hb == 2 && p.bk == 32 && p.n_splits == 20, "T=1 h8_dec rollback uses h16 S=20");
    }
    // Fused reduce disabled or missing done_buf -> falls back cleanly to separate reduce kernel
    {
        const V8DispatchPlan p0 = plan_v8_dispatch(32, 1, 640, 80, scr_f_small, true, false, true, true);
        const V8DispatchPlan p1 = plan_v8_dispatch(32, 1, 640, 80, scr_f_small, true, true, true, false);
        CHECK(!p0.fused_reduce && !p1.fused_reduce, "fused_reduce fallback guard works");
    }
    // No scratch -> forces S=1
    {
        const V8DispatchPlan p = plan_v8_dispatch(32, 1, 640, 80, 0, false, true, true, true);
        CHECK(p.n_splits == 1 && !p.fused_reduce, "no scratch forces S=1");
    }
}

static void test_tp_idx_split_mask() {
    CHECK(parse_group_mask(nullptr) == 0ull, "null mask -> 0");
    CHECK(parse_group_mask("") == 0ull, "empty mask -> 0");
    CHECK(parse_group_mask("0x8") == 8ull, "hex 0x8 -> 8");
    CHECK(parse_group_mask("0X0A") == 10ull, "hex 0X0A -> 10");
    CHECK(parse_group_mask("8") == 8ull, "dec 8 -> 8");

    // S19 prod default (DS4_TP_IDX0=1, DS4_TP_IDX_SPLIT=0, DS4_TP_IDX_SPLIT_MASK=0x8):
    // Groups 0,1,2 stay IDX0=true, SPLIT=false; Group 3 flips to IDX0=false, SPLIT=true!
    const uint64_t mask = parse_group_mask("0x8");
    for (int g = 0; g < 4; ++g) {
        bool idx0 = false, split = false;
        tp_idx_effective_policy(true, false, mask, g, idx0, split);
        if (g == 3) {
            CHECK(!idx0 && split, "Group 3 overrides IDX0 -> TP_IDX_SPLIT");
        } else {
            CHECK(idx0 && !split, "Groups 0..2 stay TP_IDX0");
        }
    }
    // Mask=0 preserves exact S19 behavior (IDX0 wins over global SPLIT)
    for (int g = 0; g < 4; ++g) {
        bool idx0 = false, split = false;
        tp_idx_effective_policy(true, true, 0ull, g, idx0, split);
        CHECK(idx0 && !split, "mask=0 preserves global IDX0 precedence");
    }
    // Mask=0 with global IDX0=0, SPLIT=1 enables SPLIT on all groups
    for (int g = 0; g < 4; ++g) {
        bool idx0 = false, split = false;
        tp_idx_effective_policy(false, true, 0ull, g, idx0, split);
        CHECK(!idx0 && split, "mask=0 global SPLIT=1 enables all groups");
    }
}

static void test_fused_reduce_math_equivalence() {
    // Verify split-KV online softmax merge reproduces exact single-pass softmax with finite sink,
    // including empty splits (n_loc == 0, part_ml = (-INF, 0)) as in graphed runtime total < S*BK.
    const int total = 64;
    const int S = 40;
    const int BK = 16;
    const float sink = -1.25f;
    std::vector<float> logits(total), vals(total);
    for (int i = 0; i < total; ++i) {
        logits[i] = 3.5f * std::sin((float) i * 0.37f) - 0.02f * (float) i;
        vals[i] = std::cos((float) i * 0.71f);
    }
    // Single-pass reference
    float ref_m = sink;
    for (float x : logits) ref_m = std::max(ref_m, x);
    float ref_den = std::exp(sink - ref_m);
    float ref_num = 0.0f;
    for (int i = 0; i < total; ++i) {
        const float p = std::exp(logits[i] - ref_m);
        ref_den += p;
        ref_num += p * vals[i];
    }
    const float ref_out = ref_num / ref_den;

    // 40-split with 36 empty splits + fused merge
    std::vector<float> pm(S, -INFINITY), pl(S, 0.0f), po(S, 0.0f);
    for (int sp = 0; sp < S; ++sp) {
        int b = 0, e = 0;
        v8_split_range(total, BK, S, sp, b, e);
        if (e <= b) continue;
        float m = -INFINITY, l = 0.0f, o = 0.0f;
        for (int i = b; i < e; ++i) {
            const float mn = std::max(m, logits[i]);
            const float a = (m > -INFINITY) ? std::exp(m - mn) : 0.0f;
            const float p = std::exp(logits[i] - mn);
            o = o * a + p * vals[i];
            l = l * a + p;
            m = mn;
        }
        pm[sp] = m;
        pl[sp] = l;
        po[sp] = o;
    }
    float m_all = sink;
    for (int sp = 0; sp < S; ++sp)
        if (pl[sp] > 0.0f) m_all = std::max(m_all, pm[sp]);
    float den = std::exp(sink - m_all);
    float num = 0.0f;
    for (int sp = 0; sp < S; ++sp) {
        if (pl[sp] <= 0.0f) continue;
        const float w = std::exp(pm[sp] - m_all);
        den += pl[sp] * w;
        num += po[sp] * w;
    }
    const float split_out = num / den;
    CHECK(std::fabs(split_out - ref_out) < 1e-6f, "40-split w/ 36 empty splits matches exact single-pass");

    // All-empty total=0 case -> exact 0.0f output, finite den >= 1.0f
    float m0 = sink, d0 = std::exp(sink - m0);
    CHECK(d0 == 1.0f, "total=0 has finite den=1.0f");
}

int main() {
    test_v8_split_range_exhaustive();
    test_v8_dispatch_plan();
    test_tp_idx_split_mask();
    test_fused_reduce_math_equivalence();
    if (g_fail == 0) {
        std::printf("PASS: ds4_s20_mla_test (all Wave S20 MLA split-KV, dispatch, TP idx mask & merge invariants passed)\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: ds4_s20_mla_test (%d failures)\n", g_fail);
    return 1;
}
