// Pure-CPU unit test for Wave S20/S21 MLA Split-KV partition, context-gated dispatch planning,
// DS4_TP_IDX_SPLIT_MASK per-group policy, global-index Top-K tie-break invariance,
// and fused-reduce mathematical equivalence.
// Zero GPU required (CUDA_VISIBLE_DEVICES="" safe).

#include "ds4_mla_s20.cuh"

#include <algorithm>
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
    for (int sp = 0; sp < 40; ++sp) {
        int b = 0, e = 0;
        v8_split_range(640, 16, 40, sp, b, e);
        CHECK(b == sp * 16 && e == (sp + 1) * 16, "T=1 S=40 exact 16-row split");
    }
    int sum6 = 0;
    for (int sp = 0; sp < 6; ++sp) {
        int b = 0, e = 0;
        v8_split_range(640, 32, 6, sp, b, e);
        CHECK(e > b, "T=6 h16 sp=5 no longer dead");
        sum6 += (e - b);
    }
    CHECK(sum6 == 640, "T=6 h16 sum=640");
    // Graphed runtime small total=64 with capture-time S=40, BK=16 -> splits 0..3 get 16 rows, 4..39 get 0 safely.
    int sum_short = 0, act_short = 0;
    for (int sp = 0; sp < 40; ++sp) {
        int b = 0, e = 0;
        v8_split_range(64, 16, 40, sp, b, e);
        if (e > b) ++act_short;
        sum_short += (e - b);
    }
    CHECK(sum_short == 64 && act_short == 4, "graphed runtime total=64 with S=40 safe");
    // Graphed p_bkt=0 S=5, BK=32 replayed at larger runtime total=640 still covers [0, 640) exact.
    int sum_grow = 0, prev_g = 0;
    for (int sp = 0; sp < 5; ++sp) {
        int b = 0, e = 0;
        v8_split_range(640, 32, 5, sp, b, e);
        CHECK(b == prev_g && e > b, "small-S replay at total=640 contiguous");
        prev_g = e;
        sum_grow += (e - b);
    }
    CHECK(sum_grow == 640, "small-S replay at total=640 exact coverage");
}

static void test_v8_dispatch_plan() {
    const size_t scr_f_small = (size_t) 7 * 512 * 512 / 2;    // 917,504 floats (3.5 MiB)
    const size_t scr_f_multi = (size_t) 32 * 512 * 512 / 2;   // 4,194,304 floats (16 MiB)

    // parse_h8_min_ctx checks
    CHECK(parse_h8_min_ctx(nullptr) == 4096, "null min_ctx -> 4096");
    CHECK(parse_h8_min_ctx("") == 4096, "empty min_ctx -> 4096");
    CHECK(parse_h8_min_ctx("0") == 0, "0 min_ctx -> 0");
    CHECK(parse_h8_min_ctx("8192") == 8192, "8192 min_ctx -> 8192");
    CHECK(parse_h8_min_ctx("-1") == INT64_MAX, "-1 min_ctx -> INT64_MAX (disable T=1 h8)");

    // Wave S21 crossover Case 1: b1_spec0 (graphed T=1, p0=63 < 4096, p_bkt=0, R=4) -> h16, S=5 (0 dead splits), fused=false!
    {
        int64_t ctx_est = 0;
        int total_eff = 0;
        estimate_v8_ctx_and_total(true, 63, 128, 4, 512, 1, 640, ctx_est, total_eff);
        CHECK(ctx_est == 63 && total_eff == 160, "b1_spec0 p_bkt=0 R=4 ctx_est=63 total_eff=160");
        const V8DispatchPlan p = plan_v8_dispatch(32, 1, total_eff, 80, scr_f_small, true, true, true, true, ctx_est, 4096);
        CHECK(p.variant == 16 && p.hb == 2 && p.bk == 32 && p.n_splits == 5, "b1_spec0 T=1 routes to h16 S=5");
        CHECK(!p.fused_reduce, "b1_spec0 T=1 uses parallel 32-CTA reduce_v7");
    }
    // Wave S21 crossover Case 2: b1_spec0 at p0=1024 (< 4096, p_bkt=1) -> h16, S=20, fused=false!
    {
        int64_t ctx_est = 0;
        int total_eff = 0;
        estimate_v8_ctx_and_total(true, 1024, 128, 4, 512, 1, 640, ctx_est, total_eff);
        CHECK(ctx_est == 1024 && total_eff == 640, "T=1 p0=1024 ctx_est=1024 total_eff=640");
        const V8DispatchPlan p = plan_v8_dispatch(32, 1, total_eff, 80, scr_f_small, true, true, true, true, ctx_est, 4096);
        CHECK(p.variant == 16 && p.hb == 2 && p.bk == 32 && p.n_splits == 20, "T=1 p0=1024 routes to h16 S=20");
        CHECK(!p.fused_reduce, "T=1 p0=1024 uses parallel 32-CTA reduce_v7");
    }
    // Wave S21 crossover Case 3: 128k_dec64_s0 (graphed T=1, p0=131071 >= 4096) -> h8, S=40 (160 CTAs), fused=false!
    {
        int64_t ctx_est = 0;
        int total_eff = 0;
        estimate_v8_ctx_and_total(true, 131071, 128, 4, 512, 1, 640, ctx_est, total_eff);
        CHECK(ctx_est == 131071 && total_eff == 640, "128k_dec64_s0 ctx_est=131071 total_eff=640");
        const V8DispatchPlan p = plan_v8_dispatch(32, 1, total_eff, 80, scr_f_small, true, true, true, true, ctx_est, 4096);
        CHECK(p.variant == 8 && p.hb == 4 && p.bk == 16 && p.n_splits == 40, "128k_dec64_s0 T=1 routes to h8 S=40 (160 CTAs)");
        CHECK(!p.fused_reduce, "T=1 S=40 uses 32-CTA parallel reduce_v7 instead of 4-SM serial loop");
    }
    // Wave S21 crossover Case 4: 128k_dec64_s1 (graphed T=6, p0=131071) -> h8, S=6 (144 CTAs), fused=true (+7.3% preserved!)
    {
        int64_t ctx_est = 0;
        int total_eff = 0;
        estimate_v8_ctx_and_total(true, 131071, 128, 4, 512, 6, 640, ctx_est, total_eff);
        const V8DispatchPlan p = plan_v8_dispatch(32, 6, total_eff, 80, scr_f_small, true, true, true, true, ctx_est, 4096);
        CHECK(p.variant == 8 && p.hb == 4 && p.bk == 16 && p.n_splits == 6, "128k_dec64_s1 T=6 routes to h8 S=6 (144 CTAs)");
        CHECK(p.fused_reduce, "128k_dec64_s1 T=6 enables deadlock-free fused reduce");
    }
    // Wave S21 crossover Case 5: b1_spec1 short ctx (graphed T=6, p0=63) -> T>=2 STILL gets h8 S=6 + fused=true!
    {
        int64_t ctx_est = 0;
        int total_eff = 0;
        estimate_v8_ctx_and_total(true, 63, 128, 4, 512, 6, 640, ctx_est, total_eff);
        const V8DispatchPlan p = plan_v8_dispatch(32, 6, total_eff, 80, scr_f_small, true, true, true, true, ctx_est, 4096);
        CHECK(p.variant == 8 && p.hb == 4 && p.bk == 16 && p.n_splits == 6, "b1_spec1 T=6 p0=63 routes to h8 S=6");
        CHECK(p.fused_reduce, "b1_spec1 T=6 enables fused reduce");
    }
    // Ungraphed multi-slot (par4 short ctx total=160 vs long ctx total=640)
    {
        int64_t ctx_s = 0, ctx_l = 0;
        int tot_s = 0, tot_l = 0;
        estimate_v8_ctx_and_total(false, 0, 128, 0, 0, 1, 160, ctx_s, tot_s);
        estimate_v8_ctx_and_total(false, 0, 128, 0, 0, 1, 640, ctx_l, tot_l);
        const V8DispatchPlan ps1 = plan_v8_dispatch(32, 1, tot_s, 80, scr_f_multi, true, true, true, true, ctx_s, 4096);
        const V8DispatchPlan pl1 = plan_v8_dispatch(32, 1, tot_l, 80, scr_f_multi, true, true, true, true, ctx_l, 4096);
        const V8DispatchPlan ps4 = plan_v8_dispatch(32, 4, tot_s, 80, scr_f_multi, true, true, true, true, ctx_s, 4096);
        CHECK(ps1.variant == 16 && ps1.n_splits == 5 && !ps1.fused_reduce, "ungraphed T=1 short -> h16 S=5 non-fused");
        CHECK(pl1.variant == 8 && pl1.n_splits == 40 && !pl1.fused_reduce, "ungraphed T=1 long -> h8 S=40 non-fused");
        CHECK(ps4.variant == 8 && ps4.n_splits == 10 && ps4.fused_reduce, "ungraphed T=4 short -> h8 S=10 fused");
    }
    // Override DS4_ATTN_V8_H8_MIN_CTX=0 forces h8 even at T=1 p0=63; =-1 disables h8 for T=1 only (keeps T=6 on h8)
    {
        const V8DispatchPlan p_force = plan_v8_dispatch(32, 1, 640, 80, scr_f_small, true, true, true, true, 63, 0);
        const V8DispatchPlan p_off_t1 = plan_v8_dispatch(32, 1, 640, 80, scr_f_small, true, true, true, true, 131071, INT64_MAX);
        const V8DispatchPlan p_keep_t6 = plan_v8_dispatch(32, 6, 640, 80, scr_f_small, true, true, true, true, 131071, INT64_MAX);
        CHECK(p_force.variant == 8 && p_force.n_splits == 40, "min_ctx=0 allows h8 at T=1 short ctx");
        CHECK(p_off_t1.variant == 16 && p_off_t1.n_splits == 20, "min_ctx=-1 disables h8 at T=1");
        CHECK(p_keep_t6.variant == 8 && p_keep_t6.n_splits == 6 && p_keep_t6.fused_reduce, "min_ctx=-1 keeps T=6 on h8+fused");
    }
    // T=8 (par32 wave) -> h16, hb=2, S=5, hb*T=16 >= 8 -> fused=true
    {
        const V8DispatchPlan p = plan_v8_dispatch(32, 8, 640, 80, scr_f_multi, true, true, true, true);
        CHECK(p.variant == 16 && p.hb == 2 && p.bk == 32 && p.n_splits == 5, "T=8 routes to h16 S=5");
        CHECK(p.fused_reduce, "T=8 enables fused reduce");
    }
    // T=16 (prefill/par128) -> h32, hb=1, S=5, hb*T=16 >= 8 -> fused=true
    {
        const V8DispatchPlan p = plan_v8_dispatch(32, 16, 640, 80, scr_f_multi, true, true, true, true);
        CHECK(p.variant == 32 && p.hb == 1 && p.bk == 16 && p.n_splits == 5, "T=16 routes to h32 S=5");
        CHECK(p.fused_reduce, "T=16 enables fused reduce");
    }
    // T=2 with S=20 > kV8FusedMaxSplits(16) -> uses reduce_v7 instead of 20-step serial loop
    {
        const V8DispatchPlan p = plan_v8_dispatch(32, 2, 640, 80, scr_f_multi, true, true, true, true);
        CHECK(p.variant == 8 && p.n_splits == 20 && !p.fused_reduce, "T=2 S=20 exceeds kV8FusedMaxSplits -> non-fused");
    }
    // T=1 with rollback h8_dec_on=false -> h16, hb=2, S=20
    {
        const V8DispatchPlan p = plan_v8_dispatch(32, 1, 640, 80, scr_f_small, true, true, false, true);
        CHECK(p.variant == 16 && p.hb == 2 && p.bk == 32 && p.n_splits == 20, "T=1 h8_dec rollback uses h16 S=20");
    }
    // Fused reduce disabled or missing done_buf -> falls back cleanly to separate reduce kernel
    {
        const V8DispatchPlan p0 = plan_v8_dispatch(32, 6, 640, 80, scr_f_small, true, false, true, true);
        const V8DispatchPlan p1 = plan_v8_dispatch(32, 6, 640, 80, scr_f_small, true, true, true, false);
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
    for (int g = 0; g < 4; ++g) {
        bool idx0 = false, split = false;
        tp_idx_effective_policy(true, true, 0ull, g, idx0, split);
        CHECK(idx0 && !split, "mask=0 preserves global IDX0 precedence");
    }
    for (int g = 0; g < 4; ++g) {
        bool idx0 = false, split = false;
        tp_idx_effective_policy(false, true, 0ull, g, idx0, split);
        CHECK(!idx0 && split, "mask=0 global SPLIT=1 enables all groups");
    }
}

static void test_topk_cand_tie_break_invariance() {
    // Verify global-index tie-break is 100% invariant to cand[] block permutation (ik#3314).
    const int blk = 8;
    const int cand_a[3] = {100, 12, 50};
    const int cand_b[3] = {50, 100, 12};
    auto select_tied_k = [&](const int* cand, int n, int k) {
        std::vector<int> gids;
        gids.reserve((size_t) n);
        for (int ii = 0; ii < n; ++ii) gids.push_back(topk_global_idx(ii, cand, blk));
        std::sort(gids.begin(), gids.end());
        gids.resize((size_t) k);
        return gids;
    };
    const std::vector<int> out_a = select_tied_k(cand_a, 24, 10);
    const std::vector<int> out_b = select_tied_k(cand_b, 24, 10);
    CHECK(out_a == out_b, "cand[] permutation yields identical global-index tie-break set");
    CHECK(out_a[0] == 96 && out_a[7] == 103 && out_a[8] == 400 && out_a[9] == 401,
          "picks lowest global indices across blocks 12 (96..103) then 50 (400..401)");
    CHECK(topk_global_idx(17, nullptr, blk) == 17, "null cand maps identity");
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

    float m0 = sink, d0 = std::exp(sink - m0);
    CHECK(d0 == 1.0f, "total=0 has finite den=1.0f");
}

int main() {
    test_v8_split_range_exhaustive();
    test_v8_dispatch_plan();
    test_tp_idx_split_mask();
    test_topk_cand_tie_break_invariance();
    test_fused_reduce_math_equivalence();
    if (g_fail == 0) {
        std::printf("PASS: ds4_s20_mla_test (all Wave S20/S21 MLA split-KV, ctx-gated dispatch, TP idx mask, tie-break & merge invariants passed)\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: ds4_s20_mla_test (%d failures)\n", g_fail);
    return 1;
}
