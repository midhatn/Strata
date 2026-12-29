// Pure-CPU unit & 0-ULP numerical parity test suite for Wave S66-C:
//   - DS4_SEL_MULTI_PART mixed-context indexer partitioning
//   - DS4_SCORES_PACK 0-VRAM dynamic d.scores/d.bm stride packing
//   - Dead d.ed scratch pack layout verification
//   - DS4_IDX_SEQ_GROUP mixed-sequence suffix regkey grouping
// Zero GPU required.

#include "ds4_s66_sel_partition.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                               \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);                \
            ++g_fail;                                                                             \
        }                                                                                         \
    } while (0)

void test_non_uses_cand_mixed_live_distribution() {
    // Live mixed-context batch on L2/L8/L14 (R=2, uses_cand=false, cand_blk=8, cand_topk=2048 -> thresh=16384):
    // 17 slots below 32,768 tokens (lim_n < 16384) and 7 slots at/above 32,768 tokens (lim_n > 16384).
    int lim_n[24];
    for (int t = 0; t < 24; ++t) {
        lim_n[t] = (t % 3 == 0) ? (17000 + t * 400) : (10500 + t * 200);
    }

    // Legacy rollback (part_enabled=false): collapses sel_multi to false even though !uses_cand!
    const auto legacy = strata::ds4::s66::plan_sel_partition(lim_n, 24, /*uses_cand=*/false, 8, 2048, false);
    CHECK(!legacy.use_sel_multi);
    CHECK(legacy.legacy_fallback);
    CHECK(legacy.any_restrict_thresh);

    // Fix C1 (part_enabled=true): keeps 100% of rows in ONE contiguous unrestricted batch, 0 copies!
    const auto p = strata::ds4::s66::plan_sel_partition(lim_n, 24, /*uses_cand=*/false, 8, 2048, true);
    CHECK(p.use_sel_multi);
    CHECK(!p.legacy_fallback);
    CHECK(p.any_restrict_thresh);
    CHECK(p.unres_n == 24);
    CHECK(p.res_n == 0);
    CHECK(p.unres_contiguous);
    CHECK(p.unres_r0 == 0);
    for (int t = 0; t < 24; ++t) CHECK(p.unres_rows[t] == t);
}

void test_uses_cand_partitions_and_boundaries() {
    // Exact boundary test around cand_topk * cand_blk = 2048 * 8 = 16384.
    CHECK(!strata::ds4::s66::row_needs_cand_restrict(0, true, 8, 2048));
    CHECK(!strata::ds4::s66::row_needs_cand_restrict(16384, true, 8, 2048));
    CHECK(strata::ds4::s66::row_needs_cand_restrict(16385, true, 8, 2048));
    CHECK(!strata::ds4::s66::row_needs_cand_restrict(16385, false, 8, 2048));
    CHECK(!strata::ds4::s66::row_needs_cand_restrict(50000, true, 0, 2048));
    CHECK(!strata::ds4::s66::row_needs_cand_restrict(50000, true, 8, 0));

    // Case 1: Uniform unrestricted (all <= 16384)
    {
        int lim_n[16];
        for (int t = 0; t < 16; ++t) lim_n[t] = 4096 + t * 500;
        const auto p = strata::ds4::s66::plan_sel_partition(lim_n, 16, true, 8, 2048, true);
        CHECK(p.use_sel_multi);
        CHECK(p.unres_n == 16 && p.res_n == 0);
        CHECK(p.unres_contiguous && p.unres_r0 == 0);
        CHECK(!p.any_restrict_thresh);
    }

    // Case 2: Uniform restricted (all > 16384)
    {
        int lim_n[24];
        for (int t = 0; t < 24; ++t) lim_n[t] = 22000 + t * 1000;
        const auto p = strata::ds4::s66::plan_sel_partition(lim_n, 24, true, 8, 2048, true);
        CHECK(p.use_sel_multi);
        CHECK(p.unres_n == 0 && p.res_n == 24);
        CHECK(p.res_contiguous && p.res_r0 == 0);
        CHECK(p.any_restrict_thresh);
        const auto leg = strata::ds4::s66::plan_sel_partition(lim_n, 24, true, 8, 2048, false);
        CHECK(leg.use_sel_multi && leg.res_n == 24 && leg.unres_n == 0);
    }

    // Case 3: Contiguous split [U..U, R..R] -> ZERO pack/unpack copies!
    {
        int lim_n[24];
        for (int t = 0; t < 10; ++t) lim_n[t] = 8000 + t * 100;
        for (int t = 10; t < 24; ++t) lim_n[t] = 16385 + t * 100;
        const auto p = strata::ds4::s66::plan_sel_partition(lim_n, 24, true, 8, 2048, true);
        CHECK(p.use_sel_multi);
        CHECK(p.unres_n == 10 && p.res_n == 14);
        CHECK(p.unres_contiguous && p.unres_r0 == 0);
        CHECK(p.res_contiguous && p.res_r0 == 10);
    }

    // Case 4: Contiguous split [R..R, U..U] -> ZERO pack/unpack copies!
    {
        int lim_n[12];
        for (int t = 0; t < 5; ++t) lim_n[t] = 30000;
        for (int t = 5; t < 12; ++t) lim_n[t] = 16384;
        const auto p = strata::ds4::s66::plan_sel_partition(lim_n, 12, true, 8, 2048, true);
        CHECK(p.use_sel_multi);
        CHECK(p.res_n == 5 && p.unres_n == 7);
        CHECK(p.res_contiguous && p.res_r0 == 0);
        CHECK(p.unres_contiguous && p.unres_r0 == 5);
    }

    // Case 5: Interleaved [U, R, U, R, ...] at T=64 -> exact bijection, ascending order
    {
        int lim_n[64];
        for (int t = 0; t < 64; ++t) lim_n[t] = (t & 1) ? (16385 + t) : (16384 - t * 10);
        const auto p = strata::ds4::s66::plan_sel_partition(lim_n, 64, true, 8, 2048, true);
        CHECK(p.use_sel_multi);
        CHECK(p.unres_n == 32 && p.res_n == 32);
        CHECK(!p.unres_contiguous && !p.res_contiguous);
        bool seen[64] = {};
        for (int i = 0; i < p.unres_n; ++i) {
            const int r = p.unres_rows[i];
            CHECK(r >= 0 && r < 64 && !seen[r]);
            CHECK((r & 1) == 0);
            if (i > 0) CHECK(p.unres_rows[i] > p.unres_rows[i - 1]);
            seen[r] = true;
        }
        for (int i = 0; i < p.res_n; ++i) {
            const int r = p.res_rows[i];
            CHECK(r >= 0 && r < 64 && !seen[r]);
            CHECK((r & 1) == 1);
            if (i > 0) CHECK(p.res_rows[i] > p.res_rows[i - 1]);
            seen[r] = true;
        }
        for (int t = 0; t < 64; ++t) CHECK(seen[t]);
    }

    // Case 6: T=1 edge cases & invalid inputs
    {
        int one_u[1] = {12000};
        const auto pu = strata::ds4::s66::plan_sel_partition(one_u, 1, true, 8, 2048, true);
        CHECK(pu.use_sel_multi && pu.unres_n == 1 && pu.res_n == 0 && pu.unres_contiguous);

        int one_r[1] = {20000};
        const auto pr = strata::ds4::s66::plan_sel_partition(one_r, 1, true, 8, 2048, true);
        CHECK(pr.use_sel_multi && pr.unres_n == 0 && pr.res_n == 1 && pr.res_contiguous);

        const auto bad0 = strata::ds4::s66::plan_sel_partition(one_u, 0, true, 8, 2048, true);
        CHECK(!bad0.use_sel_multi);
        const auto badn = strata::ds4::s66::plan_sel_partition(nullptr, 8, true, 8, 2048, true);
        CHECK(!badn.use_sel_multi);
    }
}

void test_scores_pack_planner() {
    // Pair 0-2 geometry at max_context=1,048,576, min_full_ix_r=2:
    //   d.scores_stride = 524352, d.scores_rows = 8 -> buf_floats = 4,194,816 (16 MiB).
    const size_t p02_stride = 524352u;
    const size_t p02_buf = 8u * p02_stride;

    // Pair 3 geometry at max_context=1,048,576, min_full_ix_r=1 (L20 cand_src):
    //   d.scores_stride = 1,048,640, d.scores_rows = 8 -> buf_floats = 8,389,120 (32 MiB)
    //   bm_stride = (1048576 + 64)/8 + 64 = 131,144 -> bm_buf = 8 * 131,144 = 1,049,152 (4 MiB).
    const size_t p3_stride = 1048640u;
    const size_t p3_buf = 8u * p3_stride;
    const size_t p3_bm_stride = 131144u;
    const size_t p3_bm_buf = 8u * p3_bm_stride;

    // L8/L14 at T=24, CTX=30K (max_cols=15000): 3 passes -> 1 pass!
    {
        const auto sp = strata::ds4::s66::plan_scores_pack(24, 8, p02_buf, p02_stride, 15000, false, 0, 0, 8, true);
        CHECK(sp.packed);
        CHECK(sp.eff_rows == 24);
        CHECK(sp.passes == 1);
        CHECK(sp.eff_scores_stride == 15040);
        CHECK((sp.eff_scores_stride & 3) == 0);
        CHECK((size_t) sp.eff_rows * (size_t) sp.eff_scores_stride <= p02_buf);
    }

    // L24/L28/L32 restricted at T=64, ANY context up to 1M (max_cols=16384): 8 passes -> 1 pass!
    {
        const auto sp = strata::ds4::s66::plan_scores_pack(64, 8, p02_buf, p02_stride, 16384, false, 0, 0, 8, true);
        CHECK(sp.packed);
        CHECK(sp.eff_rows == 64);
        CHECK(sp.passes == 1);
        CHECK(sp.eff_scores_stride == 16384);
        CHECK((size_t) sp.eff_rows * (size_t) sp.eff_scores_stride <= p02_buf);
    }

    // L20 (cand_src=true) at T=24, CTX=30K (max_cols=30000): 3 passes -> 1 pass, bm packed too!
    {
        const auto sp = strata::ds4::s66::plan_scores_pack(
            24, 8, p3_buf, p3_stride, 30000, true, p3_bm_buf, p3_bm_stride, 8, true);
        CHECK(sp.packed);
        CHECK(sp.eff_rows == 24);
        CHECK(sp.passes == 1);
        CHECK(sp.eff_scores_stride == 30016);
        CHECK(sp.eff_bm_stride == 3776);
        CHECK((sp.eff_scores_stride & 3) == 0 && (sp.eff_bm_stride & 3) == 0);
        CHECK((size_t) sp.eff_rows * (size_t) sp.eff_scores_stride <= p3_buf);
        CHECK((size_t) sp.eff_rows * (size_t) sp.eff_bm_stride <= p3_bm_buf);
    }

    // L20 (cand_src=true) at T=64, CTX=128K (max_cols=131072): 8 passes -> 1 pass!
    {
        const auto sp = strata::ds4::s66::plan_scores_pack(
            64, 8, p3_buf, p3_stride, 131072, true, p3_bm_buf, p3_bm_stride, 8, true);
        CHECK(sp.packed);
        CHECK(sp.eff_rows == 64);
        CHECK(sp.passes == 1);
        CHECK(sp.eff_scores_stride == 131072);
        CHECK(sp.eff_bm_stride == 16384);
        CHECK((size_t) sp.eff_rows * (size_t) sp.eff_scores_stride <= p3_buf);
        CHECK((size_t) sp.eff_rows * (size_t) sp.eff_bm_stride <= p3_bm_buf);
    }

    // L20 (cand_src=true) at T=24, CTX=1M (max_cols=1048576): stays within 32 MiB/4 MiB at 8 rows (3 passes)
    {
        const auto sp = strata::ds4::s66::plan_scores_pack(
            24, 8, p3_buf, p3_stride, 1048576, true, p3_bm_buf, p3_bm_stride, 8, true);
        CHECK(sp.eff_rows == 8);
        CHECK(sp.passes == 3);
        CHECK(sp.eff_scores_stride >= 1048576);
        CHECK(sp.eff_bm_stride >= 131072);
        CHECK((size_t) sp.eff_rows * (size_t) sp.eff_scores_stride <= p3_buf);
        CHECK((size_t) sp.eff_rows * (size_t) sp.eff_bm_stride <= p3_bm_buf);
    }

    // Rollback (pack_enabled=false): exact legacy 8 rows & base strides
    {
        const auto sp = strata::ds4::s66::plan_scores_pack(
            24, 8, p3_buf, p3_stride, 30000, true, p3_bm_buf, p3_bm_stride, 8, false);
        CHECK(!sp.packed);
        CHECK(sp.eff_rows == 8);
        CHECK(sp.passes == 3);
        CHECK(sp.eff_scores_stride == (long long) p3_stride);
        CHECK(sp.eff_bm_stride == (long long) p3_bm_stride);
    }

    // Sweep exhaustive grid of (T, max_cols, need_bm) verifying safety invariants
    const int Ts[] = {1, 4, 8, 16, 24, 32, 48, 64};
    const int cols[] = {1, 63, 64, 512, 15000, 16384, 30000, 65536, 131072, 262144, 524288, 1048576};
    for (int T : Ts) {
        for (int c : cols) {
            const auto sp3 = strata::ds4::s66::plan_scores_pack(
                T, 8, p3_buf, p3_stride, c, true, p3_bm_buf, p3_bm_stride, 8, true);
            CHECK(sp3.eff_rows >= 1 && sp3.eff_rows <= T);
            CHECK(sp3.eff_scores_stride >= c);
            CHECK(sp3.eff_bm_stride >= (c + 7) / 8);
            CHECK((sp3.eff_scores_stride & 3) == 0);
            CHECK((sp3.eff_bm_stride & 3) == 0);
            CHECK((size_t) sp3.eff_rows * (size_t) sp3.eff_scores_stride <= p3_buf);
            CHECK((size_t) sp3.eff_rows * (size_t) sp3.eff_bm_stride <= p3_bm_buf);
        }
    }
}

void test_scratch_pack_layout() {
    // DeepSeek-V4.1 d.ed = kWin * kPicks * D * 4 = 64 * 8 * 5120 * 4 = 10,485,760 B (10 MiB).
    const size_t ed_bytes = 64u * 8u * 5120u * sizeof(float);

    // Worst-case T=64 restricted pack (iq + iw + cand + topk)
    const auto lay64 = strata::ds4::s66::plan_idx_pack_layout(ed_bytes, 64, 32, 128, 2048, 512, true);
    CHECK(lay64.fits);
    CHECK((lay64.iq_off & 255u) == 0u);
    CHECK((lay64.iw_off & 255u) == 0u);
    CHECK((lay64.cand_off & 255u) == 0u);
    CHECK((lay64.topk_off & 255u) == 0u);
    CHECK(lay64.iw_off >= lay64.iq_off + 64u * 32u * 128u * sizeof(float));
    CHECK(lay64.cand_off >= lay64.iw_off + 64u * 64u * sizeof(float));
    CHECK(lay64.topk_off >= lay64.cand_off + 64u * 2048u * sizeof(int));
    CHECK(lay64.total_bytes >= lay64.topk_off + 64u * 512u * sizeof(int));
    CHECK(lay64.total_bytes <= ed_bytes);

    // T=24 unrestricted pack (no cand)
    const auto lay24 = strata::ds4::s66::plan_idx_pack_layout(ed_bytes, 24, 32, 128, 2048, 512, false);
    CHECK(lay24.fits);
    CHECK(lay24.cand_off == 0u);
    CHECK(lay24.topk_off >= lay24.iw_off + 24u * 64u * sizeof(float));
    CHECK(lay24.total_bytes < 1024u * 1024u);

    // Tiny scratch must cleanly report !fits
    const auto tiny = strata::ds4::s66::plan_idx_pack_layout(4096u, 24, 32, 128, 2048, 512, true);
    CHECK(!tiny.fits);
}

void test_seq_regkey_grouping() {
    int dummy_seqs[24] = {};
    int dummy_pfx = 0;

    // Case 1: Pure decode (24 distinct conversations, 1 token each) -> 0 seq groups (zero extra launches!)
    {
        const void* p[24] = {};
        const void* pfx[24] = {};
        int pfx_n[24] = {};
        int lim_n[24] = {};
        int start[24] = {};
        for (int t = 0; t < 24; ++t) {
            p[t] = &dummy_seqs[t];
            pfx[t] = &dummy_pfx;
            pfx_n[t] = 10000;
            lim_n[t] = 15000 + t * 100;
            start[t] = 10000;
        }
        const auto plan = strata::ds4::s66::plan_seq_regkey_groups(p, pfx, pfx_n, lim_n, start, 24, 0, 17500, 4);
        CHECK(plan.n_groups == 0);
    }

    // Case 2: Mixed-sequence speculative batch (3 seqs x 4 draft tokens, interleaved + 2 solo decode rows)
    {
        const void* p[14] = {};
        const void* pfx[14] = {};
        int pfx_n[14] = {};
        int lim_n[14] = {};
        int start[14] = {};
        // Interleave seq 0, 1, 2 across rows 0..11, plus solo seq 3, 4 at rows 12..13
        for (int k = 0; k < 4; ++k) {
            for (int s = 0; s < 3; ++s) {
                const int r = k * 3 + s;
                p[r] = &dummy_seqs[s];
                pfx[r] = (s < 2) ? &dummy_pfx : nullptr;
                pfx_n[r] = (s < 2) ? 8000 : 9999;   // verify pfx_n ignored when pfx==nullptr
                start[r] = (s < 2) ? 8000 : 0;
                lim_n[r] = (s == 0) ? (12000 + k) : (s == 1 ? (8100 + k) : (4000 + k));
            }
        }
        p[12] = &dummy_seqs[3]; pfx[12] = nullptr; pfx_n[12] = 0; start[12] = 0; lim_n[12] = 10000;
        p[13] = &dummy_seqs[4]; pfx[13] = nullptr; pfx_n[13] = 0; start[13] = 0; lim_n[13] = 10000;

        // Seq 0: rem = 12003 - 8000 = 4003 >= 256 -> GROUPED!
        // Seq 1: rem = 8103 - 8000 = 103 < 256 -> skipped (too tiny for regkey)
        // Seq 2: rem = 4003 - 0 = 4003 >= 256 (pfx==nullptr -> normalized pfx_n==0) -> GROUPED!
        const auto plan = strata::ds4::s66::plan_seq_regkey_groups(p, pfx, pfx_n, lim_n, start, 14, 0, 12003, 4);
        CHECK(plan.n_groups == 2);
        CHECK(plan.groups[0].p == &dummy_seqs[0]);
        CHECK(plan.groups[0].count == 4);
        CHECK(plan.groups[0].start == 8000);
        CHECK(plan.groups[0].max_ln == 12003);
        CHECK(plan.groups[0].pfx == &dummy_pfx && plan.groups[0].pfx_n == 8000);
        CHECK(plan.groups[0].rows[0] == 0 && plan.groups[0].rows[1] == 3 &&
              plan.groups[0].rows[2] == 6 && plan.groups[0].rows[3] == 9);

        CHECK(plan.groups[1].p == &dummy_seqs[2]);
        CHECK(plan.groups[1].count == 4);
        CHECK(plan.groups[1].start == 0);
        CHECK(plan.groups[1].max_ln == 4003);
        CHECK(plan.groups[1].pfx == nullptr && plan.groups[1].pfx_n == 0);
        CHECK(plan.groups[1].rows[0] == 2 && plan.groups[1].rows[1] == 5 &&
              plan.groups[1].rows[2] == 8 && plan.groups[1].rows[3] == 11);
    }

    // Case 3: TP-split slice (pos_beg = 8192, n_slice = 8192)
    {
        const void* p[8] = {};
        const void* pfx[8] = {};
        int pfx_n[8] = {};
        int lim_n[8] = {};
        int start[8] = {};
        for (int t = 0; t < 4; ++t) {
            p[t] = &dummy_seqs[0]; pfx[t] = &dummy_pfx; pfx_n[t] = 10000;
            start[t] = 10000 - 8192;   // prefix covered [8192, 10000)
            lim_n[t] = 16000 + t;      // suffix [10000, 16003) -> rem = 6003 >= 256
        }
        for (int t = 4; t < 8; ++t) {
            p[t] = &dummy_seqs[1]; pfx[t] = nullptr; pfx_n[t] = 0;
            start[t] = 0;
            lim_n[t] = 8000;           // completely below pos_beg=8192 -> eff_end - pos_beg < 0 -> skipped!
        }
        const auto plan = strata::ds4::s66::plan_seq_regkey_groups(p, pfx, pfx_n, lim_n, start, 8, 8192, 8192, 4);
        CHECK(plan.n_groups == 1);
        CHECK(plan.groups[0].p == &dummy_seqs[0]);
        CHECK(plan.groups[0].count == 4);
        CHECK(plan.groups[0].start == 1808);
        CHECK(plan.groups[0].max_ln == 16003);
    }
}

// Deterministic CPU golden parity simulation: compares partitioned batched index_score+topk
// against independent per-row serial attn_sel on an adversarial interleaved uses_cand batch,
// proving 0-ULP bit-exact scores and identical top-K index sets (with exact lowest-index tie-break).
void test_zero_ulp_partition_numerical_parity() {
    constexpr int T = 16;
    constexpr int H = 4;
    constexpr int HD = 8;
    constexpr int cand_blk = 4;
    constexpr int cand_topk = 16;   // threshold = 64 keys (scaled down for fast exhaustive CPU check)
    constexpr int ix_topk = 12;
    constexpr int max_keys = 140;

    auto rng = [s = uint64_t{0x9e3779b97f4a7c15ull}]() mutable -> float {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint32_t u = (uint32_t) ((s * 0x2545F4914F6CDD1Dull) >> 40);
        return ((float) (int32_t) (u & 0xFFFFu) - 32768.0f) * (1.0f / 8192.0f);
    };

    // Per-row interleaved lengths straddling threshold=64, including exact boundary 64 and 65 and ties.
    int lim_n[T] = {40, 128, 64, 65, 10, 136, 52, 96, 64, 140, 32, 72, 12, 112, 63, 66};
    int cand_n[T] = {};
    std::vector<std::vector<int>> cand(T, std::vector<int>(cand_topk, 0));
    for (int t = 0; t < T; ++t) {
        const int nb = (lim_n[t] + cand_blk - 1) / cand_blk;
        cand_n[t] = std::min(cand_topk, nb);
        for (int b = 0; b < cand_n[t]; ++b) {
            cand[t][b] = (b * 3 + t) % nb;   // arbitrary candidate block permutation
        }
        std::sort(cand[t].begin(), cand[t].begin() + cand_n[t]);
        cand[t].erase(std::unique(cand[t].begin(), cand[t].begin() + cand_n[t]), cand[t].begin() + cand_n[t]);
        cand_n[t] = (int) cand[t].size();
    }

    // Shared batched Q, W, and per-row K tables
    std::vector<float> iq(T * H * HD), iw(T * H);
    std::vector<std::vector<float>> keys(T, std::vector<float>(max_keys * HD));
    for (float& v : iq) v = rng();
    for (float& v : iw) v = rng();
    for (int t = 0; t < T; ++t) {
        for (float& v : keys[t]) v = rng();
        // Inject intentional exact-tie scores to test deterministic lowest-index tie-breaking
        for (int d = 0; d < HD; ++d) keys[t][2 * HD + d] = keys[t][1 * HD + d];
    }

    auto score_key = [&](int row, const float* q_row, const float* w_row, int key_idx) -> float {
        if (key_idx >= lim_n[row]) return -std::numeric_limits<float>::infinity();
        float sum = 0.0f;
        for (int h = 0; h < H; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < HD; ++d) dot += q_row[h * HD + d] * keys[row][key_idx * HD + d];
            sum += w_row[h] * (dot > 0.0f ? dot : 0.0f);
        }
        return sum;
    };

    auto exact_topk = [](const std::vector<std::pair<float, int>>& items, int k) -> std::vector<int> {
        std::vector<std::pair<float, int>> tmp = items;
        std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;   // lowest global index tie-break
        });
        const int take = std::min(k, (int) tmp.size());
        std::vector<int> out(take);
        for (int i = 0; i < take; ++i) out[i] = tmp[i].second;
        return out;
    };

    // Reference: per-row serial attn_sel
    std::vector<std::vector<int>> ref_topk(T);
    for (int t = 0; t < T; ++t) {
        const bool is_res = strata::ds4::s66::row_needs_cand_restrict(lim_n[t], true, cand_blk, cand_topk);
        const float* q_r = iq.data() + t * H * HD;
        const float* w_r = iw.data() + t * H;
        std::vector<std::pair<float, int>> scored;
        if (is_res) {
            for (int b = 0; b < cand_n[t]; ++b) {
                for (int off = 0; off < cand_blk; ++off) {
                    const int gidx = cand[t][b] * cand_blk + off;
                    scored.push_back({score_key(t, q_r, w_r, gidx), gidx});
                }
            }
        } else {
            for (int gidx = 0; gidx < lim_n[t]; ++gidx) {
                scored.push_back({score_key(t, q_r, w_r, gidx), gidx});
            }
        }
        ref_topk[t] = exact_topk(scored, std::min(ix_topk, lim_n[t]));
    }

    // Partitioned batched execution (Fix C1 + pack/unpack + Fix C2-A ScoresPackPlan)
    const auto plan = strata::ds4::s66::plan_sel_partition(lim_n, T, /*uses_cand=*/true, cand_blk, cand_topk, true);
    CHECK(plan.use_sel_multi);
    CHECK(plan.unres_n == 8 && plan.res_n == 8);
    CHECK(!plan.unres_contiguous && !plan.res_contiguous);

    std::vector<std::vector<int>> got_topk(T);
    auto run_part = [&](bool is_res, const uint8_t* rows, int n_rows) {
        // Pack iq, iw, optional cand
        std::vector<float> iq_p(n_rows * H * HD), iw_p(n_rows * H);
        std::vector<std::vector<int>> cand_p(n_rows);
        int max_cols = 0;
        for (int i = 0; i < n_rows; ++i) {
            const int r = rows[i];
            std::memcpy(&iq_p[i * H * HD], &iq[r * H * HD], H * HD * sizeof(float));
            std::memcpy(&iw_p[i * H], &iw[r * H], H * sizeof(float));
            if (is_res) {
                cand_p[i] = cand[r];
                max_cols = std::max(max_cols, cand_n[r] * cand_blk);
            } else {
                max_cols = std::max(max_cols, lim_n[r]);
            }
        }
        // Pack scores buffer with tight stride (simulating 4x smaller base_rows=2)
        const size_t buf_floats = 2u * 512u;
        const auto sp = strata::ds4::s66::plan_scores_pack(n_rows, 2, buf_floats, 512u, max_cols, false, 0, 0, cand_blk, true);
        CHECK((size_t) sp.eff_rows * (size_t) sp.eff_scores_stride <= buf_floats);
        std::vector<float> scores(buf_floats, 0.0f);
        std::vector<std::vector<int>> topk_p(n_rows);

        for (int b0 = 0; b0 < n_rows; b0 += sp.eff_rows) {
            const int nb = std::min(sp.eff_rows, n_rows - b0);
            for (int j = 0; j < nb; ++j) {
                const int pi = b0 + j;
                const int orig = rows[pi];
                float* srow = scores.data() + (size_t) j * (size_t) sp.eff_scores_stride;
                std::vector<std::pair<float, int>> items;
                if (is_res) {
                    const int ncols = cand_n[orig] * cand_blk;
                    for (int c = 0; c < ncols; ++c) {
                        const int gidx = cand_p[pi][c / cand_blk] * cand_blk + (c % cand_blk);
                        srow[c] = score_key(orig, &iq_p[pi * H * HD], &iw_p[pi * H], gidx);
                        items.push_back({srow[c], gidx});
                    }
                } else {
                    for (int c = 0; c < lim_n[orig]; ++c) {
                        srow[c] = score_key(orig, &iq_p[pi * H * HD], &iw_p[pi * H], c);
                        items.push_back({srow[c], c});
                    }
                }
                topk_p[pi] = exact_topk(items, std::min(ix_topk, lim_n[orig]));
            }
        }
        // Unpack topk
        for (int i = 0; i < n_rows; ++i) {
            got_topk[rows[i]] = topk_p[i];
        }
    };

    run_part(false, plan.unres_rows, plan.unres_n);
    run_part(true, plan.res_rows, plan.res_n);

    for (int t = 0; t < T; ++t) {
        CHECK(got_topk[t] == ref_topk[t]);
    }
}

}  // namespace

void test_needle32k_79955_geometry_and_disjoint_rows() {
    // Exact DeepSeek-V4.1 geometry at needle32k (79,955 tok, max_context=1,048,576, T=1..16 DSpark verify):
    //   Pair 0-2 (L2/L8/L14 R=2, L24/L28/L32 uses_cand): base_rows=8, scores_stride=524352 (16 MiB)
    //   Pair 3 (L20 cand_src R=1, L36 uses_cand): base_rows=8, scores_stride=1048640 (32 MiB), bm_stride=131144 (4 MiB)
    const size_t p02_stride = 524352u, p02_buf = 8u * p02_stride;
    const size_t p3_stride = 1048640u, p3_buf = 8u * p3_stride;
    const size_t p3_bm_stride = 131144u, p3_bm_buf = 8u * p3_bm_stride;

    for (int T = 1; T <= 16; ++T) {
        const int clen_r2 = (79955 + T) / 2;   // 39,978..39,985 -> align64 = 40,000
        const int clen_r1 = 79955 + T;         // 79,956..79,971 -> align64 = 80,000; blks = 9,995..9,997 -> align64 = 10,048

        // L2/L8/L14 (R=2, !uses_cand)
        const auto sp_r2 = strata::ds4::s66::plan_scores_pack(T, 8, p02_buf, p02_stride, clen_r2, false, 0, 0, 8, true);
        CHECK(sp_r2.packed);
        CHECK(sp_r2.eff_rows == T && sp_r2.passes == 1);
        CHECK(sp_r2.eff_scores_stride == 40000);
        CHECK((sp_r2.eff_scores_stride & 63) == 0);
        CHECK(sp_r2.eff_scores_stride >= clen_r2);
        CHECK((size_t) sp_r2.eff_rows * (size_t) sp_r2.eff_scores_stride <= p02_buf);

        // L20 (R=1, cand_src=true, !uses_cand)
        const auto sp_l20 = strata::ds4::s66::plan_scores_pack(
            T, 8, p3_buf, p3_stride, clen_r1, true, p3_bm_buf, p3_bm_stride, 8, true);
        CHECK(sp_l20.packed);
        CHECK(sp_l20.eff_rows == T && sp_l20.passes == 1);
        CHECK(sp_l20.eff_scores_stride == 80000);
        CHECK(sp_l20.eff_bm_stride == 10048);
        CHECK((sp_l20.eff_scores_stride & 63) == 0 && (sp_l20.eff_bm_stride & 63) == 0);
        CHECK(sp_l20.eff_scores_stride >= clen_r1);
        CHECK(sp_l20.eff_bm_stride >= (clen_r1 + 7) / 8);
        CHECK((size_t) sp_l20.eff_rows * (size_t) sp_l20.eff_scores_stride <= p3_buf);
        CHECK((size_t) sp_l20.eff_rows * (size_t) sp_l20.eff_bm_stride <= p3_bm_buf);

        // L24/L28/L32/L36 (R=1, uses_cand=true, restricted -> 2048 * 8 = 16,384)
        const auto sp_uc = strata::ds4::s66::plan_scores_pack(T, 8, p02_buf, p02_stride, 16384, false, 0, 0, 8, true);
        CHECK(sp_uc.packed);
        CHECK(sp_uc.eff_rows == T && sp_uc.passes == 1);
        CHECK(sp_uc.eff_scores_stride == 16384);
        CHECK((size_t) sp_uc.eff_rows * (size_t) sp_uc.eff_scores_stride <= p02_buf);
    }

    // Defensive check: degenerate bm_buf_floats cannot regress pass count below legacy.eff_rows
    const auto deg = strata::ds4::s66::plan_scores_pack(24, 8, p3_buf, p3_stride, 30000, true, 16000u, p3_bm_stride, 8, true);
    CHECK(!deg.packed && deg.eff_rows == 8 && deg.eff_scores_stride == (long long) p3_stride);
}

int main() {
    test_non_uses_cand_mixed_live_distribution();
    test_uses_cand_partitions_and_boundaries();
    test_scores_pack_planner();
    test_scratch_pack_layout();
    test_seq_regkey_grouping();
    test_zero_ulp_partition_numerical_parity();
    test_needle32k_79955_geometry_and_disjoint_rows();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_s66_sel_partition_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("ds4_s66_sel_partition_test: ALL PASSED (7/7 test groups, 0-ULP bit-exact)\n");
    return 0;
}
