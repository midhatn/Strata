#pragma once
// Cleanroom Wave S66-C: Mixed-context multi-slot indexer partitioning (DS4_SEL_MULTI_PART),
// dynamic 0-VRAM d.scores/d.bm stride packing (DS4_SCORES_PACK), and mixed-sequence
// suffix regkey grouping (DS4_IDX_SEQ_GROUP). Zero CUDA deps, 0-ULP bit-exact, 0 B extra VRAM.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::ds4::s66 {

constexpr int kMaxWin = 64;
constexpr size_t kScoreStrideAlign = 64u;   // 256 B float row alignment (satisfies & 3 == 0 and float4/blk8)
constexpr size_t kScratchPtrAlign = 256u;   // 256 B sub-buffer alignment inside dead d.ed scratch

inline bool env_flag_default_on(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || std::atoi(v) != 0;
}

// Fix C1: Keep batched attn_indexer_multi active on mixed-context batches instead of collapsing
// sel_multi to false when rows straddle cand_topk * cand_blk (default ON; =0 rolls back to S65).
inline bool sel_multi_part_enabled() {
    static const bool on = env_flag_default_on("DS4_SEL_MULTI_PART");
    return on;
}

// Fix C2-A: Dynamically pack d.scores / d.bm row stride to align64(active_cols) inside the existing
// allocation (0 B extra VRAM, 0-ULP), eliminating d.scores_rows=8 3-pass/8-pass slicing at T=24..64.
inline bool scores_pack_enabled() {
    static const bool on = env_flag_default_on("DS4_SCORES_PACK");
    return on;
}

// Fix C2-B: Group remaining same-sequence suffix rows in index_score_rows(_slice) to reuse the
// existing SM70 regkey kernel on mixed-sequence speculative/multi-token batches (default ON).
inline bool idx_seq_group_enabled() {
    static const bool on = env_flag_default_on("DS4_IDX_SEQ_GROUP");
    return on;
}

inline size_t align_up(size_t n, size_t align) {
    return (n + align - 1u) & ~(align - 1u);
}

inline bool row_exceeds_cand_thresh(int lim_n, int cand_blk, int cand_topk) {
    if (lim_n <= 0 || cand_blk <= 0 || cand_topk <= 0) return false;
    const int64_t n_blks = ((int64_t) lim_n + (int64_t) cand_blk - 1) / (int64_t) cand_blk;
    return n_blks > (int64_t) cand_topk;
}

inline bool row_needs_cand_restrict(int lim_n, bool uses_cand, int cand_blk, int cand_topk) {
    return uses_cand && row_exceeds_cand_thresh(lim_n, cand_blk, cand_topk);
}

struct SelPartitionPlan {
    bool use_sel_multi = false;
    bool legacy_fallback = false;
    bool any_restrict_thresh = false;
    int unres_n = 0;
    int res_n = 0;
    uint8_t unres_rows[kMaxWin] = {};
    uint8_t res_rows[kMaxWin] = {};
    bool unres_contiguous = true;
    bool res_contiguous = true;
    int unres_r0 = 0;
    int res_r0 = 0;
};

// Plan multi-slot indexer partitioning across T rows (1 <= T <= kMaxWin).
// - When part_enabled == false: preserves exact S65 behavior (collapses use_sel_multi=false whenever
//   any row is above cand_topk*cand_blk and another is at/below, even on !uses_cand layers).
// - When part_enabled == true:
//   * On !uses_cand layers (L2, L8, L14, L20): ALL T rows stay in 1 contiguous unrestricted batch
//     (zero copies, zero serialization regardless of context mix).
//   * On uses_cand layers (L24, L28, L32, L36): splits rows in ascending order into at most 2
//     batches (unrestricted vs candidate-restricted), tracking contiguity for zero-copy dispatch.
inline SelPartitionPlan plan_sel_partition(const int* lim_n, int T, bool uses_cand, int cand_blk, int cand_topk,
                                           bool part_enabled) {
    SelPartitionPlan p{};
    if (lim_n == nullptr || T <= 0 || T > kMaxWin) return p;

    bool thresh_any = false;
    bool thresh_all = true;
    for (int t = 0; t < T; ++t) {
        const bool over = row_exceeds_cand_thresh(lim_n[t], cand_blk, cand_topk);
        thresh_any = thresh_any || over;
        thresh_all = thresh_all && over;
    }
    p.any_restrict_thresh = thresh_any;

    if (!part_enabled) {
        if (thresh_any != thresh_all) {
            p.use_sel_multi = false;
            p.legacy_fallback = true;
            return p;
        }
        p.use_sel_multi = true;
        if (uses_cand && thresh_all) {
            p.res_n = T;
            p.res_r0 = 0;
            p.res_contiguous = true;
            for (int t = 0; t < T; ++t) p.res_rows[t] = (uint8_t) t;
        } else {
            p.unres_n = T;
            p.unres_r0 = 0;
            p.unres_contiguous = true;
            for (int t = 0; t < T; ++t) p.unres_rows[t] = (uint8_t) t;
        }
        return p;
    }

    p.use_sel_multi = true;
    if (!uses_cand) {
        p.unres_n = T;
        p.unres_r0 = 0;
        p.unres_contiguous = true;
        for (int t = 0; t < T; ++t) p.unres_rows[t] = (uint8_t) t;
        return p;
    }

    for (int t = 0; t < T; ++t) {
        if (row_needs_cand_restrict(lim_n[t], true, cand_blk, cand_topk)) {
            p.res_rows[p.res_n++] = (uint8_t) t;
        } else {
            p.unres_rows[p.unres_n++] = (uint8_t) t;
        }
    }
    if (p.unres_n > 0) {
        p.unres_r0 = (int) p.unres_rows[0];
        p.unres_contiguous = ((int) p.unres_rows[p.unres_n - 1] - p.unres_r0) == (p.unres_n - 1);
    }
    if (p.res_n > 0) {
        p.res_r0 = (int) p.res_rows[0];
        p.res_contiguous = ((int) p.res_rows[p.res_n - 1] - p.res_r0) == (p.res_n - 1);
    }
    return p;
}

struct ScoresPackPlan {
    int eff_rows = 1;
    long long eff_scores_stride = 0;
    long long eff_bm_stride = 0;
    int passes = 1;
    bool packed = false;
};

// Repack the existing d.scores (and optional d.bm for cand_src) float allocations using a tight
// 64-float-aligned row stride for active max_cols. Guarantees:
//   eff_rows * eff_scores_stride <= scores_buf_floats
//   !need_bm || eff_rows * eff_bm_stride <= bm_buf_floats
//   (eff_scores_stride & 3) == 0 && (!need_bm || (eff_bm_stride & 3) == 0)
// For TP=2 split layers, caller passes min(dev0, dev1) capacities so both ranks stay in lockstep.
inline ScoresPackPlan plan_scores_pack(int batch_T, int base_rows, size_t scores_buf_floats, size_t base_scores_stride,
                                       int max_cols, bool need_bm, size_t bm_buf_floats, size_t base_bm_stride,
                                       int cand_blk, bool pack_enabled) {
    const int safe_T = std::max(1, std::min(batch_T, kMaxWin));
    const int safe_base = std::max(1, base_rows);

    ScoresPackPlan legacy{};
    legacy.eff_rows = std::min(safe_T, safe_base);
    legacy.eff_scores_stride = (long long) base_scores_stride;
    legacy.eff_bm_stride = (long long) base_bm_stride;
    legacy.passes = (safe_T + legacy.eff_rows - 1) / legacy.eff_rows;
    legacy.packed = false;

    if (!pack_enabled || scores_buf_floats == 0 || max_cols <= 0) return legacy;

    const size_t req_ss = align_up((size_t) max_cols, kScoreStrideAlign);
    if (req_ss == 0 || req_ss > scores_buf_floats) return legacy;
    size_t cap_rows = scores_buf_floats / req_ss;

    size_t req_bm = base_bm_stride;
    if (need_bm) {
        const size_t blk = (size_t) std::max(1, cand_blk);
        const size_t max_blks = ((size_t) max_cols + blk - 1u) / blk;
        req_bm = align_up(std::max<size_t>(1u, max_blks), kScoreStrideAlign);
        if (bm_buf_floats == 0 || req_bm > bm_buf_floats) return legacy;
        cap_rows = std::min(cap_rows, bm_buf_floats / req_bm);
    }

    if (cap_rows == 0) return legacy;
    // Never regress pass count or inflate stride beyond the static base layout.
    if (cap_rows < (size_t) legacy.eff_rows && req_ss >= base_scores_stride) return legacy;

    ScoresPackPlan plan{};
    plan.eff_rows = (int) std::min<size_t>((size_t) safe_T, cap_rows);
    plan.eff_scores_stride = (long long) req_ss;
    plan.eff_bm_stride = (long long) req_bm;
    plan.passes = (safe_T + plan.eff_rows - 1) / plan.eff_rows;
    plan.packed = (plan.eff_rows > legacy.eff_rows) || (req_ss < base_scores_stride) ||
                  (need_bm && req_bm < base_bm_stride);
    return plan;
}

struct ScratchPackLayout {
    size_t iq_off = 0;
    size_t iw_off = 0;
    size_t cand_off = 0;
    size_t topk_off = 0;
    size_t total_bytes = 0;
    bool fits = false;
};

// Sub-allocate packed iq / iw / optional cand / topk inside dead d.ed scratch (256 B aligned).
inline ScratchPackLayout plan_idx_pack_layout(size_t scratch_bytes, int n_rows, int ix_heads, int ix_hd,
                                              size_t cand_stride, size_t topk_stride, bool need_cand) {
    ScratchPackLayout lay{};
    if (n_rows <= 0 || n_rows > kMaxWin || ix_heads <= 0 || ix_hd <= 0 || topk_stride == 0) return lay;
    if (need_cand && cand_stride == 0) return lay;

    size_t off = 0;
    lay.iq_off = off;
    off += align_up((size_t) n_rows * (size_t) ix_heads * (size_t) ix_hd * sizeof(float), kScratchPtrAlign);

    lay.iw_off = off;
    off += align_up((size_t) n_rows * 64u * sizeof(float), kScratchPtrAlign);

    if (need_cand) {
        lay.cand_off = off;
        off += align_up((size_t) n_rows * cand_stride * sizeof(int), kScratchPtrAlign);
    }

    lay.topk_off = off;
    off += align_up((size_t) n_rows * topk_stride * sizeof(int), kScratchPtrAlign);

    lay.total_bytes = off;
    lay.fits = (off <= scratch_bytes);
    return lay;
}

struct SeqRegkeyGroup {
    int count = 0;
    int start = 0;     // local start offset in [0, n_slice)
    int max_ln = 0;    // max global lim_n among rows in this group
    const void* p = nullptr;
    const void* pfx = nullptr;
    int pfx_n = 0;
    uint8_t rows[kMaxWin] = {};
};

struct SeqRegkeyPlan {
    int n_groups = 0;
    SeqRegkeyGroup groups[kMaxWin / 2] = {};
};

// Group remaining un-scored suffix rows that share identical (k_rows.p, k_rows.pfx, norm_pfx_n, start_off)
// so mixed-sequence speculative/multi-token batches can reuse the SM70 regkey kernel on private suffixes.
inline SeqRegkeyPlan plan_seq_regkey_groups(const void* const* p, const void* const* pfx, const int* pfx_n,
                                            const int* lim_n, const int* start_off, int T, int pos_beg, int n_slice,
                                            int min_t) {
    SeqRegkeyPlan plan{};
    if (p == nullptr || pfx == nullptr || pfx_n == nullptr || lim_n == nullptr || start_off == nullptr) return plan;
    if (T <= 0 || T > kMaxWin || n_slice < 256) return plan;

    const int eff_min_t = std::max(2, min_t);
    bool visited[kMaxWin] = {};
    for (int i = 0; i < T; ++i) {
        if (visited[i]) continue;
        const void* const pi = p[i];
        const int st = start_off[i];
        if (pi == nullptr || st < 0 || st >= n_slice) continue;
        const void* const pfxi = pfx[i];
        const int pfxni = (pfxi != nullptr) ? pfx_n[i] : 0;

        SeqRegkeyGroup grp{};
        grp.start = st;
        grp.p = pi;
        grp.pfx = pfxi;
        grp.pfx_n = pfxni;
        for (int t = i; t < T; ++t) {
            if (visited[t]) continue;
            const int pnt = (pfx[t] != nullptr) ? pfx_n[t] : 0;
            if (p[t] == pi && pfx[t] == pfxi && pnt == pfxni && start_off[t] == st) {
                grp.rows[grp.count++] = (uint8_t) t;
                if (lim_n[t] > grp.max_ln) grp.max_ln = lim_n[t];
            }
        }
        const int eff_end = std::min(pos_beg + n_slice, grp.max_ln);
        const int rem_len = eff_end - (pos_beg + st);
        if (grp.count >= eff_min_t && rem_len >= 256) {
            for (int j = 0; j < grp.count; ++j) visited[grp.rows[j]] = true;
            if (plan.n_groups < (kMaxWin / 2)) {
                plan.groups[plan.n_groups++] = grp;
            }
        }
    }
    return plan;
}

}  // namespace strata::ds4::s66
