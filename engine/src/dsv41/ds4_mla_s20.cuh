#pragma once
// Cleanroom Wave S20 MLA Split-KV, TP Indexer Mask, Qh-Only Gate & Async KV DMA Policy Helpers.
// Zero CUDA header dependency for host policy functions (100% pure-CPU unit testable).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__CUDACC__)
#define DS4_MLA_S20_HD __host__ __device__ __forceinline__
#else
#define DS4_MLA_S20_HD inline
#endif

namespace strata::ds4::mla_s20 {

// Max splits supported by sparse_attn_v8 split-KV (40 * 16 = 640 rows = 128 win + 512 topk; 4 * 40 = 160 CTAs = 2 CTAs/SM on 80-SM V100).
constexpr int kV8MaxSplits = 40;
// Max (hb * T) tiles supported by per-device zeroed fused-reduce atomic counter array (4 * 64 = 256; 512 covers heads=64 h8 @ T=64).
constexpr int kV8DoneCap = 512;

// Exact zero-waste balanced BK-tile partition across `n_splits` splits.
// Guarantees:
//   1. Exact disjoint coverage of [0, total) across sp in [0, n_splits).
//   2. Zero dead splits whenever n_splits <= ceil(total / bk).
//   3. At most 1 BK-tile load imbalance across splits.
DS4_MLA_S20_HD void v8_split_range(int total, int bk, int n_splits, int sp, int& r_beg, int& r_end) {
    if (total <= 0 || bk <= 0) {
        r_beg = 0;
        r_end = 0;
        return;
    }
    if (n_splits <= 1) {
        r_beg = 0;
        r_end = total;
        return;
    }
    const int n_tiles = (total + bk - 1) / bk;
    const int base_t = n_tiles / n_splits;
    const int rem_t = n_tiles % n_splits;
    const int tile_beg = sp * base_t + (sp < rem_t ? sp : rem_t);
    const int tile_cnt = base_t + (sp < rem_t ? 1 : 0);
    const int raw_beg = tile_beg * bk;
    const int raw_end = (tile_beg + tile_cnt) * bk;
    r_beg = raw_beg < total ? raw_beg : total;
    r_end = raw_end < total ? raw_end : total;
    if (r_end < r_beg) r_end = r_beg;
}

struct V8DispatchPlan {
    int variant = 16;         // 32 = h32, 16 = h16, 8 = h8
    int hb = 1;               // head blocks = heads / variant
    int bk = 16;              // key tile width (32 for h16, 16 for h32/h8)
    int n_splits = 1;         // gridDim.z
    bool fused_reduce = false;
};

// Pure host dispatch planner for sparse_attn_v8 split-KV:
//   - T >= 16 and heads % 32 == 0 -> h32 (1 CTA/SM, BK=16)
//   - T <= 6 (when h8_dec_on) or heads % 16 != 0 -> h8 (2 CTAs/SM, BK=16 -> up to 160 CTAs on 80 SMs, 0 dead splits!)
//   - Otherwise -> h16 (1 CTA/SM, BK=32)
inline V8DispatchPlan plan_v8_dispatch(int heads, int T, int total_max, int sm_cnt,
                                       size_t avail_floats, bool has_scratch,
                                       bool has_done_buf, bool h8_dec_on, bool fused_reduce_on) {
    V8DispatchPlan p{};
    const bool use_h32 = (heads % 32 == 0) && (T >= 16);
    const bool use_h8 = !use_h32 && (((heads % 16) != 0) || (T <= 6 && h8_dec_on));
    const bool use_h16 = !use_h32 && !use_h8 && (heads % 16 == 0);
    p.variant = use_h32 ? 32 : (use_h16 ? 16 : 8);
    p.hb = heads / p.variant;
    p.bk = use_h16 ? 32 : 16;

    const int ctas_per_sm = (p.variant == 8) ? 2 : 1;
    const int target_ctas = std::max(1, ctas_per_sm * std::max(1, sm_cnt));
    int S = std::max(1, target_ctas / std::max(1, p.hb * T));
    S = std::min(S, kV8MaxSplits);
    if (total_max > 0) {
        S = std::min(S, std::max(1, (total_max + p.bk - 1) / p.bk));
    }
    if (S > 1) {
        if (!has_scratch) {
            S = 1;
        } else {
            const size_t per_s_f = (size_t) T * (size_t) heads * (size_t) (512 + 2);
            const int max_s = per_s_f > 0 ? (int) (avail_floats / per_s_f) : 1;
            S = std::min(S, std::max(1, max_s));
        }
    }
    p.n_splits = S;
    p.fused_reduce = (S > 1) && fused_reduce_on && has_done_buf && ((p.hb * T) <= kV8DoneCap);
    return p;
}

// Parse hex (0x...) or decimal group bitmask (e.g. DS4_TP_IDX_SPLIT_MASK=0x8 for Pair 3 only).
inline uint64_t parse_group_mask(const char* s) {
    if (s == nullptr || s[0] == '\0') return 0ull;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 0);
    if (end == s) return 0ull;
    return (uint64_t) v;
}

inline bool group_in_mask(uint64_t mask, int grp) {
    return grp >= 0 && grp < 64 && ((mask >> (unsigned) grp) & 1ull) != 0ull;
}

// Per-group effective TP indexer policy:
//   - When `split_mask != 0` and bit `grp` is set: forces `out_idx_split = true`, `out_idx0 = false` on that group
//     (allowing e.g. Pair 3 L20 to split across CUDA6/CUDA7 while keeping DS4_TP_IDX0=1 on tight Pairs 0..2!).
//   - Otherwise preserves exact S19 global behavior (`out_idx0 = global_idx0`, `out_idx_split = !global_idx0 && global_idx_split`).
inline void tp_idx_effective_policy(bool global_idx0, bool global_idx_split, uint64_t split_mask, int grp,
                                    bool& out_idx0, bool& out_idx_split) {
    if (group_in_mask(split_mask, grp)) {
        out_idx0 = false;
        out_idx_split = true;
        return;
    }
    out_idx0 = global_idx0;
    out_idx_split = (!global_idx0 && global_idx_split);
}

// Env flag readers (cached once per process).
inline bool attn_v8_h8_dec_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_ATTN_V8_H8_DEC");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

inline bool attn_v8_fused_reduce_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_ATTN_V8_FUSED_REDUCE");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

inline bool attn_v8_qh_only_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_ATTN_V8_QH_ONLY");
        return e != nullptr && std::atoi(e) != 0;   // opt-in default 0 pending real-tensor KL/relL2 parity gate
    }();
    return on;
}

inline uint64_t tp_idx_split_mask_setting() {
    static const uint64_t m = parse_group_mask(std::getenv("DS4_TP_IDX_SPLIT_MASK"));
    return m;
}

inline bool kv_dma_stream_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_KV_DMA_STREAM");
        return e == nullptr || std::atoi(e) != 0;   // default ON (=0 rollback to compute stream d.st)
    }();
    return on;
}

}  // namespace strata::ds4::mla_s20
