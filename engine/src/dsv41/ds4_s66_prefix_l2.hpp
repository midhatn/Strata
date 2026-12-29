#pragma once
// Wave S66 Track A: Zero-cliff in-flight prefix gate, near-match SharedKvPrefix
// suffix reuse, and SharedKvPrefix preservation across Host-RAM L2 / NVMe L3 restore.
// Pure C++20 host-only policy & layout math (zero CUDA header dependency).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ds4_kv_host_pool.hpp"
#include "ds4_kv_subarena.hpp"

namespace strata::ds4::s66 {

// ---- Runtime knobs (opt-in-default-on with clean escape hatches) ----

inline bool l2_keep_prefix_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("DS4_L2_KEEP_PREFIX");
        if (e == nullptr) e = std::getenv("STRATA_DS4_L2_KEEP_PREFIX");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

// Minimum additional token gain over an already-ready resident/L2 prefix before
// DS4_PREFIX_INFLIGHT=1 parks an incoming request behind an in-flight leader.
// Set to 0 (with DS4_PREFIX_INFLIGHT_MAX_READY_PCT=100) to restore legacy behavior.
inline size_t prefix_inflight_min_gain() noexcept {
    static const size_t v = [] {
        const char* e = std::getenv("DS4_PREFIX_INFLIGHT_MIN_GAIN");
        if (e == nullptr) e = std::getenv("STRATA_DS4_PREFIX_INFLIGHT_MIN_GAIN");
        if (e == nullptr || *e == '\0') return size_t{256};
        const long long parsed = std::atoll(e);
        return parsed <= 0 ? size_t{0} : (size_t) parsed;
    }();
    return v;
}

// Do not wait on an in-flight leader when an already-ready prefix already covers
// >= max_ready_pct% (default 98%) of the leader's target prefix.
inline int prefix_inflight_max_ready_pct() noexcept {
    static const int v = [] {
        const char* e = std::getenv("DS4_PREFIX_INFLIGHT_MAX_READY_PCT");
        if (e == nullptr) e = std::getenv("STRATA_DS4_PREFIX_INFLIGHT_MAX_READY_PCT");
        if (e == nullptr || *e == '\0') return 98;
        return std::clamp(std::atoi(e), 0, 100);
    }();
    return v;
}

// Maximum private suffix delta (tokens beyond an existing SharedKvPrefix) for which
// DS4_PREFIX_SPLIT=1 attaches zero-copy to the existing SharedKvPrefix + copies only
// the tiny private suffix rather than packing a duplicate SharedKvPrefix (and breaking
// candunion/regkey pointer grouping).
inline int64_t prefix_split_reuse_delta() noexcept {
    static const int64_t v = [] {
        const char* e = std::getenv("DS4_PREFIX_SPLIT_REUSE_DELTA");
        if (e == nullptr) e = std::getenv("STRATA_DS4_PREFIX_SPLIT_REUSE_DELTA");
        if (e == nullptr || *e == '\0') return int64_t{2048};
        const long long parsed = std::atoll(e);
        return parsed <= 0 ? int64_t{0} : (int64_t) parsed;
    }();
    return v;
}

// Coverage percentage threshold (default 90%) above which DS4_PREFIX_SPLIT=1 also
// reuses an existing SharedKvPrefix + private suffix instead of packing a duplicate.
inline int prefix_split_reuse_min_pct() noexcept {
    static const int v = [] {
        const char* e = std::getenv("DS4_PREFIX_SPLIT_REUSE_PCT");
        if (e == nullptr) e = std::getenv("STRATA_DS4_PREFIX_SPLIT_REUSE_PCT");
        if (e == nullptr || *e == '\0') return 90;
        return std::clamp(std::atoi(e), 1, 100);
    }();
    return v;
}

// Minimum partial LCP length (tokens) when re-attaching an L2/L3 slot onto a strictly
// longer live SharedKvPrefix (an exact full match to a live SharedKvPrefix always
// attaches for any length >= 16).
inline int64_t l2_keep_prefix_min_tok() noexcept {
    static const int64_t v = [] {
        const char* e = std::getenv("DS4_L2_KEEP_PREFIX_MIN_TOK");
        if (e == nullptr) e = std::getenv("STRATA_DS4_L2_KEEP_PREFIX_MIN_TOK");
        if (e == nullptr || *e == '\0') return int64_t{1024};
        const long long parsed = std::atoll(e);
        return parsed < 16 ? int64_t{16} : (int64_t) parsed;
    }();
    return v;
}

// Minimum peer-slot LCP (tokens) to promote a brand-new SharedKvPrefix directly from
// the restoring L2/L3 host buffer when no live SharedKvPrefix exists yet (e.g. after a
// cold restart from L3 NVMe). Set to 0 to disable Path-B peer promotion.
inline int64_t l2_split_promote_min_tok() noexcept {
    static const int64_t v = [] {
        const char* e = std::getenv("DS4_L2_SPLIT_MIN_TOK");
        if (e == nullptr) e = std::getenv("STRATA_DS4_L2_SPLIT_MIN_TOK");
        if (e == nullptr || *e == '\0') return int64_t{4096};
        const long long parsed = std::atoll(e);
        return parsed <= 0 ? int64_t{0} : (int64_t) parsed;
    }();
    return v;
}

// ---- Overflow-safe integer ratio helper ----

// Exact check for `num * 100 >= den * pct` with zero overflow for all 64-bit size_t values (pure ISO C++20).
inline bool ready_covers_pct(size_t num, size_t den, int pct) noexcept {
    if (den == 0u) return false;
    if (pct <= 0) return true;
    if (pct >= 100) return num >= den;
    if (num >= den) return true;
    const uint64_t a = (uint64_t) num;
    const uint64_t b = (uint64_t) den;
    const uint64_t p = (uint64_t) (unsigned) pct;
    const uint64_t a_hi = a >> 32, a_lo = a & 0xFFFFFFFFull;
    const uint64_t b_hi = b >> 32, b_lo = b & 0xFFFFFFFFull;
    const uint64_t lhs_lo = a_lo * 100ull;
    const uint64_t lhs_hi = a_hi * 100ull + (lhs_lo >> 32);
    const uint64_t rhs_lo = b_lo * p;
    const uint64_t rhs_hi = b_hi * p + (rhs_lo >> 32);
    if (lhs_hi != rhs_hi) return lhs_hi > rhs_hi;
    return (lhs_lo & 0xFFFFFFFFull) >= (rhs_lo & 0xFFFFFFFFull);
}

// ---- Fix A1: DS4_PREFIX_INFLIGHT near-match gate ----

// Decide whether an incoming request should wait in `prefix_wait` for an active leader
// prefilling `target` tokens when `ready_reuse` tokens are already immediately clonable
// (resident on GPU or in pinned L2).
// - Cold start (`ready_reuse == 0`): waits whenever `target >= min_prefix`.
// - Warm prefix (`ready_reuse > 0`): skips waiting when the extra gain `target - ready_reuse`
//   is at most `min_gain_tok` OR `ready_reuse` already covers `>= max_ready_pct%` of `target`.
inline bool should_wait_inflight_prefix(size_t target, size_t ready_reuse, size_t min_prefix,
                                        size_t min_gain_tok, int max_ready_pct) noexcept {
    if (target < min_prefix || target <= ready_reuse) return false;
    if (ready_reuse == 0u) return true;
    const size_t gain = target - ready_reuse;
    if (gain <= min_gain_tok) return false;
    const int pct = std::clamp(max_ready_pct, 0, 100);
    if (pct < 100 && ready_covers_pct(ready_reuse, target, pct)) return false;
    return true;
}

// ---- Fix A1: DS4_PREFIX_SPLIT near-match reuse plan ----

enum class SplitReusePlan : uint8_t {
    ExactAttach = 0,       // n_pos <= existing_pfx_pos: 0 B copied, Q.pfx_pos = n_pos
    ReuseWithSuffix = 1,   // n_pos > existing_pfx_pos within tolerance: Q.pfx_pos = existing_pfx_pos, copy suffix only
    PackNew = 2,           // Pack a new SharedKvPrefix of length n_pos (fall back to ReuseWithSuffix if VRAM tight)
};

inline SplitReusePlan plan_split_prefix_reuse(int64_t n_pos, int64_t existing_pfx_pos,
                                              int64_t max_sfx_delta, int min_cov_pct) noexcept {
    if (n_pos <= 0 || existing_pfx_pos <= 0) return SplitReusePlan::PackNew;
    if (n_pos <= existing_pfx_pos) return SplitReusePlan::ExactAttach;
    const int64_t delta = n_pos - existing_pfx_pos;
    if (max_sfx_delta > 0 && delta <= max_sfx_delta) return SplitReusePlan::ReuseWithSuffix;
    const int pct = std::clamp(min_cov_pct, 1, 100);
    if (pct < 100 && ready_covers_pct((size_t) existing_pfx_pos, (size_t) n_pos, pct)) {
        return SplitReusePlan::ReuseWithSuffix;
    }
    return SplitReusePlan::PackNew;
}

// Compare two live SharedKvPrefix candidates (from Smut.shared_pfx, Smut.exported_pfx, or
// shared_pfx_registry) when cloning target length `n_pos`:
// 1. Any exact cover (`pos >= n_pos`, enabling 0 B ExactAttach) strictly beats any shorter prefix (`pos < n_pos`),
//    preventing a shorter nested prefix (e.g. 27 tok on Smut.shared_pfx) from shadowing a longer exported or
//    registered prefix (e.g. 45,371 tok on Smut.exported_pfx / shared_pfx_registry).
// 2. Between two covers (`>= n_pos`), prefer the tighter (smaller) length closest to `n_pos`.
// 3. Between two shorter prefixes (`< n_pos`), prefer the longer length closest to `n_pos`.
inline bool is_better_split_reuse_candidate(int64_t n_pos, int64_t cand_pos, int64_t best_pos) noexcept {
    if (n_pos <= 0 || cand_pos <= 0) return false;
    if (best_pos <= 0) return true;
    const bool cand_covers = (cand_pos >= n_pos);
    const bool best_covers = (best_pos >= n_pos);
    if (cand_covers != best_covers) return cand_covers;
    if (cand_covers) return cand_pos < best_pos;
    return cand_pos > best_pos;
}

// ---- Exact KV logical row-range split & L2 suffix slice math (0-ULP bit-exact) ----

// Splits a logical row range `[row_start, row_start + row_count)` from a source slot whose
// immutable shared prefix holds `[0, src_pfx_rows)` and whose 0-based private suffix holds
// logical rows `[src_pfx_rows, inf)`.
struct KvRangeCopyPlan {
    int64_t pfx_start = 0;   // 0-based row offset inside source shared_pfx
    int64_t pfx_count = 0;   // rows to copy from source shared_pfx
    int64_t sfx_start = 0;   // 0-based row offset inside source private suffix
    int64_t sfx_count = 0;   // rows to copy from source private suffix
};

inline KvRangeCopyPlan plan_logical_row_range(int64_t row_start, int64_t row_count,
                                              int64_t src_pfx_rows) noexcept {
    KvRangeCopyPlan plan{};
    if (row_count <= 0 || row_start < 0) return plan;
    const int64_t pfx_n = src_pfx_rows > 0 ? src_pfx_rows : 0;
    const int64_t row_end = row_start + row_count;
    if (row_start < pfx_n) {
        plan.pfx_start = row_start;
        plan.pfx_count = std::min(row_end, pfx_n) - row_start;
    }
    if (row_end > pfx_n) {
        const int64_t seg_begin = std::max(row_start, pfx_n);
        plan.sfx_start = seg_begin - pfx_n;
        plan.sfx_count = row_end - seg_begin;
    }
    return plan;
}

// Exact byte offsets & sizes for restoring a DS4SLOT1/2 source block when `attach_pfx_pos`
// tokens are already backed zero-copy by an attached SharedKvPrefix.
struct L2SuffixSlice {
    int64_t total_rows = 0;
    int64_t pfx_rows = 0;
    int64_t sfx_rows = 0;
    size_t ckv_src_byte_off = 0;   // byte offset relative to `data + src_off[j]`
    size_t ckv_copy_bytes = 0;
    size_t ik_src_byte_off = 0;    // byte offset relative to `data + src_off[j]`
    size_t ik_copy_bytes = 0;
    size_t skipped_h2d_bytes = 0;  // per-source single-device bytes skipped from H2D
};

inline L2SuffixSlice plan_l2_restore_slice(int64_t n_pos, int64_t attach_pfx_pos,
                                           int ratio, size_t ckv_rb, size_t ik_rb) noexcept {
    L2SuffixSlice sl{};
    if (n_pos <= 0) return sl;
    const int r = ratio > 0 ? ratio : 1;
    sl.total_rows = n_pos / r;
    const int64_t clamped_pfx = std::clamp<int64_t>(attach_pfx_pos, 0, n_pos);
    sl.pfx_rows = std::min<int64_t>(sl.total_rows, split_kv_pfx_rows(clamped_pfx, r));
    sl.sfx_rows = sl.total_rows - sl.pfx_rows;
    const size_t full_cb = (size_t) sl.total_rows * ckv_rb;
    const size_t pcb = (size_t) sl.pfx_rows * ckv_rb;
    const size_t pib = (size_t) sl.pfx_rows * ik_rb;
    sl.ckv_src_byte_off = pcb;
    sl.ckv_copy_bytes = (size_t) sl.sfx_rows * ckv_rb;
    sl.ik_src_byte_off = full_cb + pib;
    sl.ik_copy_bytes = (size_t) sl.sfx_rows * ik_rb;
    sl.skipped_h2d_bytes = pcb + pib;
    return sl;
}

// ---- Picture-safe token prefix matching & registry selection ----

// Largest text-only prefix length `[0, limit)` strictly preceding every SlotPic span.
inline int64_t first_pic_start(const std::vector<SlotPic>& pics, int64_t n_pos) noexcept {
    int64_t lim = n_pos > 0 ? n_pos : 0;
    for (const SlotPic& sp : pics) {
        if (sp.start >= 0 && sp.start < lim) lim = sp.start;
    }
    return lim;
}

// Largest text-only prefix length `[0, limit)` strictly preceding any image token (`ctoks[i] < 0`).
inline int64_t first_img_in_ctoks(const std::vector<int32_t>& ctoks, int64_t n_pos) noexcept {
    const int64_t lim = std::min<int64_t>(n_pos > 0 ? n_pos : 0, (int64_t) ctoks.size());
    for (int64_t i = 0; i < lim; ++i) {
        if (ctoks[(size_t) i] < 0) return i;
    }
    return n_pos > 0 ? n_pos : 0;
}

// Exact token-ID longest common prefix between `a` and `b`, capped at `cap` and stopping
// immediately before any vision image token (`b_ctoks[i] < 0`).
inline int64_t token_lcp_text_only(const int32_t* a, size_t a_len,
                                   const int32_t* b, size_t b_len,
                                   const int32_t* b_ctoks, size_t b_ctoks_len,
                                   int64_t cap) noexcept {
    if (a == nullptr || b == nullptr || cap <= 0) return 0;
    const size_t lim = std::min<size_t>((size_t) cap, std::min(a_len, b_len));
    size_t k = 0;
    while (k < lim) {
        if (b_ctoks != nullptr && k < b_ctoks_len && b_ctoks[k] < 0) break;
        if (a[k] != b[k]) break;
        ++k;
    }
    return (int64_t) k;
}

// Match incoming text-only token prefix `toks[0..text_limit)` against a live SharedKvPrefix's
// exact token vector `sp_toks`.
// - Full exact match (`sp_toks.size() <= text_limit`): returns `sp_toks.size()` (`out_exact = true`)
//   for any `sp_toks.size() >= 16`.
// - Partial match (`lcp < sp_toks.size()`): returns `lcp` (`out_exact = false`) iff `lcp >= min_partial_tok`.
// - Returns 0 if no eligible match.
inline int64_t match_shared_pfx_tokens(const int32_t* toks, int64_t text_limit,
                                       const std::vector<int32_t>& sp_toks,
                                       int64_t min_partial_tok,
                                       bool& out_exact) noexcept {
    out_exact = false;
    if (toks == nullptr || text_limit < 16 || sp_toks.size() < 16u) return 0;
    const int64_t sp_len = (int64_t) sp_toks.size();
    if (toks[0] != sp_toks[0]) return 0;
    if (sp_len <= text_limit) {
        if (toks[(size_t) (sp_len - 1)] == sp_toks[(size_t) (sp_len - 1)] &&
            std::memcmp(toks, sp_toks.data(), (size_t) sp_len * sizeof(int32_t)) == 0) {
            out_exact = true;
            return sp_len;
        }
    }
    const int64_t min_p = std::max<int64_t>(16, min_partial_tok);
    const int64_t lim = std::min(text_limit, sp_len);
    if (lim < min_p) return 0;
    if (toks[(size_t) (min_p - 1)] != sp_toks[(size_t) (min_p - 1)]) return 0;
    int64_t lcp = 0;
    while (lcp < lim && toks[(size_t) lcp] == sp_toks[(size_t) lcp]) ++lcp;
    return lcp >= min_p ? lcp : 0;
}

// Tie-breaking comparator for SharedKvPrefix registry candidates:
// 1. Longer matched prefix length wins (maximizes HBM2 savings & skipped H2D DMA).
// 2. Exact full match beats partial prefix of a larger SharedKvPrefix (avoids pinning extra chunks).
// 3. Higher live use_count wins (converges all restored slots onto the dominant k_rows.pfx pointer
//    for maximum candunion/regkey deduplication).
inline bool is_better_shared_pfx_match(int64_t cand_len, bool cand_exact, long cand_uses,
                                       int64_t best_len, bool best_exact, long best_uses) noexcept {
    if (cand_len <= 0) return false;
    if (best_len <= 0) return true;
    if (cand_len != best_len) return cand_len > best_len;
    if (cand_exact != best_exact) return cand_exact;
    return cand_uses > best_uses;
}

}  // namespace strata::ds4::s66
