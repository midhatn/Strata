#pragma once
// Wave S62 (Items #4 & #10):
//   - Local-first DS4_KV_TP_SHARE chunk ordering (pop_back() gets 900 GB/s local HBM2 first, 150 GB/s NV6 peer fallback)
//   - Mixed-load >=64K prefill interleave cap (DS4_PREFILL_MIXED_MAX_TOK=4096) keeping solo throughput untouched

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::ds4::s62 {

inline bool kv_local_first_from_env(const char* e) noexcept {
    return e == nullptr || *e == '\0' || std::atoi(e) != 0;
}

inline bool kv_local_first_enabled() noexcept {
    static const bool on = kv_local_first_from_env(std::getenv("DS4_KV_TP_SHARE_LOCAL_FIRST"));
    return on;
}

// Build local-first push order for a LIFO `free_chunks` stack (`pop_back()` pops from end!):
//   First `n1` entries = 1 (peer NV6 chunks, used ONLY after local HBM2 chunks are exhausted),
//   Last  `n0` entries = 0 (local HBM2 chunks, popped FIRST for 900 GB/s local attention bandwidth!).
inline std::vector<uint8_t> build_local_first_twin_order(size_t n0, size_t n1) {
    std::vector<uint8_t> ord;
    ord.reserve(n0 + n1);
    ord.insert(ord.end(), n1, 1u);
    ord.insert(ord.end(), n0, 0u);
    return ord;
}

inline size_t mixed_long_prefill_cap_from_env(const char* e) noexcept {
    if (e == nullptr || *e == '\0') return 4096u;
    const int v = std::atoi(e);
    return (v <= 0) ? 0u : (size_t) std::max(1024, v);
}

inline size_t mixed_long_prefill_cap() noexcept {
    static const size_t cap = mixed_long_prefill_cap_from_env(std::getenv("DS4_PREFILL_MIXED_MAX_TOK"));
    return cap;
}

inline size_t apply_mixed_long_cap(size_t piece, size_t rem_toks, bool alone,
                                   size_t long_min = 65536u,
                                   size_t cap = mixed_long_prefill_cap()) noexcept {
    if (alone || cap == 0u || rem_toks < long_min) return piece;
    return std::min(piece, cap);
}

}  // namespace strata::ds4::s62
