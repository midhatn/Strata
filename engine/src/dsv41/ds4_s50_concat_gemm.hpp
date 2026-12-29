#pragma once
// Wave S50: Concatenated Single-Read c.x16 Wide GEMM ([s1; s3], [wq_a; wkv], [c_wkv; c_wgate])
// and Direct FP16 Engram Dequant Policy Helpers.

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::ds4::s50 {

inline bool s13_concat_from_env(const char* env) noexcept {
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
}

inline bool s13_concat_enabled() noexcept {
    static const bool on = s13_concat_from_env(std::getenv("DS4_S13_CONCAT"));
    return on;
}

inline bool attn_proj_concat_from_env(const char* env) noexcept {
    return env != nullptr && *env != '\0' && std::atoi(env) != 0;   // opt-in default 0 (proven -100ms faster on 8x V100!)
}

inline bool attn_proj_concat_enabled() noexcept {
    static const bool on = attn_proj_concat_from_env(std::getenv("DS4_ATTN_PROJ_CONCAT"));
    return on;
}

inline bool engram_f16_dequant_from_env(const char* env) noexcept {
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
}

inline bool engram_f16_dequant_enabled() noexcept {
    static const bool on = engram_f16_dequant_from_env(std::getenv("DS4_ENGRAM_F16_DEQUANT"));
    return on;
}

// Check if two [n0 x k] and [n1 x k] matrices can safely concatenate in `w_scratch_bytes` (FP16)
// and store their interleaved [T x (n0 + n1)] FP32 output inside `y_scratch_bytes`.
inline bool can_concat_2mat(int n0, int n1, int k, int T,
                            size_t w_scratch_bytes, uintptr_t w_addr,
                            size_t y_scratch_bytes, uintptr_t y_addr) noexcept {
    if (n0 <= 0 || n1 <= 0 || k <= 0 || T <= 0) return false;
    if ((n0 & 3) != 0 || (n1 & 3) != 0) return false;
    if ((w_addr & 15u) != 0u || (y_addr & 15u) != 0u) return false;
    const size_t n_tot = static_cast<size_t>(n0) + static_cast<size_t>(n1);
    const size_t need_w = n_tot * static_cast<size_t>(k) * sizeof(uint16_t);
    const size_t need_y = static_cast<size_t>(T) * n_tot * sizeof(float);
    return need_w <= w_scratch_bytes && need_y <= y_scratch_bytes;
}

}  // namespace strata::ds4::s50
