#pragma once
// Wave S43-A: Volta SM70 Block-SoA multi-agent decode dispatch tuning (100% lossless on GSQ-RCO-IQ1_M).
// Pure-CPU testable predicates controlling:
//   - BM=16 Register-Direct HMMA.884 Tensor Core threshold for hot experts (r >= 9): DS4_BSOA_M16_MIN (default 16 vs old 48).
//   - Bucket 1 (r = 2..3) FLUTE Split-K retention at ne_max > 32 (192-256 agents): DS4_BSOA_BKT1_SPLITK (default 1).
//   - Q5_K LM Head WMMA activation floor on GPU6+7: DS4_Q5K_WMMA_MIN_T (default 16 vs old 24).

#include <algorithm>
#include <cstdlib>

namespace strata::ds4::s43 {

inline int bsoa_m16_min_from_env(const char* env) noexcept {
    if (env != nullptr && *env) {
        const int v = std::atoi(env);
        if (v <= 0) return 1000000;   // 0 disables BM=16 bucket
        return std::max(9, v);
    }
    return 16;
}

inline int bsoa_m16_min() noexcept {
    static const int v = bsoa_m16_min_from_env(std::getenv("DS4_BSOA_M16_MIN"));
    return v;
}

inline bool bsoa_bkt1_splitk_from_env(const char* env) noexcept {
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
}

inline bool bsoa_bkt1_splitk_always() noexcept {
    static const bool on = bsoa_bkt1_splitk_from_env(std::getenv("DS4_BSOA_BKT1_SPLITK"));
    return on;
}

inline bool should_use_bsoa_m16(int ne_max, int m16_min) noexcept {
    return ne_max >= m16_min && ne_max >= 9;
}

inline bool should_use_bkt1_splitk(int ne_max, bool splitk_always) noexcept {
    return splitk_always || ne_max <= 32;
}

inline int q5k_wmma_min_t_from_env(const char* env) noexcept {
    return (env != nullptr && *env) ? std::max(16, std::atoi(env)) : 16;
}

}  // namespace strata::ds4::s43
