#pragma once
// Wave S51: Reusable-shape cuBLASLt autotune gating & parallel startup pre-warm policy.
// Eliminates the +1,000..2,081 ms live cudaEventSynchronize autotune stall on Request #1 and
// on every real-world user prompt whose tail chunk length `T % 2048` has not been seen before.

#include <cstdlib>

namespace strata::ds4::s51 {

inline bool lt_prewarm_from_env(const char* env) noexcept {
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
}

inline bool lt_prewarm_enabled() noexcept {
    static const bool on = lt_prewarm_from_env(std::getenv("DS4_LT_PREWARM"));
    return on;
}

inline bool lt_reusable_only_from_env(const char* env) noexcept {
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
}

inline bool lt_reusable_only_enabled() noexcept {
    static const bool on = lt_reusable_only_from_env(std::getenv("DS4_LT_REUSABLE_ONLY"));
    return on;
}

// Only autotune steady-state reusable chunk/slab row counts (c.C, c.A, or power-of-2 >= 64).
// Arbitrary one-off prompt tail lengths (e.g. 543, 1521, 1987) skip the 192-GEMM live search
// and run immediately on cublasGemmEx (0 ms autotune stall!).
inline bool is_reusable_lt_rows(int rows, int chunk_c, int slab_a) noexcept {
    if (rows < 32) return false;
    if ((chunk_c > 0 && rows == chunk_c) || (slab_a > 0 && rows == slab_a)) return true;
    return rows >= 64 && (rows & (rows - 1)) == 0;
}

}  // namespace strata::ds4::s51
