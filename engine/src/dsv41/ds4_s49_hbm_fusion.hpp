#pragma once
// Wave S49: Direct FP16 epilogue fusion policy for Finish (c.o -> c.o16, c.qr -> c.qr16),
// direct FP16 strided-batched wo_a -> oa16_all (CUBLAS_COMPUTE_32F + IEEE-754 RNE), and 128-bit rows_f16_f4.

#include <cstdint>
#include <cstdlib>

namespace strata::ds4::s49 {

inline bool finish_f16_fusion_from_env(const char* env) noexcept {
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
}

inline bool finish_f16_fusion_enabled() noexcept {
    static const bool on = finish_f16_fusion_from_env(std::getenv("DS4_FINISH_F16_FUSION"));
    return on;
}

inline bool woa_f16_out_from_env(const char* env) noexcept {
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
}

inline bool woa_f16_out_enabled() noexcept {
    static const bool on = woa_f16_out_from_env(std::getenv("DS4_WOA_F16_OUT"));
    return on;
}

inline bool rows_f16_f4_eligible(int ncols, int ldx, uintptr_t x_addr, uintptr_t out_addr) noexcept {
    return ncols > 0 && (ncols & 3) == 0 && (ldx & 3) == 0 && (x_addr & 15u) == 0u && (out_addr & 7u) == 0u;
}

}  // namespace strata::ds4::s49
