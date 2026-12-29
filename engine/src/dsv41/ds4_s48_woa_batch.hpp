#pragma once
// Wave S48: Contiguous Strided-Batched wo_a[0..OG-1] GEMM & Fused SwiGLU->FP16 Policy Helpers.

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::ds4::s48 {

inline bool woa_batch_from_env(const char* env) noexcept {
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
}

inline bool woa_batch_enabled() noexcept {
    static const bool on = woa_batch_from_env(std::getenv("DS4_WOA_BATCH"));
    return on;
}

inline bool q5k_postscale_from_env(const char* env) noexcept {
    return env != nullptr && *env != '\0' && std::atoi(env) != 0;
}

inline bool q5k_postscale_enabled() noexcept {
    static const bool on = q5k_postscale_from_env(std::getenv("DS4_Q5K_POSTSCALE"));
    return on;
}

struct WoaBatchPlan {
    bool ok = false;
    int batch_count = 0;
    int m = 0;          // o_lora (output rows of each wo_a[gi])
    int k = 0;          // per = HQ / OG (input cols of each wo_a[gi])
    int ldb = 0;        // HQ
    int ldc = 0;        // OG * o_lora
    long long stride_a = 0;  // aligned element stride between consecutive wo_a[gi] matrices
    long long stride_b = 0;  // per
    long long stride_c = 0;  // o_lora
    size_t total_a_elems = 0;
};

// Plan a single contiguous FP16 allocation for all OG uniform wo_a[0..OG-1] slices (128-element = 256B aligned per slice).
inline WoaBatchPlan plan_woa_batch(int og, int n_each, int k_each, int hq, int o_lora) noexcept {
    WoaBatchPlan p{};
    if (og < 2 || og > 64 || n_each <= 0 || k_each <= 0 || hq <= 0 || o_lora <= 0) return p;
    if (n_each != o_lora || (hq % og) != 0 || (hq / og) != k_each) return p;
    const size_t raw_each = static_cast<size_t>(n_each) * static_cast<size_t>(k_each);
    const size_t stride_a = (raw_each + 127u) & ~size_t{127u};   // 256-byte aligned FP16 slice stride
    p.ok = true;
    p.batch_count = og;
    p.m = n_each;
    p.k = k_each;
    p.ldb = hq;
    p.ldc = og * o_lora;
    p.stride_a = static_cast<long long>(stride_a);
    p.stride_b = static_cast<long long>(k_each);
    p.stride_c = static_cast<long long>(o_lora);
    p.total_a_elems = stride_a * static_cast<size_t>(og);
    return p;
}

}  // namespace strata::ds4::s48
