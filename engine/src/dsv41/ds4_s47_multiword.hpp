#pragma once
// Wave S47: Mary & Mikaitis Double-Word FP16 Volta HMMA.884 Router GEMM policy +
// Volta sm_70 q5k_mma884_kernel<Warps, 1> 32-lane token-sum & row-scale shuffle geometry
// (directly applying Khattak & Mikaitis, ACM TACO Sept 2026 [3830409.pdf]).

#include <cstdlib>

namespace strata::ds4::s47 {

// DS4_ROUTER_TC:
//   0 = legacy FP32 cublasSgemm
//   1 = single-word FP16 Volta HMMA.884 Tensor Core (W_f16 * x_hi)
//   2 = Mary & Mikaitis double-word FP16 Volta HMMA.884 Tensor Core (W_f16 * x_hi + W_f16 * x_lo; default!)
inline int router_tc_mode_from_env(const char* env) noexcept {
    if (env == nullptr || *env == '\0') return 2;
    const int v = std::atoi(env);
    return (v < 0) ? 0 : (v > 2 ? 2 : v);
}

inline int router_tc_mode() noexcept {
    static const int m = router_tc_mode_from_env(std::getenv("DS4_ROUTER_TC"));
    return m;
}

// Minimum remainder rows to route to BM=64 (OCC=3) instead of BM=32 + remainder (OCC=4).
// Default 32 preserves exact legacy behavior; 40 or 48 allows A/B testing OCC=4 split on r=33..48!
inline int bsoa_bm64_min_from_env(const char* env) noexcept {
    if (env == nullptr || *env == '\0') return 32;
    const int v = std::atoi(env);
    return (v < 32) ? 32 : (v > 64 ? 64 : v);
}

inline int bsoa_bm64_min() noexcept {
    static const int m = bsoa_bm64_min_from_env(std::getenv("DS4_BSOA_BM64_MIN"));
    return m;
}

// Volta sm_70 mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 TG=1 token-sum shuffle geometry:
//   Each lane holds xsum_j for token j = (lane & 3) + ((lane >> 4) & 1) * 4 in quad-pair qp = (lane >> 2) & 3.
//   Its Acc8 outputs map to tokens:
//     v0, v2 -> ct + 0,   v1, v3 -> ct + 1,   v4, v6 -> ct + 4,   v5, v7 -> ct + 5
//   where ct = 2 * ((lane >> 1) & 1) in {0, 2}.
inline constexpr int mma884_ct(int lane) noexcept { return 2 * ((lane >> 1) & 1); }
inline constexpr int mma884_tok_lane0(int lane) noexcept { return (lane & 12) | mma884_ct(lane); }
inline constexpr int mma884_tok_lane1(int lane) noexcept { return (lane & 12) | (mma884_ct(lane) + 1); }
inline constexpr int mma884_tok_lane4(int lane) noexcept { return (lane & 12) | 16 | mma884_ct(lane); }
inline constexpr int mma884_tok_lane5(int lane) noexcept { return (lane & 12) | 16 | (mma884_ct(lane) + 1); }

}  // namespace strata::ds4::s47
