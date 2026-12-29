#pragma once
// Wave S52: Bounded 88 MiB all-8-GPU cuBLASLt startup prewarm budget (with live 16 MiB Split-K workspace!)
// + runtime-tunable DS4_Q5K_SWIGLU_WMMA_MIN threshold.

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::ds4::s52 {

// Bounded transient prewarm layout (fits every 16 GB V100 with >= 175 MiB free VRAM -> 8/8 GPUs prewarm!):
//   [0 .. 16 MiB)       : temporary c.w16 (gives lt_ws_slice() the exact 16 MiB Split-K workspace!)
//   [16 MiB .. 60 MiB)  : 44 MiB shared read-only zero buffer for pw & px (covers wq_b 16384x1280 = 41.94 MiB!)
//   [60 MiB .. 88 MiB)  : 28 MiB write-only output buffer for py (covers 2048x2560 f32 = 20.97 MiB!)
constexpr size_t kPrewarmWsBytes = 16u << 20;
constexpr size_t kPrewarmInBytes = 44u << 20;
constexpr size_t kPrewarmOutBytes = 28u << 20;
constexpr size_t kPrewarmTotalBytes = kPrewarmWsBytes + kPrewarmInBytes + kPrewarmOutBytes;

inline bool prewarm_shape_fits(int n, int rows, int k, int ldx, int ldy) noexcept {
    if (n <= 0 || rows < 32 || k <= 0 || ldx < k || ldy < n) return false;
    const size_t w_b = static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(uint16_t);
    const size_t x_b = static_cast<size_t>(rows) * static_cast<size_t>(ldx) * sizeof(uint16_t);
    const size_t y_b = static_cast<size_t>(rows) * static_cast<size_t>(ldy) * sizeof(float);
    return w_b <= kPrewarmInBytes && x_b <= kPrewarmInBytes && y_b <= kPrewarmOutBytes;
}

inline int q5k_swiglu_wmma_min_from_env(const char* env) noexcept {
    if (env == nullptr || *env == '\0') return 48;   // Wave S57-A: optimal T=49..64 (2 full BM=32 waves, +62.7 tok/s!)
    const int v = std::atoi(env);
    return (v < 16) ? 16 : v;
}

inline int q5k_swiglu_wmma_min() noexcept {
    static const int m = q5k_swiglu_wmma_min_from_env(std::getenv("DS4_Q5K_SWIGLU_WMMA_MIN"));
    return m;
}

}  // namespace strata::ds4::s52
