#pragma once
// Wave S39: Zero-ULP Volta SM70 Kernel Vectorization & 1-Warp MoE Router Dispatch Policies.

#include <cstdint>
#include <cstdlib>

namespace strata::ds4::s39 {

inline bool vec_s39_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("DS4_VEC_S39");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

inline bool can_use_route_warp384(int n, int k, int T, bool on) noexcept {
    return on && T > 0 && n > 0 && n <= 384 && k > 0 && k <= 16;
}

inline bool can_use_f4_aligned(int n, uintptr_t ptr_or, bool on) noexcept {
    return on && n > 0 && (n & 3) == 0 && (ptr_or & 15u) == 0u;
}

inline bool can_use_hc_post_hc4(int dim, int hc, int T, uintptr_t ptr_or, bool on) noexcept {
    return on && T > 0 && hc == 4 && dim > 0 && (dim & 3) == 0 && (ptr_or & 15u) == 0u;
}

}  // namespace strata::ds4::s39
