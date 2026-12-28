#pragma once
// Wave S34: Multi-Agent 1-Launch Fused NVLink P2P AllReduce + hc_post Policy (T=1..64)
// + 1CatRT #2345 128-bit streaming NVLink 2.0 packetization (st.global.cg.v4.u32).

#include <algorithm>
#include <cstddef>
#include <cstdlib>

namespace strata::ds4::s34 {

// Maximum decode/verify batch T eligible for 1-launch ar2_p2p_post_kernel (default 64 matching DS4_MSCR_MAX_T=64).
// Always caps gridDim.x <= 32 so every CTA fits simultaneously resident on V100 (80 SMs) with zero barrier deadlock risk.
inline int ar_post_max_t() noexcept {
    static const int v = [] {
        const char* e = std::getenv("DS4_AR_POST_MAX_T");
        if (e == nullptr) return 64;
        const int x = std::atoi(e);
        return x < 0 ? 0 : std::min(x, 64);
    }();
    return v;
}

inline bool ar2_p2p_post_eligible(int nm, int p2p_mode, int slots, int hc, int dim,
                                  int n, size_t stride, int max_t) noexcept {
    if (nm != 2 || p2p_mode <= 0 || slots < 2 || hc < 1 || hc > 8) return false;
    if (dim <= 0 || (dim & 3) != 0 || n <= 0 || (size_t) n > stride || (n % dim) != 0) return false;
    const int T = n / dim;
    return T >= 1 && T <= max_t;
}

inline int ar2_p2p_post_blocks(int n4, int threads = 256) noexcept {
    const int need = (n4 + threads - 1) / threads;
    return std::max(1, std::min(32, need));
}

}  // namespace strata::ds4::s34
