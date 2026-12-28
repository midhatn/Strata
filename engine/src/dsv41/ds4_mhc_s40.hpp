#pragma once
// Wave S40-A: Single-Read SMEM-Tiled 1-CTA/Token mHC Mix & Mix-Split Policy (n_mix=24, hc=4).

#include <cstdlib>

namespace strata::ds4::s40 {

inline bool mhc_1cta_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("DS4_MHC_1CTA");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

inline int mhc_1cta_min_t() noexcept {
    static const int v = [] {
        const char* e = std::getenv("DS4_MHC_1CTA_MIN_T");
        if (e == nullptr || !*e) return 24;
        const int x = std::atoi(e);
        return x < 1 ? 1 : x;
    }();
    return v;
}

inline bool can_use_mhc_1cta(int n_mix, int hc, int hcdim, int T, bool env_on, int min_t) noexcept {
    return env_on && n_mix == 24 && hc == 4 && T >= min_t && hcdim > 0 && (hcdim & 3) == 0;
}

}  // namespace strata::ds4::s40
