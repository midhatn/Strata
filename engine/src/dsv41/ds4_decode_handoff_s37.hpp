#pragma once
// Wave S37-A: Multi-Agent Decode FP16-Scaled + Direct NV6 NVLink 2.0 Inter-Stage Handoff Policy.
// Cuts decode PCIe + cross-socket UPI inter-stage traffic 3.00x at T >= min_T (default 8)
// while keeping T=1..7 single-agent decode on zero-overhead raw FP32.

#include <cstdlib>

namespace strata::ds4::s37 {

inline bool decode_handoff_fp16_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("DS4_DECODE_HANDOFF_FP16");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

inline int decode_handoff_fp16_min_t() noexcept {
    static const int v = [] {
        const char* e = std::getenv("DS4_DECODE_HANDOFF_FP16_MIN_T");
        if (e == nullptr || !*e) return 8;
        const int x = std::atoi(e);
        return x < 1 ? 1 : x;
    }();
    return v;
}

inline bool decode_handoff_nv6_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("DS4_DECODE_HANDOFF_NV6");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

inline bool can_use_decode_fp16_handoff(int T, int hc, int dim, int max_win,
                                        bool env_on, int min_t) noexcept {
    if (!env_on || T < min_t || T <= 0 || T > max_win) return false;
    if (hc <= 0 || dim <= 0 || (dim & 7) != 0) return false;
    return true;
}

inline bool can_use_decode_nv6(int nm, bool p2p_ok, const void* stage_ptr,
                               const void* flag_ptr, const void* ack_ptr,
                               bool nv6_env_on) noexcept {
    return nv6_env_on && nm == 2 && p2p_ok &&
           stage_ptr != nullptr && flag_ptr != nullptr && ack_ptr != nullptr;
}

}  // namespace strata::ds4::s37
