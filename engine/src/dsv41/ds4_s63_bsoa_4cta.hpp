#pragma once
// Wave S63 (Item #3): Volta sm_70 4-CTA/SM occupancy helper for iq_bsoa_regdirect_kernel<kIQ1_S/kIQ1_M, BM=64>.
// On sm_70 (96 KiB SMEM/SM, 65,536 regs/SM):
//   - kIQ1_S / kIQ1_M BM=64 uses 22,784 B SMEM -> 4 * 22,784 = 91,136 B <= 98,304 B (FITS 4 CTAs/SM!)
//   - kIQ2_S BM=64 uses 26,880 B SMEM -> 3 * 26,880 = 80,640 B <= 98,304 B (stays 3 CTAs/SM!)

#include <cstddef>
#include <cstdlib>

namespace strata::ds4::s63 {

constexpr size_t kVoltaMaxSmemPerSm = 98304u;
constexpr size_t kVoltaMaxRegsPerSm = 65536u;

inline bool bsoa_bm64_4cta_from_env(const char* e) noexcept {
    return e != nullptr && *e != '\0' && std::atoi(e) != 0;   // opt-in default 0 (3-CTA dbl-buf wins by ~400ms on 30K!)
}

inline bool bsoa_bm64_4cta_enabled() noexcept {
    static const bool on = bsoa_bm64_4cta_from_env(std::getenv("DS4_BSOA_BM64_4CTA"));
    return on;
}

constexpr bool smem_fits_4cta_volta(size_t smem_bytes) noexcept {
    return smem_bytes * 4u <= kVoltaMaxSmemPerSm;
}

}  // namespace strata::ds4::s63
