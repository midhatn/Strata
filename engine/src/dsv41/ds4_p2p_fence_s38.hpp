#pragma once
// Wave S38-A (1CatRT #2327): Single-thread PTX ISA release-acquire semantics for SM70+ NVLink P2P & Xfer kernels.
// Under the PTX ISA memory consistency model (sm_70+), __syncthreads() (bar.sync) orders all prior CTA writes
// before thread 0's system-scope release (st.release.sys.global.u32 / __threadfence_system()), avoiding
// 512x redundant per-thread __threadfence_system() stalls (4-8 us per barrier x 80 AllReduces/step).

#include <cstdint>

namespace strata::ds4::s38 {

constexpr int kWaitPollNanos = 64;
constexpr bool kSingleThreadReleaseEnabled = true;

// Wrap-safe monotonic sequence predicate matching wait_at_least(): returns true iff observed >= target (mod 2^32).
inline constexpr bool seq_reached(uint32_t observed, uint32_t target) noexcept {
    return static_cast<int32_t>(observed - target) >= 0;
}

}  // namespace strata::ds4::s38
