#pragma once
// Wave S46: Zero-copy pinned NUMA-local pre-packed BSOA shadow policy +
// Volta V100 HMMA.884 (Khattak & Mikaitis, ACM TACO 2026) quad-pair row-scale shuffle invariants.

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::ds4::s46 {

inline bool prefill_bsoa_shadow_from_env(const char* env) noexcept {
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
}

inline bool prefill_bsoa_shadow_enabled() noexcept {
    static const bool on = prefill_bsoa_shadow_from_env(std::getenv("DS4_PREFILL_BSOA_SHADOW"));
    return on;
}

// Compute the byte offset of copy_mode RAM slot `ram_slot` inside a layer's contiguous
// member shadow arena starting at `first_slot` with `num_slots` entries of `unit_bytes` each.
inline size_t shadow_slot_offset(int ram_slot, int first_slot, int num_slots, size_t unit_bytes) noexcept {
    if (ram_slot < first_slot || first_slot < 0 || num_slots <= 0 || unit_bytes == 0u) return ~size_t{0};
    const int local = ram_slot - first_slot;
    if (local < 0 || local >= num_slots) return ~size_t{0};
    return static_cast<size_t>(local) * unit_bytes;
}

// Volta sm_70 mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 lane geometry:
//   own_row_in_tile(lane) = (lane & 3) + ((lane >> 4) & 1) * 4   (in 0..7)
//   c_row(lane)           = 4 * ((lane >> 4) & 1) + (lane & 1)   (rows owned by v0/v1/v4/v5)
//   c_row(lane) + 2                                              (rows owned by v2/v3/v6/v7)
// The two owning rows' per-block scales live in lanes (lane & ~2) and (lane | 2) within the same quad-pair!
inline constexpr int mma884_own_row(int lane) noexcept {
    return (lane & 3) + (((lane >> 4) & 1) << 2);
}
inline constexpr int mma884_c_row(int lane) noexcept {
    return (((lane >> 4) & 1) << 2) + (lane & 1);
}
inline constexpr int mma884_scale_lane0(int lane) noexcept {
    return lane & ~2;
}
inline constexpr int mma884_scale_lane2(int lane) noexcept {
    return lane | 2;
}
inline constexpr int mma884_qp(int lane) noexcept {
    return (lane >> 2) & 3;
}

}  // namespace strata::ds4::s46
