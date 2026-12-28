#pragma once
// Wave S45: Zero-disk-wait BSOA swap RAM preservation + ExpertStore dedup + Full-tail pinned backup.
// Pure-CPU testable helpers for:
//   - S45-A: Preserving copy_mode l.ram residency on BSOA VRAM->CPU swaps (refill from ExpertStore or file).
//   - S45-B: Skipping already-copied l.ram experts in ExpertStore::preload (frees 810 slots / ~8 GB for cold VRAM).
//   - S45-C: Full-tail pinned tail_bak coverage (st0=0) when tail_bak_cap >= tail_bytes (0 asymmetric peer misses).

#include "ds4_store_s26.hpp"

#include <cstdlib>

namespace strata::ds4::s45 {

inline bool bsoa_swap_ram_preserve_from_env(const char* env) noexcept {
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
}

inline bool bsoa_swap_ram_preserve_enabled() noexcept {
    static const bool on = bsoa_swap_ram_preserve_from_env(std::getenv("DS4_BSOA_SWAP_RAM"));
    return on;
}

inline bool preload_skip_copied_from_env(const char* env) noexcept {
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
}

inline bool preload_skip_copied_enabled() noexcept {
    static const bool on = preload_skip_copied_from_env(std::getenv("DS4_STORE_SKIP_COPIED"));
    return on;
}

inline bool tail_bak_full_cover_from_env(const char* env) noexcept {
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
}

inline bool tail_bak_full_cover_enabled() noexcept {
    static const bool on = tail_bak_full_cover_from_env(std::getenv("DS4_TAIL_BAK_FULL_COVER"));
    return on;
}

// Should ExpertStore preload skip expert `e` because copy_mode already holds its exact AoS copy in `l.ram`?
inline bool should_skip_preload_expert(bool copy_mode, int ram_slot, bool skip_copied_on) noexcept {
    return skip_copied_on && copy_mode && ram_slot >= 0;
}

// Extend S26 TailBakCoverage to cover all [0, tail_bytes) when the entire tail is already allocated & pinned
// (`tail_bak_cap >= tail_bytes`), while keeping exact restore bounds [b0, tail_bytes) untouched!
inline strata::ds4::s26::TailBakCoverage plan_tail_bak_coverage_s45(
    size_t b0,
    size_t tail_bytes,
    size_t tail_step,
    int tail_k,
    size_t tail_bak_cap,
    bool full_step_on,
    bool full_cover_on) noexcept {
    auto cov = strata::ds4::s26::plan_tail_bak_coverage(b0, tail_bytes, tail_step, tail_k, tail_bak_cap, full_step_on);
    if (full_cover_on && tail_step > 0u && tail_k > 0 && tail_bytes > 0u && tail_bak_cap >= tail_bytes) {
        cov.st0 = 0;
        cov.valid_b0 = 0u;
        cov.valid_end = tail_bytes;
    }
    return cov;
}

}  // namespace strata::ds4::s45
