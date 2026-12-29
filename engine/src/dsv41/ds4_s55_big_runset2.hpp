#pragma once
// Wave S55: Split-Buffer 8,192-Row Big-Batch run_set() (y_use in dead part-1 slab, h16_use in dead c.y ->
// 16,384 expert rows in 2 batches instead of 3!) + Coalesced flow_layer() VRAM batching.

#include "ds4_s54_big_runset.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::ds4::s55 {

inline bool flow_vram_coalesce_from_env(const char* env) noexcept {
    return env != nullptr && *env != '\0' && std::atoi(env) != 0;   // opt-in default 0 (preserves run_vram/DMA overlap!)
}

inline bool flow_vram_coalesce_enabled() noexcept {
    static const bool on = flow_vram_coalesce_from_env(std::getenv("DS4_FLOW_VRAM_COALESCE"));
    return on;
}

struct SplitRunsetPlan {
    bool active = false;
    bool h16_in_cy = false;   // true: y_use = scratch[0..], h16_use = c.y[0..]; false: both in scratch
    int row_cap = 0;
    size_t y_off = 0;
    size_t h16_off = 0;
};

// Plan maximum row_cap (256-row aligned, up to max_rows_cap=16384):
//   Option A (split): y_use in dead part-1 `scratch_bytes`, h16_use in dead `cy_bytes` (41.94 MiB -> fits 18K+ rows!).
//   Option B (single-slab Wave S54 fallback): both y_use & h16_use inside `scratch_bytes`.
// Picks whichever achieves the strictly larger row_cap (> base_c).
inline SplitRunsetPlan plan_split_runset(int base_c, int D, int FF, int h16_pad,
                                         size_t scratch_bytes, uintptr_t scratch_addr,
                                         size_t cy_bytes, uintptr_t cy_addr,
                                         int max_rows_cap = 16384) noexcept {
    SplitRunsetPlan best{};
    best.row_cap = base_c;

    // Option B: S54 single-slab baseline
    const auto s54 = strata::ds4::s54::plan_runset_big_batch(base_c, D, FF, h16_pad, scratch_bytes, scratch_addr, max_rows_cap);
    if (s54.active) {
        best.active = true;
        best.h16_in_cy = false;
        best.row_cap = s54.row_cap;
        best.y_off = s54.y_off;
        best.h16_off = s54.h16_off;
    }

    // Option A: Split (y_use exclusively in dead part-1 scratch, h16_use in dead c.y!)
    if (base_c > 0 && D > 0 && FF > 0 && h16_pad >= 0 &&
        scratch_bytes > 0u && (scratch_addr & 255u) == 0u &&
        cy_bytes > 0u && (cy_addr & 15u) == 0u) {
        const size_t r_y = scratch_bytes / (static_cast<size_t>(D) * sizeof(float));
        const size_t h_per = static_cast<size_t>(FF) * sizeof(uint16_t);
        const size_t h_cap_rows = h_per > 0u ? (cy_bytes / h_per) : 0u;
        const size_t r_h = h_cap_rows > static_cast<size_t>(h16_pad) ? (h_cap_rows - static_cast<size_t>(h16_pad)) : 0u;
        size_t r = std::min(r_y, r_h);
        r = (r / 256u) * 256u;
        if (r > static_cast<size_t>(max_rows_cap)) r = static_cast<size_t>(max_rows_cap);
        if (r > static_cast<size_t>(best.row_cap)) {
            const size_t yb = r * static_cast<size_t>(D) * sizeof(float);
            const size_t hb = (r + static_cast<size_t>(h16_pad)) * h_per;
            if (yb <= scratch_bytes && hb <= cy_bytes) {
                best.active = true;
                best.h16_in_cy = true;
                best.row_cap = static_cast<int>(r);
                best.y_off = 0u;
                best.h16_off = 0u;
            }
        }
    }
    return best;
}

inline bool should_flush_vram_slice(int pending_rows, int row_cap) noexcept {
    if (pending_rows <= 0) return false;
    const int thr = std::max(1024, row_cap / 2);
    return pending_rows >= thr;
}

}  // namespace strata::ds4::s55
