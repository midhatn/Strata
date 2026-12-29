#pragma once
// Wave S54: Zero-VRAM Big-Batch run_set() planner repurposing dead part-1 attention+indexer scratch
// (`c.q .. c.scores`, strictly before `c.bm`/`c.bounds`/`c.w16`) during FFN expert execution.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::ds4::s54 {

inline bool runset_big_batch_from_env(const char* env) noexcept {
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
}

inline bool runset_big_batch_enabled() noexcept {
    static const bool on = runset_big_batch_from_env(std::getenv("DS4_RUNSET_BIG_BATCH"));
    return on;
}

inline constexpr size_t align256_up(size_t v) noexcept { return (v + 255u) & ~size_t{255u}; }

struct BigRunsetPlan {
    bool active = false;
    int row_cap = 0;
    size_t y_off = 0;
    size_t y_bytes = 0;
    size_t h16_off = 0;
    size_t h16_bytes = 0;
    size_t total_bytes = 0;
};

// Plan largest row_cap (aligned down to 256 rows, capped at max_rows_cap=16384) whose
// y_buf [row_cap x D f32] + h16_buf [(row_cap + h16_pad) x FF f16] fit non-overlapping
// inside `scratch_bytes` with 256-byte alignment. Only activates when row_cap > base_c.
inline BigRunsetPlan plan_runset_big_batch(int base_c, int D, int FF, int h16_pad,
                                           size_t scratch_bytes, uintptr_t scratch_addr,
                                           int max_rows_cap = 16384) noexcept {
    BigRunsetPlan p{};
    p.row_cap = base_c;
    if (base_c <= 0 || D <= 0 || FF <= 0 || h16_pad < 0 || scratch_bytes == 0u || (scratch_addr & 255u) != 0u)
        return p;
    const size_t per_row = static_cast<size_t>(D) * sizeof(float) + static_cast<size_t>(FF) * sizeof(uint16_t);
    const size_t fixed_pad = static_cast<size_t>(h16_pad) * static_cast<size_t>(FF) * sizeof(uint16_t) + 512u;
    if (scratch_bytes <= fixed_pad || per_row == 0u) return p;
    size_t r = (scratch_bytes - fixed_pad) / per_row;
    r = (r / 256u) * 256u;
    if (r > static_cast<size_t>(max_rows_cap)) r = static_cast<size_t>(max_rows_cap);
    if (r <= static_cast<size_t>(base_c)) return p;

    const size_t yb = align256_up(r * static_cast<size_t>(D) * sizeof(float));
    const size_t hb = align256_up((r + static_cast<size_t>(h16_pad)) * static_cast<size_t>(FF) * sizeof(uint16_t));
    if (yb + hb > scratch_bytes) return p;

    p.active = true;
    p.row_cap = static_cast<int>(r);
    p.y_off = 0u;
    p.y_bytes = yb;
    p.h16_off = yb;
    p.h16_bytes = hb;
    p.total_bytes = yb + hb;
    return p;
}

}  // namespace strata::ds4::s54
