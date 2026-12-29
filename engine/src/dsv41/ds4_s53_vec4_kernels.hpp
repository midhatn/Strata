#pragma once
// Wave S53: 128-bit float4 alignment & dimension guards for hc_chunk_scale_split_prenorm,
// hc_msn (80x/decode step), engram_gate (zero second hk HBM read), and gather_rows.

#include <cstdint>

namespace strata::ds4::s53 {

inline constexpr bool aligned16(uintptr_t addr) noexcept { return (addr & 15u) == 0u; }
inline constexpr bool aligned8(uintptr_t addr) noexcept { return (addr & 7u) == 0u; }

inline bool hc_chunk_f4_ok(int dim, uintptr_t h, uintptr_t w, uintptr_t x, uintptr_t x16) noexcept {
    const int dim4 = dim >> 2;
    return dim > 0 && (dim & 3) == 0 && dim4 <= 2048 &&
           aligned16(h) && (w == 0u || aligned16(w)) && aligned16(x) && (x16 == 0u || aligned8(x16));
}

inline bool hc_msn_f4_ok(int hc, int dim, uintptr_t h, uintptr_t w, uintptr_t x) noexcept {
    const int dim4 = dim >> 2;
    return hc == 4 && dim > 0 && (dim & 3) == 0 && dim4 <= 2048 &&
           aligned16(h) && (w == 0u || aligned16(w)) && aligned16(x);
}

inline bool engram_gate_f4_ok(int dim, uintptr_t h, uintptr_t kv, uintptr_t w) noexcept {
    const int dim4 = dim >> 2;
    return dim > 0 && (dim & 3) == 0 && dim4 <= 2048 &&
           aligned16(h) && aligned16(kv) && aligned16(w);
}

inline bool gather_f4_ok(int cols, uintptr_t x, uintptr_t out) noexcept {
    return cols > 0 && (cols & 3) == 0 && aligned16(x) && aligned16(out);
}

}  // namespace strata::ds4::s53
