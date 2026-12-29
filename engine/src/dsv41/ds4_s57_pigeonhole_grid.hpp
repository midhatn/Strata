#pragma once
// Wave S57: Mathematical Pigeonhole CTA grid bounds for BSOA decode buckets 2 (r>=4) & 3 (r>=9).
// Because `max_g` is at most total routed picks (`total_picks <= ne_max * k_picks`), the number of
// groups with >= R rows is strictly bounded by `floor(total_picks / R)` -> eliminates wasted empty
// persistent CTAs on single-agent DSpark verify (T=2..5) & small-batch decode (0-ULP exact!).

#include <algorithm>

namespace strata::ds4::s57 {

// Conservative max experts per token (DeepSeek-V4.1 k_exp = 8; max_g already caps at total routed picks <= ne_max * 8).
constexpr int kMaxPicksPerTok = 8;

inline int max_groups_with_min_rows(int max_g, int ne_max, int min_rows, bool has_q8) noexcept {
    if (max_g <= 0) return 0;
    if (!has_q8 || ne_max <= 0 || min_rows <= 1) return max_g;
    const int total_picks = ne_max * kMaxPicksPerTok;
    const int bound = total_picks / min_rows;
    return std::min(max_g, std::max(1, bound));
}

}  // namespace strata::ds4::s57
