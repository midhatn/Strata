#pragma once
// Wave S59-B (Item #6): 0-ULP Last-Layer (L39) FFN/MoE Tail-Row Slice.
// After L39 attention updates the full SWA KV window over all T rows, only the trailing `keep` rows
// (`128` for DSpark taps [37,38,39] + lm_head, or `1` when DSpark is off) are ever consumed after L39!

#include <algorithm>
#include <cstdlib>

namespace strata::ds4::s59 {

inline bool l39_ffn_slice_from_env(const char* env) noexcept {
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
}

inline bool l39_ffn_slice_enabled() noexcept {
    static const bool on = l39_ffn_slice_from_env(std::getenv("DS4_L39_FFN_SLICE"));
    return on;
}

// Compute trailing FFN row count to keep on layer `il` (`keep == T` means no slice).
inline int l39_ffn_keep_rows(int il, int nl, bool is_mtp, bool logits_all, int n_mtp, int T,
                             int tap_cap = 128) noexcept {
    if (is_mtp || logits_all || nl <= 0 || il != nl - 1 || T <= 1) return T;
    const int keep = (n_mtp > 0) ? std::max(1, tap_cap) : 1;
    return (T > keep) ? keep : T;
}

}  // namespace strata::ds4::s59
