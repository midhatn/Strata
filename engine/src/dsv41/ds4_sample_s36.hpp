#pragma once
// Wave S36: Single-Sync Speculative Bonus / Coalesced Greedy Sampling + 1CatRT #2324 SM70 Split-K=8 Policy.

#include <algorithm>
#include <cstdlib>

namespace strata::ds4::s36 {

// 1CatRT #2324: on 80-SM Volta V100, short dense projections (e.g. wkv_a n=576 -> 9 tiles of 64,
// router n=384 -> 6 tiles) leave 55%+ of SMs idle at sk=4. Use sk=8 when tiles <= 16 and k-blocks >= 8.
inline int sm70_wmma_split_k(int tiles, int nblk, int med_thr, int lo_thr) noexcept {
    int sk = (tiles <= 16) ? 8 : ((tiles < med_thr) ? 4 : (tiles <= lo_thr ? 2 : 1));
    if (sk > nblk) sk = nblk;
    return std::max(1, sk);
}

inline bool single_sync_sample_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("DS4_SINGLE_SYNC_SAMPLE");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

}  // namespace strata::ds4::s36
