#pragma once
// Wave S32: 1CatRT #2369-inspired Single-Read LM Head column batching for Volta SM70 (rows=9..64).
// Eliminates 2x-3x redundant 454 MB Q5_K/Q8_0/BF16 LM-head HBM2 reads on 9..23-row speculative & swarm steps
// by routing rows=9..32 in a single gemm_*_mma884 pass (per=32) and rows>=q5k_min_t in a single gemm_q5k_wmma pass (per=kWin).

#include <algorithm>

namespace strata::ds4::s32 {

// Format constants matching ds4_gguf.cu (kFmtBF16=1, kFmtQ8_0=3, kFmtGG=4) and ds4_iq.cuh (kQ5_K=13).
inline int head_single_read_per(int fmt, int K, int rows, int kWin, int default_per,
                                bool q5k_wmma_on, int q5k_min_t,
                                bool mma884_on, int mma884_mask,
                                int fmt_gg, int k_q5k, int fmt_q8_0, int fmt_bf16) noexcept {
    if (rows <= default_per) return default_per;
    if (fmt == fmt_gg && K == k_q5k) {
        if (q5k_wmma_on && rows >= q5k_min_t) return kWin;
        if (mma884_on && (mma884_mask & 1) != 0) return std::min(kWin, 32);
    }
    if (mma884_on) {
        if (fmt == fmt_q8_0 && (mma884_mask & 2) != 0) return std::min(kWin, 32);
        if (fmt == fmt_bf16 && (mma884_mask & 4) != 0) return std::min(kWin, 32);
    }
    return default_per;
}

}  // namespace strata::ds4::s32
