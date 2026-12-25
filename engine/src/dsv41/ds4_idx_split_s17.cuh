#pragma once
// Cleanroom Wave S17 NVLink TP=2 bidirectional Top-K + candidate-block exchange for DS4_TP_IDX_SPLIT=1.
// Zero grid barriers (1 CTA), zero spills, CUDA-Graph capture/replay safe, 0 B VRAM when DS4_TP_IDX_SPLIT=0.

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
#include <cuda_runtime.h>
#endif

namespace strata::ds4::idx_s17 {

// Per-device scratch layout for DS4_TP_IDX_SPLIT=1:
//   [0 .. cap_t-1]         idx_self   (int32)
//   [cap_t .. 2*cap_t-1]   val_self   (float32)
//   [2*cap_t .. 3*cap_t-1] idx_peer   (int32, written by peer over NVLink P2P)
//   [3*cap_t .. 4*cap_t-1] val_peer   (float32, written by peer over NVLink P2P)
//   [4*cap_t .. 4*cap_t + cap_c - 1]     cidx_self  (int32, optional cand_src)
//   [.. + cap_c]                         cval_self  (float32)
//   [.. + cap_c]                         cidx_peer  (int32, written by peer)
//   [.. + cap_c]                         cval_peer  (float32, written by peer)
// Total for max_t=64, max_k=512 (cap_t=32768), max_ck=2048 (cap_c=131072):
//   (4 * 32768 + 4 * 131072) * 4 B = 2.50 MiB/dev (allocated ONLY when DS4_TP_IDX_SPLIT=1!).
constexpr int kMaxSplitT = 64;
constexpr int kMaxTopK = 512;
constexpr int kMaxCandK = 2048;
constexpr size_t kCapTop = (size_t) kMaxSplitT * (size_t) kMaxTopK;
constexpr size_t kCapCand = (size_t) kMaxSplitT * (size_t) kMaxCandK;
constexpr size_t kBufU32 = 4u * kCapTop + 4u * kCapCand;
constexpr size_t kBufBytes = kBufU32 * sizeof(uint32_t);

struct SplitScratch {
    uint32_t* buf = nullptr;      // peer-accessible cudaMalloc [kBufU32]
    unsigned* flags = nullptr;    // peer-accessible cudaMalloc [2]: [0]=ready, [1]=done
    unsigned seq = 0;

    int* idx_self() const { return reinterpret_cast<int*>(buf); }
    float* val_self() const { return reinterpret_cast<float*>(buf + kCapTop); }
    int* idx_peer() const { return reinterpret_cast<int*>(buf + 2u * kCapTop); }
    float* val_peer() const { return reinterpret_cast<float*>(buf + 3u * kCapTop); }
    int* cidx_self() const { return reinterpret_cast<int*>(buf + 4u * kCapTop); }
    float* cval_self() const { return reinterpret_cast<float*>(buf + 4u * kCapTop + kCapCand); }
    int* cidx_peer() const { return reinterpret_cast<int*>(buf + 4u * kCapTop + 2u * kCapCand); }
    float* cval_peer() const { return reinterpret_cast<float*>(buf + 4u * kCapTop + 3u * kCapCand); }
};

#if defined(__CUDACC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)

__device__ __forceinline__ unsigned ld_acq_sys_u32(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_rel_sys_u32(unsigned* p, unsigned v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// 1-CTA bidirectional NVLink P2P exchange of top-k (idx, val) and optional cand (cidx, cval) between TP=2 ranks.
// Step 1: Signal peer_ready = seq, wait until self_ready >= seq (guarantees peer's prior merge finished reading
//         peer's idx_peer/val_peer before we overwrite them!).
// Step 2: Push self -> peer's peer_dst buffers via 128-bit uint4 stores over NVLink, __threadfence_system().
// Step 3: Signal peer_done = seq, wait until self_done >= seq (guarantees our idx_peer/val_peer are globally visible!).
__global__ void __launch_bounds__(256) s17_p2p_idx_exchange_k(
    const uint32_t* __restrict__ idx_src, const uint32_t* __restrict__ val_src,
    uint32_t* __restrict__ peer_idx_dst, uint32_t* __restrict__ peer_val_dst, size_t n_top,
    const uint32_t* __restrict__ cidx_src, const uint32_t* __restrict__ cval_src,
    uint32_t* __restrict__ peer_cidx_dst, uint32_t* __restrict__ peer_cval_dst, size_t n_cand,
    unsigned* peer_ready, const unsigned* self_ready,
    unsigned* peer_done, const unsigned* self_done, unsigned seq) {
    const size_t tid = threadIdx.x;
    const size_t stride = blockDim.x;
    if (tid == 0) {
        st_rel_sys_u32(peer_ready, seq);
        while (ld_acq_sys_u32(self_ready) < seq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(50);
#endif
        }
    }
    __syncthreads();

    auto copy_u32 = [&](const uint32_t* s, uint32_t* d, size_t n) {
        if (n == 0 || s == nullptr || d == nullptr) return;
        if ((((uintptr_t) s | (uintptr_t) d) & 15u) == 0u) {
            const size_t n4 = n >> 2;
            const uint4* s4 = reinterpret_cast<const uint4*>(s);
            uint4* d4 = reinterpret_cast<uint4*>(d);
            for (size_t i = tid; i < n4; i += stride) d4[i] = s4[i];
            for (size_t i = (n4 << 2) + tid; i < n; i += stride) d[i] = s[i];
        } else {
            for (size_t i = tid; i < n; i += stride) d[i] = s[i];
        }
    };
    copy_u32(idx_src, peer_idx_dst, n_top);
    copy_u32(val_src, peer_val_dst, n_top);
    if (n_cand > 0) {
        copy_u32(cidx_src, peer_cidx_dst, n_cand);
        copy_u32(cval_src, peer_cval_dst, n_cand);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        st_rel_sys_u32(peer_done, seq);
        while (ld_acq_sys_u32(self_done) < seq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(50);
#endif
        }
    }
    __syncthreads();
}

#endif

}  // namespace strata::ds4::idx_s17
