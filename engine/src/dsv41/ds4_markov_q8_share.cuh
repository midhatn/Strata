// engine/src/dsv41/ds4_markov_q8_share.cuh - Split-aligned Q8_0 dp4a Markov share kernels for sm_70+ CUDA.
// Cleanroom implementation: stores per-rank Markov head shard as 16B-aligned int8_t weights + FP16 block scales
// (17 bytes per 32-element block, saving ~14.76 MiB/GPU on head_group vs F16) and runs a 1-CTA BF16->Q8 erow
// quantizer followed by a zero-SMEM, zero-barrier warp-per-row dp4a dot kernel using ld.global.cs.v2.u32.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace strata::ds4::mkq8 {

inline constexpr int kBlock = 32;
inline constexpr int kThreads = 256;

inline float f16_to_f32_host(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            uint32_t mm = m;
            int ee = -14;
            while ((mm & 0x400u) == 0) { mm <<= 1; --ee; }
            mm &= 0x3ffu;
            u = s | ((uint32_t) (ee + 127) << 23) | (mm << 13);
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    static_assert(sizeof(float) == sizeof(uint32_t));
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

inline float bf16_to_f32_host(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16_host(float f) {
    uint32_t u = 0;
    __builtin_memcpy(&u, &f, sizeof(u));
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xffu) - 127;
    uint32_t m = u & 0x7fffffu;
    if (e > 15) return (uint16_t) (s | 0x7bffu);
    if (e < -24) return (uint16_t) s;
    if (e < -14) {
        m |= 0x800000u;
        const int sh = -14 - e + 13;
        const uint32_t half = 1u << (sh - 1);
        return (uint16_t) (s | ((m + half) >> sh));
    }
    const uint32_t h_exp = (uint32_t) (e + 15) << 10;
    const uint32_t round_bit = (m & 0x1fffu) > 0x1000u || ((m & 0x1fffu) == 0x1000u && ((m >> 13) & 1u));
    uint32_t res = s | h_exp | (m >> 13);
    res += round_bit;
    return (uint16_t) res;
}

// Host-side split-aligned Q8_0 quantization of [vn, R] rows (F16 or BF16 source, R % 32 == 0).
inline void quantize_rows_split_q8(const uint16_t* src, bool is_bf16, int vn, int R,
                                   std::vector<int8_t>& out_w, std::vector<uint16_t>& out_s) {
    const int nblk = R / kBlock;
    out_w.resize((size_t) vn * (size_t) R);
    out_s.resize((size_t) vn * (size_t) nblk);
    for (int v = 0; v < vn; ++v) {
        const uint16_t* srow = src + (size_t) v * (size_t) R;
        int8_t* wrow = out_w.data() + (size_t) v * (size_t) R;
        uint16_t* scrow = out_s.data() + (size_t) v * (size_t) nblk;
        for (int b = 0; b < nblk; ++b) {
            float vals[kBlock];
            float amax = 0.0f;
            for (int i = 0; i < kBlock; ++i) {
                const uint16_t raw = srow[(size_t) b * kBlock + (size_t) i];
                const float x = is_bf16 ? bf16_to_f32_host(raw) : f16_to_f32_host(raw);
                vals[i] = x;
                const float ax = std::fabs(x);
                if (ax > amax) amax = ax;
            }
            const float df = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const uint16_t dh = f32_to_f16_host(df);
            scrow[b] = dh;
            const float d_real = f16_to_f32_host(dh);
            const float inv = d_real > 0.0f ? (1.0f / d_real) : 0.0f;
            int8_t* wb = wrow + (size_t) b * kBlock;
            for (int i = 0; i < kBlock; ++i) {
                const float qf = vals[i] * inv;
                const float clamped = std::max(-127.0f, std::min(127.0f, std::round(qf)));
                wb[i] = (int8_t) clamped;
            }
        }
    }
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDACC__)

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}

__device__ __forceinline__ uint2 ld_global_cs_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t ld_global_cs_u16(const void* ptr) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float warp_sum_mkq8(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// 1-CTA quantizer of `n` BF16 erows [n, R] into packed int32_t [n, R/4] + FP32 block scales [n, R/32].
__global__ void __launch_bounds__(kThreads) quantize_erows_q8_kernel(
    const uint16_t* __restrict__ erows, int32_t* __restrict__ eq, float* __restrict__ es, int n, int R) {
    const int nblk = R >> 5;
    const int tot = n * nblk;
    const int wid = (int) blockIdx.x * (kThreads / 32) + (int) (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int stride = (int) gridDim.x * (kThreads / 32);
    for (int b = wid; b < tot; b += stride) {
        const float val = bf16_to_f32_dev(erows[(size_t) b * 32u + (size_t) lane]);
        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float sc = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        int q = sc > 0.0f ? __float2int_rn(val / sc) : 0;
        q = max(-127, min(127, q));
        const uint32_t b0 = (uint32_t) (q & 0xff);
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
        if ((lane & 3) == 0) {
            eq[b * 8 + (lane >> 2)] = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        if (lane == 0) es[b] = sc;
    }
}

// Fast specialized zero-SMEM, zero-barrier kernel for R == 256 (all 8 blocks held in registers across 32 lanes).
__global__ void __launch_bounds__(kThreads) markov_share_batch_q8_r256_kernel(
    float* __restrict__ logits_base, size_t row_stride, const int8_t* __restrict__ Hw,
    const uint16_t* __restrict__ Hs, const int32_t* __restrict__ eq, const float* __restrict__ es,
    int n, int T, int step, int vn) {
    const int lane = threadIdx.x & 31;
    const int v = (int) blockIdx.x * (kThreads / 32) + (int) (threadIdx.x >> 5);
    if (v >= vn) return;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const uint2 w2 = ld_global_cs_u2(Hw + (size_t) v * 256u + (size_t) blk * 32u + (size_t) sub * 8u);
    const float hs = __half2float(__ushort_as_half(ld_global_cs_u16(Hs + (size_t) v * 8u + (size_t) blk)));
    const int e_off = blk * 8 + sub * 2;
    for (int s = 0; s < n; ++s) {
        const int2 e2 = *(const int2*) (eq + (size_t) s * 64u + (size_t) e_off);
        int dp = __dp4a((int) w2.x, e2.x, 0);
        dp = __dp4a((int) w2.y, e2.y, dp);
        float acc = warp_sum_mkq8((float) dp * (hs * __ldg(es + (size_t) s * 8u + (size_t) blk)));
        if (lane == 0) logits_base[(size_t) (s * T + step) * row_stride + (size_t) v] += acc;
    }
}

// General zero-SMEM, zero-barrier kernel for any R > 0 with R % 32 == 0.
__global__ void __launch_bounds__(kThreads) markov_share_batch_q8_gen_kernel(
    float* __restrict__ logits_base, size_t row_stride, const int8_t* __restrict__ Hw,
    const uint16_t* __restrict__ Hs, const int32_t* __restrict__ eq, const float* __restrict__ es,
    int n, int T, int step, int vn, int R) {
    const int lane = threadIdx.x & 31;
    const int v = (int) blockIdx.x * (kThreads / 32) + (int) (threadIdx.x >> 5);
    if (v >= vn) return;
    const int nblk = R >> 5;
    const int r4 = R >> 2;
    const int sub = lane & 3;
    const int8_t* wr = Hw + (size_t) v * (size_t) R;
    const uint16_t* sr = Hs + (size_t) v * (size_t) nblk;
    for (int s = 0; s < n; ++s) {
        const int32_t* eqs = eq + (size_t) s * (size_t) r4;
        const float* ess = es + (size_t) s * (size_t) nblk;
        float acc = 0.0f;
        for (int blk = (lane >> 2); blk < nblk; blk += 8) {
            const uint2 w2 = ld_global_cs_u2(wr + (size_t) blk * 32u + (size_t) sub * 8u);
            const float hs = __half2float(__ushort_as_half(ld_global_cs_u16(sr + blk)));
            const int2 e2 = *(const int2*) (eqs + (size_t) blk * 8u + (size_t) sub * 2u);
            int dp = __dp4a((int) w2.x, e2.x, 0);
            dp = __dp4a((int) w2.y, e2.y, dp);
            acc += (float) dp * (hs * __ldg(ess + blk));
        }
        acc = warp_sum_mkq8(acc);
        if (lane == 0) logits_base[(size_t) (s * T + step) * row_stride + (size_t) v] += acc;
    }
}

inline void markov_share_q8(float* logits, const int8_t* Hw, const uint16_t* Hs, const uint16_t* erow,
                            int32_t* eq_scratch, float* es_scratch, int vn, int R, cudaStream_t s) {
    if (vn <= 0 || R <= 0 || (R & 31) != 0) return;
    quantize_erows_q8_kernel<<<1, kThreads, 0, s>>>(erow, eq_scratch, es_scratch, 1, R);
    const int grid = (vn + (kThreads / 32) - 1) / (kThreads / 32);
    if (R == 256)
        markov_share_batch_q8_r256_kernel<<<grid, kThreads, 0, s>>>(logits, (size_t) vn, Hw, Hs, eq_scratch, es_scratch, 1, 1, 0, vn);
    else
        markov_share_batch_q8_gen_kernel<<<grid, kThreads, 0, s>>>(logits, (size_t) vn, Hw, Hs, eq_scratch, es_scratch, 1, 1, 0, vn, R);
}

inline void markov_share_batch_q8(float* logits_base, size_t row_stride, const int8_t* Hw, const uint16_t* Hs,
                                  const uint16_t* erows, int32_t* eq_scratch, float* es_scratch,
                                  int n, int T, int step, int vn, int R, cudaStream_t s) {
    if (n <= 0 || vn <= 0 || R <= 0 || (R & 31) != 0) return;
    const int q_blocks = std::min(8, std::max(1, (n * (R >> 5) + (kThreads / 32) - 1) / (kThreads / 32)));
    quantize_erows_q8_kernel<<<q_blocks, kThreads, 0, s>>>(erows, eq_scratch, es_scratch, n, R);
    const int grid = (vn + (kThreads / 32) - 1) / (kThreads / 32);
    if (R == 256)
        markov_share_batch_q8_r256_kernel<<<grid, kThreads, 0, s>>>(
            logits_base, row_stride, Hw, Hs, eq_scratch, es_scratch, n, T, step, vn);
    else
        markov_share_batch_q8_gen_kernel<<<grid, kThreads, 0, s>>>(
            logits_base, row_stride, Hw, Hs, eq_scratch, es_scratch, n, T, step, vn, R);
}

// Copy small integer arrays (e.g. flow_layer compacted bounds) into VRAM via kernel parameter memory (cmem[0]),
// bypassing the single H2D Copy Engine FIFO so compute streams never suffer HOL stalls behind DMA expert bursts.
struct SmallIntParam {
    static constexpr int kCap = 64;
    int v[kCap];
};

__global__ void __launch_bounds__(64) copy_small_int_param_kernel(int* __restrict__ dst, SmallIntParam p, int count) {
    const int i = (int) threadIdx.x;
    if (i < count) dst[i] = p.v[i];
}

inline void copy_ints_to_vram_no_ce(int* dst, const int* src, int count, cudaStream_t s) {
    for (int off = 0; off < count; off += SmallIntParam::kCap) {
        const int n = std::min(SmallIntParam::kCap, count - off);
        SmallIntParam p{};
        for (int i = 0; i < n; ++i) p.v[i] = src[off + i];
        copy_small_int_param_kernel<<<1, 64, 0, s>>>(dst + off, p, n);
    }
}

#endif   // !STRATA_USE_HIP && !STRATA_METAL && __CUDACC__

}   // namespace strata::ds4::mkq8