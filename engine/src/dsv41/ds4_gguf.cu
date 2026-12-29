// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_gguf.cu - a GGUF's BF16 matrices and MXFP4 experts on the device (see ds4_gguf.cuh).
#include "ds4_launch.h"   // strata_ds4_launch: <<<>>> on CUDA and HIP, a dispatch on Metal
#include "ds4_gguf.cuh"
#include "ds4_s69_gv100.hpp"
#include "ds4_bsoa_s22.hpp"
#if defined(STRATA_METAL)
#include <ds4_metal_host.h>
#endif

#include "ds4_iq.cuh"
#if defined(STRATA_METAL)
#include "ds4_gguf_cpu.hpp"   // gg_row_to_bf16 (the DS4_DBG_IQ check)
#endif
#include "ds4_numerics.cuh"

#include <cuda_fp16.h>
#if !defined(STRATA_USE_HIP)
#include <mma.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::ds4::gguf {
namespace {

std::atomic<int> g_errors{0};

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ds4 gguf %s: %s\n", what, cudaGetErrorString(e));
        g_errors.fetch_add(1, std::memory_order_relaxed);
    }
}
void fail(const char* what) {
    std::fprintf(stderr, "ds4 gguf %s\n", what);
    g_errors.fetch_add(1, std::memory_order_relaxed);
}

constexpr int kWarps = 8, kThreads = kWarps * 32;
constexpr int kMaxEnt = 64;   // a group's entries in one pass (a window's tokens at most)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return *p;
#endif
}
__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* p) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}
__device__ __forceinline__ uint16_t ld_cs_u16(const uint16_t* p) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint16_t v;
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}
__device__ __forceinline__ uint8_t ld_cs_u8(const uint8_t* p) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return (uint8_t) v;
#else
    return *p;
#endif
}

// ---------------------------------------------------------------- BF16 matrices
struct BfJob {
    const void* w;
    size_t ld;          // values a row (BF16), bytes a row (MXFP4)
    const float* x;
    size_t xcs;
    float* y;
    size_t ycs;
    const float* bias;
    float alpha;
    int k, n, ncol;
    const int8_t* xq;   // (Q8_0: the activations rounded to int8, q8_quant's)
    const float* xd;
};
struct BfJobs {
    BfJob j[x3::kMaxMvJobs];
};

// grid (max rows / 8, jobs): a warp a row, each of its activations' dot in F32 - a lane 8 BF16 weights (16 bytes) and
// 8 activations a step (VEC), or one of each (rows or activations not 16-byte aligned)
template <int NC, bool VEC>
__global__ void __launch_bounds__(kThreads) bf16_mv_kernel(const BfJobs J) {
    const BfJob& b = J.j[blockIdx.y];
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= b.n) return;
    const uint16_t* w = (const uint16_t*) b.w + (size_t) row * b.ld;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    if (VEC) {
        for (int i = lane * 8; i < b.k; i += 256) {
            const uint4 q = ld_cs_u4((const uint4*) (w + i));
            const float wf[8] = {__uint_as_float(q.x << 16), __uint_as_float(q.x & 0xffff0000u),
                                 __uint_as_float(q.y << 16), __uint_as_float(q.y & 0xffff0000u),
                                 __uint_as_float(q.z << 16), __uint_as_float(q.z & 0xffff0000u),
                                 __uint_as_float(q.w << 16), __uint_as_float(q.w & 0xffff0000u)};
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) {
                    const float4* xp = (const float4*) (b.x + c * b.xcs + i);
                    const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                    float a = acc[c];
                    a = fmaf(wf[0], x0.x, a);
                    a = fmaf(wf[1], x0.y, a);
                    a = fmaf(wf[2], x0.z, a);
                    a = fmaf(wf[3], x0.w, a);
                    a = fmaf(wf[4], x1.x, a);
                    a = fmaf(wf[5], x1.y, a);
                    a = fmaf(wf[6], x1.z, a);
                    a = fmaf(wf[7], x1.w, a);
                    acc[c] = a;
                }
        }
    } else {
        for (int i = lane; i < b.k; i += 32) {
            const float wf = __uint_as_float((uint32_t) ld_cs_u16(w + i) << 16);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) acc[c] = fmaf(wf, b.x[c * b.xcs + i], acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

// Multi-column BF16 GEMV (NC >= 2, VEC): stages KT*256 activations per CTA into bank-conflict-free shared memory
// and computes NR output rows per warp (each row unpacks its 8 BF16 weights once across all NC columns).
template <int NC, int NR, int KT>
__global__ void __launch_bounds__(kThreads) bf16_mv_sm_kernel(const BfJobs J) {
    constexpr int STEP = KT * 256;
    const BfJob& b = J.j[blockIdx.y];
    const int row_base = blockIdx.x * (kWarps * NR);
    if (row_base >= b.n) return;
    __shared__ __align__(16) float4 sm_x[NC][KT * 2][34];

    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5, lane = tid & 31;
    const int row0 = row_base + wp * NR;

    float acc[NR][NC];
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;

    for (int i0 = 0; i0 < b.k; i0 += STEP) {
        const int rem_f4 = min(STEP >> 2, (b.k - i0) >> 2);
        if (KT == 2 && rem_f4 == 128) {
            const int tot = b.ncol * 128;
            for (int idx = tid; idx < tot; idx += kThreads) {
                const int c = idx >> 7, f = idx & 127;
                sm_x[c][(f >> 6) * 2 + (f & 1)][(f & 63) >> 1] =
                    __ldg((const float4*) (b.x + (size_t) c * b.xcs + i0) + f);
            }
        } else if (rem_f4 == 64) {
            const int tot = b.ncol * 64;
            for (int idx = tid; idx < tot; idx += kThreads) {
                const int c = idx >> 6, f = idx & 63;
                sm_x[c][f & 1][f >> 1] = __ldg((const float4*) (b.x + (size_t) c * b.xcs + i0) + f);
            }
        } else {
            const int tot = b.ncol * rem_f4;
            for (int idx = tid; idx < tot; idx += kThreads) {
                const int c = idx / rem_f4, f = idx - c * rem_f4;
                sm_x[c][(f >> 6) * 2 + (f & 1)][(f & 63) >> 1] =
                    __ldg((const float4*) (b.x + (size_t) c * b.xcs + i0) + f);
            }
        }
        __syncthreads();

#pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            const int i = i0 + kt * 256 + lane * 8;
            if (i < b.k) {
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    const int row = row0 + r;
                    if (row < b.n) {
                        const uint4 q = ld_cs_u4((const uint4*) ((const uint16_t*) b.w + (size_t) row * b.ld + i));
                        const float wf[8] = {__uint_as_float(q.x << 16), __uint_as_float(q.x & 0xffff0000u),
                                             __uint_as_float(q.y << 16), __uint_as_float(q.y & 0xffff0000u),
                                             __uint_as_float(q.z << 16), __uint_as_float(q.z & 0xffff0000u),
                                             __uint_as_float(q.w << 16), __uint_as_float(q.w & 0xffff0000u)};
#pragma unroll
                        for (int c = 0; c < NC; ++c)
                            if (c < b.ncol) {
                                const float4 x0 = sm_x[c][kt * 2][lane];
                                const float4 x1 = sm_x[c][kt * 2 + 1][lane];
                                float a = acc[r][c];
                                a = fmaf(wf[0], x0.x, a);
                                a = fmaf(wf[1], x0.y, a);
                                a = fmaf(wf[2], x0.z, a);
                                a = fmaf(wf[3], x0.w, a);
                                a = fmaf(wf[4], x1.x, a);
                                a = fmaf(wf[5], x1.y, a);
                                a = fmaf(wf[6], x1.z, a);
                                a = fmaf(wf[7], x1.w, a);
                                acc[r][c] = a;
                            }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int row = row0 + r;
        if (row >= b.n) continue;
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const float v = warp_sum(acc[r][c]);
                if (lane == 0) b.y[(size_t) c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
            }
    }
}



__global__ void q8_rows_kernel(const uint8_t* __restrict__ w, size_t ld, int k, int n, uint16_t* __restrict__ dst,
                               bool bf16) {
    const size_t total = (size_t) n * (size_t) k;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const size_t r = i / (size_t) k, c = i - r * (size_t) k;
        const uint8_t* p = w + r * ld + (c / 32) * kQ8Bytes;
        const float v = __half2float(__ushort_as_half(*(const uint16_t*) p)) * (float) (int8_t) p[2 + c % 32];
        dst[i] = bf16 ? strata::ds4::bf16_rn(v) : __half_as_ushort(__float2half_rn(v));
    }
}

__global__ void bf16_rows_kernel(const uint16_t* __restrict__ w, size_t ld, int k, int n, uint16_t* __restrict__ dst,
                                 bool bf16) {
    const size_t total = (size_t) n * (size_t) k;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const size_t r = i / (size_t) k, c = i - r * (size_t) k;
        const uint16_t b = w[r * ld + c];
        dst[i] = bf16 ? b : __half_as_ushort(__float2half_rn(__uint_as_float((uint32_t) b << 16)));
    }
}

// ---------------------------------------------------------------- MXFP4 experts
__device__ __forceinline__ float e8m0_half(uint32_t e) {   // 2^(e - 128), ggml's GGML_E8M0_TO_FP32_HALF
    return __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
}
__device__ __forceinline__ void lut_init(float* lut) {
    if (threadIdx.x < 16) {
        const float v[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f};
        lut[threadIdx.x] = threadIdx.x < 8 ? v[threadIdx.x] : -v[threadIdx.x - 8];
    }
}
// block p's 32 values, exactly (a code times a power of two)
__device__ __forceinline__ void mx_block(const uint8_t* __restrict__ p, const float* lut, float* w) {
    const float d = e8m0_half(ld_cs_u8(p));
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t q = ld_cs_u8(p + 1 + j);
        w[j] = lut[q & 15u] * d;
        w[j + 16] = lut[q >> 4] * d;
    }
}
__device__ __forceinline__ float swiglu(float gv, float uv, float limit) {
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    return __fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv))), uv);
}
__device__ __forceinline__ float combine(const float* plan_w, const float* p, int k, const float* cpu_part, float sh) {
    float m = 0.0f;
    for (int i = 0; i < k; ++i) m = __fmaf_rn(plan_w[i], p[i], m);
    if (cpu_part != nullptr) m = __fadd_rn(m, *cpu_part);
    return __fadd_rn(m, sh);
}

// a Q8_0 block's 32 values, exactly (an FP16 scale times an int8; the block is only 2-byte aligned)
__device__ __forceinline__ void q8_block(const uint8_t* __restrict__ p, float* w) {
    const float d = __half2float(__ushort_as_half(ld_cs_u16((const uint16_t*) p)));
    const uint16_t* q = (const uint16_t*) (p + 2);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint16_t v = ld_cs_u16(q + j);
        w[2 * j] = d * (float) (int8_t) (v & 0xff);
        w[2 * j + 1] = d * (float) (int8_t) (v >> 8);
    }
}

// ---- int8 activations (llama.cpp's MMVQ: its q8_1 blocks' rounding)
// rows of k F32 values (row r at x + r ldx; k % 32 == 0) -> q[r][k] int8 and d[r][k / 32] = max|x| / 127 per 32
__global__ void __launch_bounds__(kThreads) q8_quant_kernel(const float* __restrict__ x, size_t ldx, int k,
                                                            int8_t* __restrict__ q, float* __restrict__ d,
                                                            float2* __restrict__ ds,
                                                            int k_picks, const unsigned long long* plan_ptr) {
    const int r = k_picks < 8 ? ((int) blockIdx.y / k_picks) * 8 + ((int) blockIdx.y % k_picks) : (int) blockIdx.y;
    if (plan_ptr != nullptr && plan_ptr[r] == 0ull) return;
    const int b = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b * 32 >= k) return;
    const float v = x[(size_t) r * ldx + (size_t) b * 32 + lane];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = am / 127.0f;
    const int qi = am > 0.0f ? __float2int_rn(v / sc) : 0;
    q[(size_t) r * k + (size_t) b * 32 + lane] = (int8_t) qi;
    if (ds != nullptr) {
        int qs = qi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
        if (lane == 0) {
            const size_t idx = (size_t) r * (k / 32) + b;
            d[idx] = sc;
            ds[idx] = make_float2(sc, (float) qs);
        }
    } else if (lane == 0) {
        d[(size_t) r * (k / 32) + b] = sc;
    }
}
void q8_quant_ds(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, float2* ds, cudaStream_t s) {
    const dim3 grid((unsigned) ((k / 32 + kWarps - 1) / kWarps), (unsigned) rows);
#if defined(STRATA_METAL)
    if (ds == nullptr && ::strata::dsv41::metal_host::q8_quant_rows(x, ldx, rows, k, (int8_t*) q, d)) return;
#endif
    strata_ds4_launch(q8_quant_kernel, grid, kThreads, 0, s, x, ldx, k, q, d, ds, 8, (const unsigned long long*) nullptr);
}
void q8_quant(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, cudaStream_t s) {
    q8_quant_ds(x, ldx, rows, k, q, d, nullptr, s);
}

// ---- the low-bit experts' activations as the CPU lane rounds them (ggml's Q8_K, quantize_row_q8_K_ref, ggml-cpu's
// on x86): per 256 values max = the signed value of the largest magnitude (the first one), iscale = -127 / max, q =
// min(127, nearest_int(iscale x)) - the product rounded to F32 before the magic-number rounding, as the source does
// (src/kernels/cuda/quantize_act.cu's note) - and d = 1 / iscale, written to each of the 256's eight 32-blocks of d:
// the kernels' sums then take the CPU lane's int8 values and scale, so an expert gives the same sums on either lane
// (up to their order, as MXFP4's do) wherever the placement, the expert cache or the PCIe lane puts it: Maya-S's
// tokens no longer depend on the placement (Strix Halo, --vram-experts 1.0 vs 0.85: 96 of 96 tokens the same, 50 with
// the per-32 rounding), the KL against the FP8 reference the same (0.162 against 0.171, two sequences), the kernels
// as fast (6 IQ2_XXS / IQ3_XXS experts 275 against 280 us).  DS4_IQ_Q8K=0: the per-32 rounding (q8_1's), as before
__device__ __forceinline__ int q8k_nearest(float fval) {   // ggml's nearest_int
    const float val = __fadd_rn(fval, 12582912.0f);
    int i;
    memcpy(&i, &val, 4);
    return (i & 0x007fffff) - 0x00400000;
}
__global__ void __launch_bounds__(256) q8k_quant_kernel(const float* __restrict__ x, size_t ldx, int k,
                                                        int8_t* __restrict__ q, float* __restrict__ d,
                                                        int k_picks, const unsigned long long* plan_ptr) {
    __shared__ float s_am[8];
    __shared__ int s_at[8];
    const int r = k_picks < 8 ? ((int) blockIdx.y / k_picks) * 8 + ((int) blockIdx.y % k_picks) : (int) blockIdx.y;
    if (plan_ptr != nullptr && plan_ptr[r] == 0ull) return;
    const int j = (int) threadIdx.x, lane = j & 31, w = j >> 5;
    const size_t at = (size_t) blockIdx.x * 256 + (size_t) j;
    const float v = x[(size_t) r * ldx + at];
    float am = fabsf(v);
    int ix = j;   // (the first index of the largest magnitude: ties keep the lower one)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, am, o);
        const int oi = __shfl_xor_sync(0xffffffffu, ix, o);
        if (oa > am || (oa == am && oi < ix)) am = oa, ix = oi;
    }
    if (lane == 0) s_am[w] = am, s_at[w] = ix;
    __syncthreads();
    if (j == 0) {
        for (int i = 1; i < 8; ++i)
            if (s_am[i] > s_am[0] || (s_am[i] == s_am[0] && s_at[i] < s_at[0])) s_am[0] = s_am[i], s_at[0] = s_at[i];
    }
    __syncthreads();
    const float amax = s_am[0];
    int8_t qv = 0;
    float dv = 0.0f;
    if (amax > 0.0f) {
        const float mx = x[(size_t) r * ldx + (size_t) blockIdx.x * 256 + (size_t) s_at[0]];
        const float iscale = __fdiv_rn(-127.0f, mx);
        qv = (int8_t) min(127, q8k_nearest(__fmul_rn(iscale, v)));
        dv = __fdiv_rn(1.0f, iscale);
    }
    q[(size_t) r * k + at] = qv;
    if (lane == 0) d[(size_t) r * (k / 32) + at / 32] = dv;
}
void q8k_quant(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, cudaStream_t s) {
    strata_ds4_launch(q8k_quant_kernel, dim3((unsigned) (k / 256), (unsigned) rows), 256, 0, s, x, ldx, k, q, d, 8,
                      (const unsigned long long*) nullptr);
}
// the low-bit experts' activations: Q8_K's rounding (the CPU lane's; DS4_IQ_Q8K=1 turns it on; off: q8_1's, per 32)
bool iq_q8k() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_IQ_Q8K");
        return v != nullptr && std::atoi(v) != 0;   // (Strata: opt-in until its KL gate has run; Maya has it on)
    }();
    return on;
}
void iq_act_quant(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, cudaStream_t s) {
    if (iq_q8k() && k % 256 == 0) q8k_quant(x, ldx, rows, k, q, d, s);
    else q8_quant(x, ldx, rows, k, q, d, s);
}
// Quantize only active on-device expert picks (rows t * 8 + j for j < k_picks with plan_ptr[r] != 0).
void win_act_quant(bool mx, const float* x, int T, int k_picks, int n_ff, int8_t* q, float* d,
                   const unsigned long long* plan_ptr, cudaStream_t s) {
#if defined(STRATA_METAL)
    if (::strata::dsv41::metal_host::q8_quant_rows(x, (size_t) n_ff, T * 8, n_ff, q, d)) return;
#endif
    const int rows = T * k_picks;
    if (!mx && iq_q8k() && n_ff % 256 == 0)
        strata_ds4_launch(q8k_quant_kernel, dim3((unsigned) (n_ff / 256), (unsigned) rows), 256, 0, s, x, (size_t) n_ff,
                          n_ff, q, d, k_picks, plan_ptr);
    else
        strata_ds4_launch(q8_quant_kernel, dim3((unsigned) ((n_ff / 32 + kWarps - 1) / kWarps), (unsigned) rows),
                          kThreads, 0, s, x, (size_t) n_ff, n_ff, q, d, (float2*) nullptr, k_picks, plan_ptr);
}

// Several activations' rounding in one launch (a GEMV call's jobs: wo_a's eight groups, the shared expert's two, ...): item z is
// q8_quant's (x, ldx, rows, k, q, d), the same per-element arithmetic, so the bytes are the single launches'.  Identical items
// (the same x, stride, rows and k: two matrices reading one input) are rounded once and share the result.
constexpr int kQuantItems = x3::kMaxMvJobs;
struct QuantItems {
    const float* x[kQuantItems];
    size_t ldx[kQuantItems];
    int k[kQuantItems], rows[kQuantItems];
    int8_t* q[kQuantItems];
    float* d[kQuantItems];
    float2* ds[kQuantItems];
    int n;
};
__global__ void __launch_bounds__(kThreads) q8_quant_multi_kernel(QuantItems it) {
    const int z = blockIdx.z;
    if (z >= it.n) return;
    const int r = blockIdx.y, b = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int k = it.k[z];
    if (r >= it.rows[z] || b * 32 >= k) return;
    const float v = it.x[z][(size_t) r * it.ldx[z] + (size_t) b * 32 + lane];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = am / 127.0f;
    const int qi = am > 0.0f ? __float2int_rn(v / sc) : 0;
    it.q[z][(size_t) r * k + (size_t) b * 32 + lane] = (int8_t) qi;
    float2* dsp = it.ds[z];
    if (dsp != nullptr) {
        int qs = qi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
        if (lane == 0) {
            const size_t idx = (size_t) r * (k / 32) + b;
            it.d[z][idx] = sc;
            dsp[idx] = make_float2(sc, (float) qs);
        }
    } else if (lane == 0) {
        it.d[z][(size_t) r * (k / 32) + b] = sc;
    }
}
// adds an item unless an identical one is queued; returns the item whose result to read (its q, d, and optional ds)
int quant_add(QuantItems& it, const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, float2* ds = nullptr) {
    static const bool nodedup = std::getenv("DS4_QUANT_NODEDUP") != nullptr;
    for (int i = 0; i < it.n && !nodedup; ++i)
        if (it.x[i] == x && it.ldx[i] == ldx && it.rows[i] == rows && it.k[i] == k) {
            if (it.ds[i] == nullptr && ds != nullptr) it.ds[i] = ds;
            return i;
        }
    const int i = it.n++;
    it.x[i] = x;
    it.ldx[i] = ldx;
    it.rows[i] = rows;
    it.k[i] = k;
    it.q[i] = q;
    it.d[i] = d;
    it.ds[i] = ds;
    return i;
}
void quant_flush(const QuantItems& it, cudaStream_t s) {
    if (it.n <= 0) return;
    static const bool single = std::getenv("DS4_QUANT_SINGLE") != nullptr;
#if defined(STRATA_METAL)
    if (!single && std::getenv("DS4_NO_Q8_BATCH") == nullptr) {   // the call's roundings in one dispatch (a dispatch a job was 45% of the decode token's)
        struct Spec { const float* x; uint64_t ldx; uint32_t rows, k; int8_t* q; float* d; } sp[kQuantItems];
        for (int i = 0; i < it.n; ++i) sp[i] = Spec{it.x[i], (uint64_t) it.ldx[i], (uint32_t) it.rows[i], (uint32_t) it.k[i], it.q[i], it.d[i]};
        if (::strata::dsv41::metal_host::q8_quant_multi(sp, it.n)) return;
    }
    for (int i = 0; i < it.n; ++i) q8_quant(it.x[i], it.ldx[i], it.rows[i], it.k[i], it.q[i], it.d[i], s);
    return;
#endif
    if (single) {
        for (int i = 0; i < it.n; ++i) q8_quant_ds(it.x[i], it.ldx[i], it.rows[i], it.k[i], it.q[i], it.d[i], it.ds[i], s);
        return;
    }
    int kmax = 0, rmax = 0;
    for (int i = 0; i < it.n; ++i) {
        kmax = std::max(kmax, it.k[i]);
        rmax = std::max(rmax, it.rows[i]);
    }
    const dim3 grid((unsigned) ((kmax / 32 + kWarps - 1) / kWarps), (unsigned) rmax, (unsigned) it.n);
    strata_ds4_launch(q8_quant_multi_kernel, grid, kThreads, 0, s, it);
}

// 8 E2M1 codes (a word of 4 code bytes) -> their values as int8: .x the low nibbles' (values 0..3 of the word's bytes),
// .y the high nibbles' - llama.cpp's get_int_from_table_16 (MIT), the table kvalues_mxfp4
__device__ __forceinline__ int2 e2m1_x8(uint32_t q4) {
    const uint32_t t0 = 0x03020100u, t1 = 0x0C080604u, t2 = 0xFDFEFF00u, t3 = 0xF4F8FAFCu;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t idx = (q4 >> (16 * i)) & 0x7777u;
        const uint32_t lo = __byte_perm(t0, t1, idx), hi = __byte_perm(t2, t3, idx);
        tmp[i] = __byte_perm(lo, hi, sel >> (16 * i));
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}
// an MXFP4 block's codes (4 words) against 32 int8 activations (xa: values 0..15, xb: 16..31)
__device__ __forceinline__ int mx_dot(const uint4& q, const int4& xa, const int4& xb) {
    int sum = 0;
    int2 v = e2m1_x8(q.x);
    sum = __dp4a(v.x, xa.x, sum);
    sum = __dp4a(v.y, xb.x, sum);
    v = e2m1_x8(q.y);
    sum = __dp4a(v.x, xa.y, sum);
    sum = __dp4a(v.y, xb.y, sum);
    v = e2m1_x8(q.z);
    sum = __dp4a(v.x, xa.z, sum);
    sum = __dp4a(v.y, xb.z, sum);
    v = e2m1_x8(q.w);
    sum = __dp4a(v.x, xa.w, sum);
    sum = __dp4a(v.y, xb.w, sum);
    return sum;
}
// the warp copies the blocks [b0, b0 + nbk) of a row (BB bytes each; the row 4-byte aligned, nbk BB % 4 == 0) into its
// stage in 4-byte words; every lane calls it
template <int BB>
__device__ __forceinline__ void stage_chunk(const uint8_t* row, int b0, int nbk, uint32_t* st) {
    const uint32_t* src = (const uint32_t*) (row + (size_t) b0 * BB);
    __syncwarp();   // (the lanes are done with the chunk before)
    for (int i = threadIdx.x & 31; i < nbk * BB / 4; i += 32) st[i] = ld_cs_u32(src + i);
    __syncwarp();
}
// a row's next chunk of 32 blocks (BB bytes each) in the lanes' registers, then into the warp's stage
template <int BB>
struct Fetch {
    static constexpr int W = (32 * BB / 4 + 31) / 32;   // words a lane
    uint32_t r[W];
    int n = 0;
    __device__ __forceinline__ void load(const uint8_t* row, int b0, int nbk) {
        const uint32_t* src = (const uint32_t*) (row + (size_t) b0 * BB);
        n = nbk * BB / 4;
#pragma unroll
        for (int j = 0; j < W; ++j) {
            const int i = (int) (threadIdx.x & 31) + 32 * j;
            r[j] = i < n ? ld_cs_u32(src + i) : 0u;
        }
    }
    __device__ __forceinline__ void store(uint32_t* st) const {
        __syncwarp();   // (the lanes are done with the chunk before)
#pragma unroll
        for (int j = 0; j < W; ++j) {
            const int i = (int) (threadIdx.x & 31) + 32 * j;
            if (i < n) st[i] = r[j];
        }
        __syncwarp();
    }
};

// MXFP4 block i of a stage (17-byte blocks from a 4-byte aligned start): its scale byte, its 16 code bytes as 4 words
__device__ __forceinline__ uint32_t mx_words_s(const uint32_t* st, int i, uint4& q) {
    const int o = 17 * i, w = o >> 2, sh = (o & 3) * 8;
    const uint32_t a0 = st[w], a1 = st[w + 1], a2 = st[w + 2], a3 = st[w + 3], a4 = st[w + 4];
    const uint32_t s0 = __funnelshift_r(a0, a1, sh), s1 = __funnelshift_r(a1, a2, sh), s2 = __funnelshift_r(a2, a3, sh),
                   s3 = __funnelshift_r(a3, a4, sh), s4 = a4 >> sh;
    q.x = __funnelshift_r(s0, s1, 8);
    q.y = __funnelshift_r(s1, s2, 8);
    q.z = __funnelshift_r(s2, s3, 8);
    q.w = __funnelshift_r(s3, s4, 8);
    return s0 & 0xffu;
}
// ... the same from global memory, byte by byte (rows not 4-byte aligned)
__device__ __forceinline__ uint32_t mx_words_g(const uint8_t* __restrict__ p, uint4& q) {
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        w[j] = (uint32_t) ld_cs_u8(p + 1 + 4 * j) | ((uint32_t) ld_cs_u8(p + 2 + 4 * j) << 8) |
               ((uint32_t) ld_cs_u8(p + 3 + 4 * j) << 16) | ((uint32_t) ld_cs_u8(p + 4 + 4 * j) << 24);
    q = make_uint4(w[0], w[1], w[2], w[3]);
    return ld_cs_u8(p);
}
// Q8_0 block i of a stage (34-byte blocks): its scale, its 32 int8 as 8 words
__device__ __forceinline__ float q8_words_s(const uint32_t* st, int i, int* v) {
    const int o = 34 * i, w = o >> 2, sh = (o & 3) * 8;
    uint32_t a[9];
#pragma unroll
    for (int j = 0; j < 9; ++j) a[j] = st[w + j];
    uint32_t sw[9];
#pragma unroll
    for (int j = 0; j < 8; ++j) sw[j] = __funnelshift_r(a[j], a[j + 1], sh);
    sw[8] = a[8] >> sh;
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = (int) __funnelshift_r(sw[j], sw[j + 1], 16);
    return __half2float(__ushort_as_half((uint16_t) (sw[0] & 0xffffu)));
}
__device__ __forceinline__ float q8_words_g(const uint8_t* __restrict__ p, int* v) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
        v[j] = (int) ((uint32_t) ld_cs_u8(p + 2 + 4 * j) | ((uint32_t) ld_cs_u8(p + 3 + 4 * j) << 8) |
                      ((uint32_t) ld_cs_u8(p + 4 + 4 * j) << 16) | ((uint32_t) ld_cs_u8(p + 5 + 4 * j) << 24));
    return __half2float(__ushort_as_half((uint16_t) ((uint32_t) ld_cs_u8(p) | ((uint32_t) ld_cs_u8(p + 1) << 8))));
}

// 128-bit LDG.E.EF.128 fetcher for 32 Q8_0 blocks (32 * 34 = 1088 B = 68 * 16 B -> 2..3 LDG.128 instead of 9 LDG.32)
struct Fetch128Q8 {
    uint4 r0{}, r1{}, r2{};
    int n4 = 0;
    __device__ __forceinline__ void load(const uint8_t* row, int b0, int nbk) {
        const int lane = (int) (threadIdx.x & 31);
        const uint4* src4 = reinterpret_cast<const uint4*>(row + (size_t) b0 * kQ8Bytes);
        n4 = (nbk * kQ8Bytes) >> 4;
        if (lane < n4) r0 = ld_cs_u4(src4 + lane);
        if (lane + 32 < n4) r1 = ld_cs_u4(src4 + 32 + lane);
        if (lane + 64 < n4) r2 = ld_cs_u4(src4 + 64 + lane);
    }
    __device__ __forceinline__ void store(uint32_t* st) const {
        const int lane = (int) (threadIdx.x & 31);
        uint4* dst4 = reinterpret_cast<uint4*>(st);
        __syncwarp();
        if (lane < n4) dst4[lane] = r0;
        if (lane + 32 < n4) dst4[32 + lane] = r1;
        if (lane + 64 < n4) dst4[64 + lane] = r2;
        __syncwarp();
    }
};

// grid (max rows / 8, jobs): a Q8_0 matrix's rows against the jobs' int8 activations.
// Uses 128-bit Fetch128Q8 when 16B-aligned (32*34 = 1088 B = 68 uint4) for 3.5x fewer LDG instructions.
template <int NC, bool ST>
__global__ void __launch_bounds__(kThreads) q8_mv_kernel(const BfJobs J) {
    __shared__ __align__(16) uint32_t stage[kWarps][32 * kQ8Bytes / 4];
    const BfJob& b = J.j[blockIdx.y];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int row = (int) blockIdx.x * kWarps + warp;
    if (row >= b.n) return;
    const uint8_t* w = (const uint8_t*) b.w + (size_t) row * b.ld;
    const int nb = b.k / 32;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const bool vec16 = ST && (((uintptr_t) w & 15u) == 0) && ((b.ld & 15u) == 0) && ((nb & 31) == 0);
    if (vec16) {
        Fetch128Q8 F16;
        if (nb > 0) F16.load(w, 0, 32);
        for (int b0 = 0; b0 < nb; b0 += 32) {
            F16.store(stage[warp]);
            if (b0 + 32 < nb) F16.load(w, b0 + 32, 32);
            const int kb = b0 + lane;
            int v[8];
            const float dw = q8_words_s(stage[warp], lane, v);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) {
                    const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                    const int4 xa = xp[0], xb = xp[1];
                    int sum = __dp4a(v[0], xa.x, 0);
                    sum = __dp4a(v[1], xa.y, sum);
                    sum = __dp4a(v[2], xa.z, sum);
                    sum = __dp4a(v[3], xa.w, sum);
                    sum = __dp4a(v[4], xb.x, sum);
                    sum = __dp4a(v[5], xb.y, sum);
                    sum = __dp4a(v[6], xb.z, sum);
                    sum = __dp4a(v[7], xb.w, sum);
                    acc[c] = fmaf(dw * b.xd[(size_t) c * nb + kb], (float) sum, acc[c]);
                }
        }
    } else {
        Fetch<kQ8Bytes> F;
        if (ST) F.load(w, 0, min(32, nb));
        for (int b0 = 0; b0 < nb; b0 += 32) {
            const int nbk = min(32, nb - b0), kb = b0 + lane;
            if (ST) {
                F.store(stage[warp]);
                if (b0 + 32 < nb) F.load(w, b0 + 32, min(32, nb - b0 - 32));
            }
            if (lane >= nbk) continue;
            int v[8];
            const float dw = ST ? q8_words_s(stage[warp], lane, v) : q8_words_g(w + (size_t) kb * kQ8Bytes, v);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) {
                    const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                    const int4 xa = xp[0], xb = xp[1];
                    int sum = __dp4a(v[0], xa.x, 0);
                    sum = __dp4a(v[1], xa.y, sum);
                    sum = __dp4a(v[2], xa.z, sum);
                    sum = __dp4a(v[3], xa.w, sum);
                    sum = __dp4a(v[4], xb.x, sum);
                    sum = __dp4a(v[5], xb.y, sum);
                    sum = __dp4a(v[6], xb.z, sum);
                    sum = __dp4a(v[7], xb.w, sum);
                    acc[c] = fmaf(dw * b.xd[(size_t) c * nb + kb], (float) sum, acc[c]);
                }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

// Narrow-N B=1 Q8_0 Split-K=4 GEMV (4 warps/row = 2 rows/CTA, Fetch128Q8 LDG.E.EF.128, 0 B extra VRAM, 0 atomics)
// Boosts wkv (N=512: 64->256 CTAs) and wq_a (N=1280: 160->640 CTAs).
__global__ void __launch_bounds__(kThreads, 5) q8_mv_sk4_kernel(const BfJobs J) {
    __shared__ __align__(16) uint32_t stage[kWarps][32 * kQ8Bytes / 4];
    __shared__ float red[2][4];
    const BfJob& b = J.j[blockIdx.y];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int rg = warp >> 2;   // 0..1 (2 rows per 8-warp CTA)
    const int kw = warp & 3;    // 0..3 (4 cooperating warps per row)
    const int row = (int) blockIdx.x * 2 + rg;
    const int nb = b.k / 32;
    float acc = 0.0f;
    if (row < b.n) {
        const uint8_t* w = (const uint8_t*) b.w + (size_t) row * b.ld;
        const int b_init = kw * 32;
        if (b_init < nb) {
            Fetch128Q8 F;
            F.load(w, b_init, 32);
            for (int b0 = b_init; b0 < nb; b0 += 128) {
                F.store(stage[warp]);
                if (b0 + 128 < nb) F.load(w, b0 + 128, 32);
                const int kb = b0 + lane;
                int v[8];
                const float dw = q8_words_s(stage[warp], lane, v);
                const int4* xp = (const int4*) (b.xq + (size_t) kb * 32);
                const int4 xa = xp[0], xb = xp[1];
                int sum = __dp4a(v[0], xa.x, 0);
                sum = __dp4a(v[1], xa.y, sum);
                sum = __dp4a(v[2], xa.z, sum);
                sum = __dp4a(v[3], xa.w, sum);
                sum = __dp4a(v[4], xb.x, sum);
                sum = __dp4a(v[5], xb.y, sum);
                sum = __dp4a(v[6], xb.z, sum);
                sum = __dp4a(v[7], xb.w, sum);
                acc = fmaf(dw * b.xd[kb], (float) sum, acc);
            }
        }
    }
    const float wsum = warp_sum(acc);
    if (lane == 0) red[rg][kw] = wsum;
    __syncthreads();
    if (lane == 0 && kw == 0 && row < b.n) {
        const float tot = (red[rg][0] + red[rg][1]) + (red[rg][2] + red[rg][3]);
        b.y[row] = b.alpha * tot + (b.bias != nullptr ? b.bias[row] : 0.0f);
    }
}

struct Q8GrpB1Args {
    BfJobs J;
    int row_off[x3::kMaxMvJobs + 1];
    int nj;
};

// Flattened 1D-grid B=1 Q8_0 Split-K=5 GEMV (5 warps/row = 160t/CTA, 100% load-balanced for K=5120 nb=160 = 5x32,
// Fetch128Q8 LDG.E.EF.128, ZERO dead tail CTAs across heterogeneous {wq_a(1280), wkv(512), c_wkv(512), c_wgate(512)}!)
__global__ void __launch_bounds__(160, 8) q8_mv_sk5_grouped_kernel(const Q8GrpB1Args A) {
    __shared__ __align__(16) uint32_t stage[5][32 * kQ8Bytes / 4];
    __shared__ float red[5];
    const int flat_row = (int) blockIdx.x;
    if (flat_row >= A.row_off[A.nj]) return;
    int job = 0;
#pragma unroll
    for (int i = 1; i < x3::kMaxMvJobs; ++i) {
        if (i < A.nj && flat_row >= A.row_off[i]) job = i;
    }
    const BfJob& b = A.J.j[job];
    const int row = flat_row - A.row_off[job];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int nb = b.k >> 5;
    const uint8_t* w = (const uint8_t*) b.w + (size_t) row * b.ld;
    float acc = 0.0f;
    Fetch128Q8 F;
    const int b_init = warp * 32;
    if (b_init < nb) {
        F.load(w, b_init, 32);
        for (int b0 = b_init; b0 < nb; b0 += 160) {
            F.store(stage[warp]);
            if (b0 + 160 < nb) F.load(w, b0 + 160, 32);
            const int kb = b0 + lane;
            int v[8];
            const float dw = q8_words_s(stage[warp], lane, v);
            const int4* xp = (const int4*) (b.xq + (size_t) kb * 32);
            const int4 xa = xp[0], xb = xp[1];
            int sum = __dp4a(v[0], xa.x, 0);
            sum = __dp4a(v[1], xa.y, sum);
            sum = __dp4a(v[2], xa.z, sum);
            sum = __dp4a(v[3], xa.w, sum);
            sum = __dp4a(v[4], xb.x, sum);
            sum = __dp4a(v[5], xb.y, sum);
            sum = __dp4a(v[6], xb.z, sum);
            sum = __dp4a(v[7], xb.w, sum);
            acc = fmaf(dw * b.xd[kb], (float) sum, acc);
        }
    }
    const float wsum = warp_sum(acc);
    if (lane == 0) red[warp] = wsum;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        const float tot = (red[0] + red[1]) + (red[2] + red[3]) + red[4];
        b.y[row] = b.alpha * tot + (b.bias != nullptr ? b.bias[row] : 0.0f);
    }
}

// Flattened 1D-grid B=1 Q8_0 1-warp/row GEMV (4 rows/CTA = 128t, 10 CTAs/SM = 40 warps/SM,
// Fetch128Q8 LDG.E.EF.128, 0 barriers, 0 dead tail CTAs, 5-iter pipelined HBM2 overlap!)
__global__ void __launch_bounds__(128, 10) q8_mv_grouped_b1_kernel(const Q8GrpB1Args A) {
    __shared__ __align__(16) uint32_t stage[4][32 * kQ8Bytes / 4];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int flat_row = (int) blockIdx.x * 4 + warp;
    if (flat_row >= A.row_off[A.nj]) return;
    int job = 0;
#pragma unroll
    for (int i = 1; i < x3::kMaxMvJobs; ++i) {
        if (i < A.nj && flat_row >= A.row_off[i]) job = i;
    }
    const BfJob& b = A.J.j[job];
    const int row = flat_row - A.row_off[job];
    const int nb = b.k >> 5;
    const uint8_t* w = (const uint8_t*) b.w + (size_t) row * b.ld;
    float acc = 0.0f;
    Fetch128Q8 F;
    F.load(w, 0, 32);
    for (int b0 = 0; b0 < nb; b0 += 32) {
        F.store(stage[warp]);
        if (b0 + 32 < nb) F.load(w, b0 + 32, 32);
        const int kb = b0 + lane;
        int v[8];
        const float dw = q8_words_s(stage[warp], lane, v);
        const int4* xp = (const int4*) (b.xq + (size_t) kb * 32);
        const int4 xa = xp[0], xb = xp[1];
        int sum = __dp4a(v[0], xa.x, 0);
        sum = __dp4a(v[1], xa.y, sum);
        sum = __dp4a(v[2], xa.z, sum);
        sum = __dp4a(v[3], xa.w, sum);
        sum = __dp4a(v[4], xb.x, sum);
        sum = __dp4a(v[5], xb.y, sum);
        sum = __dp4a(v[6], xb.z, sum);
        sum = __dp4a(v[7], xb.w, sum);
        acc = fmaf(dw * b.xd[kb], (float) sum, acc);
    }
    const float v = warp_sum(acc);
    if (lane == 0) b.y[row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
}

// Multi-column Q8_0 GEMV (NC >= 2, staged): CTA-shared bank-conflict-free sm_xq/sm_xd + Fetch128Q8 LDG.E.EF.128 fast path
// across NR output rows per warp (keeps register count <= 64 and eliminates redundant global/L1 activation loads).
template <int NC, int NR>
__global__ void __launch_bounds__(kThreads, NR == 2 ? 4 : 3) q8_mv_sm_kernel(const BfJobs J) {
    const BfJob& b = J.j[blockIdx.y];
    const int row_base = blockIdx.x * (kWarps * NR);
    if (row_base >= b.n) return;
    __shared__ __align__(16) uint32_t stage[kWarps][32 * kQ8Bytes / 4];
    __shared__ __align__(16) int4 sm_xq[NC][2][34];
    __shared__ float sm_xd[NC][32];

    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5, lane = tid & 31;
    const int row0 = row_base + wp * NR;
    const int nb = b.k / 32;
    const bool vec16 = (((uintptr_t) b.w & 15u) == 0u) && ((b.ld & 15u) == 0u) && ((nb & 31) == 0);

    float acc[NR][NC];
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;

    if (vec16) {
        Fetch128Q8 F16;
        if (nb > 0 && row0 < b.n) F16.load((const uint8_t*) b.w + (size_t) row0 * b.ld, 0, 32);
        for (int b0 = 0; b0 < nb; b0 += 32) {
            const int tot = b.ncol * 64;
            for (int idx = tid; idx < tot; idx += kThreads) {
                const int c = idx >> 6, f = idx & 63;
                sm_xq[c][f & 1][f >> 1] = __ldg((const int4*) (b.xq + (size_t) c * b.k + (size_t) b0 * 32) + f);
            }
            const int totd = b.ncol * 32;
            for (int idx = tid; idx < totd; idx += kThreads) {
                const int c = idx >> 5, f = idx & 31;
                sm_xd[c][f] = __ldg(b.xd + (size_t) c * nb + b0 + f);
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const int row = row0 + r;
                if (row < b.n) {
                    F16.store(stage[wp]);
                    if (r + 1 < NR && row + 1 < b.n)
                        F16.load((const uint8_t*) b.w + (size_t) (row + 1) * b.ld, b0, 32);
                    else if (b0 + 32 < nb && row0 < b.n)
                        F16.load((const uint8_t*) b.w + (size_t) row0 * b.ld, b0 + 32, 32);
                    int v[8];
                    const float dw = q8_words_s(stage[wp], lane, v);
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (c < b.ncol) {
                            const int4 xa = sm_xq[c][0][lane];
                            const int4 xb = sm_xq[c][1][lane];
                            int sum = __dp4a(v[0], xa.x, 0);
                            sum = __dp4a(v[1], xa.y, sum);
                            sum = __dp4a(v[2], xa.z, sum);
                            sum = __dp4a(v[3], xa.w, sum);
                            sum = __dp4a(v[4], xb.x, sum);
                            sum = __dp4a(v[5], xb.y, sum);
                            sum = __dp4a(v[6], xb.z, sum);
                            sum = __dp4a(v[7], xb.w, sum);
                            acc[r][c] = fmaf(dw * sm_xd[c][lane], (float) sum, acc[r][c]);
                        }
                }
            }
            __syncthreads();
        }
    } else {
        Fetch<kQ8Bytes> F;
        if (nb > 0 && row0 < b.n) F.load((const uint8_t*) b.w + (size_t) row0 * b.ld, 0, min(32, nb));
        for (int b0 = 0; b0 < nb; b0 += 32) {
            const int nbk = min(32, nb - b0);
            if (nbk == 32) {
                const int tot = b.ncol * 64;
                for (int idx = tid; idx < tot; idx += kThreads) {
                    const int c = idx >> 6, f = idx & 63;
                    sm_xq[c][f & 1][f >> 1] = __ldg((const int4*) (b.xq + (size_t) c * b.k + (size_t) b0 * 32) + f);
                }
                const int totd = b.ncol * 32;
                for (int idx = tid; idx < totd; idx += kThreads) {
                    const int c = idx >> 5, f = idx & 31;
                    sm_xd[c][f] = __ldg(b.xd + (size_t) c * nb + b0 + f);
                }
            } else {
                const int n_i4 = nbk * 2;
#pragma unroll 1
                for (int c = 0; c < b.ncol; ++c) {
                    if (tid < n_i4)
                        sm_xq[c][tid & 1][tid >> 1] = __ldg((const int4*) (b.xq + (size_t) c * b.k + (size_t) b0 * 32) + tid);
                    if (tid < nbk)
                        sm_xd[c][tid] = __ldg(b.xd + (size_t) c * nb + b0 + tid);
                }
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const int row = row0 + r;
                if (row < b.n) {
                    F.store(stage[wp]);
                    if (r + 1 < NR && row + 1 < b.n)
                        F.load((const uint8_t*) b.w + (size_t) (row + 1) * b.ld, b0, nbk);
                    else if (b0 + 32 < nb && row0 < b.n)
                        F.load((const uint8_t*) b.w + (size_t) row0 * b.ld, b0 + 32, min(32, nb - b0 - 32));
                    if (lane < nbk) {
                        int v[8];
                        const float dw = q8_words_s(stage[wp], lane, v);
#pragma unroll
                        for (int c = 0; c < NC; ++c)
                            if (c < b.ncol) {
                                const int4 xa = sm_xq[c][0][lane];
                                const int4 xb = sm_xq[c][1][lane];
                                int sum = __dp4a(v[0], xa.x, 0);
                                sum = __dp4a(v[1], xa.y, sum);
                                sum = __dp4a(v[2], xa.z, sum);
                                sum = __dp4a(v[3], xa.w, sum);
                                sum = __dp4a(v[4], xb.x, sum);
                                sum = __dp4a(v[5], xb.y, sum);
                                sum = __dp4a(v[6], xb.z, sum);
                                sum = __dp4a(v[7], xb.w, sum);
                                acc[r][c] = fmaf(dw * sm_xd[c][lane], (float) sum, acc[r][c]);
                            }
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int row = row0 + r;
        if (row >= b.n) continue;
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const float v = warp_sum(acc[r][c]);
                if (lane == 0) b.y[(size_t) c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
            }
    }
}


// grid (max rows / 8, jobs): bf16_mv_kernel for MXFP4 (Q8 false) or Q8_0 (Q8 true) matrices - a lane a 32-value block
// a step, dequantised once for the job's activations
template <int NC, bool VEC, bool Q8>
__global__ void __launch_bounds__(kThreads) mx_mv_kernel(const BfJobs J) {
    __shared__ float lut[16];
    lut_init(lut);
    __syncthreads();
    const BfJob& b = J.j[blockIdx.y];
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= b.n) return;
    const uint8_t* w = (const uint8_t*) b.w + (size_t) row * b.ld;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int kb = lane; kb < b.k / kMxBlock; kb += 32) {
        float wv[32];
        if (Q8) q8_block(w + (size_t) kb * kQ8Bytes, wv);
        else mx_block(w + (size_t) kb * kMxBytes, lut, wv);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const float* x = b.x + c * b.xcs + kb * kMxBlock;
                float a = acc[c];
                if (VEC) {
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float4 xv = __ldg((const float4*) x + q);
                        a = fmaf(wv[4 * q], xv.x, a);
                        a = fmaf(wv[4 * q + 1], xv.y, a);
                        a = fmaf(wv[4 * q + 2], xv.z, a);
                        a = fmaf(wv[4 * q + 3], xv.w, a);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 32; ++j) a = fmaf(wv[j], x[j], a);
                }
                acc[c] = a;
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

// in binary16): tmp0 = [l0, h0, l1, h1], tmp1 = [l2, h2, l3, h3], then exact conversion to float2.
__device__ __forceinline__ void mx_e2m1_x8_raw(uint32_t q4, uint32_t& tmp0, uint32_t& tmp1) {
    const uint32_t t0 = 0x42403C00u, t1 = 0x4A484644u, t2 = 0xC2C0BC00u, t3 = 0xCAC8C6C4u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t idx0 = q4 & 0x7777u;
    tmp0 = __byte_perm(__byte_perm(t0, t1, idx0), __byte_perm(t2, t3, idx0), sel);
    const uint32_t idx1 = (q4 >> 16) & 0x7777u;
    tmp1 = __byte_perm(__byte_perm(t0, t1, idx1), __byte_perm(t2, t3, idx1), sel >> 16);
}
__device__ __forceinline__ void mx_e2m1_unpack_f4(uint32_t tmp0, uint32_t tmp1, int hi, float2& f01, float2& f23) {
    const uint32_t perm = hi ? 0x3414u : 0x2404u;
    const uint32_t u01 = __byte_perm(tmp0, 0u, perm);
    const uint32_t u23 = __byte_perm(tmp1, 0u, perm);
    __half2 h01, h23;
    std::memcpy(&h01, &u01, 4);
    std::memcpy(&h23, &u23, 4);
    f01 = __half22float2(h01);
    f23 = __half22float2(h23);
}

// Coalesced exact-F32 MXFP4 GEMV (4-byte aligned rows, (k/32)%4 == 0, 16-byte aligned activations):
// half-warp = 16 blocks (512 floats) per K-step, 2 half-warps/warp * NR rows/half-warp = 16*NR rows/CTA,
// XOR-swizzled bank-conflict-free CTA-shared sm_x[NC][8][16] + coalesced uint32 weight staging.
template <int NC, int NR>
__global__ void __launch_bounds__(kThreads) mx_mv_hw_kernel(const BfJobs J) {
    const BfJob& b = J.j[blockIdx.y];
    const int row_base = blockIdx.x * (kWarps * 2 * NR);
    if (row_base >= b.n) return;
    __shared__ __align__(16) uint32_t stage[kWarps][2][16 * kMxBytes / 4];   // 68 uint32 per half-warp
    __shared__ __align__(16) float4 sm_x[NC][8][16];                         // XOR-swizzled: 0 store & 0 load conflicts

    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5, lane = tid & 31;
    const int hw = lane >> 4, hl = lane & 15;
    const int rbase = row_base + (wp * 2 + hw) * NR;
    const int nb = b.k / kMxBlock;

    float acc[NR][NC];
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;

    if constexpr (NC == 1 && NR == 1) {
        const bool rok = rbase < b.n;
        const uint8_t* w = rok ? (const uint8_t*) b.w + (size_t) rbase * b.ld : nullptr;
        auto load_hw = [&](int b0, int nbk, uint32_t rbuf[5]) {
            const uint32_t* src = (const uint32_t*) (w + (size_t) b0 * kMxBytes);
            const int nw = nbk * kMxBytes / 4;
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                const int i = hl + 16 * j;
                rbuf[j] = (rok && i < nw) ? ld_cs_u32(src + i) : 0u;
            }
        };
        auto store_hw = [&](int nbk, const uint32_t rbuf[5]) {
            const int nw = nbk * kMxBytes / 4;
            uint32_t* st = stage[wp][hw];
            __syncwarp();
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                const int i = hl + 16 * j;
                if (rok && i < nw) st[i] = rbuf[j];
            }
            __syncwarp();
        };
        uint32_t pref[5];
        if (nb > 0) load_hw(0, min(16, nb), pref);
        for (int b0 = 0; b0 < nb; b0 += 16) {
            const int nbk = min(16, nb - b0);
            const int n_f4 = nbk * 8;
            if (tid < n_f4) {
                const int q = tid & 7, h = tid >> 3;
                sm_x[0][q][h ^ q] = __ldg((const float4*) (b.x + (size_t) b0 * kMxBlock) + tid);
            }
            __syncthreads();
            store_hw(nbk, pref);
            if (b0 + 16 < nb) load_hw(b0 + 16, min(16, nb - b0 - 16), pref);
            if (rok && hl < nbk) {
                uint4 qv;
                const float d = e8m0_half(mx_words_s(stage[wp][hw], hl, qv));
                float dot = 0.0f;
                const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t t0, t1;
                    mx_e2m1_x8_raw(qw[j], t0, t1);
                    float2 l01, l23, h01, h23;
                    mx_e2m1_unpack_f4(t0, t1, 0, l01, l23);
                    mx_e2m1_unpack_f4(t0, t1, 1, h01, h23);
                    const float4 xa = sm_x[0][j][hl ^ j];
                    const float4 xb = sm_x[0][4 + j][hl ^ (4 + j)];
                    dot = fmaf(l01.x, xa.x, dot);
                    dot = fmaf(l01.y, xa.y, dot);
                    dot = fmaf(l23.x, xa.z, dot);
                    dot = fmaf(l23.y, xa.w, dot);
                    dot = fmaf(h01.x, xb.x, dot);
                    dot = fmaf(h01.y, xb.y, dot);
                    dot = fmaf(h23.x, xb.z, dot);
                    dot = fmaf(h23.y, xb.w, dot);
                }
                acc[0][0] = fmaf(d, dot, acc[0][0]);
            }
            __syncthreads();
        }
    } else {
        for (int b0 = 0; b0 < nb; b0 += 16) {
            const int nbk = min(16, nb - b0);
            if (nbk == 16) {
                const int total_f4 = b.ncol * 128;
                for (int idx = tid; idx < total_f4; idx += kThreads) {
                    const int c = idx >> 7, f = idx & 127;
                    const int q = f & 7, h = f >> 3;
                    sm_x[c][q][h ^ q] = __ldg((const float4*) (b.x + (size_t) c * b.xcs + (size_t) b0 * kMxBlock) + f);
                }
            } else {
                const int n_f4 = nbk * 8, total_f4 = b.ncol * n_f4;
                for (int idx = tid; idx < total_f4; idx += kThreads) {
                    const int c = idx / n_f4, f = idx - c * n_f4;
                    const int q = f & 7, h = f >> 3;
                    sm_x[c][q][h ^ q] = __ldg((const float4*) (b.x + (size_t) c * b.xcs + (size_t) b0 * kMxBlock) + f);
                }
            }
            const int nwords = nbk * kMxBytes / 4;
            uint32_t buf[NR][5];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const int row = rbase + r;
                const bool ok = row < b.n;
                const uint32_t* src =
                    ok ? (const uint32_t*) ((const uint8_t*) b.w + (size_t) row * b.ld + (size_t) b0 * kMxBytes) : nullptr;
#pragma unroll
                for (int j = 0; j < 5; ++j) {
                    const int i = hl + 16 * j;
                    buf[r][j] = (ok && i < nwords) ? ld_cs_u32(src + i) : 0u;
                }
            }
            __syncthreads();

            uint4 qv[NR];
            float dv[NR];
            uint32_t* st = stage[wp][hw];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const bool ok = (rbase + r) < b.n;
                __syncwarp();
#pragma unroll
                for (int j = 0; j < 5; ++j) {
                    const int i = hl + 16 * j;
                    if (ok && i < nwords) st[i] = buf[r][j];
                }
                __syncwarp();
                if (ok && hl < nbk) dv[r] = e8m0_half(mx_words_s(st, hl, qv[r]));
                else {
                    dv[r] = 0.0f;
                    qv[r] = make_uint4(0u, 0u, 0u, 0u);
                }
            }

            if (hl < nbk) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t t0[NR], t1[NR];
#pragma unroll
                    for (int r = 0; r < NR; ++r) {
                        const uint32_t word = (j == 0) ? qv[r].x : (j == 1) ? qv[r].y : (j == 2) ? qv[r].z : qv[r].w;
                        mx_e2m1_x8_raw(word, t0[r], t1[r]);
                    }
#pragma unroll
                    for (int hi = 0; hi < 2; ++hi) {
                        float2 w01[NR], w23[NR];
#pragma unroll
                        for (int r = 0; r < NR; ++r) {
                            mx_e2m1_unpack_f4(t0[r], t1[r], hi, w01[r], w23[r]);
                            w01[r].x *= dv[r];
                            w01[r].y *= dv[r];
                            w23[r].x *= dv[r];
                            w23[r].y *= dv[r];
                        }
                        const int q = hi * 4 + j;
                        const int h_sw = hl ^ q;
#pragma unroll
                        for (int c = 0; c < NC; ++c)
                            if (c < b.ncol) {
                                const float4 xv = sm_x[c][q][h_sw];
#pragma unroll
                                for (int r = 0; r < NR; ++r) {
                                    float a = acc[r][c];
                                    a = fmaf(w01[r].x, xv.x, a);
                                    a = fmaf(w01[r].y, xv.y, a);
                                    a = fmaf(w23[r].x, xv.z, a);
                                    a = fmaf(w23[r].y, xv.w, a);
                                    acc[r][c] = a;
                                }
                            }
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int row = rbase + r;
        if (row >= b.n) continue;
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                float v = acc[r][c];
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (hl == 0) b.y[(size_t) c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
            }
    }
}


// a token's experts (grp_ptr null: group i = expert i of the plan, plan_ptr[i] its blob or 0 off the device, its one
// entry i, every entry's input x) or a window's groups (group g: one expert, blob grp_ptr[g], entries e = t * 8 + i at
// grp_ent[grp_start[g] ..), entry e's input x + (e >> 3) x_stride)
struct MxArgs {
    const unsigned long long* plan_ptr;
    const unsigned long long* grp_ptr;
    const int *grp_start, *grp_ent, *n_groups;
    const float* x;
    size_t x_stride;
    float* h;      // [entries][n_ff]
    float* part;   // [entries][n_embd]
    size_t tr[3];
    int n_embd, n_ff;
    float limit;
    const int8_t* xq;   // x rounded to int8 (a token's: row 0; a window's: row t), q8_quant's rows of n_embd
    const float* xd;
    const int8_t* hq;   // h rounded to int8, row e = the entry, rows of n_ff
    const float* hd;
};

__device__ __forceinline__ bool mx_group(const MxArgs& a, int grp, const uint8_t*& blob, int& m0, int& m1) {
    if (a.grp_ptr == nullptr) {
        const unsigned long long p = a.plan_ptr[grp];
        if (p == 0ull) return false;
        blob = (const uint8_t*) p;
        m0 = grp;
        m1 = grp + 1;
        return true;
    }
    if (grp >= *a.n_groups) return false;
    blob = (const uint8_t*) a.grp_ptr[grp];
    m0 = a.grp_start[grp];
    m1 = a.grp_start[grp + 1];
    return true;
}

// grid (n_ff / 8, groups): a warp a row of the gate and of the up, for NE of the group's entries a pass (each weight
// block decoded once for them) against the entries' int8 x -> h = the clamped swiglu
template <int NE, bool ST>
__global__ void __launch_bounds__(kThreads) mx_gate_up_kernel(const MxArgs a) {
    __shared__ __align__(16) uint32_t stage[kWarps][2][32 * kMxBytes / 4];
    const uint8_t* blob;
    int m0, m1;
    if (!mx_group(a, blockIdx.y, blob, m0, m1)) return;   // (uniform)
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    if (row >= a.n_ff) return;
    const size_t rb = mx_row_bytes(a.n_embd);
    const uint8_t* g = blob + a.tr[0] + (size_t) row * rb;
    const uint8_t* u = blob + a.tr[1] + (size_t) row * rb;
    const int nb = a.n_embd / kMxBlock;
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        if (NE == 1 || ne == 1) {
            const int e = a.grp_ptr != nullptr ? a.grp_ent[mm] : mm;
            const int xr0 = a.grp_ptr != nullptr ? e >> 3 : 0;
            float ag0 = 0.0f, au0 = 0.0f;
            Fetch<kMxBytes> FG, FU;
            if (ST) {
                FG.load(g, 0, min(32, nb));
                FU.load(u, 0, min(32, nb));
            }
            for (int b0 = 0; b0 < nb; b0 += 32) {
                const int nbk = min(32, nb - b0), b = b0 + lane;
                if (ST) {
                    FG.store(stage[wp][0]);
                    FU.store(stage[wp][1]);
                    if (b0 + 32 < nb) {
                        FG.load(g, b0 + 32, min(32, nb - b0 - 32));
                        FU.load(u, b0 + 32, min(32, nb - b0 - 32));
                    }
                }
                if (lane >= nbk) continue;
                uint4 qg, qu;
                const uint32_t eg = ST ? mx_words_s(stage[wp][0], lane, qg) : mx_words_g(g + (size_t) b * kMxBytes, qg);
                const uint32_t eu = ST ? mx_words_s(stage[wp][1], lane, qu) : mx_words_g(u + (size_t) b * kMxBytes, qu);
                const float dg = e8m0_half(eg), du = e8m0_half(eu);
                const int4* xp = (const int4*) (a.xq + (size_t) xr0 * a.n_embd + (size_t) b * kMxBlock);
                const int4 xa = xp[0], xb = xp[1];
                const float dx = a.xd[(size_t) xr0 * nb + b];
                ag0 = fmaf(dg * dx, (float) mx_dot(qg, xa, xb), ag0);
                au0 = fmaf(du * dx, (float) mx_dot(qu, xa, xb), au0);
            }
            const float gv = warp_sum(ag0), uv = warp_sum(au0);
            if (lane == 0) a.h[(size_t) e * a.n_ff + row] = swiglu(gv, uv, a.limit);
            continue;
        }
        if constexpr (NE > 1) {
            int es[NE];
#pragma unroll
            for (int i = 0; i < NE; ++i)
                es[i] = i < ne ? (a.grp_ptr != nullptr ? a.grp_ent[mm + i] : mm + i) : 0;
            float ag[NE], au[NE];
#pragma unroll
            for (int i = 0; i < NE; ++i) ag[i] = au[i] = 0.0f;
            Fetch<kMxBytes> FG, FU;
            if (ST) {
                FG.load(g, 0, min(32, nb));
                FU.load(u, 0, min(32, nb));
            }
            for (int b0 = 0; b0 < nb; b0 += 32) {
                const int nbk = min(32, nb - b0), b = b0 + lane;
                if (ST) {
                    FG.store(stage[wp][0]);
                    FU.store(stage[wp][1]);
                    if (b0 + 32 < nb) {
                        FG.load(g, b0 + 32, min(32, nb - b0 - 32));
                        FU.load(u, b0 + 32, min(32, nb - b0 - 32));
                    }
                }
                if (lane >= nbk) continue;
                uint4 qg, qu;
                const uint32_t eg = ST ? mx_words_s(stage[wp][0], lane, qg) : mx_words_g(g + (size_t) b * kMxBytes, qg);
                const uint32_t eu = ST ? mx_words_s(stage[wp][1], lane, qu) : mx_words_g(u + (size_t) b * kMxBytes, qu);
                const float dg = e8m0_half(eg), du = e8m0_half(eu);
#pragma unroll
                for (int i = 0; i < NE; ++i)
                    if (i < ne) {
                        const int xr = a.grp_ptr != nullptr ? es[i] >> 3 : 0;
                        const int4* xp = (const int4*) (a.xq + (size_t) xr * a.n_embd + (size_t) b * kMxBlock);
                        const int4 xa = xp[0], xb = xp[1];
                        const float dx = a.xd[(size_t) xr * nb + b];
                        ag[i] = fmaf(dg * dx, (float) mx_dot(qg, xa, xb), ag[i]);
                        au[i] = fmaf(du * dx, (float) mx_dot(qu, xa, xb), au[i]);
                    }
            }
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i < ne) {
                    const float gv = warp_sum(ag[i]), uv = warp_sum(au[i]);
                    if (lane == 0) a.h[(size_t) es[i] * a.n_ff + row] = swiglu(gv, uv, a.limit);
                }
        }
    }
}

// grid (n_embd / 8, groups): a warp a row of the down for NE entries a pass, against their int8 h -> part
template <int NE, bool ST>
__global__ void __launch_bounds__(kThreads, 2) mx_down_kernel(const MxArgs a) {
    __shared__ __align__(16) uint32_t stage[kWarps][32 * kMxBytes / 4];
    const uint8_t* blob;
    int m0, m1;
    if (!mx_group(a, blockIdx.y, blob, m0, m1)) return;
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    if (row >= a.n_embd) return;
    const uint8_t* d = blob + a.tr[2] + (size_t) row * mx_row_bytes(a.n_ff);
    const int nb = a.n_ff / kMxBlock;
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        if (NE == 1 || ne == 1) {
            const int e = a.grp_ptr != nullptr ? a.grp_ent[mm] : mm;
            float ad0 = 0.0f;
            Fetch<kMxBytes> FD;
            if (ST) FD.load(d, 0, min(32, nb));
            for (int b0 = 0; b0 < nb; b0 += 32) {
                const int nbk = min(32, nb - b0), b = b0 + lane;
                if (ST) {
                    FD.store(stage[wp]);
                    if (b0 + 32 < nb) FD.load(d, b0 + 32, min(32, nb - b0 - 32));
                }
                if (lane >= nbk) continue;
                uint4 q;
                const float dd = e8m0_half(ST ? mx_words_s(stage[wp], lane, q) : mx_words_g(d + (size_t) b * kMxBytes, q));
                const int4* hp = (const int4*) (a.hq + (size_t) e * a.n_ff + (size_t) b * kMxBlock);
                const int4 ha = hp[0], hb = hp[1];
                ad0 = fmaf(dd * a.hd[(size_t) e * nb + b], (float) mx_dot(q, ha, hb), ad0);
            }
            const float v = warp_sum(ad0);
            if (lane == 0) a.part[(size_t) e * a.n_embd + row] = v;
            continue;
        }
        if constexpr (NE > 1) {
            int es[NE];
#pragma unroll
            for (int i = 0; i < NE; ++i)
                es[i] = i < ne ? (a.grp_ptr != nullptr ? a.grp_ent[mm + i] : mm + i) : 0;
            float ad[NE];
#pragma unroll
            for (int i = 0; i < NE; ++i) ad[i] = 0.0f;
            Fetch<kMxBytes> FD;
            if (ST) FD.load(d, 0, min(32, nb));
            for (int b0 = 0; b0 < nb; b0 += 32) {
                const int nbk = min(32, nb - b0), b = b0 + lane;
                if (ST) {
                    FD.store(stage[wp]);
                    if (b0 + 32 < nb) FD.load(d, b0 + 32, min(32, nb - b0 - 32));
                }
                if (lane >= nbk) continue;
                uint4 q;
                const float dd = e8m0_half(ST ? mx_words_s(stage[wp], lane, q) : mx_words_g(d + (size_t) b * kMxBytes, q));
#pragma unroll
                for (int i = 0; i < NE; ++i)
                    if (i < ne) {
                        const int4* hp = (const int4*) (a.hq + (size_t) es[i] * a.n_ff + (size_t) b * kMxBlock);
                        const int4 ha = hp[0], hb = hp[1];
                        ad[i] = fmaf(dd * a.hd[(size_t) es[i] * nb + b], (float) mx_dot(q, ha, hb), ad[i]);
                    }
            }
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i < ne) {
                    const float v = warp_sum(ad[i]);
                    if (lane == 0) a.part[(size_t) es[i] * a.n_embd + row] = v;
                }
        }
    }
}

struct CombArgs {
    const unsigned long long* plan_ptr;   // [T][8]
    const float* plan_w;                  // [T][8]
    const float* part;                    // [T * 8][n_embd]
    const float* cpu_part;
    size_t cpu_stride;
    const int* cpu_flag;
    const float* sh_out;                  // [T][n_embd]
    float* out;
    size_t out_stride;
    int k, n_embd;
};
// grid (n_embd / 128, T): each token's outputs - the experts in plan order (an expert off the device adds 0), then
// the CPU lane's part and the shared expert's (x3's combine)
__global__ void __launch_bounds__(128) mx_combine_kernel(const CombArgs a) {
    const int t = blockIdx.y, r = blockIdx.x * 128 + threadIdx.x;
    if (r >= a.n_embd) return;
    float m = 0.0f;
    const int base = t * 8;
    for (int i = 0; i < a.k; ++i) {
        const int e = base + i;
        const float pi = a.plan_ptr[e] != 0ull ? a.part[(size_t) e * a.n_embd + r] : 0.0f;
        m = __fmaf_rn(a.plan_w[e], pi, m);
    }
    if (a.cpu_flag != nullptr && a.cpu_flag[t]) m = __fadd_rn(m, a.cpu_part[(size_t) t * a.cpu_stride + r]);
    const float sh = a.sh_out != nullptr ? a.sh_out[(size_t) t * a.n_embd + r] : 0.0f;
    a.out[(size_t) t * a.out_stride + r] = __fadd_rn(m, sh);
}

// Wave S44-A: 128-bit float4 vectorized MoE combine (4x fewer CTAs, LDG.E.128/STG.E.128, 0-ULP bit-identical).
__global__ void __launch_bounds__(128) mx_combine_f4_kernel(const CombArgs a) {
    const int t = blockIdx.y;
    const int r4 = (blockIdx.x * 128 + threadIdx.x) * 4;
    if (r4 >= a.n_embd) return;
    float4 m = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int base = t * 8;
    const int k = a.k;
    for (int i = 0; i < k; ++i) {
        const int e = base + i;
        const float w = __ldg(&a.plan_w[e]);
        if (__ldg(&a.plan_ptr[e]) != 0ull) {
            const float4 p = *reinterpret_cast<const float4*>(a.part + (size_t) e * a.n_embd + r4);
            m.x = __fmaf_rn(w, p.x, m.x);
            m.y = __fmaf_rn(w, p.y, m.y);
            m.z = __fmaf_rn(w, p.z, m.z);
            m.w = __fmaf_rn(w, p.w, m.w);
        } else {
            m.x = __fmaf_rn(w, 0.0f, m.x);
            m.y = __fmaf_rn(w, 0.0f, m.y);
            m.z = __fmaf_rn(w, 0.0f, m.z);
            m.w = __fmaf_rn(w, 0.0f, m.w);
        }
    }
    if (a.cpu_flag != nullptr && __ldg(&a.cpu_flag[t])) {
        const float4 cp = *reinterpret_cast<const float4*>(a.cpu_part + (size_t) t * a.cpu_stride + r4);
        m.x = __fadd_rn(m.x, cp.x);
        m.y = __fadd_rn(m.y, cp.y);
        m.z = __fadd_rn(m.z, cp.z);
        m.w = __fadd_rn(m.w, cp.w);
    }
    if (a.sh_out != nullptr) {
        const float4 sh = *reinterpret_cast<const float4*>(a.sh_out + (size_t) t * a.n_embd + r4);
        m.x = __fadd_rn(m.x, sh.x);
        m.y = __fadd_rn(m.y, sh.y);
        m.z = __fadd_rn(m.z, sh.z);
        m.w = __fadd_rn(m.w, sh.w);
    }
    *reinterpret_cast<float4*>(a.out + (size_t) t * a.out_stride + r4) = m;
}

static inline void launch_mx_combine(const CombArgs& c, int T, cudaStream_t s) {
    const bool f4_ok = (c.n_embd % 4 == 0) && (c.out_stride % 4 == 0) &&
                       (c.cpu_part == nullptr || c.cpu_stride % 4 == 0) &&
                       (((uintptr_t) c.part | (uintptr_t) c.out |
                         (uintptr_t) (c.cpu_part ? c.cpu_part : nullptr) |
                         (uintptr_t) (c.sh_out ? c.sh_out : nullptr)) & 15u) == 0u;
    if (f4_ok) {
        const unsigned gx = (unsigned) (((c.n_embd / 4) + 127) / 128);
        strata_ds4_launch(mx_combine_f4_kernel, dim3(gx, (unsigned) T), 128, 0, s, c);
    } else {
        strata_ds4_launch(mx_combine_kernel, dim3((unsigned) ((c.n_embd + 127) / 128), (unsigned) T), 128, 0, s, c);
    }
}

__global__ void mx_wait_kernel(const unsigned* p, unsigned v) {
    if (threadIdx.x != 0) return;
    while (*(volatile const unsigned*) p != v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(200);
#endif
    }
    __threadfence_system();
}

// ---------------------------------------------------------------- the prompt path's expert sets
// a set's expert i (blob wbase + i stride) owns the sorted rows [bounds[i], bounds[i + 1]); local row = sorted row -
// row0.  A block: BM of its rows x BN outputs, the weights dequantised a 32-value block at a time into shared memory,
// F32 FMAs (each thread TM x TN outputs)
constexpr int BM = 64, BN = 64, TM = 4, TN = 4;
static_assert((BM / TM) * (BN / TN) == kThreads, "one output tile a thread");

struct SetK {
    const uint8_t* wbase;
    size_t stride;
    size_t tr[3];
    const int* bounds;
    int row0;
    int n_embd, n_ff;
    float limit;
    const float* xf;      // gate / up: F32 input rows x[idx[local]] (ldx)
    const int* idx;
    const __half* xh;     // down: F16 rows (ldx)
    int ldx;
    __half* h;            // gate / up: F16 out
    float* y;             // down: F32 out
    int ldo;
    int skip_le;          // the experts of at most this many rows left out (the light kernels took them; ds4_iq.cuh)
};

// one 32-value block of BN weight rows (rows c0 .., row bytes rb, block kb) -> ws[32][BN + 1]
__device__ __forceinline__ void mx_tile(const uint8_t* w, size_t rb, int c0, int kb, const float* lut,
                                        float (*ws)[BN + 1]) {
    const int r = threadIdx.x >> 2, q = threadIdx.x & 3;   // row r of the tile, values [8 q, 8 q + 8)
    const uint8_t* p = w + (size_t) (c0 + r) * rb + (size_t) kb * kMxBytes;
    const float d = e8m0_half(p[0]);
    const int b0 = (q & 1) * 8, hi = q >> 1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t c = p[1 + b0 + j];
        ws[q * 8 + j][r] = lut[hi ? (c >> 4) : (c & 15u)] * d;
    }
}

template <bool GATE_UP>
__global__ void __launch_bounds__(kThreads) mx_set_kernel(const SetK a) {
    __shared__ float lut[16];
    __shared__ float wg[32][BN + 1];
    __shared__ float wu[GATE_UP ? 32 : 1][BN + 1];
    __shared__ float xs[BM][33];
    __shared__ int src[BM];
    lut_init(lut);
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * BM;
    if (r0 >= hi || hi - lo <= a.skip_le) return;   // (uniform: before any barrier but lut_init's writes, which nobody
                                                    // reads then; skip_le: the light kernels' experts)
    const int nr = min(BM, hi - r0);
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = mx_row_bytes(K);
    const int tid = (int) threadIdx.x;
    if (tid < BM) src[tid] = tid < nr ? (GATE_UP ? a.idx[r0 + tid] : r0 + tid) : -1;
    __syncthreads();
    const int ty = threadIdx.x / (BN / TN), tx = threadIdx.x % (BN / TN);
    float ag[TM][TN], au[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) ag[i][j] = au[i][j] = 0.0f;
    for (int kb = 0; kb < K / kMxBlock; ++kb) {
        mx_tile(blob + a.tr[GATE_UP ? 0 : 2], rb, c0, kb, lut, wg);
        if (GATE_UP) mx_tile(blob + a.tr[1], rb, c0, kb, lut, wu);
        for (int i = threadIdx.x; i < BM * kMxBlock; i += kThreads) {   // the rows' 32 inputs
            const int r = i / kMxBlock, c = i % kMxBlock, sr = src[r];
            float v = 0.0f;
            if (sr >= 0) {
                const size_t at = (size_t) sr * a.ldx + (size_t) kb * kMxBlock + c;
                v = GATE_UP ? a.xf[at] : __half2float(a.xh[at]);
            }
            xs[r][c] = v;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < kMxBlock; ++kk) {
            float xv[TM], gw[TN], uw[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) xv[i] = xs[ty * TM + i][kk];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                gw[j] = wg[kk][tx * TN + j];
                if (GATE_UP) uw[j] = wu[kk][tx * TN + j];
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    ag[i][j] = fmaf(xv[i], gw[j], ag[i][j]);
                    if (GATE_UP) au[i][j] = fmaf(xv[i], uw[j], au[i][j]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = ty * TM + i;
        if (r >= nr) continue;
        const size_t lr = (size_t) (r0 + r);
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int c = c0 + tx * TN + j;
            if (GATE_UP) a.h[lr * a.ldo + c] = __float2half_rn(swiglu(ag[i][j], au[i][j], a.limit));
            else a.y[lr * a.ldo + c] = ag[i][j];
        }
    }
}

// the same on the tensor cores: a block BM rows x BN outputs, 8 warps each 16 rows x 32 outputs (2 fragments, gate and
// up: 4), a 32-value MXFP4 block of K a step (2 WMMA k-steps), the tiles in shared memory as F16
#if !defined(STRATA_USE_HIP)
constexpr int kLdT = 40;   // halves a tile row (32 + 8: WMMA wants a multiple of 8; the pad spreads the banks)
template <bool GATE_UP>
__global__ void __launch_bounds__(kThreads) mx_set_tc_kernel(const SetK a) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    struct Tiles {
        __half x[BM][kLdT], wg[BN][kLdT], wu[GATE_UP ? BN : 1][kLdT];
    };
    struct Out {
        float g[BM][BN + 4], u[GATE_UP ? BM : 1][BN + 4];
    };
    __shared__ __align__(32) unsigned char smem[sizeof(Tiles) > sizeof(Out) ? sizeof(Tiles) : sizeof(Out)];
    __shared__ float lut[16];
    __shared__ int src[BM];
    Tiles& T = *reinterpret_cast<Tiles*>(smem);
    Out& O = *reinterpret_cast<Out*>(smem);
    lut_init(lut);
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * BM;
    if (r0 >= hi || hi - lo <= a.skip_le) return;   // (uniform; skip_le: the light kernels' experts)
    const int nr = min(BM, hi - r0);
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = mx_row_bytes(K);
    const int tid = (int) threadIdx.x, warp = tid >> 5;
    if (tid < BM) src[tid] = tid < nr ? (GATE_UP ? a.idx[r0 + tid] : r0 + tid) : -1;
    __syncthreads();
    const int wm_ = warp >> 1, wn = (warp & 1) * 2;   // the warp's 16 rows, its 2 x 16 outputs
    wm::fragment<wm::accumulator, 16, 16, 16, float> fg[2], fu[2];
    for (int j = 0; j < 2; ++j) {
        wm::fill_fragment(fg[j], 0.0f);
        wm::fill_fragment(fu[j], 0.0f);
    }
    const int tr = tid >> 2, tq = tid & 3;   // the thread's tile row, its 8 values [8 tq, 8 tq + 8)
    for (int kb = 0; kb < K / kMxBlock; ++kb) {
        {   // the weights: row tr of the outputs, values 8 tq ..
            for (int m = 0; m < (GATE_UP ? 2 : 1); ++m) {
                const uint8_t* q = blob + a.tr[GATE_UP ? m : 2] + (size_t) (c0 + tr) * rb + (size_t) kb * kMxBytes;
                const float d = e8m0_half(q[0]);
                const int b0 = (tq & 1) * 8, hn = tq >> 1;
                __half* dst = m == 0 ? &T.wg[tr][tq * 8] : &T.wu[tr][tq * 8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t c = q[1 + b0 + j];
                    dst[j] = __float2half_rn(lut[hn ? (c >> 4) : (c & 15u)] * d);
                }
            }
            // the inputs: row tr, values 8 tq ..
            const int sr = src[tr];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                __half v = __float2half_rn(0.0f);
                if (sr >= 0) {
                    const size_t at = (size_t) sr * a.ldx + (size_t) kb * kMxBlock + tq * 8 + j;
                    v = GATE_UP ? __float2half_rn(a.xf[at]) : a.xh[at];
                }
                T.x[tr][tq * 8 + j] = v;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
            wm::load_matrix_sync(fa, &T.x[wm_ * 16][kk], kLdT);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
                wm::load_matrix_sync(fb, &T.wg[(wn + j) * 16][kk], kLdT);
                wm::mma_sync(fg[j], fa, fb, fg[j]);
                if (GATE_UP) {
                    wm::load_matrix_sync(fb, &T.wu[(wn + j) * 16][kk], kLdT);
                    wm::mma_sync(fu[j], fa, fb, fu[j]);
                }
            }
        }
        __syncthreads();
    }
    for (int j = 0; j < 2; ++j) {
        wm::store_matrix_sync(&O.g[wm_ * 16][(wn + j) * 16], fg[j], BN + 4, wm::mem_row_major);
        if (GATE_UP) wm::store_matrix_sync(&O.u[wm_ * 16][(wn + j) * 16], fu[j], BN + 4, wm::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < BM * BN; i += kThreads) {
        const int r = i / BN, c = i % BN;
        if (r >= nr) continue;
        const size_t lr = (size_t) (r0 + r);
        if (GATE_UP) a.h[lr * a.ldo + c0 + c] = __float2half_rn(swiglu(O.g[r][c], O.u[r][c], a.limit));
        else a.y[lr * a.ldo + c0 + c] = O.g[r][c];
    }
#else
    (void) a;
#endif
}
#endif
#if defined(STRATA_USE_HIP)
// the same on an AMD wave32 GPU's WMMA (RDNA3 / RDNA3.5 gfx11, RDNA4 gfx12): 8 waves each 16 rows x 32 outputs, the
// tiles in shared memory as F16, F32 accumulation - each lane gives its row / column's 16 values of a k-step (gfx12:
// its half of them), and holds 8 of the 16 x 16 results (rows 2 i + hi on gfx11, 8 hi + i on gfx12; column lane % 16)
using h16v = _Float16 __attribute__((ext_vector_type(16)));
using f8v = float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ f8v set_wmma(h16v a, h16v b, f8v c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif defined(__gfx1200__) || defined(__gfx1201__)
    using h8 = _Float16 __attribute__((ext_vector_type(8)));
    const int k0 = (threadIdx.x & 31) / 16 * 8;
    h8 aa, bb;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        aa[i] = a[k0 + i];
        bb[i] = b[k0 + i];
    }
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(aa, bb, c);
#else
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ int set_wmma_row(int i, int hi) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return 8 * hi + i;
#else
    return 2 * i + hi;
#endif
}
constexpr int kLdH = 40;   // halves a tile row (32 + 8: the pad spreads the banks)
template <bool GATE_UP>
__global__ void __launch_bounds__(kThreads) mx_set_wmma_kernel(const SetK a) {
    struct Tiles {
        _Float16 x[BM][kLdH], wg[BN][kLdH], wu[GATE_UP ? BN : 1][kLdH];
    };
    struct Out {
        float g[BM][BN + 4], u[GATE_UP ? BM : 1][BN + 4];
    };
    __shared__ __align__(16) unsigned char smem[sizeof(Tiles) > sizeof(Out) ? sizeof(Tiles) : sizeof(Out)];
    __shared__ float lut[16];
    __shared__ int src[BM];
    Tiles& T = *reinterpret_cast<Tiles*>(smem);
    Out& O = *reinterpret_cast<Out*>(smem);
    lut_init(lut);
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi_r = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * BM;
    if (r0 >= hi_r || hi_r - lo <= a.skip_le) return;   // (uniform; skip_le: the light kernels' experts)
    const int nr = min(BM, hi_r - r0);
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = mx_row_bytes(K);
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    if (tid < BM) src[tid] = tid < nr ? (GATE_UP ? a.idx[r0 + tid] : r0 + tid) : -1;
    __syncthreads();
    const int wm_ = warp >> 1, wn = (warp & 1) * 2;   // the wave's 16 rows, its 2 x 16 outputs
    f8v fg[2], fu[2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) fg[j][i] = fu[j][i] = 0.0f;
    const int tr = tid >> 2, tq = tid & 3;   // the thread's tile row, its 8 values [8 tq, 8 tq + 8)
    for (int kb = 0; kb < K / kMxBlock; ++kb) {
        for (int m = 0; m < (GATE_UP ? 2 : 1); ++m) {
            const uint8_t* q = blob + a.tr[GATE_UP ? m : 2] + (size_t) (c0 + tr) * rb + (size_t) kb * kMxBytes;
            const float d = e8m0_half(q[0]);
            const int b0 = (tq & 1) * 8, hn = tq >> 1;
            _Float16* dst = m == 0 ? &T.wg[tr][tq * 8] : &T.wu[tr][tq * 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t cc = q[1 + b0 + j];
                dst[j] = (_Float16) (lut[hn ? (cc >> 4) : (cc & 15u)] * d);
            }
        }
        const int sr = src[tr];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = 0.0f;
            if (sr >= 0) {
                const size_t at = (size_t) sr * a.ldx + (size_t) kb * kMxBlock + tq * 8 + j;
                v = GATE_UP ? a.xf[at] : __half2float(a.xh[at]);
            }
            T.x[tr][tq * 8 + j] = (_Float16) v;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            h16v av;
#pragma unroll
            for (int i = 0; i < 16; ++i) av[i] = T.x[wm_ * 16 + l16][kk + i];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                h16v bv;
#pragma unroll
                for (int i = 0; i < 16; ++i) bv[i] = T.wg[(wn + j) * 16 + l16][kk + i];
                fg[j] = set_wmma(av, bv, fg[j]);
                if (GATE_UP) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) bv[i] = T.wu[(wn + j) * 16 + l16][kk + i];
                    fu[j] = set_wmma(av, bv, fu[j]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = wm_ * 16 + set_wmma_row(i, hi), cc = (wn + j) * 16 + l16;
            O.g[r][cc] = fg[j][i];
            if (GATE_UP) O.u[r][cc] = fu[j][i];
        }
    __syncthreads();
    for (int i = tid; i < BM * BN; i += kThreads) {
        const int r = i / BN, cc = i % BN;
        if (r >= nr) continue;
        const size_t lr = (size_t) (r0 + r);
        if (GATE_UP) a.h[lr * a.ldo + c0 + cc] = __float2half_rn(swiglu(O.g[r][cc], O.u[r][cc], a.limit));
        else a.y[lr * a.ldo + c0 + cc] = O.g[r][cc];
    }
}
#endif
bool tc_ok() {   // sm_70 and later (WMMA F16) / AMD gfx11, gfx12 (wave32 WMMA); STRATA_DS4_NO_TC=1 keeps the F32 kernel
#if defined(STRATA_USE_HIP)
    // Per-device cache: mixed-GPU boxes (e.g. RX 7900 XT gfx1100 + RX 6700 XT gfx1031) must never
    // inherit a WMMA-capable flag onto an RDNA2 device that lacks WMMA instructions.
    static std::atomic<int> state[16];   // 0: unknown, 1: WMMA, 2: scalar F32
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return false;
    int v = state[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        const char* env = std::getenv("STRATA_DS4_NO_TC");
        bool yes = false;
        if (!(env != nullptr && env[0] == '1')) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                const char* arch = prop.gcnArchName;
                for (const char* p : {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1200", "gfx1201"})
                    if (std::strncmp(arch, p, 7) == 0) { yes = true; break; }
            }
        }
        v = yes ? 1 : 2;
        state[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
#else
    static std::atomic<int> state[16];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return false;
    int v = state[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        const char* env = std::getenv("STRATA_DS4_NO_TC");
        v = (major >= 7 && !(env != nullptr && env[0] == '1')) ? 1 : 2;
        state[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
#endif
}

// ---------------------------------------------------------------- scratch
constexpr int kMaxEmbd = 8192;
constexpr int kMaxQK = 32768;   // a Q8_0 GEMV's inputs at most
struct Scratch {
    float* part = nullptr;   // [8][kMaxEmbd]: a token's experts' down outputs
    int8_t *xq = nullptr, *hq = nullptr, *mq = nullptr;   // int8 rows: x [kMaxEnt], h [kMaxEnt * 8], the GEMVs'
    float *xd = nullptr, *hd = nullptr, *md = nullptr;     // [kMaxMvJobs * kMaxMvCols] inputs; their scales
    float2* mds = nullptr;                                 // packed {xd, sum(xq)} per 32-element sub-block (1 MiB/stream)
};
std::mutex g_mu;
std::unordered_map<cudaStream_t, Scratch> g_scratch;

Scratch* scratch(cudaStream_t s) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_scratch.find(s);
    if (it != g_scratch.end()) return &it->second;
    Scratch sc;
    const size_t nx = (size_t) kMaxEnt * kMaxEmbd, nh = (size_t) kMaxEnt * 8 * kMaxEmbd,
                 nm = (size_t) x3::kMaxMvJobs * x3::kMaxMvCols * kMaxQK;
    if (cudaMalloc(&sc.part, (size_t) 8 * kMaxEmbd * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.xq, nx) != cudaSuccess || cudaMalloc(&sc.xd, nx / 32 * 4) != cudaSuccess ||
        cudaMalloc(&sc.hq, nh) != cudaSuccess || cudaMalloc(&sc.hd, nh / 32 * 4) != cudaSuccess ||
        cudaMalloc(&sc.mq, nm) != cudaSuccess || cudaMalloc(&sc.md, nm / 32 * 4) != cudaSuccess ||
        cudaMalloc(&sc.mds, nm / 32 * sizeof(float2)) != cudaSuccess) {
        (void) cudaGetLastError();
        if (sc.part) cudaFree(sc.part);
        if (sc.xq) cudaFree(sc.xq);
        if (sc.xd) cudaFree(sc.xd);
        if (sc.hq) cudaFree(sc.hq);
        if (sc.hd) cudaFree(sc.hd);
        if (sc.mq) cudaFree(sc.mq);
        if (sc.md) cudaFree(sc.md);
        if (sc.mds) cudaFree(sc.mds);
        fail("scratch: cudaMalloc failed");
        return nullptr;
    }
    return &g_scratch.emplace(s, sc).first->second;
}

bool mx_geometry(const char* who, int k, int n_embd, int n_ff) {
    if (k < 1 || k > 8 || n_embd % BN != 0 || n_ff % BN != 0 || n_embd > kMaxEmbd || n_ff % kMxBlock != 0) {
        std::fprintf(stderr, "ds4 gguf %s: geometry not covered (k %d n_embd %d n_ff %d)\n", who, k, n_embd, n_ff);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------- entry points
bool prepare(cudaStream_t s) {
    if (scratch(s) == nullptr) return false;
    iq::prepare_v100_moe(s);
    return true;
}

int launch_errors() { return g_errors.load(std::memory_order_relaxed); }

size_t type_row_bytes(int type, int64_t k) {
    if (type == kTypeMXFP4) return k % kMxBlock == 0 ? mx_row_bytes(k) : 0;
    // known(), not supported(): a type with no device kernel still has a layout, and its rows are read by the CPU lane
    return iq::known(type) && k % iq::block_values(type) == 0 ? iq::row_bytes(type, k) : 0;
}
int type_block(int type) { return type == kTypeMXFP4 ? kMxBlock : iq::known(type) ? iq::block_values(type) : 0; }
const char* type_name(int type) { return type == kTypeMXFP4 ? "MXFP4" : iq::name(type); }
bool type_on_device(int type) { return type == kTypeMXFP4 || iq::supported(type); }
bool type_on_chunk(int type) {
#if defined(STRATA_METAL)
    // ds4_mm.metal instantiates the tile GEMM for IQ2_XXS / IQ2_XS / IQ2_S only; IQ1_M (the 2.00 bpw pack's type) has
    // the matvec kernel but no tile one, so a chunked prompt would stop in "kernel launch with no Metal dispatch".
    if (type == iq::kIQ4_NL) return false;   // (IQ1_M and IQ1_S: the tile kernels, DS4_MM_INST(29) / (19) and iq_bs)
    return type_on_device(type);
#else
    (void) type;
    return true;   // CUDA and HIP: the chunk path takes whatever the layer holds (types with no GPU kernel stay on the CPU lane)
#endif
}

namespace {
size_t row_stride(const x3::Mat& m) {   // values (BF16) or bytes (MXFP4, Q8_0, a low-bit type) a row
    if (m.ld > 0) return (size_t) m.ld;
    return m.fmt == kFmtMXFP4 ? mx_row_bytes(m.k)
           : m.fmt == kFmtQ8_0 ? q8_row_bytes(m.k)
           : m.fmt == kFmtGG   ? type_row_bytes(m.K, m.k)
                               : (size_t) m.k;
}
// a layer's low-bit experts as ds4_iq's arguments (false: its types not covered - printed)
bool iq_args(const x3::ExpertLayout& lay, int n_embd, int n_ff, float limit, iq::Args& ia, const char* who) {
    ia = iq::Args{};
    for (int r = 0; r < 3; ++r) ia.tr[r] = lay.trellis[r];
    ia.n_embd = n_embd;
    ia.n_ff = n_ff;
    ia.limit = limit;
    ia.tg = expert_type(lay, 0);
    ia.td = expert_type(lay, 2);
    if (ia.tg != expert_type(lay, 1) || !iq::supported(ia.tg) || !iq::supported(ia.td) || n_embd % iq::block_values(ia.tg) != 0 ||
        n_ff % iq::block_values(ia.td) != 0) {
        std::fprintf(stderr, "ds4 gguf %s: expert types %s / %s / %s (n_embd %d, n_ff %d) not covered\n", who,
                     type_name(expert_type(lay, 0)), type_name(expert_type(lay, 1)), type_name(expert_type(lay, 2)),
                     n_embd, n_ff);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}
template <int NC>
void mv_launch(int f, const BfJobs& J, int nj, int max_n, int max_k, bool vec, cudaStream_t s) {
    const dim3 grid((unsigned) ((max_n + kWarps - 1) / kWarps), (unsigned) nj);
    if (f == 1) {
#if defined(STRATA_METAL)
        if (max_n > 0 && nj > 0 &&
            ::strata::dsv41::metal_host::mx_mv((const void*) &J, nj, max_n, sizeof(BfJob), 1)) return;
#endif
        if (vec) {
            constexpr int NR = (NC >= 2 && NC <= 8) ? 2 : 1;
            constexpr int kRows = kWarps * 2 * NR;
            const dim3 gmx((unsigned) ((max_n + kRows - 1) / kRows), (unsigned) nj);
            strata_ds4_launch(mx_mv_hw_kernel<NC, NR>, gmx, kThreads, 0, s, J);
        } else {
            strata_ds4_launch(mx_mv_kernel<NC, false, false>, grid, kThreads, 0, s, J);
        }
    } else if (f == 2) {   // (vec here: every row 4-byte aligned, so staged)
#if defined(STRATA_METAL)
        if (max_n > 0 && nj > 0 &&
            ::strata::dsv41::metal_host::mx_mv((const void*) &J, nj, max_n, sizeof(BfJob), 2)) return;
#endif
        if (vec) {
            if constexpr (NC >= 2 && NC <= 8) {
                if ((int64_t) max_n * nj >= 3072) {
                    const dim3 gq8((unsigned) ((max_n + kWarps * 2 - 1) / (kWarps * 2)), (unsigned) nj);
                    strata_ds4_launch(q8_mv_sm_kernel<NC, 2>, gq8, kThreads, 0, s, J);
                } else {
                    strata_ds4_launch(q8_mv_sm_kernel<NC, 1>, grid, kThreads, 0, s, J);
                }
            } else if constexpr (NC > 8) {
                strata_ds4_launch(q8_mv_sm_kernel<NC, 1>, grid, kThreads, 0, s, J);
            } else {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
                if constexpr (NC == 1) {
                    bool all_vec16 = true;
                    bool all_sk5 = true;
                    int tot_rows = 0;
                    for (int i = 0; i < nj; ++i) {
                        const BfJob& bj = J.j[i];
                        const int nb = bj.k >> 5;
                        if (((uintptr_t) bj.w & 15u) != 0 || (bj.ld & 15u) != 0 || (nb & 31) != 0 || nb <= 0) {
                            all_vec16 = false;
                            all_sk5 = false;
                        } else if (nb % 160 != 0) {
                            all_sk5 = false;
                        }
                        tot_rows += bj.n;
                    }
                    if (all_sk5 && tot_rows <= 1024) {
                        Q8GrpB1Args ga{};
                        ga.J = J;
                        ga.nj = nj;
                        int off = 0;
                        for (int i = 0; i < nj; ++i) { ga.row_off[i] = off; off += J.j[i].n; }
                        ga.row_off[nj] = off;
                        strata_ds4_launch(q8_mv_sk5_grouped_kernel, dim3((unsigned) tot_rows), 160, 0, s, ga);
                        return;
                    }
                    if (all_vec16 && nj >= 2) {
                        Q8GrpB1Args ga{};
                        ga.J = J;
                        ga.nj = nj;
                        int off = 0;
                        for (int i = 0; i < nj; ++i) { ga.row_off[i] = off; off += J.j[i].n; }
                        ga.row_off[nj] = off;
                        strata_ds4_launch(q8_mv_grouped_b1_kernel, dim3((unsigned) ((tot_rows + 3) / 4)), 128, 0, s, ga);
                        return;
                    }
                    if (all_vec16 && max_n <= 1024 && max_k >= 2048) {
                        const dim3 gsk4((unsigned) ((max_n + 1) / 2), (unsigned) nj);
                        strata_ds4_launch(q8_mv_sk4_kernel, gsk4, kThreads, 0, s, J);
                        return;
                    }
                }
#endif
                strata_ds4_launch(q8_mv_kernel<NC, true>, grid, kThreads, 0, s, J);
            }
        } else {
            strata_ds4_launch(q8_mv_kernel<NC, false>, grid, kThreads, 0, s, J);
        }
    } else {
#if defined(STRATA_METAL)
        if (vec && max_n > 0 && nj > 0 &&
            ::strata::dsv41::metal_host::mx_mv((const void*) &J, nj, max_n, sizeof(BfJob), 0)) return;
#endif
        if (vec) {
            if constexpr (NC >= 2 && NC <= 8) {
                const dim3 gbf((unsigned) ((max_n + kWarps * 2 - 1) / (kWarps * 2)), (unsigned) nj);
                if (max_k > 2048) strata_ds4_launch(bf16_mv_sm_kernel<NC, 2, 2>, gbf, kThreads, 0, s, J);
                else strata_ds4_launch(bf16_mv_sm_kernel<NC, 2, 1>, gbf, kThreads, 0, s, J);
            } else if constexpr (NC > 8) {
                strata_ds4_launch(bf16_mv_sm_kernel<NC, 1, 1>, grid, kThreads, 0, s, J);
            } else {
                strata_ds4_launch(bf16_mv_kernel<NC, true>, grid, kThreads, 0, s, J);
            }
        } else {
            strata_ds4_launch(bf16_mv_kernel<NC, false>, grid, kThreads, 0, s, J);
        }
    }
}
void mv_set(int f, const BfJobs& J, int nj, int max_n, int max_k, int max_c, bool vec, cudaStream_t s) {
    if (nj == 0) return;
    if (max_c <= 1) mv_launch<1>(f, J, nj, max_n, max_k, vec, s);
    else if (max_c <= 2) mv_launch<2>(f, J, nj, max_n, max_k, vec, s);
    else if (max_c <= 4) mv_launch<4>(f, J, nj, max_n, max_k, vec, s);
    else if (max_c <= 6) mv_launch<6>(f, J, nj, max_n, max_k, vec, s);
    else if (max_c <= 8) mv_launch<8>(f, J, nj, max_n, max_k, vec, s);
    else mv_launch<16>(f, J, nj, max_n, max_k, vec, s);
}
}  // namespace

bool mv_swiglu(const x3::Mat& w1, const x3::Mat& w3, const float* x, int ncol, size_t x_cs,
               float limit, float* out, size_t out_cs, cudaStream_t s) {
#if defined(STRATA_METAL)
    (void) w1; (void) w3; (void) x; (void) ncol; (void) x_cs; (void) limit; (void) out; (void) out_cs; (void) s;
    return false;
#else
    if (w1.fmt != kFmtGG || w3.fmt != kFmtGG || w1.K != iq::kQ5_K || w3.K != iq::kQ5_K) return false;
    if (w1.raw == nullptr || w3.raw == nullptr || x == nullptr || out == nullptr) return false;
    if (w1.k != w3.k || w1.n != w3.n || w1.k <= 0 || w1.n <= 0 || w1.k % 256 != 0 || w1.k > kMaxQK) return false;
    if (ncol < 1) return false;
    Scratch* sc = scratch(s);
    if (sc == nullptr) return false;
    const size_t ld1 = row_stride(w1), ld3 = row_stride(w3);
    if (((uintptr_t) w1.raw & 15u) != 0 || ((uintptr_t) w3.raw & 15u) != 0 || (ld1 & 15u) != 0 || (ld3 & 15u) != 0)
        return false;
#if !defined(STRATA_METAL) && !defined(STRATA_USE_HIP)
    if (iq::mma884_enabled() && ncol >= iq::mma884_min_m()) {
        const size_t xh_cap = (size_t) x3::kMaxMvJobs * x3::kMaxMvCols * kMaxQK;
        if (iq::gemm_q5k_swiglu_mma884((const uint8_t*) w1.raw, ld1, (const uint8_t*) w3.raw, ld3,
                                       w1.k, w1.n, ncol, limit, x, ncol > 1 ? x_cs : (size_t) w1.k,
                                       reinterpret_cast<uint16_t*>(sc->mq), xh_cap, out, out_cs, s))
            return true;
    }
#endif
    if (ncol > x3::kMaxMvCols) return false;
    q8_quant_ds(x, ncol > 1 ? x_cs : (size_t) w1.k, ncol, w1.k, sc->mq, sc->md, sc->mds, s);
    return iq::mv_q5k_swiglu((const uint8_t*) w1.raw, ld1, (const uint8_t*) w3.raw, ld3,
                             w1.k, w1.n, ncol, limit, sc->mq, sc->md, sc->mds, out, out_cs, s);
#endif
}

x3::Mat view(const x3::Mat& m, int c0, int nc) {
    x3::Mat v = m;
    const size_t ld = row_stride(m);
    v.ld = (int) ld;
    v.raw = m.fmt != kFmtBF16 ? (const void*) ((const uint8_t*) m.raw + (size_t) c0 * ld)
                              : (const void*) ((const uint16_t*) m.raw + (size_t) c0 * ld);
    v.n = nc;
    return v;
}

bool mv(const x3::MvJob* jobs, int n, cudaStream_t s) {
    if (n <= 0 || n > x3::kMaxMvJobs) return false;
#if !defined(STRATA_METAL) && !defined(STRATA_USE_HIP)
    if (iq::mma884_enabled()) {
        const int min_m = iq::mma884_min_m();
        const int mask = iq::mma884_mask();
        bool any_m = false;
        for (int i = 0; i < n; ++i) {
            const x3::Mat& m = *jobs[i].m;
            if (jobs[i].ncol < min_m) continue;
            if (((mask & 1) && m.fmt == kFmtGG && m.K == iq::kQ5_K && m.k >= 256 && (m.k & 255) == 0) ||
                ((mask & 2) && m.fmt == kFmtQ8_0 && m.k >= 64 && (m.k & 63) == 0) ||
                ((mask & 4) && m.fmt == kFmtBF16 && m.k >= 64 && (m.k & 63) == 0)) {
                any_m = true;
                break;
            }
        }
        if (any_m) {
            Scratch* sc = scratch(s);
            if (sc != nullptr) {
                const size_t xh_cap = (size_t) x3::kMaxMvJobs * x3::kMaxMvCols * kMaxQK;
                // Batch homogeneous Q5_K multi-jobs (e.g. wo_a 4x(512->1024)) into 1 single convert + GEMM launch.
                if (n >= 2 && (mask & 1) != 0) {
                    const x3::Mat& m0 = *jobs[0].m;
                    const int b_k = m0.k, b_col = jobs[0].ncol;
                    bool all_q5k_same = (m0.fmt == kFmtGG && m0.K == iq::kQ5_K && b_col >= min_m && b_k >= 256 && (b_k & 255) == 0);
                    iq::Q5kBatchJob bj[x3::kMaxMvJobs];
                    for (int i = 0; all_q5k_same && i < n; ++i) {
                        const x3::MvJob& q = jobs[i];
                        const x3::Mat& m = *q.m;
                        if (m.fmt != kFmtGG || m.K != iq::kQ5_K || m.k != b_k || q.ncol != b_col ||
                            m.raw == nullptr || q.xf == nullptr || q.y == nullptr) {
                            all_q5k_same = false;
                            break;
                        }
                        bj[i].w = (const uint8_t*) m.raw;
                        bj[i].ld = row_stride(m);
                        bj[i].xf = q.xf;
                        bj[i].xf_cs = q.ncol > 1 ? q.xf_cs : (size_t) m.k;
                        bj[i].y = q.y;
                        bj[i].y_cs = q.y_cs;
                        bj[i].bias = q.bias;
                        bj[i].alpha = q.alpha;
                        bj[i].n = m.n;
                    }
                    if (all_q5k_same && iq::gemm_q5k_batch(bj, n, b_k, b_col, reinterpret_cast<uint16_t*>(sc->mq), xh_cap, s)) {
                        check("mv");
                        return true;
                    }
                }
                // Batch homogeneous Q8_0 multi-jobs (e.g. {wq_a(1280), wkv(512), c_wkv(512), c_wgate(512)}) into 1 launch!
                if (n >= 2 && (mask & 2) != 0) {
                    const x3::Mat& m0 = *jobs[0].m;
                    const int b_k = m0.k, b_col = jobs[0].ncol;
                    bool all_q8_same = (m0.fmt == kFmtQ8_0 && b_col >= min_m && b_k >= 64 && (b_k & 63) == 0);
                    iq::Q5kBatchJob bj[x3::kMaxMvJobs];
                    for (int i = 0; all_q8_same && i < n; ++i) {
                        const x3::MvJob& q = jobs[i];
                        const x3::Mat& m = *q.m;
                        if (m.fmt != kFmtQ8_0 || m.k != b_k || q.ncol != b_col ||
                            m.raw == nullptr || q.xf == nullptr || q.y == nullptr) {
                            all_q8_same = false;
                            break;
                        }
                        bj[i].w = (const uint8_t*) m.raw;
                        bj[i].ld = row_stride(m);
                        bj[i].xf = q.xf;
                        bj[i].xf_cs = q.ncol > 1 ? q.xf_cs : (size_t) m.k;
                        bj[i].y = q.y;
                        bj[i].y_cs = q.y_cs;
                        bj[i].bias = q.bias;
                        bj[i].alpha = q.alpha;
                        bj[i].n = m.n;
                    }
                    if (all_q8_same && iq::gemm_q8_0_batch(bj, n, b_k, b_col, reinterpret_cast<uint16_t*>(sc->mq), xh_cap, s)) {
                        check("mv");
                        return true;
                    }
                }
                x3::MvJob rem[x3::kMaxMvJobs];
                int nrem = 0;
                const float* last_xf = nullptr;
                size_t last_cs = 0;
                int last_col = 0, last_k = 0;
                for (int i = 0; i < n; ++i) {
                    const x3::MvJob& q = jobs[i];
                    const x3::Mat& m = *q.m;
                    bool done = false;
                    if (q.ncol >= min_m && m.raw != nullptr && q.xf != nullptr && q.y != nullptr) {
                        const size_t xcs = q.ncol > 1 ? q.xf_cs : (size_t) m.k;
                        const bool reuse = (q.xf == last_xf && xcs == last_cs && q.ncol == last_col && m.k == last_k);
                        if ((mask & 1) && m.fmt == kFmtGG && m.K == iq::kQ5_K && m.k >= 256 && (m.k & 255) == 0) {
                            done = iq::gemm_q5k_mma884((const uint8_t*) m.raw, row_stride(m), m.k, m.n, q.ncol,
                                                       q.xf, xcs, reinterpret_cast<uint16_t*>(sc->mq), xh_cap,
                                                       q.y, q.y_cs, q.bias, q.alpha, reuse, s);
                        } else if ((mask & 2) && m.fmt == kFmtQ8_0 && m.k >= 64 && (m.k & 63) == 0) {
                            done = iq::gemm_q8_0_mma884((const uint8_t*) m.raw, row_stride(m), m.k, m.n, q.ncol,
                                                        q.xf, xcs, reinterpret_cast<uint16_t*>(sc->mq), xh_cap,
                                                        q.y, q.y_cs, q.bias, q.alpha, reuse, s);
                        } else if ((mask & 4) && m.fmt == kFmtBF16 && m.k >= 64 && (m.k & 63) == 0) {
                            done = iq::gemm_bf16_mma884((const uint16_t*) m.raw, row_stride(m), m.k, m.n, q.ncol,
                                                        q.xf, xcs, reinterpret_cast<uint16_t*>(sc->mq), xh_cap,
                                                        q.y, q.y_cs, q.bias, q.alpha, reuse, s);
                        }
                        if (done) {
                            last_xf = q.xf; last_cs = xcs; last_col = q.ncol; last_k = m.k;
                            continue;
                        }
                    }
                    rem[nrem++] = q;
                }
                if (nrem == 0) {
                    check("mv");
                    return true;
                }
                if (nrem < n) return strata::ds4::gguf::mv(rem, nrem, s);
            }
        }
    }
    if (iq::q5k_wmma_enabled()) {
        bool any_w = false;
        for (int i = 0; i < n; ++i) {
            const x3::Mat& m = *jobs[i].m;
            if (m.fmt == kFmtGG && m.K == iq::kQ5_K && jobs[i].ncol >= iq::q5k_wmma_min_t() && m.k >= 256 && m.k % 256 == 0) {
                any_w = true;
                break;
            }
        }
        if (any_w) {
            Scratch* sc = scratch(s);
            if (sc != nullptr) {
                const size_t xh_cap = (size_t) x3::kMaxMvJobs * x3::kMaxMvCols * kMaxQK;
                x3::MvJob rem[x3::kMaxMvJobs];
                int nrem = 0;
                const float* last_xf = nullptr;
                size_t last_cs = 0;
                int last_col = 0, last_k = 0;
                for (int i = 0; i < n; ++i) {
                    const x3::MvJob& q = jobs[i];
                    const x3::Mat& m = *q.m;
                    if (m.fmt == kFmtGG && m.K == iq::kQ5_K && q.ncol >= iq::q5k_wmma_min_t() && m.k >= 256 && m.k % 256 == 0 &&
                        m.raw != nullptr && q.xf != nullptr && q.y != nullptr) {
                        const size_t xcs = q.ncol > 1 ? q.xf_cs : (size_t) m.k;
                        const bool reuse = (q.xf == last_xf && xcs == last_cs && q.ncol == last_col && m.k == last_k);
                        if (iq::gemm_q5k_wmma((const uint8_t*) m.raw, row_stride(m), m.k, m.n, q.ncol,
                                              q.xf, xcs, reinterpret_cast<uint16_t*>(sc->mq), xh_cap,
                                              q.y, q.y_cs, q.bias, q.alpha, reuse, s)) {
                            last_xf = q.xf; last_cs = xcs; last_col = q.ncol; last_k = m.k;
                            continue;
                        }
                    }
                    rem[nrem++] = q;
                }
                if (nrem == 0) {
                    check("mv");
                    return true;
                }
                if (nrem < n) return strata::ds4::gguf::mv(rem, nrem, s);
            }
        }
    }
#endif
#if !defined(STRATA_METAL)
    {
        int max_col = 0;
        for (int i = 0; i < n; ++i) max_col = std::max(max_col, jobs[i].ncol);
        if (max_col > x3::kMaxMvCols) {
            for (int c0 = 0; c0 < max_col; c0 += x3::kMaxMvCols) {
                x3::MvJob sub[x3::kMaxMvJobs];
                int ns = 0;
                for (int i = 0; i < n; ++i) {
                    if (jobs[i].ncol <= c0) continue;
                    x3::MvJob q = jobs[i];
                    const int nc = std::min(x3::kMaxMvCols, q.ncol - c0);
                    q.xf = jobs[i].xf + (size_t) c0 * jobs[i].xf_cs;
                    q.y = jobs[i].y + (size_t) c0 * jobs[i].y_cs;
                    q.ncol = nc;
                    sub[ns++] = q;
                }
                if (ns > 0 && !strata::ds4::gguf::mv(sub, ns, s)) return false;
            }
            return true;
        }
    }
#endif
#if defined(STRATA_METAL)
    if (ds4_dbg("DS4_MV_LOG")) {   // how the engine batches its matvec jobs (one call = one quantiser dispatch)
        static std::atomic<unsigned long long> calls{0}, jobsum{0};
        static std::atomic<unsigned long long> hist[9];
        static std::atomic<int> seen{0};
        calls.fetch_add(1); jobsum.fetch_add((unsigned long long) n);
        hist[n < 8 ? n : 8].fetch_add(1);
        if (seen.fetch_add(1) % 256 == 255)
            std::fprintf(stderr, "mvlog calls=%llu jobs=%llu avg=%.2f hist1..4=%llu,%llu,%llu,%llu 5+=%llu,%llu,%llu,%llu\n",
                         (unsigned long long) calls.load(), (unsigned long long) jobsum.load(),
                         (double) jobsum.load() / (double) calls.load(),
                         (unsigned long long) hist[1].load(), (unsigned long long) hist[2].load(),
                         (unsigned long long) hist[3].load(), (unsigned long long) hist[4].load(),
                         (unsigned long long) hist[5].load(), (unsigned long long) hist[6].load(),
                         (unsigned long long) hist[7].load(), (unsigned long long) hist[8].load());
    }
#endif
    BfJobs J[3] = {};   // the BF16 jobs, the MXFP4 ones, the Q8_0 ones: a launch each
    int nj[3] = {0, 0, 0}, max_n[3] = {0, 0, 0}, max_k[3] = {0, 0, 0}, max_c[3] = {1, 1, 1};
    bool vec[3] = {true, true, true};
    iq::MvJob IJ[x3::kMaxMvJobs];   // the low-bit ones (ds4_iq: a launch a type)
    int nij = 0;
    QuantItems QI;   // the int8 roundings of this call's jobs, one launch (identical inputs once)
    QI.n = 0;
    for (int i = 0; i < n; ++i) {
        const x3::MvJob& q = jobs[i];
        const x3::Mat& m = *q.m;
        if (m.fmt == kFmtGG) {   // the activations rounded to int8 (job i's rows of the scratch), then ds4_iq's GEMV
            Scratch* sc = scratch(s);
            if (sc == nullptr || m.raw == nullptr || q.xf == nullptr || q.y == nullptr || q.ncol < 1 ||
#if !defined(STRATA_METAL)
                q.ncol > x3::kMaxMvCols ||
#endif
                m.k > kMaxQK || type_row_bytes(m.K, m.k) == 0) {
                std::fprintf(stderr, "ds4 gguf mv: job %d unsupported (type %s k %d n %d)\n", i, type_name(m.K), m.k, m.n);
                g_errors.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            const size_t at = (size_t) i * x3::kMaxMvCols * kMaxQK;
#if !defined(STRATA_METAL)
            float2* mds_p = (m.K == iq::kQ5_K) ? (sc->mds + at / 32) : nullptr;
#else
            float2* mds_p = nullptr;
#endif
            const int qi = quant_add(QI, q.xf, q.ncol > 1 ? q.xf_cs : (size_t) m.k, q.ncol, m.k, sc->mq + at, sc->md + at / 32, mds_p);
            iq::MvJob& b = IJ[nij++];
            b.w = (const uint8_t*) m.raw;
            b.ld = row_stride(m);
            b.type = m.K;
            b.k = m.k;
            b.n = m.n;
            b.ncol = q.ncol;
            b.xq = QI.q[qi];
            b.xd = QI.d[qi];
            b.xds = QI.ds[qi];
            b.y = q.y;
            b.ycs = q.y_cs;
            b.bias = q.bias;
            b.alpha = q.alpha;
            continue;
        }
        const int f = m.fmt == kFmtMXFP4 ? 1 : m.fmt == kFmtQ8_0 ? 2 : 0;
        if ((m.fmt != kFmtBF16 && m.fmt != kFmtMXFP4 && m.fmt != kFmtQ8_0) || m.raw == nullptr || q.xf == nullptr ||
            q.y == nullptr || q.ncol < 1 || q.ncol > x3::kMaxMvCols || m.k <= 0 || m.n <= 0 ||
            (f != 0 && m.k % kMxBlock != 0)) {
            std::fprintf(stderr, "ds4 gguf mv: job %d unsupported (fmt %d k %d n %d, %d activations)\n", i, m.fmt, m.k,
                         m.n, q.ncol);
            g_errors.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        BfJob& b = J[f].j[nj[f]++];
        b.w = m.raw;
        b.ld = row_stride(m);
        b.x = q.xf;
        b.xcs = q.xf_cs;
        b.y = q.y;
        b.ycs = q.y_cs;
        b.bias = q.bias;
        b.alpha = q.alpha;
        b.k = m.k;
        b.n = m.n;
        b.ncol = q.ncol;
        max_n[f] = std::max(max_n[f], m.n);
        max_k[f] = std::max(max_k[f], m.k);
        max_c[f] = std::max(max_c[f], q.ncol);
        const bool xa = ((uintptr_t) b.x & 15u) == 0 && (q.ncol == 1 || b.xcs % 4 == 0);
        if (f == 2) {   // the activations rounded to int8 first (each job its own rows of the scratch)
            Scratch* sc = scratch(s);
            if (sc == nullptr || m.k > kMaxQK) {
                fail("mv: Q8_0 inputs past the scratch");
                return false;
            }
            const size_t at = (size_t) i * x3::kMaxMvCols * kMaxQK;
            const int qi = quant_add(QI, q.xf, q.ncol > 1 ? q.xf_cs : (size_t) m.k, q.ncol, m.k, sc->mq + at, sc->md + at / 32);
            b.xq = QI.q[qi];
            b.xd = QI.d[qi];
            vec[f] = vec[f] && b.ld % 4 == 0 && ((uintptr_t) b.w & 3u) == 0 && (m.k / 32) % 2 == 0;
        } else if (f == 1) {
            vec[f] = vec[f] && xa && b.ld % 4 == 0 && ((uintptr_t) b.w & 3u) == 0 && (m.k / kMxBlock) % 4 == 0;
        } else {
            vec[f] = vec[f] && xa && m.k % 8 == 0 && b.ld % 8 == 0 && ((uintptr_t) b.w & 15u) == 0;
        }
    }
    quant_flush(QI, s);
    for (int f = 0; f < 3; ++f) mv_set(f, J[f], nj[f], max_n[f], max_k[f], max_c[f], vec[f], s);
#if defined(STRATA_METAL)
    if (ds4_dbg("DS4_DBG_Q8") && nj[2] > 0) {   // DBG: the Q8_0 matvec's first job against a host recompute
        ds4_metal_flush();
        const BfJob& b = J[2].j[0];
        const uint8_t* w = (const uint8_t*) strata::gpu::host_view(b.w);
        const int8_t* xq = (const int8_t*) strata::gpu::host_view(b.xq);
        const float* xd = (const float*) strata::gpu::host_view(b.xd);
        const float* y = (const float*) strata::gpu::host_view(b.y);
        const float* xf = (const float*) strata::gpu::host_view(b.x);
        for (int c = 0; c < std::min(b.ncol, 2); ++c)
            for (int r = 0; r < 2; ++r) {
                double acc = 0.0, accf = 0.0;
                for (int kb = 0; kb < b.k / 32; ++kb) {
                    const uint8_t* p = w + (size_t) r * b.ld + (size_t) kb * 34;
                    uint16_t dh;
                    std::memcpy(&dh, p, 2);
                    float dw = __half2float(*(const __half*) &dh);
                    int sum = 0;
                    for (int j = 0; j < 32; ++j) sum += (int) (int8_t) p[2 + j] * (int) xq[(size_t) c * b.k + kb * 32 + j];
                    acc += (double) dw * xd[(size_t) c * (b.k / 32) + kb] * sum;
                    for (int j = 0; j < 32; ++j) accf += (double) dw * (int) (int8_t) p[2 + j] * xf[(size_t) c * b.xcs + kb * 32 + j];
                }
                std::fprintf(stderr, "DBG q8 job0 k=%d n=%d ncol=%d ld=%zu xcs=%zu c=%d r=%d recompute=%.5g exactf=%.5g kernel_y=%.5g xd0=%g xq0=%d\n", b.k, b.n, b.ncol,
                             b.ld, b.xcs, c, r, acc, accf, y[(size_t) c * b.ycs + r], xd[(size_t) c * (b.k / 32)], (int) xq[(size_t) c * b.k]);
            }
    }
#endif
    if (nij > 0 && !iq::mv(IJ, nij, s)) {
        fail("mv: a low-bit job not covered");
        return false;
    }
#if defined(STRATA_METAL)
    if (ds4_dbg("DS4_DBG_IQ") && nij > 0) {   // DBG: the low-bit matvec's first job against a host decode of its rows
        ds4_metal_flush();
        for (int ji = 0; ji < std::min(nij, 2); ++ji) {
            const iq::MvJob& b = IJ[ji];
            const uint8_t* w = (const uint8_t*) strata::gpu::host_view(b.w);
            const int8_t* xq = (const int8_t*) strata::gpu::host_view(b.xq);
            const float* xd = (const float*) strata::gpu::host_view(b.xd);
            const float* y = (const float*) strata::gpu::host_view(b.y);
            std::vector<uint16_t> row((size_t) b.k);
            for (int r = 0; r < 3; ++r) {
                if (!gg_row_to_bf16(b.type, w + (size_t) r * b.ld, b.k, row.data())) { std::fprintf(stderr, "DBG iq: no host decode for type %d\n", b.type); break; }
                double acc = 0.0;
                for (int i = 0; i < b.k; ++i) {
                    uint32_t u = (uint32_t) row[(size_t) i] << 16; float wf; std::memcpy(&wf, &u, 4);
                    acc += (double) wf * xq[i] * xd[i / 32];
                }
                std::fprintf(stderr, "DBG iq job %d type %d k=%d n=%d ncol=%d ld=%zu r=%d host=%.5g kernel=%.5g w=%p\n", ji, b.type, b.k, b.n, b.ncol, b.ld, r, acc, y[r], (const void*) b.w);
            }
        }
    }
#endif
    check("mv");
    return true;
}

void rows(const x3::Mat& m, uint16_t* dst, bool bf16, cudaStream_t s) {
#if defined(STRATA_METAL)
    if (!bf16 && m.raw != nullptr) {   // the prompt chunk's dense matrices: F16 rows for the MPP GEMM
        const int kind = m.fmt == kFmtGG ? m.K : m.fmt == kFmtQ8_0 ? 8 : m.fmt == kFmtBF16 ? 0 : -1;
        if (kind >= 0 && ::strata::dsv41::metal_host::dequant_rows(kind, m.raw, row_stride(m), m.k, m.n, dst)) return;
    }
#endif
#if defined(STRATA_METAL)
    if (m.fmt == kFmtGG && m.raw != nullptr) {   // (what the Metal dequantizers above did not take - they cover Q4_K, Q5_K and Q6_K as F16 rows; the CUDA kernel below has no Metal dispatch and would abort the engine)
        char what[192];
        std::snprintf(what, sizeof what, "rows: a dense %s matrix as %s rows has no Metal dequantizer (Q4_K, Q5_K, Q6_K, Q8_0 and BF16 as F16 rows do)",
                      iq::name(m.K), bf16 ? "BF16" : "F16");
        fail(what);
        return;
    }
#endif
    if (m.fmt == kFmtGG && m.raw != nullptr) {   // a K-quant / i-quant dense matrix (the ISTA-DAS sets' Q5_K): its own dequantizer
        if (!iq::dequant_rows(m.K, m.raw, row_stride(m), m.k, m.n, dst, bf16, s)) fail("rows: a low-bit type not covered");
        return;
    }
    if ((m.fmt != kFmtBF16 && m.fmt != kFmtQ8_0) || m.raw == nullptr) {
        fail("rows: not a BF16 or Q8_0 matrix");
        return;
    }
    const size_t ld = row_stride(m);
    const size_t total = (size_t) m.n * (size_t) m.k;
    const unsigned blocks = (unsigned) std::min<size_t>((total + 255) / 256, 65535);
    if (m.fmt == kFmtQ8_0) strata_ds4_launch(q8_rows_kernel, blocks, 256, 0, s, (const uint8_t*) m.raw, ld, m.k, m.n, dst, bf16);
    else strata_ds4_launch(bf16_rows_kernel, blocks, 256, 0, s, (const uint16_t*) m.raw, ld, m.k, m.n, dst, bf16);
    check("rows");
}

namespace {
// (staged when the matrix's rows are 4-byte aligned: 17 nb % 4 == 0; the blobs' offsets are)
template <int NE>
struct GateUpK {
    static void run(const MxArgs& m, dim3 grid, cudaStream_t s) {
        if (mx_row_bytes(m.n_embd) % 4 == 0) strata_ds4_launch(mx_gate_up_kernel<NE, true>, grid, kThreads, 0, s, m);
        else strata_ds4_launch(mx_gate_up_kernel<NE, false>, grid, kThreads, 0, s, m);
    }
};
// Bit-exact 2-rows-per-warp mx_down_kernel (Project Maya #2139): loads hq/hd once per row pair, identical 32-lane warp_sum order
template <int NE, bool ST>
__global__ void __launch_bounds__(kThreads, 2) mx_down_rows2_kernel(const MxArgs a) {
    __shared__ __align__(16) uint32_t stage[kWarps][2][32 * kMxBytes / 4];
    __shared__ int es[NE];
    const uint8_t* blob;
    int m0, m1;
    if (!mx_group(a, blockIdx.y, blob, m0, m1)) return;
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarps + wp) * 2;
    const int row1 = row0 + 1;
    const size_t rb = mx_row_bytes(a.n_ff);
    const uint8_t* d0 = blob + a.tr[2] + (size_t) row0 * rb;
    const uint8_t* d1 = d0 + rb;
    const int nb = a.n_ff / kMxBlock;
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        __syncthreads();
        if ((int) threadIdx.x < ne) es[threadIdx.x] = a.grp_ptr != nullptr ? a.grp_ent[mm + threadIdx.x] : mm + threadIdx.x;
        __syncthreads();
        if (row0 >= a.n_embd) continue;
        const bool has1 = row1 < a.n_embd;
        float ad0[NE], ad1[NE];
#pragma unroll
        for (int i = 0; i < NE; ++i) ad0[i] = ad1[i] = 0.0f;
        Fetch<kMxBytes> F0, F1;
        if (ST) {
            F0.load(d0, 0, min(32, nb));
            if (has1) F1.load(d1, 0, min(32, nb));
        }
        for (int b0 = 0; b0 < nb; b0 += 32) {
            const int nbk = min(32, nb - b0), b = b0 + lane;
            if (ST) {
                F0.store(stage[wp][0]);
                if (has1) F1.store(stage[wp][1]);
                if (b0 + 32 < nb) {
                    F0.load(d0, b0 + 32, min(32, nb - b0 - 32));
                    if (has1) F1.load(d1, b0 + 32, min(32, nb - b0 - 32));
                }
            }
            if (lane >= nbk) continue;
            uint4 q0, q1;
            const float dd0 = e8m0_half(ST ? mx_words_s(stage[wp][0], lane, q0) : mx_words_g(d0 + (size_t) b * kMxBytes, q0));
            const float dd1 = has1 ? e8m0_half(ST ? mx_words_s(stage[wp][1], lane, q1) : mx_words_g(d1 + (size_t) b * kMxBytes, q1)) : 0.0f;
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i < ne) {
                    const int4* hp = (const int4*) (a.hq + (size_t) es[i] * a.n_ff + (size_t) b * kMxBlock);
                    const int4 ha = hp[0], hb = hp[1];
                    const float hdv = a.hd[(size_t) es[i] * nb + b];
                    ad0[i] = fmaf(dd0 * hdv, (float) mx_dot(q0, ha, hb), ad0[i]);
                    if (has1) ad1[i] = fmaf(dd1 * hdv, (float) mx_dot(q1, ha, hb), ad1[i]);
                }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i)
            if (i < ne) {
                const float v0 = warp_sum(ad0[i]);
                const float v1 = has1 ? warp_sum(ad1[i]) : 0.0f;
                if (lane == 0) {
                    a.part[(size_t) es[i] * a.n_embd + row0] = v0;
                    if (has1) a.part[(size_t) es[i] * a.n_embd + row1] = v1;
                }
            }
    }
}
// Zero-tail packed 8-rows/warp MXFP4 down kernel for NB=36 (FF=1152 -> 9 full 32-blk steps) and NB=72 (FF=2304 -> 18 steps):
// eliminates 87.5% idle-lane tail on nb=36 (36 = 32 + 4), 100% lane utilization, 0 spills, 1.28-2.58x faster on DSpark!
template <int NE, int NB>
__global__ void __launch_bounds__(kThreads, 4) mx_down_pack8_kernel(const MxArgs a) {
    static_assert((8 * NB) % 32 == 0, "8 * NB must be a multiple of 32");
    static_assert((NB * kMxBytes) % 4 == 0, "row bytes must be 4-byte aligned");
    constexpr int kSteps = (8 * NB) / 32;
    __shared__ __align__(16) uint32_t stage[kWarps][32 * kMxBytes / 4];
    __shared__ int es[NE];
    const uint8_t* blob;
    int m0, m1;
    if (!mx_group(a, blockIdx.y, blob, m0, m1)) return;
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarps + wp) * 8;
    const uint8_t* dbase = blob + a.tr[2] + (size_t) row0 * (size_t) (NB * kMxBytes);
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        __syncthreads();
        if ((int) threadIdx.x < ne) es[threadIdx.x] = a.grp_ptr != nullptr ? a.grp_ent[mm + threadIdx.x] : mm + threadIdx.x;
        __syncthreads();
        if (row0 >= a.n_embd) continue;   // safe: after __syncthreads(), caller guarantees (n_embd & 7) == 0
        float out_acc[NE];                // lane r (0..7) accumulates output row0 + r
#pragma unroll
        for (int i = 0; i < NE; ++i) out_acc[i] = 0.0f;
        Fetch<kMxBytes> FD;
        FD.load(dbase, 0, 32);
#pragma unroll 1
        for (int s = 0; s < kSteps; ++s) {
            FD.store(stage[wp]);
            if (s + 1 < kSteps) FD.load(dbase, (s + 1) * 32, 32);
            const int g = s * 32 + lane;
            const int dr = g / NB;
            const int b = g - dr * NB;
            const int dr_lo = (s * 32) / NB;
            const int dr_hi = (s * 32 + 31) / NB;
            uint4 q;
            const float dd = e8m0_half(mx_words_s(stage[wp], lane, q));
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i < ne) {
                    const int4* hp = (const int4*) (a.hq + (size_t) es[i] * (NB * kMxBlock) + (size_t) b * kMxBlock);
                    const float contrib = dd * a.hd[(size_t) es[i] * NB + b] * (float) mx_dot(q, hp[0], hp[1]);
                    const float s_lo = warp_sum(dr == dr_lo ? contrib : 0.0f);
                    if (lane == dr_lo) out_acc[i] += s_lo;
                    if (dr_hi != dr_lo) {
                        const float s_hi = warp_sum(dr == dr_hi ? contrib : 0.0f);
                        if (lane == dr_hi) out_acc[i] += s_hi;
                    }
                }
        }
        if (lane < 8) {
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i < ne) a.part[(size_t) es[i] * a.n_embd + row0 + lane] = out_acc[i];
        }
    }
}

static bool mx_pack8_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_MX_PACK8");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();
    return on;
}
static int mx_max_ne() {
    static const int env = [] {
        const char* e = std::getenv("DS4_MX_MAX_NE");
        return (e != nullptr && *e != '\0') ? std::atoi(e) : -1;
    }();
    if (env > 0) return env;
    if (env == 0) return 16;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    static std::atomic<int> cache[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64) {
        int c = cache[dev].load(std::memory_order_relaxed);
        if (c == 0) {
            int maj = 0, minr = 0;
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev);
            c = (maj == 7 && minr == 0) ? 4 : 16;
            cache[dev].store(c, std::memory_order_relaxed);
        }
        return c;
    }
#endif
    return 16;
}

template <int NE>
struct DownK {
    static void run(const MxArgs& m, dim3 grid, cudaStream_t s) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
        if constexpr (NE <= 4) {
            if (mx_pack8_enabled() && (m.n_embd & 7) == 0 && (m.n_ff == 1152 || (m.n_ff == 2304 && NE >= 2))) {
                const dim3 g8((unsigned) ((m.n_embd + kWarps * 8 - 1) / (kWarps * 8)), grid.y);
                if (m.n_ff == 1152) strata_ds4_launch(mx_down_pack8_kernel<NE, 36>, g8, kThreads, 0, s, m);
                else strata_ds4_launch(mx_down_pack8_kernel<NE, 72>, g8, kThreads, 0, s, m);
                return;
            }
        }
#endif
        if constexpr (NE == 1 || NE == 2 || NE == 4 || NE == 8) {
            if ((m.n_embd & 1) == 0 && (grid.x & 1u) == 0) {
                const dim3 g2(grid.x / 2, grid.y);
                if (mx_row_bytes(m.n_ff) % 4 == 0) strata_ds4_launch(mx_down_rows2_kernel<NE, true>, g2, kThreads, 0, s, m);
                else strata_ds4_launch(mx_down_rows2_kernel<NE, false>, g2, kThreads, 0, s, m);
                return;
            }
        }
        if (mx_row_bytes(m.n_ff) % 4 == 0) strata_ds4_launch(mx_down_kernel<NE, true>, grid, kThreads, 0, s, m);
        else strata_ds4_launch(mx_down_kernel<NE, false>, grid, kThreads, 0, s, m);
    }
};
template <template <int> class Kern>
void launch_groups(const MxArgs& m, int rows, int groups, int ne_max, cudaStream_t s) {
    if (ne_max > 1) ne_max = std::min(ne_max, mx_max_ne());
    const dim3 grid((unsigned) ((rows + kWarps - 1) / kWarps), (unsigned) groups);
    if (ne_max <= 1) Kern<1>::run(m, grid, s);
    else if (ne_max <= 2) Kern<2>::run(m, grid, s);
    else if (ne_max <= 4) Kern<4>::run(m, grid, s);
    else Kern<8>::run(m, grid, s);
}

// ---------------------------------------------------------------- 0-VRAM Block-Major [nb][N] SoA (Volta/Turing sm_70..75)
namespace bsoa_mx {

static bool env_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_BSOA");
        return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
    }();
    return on;
}

static bool dev_supported() {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    static std::atomic<int> st[16];   // 0: unknown, 1: yes (sm_70), 2: no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    int v = st[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaDeviceProp p{};
        bool ok = (cudaGetDeviceProperties(&p, dev) == cudaSuccess) && (p.major == 7 && p.minor == 0);
        v = ok ? 1 : 2;
        st[dev].store(v, std::memory_order_release);
    }
    return v == 1;
#else
    return false;
#endif
}

__device__ __forceinline__ uint4 bsoa_ld_cs_v4(const void* p) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ uint32_t lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return (a & b) | c;
#endif
}

__device__ __forceinline__ void mma_m8n8k4(float d[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) b0; (void) b1;
#endif
}

// Zero-LUT branchless 2^-14 subnormal-exact MXFP4 (E2M1) -> 4x half2 unpacker.
// Exact for all 16 E2M1 codes on sm_70..75 (including +/-0.5 -> 0x0200/0x8200).
__device__ __forceinline__ void mx_unpack_q4_2m14(
    uint32_t q4, uint32_t& lo01, uint32_t& lo23, uint32_t& hi01, uint32_t& hi23) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t t01 = __byte_perm(q4, 0u, 0x4140u);
    const uint32_t t23 = __byte_perm(q4, 0u, 0x4342u);
    lo01 = lop3_ea(t01 << 9, 0x0E000E00u, (t01 << 12) & 0x80008000u);
    lo23 = lop3_ea(t23 << 9, 0x0E000E00u, (t23 << 12) & 0x80008000u);
    hi01 = lop3_ea(t01 << 5, 0x0E000E00u, (t01 << 8)  & 0x80008000u);
    hi23 = lop3_ea(t23 << 5, 0x0E000E00u, (t23 << 8)  & 0x80008000u);
#else
    (void) q4; lo01 = lo23 = hi01 = hi23 = 0u;
#endif
}

__device__ __forceinline__ float mx_scale_2p14(uint32_t e) {
    if (e <= 240u) return __uint_as_float((e + 14u) << 23);
    return __uint_as_float(e << 23) * 16384.0f;
}

__device__ __forceinline__ float swiglu_fast(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = fminf(g, lim);
        u = fminf(fmaxf(u, -lim), lim);
    }
    return __fdividef(g, 1.0f + __expf(-g)) * u;
}

__device__ __forceinline__ uint4 f32x8_to_h2x4(const float* p) {
    const float4 v0 = *reinterpret_cast<const float4*>(p);
    const float4 v1 = *reinterpret_cast<const float4*>(p + 4);
    const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
    const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
    const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
    const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
    uint4 r;
    r.x = *reinterpret_cast<const uint32_t*>(&h0);
    r.y = *reinterpret_cast<const uint32_t*>(&h1);
    r.z = *reinterpret_cast<const uint32_t*>(&h2);
    r.w = *reinterpret_cast<const uint32_t*>(&h3);
    return r;
}

// Skinny M=8 (MT=1) / M=16 (MT=2) HMMA.884 + 2^-14 Zero-LUT LOP3 + Block-Major [nb][N] SoA LDG.128!
// Covers moe_gate_up/moe_down (grp_ptr==nullptr, H16_IO=false) and win_experts (grp_ptr!=nullptr, H16_IO=true).
// Zero Q8 activation quantization, zero epilogue SMEM, zero spills!
template <bool GU, int MT, bool H16_IO>
__global__ void __launch_bounds__(128, MT == 2 ? 2 : 4)
mx_hmma884_bsoa_win_kernel(const MxArgs a) {
    constexpr int kT = 128;
    constexpr int kBM = 8 * MT;
    constexpr int kBN = 128;
    constexpr int kBK = 128;
    constexpr int kLDA = kBK + 8;   // 136 halfs (16B aligned, bank-conflict free)

    __shared__ __align__(16) __half sA[2][kBM][kLDA];
    __shared__ int s_ent[kBM];
    __shared__ int s_xr[kBM];

    const uint8_t* blob;
    int m0_g, m1_g;
    if (!mx_group(a, (int) blockIdx.y, blob, m0_g, m1_g)) return;
    const int n_rows = m1_g - m0_g;
    if (n_rows <= 0) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int q_local = (lane & 3) + ((lane >> 4) * 4);
    const int N_out = GU ? a.n_ff : a.n_embd;
    const int K = GU ? a.n_embd : a.n_ff;
    const int nb = K >> 5;
    const int n_own = (int) blockIdx.x * kBN + warp * 32 + qp * 8 + q_local;
    const int n_clamped = min(n_own, N_out - 1);

    const size_t qs_bytes = (size_t) nb * (size_t) N_out * 16u;
    const uint8_t* sqs_g = blob + a.tr[GU ? 0 : 2];
    const uint8_t* se_g  = sqs_g + qs_bytes;
    const uint8_t* sqs_u = GU ? (blob + a.tr[1]) : nullptr;
    const uint8_t* se_u  = GU ? (sqs_u + qs_bytes) : nullptr;

    const int sc_base = (qp << 2) | (lane & 2);
    const int r0_off = (lane & 1) + ((lane & 16) >> 2);
    const int r1_off = r0_off + 2;
    const int cn0 = (int) blockIdx.x * kBN + warp * 32 + qp * 8 + (lane & 2);

    for (int mo = 0; mo < n_rows; mo += kBM) {
        const int nr = min(kBM, n_rows - mo);
        if (tid < kBM) {
            if (tid < nr) {
                const int e = (a.grp_ptr != nullptr) ? a.grp_ent[m0_g + mo + tid] : (m0_g + mo + tid);
                s_ent[tid] = e;
                s_xr[tid] = GU ? ((a.grp_ptr != nullptr) ? (e >> 3) : 0) : e;
            } else {
                s_ent[tid] = -1;
                s_xr[tid] = -1;
            }
        }
        __syncthreads();

        float acc_g[MT][8];
        float acc_u[GU ? MT : 1][8];
#pragma unroll
        for (int im = 0; im < MT; ++im) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc_g[im][k] = 0.0f;
                if constexpr (GU) acc_u[im][k] = 0.0f;
            }
        }

        auto load_sA = [&](int kb0, int buf) {
            const int k_base = kb0 * 32;
            for (int i = tid; i < kBM * 16; i += kT) {
                const int r = i >> 4, c8 = i & 15;
                const int sr = s_xr[r];
                const int kk = k_base + c8 * 8;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (sr >= 0 && kk < K) {
                    if constexpr (GU) {
                        v = f32x8_to_h2x4(a.x + (size_t) sr * a.x_stride + kk);
                    } else if constexpr (H16_IO) {
                        const __half* hp = reinterpret_cast<const __half*>(a.h) + (size_t) sr * (size_t) a.n_ff + kk;
                        v = __ldg(reinterpret_cast<const uint4*>(hp));
                    } else {
                        v = f32x8_to_h2x4(a.h + (size_t) sr * (size_t) a.n_ff + kk);
                    }
                }
                *reinterpret_cast<uint4*>(&sA[buf][r][c8 * 8]) = v;
            }
        };

        int buf = 0;
        load_sA(0, 0);
        __syncthreads();

        auto run_mat_block = [&](const uint4& q, float sc_own, int cur_buf, int k_off, float acc[MT][8]) {
            float tmp[MT][8];
#pragma unroll
            for (int im = 0; im < MT; ++im)
#pragma unroll
                for (int k = 0; k < 8; ++k) tmp[im][k] = 0.0f;

            uint32_t l0, l1, h0, h1;
            mx_unpack_q4_2m14(q.x, l0, l1, h0, h1);
#pragma unroll
            for (int im = 0; im < MT; ++im) {
                const uint2 a_lo = *reinterpret_cast<const uint2*>(&sA[cur_buf][im * 8 + q_local][k_off + 0]);
                const uint2 a_hi = *reinterpret_cast<const uint2*>(&sA[cur_buf][im * 8 + q_local][k_off + 16]);
                mma_m8n8k4(tmp[im], a_lo.x, a_lo.y, l0, l1);
                mma_m8n8k4(tmp[im], a_hi.x, a_hi.y, h0, h1);
            }
            mx_unpack_q4_2m14(q.y, l0, l1, h0, h1);
#pragma unroll
            for (int im = 0; im < MT; ++im) {
                const uint2 a_lo = *reinterpret_cast<const uint2*>(&sA[cur_buf][im * 8 + q_local][k_off + 4]);
                const uint2 a_hi = *reinterpret_cast<const uint2*>(&sA[cur_buf][im * 8 + q_local][k_off + 20]);
                mma_m8n8k4(tmp[im], a_lo.x, a_lo.y, l0, l1);
                mma_m8n8k4(tmp[im], a_hi.x, a_hi.y, h0, h1);
            }
            mx_unpack_q4_2m14(q.z, l0, l1, h0, h1);
#pragma unroll
            for (int im = 0; im < MT; ++im) {
                const uint2 a_lo = *reinterpret_cast<const uint2*>(&sA[cur_buf][im * 8 + q_local][k_off + 8]);
                const uint2 a_hi = *reinterpret_cast<const uint2*>(&sA[cur_buf][im * 8 + q_local][k_off + 24]);
                mma_m8n8k4(tmp[im], a_lo.x, a_lo.y, l0, l1);
                mma_m8n8k4(tmp[im], a_hi.x, a_hi.y, h0, h1);
            }
            mx_unpack_q4_2m14(q.w, l0, l1, h0, h1);
#pragma unroll
            for (int im = 0; im < MT; ++im) {
                const uint2 a_lo = *reinterpret_cast<const uint2*>(&sA[cur_buf][im * 8 + q_local][k_off + 12]);
                const uint2 a_hi = *reinterpret_cast<const uint2*>(&sA[cur_buf][im * 8 + q_local][k_off + 28]);
                mma_m8n8k4(tmp[im], a_lo.x, a_lo.y, l0, l1);
                mma_m8n8k4(tmp[im], a_hi.x, a_hi.y, h0, h1);
            }

            const float s0 = __shfl_sync(0xffffffffu, sc_own, sc_base);
            const float s1 = __shfl_sync(0xffffffffu, sc_own, sc_base | 1);
            const float s4 = __shfl_sync(0xffffffffu, sc_own, sc_base | 16);
            const float s5 = __shfl_sync(0xffffffffu, sc_own, sc_base | 17);
#pragma unroll
            for (int im = 0; im < MT; ++im) {
                acc[im][0] = fmaf(s0, tmp[im][0], acc[im][0]);
                acc[im][1] = fmaf(s1, tmp[im][1], acc[im][1]);
                acc[im][2] = fmaf(s0, tmp[im][2], acc[im][2]);
                acc[im][3] = fmaf(s1, tmp[im][3], acc[im][3]);
                acc[im][4] = fmaf(s4, tmp[im][4], acc[im][4]);
                acc[im][5] = fmaf(s5, tmp[im][5], acc[im][5]);
                acc[im][6] = fmaf(s4, tmp[im][6], acc[im][6]);
                acc[im][7] = fmaf(s5, tmp[im][7], acc[im][7]);
            }
        };

#pragma unroll 1
        for (int kb0 = 0; kb0 < nb; kb0 += 4) {
            const int subs = min(4, nb - kb0);
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                if (sub >= subs) break;
                const int kb = kb0 + sub;
                const size_t blk_i = (size_t) kb * (size_t) N_out + (size_t) n_clamped;
                const uint4 qg = bsoa_ld_cs_v4(sqs_g + blk_i * 16u);
                const float scg = mx_scale_2p14((uint32_t) __ldg(se_g + blk_i));
                run_mat_block(qg, scg, buf, sub * 32, acc_g);
                if constexpr (GU) {
                    const uint4 qu = bsoa_ld_cs_v4(sqs_u + blk_i * 16u);
                    const float scu = mx_scale_2p14((uint32_t) __ldg(se_u + blk_i));
                    run_mat_block(qu, scu, buf, sub * 32, acc_u);
                }
            }
            if (kb0 + 4 < nb) {
                buf ^= 1;
                load_sA(kb0 + 4, buf);
                __syncthreads();
            }
        }

        const float lim = a.limit;
#pragma unroll
        for (int im = 0; im < MT; ++im) {
            const int rm0 = im * 8 + r0_off;
            const int rm1 = im * 8 + r1_off;
            if constexpr (GU) {
                if (rm0 < nr && cn0 + 5 < N_out) {
                    const int e0 = s_ent[rm0];
                    const float v0 = swiglu_fast(acc_g[im][0], acc_u[im][0], lim);
                    const float v1 = swiglu_fast(acc_g[im][1], acc_u[im][1], lim);
                    const float v4 = swiglu_fast(acc_g[im][4], acc_u[im][4], lim);
                    const float v5 = swiglu_fast(acc_g[im][5], acc_u[im][5], lim);
                    if constexpr (H16_IO) {
                        __half* dst = reinterpret_cast<__half*>(a.h) + (size_t) e0 * (size_t) a.n_ff + cn0;
                        *reinterpret_cast<__half2*>(dst + 0) = __floats2half2_rn(v0, v1);
                        *reinterpret_cast<__half2*>(dst + 4) = __floats2half2_rn(v4, v5);
                    } else {
                        float* dst = a.h + (size_t) e0 * (size_t) a.n_ff + cn0;
                        *reinterpret_cast<float2*>(dst + 0) = make_float2(v0, v1);
                        *reinterpret_cast<float2*>(dst + 4) = make_float2(v4, v5);
                    }
                }
                if (rm1 < nr && cn0 + 5 < N_out) {
                    const int e1 = s_ent[rm1];
                    const float v2 = swiglu_fast(acc_g[im][2], acc_u[im][2], lim);
                    const float v3 = swiglu_fast(acc_g[im][3], acc_u[im][3], lim);
                    const float v6 = swiglu_fast(acc_g[im][6], acc_u[im][6], lim);
                    const float v7 = swiglu_fast(acc_g[im][7], acc_u[im][7], lim);
                    if constexpr (H16_IO) {
                        __half* dst = reinterpret_cast<__half*>(a.h) + (size_t) e1 * (size_t) a.n_ff + cn0;
                        *reinterpret_cast<__half2*>(dst + 0) = __floats2half2_rn(v2, v3);
                        *reinterpret_cast<__half2*>(dst + 4) = __floats2half2_rn(v6, v7);
                    } else {
                        float* dst = a.h + (size_t) e1 * (size_t) a.n_ff + cn0;
                        *reinterpret_cast<float2*>(dst + 0) = make_float2(v2, v3);
                        *reinterpret_cast<float2*>(dst + 4) = make_float2(v6, v7);
                    }
                }
            } else {
                if (rm0 < nr && cn0 + 5 < N_out) {
                    const int e0 = s_ent[rm0];
                    float* dst = a.part + (size_t) e0 * (size_t) a.n_embd + cn0;
                    *reinterpret_cast<float2*>(dst + 0) = make_float2(acc_g[im][0], acc_g[im][1]);
                    *reinterpret_cast<float2*>(dst + 4) = make_float2(acc_g[im][4], acc_g[im][5]);
                }
                if (rm1 < nr && cn0 + 5 < N_out) {
                    const int e1 = s_ent[rm1];
                    float* dst = a.part + (size_t) e1 * (size_t) a.n_embd + cn0;
                    *reinterpret_cast<float2*>(dst + 0) = make_float2(acc_g[im][2], acc_g[im][3]);
                    *reinterpret_cast<float2*>(dst + 4) = make_float2(acc_g[im][6], acc_g[im][7]);
                }
            }
        }
        __syncthreads();
    }
}


// Thin-decode Block-Major [nb][N] SoA Split-K GEMV (kBN=32, 4 warps = 128 threads, ZERO __syncthreads() in K-loop!)
// 100% coalesced LDG.E.EF.128 weights (512B/warp) + uniform broadcast float4 sX + branchless 2^-14 E2M1 -> FP32 FMA.
// Handles moe_gate_up/moe_down (MAX_M=1, H16_IO=false) and win_experts thin/medium decode (MAX_M=4, H16_IO=true).
template <bool GU, bool H16_IO, int MAX_M>
__global__ void __launch_bounds__((GU && MAX_M == 1) ? 256 : 128, MAX_M == 1 ? 4 : 4)
mx_bsoa_gemv_win_kernel(const MxArgs a) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    constexpr int kW = (GU && MAX_M == 1) ? 8 : 4;
    const uint8_t* blob;
    int m0_g, m1_g;
    if (!mx_group(a, (int) blockIdx.y, blob, m0_g, m1_g)) return;
    const int n_rows = m1_g - m0_g;
    if (n_rows <= 0) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int N_out = GU ? a.n_ff : a.n_embd;
    const int K = GU ? a.n_embd : a.n_ff;
    const int nb = K >> 5;
    const int n_own = (int) blockIdx.x * 32 + lane;
    const int n_clamped = min(n_own, N_out - 1);

    const size_t qs_bytes = (size_t) nb * (size_t) N_out * 16u;
    const uint8_t* sqs_g = blob + a.tr[GU ? 0 : 2];
    const uint8_t* se_g  = sqs_g + qs_bytes;
    const uint8_t* sqs_u = GU ? (blob + a.tr[1]) : nullptr;
    const uint8_t* se_u  = GU ? (sqs_u + qs_bytes) : nullptr;

    __shared__ union {
        float sx[kW][MAX_M][32];
        float red[kW][GU ? 2 : 1][MAX_M][32];
    } sm;
    __shared__ int s_ent[MAX_M];
    __shared__ int s_xr[MAX_M];

    auto dot_mx32_multi = [&](const uint4& q, float sc, int nr, float acc[MAX_M]) {
        uint32_t l0, l1, h0, h1;
        float s[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) s[m] = 0.0f;
        auto step8 = [&](uint32_t qw, int o_lo, int o_hi) {
            mx_unpack_q4_2m14(qw, l0, l1, h0, h1);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&l0));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&l1));
            const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < nr) {
                    const float4 xl = *reinterpret_cast<const float4*>(&sm.sx[warp][m][o_lo]);
                    const float4 xh = *reinterpret_cast<const float4*>(&sm.sx[warp][m][o_hi]);
                    s[m] = fmaf(f0.x, xl.x, s[m]); s[m] = fmaf(f0.y, xl.y, s[m]);
                    s[m] = fmaf(f1.x, xl.z, s[m]); s[m] = fmaf(f1.y, xl.w, s[m]);
                    s[m] = fmaf(g0.x, xh.x, s[m]); s[m] = fmaf(g0.y, xh.y, s[m]);
                    s[m] = fmaf(g1.x, xh.z, s[m]); s[m] = fmaf(g1.y, xh.w, s[m]);
                }
            }
        };
        step8(q.x,  0, 16);
        step8(q.y,  4, 20);
        step8(q.z,  8, 24);
        step8(q.w, 12, 28);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < nr) acc[m] = fmaf(sc, s[m], acc[m]);
        }
    };

    for (int mo = 0; mo < n_rows; mo += MAX_M) {
        const int nr = min(MAX_M, n_rows - mo);
        if (tid < MAX_M) {
            if (tid < nr) {
                const int e = (a.grp_ptr != nullptr) ? a.grp_ent[m0_g + mo + tid] : (m0_g + mo + tid);
                s_ent[tid] = e;
                s_xr[tid] = GU ? ((a.grp_ptr != nullptr) ? (e >> 3) : 0) : e;
            } else {
                s_ent[tid] = -1;
                s_xr[tid] = -1;
            }
        }
        __syncthreads();

        float acc_g[MAX_M];
        float acc_u[GU ? MAX_M : 1];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            acc_g[m] = 0.0f;
            if constexpr (GU) acc_u[m] = 0.0f;
        }

        const __half* h16_in = reinterpret_cast<const __half*>(a.h);
#pragma unroll 1
        for (int kb = warp; kb < nb; kb += kW) {
            const int kk = kb * 32 + lane;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < nr) {
                    const int xr = s_xr[m];
                    float xv;
                    if constexpr (GU) {
                        xv = __ldg(a.x + (size_t) xr * a.x_stride + kk);
                    } else if constexpr (H16_IO) {
                        xv = __half2float(__ldg(h16_in + (size_t) xr * (size_t) a.n_ff + kk));
                    } else {
                        xv = __ldg(a.h + (size_t) xr * (size_t) a.n_ff + kk);
                    }
                    sm.sx[warp][m][lane] = xv;
                }
            }
            __syncwarp();

            const size_t blk_i = (size_t) kb * (size_t) N_out + (size_t) n_clamped;
            const uint4 qg = bsoa_ld_cs_v4(sqs_g + blk_i * 16u);
            const float scg = mx_scale_2p14((uint32_t) __ldg(se_g + blk_i));
            dot_mx32_multi(qg, scg, nr, acc_g);
            if constexpr (GU) {
                const uint4 qu = bsoa_ld_cs_v4(sqs_u + blk_i * 16u);
                const float scu = mx_scale_2p14((uint32_t) __ldg(se_u + blk_i));
                dot_mx32_multi(qu, scu, nr, acc_u);
            }
            __syncwarp();
        }

        __syncthreads();
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < nr) {
                sm.red[warp][0][m][lane] = acc_g[m];
                if constexpr (GU) sm.red[warp][1][m][lane] = acc_u[m];
            }
        }
        __syncthreads();

        if (warp == 0 && n_own < N_out) {
            const float lim = a.limit;
            __half* h16_out = reinterpret_cast<__half*>(a.h);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m >= nr) break;
                const int ent = s_ent[m];
                float gv = 0.0f;
#pragma unroll
                for (int w = 0; w < kW; ++w) gv += sm.red[w][0][m][lane];
                if constexpr (GU) {
                    float uv = 0.0f;
#pragma unroll
                    for (int w = 0; w < kW; ++w) uv += sm.red[w][1][m][lane];
                    const float outv = swiglu_fast(gv, uv, lim);
                    if constexpr (H16_IO)
                        h16_out[(size_t) ent * (size_t) a.n_ff + n_own] = __float2half_rn(outv);
                    else
                        a.h[(size_t) ent * (size_t) a.n_ff + n_own] = outv;
                } else {
                    a.part[(size_t) ent * (size_t) a.n_embd + n_own] = gv;
                }
            }
        }
        if (mo + MAX_M < n_rows) __syncthreads();
    }
#else
    (void) a;
#endif
}

// Prefill expert-set variant (SetK) for MXFP4 Block-Major SoA (handles all FF%32==0, incl. 1152/1216/2304!).
template <bool GU, int MT>
__global__ void __launch_bounds__(128, MT == 2 ? 2 : 4)
mx_hmma884_bsoa_set_kernel(const SetK k, const uint16_t* __restrict__ xf16, int skip_ge) {
    constexpr int kT = 128;
    constexpr int kBM = 8 * MT;
    constexpr int kBN = 128;
    constexpr int kBK = 128;
    constexpr int kLDA = kBK + 8;

    __shared__ __align__(16) __half sA[2][kBM][kLDA];
    __shared__ int s_sr[kBM];

    const int e = (int) blockIdx.z;
    const int lo = k.bounds[e] - k.row0, hi = k.bounds[e + 1] - k.row0;
    const int n_rows = hi - lo;
    if (n_rows <= k.skip_le || (skip_ge > 0 && n_rows >= skip_ge)) return;
    const int mo = (int) blockIdx.x * kBM;
    if (mo >= n_rows) return;
    const int nr = min(kBM, n_rows - mo);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int q_local = (lane & 3) + ((lane >> 4) * 4);
    const int N_out = GU ? k.n_ff : k.n_embd;
    const int K = GU ? k.n_embd : k.n_ff;
    const int nb = K >> 5;
    const int n_own = (int) blockIdx.y * kBN + warp * 32 + qp * 8 + q_local;
    const int n_clamped = min(n_own, N_out - 1);

    if (tid < kBM) {
        if (tid < nr) s_sr[tid] = GU ? k.idx[lo + mo + tid] : (lo + mo + tid);
        else s_sr[tid] = -1;
    }
    __syncthreads();

    const uint8_t* blob = k.wbase + (size_t) e * k.stride;
    const size_t qs_bytes = (size_t) nb * (size_t) N_out * 16u;
    const uint8_t* sqs_g = blob + k.tr[GU ? 0 : 2];
    const uint8_t* se_g  = sqs_g + qs_bytes;
    const uint8_t* sqs_u = GU ? (blob + k.tr[1]) : nullptr;
    const uint8_t* se_u  = GU ? (sqs_u + qs_bytes) : nullptr;

    float acc_g[MT][8];
    float acc_u[GU ? MT : 1][8];
#pragma unroll
    for (int im = 0; im < MT; ++im)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc_g[im][j] = 0.0f;
            if constexpr (GU) acc_u[im][j] = 0.0f;
        }

    auto load_sA = [&](int kb0, int buf) {
        const int k_base = kb0 * 32;
        for (int i = tid; i < kBM * 16; i += kT) {
            const int r = i >> 4, c8 = i & 15;
            const int sr = s_sr[r];
            const int kk = k_base + c8 * 8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (sr >= 0 && kk < K) {
                if constexpr (GU) {
                    if (xf16 != nullptr)
                        v = __ldg(reinterpret_cast<const uint4*>(xf16 + (size_t) sr * (size_t) k.ldx + kk));
                    else
                        v = f32x8_to_h2x4(k.xf + (size_t) sr * (size_t) k.ldx + kk);
                } else {
                    v = __ldg(reinterpret_cast<const uint4*>(k.xh + (size_t) sr * (size_t) k.ldx + kk));
                }
            }
            *reinterpret_cast<uint4*>(&sA[buf][r][c8 * 8]) = v;
        }
    };

    const int sc_base = (qp << 2) | (lane & 2);
    const int r0_off = (lane & 1) + ((lane & 16) >> 2);
    const int r1_off = r0_off + 2;
    const int cn0 = (int) blockIdx.y * kBN + warp * 32 + qp * 8 + (lane & 2);

    int buf = 0;
    load_sA(0, 0);
    __syncthreads();

    auto run_mat_block = [&](const uint4& q, float sc_own, int cur_buf, int k_off, float acc[MT][8]) {
        float tmp[MT][8];
#pragma unroll
        for (int im = 0; im < MT; ++im)
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[im][j] = 0.0f;

        uint32_t l0, l1, h0, h1;
        mx_unpack_q4_2m14(q.x, l0, l1, h0, h1);
#pragma unroll
        for (int im = 0; im < MT; ++im) {
            const uint2 a_lo = *reinterpret_cast<const uint2*>(&sA[cur_buf][im * 8 + q_local][k_off + 0]);
            const uint2 a_hi = *reinterpret_cast<const uint2*>(&sA[cur_buf][im * 8 + q_local][k_off + 16]);
            mma_m8n8k4(tmp[im], a_lo.x, a_lo.y, l0, l1);
            mma_m8n8k4(tmp[im], a_hi.x, a_hi.y, h0, h1);
        }
        mx_unpack_q4_2m14(q.y, l0, l1, h0, h1);
#pragma unroll
        for (int im = 0; im < MT; ++im) {
            const uint2 a_lo = *reinterpret_cast<const uint2*>(&sA[cur_buf][im * 8 + q_local][k_off + 4]);
            const uint2 a_hi = *reinterpret_cast<const uint2*>(&sA[cur_buf][im * 8 + q_local][k_off + 20]);
            mma_m8n8k4(tmp[im], a_lo.x, a_lo.y, l0, l1);
            mma_m8n8k4(tmp[im], a_hi.x, a_hi.y, h0, h1);
        }
        mx_unpack_q4_2m14(q.z, l0, l1, h0, h1);
#pragma unroll
        for (int im = 0; im < MT; ++im) {
            const uint2 a_lo = *reinterpret_cast<const uint2*>(&sA[cur_buf][im * 8 + q_local][k_off + 8]);
            const uint2 a_hi = *reinterpret_cast<const uint2*>(&sA[cur_buf][im * 8 + q_local][k_off + 24]);
            mma_m8n8k4(tmp[im], a_lo.x, a_lo.y, l0, l1);
            mma_m8n8k4(tmp[im], a_hi.x, a_hi.y, h0, h1);
        }
        mx_unpack_q4_2m14(q.w, l0, l1, h0, h1);
#pragma unroll
        for (int im = 0; im < MT; ++im) {
            const uint2 a_lo = *reinterpret_cast<const uint2*>(&sA[cur_buf][im * 8 + q_local][k_off + 12]);
            const uint2 a_hi = *reinterpret_cast<const uint2*>(&sA[cur_buf][im * 8 + q_local][k_off + 28]);
            mma_m8n8k4(tmp[im], a_lo.x, a_lo.y, l0, l1);
            mma_m8n8k4(tmp[im], a_hi.x, a_hi.y, h0, h1);
        }

        const float s0 = __shfl_sync(0xffffffffu, sc_own, sc_base);
        const float s1 = __shfl_sync(0xffffffffu, sc_own, sc_base | 1);
        const float s4 = __shfl_sync(0xffffffffu, sc_own, sc_base | 16);
        const float s5 = __shfl_sync(0xffffffffu, sc_own, sc_base | 17);
#pragma unroll
        for (int im = 0; im < MT; ++im) {
            acc[im][0] = fmaf(s0, tmp[im][0], acc[im][0]);
            acc[im][1] = fmaf(s1, tmp[im][1], acc[im][1]);
            acc[im][2] = fmaf(s0, tmp[im][2], acc[im][2]);
            acc[im][3] = fmaf(s1, tmp[im][3], acc[im][3]);
            acc[im][4] = fmaf(s4, tmp[im][4], acc[im][4]);
            acc[im][5] = fmaf(s5, tmp[im][5], acc[im][5]);
            acc[im][6] = fmaf(s4, tmp[im][6], acc[im][6]);
            acc[im][7] = fmaf(s5, tmp[im][7], acc[im][7]);
        }
    };

#pragma unroll 1
    for (int kb0 = 0; kb0 < nb; kb0 += 4) {
        const int subs = min(4, nb - kb0);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            if (sub >= subs) break;
            const int kb = kb0 + sub;
            const size_t blk_i = (size_t) kb * (size_t) N_out + (size_t) n_clamped;
            const uint4 qg = bsoa_ld_cs_v4(sqs_g + blk_i * 16u);
            const float scg = mx_scale_2p14((uint32_t) __ldg(se_g + blk_i));
            run_mat_block(qg, scg, buf, sub * 32, acc_g);
            if constexpr (GU) {
                const uint4 qu = bsoa_ld_cs_v4(sqs_u + blk_i * 16u);
                const float scu = mx_scale_2p14((uint32_t) __ldg(se_u + blk_i));
                run_mat_block(qu, scu, buf, sub * 32, acc_u);
            }
        }
        if (kb0 + 4 < nb) {
            buf ^= 1;
            load_sA(kb0 + 4, buf);
            __syncthreads();
        }
    }

    const float lim = k.limit;
#pragma unroll
    for (int im = 0; im < MT; ++im) {
        const int rm0 = im * 8 + r0_off;
        const int rm1 = im * 8 + r1_off;
        if constexpr (GU) {
            if (rm0 < nr && cn0 + 5 < N_out) {
                __half* dst = k.h + (size_t) (lo + mo + rm0) * (size_t) k.ldo + cn0;
                *reinterpret_cast<__half2*>(dst + 0) = __floats2half2_rn(swiglu_fast(acc_g[im][0], acc_u[im][0], lim),
                                                                         swiglu_fast(acc_g[im][1], acc_u[im][1], lim));
                *reinterpret_cast<__half2*>(dst + 4) = __floats2half2_rn(swiglu_fast(acc_g[im][4], acc_u[im][4], lim),
                                                                         swiglu_fast(acc_g[im][5], acc_u[im][5], lim));
            }
            if (rm1 < nr && cn0 + 5 < N_out) {
                __half* dst = k.h + (size_t) (lo + mo + rm1) * (size_t) k.ldo + cn0;
                *reinterpret_cast<__half2*>(dst + 0) = __floats2half2_rn(swiglu_fast(acc_g[im][2], acc_u[im][2], lim),
                                                                         swiglu_fast(acc_g[im][3], acc_u[im][3], lim));
                *reinterpret_cast<__half2*>(dst + 4) = __floats2half2_rn(swiglu_fast(acc_g[im][6], acc_u[im][6], lim),
                                                                         swiglu_fast(acc_g[im][7], acc_u[im][7], lim));
            }
        } else {
            if (rm0 < nr && cn0 + 5 < N_out) {
                float* dst = k.y + (size_t) (lo + mo + rm0) * (size_t) k.ldo + cn0;
                *reinterpret_cast<float2*>(dst + 0) = make_float2(acc_g[im][0], acc_g[im][1]);
                *reinterpret_cast<float2*>(dst + 4) = make_float2(acc_g[im][4], acc_g[im][5]);
            }
            if (rm1 < nr && cn0 + 5 < N_out) {
                float* dst = k.y + (size_t) (lo + mo + rm1) * (size_t) k.ldo + cn0;
                *reinterpret_cast<float2*>(dst + 0) = make_float2(acc_g[im][2], acc_g[im][3]);
                *reinterpret_cast<float2*>(dst + 4) = make_float2(acc_g[im][6], acc_g[im][7]);
            }
        }
    }
}

// Device repack kernels (0 spills, stream-ordered on copy stream cs)
__global__ void __launch_bounds__(256)
repack_mx_bsoa_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int nb) {
    const size_t total = (size_t) N * (size_t) nb;
    const size_t qs_bytes = total * 16u;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const size_t kb = idx / (size_t) N;
        const size_t nr = idx - kb * (size_t) N;
        const uint8_t* p = src + (nr * (size_t) nb + kb) * 17u;
        dst[qs_bytes + idx] = p[0];
        uint4 v;
        uint8_t* b = reinterpret_cast<uint8_t*>(&v);
#pragma unroll
        for (int i = 0; i < 16; ++i) b[i] = p[1 + i];
        *reinterpret_cast<uint4*>(dst + idx * 16u) = v;
    }
}

__global__ void __launch_bounds__(256)
repack_iq1s_bsoa_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int nb) {
    const size_t total = (size_t) N * (size_t) nb;
    uint8_t*  dst_qs = dst;
    uint8_t*  dst_qh = dst + total * 32u;
    uint16_t* dst_d  = reinterpret_cast<uint16_t*>(dst + total * 48u);
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const size_t ibs = idx / (size_t) N;
        const size_t nr  = idx - ibs * (size_t) N;
        const uint8_t* p = src + (nr * (size_t) nb + ibs) * 50u;
        dst_d[idx] = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
        uint4 q0, q1, qh;
        uint8_t* b0 = reinterpret_cast<uint8_t*>(&q0);
        uint8_t* b1 = reinterpret_cast<uint8_t*>(&q1);
        uint8_t* bh = reinterpret_cast<uint8_t*>(&qh);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            b0[i] = p[2 + i];
            b1[i] = p[18 + i];
            bh[i] = p[34 + i];
        }
        *reinterpret_cast<uint4*>(dst_qs + ((ibs * 2u + 0u) * (size_t) N + nr) * 16u) = q0;
        *reinterpret_cast<uint4*>(dst_qs + ((ibs * 2u + 1u) * (size_t) N + nr) * 16u) = q1;
        *reinterpret_cast<uint4*>(dst_qh + idx * 16u) = qh;
    }
}

__global__ void __launch_bounds__(256)
repack_iq2xxs_bsoa_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int nb) {
    const size_t total = (size_t) N * (size_t) nb;
    uint8_t*  dst_qs = dst;
    uint16_t* dst_d  = reinterpret_cast<uint16_t*>(dst + total * 64u);
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const size_t ibs = idx / (size_t) N;
        const size_t nr  = idx - ibs * (size_t) N;
        const uint8_t* p = src + (nr * (size_t) nb + ibs) * 66u;
        dst_d[idx] = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            uint4 q;
            uint8_t* b = reinterpret_cast<uint8_t*>(&q);
#pragma unroll
            for (int i = 0; i < 16; ++i) b[i] = p[2 + ch * 16 + i];
            *reinterpret_cast<uint4*>(dst_qs + ((ibs * 4u + (size_t) ch) * (size_t) N + nr) * 16u) = q;
        }
    }
}

__global__ void __launch_bounds__(256)
repack_iq1m_bsoa_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int nb) {
    const size_t total = (size_t) N * (size_t) nb;
    uint8_t* dst_qs = dst;
    uint8_t* dst_qh = dst + total * 32u;
    uint8_t* dst_sc = dst + total * 48u;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const size_t ibs = idx / (size_t) N;
        const size_t nr  = idx - ibs * (size_t) N;
        const uint8_t* p = src + (nr * (size_t) nb + ibs) * 56u;
        uint4 q0, q1, qh;
        uint2 sc;
        uint8_t* b0 = reinterpret_cast<uint8_t*>(&q0);
        uint8_t* b1 = reinterpret_cast<uint8_t*>(&q1);
        uint8_t* bh = reinterpret_cast<uint8_t*>(&qh);
        uint8_t* bs = reinterpret_cast<uint8_t*>(&sc);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            b0[i] = p[i];
            b1[i] = p[16 + i];
            bh[i] = p[32 + i];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) bs[i] = p[48 + i];
        *reinterpret_cast<uint4*>(dst_qs + ((ibs * 2u + 0u) * (size_t) N + nr) * 16u) = q0;
        *reinterpret_cast<uint4*>(dst_qs + ((ibs * 2u + 1u) * (size_t) N + nr) * 16u) = q1;
        *reinterpret_cast<uint4*>(dst_qh + idx * 16u) = qh;
        *reinterpret_cast<uint2*>(dst_sc + idx * 8u)  = sc;
    }
}

__global__ void __launch_bounds__(256)
repack_iq2s_bsoa_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int nb) {
    const size_t total = (size_t) N * (size_t) nb;
    uint8_t*  dst_qs   = dst;
    uint8_t*  dst_qhsc = dst + total * 64u;
    uint16_t* dst_d    = reinterpret_cast<uint16_t*>(dst + total * 80u);
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const size_t ibs = idx / (size_t) N;
        const size_t nr  = idx - ibs * (size_t) N;
        const uint8_t* p = src + (nr * (size_t) nb + ibs) * 82u;
        dst_d[idx] = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            uint4 q;
            uint8_t* b = reinterpret_cast<uint8_t*>(&q);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                b[i]      = p[2  + ch * 8 + i];
                b[4 + i]  = p[34 + ch * 8 + i];
                b[8 + i]  = p[2  + ch * 8 + 4 + i];
                b[12 + i] = p[34 + ch * 8 + 4 + i];
            }
            *reinterpret_cast<uint4*>(dst_qs + ((ibs * 4u + (size_t) ch) * (size_t) N + nr) * 16u) = q;
        }
        uint4 hs;
        uint8_t* h = reinterpret_cast<uint8_t*>(&hs);
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            h[ch * 4 + 0] = p[66 + ch * 2 + 0];
            h[ch * 4 + 1] = p[74 + ch * 2 + 0];
            h[ch * 4 + 2] = p[66 + ch * 2 + 1];
            h[ch * 4 + 3] = p[74 + ch * 2 + 1];
        }
        *reinterpret_cast<uint4*>(dst_qhsc + idx * 16u) = hs;
    }
}

struct RepackBuf {
    uint8_t* ptr = nullptr;
    size_t cap = 0;
};
static std::mutex g_rpk_mu;
static std::map<std::pair<int, cudaStream_t>, RepackBuf> g_rpk_buf;

static uint8_t* get_repack_tmp(cudaStream_t cs, size_t need) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_rpk_mu);
    RepackBuf& rb = g_rpk_buf[{dev, cs}];
    if (rb.cap >= need) return rb.ptr;
    if (rb.ptr != nullptr) {
        (void) cudaStreamSynchronize(cs);
        cudaFree(rb.ptr);
        rb.ptr = nullptr;
        rb.cap = 0;
    }
    if (cudaMalloc(&rb.ptr, need) != cudaSuccess) {
        (void) cudaGetLastError();
        rb.ptr = nullptr;
        rb.cap = 0;
        return nullptr;
    }
    rb.cap = need;
    return rb.ptr;
}

}  // namespace bsoa_mx

MxArgs mx_args(const x3::ExpertLayout& lay, int n_embd, int n_ff, float limit) {
    MxArgs m{};
    for (int r = 0; r < 3; ++r) m.tr[r] = lay.trellis[r];
    m.n_embd = n_embd;
    m.n_ff = n_ff;
    m.limit = limit;
    return m;
}
}  // namespace

bool bsoa_enabled() {
    return bsoa_mx::env_enabled() && bsoa_mx::dev_supported();
}

int bsoa_eligible_mask(const x3::ExpertLayout& l, int n_embd, int n_ff, size_t blob_bytes) {
    if (!bsoa_enabled() || l.fmt != kFmtMXFP4 || (blob_bytes & 15u) != 0u || n_embd <= 0 || n_ff <= 0) return 0;
    if (mx_experts(l)) {
        if ((n_embd % 32) != 0 || (n_ff % 32) != 0) return 0;
        if ((l.trellis[0] & 15u) != 0u || (l.trellis[1] & 15u) != 0u || (l.trellis[2] & 15u) != 0u) return 0;
        if ((mx_bytes(n_ff, n_embd) & 15u) != 0u || (mx_bytes(n_embd, n_ff) & 15u) != 0u) return 0;
        return 7;
    }
    int mask = 0;
    const int t0 = expert_type(l, 0), t1 = expert_type(l, 1), t2 = expert_type(l, 2);
    const bool iq2s_iq1m_on = bsoa_s22::iq2s_iq1m_enabled();
    auto iq_ok = [iq2s_iq1m_on](int ty, int n, int k, size_t off) -> bool {
        return bsoa_s22::iq_role_eligible(ty, n, k, off, iq2s_iq1m_on);
    };
    if (t0 == t1 && iq_ok(t0, n_ff, n_embd, l.trellis[0]) && iq_ok(t1, n_ff, n_embd, l.trellis[1]))
        mask |= 3;
    if (iq_ok(t2, n_embd, n_ff, l.trellis[2]))
        mask |= 4;
    return mask;
}

bool repack_soa_mxfp4_host(const uint8_t* src_aos, uint8_t* dst_soa, int n, int k) {
    if (src_aos == nullptr || dst_soa == nullptr || n <= 0 || k <= 0 || (k % kMxBlock) != 0) return false;
    const int nb = k / kMxBlock;
    const size_t total = (size_t) n * (size_t) nb;
    std::vector<uint8_t> tmp;
    if (src_aos == dst_soa) {
        tmp.assign(src_aos, src_aos + total * (size_t) kMxBytes);
        src_aos = tmp.data();
    }
    uint8_t* dst_qs = dst_soa;
    uint8_t* dst_e  = dst_soa + total * 16u;
    for (int nr = 0; nr < n; ++nr) {
        const uint8_t* row = src_aos + (size_t) nr * (size_t) nb * 17u;
        for (int kb = 0; kb < nb; ++kb) {
            const uint8_t* p = row + (size_t) kb * 17u;
            const size_t idx = (size_t) kb * (size_t) n + (size_t) nr;
            dst_e[idx] = p[0];
            std::memcpy(dst_qs + idx * 16u, p + 1, 16);
        }
    }
    return true;
}

bool repack_soa_iq_host(int type, const uint8_t* src_aos, uint8_t* dst_soa, int n, int k) {
    if (src_aos == nullptr || dst_soa == nullptr || n <= 0 || k <= 0 || (k % 256) != 0) return false;
    if (type == iq::kIQ1_M) return bsoa_s22::repack_iq1m_bsoa_host(src_aos, dst_soa, n, k);
    if (type == iq::kIQ2_S) return bsoa_s22::repack_iq2s_bsoa_host(src_aos, dst_soa, n, k);
    if (type != iq::kIQ1_S && type != iq::kIQ2_XXS) return false;
    const int nb = k / 256;
    const size_t total = (size_t) n * (size_t) nb;
    const size_t bsz = (type == iq::kIQ1_S) ? 50u : 66u;
    std::vector<uint8_t> tmp;
    if (src_aos == dst_soa) {
        tmp.assign(src_aos, src_aos + total * bsz);
        src_aos = tmp.data();
    }
    if (type == iq::kIQ1_S) {
        uint8_t* dst_qs = dst_soa;
        uint8_t* dst_qh = dst_soa + total * 32u;
        uint8_t* dst_d  = dst_soa + total * 48u;
        for (int nr = 0; nr < n; ++nr) {
            const uint8_t* row = src_aos + (size_t) nr * (size_t) nb * 50u;
            for (int ibs = 0; ibs < nb; ++ibs) {
                const uint8_t* p = row + (size_t) ibs * 50u;
                const size_t idx = (size_t) ibs * (size_t) n + (size_t) nr;
                std::memcpy(dst_d  + idx * 2u, p, 2);
                std::memcpy(dst_qs + ((size_t) (ibs * 2 + 0) * (size_t) n + (size_t) nr) * 16u, p + 2, 16);
                std::memcpy(dst_qs + ((size_t) (ibs * 2 + 1) * (size_t) n + (size_t) nr) * 16u, p + 18, 16);
                std::memcpy(dst_qh + idx * 16u, p + 34, 16);
            }
        }
        return true;
    }
    uint8_t* dst_qs = dst_soa;
    uint8_t* dst_d  = dst_soa + total * 64u;
    for (int nr = 0; nr < n; ++nr) {
        const uint8_t* row = src_aos + (size_t) nr * (size_t) nb * 66u;
        for (int ibs = 0; ibs < nb; ++ibs) {
            const uint8_t* p = row + (size_t) ibs * 66u;
            const size_t idx = (size_t) ibs * (size_t) n + (size_t) nr;
            std::memcpy(dst_d + idx * 2u, p, 2);
            for (int ch = 0; ch < 4; ++ch)
                std::memcpy(dst_qs + ((size_t) (ibs * 4 + ch) * (size_t) n + (size_t) nr) * 16u, p + 2 + ch * 16, 16);
        }
    }
    return true;
}

bool repack_expert_soa_host(const x3::ExpertLayout& l, int n_embd, int n_ff,
                            const uint8_t* src_blob, uint8_t* dst_blob) {
    if (src_blob == nullptr || dst_blob == nullptr || l.fmt != kFmtMXFP4) return false;
    for (int r = 0; r < 3; ++r) {
        const int n = (r < 2) ? n_ff : n_embd;
        const int k = (r < 2) ? n_embd : n_ff;
        const int ty = expert_type(l, r);
        const size_t rb = type_row_bytes(ty, k);
        if (rb == 0) return false;
        const size_t bytes = (size_t) n * rb;
        const uint8_t* sp = src_blob + l.trellis[r];
        uint8_t* dp = dst_blob + l.trellis[r];
        if (is_bsoa_role(l, r)) {
            const bool ok = (ty == kTypeMXFP4) ? repack_soa_mxfp4_host(sp, dp, n, k)
                                               : repack_soa_iq_host(ty, sp, dp, n, k);
            if (!ok) return false;
        } else if (sp != dp) {
            std::memcpy(dp, sp, bytes);
        }
    }
    return true;
}

bool repack_expert_soa_device(const x3::ExpertLayout& l, int n_embd, int n_ff,
                              uint8_t* dst_blob, cudaStream_t cs) {
    const int mask = bsoa_role_mask(l);
    if (mask == 0) return true;
    if (dst_blob == nullptr || l.fmt != kFmtMXFP4) return false;
    size_t need = 0;
    for (int r = 0; r < 3; ++r) {
        if (!is_bsoa_role(l, r)) continue;
        const int n = (r < 2) ? n_ff : n_embd;
        const int k = (r < 2) ? n_embd : n_ff;
        const size_t rb = type_row_bytes(expert_type(l, r), k);
        if (rb == 0) return false;
        need = std::max(need, (size_t) n * rb);
    }
    if (need == 0) return true;
    uint8_t* tmp = bsoa_mx::get_repack_tmp(cs, need);
    if (tmp == nullptr) return false;
    for (int r = 0; r < 3; ++r) {
        if (!is_bsoa_role(l, r)) continue;
        const int n = (r < 2) ? n_ff : n_embd;
        const int k = (r < 2) ? n_embd : n_ff;
        const int ty = expert_type(l, r);
        const size_t rb = type_row_bytes(ty, k);
        const size_t bytes = (size_t) n * rb;
        uint8_t* p = dst_blob + l.trellis[r];
        if (ty == kTypeMXFP4) {
            const int nb = k / kMxBlock;
            const unsigned blks = (unsigned) std::min<size_t>(((size_t) n * nb + 255u) / 256u, 4096u);
            strata_ds4_launch(bsoa_mx::repack_mx_bsoa_kernel, blks, 256, 0, cs, p, tmp, n, nb);
        } else if (ty == iq::kIQ1_S) {
            const int nb = k / 256;
            const unsigned blks = (unsigned) std::min<size_t>(((size_t) n * nb + 255u) / 256u, 4096u);
            strata_ds4_launch(bsoa_mx::repack_iq1s_bsoa_kernel, blks, 256, 0, cs, p, tmp, n, nb);
        } else if (ty == iq::kIQ1_M) {
            const int nb = k / 256;
            const unsigned blks = (unsigned) std::min<size_t>(((size_t) n * nb + 255u) / 256u, 4096u);
            strata_ds4_launch(bsoa_mx::repack_iq1m_bsoa_kernel, blks, 256, 0, cs, p, tmp, n, nb);
        } else if (ty == iq::kIQ2_XXS) {
            const int nb = k / 256;
            const unsigned blks = (unsigned) std::min<size_t>(((size_t) n * nb + 255u) / 256u, 4096u);
            strata_ds4_launch(bsoa_mx::repack_iq2xxs_bsoa_kernel, blks, 256, 0, cs, p, tmp, n, nb);
        } else if (ty == iq::kIQ2_S) {
            const int nb = k / 256;
            const unsigned blks = (unsigned) std::min<size_t>(((size_t) n * nb + 255u) / 256u, 4096u);
            strata_ds4_launch(bsoa_mx::repack_iq2s_bsoa_kernel, blks, 256, 0, cs, p, tmp, n, nb);
        } else {
            return false;
        }
        if (cudaMemcpyAsync(p, tmp, bytes, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

void act_q8k(const float* x, int rows, int k, int8_t* q, float* d, cudaStream_t s) {
    q8k_quant(x, (size_t) k, rows, k, q, d, s);
    check("act_q8k");
}

void moe_gate_up(const x3::MoeArgs& a, const float* x, float* h, cudaStream_t s) {
    if (!mx_geometry("moe_gate_up", a.k, a.n_embd, a.n_ff) || h == nullptr) return;
    const int bmask = bsoa_role_mask(a.lay);
    if (!mx_experts(a.lay)) {   // low-bit experts: ds4_iq's kernels
        iq::Args ia;
        if (!iq_args(a.lay, a.n_embd, a.n_ff, a.limit, ia, "moe_gate_up")) return;
        ia.plan_ptr = a.plan_ptr;
        ia.h = h;
        ia.x = x;
        ia.x_stride = (size_t) a.n_embd;
        ia.bsoa = bmask;
        Scratch* sc = scratch(s);
        if (sc == nullptr) return;
        ia.xq = sc->xq;
        ia.xd = sc->xd;
        iq_act_quant(x, (size_t) a.n_embd, 1, a.n_embd, sc->xq, sc->xd, s);
        if (!iq::gate_up(ia, a.k, 1, s)) fail("moe_gate_up: iq not covered");
        check("moe_gate_up");
        return;
    }
    MxArgs m = mx_args(a.lay, a.n_embd, a.n_ff, a.limit);
    m.plan_ptr = a.plan_ptr;
    m.x = x;
    m.x_stride = (size_t) a.n_embd;
    m.h = h;
    if ((bmask & 3) != 0) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
        if ((bmask & 3) == 3 && bsoa_mx::dev_supported()) {
            const dim3 grid((unsigned) ((a.n_ff + 31) / 32), (unsigned) a.k);
            strata_ds4_launch(bsoa_mx::mx_bsoa_gemv_win_kernel<true, false, 1>, grid, 256, 0, s, m);
            check("moe_gate_up");
            return;
        }
#endif
        fail("moe_gate_up: bsoa layout unsupported on device");
        return;
    }
    Scratch* sc = scratch(s);
    if (sc == nullptr) return;
    m.xq = sc->xq;
    m.xd = sc->xd;
    q8_quant(x, (size_t) a.n_embd, 1, a.n_embd, sc->xq, sc->xd, s);
#if defined(STRATA_METAL)
    // mx_gate_up_kernel on the Metal dispatch (the MXFP4 expert GEMM); the launch below is the fallback
    if (::strata::dsv41::metal_host::mx_gu(a.plan_ptr, nullptr, nullptr, nullptr, nullptr, a.lay.trellis, a.n_embd,
                                           a.n_ff, a.limit, sc->xq, sc->xd, h, a.k)) {
        check("moe_gate_up");
        return;
    }
#endif
    launch_groups<GateUpK>(m, a.n_ff, a.k, 1, s);
    check("moe_gate_up");
}

void moe_down(const x3::MoeArgs& a, const float* h, const float* sh_out, float* out, cudaStream_t s) {
    if (!mx_geometry("moe_down", a.k, a.n_embd, a.n_ff) || h == nullptr) return;
    Scratch* sc = scratch(s);
    if (sc == nullptr) return;
    const int bmask = bsoa_role_mask(a.lay);
    MxArgs m = mx_args(a.lay, a.n_embd, a.n_ff, a.limit);
    m.plan_ptr = a.plan_ptr;
    m.h = const_cast<float*>(h);
    m.part = sc->part;
    m.hq = sc->hq;
    m.hd = sc->hd;
    if (!mx_experts(a.lay)) {   // low-bit experts: ds4_iq's down, then the same combine
        iq::Args ia;
        if (!iq_args(a.lay, a.n_embd, a.n_ff, a.limit, ia, "moe_down")) return;
        ia.plan_ptr = a.plan_ptr;
        ia.h = const_cast<float*>(h);
        ia.part = sc->part;
        ia.bsoa = bmask;
        iq_act_quant(h, (size_t) a.n_ff, a.k, a.n_ff, sc->hq, sc->hd, s);
        ia.hq = sc->hq;
        ia.hd = sc->hd;
        if (!iq::down(ia, a.k, 1, s)) {
            fail("moe_down: iq not covered");
            return;
        }
    } else if ((bmask & 4) != 0) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
        if (bsoa_mx::dev_supported()) {
            const dim3 grid((unsigned) ((a.n_embd + 31) / 32), (unsigned) a.k);
            strata_ds4_launch(bsoa_mx::mx_bsoa_gemv_win_kernel<false, false, 1>, grid, 128, 0, s, m);
        } else
#endif
        {
            fail("moe_down: bsoa layout unsupported on device");
            return;
        }
    } else
        {
            q8_quant(h, (size_t) a.n_ff, a.k, a.n_ff, sc->hq, sc->hd, s);
#if defined(STRATA_METAL)
            // mx_down_kernel on the Metal dispatch; the launch below is the fallback
            if (!::strata::dsv41::metal_host::mx_dn(a.plan_ptr, nullptr, nullptr, nullptr, nullptr, a.lay.trellis, a.n_embd,
                                                    a.n_ff, sc->hq, sc->hd, sc->part, a.k))
#endif
                launch_groups<DownK>(m, a.n_embd, a.k, 1, s);
    }
    CombArgs c{};
    c.plan_ptr = a.plan_ptr;
    c.plan_w = a.plan_w;
    c.part = sc->part;
    c.cpu_part = a.cpu_part;
    c.cpu_stride = (size_t) a.n_embd;
    c.cpu_flag = a.cpu_flag;
    c.sh_out = sh_out;
    c.out = out;
    c.out_stride = (size_t) a.n_embd;
    c.k = a.k;
    c.n_embd = a.n_embd;
#if defined(STRATA_METAL)
    if (!::strata::dsv41::metal_host::mx_combine(c.plan_ptr, c.plan_w, c.part, c.cpu_part, c.cpu_stride,
                                                 c.cpu_flag, c.sh_out, c.out, c.out_stride, 1, c.k, c.n_embd))
#endif
    launch_mx_combine(c, 1, s);
    check("moe_down");
}

bool win_experts(const x3::WinArgs& a, cudaStream_t s) {
    const int bmask = bsoa_role_mask(a.lay);
    const bool mx = mx_experts(a.lay);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    const bool mx_bsoa = mx && (bmask == 7) && bsoa_mx::dev_supported();
#else
    const bool mx_bsoa = false;
#endif
    if (mx && bmask != 0 && !mx_bsoa) {
        fail("win_experts: mxfp4 bsoa layout unsupported on device");
        return false;
    }
    if (a.T < 1 || !mx_geometry("win_experts", a.k, a.n_embd, a.n_ff) ||
        a.h == nullptr || a.part == nullptr || a.out == nullptr) {
        std::fprintf(stderr, "ds4 gguf win_experts: not covered (T %d)\n", a.T);
        return false;
    }
    const int groups = a.T * a.k;   // at most (the blocks past the real count return at once)
    MxArgs m = mx_args(a.lay, a.n_embd, a.n_ff, a.limit);
    m.grp_ptr = a.grp_ptr;
    m.grp_start = a.grp_start;
    m.grp_ent = a.grp_ent;
    m.n_groups = a.n_groups;
    m.x = a.x;
    m.x_stride = a.x_stride;
    m.h = a.h;
    m.part = a.part;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (mx_bsoa) {
        if (a.T == 1) {
            const dim3 g_gu((unsigned) ((a.n_ff + 31) / 32), (unsigned) groups);
            const dim3 g_dn((unsigned) ((a.n_embd + 31) / 32), (unsigned) groups);
            strata_ds4_launch(bsoa_mx::mx_bsoa_gemv_win_kernel<true, false, 1>, g_gu, 256, 0, s, m);
            strata_ds4_launch(bsoa_mx::mx_bsoa_gemv_win_kernel<false, false, 1>, g_dn, 128, 0, s, m);
        } else if (a.T <= 8) {
            const dim3 g_gu((unsigned) ((a.n_ff + 31) / 32), (unsigned) groups);
            const dim3 g_dn((unsigned) ((a.n_embd + 31) / 32), (unsigned) groups);
            strata_ds4_launch(bsoa_mx::mx_bsoa_gemv_win_kernel<true, false, 4>, g_gu, 128, 0, s, m);
            strata_ds4_launch(bsoa_mx::mx_bsoa_gemv_win_kernel<false, false, 4>, g_dn, 128, 0, s, m);
        } else {
            const dim3 g_gu((unsigned) ((a.n_ff + 127) / 128), (unsigned) groups);
            const dim3 g_dn((unsigned) ((a.n_embd + 127) / 128), (unsigned) groups);
            strata_ds4_launch(bsoa_mx::mx_hmma884_bsoa_win_kernel<true, 1, true>, g_gu, 128, 0, s, m);
            strata_ds4_launch(bsoa_mx::mx_hmma884_bsoa_win_kernel<false, 1, true>, g_dn, 128, 0, s, m);
        }
    } else
#endif
    {
        const size_t nx_cap = (size_t) kMaxEnt * kMaxEmbd;
        const size_t nh_cap = (size_t) kMaxEnt * 8u * kMaxEmbd;
        const size_t nm_cap = (size_t) x3::kMaxMvJobs * x3::kMaxMvCols * kMaxQK;
        const size_t nx_need = (size_t) a.T * (size_t) a.n_embd;
        const size_t nh_need = (size_t) a.T * 8u * (size_t) a.n_ff;
        const bool gu_has_q8 = (nx_need <= nx_cap) || (nx_need <= nm_cap);
        const bool dn_has_q8 = (nh_need <= nh_cap);

        iq::Args ia;
        bool gu_bsoa = false, dn_bsoa = false;
        if (!mx) {
            if (!iq_args(a.lay, a.n_embd, a.n_ff, a.limit, ia, "win_experts")) return false;
            ia.grp_ptr = a.grp_ptr;
            ia.grp_start = a.grp_start;
            ia.grp_ent = a.grp_ent;
            ia.n_groups = a.n_groups;
            ia.x = a.x;
            ia.x_stride = a.x_stride;
            ia.h = a.h;
            ia.part = a.part;
            ia.bsoa = bmask;
            ia.h16_io = false;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
            if (bsoa_mx::dev_supported()) {
                const bool iq_ext = bsoa_s22::iq2s_iq1m_enabled();
                gu_bsoa = ((bmask & 3) == 3) && bsoa_s22::iq_type_eligible(ia.tg, iq_ext);
                dn_bsoa = ((bmask & 4) != 0) && bsoa_s22::iq_type_eligible(ia.td, iq_ext);
            }
#endif
        }
        if ((!gu_has_q8 && !gu_bsoa) || (!dn_has_q8 && !dn_bsoa)) {
            std::fprintf(stderr, "ds4 gguf win_experts: scratch capacity exceeded (T %d n_embd %d n_ff %d)\n",
                         a.T, a.n_embd, a.n_ff);
            return false;
        }
        Scratch* sc = nullptr;
        int8_t* xq_buf = nullptr;
        float*  xd_buf = nullptr;
        int8_t* hq_buf = nullptr;
        float*  hd_buf = nullptr;
        if (gu_has_q8 || dn_has_q8) {
            sc = scratch(s);
            if (sc == nullptr) return false;
            if (nx_need <= nx_cap) {
                xq_buf = sc->xq; xd_buf = sc->xd;
            } else if (nx_need <= nm_cap) {
                xq_buf = sc->mq; xd_buf = sc->md;
            }
            if (nh_need <= nh_cap) {
                hq_buf = sc->hq; hd_buf = sc->hd;
            }
            m.xq = xq_buf; m.xd = xd_buf;
            m.hq = hq_buf; m.hd = hd_buf;
            ia.xq = xq_buf; ia.xd = xd_buf;
            ia.hq = hq_buf; ia.hd = hd_buf;
        }
        if (mx) {
            q8_quant(a.x, a.x_stride, a.T, a.n_embd, xq_buf, xd_buf, s);
#if defined(STRATA_METAL)
            if (!::strata::dsv41::metal_host::mx_gu(a.plan_ptr, a.grp_ptr, a.grp_start, a.grp_ent, a.n_groups,
                                                    a.lay.trellis, a.n_embd, a.n_ff, a.limit, xq_buf, xd_buf, a.h, groups))
#endif
                launch_groups<GateUpK>(m, a.n_ff, groups, a.T, s);
            win_act_quant(true, a.h, a.T, a.k, a.n_ff, hq_buf, hd_buf, a.plan_ptr, s);
#if defined(STRATA_METAL)
            if (!::strata::dsv41::metal_host::mx_dn(a.plan_ptr, a.grp_ptr, a.grp_start, a.grp_ent, a.n_groups,
                                                    a.lay.trellis, a.n_embd, a.n_ff, hq_buf, hd_buf, a.part, groups))
#endif
                launch_groups<DownK>(m, a.n_embd, groups, a.T, s);
        } else {
            if (xq_buf != nullptr) iq_act_quant(a.x, a.x_stride, a.T, a.n_embd, xq_buf, xd_buf, s);
            if (!iq::gate_up(ia, groups, a.T, s)) {
                fail("win_experts: iq gate_up not covered");
                return false;
            }
            if (hq_buf != nullptr) win_act_quant(false, a.h, a.T, a.k, a.n_ff, hq_buf, hd_buf, a.plan_ptr, s);
            if (!iq::down(ia, groups, a.T, s)) {
                fail("win_experts: iq down not covered");
                return false;
            }
        }
    }
#if !defined(STRATA_METAL)
    // (this port's dispatches are synchronous and nothing is published to wait for: ds4_kernels.cu's wait_seq)
    if (a.wait_ptr != nullptr) strata_ds4_launch(mx_wait_kernel, 1, 32, 0, s, a.wait_ptr, a.wait_val);
#endif
    CombArgs c{};
    c.plan_ptr = a.plan_ptr;
    c.plan_w = a.plan_w;
    c.part = a.part;
    c.cpu_part = a.cpu_part;
    c.cpu_stride = a.cpu_stride != 0 ? a.cpu_stride : (size_t) a.n_embd;
    c.cpu_flag = a.cpu_flag;
    c.sh_out = a.sh_out;
    c.out = a.out;
    c.out_stride = a.out_stride;
    c.k = a.k;
    c.n_embd = a.n_embd;
#if defined(STRATA_METAL)
    // mx_combine_kernel on the Metal dispatch; the launch below is the fallback
    if (!::strata::dsv41::metal_host::mx_combine(c.plan_ptr, c.plan_w, c.part, c.cpu_part, c.cpu_stride,
                                                 c.cpu_flag, c.sh_out, c.out, c.out_stride, a.T, c.k, c.n_embd))
#endif
    launch_mx_combine(c, a.T, s);
    check("win_experts");
    return true;
}

namespace {
iq::SetArgs iq_set(const x3::SetArgs& sa) {   // a set as ds4_iq's arguments (the inputs / outputs and types to fill in)
    iq::SetArgs q;
    q.wbase = sa.wbase;
    q.stride = sa.stride;
    for (int r = 0; r < 3; ++r) q.tr[r] = sa.lay.trellis[r];
    q.bounds = sa.bounds;
    q.row0 = sa.row0;
    q.max_rows = sa.max_rows;
    q.n_exp = sa.n_exp;
    q.n_embd = sa.n_embd;
    q.n_ff = sa.n_ff;
    q.limit = sa.limit;
    q.xf16 = sa.x16;
    q.skip_ge = sa.skip_ge;
    q.bsoa = bsoa_role_mask(sa.lay);
#if defined(STRATA_METAL)
    q.hbounds = sa.hbounds;
    q.total_rows = sa.total_rows;
#endif
    return q;
}
}  // namespace

void set_gate_up(const x3::SetArgs& sa, const float* x, int ldx, const int* row_idx, uint16_t* h16, int ldh,
                 cudaStream_t s, const int* h_bounds) {
    if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
    if (!mx_geometry("set_gate_up", 1, sa.n_embd, sa.n_ff)) return;
    if (!mx_experts(sa.lay)) {   // low-bit experts: ds4_iq's sets
        iq::Args ia;
        if (!iq_args(sa.lay, sa.n_embd, sa.n_ff, sa.limit, ia, "set_gate_up")) return;
        iq::SetArgs q = iq_set(sa);
        q.xf = x;
        q.idx = row_idx;
        q.ldx = ldx;
        q.h = h16;
        q.ldo = ldh;
        q.tg = ia.tg;
        q.td = ia.td;
        if (!iq::set_gate_up(q, s, h_bounds)) fail("set_gate_up: not covered");
        check("set_gate_up");
        return;
    }
    if ((bsoa_role_mask(sa.lay) & 3) != 0) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
        if ((bsoa_role_mask(sa.lay) & 3) == 3 && bsoa_mx::dev_supported()) {
            SetK k{};
            k.wbase = sa.wbase;
            k.stride = sa.stride;
            for (int r = 0; r < 3; ++r) k.tr[r] = sa.lay.trellis[r];
            k.bounds = sa.bounds;
            k.row0 = sa.row0;
            k.n_embd = sa.n_embd;
            k.n_ff = sa.n_ff;
            k.limit = sa.limit;
            k.xf = x;
            k.idx = row_idx;
            k.ldx = ldx;
            k.h = (__half*) h16;
            k.ldo = ldh;
            const int bm = (sa.max_rows <= 8) ? 8 : 16;
            const dim3 grid((unsigned) ((sa.max_rows + bm - 1) / bm), (unsigned) ((sa.n_ff + 127) / 128), (unsigned) sa.n_exp);
            if (bm == 8) strata_ds4_launch(bsoa_mx::mx_hmma884_bsoa_set_kernel<true, 1>, grid, 128, 0, s, k, sa.x16, sa.skip_ge);
            else strata_ds4_launch(bsoa_mx::mx_hmma884_bsoa_set_kernel<true, 2>, grid, 128, 0, s, k, sa.x16, sa.skip_ge);
            check("set_gate_up");
            return;
        }
#endif
        fail("set_gate_up: mxfp4 bsoa layout unsupported on device");
        return;
    }
    int skip = 0;
    {   // the experts of at most 16 rows: the light kernels (each weight read once; ds4_iq.cuh), the others the tiles
        iq::SetArgs q = iq_set(sa);
        q.xf = x;
        q.idx = row_idx;
        q.ldx = ldx;
        q.h = h16;
        q.ldo = ldh;
        q.tg = q.td = kTypeMXFP4;
        const int lrows = iq::light_rows_taken(sa.max_rows);
        if (lrows > 0 && iq::light_gate_up(q, s)) {
            if (sa.max_rows <= lrows) {
                check("set_gate_up");
                return;
            }
            skip = lrows;
        }
    }
    SetK k{};
    k.skip_le = skip;
    k.wbase = sa.wbase;
    k.stride = sa.stride;
    for (int r = 0; r < 3; ++r) k.tr[r] = sa.lay.trellis[r];
    k.bounds = sa.bounds;
    k.row0 = sa.row0;
    k.n_embd = sa.n_embd;
    k.n_ff = sa.n_ff;
    k.limit = sa.limit;
    k.xf = x;
    k.idx = row_idx;
    k.ldx = ldx;
    k.h = (__half*) h16;
    k.ldo = ldh;
    const dim3 grid((unsigned) ((sa.max_rows + BM - 1) / BM), (unsigned) (sa.n_ff / BN), (unsigned) sa.n_exp);
#if !defined(STRATA_USE_HIP)
    if (tc_ok()) strata_ds4_launch(mx_set_tc_kernel<true>, grid, kThreads, 0, s, k);
#else
    if (tc_ok()) strata_ds4_launch(mx_set_wmma_kernel<true>, grid, kThreads, 0, s, k);
#endif
    else
        strata_ds4_launch(mx_set_kernel<true>, grid, kThreads, 0, s, k);
    check("set_gate_up");
}

void set_down(const x3::SetArgs& sa, const uint16_t* h16, int ldh, float* y, int ldy, cudaStream_t s,
              const int* h_bounds) {
    if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
    if (!mx_geometry("set_down", 1, sa.n_embd, sa.n_ff)) return;
    if (!mx_experts(sa.lay)) {   // low-bit experts: ds4_iq's sets
        iq::Args ia;
        if (!iq_args(sa.lay, sa.n_embd, sa.n_ff, sa.limit, ia, "set_down")) return;
        iq::SetArgs q = iq_set(sa);
        q.xh = h16;
        q.ldx = ldh;
        q.y = y;
        q.ldo = ldy;
        q.tg = ia.tg;
        q.td = ia.td;
        if (!iq::set_down(q, s, h_bounds)) fail("set_down: not covered");
        check("set_down");
        return;
    }
    if (is_bsoa_role(sa.lay, 2)) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
        if (bsoa_mx::dev_supported()) {
            SetK k{};
            k.wbase = sa.wbase;
            k.stride = sa.stride;
            for (int r = 0; r < 3; ++r) k.tr[r] = sa.lay.trellis[r];
            k.bounds = sa.bounds;
            k.row0 = sa.row0;
            k.n_embd = sa.n_embd;
            k.n_ff = sa.n_ff;
            k.xh = (const __half*) h16;
            k.ldx = ldh;
            k.y = y;
            k.ldo = ldy;
            const int bm = (sa.max_rows <= 8) ? 8 : 16;
            const dim3 grid((unsigned) ((sa.max_rows + bm - 1) / bm), (unsigned) ((sa.n_embd + 127) / 128), (unsigned) sa.n_exp);
            if (bm == 8) strata_ds4_launch(bsoa_mx::mx_hmma884_bsoa_set_kernel<false, 1>, grid, 128, 0, s, k, nullptr, sa.skip_ge);
            else strata_ds4_launch(bsoa_mx::mx_hmma884_bsoa_set_kernel<false, 2>, grid, 128, 0, s, k, nullptr, sa.skip_ge);
            check("set_down");
            return;
        }
#endif
        fail("set_down: mxfp4 bsoa layout unsupported on device");
        return;
    }
    int skip = 0;
    {   // (as set_gate_up's)
        iq::SetArgs q = iq_set(sa);
        q.xh = h16;
        q.ldx = ldh;
        q.y = y;
        q.ldo = ldy;
        q.tg = q.td = kTypeMXFP4;
        const int lrows = iq::light_rows_taken(sa.max_rows);
        if (lrows > 0 && iq::light_down(q, s)) {
            if (sa.max_rows <= lrows) {
                check("set_down");
                return;
            }
            skip = lrows;
        }
    }
    SetK k{};
    k.skip_le = skip;
    k.wbase = sa.wbase;
    k.stride = sa.stride;
    for (int r = 0; r < 3; ++r) k.tr[r] = sa.lay.trellis[r];
    k.bounds = sa.bounds;
    k.row0 = sa.row0;
    k.n_embd = sa.n_embd;
    k.n_ff = sa.n_ff;
    k.xh = (const __half*) h16;
    k.ldx = ldh;
    k.y = y;
    k.ldo = ldy;
    const dim3 grid((unsigned) ((sa.max_rows + BM - 1) / BM), (unsigned) (sa.n_embd / BN), (unsigned) sa.n_exp);
#if !defined(STRATA_USE_HIP)
    if (tc_ok()) strata_ds4_launch(mx_set_tc_kernel<false>, grid, kThreads, 0, s, k);
#else
    if (tc_ok()) strata_ds4_launch(mx_set_wmma_kernel<false>, grid, kThreads, 0, s, k);
#endif
    else
        strata_ds4_launch(mx_set_kernel<false>, grid, kThreads, 0, s, k);
    check("set_down");
}

int apply_uniform_carveout(int mode) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDACC__)
    if (!s69::carveout_applies_glue(mode)) return 0;
    int n = 0;
    auto set_c = [&](auto k) { n += s69::set_max_shared_carveout(k); };
    // Mode 1: activation quant & MoE combine streaming glue kernels.
    set_c(q8_quant_kernel);
    set_c(q8_quant_multi_kernel);
    set_c(mx_combine_f4_kernel);
    set_c(mx_combine_kernel);
    // Mode 2: dense Q8_0 / BF16 GEMV kernels (only live-instantiated specializations).
    if (s69::carveout_applies_dense(mode)) {
        set_c(q8_mv_sk5_grouped_kernel);
        set_c(q8_mv_grouped_b1_kernel);
        set_c(q8_mv_sk4_kernel);
        set_c(q8_mv_sm_kernel<2, 2>);  set_c(q8_mv_sm_kernel<4, 2>);  set_c(q8_mv_sm_kernel<6, 2>);  set_c(q8_mv_sm_kernel<8, 2>);
        set_c(q8_mv_sm_kernel<2, 1>);  set_c(q8_mv_sm_kernel<4, 1>);  set_c(q8_mv_sm_kernel<6, 1>);  set_c(q8_mv_sm_kernel<8, 1>);  set_c(q8_mv_sm_kernel<16, 1>);
        set_c(q8_mv_kernel<1, true>);  set_c(q8_mv_kernel<1, false>); set_c(q8_mv_kernel<2, false>); set_c(q8_mv_kernel<4, false>);
        set_c(q8_mv_kernel<6, false>); set_c(q8_mv_kernel<8, false>); set_c(q8_mv_kernel<16, false>);
        set_c(bf16_mv_sm_kernel<2, 2, 2>); set_c(bf16_mv_sm_kernel<2, 2, 1>);
        set_c(bf16_mv_sm_kernel<4, 2, 2>); set_c(bf16_mv_sm_kernel<4, 2, 1>);
        set_c(bf16_mv_sm_kernel<6, 2, 2>); set_c(bf16_mv_sm_kernel<6, 2, 1>);
        set_c(bf16_mv_sm_kernel<8, 2, 2>); set_c(bf16_mv_sm_kernel<8, 2, 1>);
        set_c(bf16_mv_sm_kernel<16, 1, 1>);
        set_c(bf16_mv_kernel<1, true>);  set_c(bf16_mv_kernel<1, false>); set_c(bf16_mv_kernel<2, false>); set_c(bf16_mv_kernel<4, false>);
        set_c(bf16_mv_kernel<6, false>); set_c(bf16_mv_kernel<8, false>); set_c(bf16_mv_kernel<16, false>);
    }
    return n;
#else
    (void) mode;
    return 0;
#endif
}

}  // namespace strata::ds4::gguf
