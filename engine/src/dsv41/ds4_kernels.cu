// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_kernels.cu - DeepSeek-V4.1's device kernels (see ds4_kernels.cuh).  No fast math here: the rotary
// angles, the softmaxes and the roundings follow the reference's F32 arithmetic.  A window's token is blockIdx.y.
#include "ds4_launch.h"   // strata_ds4_launch: <<<>>> on CUDA and HIP, a dispatch on Metal
#include "ds4_kernels.cuh"
#include "ds4_s69_gv100.hpp"
#include "ds4_s53_vec4_kernels.hpp"
#include "ds4_ar_s34.hpp"
#include "ds4_p2p_fence_s38.hpp"
#include "ds4_vec_s39.hpp"
#include "ds4_mhc_s40.hpp"
#if defined(STRATA_METAL)
#include <ds4_metal_host.h>
#endif
#include "ds4_numerics.cuh"
#include "ds4_q6k.cuh"
#include "ds4_attn_split.cuh"
#include "ds4_mla_s20.cuh"
#include "ds4_idx_s25.hpp"
#include "ds4_s66_sel_partition.hpp"
#include "ds4_s68_vmm_ckv.hpp"
#include "ds4_s68_voltasm.hpp"
#include "ds4_wmma.cuh"
#include "ds4_experts_rule.hpp"

#include <cuda_fp16.h>
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
#include <mma.h>
#endif

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <cstdio>

namespace strata::ds4 {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__device__ __forceinline__ uint16_t f2bf16(float f) {   // round to nearest even (the values here are exact anyway)
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t) (u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// block-wide sum for blockDim.x <= 1024 (a multiple of 32); every thread gets the result
__device__ float block_sum(float v) {
    __shared__ float red[32];
    __shared__ float total;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) red[w] = v;
    __syncthreads();
    if (w == 0) {
        float t = lane < (int) (blockDim.x >> 5) ? red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) total = t;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

// 2^ceil(log2(x)) for a positive normal x (the reference's fast_round_scale)
__device__ __forceinline__ float pow2_ceil(float x) {
    const uint32_t b = __float_as_uint(x);
    const int e = (int) ((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return __uint_as_float((uint32_t) (e + 127) << 23);
}

// Wave S34 (1CatRT #2345): 128-bit streaming NVLink 2.0 peer store (cache-global, bypasses L1) & L2-preserving streaming load.
__device__ __forceinline__ void st_cg_f4(float4* p, float4 v) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __stcg(reinterpret_cast<uint4*>(p), make_uint4(__float_as_uint(v.x), __float_as_uint(v.y),
                                                   __float_as_uint(v.z), __float_as_uint(v.w)));
#else
    *p = v;
#endif
}

__device__ __forceinline__ void st_cg_u4(uint4* p, uint4 v) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __stcg(p, v);
#else
    *p = v;
#endif
}

__device__ __forceinline__ void st_cg_u2(uint2* p, uint2 v) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __stcg(p, v);
#else
    *p = v;
#endif
}

__device__ __forceinline__ float4 ld_cs_f4_ar(const float4* p) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    return __ldcs(p);
#else
    return *p;
#endif
}

// a load of memory another device or the host writes, never from a stale cache line (CUDA's __ldcv; HIP: volatile
// 32-bit loads)
template <class T>
__device__ __forceinline__ T ld_fresh(const T* p) {
#if defined(STRATA_USE_HIP)
    T v;
    const volatile uint32_t* s = (const volatile uint32_t*) p;
    uint32_t* d = (uint32_t*) &v;
#pragma unroll
    for (int i = 0; i < (int) (sizeof(T) / 4); ++i) d[i] = s[i];
    return v;
#else
    return __ldcv(p);
#endif
}

// Streaming L1/L2 evict-first loads for single-pass weight/KV reads on Volta/Turing (protects 6 MB L2 + I-cache; 0-ULP)
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}
__device__ __forceinline__ float4 ld_cs_f4(const void* p) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}
__device__ __forceinline__ uint2 ld_cs_u2(const void* p) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint2*>(p);
#endif
}
// Exact IEEE-754 0-ULP division by a positive power-of-two scale s = 2^e (1-cycle FMUL, zero fdiv CALL stub).
__device__ __forceinline__ float div_pow2_exact(float x, float s) {
    const uint32_t eb = (__float_as_uint(s) >> 23) & 0xffu;
    if (eb >= 1u && eb <= 253u) return x * __uint_as_float((254u - eb) << 23);
    if (eb == 254u) return (x * 0.5f) * __uint_as_float(1u << 23);
    return __fdividef(x, s);
}
// Inline positive-normal FP32 division (b >= 1e-12, finite): 1 NR step -> 23-bit exact, 0 fdiv CALL.REL stubs.
__device__ __forceinline__ float fast_div_pos(float a, float b) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(b));
    r = r * fmaf(-b, r, 2.0f);
    return a * r;
#else
    return a / b;
#endif
}
// Pure-register 0-stack exact RoPE sincosf (106-bit FP64 Cody-Waite + degree-9/10 Taylor on |r| <= pi/4;
// < 0.51 ULP FP32 exact up to |ang| = 2^27 = 134M tokens; kills libdevice Payne-Hanek 32 B stack spills & CALLs).
__device__ __forceinline__ void rope_sincosf(float ang, float& sn_out, float& cs_out) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const double x = (double) ang;
    const double qd = rint(x * 0.636619772367581343075535053490057448);
    double r = fma(qd, -1.57079632679489655799898173427209258, x);
    r = fma(qd, -6.12323399573676603586882014729198302e-17, r);
    const double r2 = r * r;
    double s = fma(r2, 2.755731922398589e-06, -1.984126984126984e-04);
    s = fma(r2, s,  8.333333333333333e-03);
    s = fma(r2, s, -1.666666666666667e-01);
    s = fma(r * r2, s, r);
    double c = fma(r2, -2.755731922398589e-07, 2.480158730158730e-05);
    c = fma(r2, c, -1.388888888888889e-03);
    c = fma(r2, c,  4.166666666666667e-02);
    c = fma(r2, c, -5.000000000000000e-01);
    c = fma(r2, c,  1.0);
    const int q = (int) ((long long) qd) & 3;
    double sf = (q & 1) ? c : s;
    double cf = (q & 1) ? -s : c;
    if (q & 2) { sf = -sf; cf = -cf; }
    sn_out = (float) sf;
    cs_out = (float) cf;
#else
    sincosf(ang, &sn_out, &cs_out);
#endif
}
__device__ __forceinline__ uint32_t ld_cs_u32(const void* p) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint32_t*>(p);
#endif
}
__device__ __forceinline__ uint32_t ld_cs_u16(const void* p) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return (uint32_t) *reinterpret_cast<const uint16_t*>(p);
#endif
}
__device__ __forceinline__ uint32_t ld_cs_u8(const void* p) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return (uint32_t) *reinterpret_cast<const uint8_t*>(p);
#endif
}
__device__ __forceinline__ float ld_cs_f32(const void* p) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float v;
    asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const float*>(p);
#endif
}
__device__ __forceinline__ ushort4 ld_cs_us4(const void* p) {
    const uint2 q = ld_cs_u2(p);
    return make_ushort4((uint16_t) (q.x & 0xffffu), (uint16_t) (q.x >> 16),
                        (uint16_t) (q.y & 0xffffu), (uint16_t) (q.y >> 16));
}
__device__ __forceinline__ void st_cs_f32(void* p, float v) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p), "f"(v));
#else
    *reinterpret_cast<float*>(p) = v;
#endif
}
__device__ __forceinline__ void st_cs_u8(void* p, uint8_t v) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.u8 [%0], %1;" :: "l"(p), "r"((uint32_t) v));
#else
    *reinterpret_cast<uint8_t*>(p) = v;
#endif
}
__device__ __forceinline__ float4 ld_ca_f4(const void* p) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    return __ldg(reinterpret_cast<const float4*>(p));
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}
__device__ __forceinline__ uint4 ld_ca_u4(const void* p) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    return __ldg(reinterpret_cast<const uint4*>(p));
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}
__device__ __forceinline__ uint2 ld_ca_u2(const void* p) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    return __ldg(reinterpret_cast<const uint2*>(p));
#else
    return *reinterpret_cast<const uint2*>(p);
#endif
}
__device__ __forceinline__ ushort4 ld_ca_us4(const void* p) {
    const uint2 q = ld_ca_u2(p);
    return make_ushort4((uint16_t) (q.x & 0xffffu), (uint16_t) (q.x >> 16),
                        (uint16_t) (q.y & 0xffffu), (uint16_t) (q.y >> 16));
}
__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *reinterpret_cast<uint4*>(p) = v;
#endif
}
__device__ __forceinline__ void st_cs_f4(void* p, float4 v) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
    *reinterpret_cast<float4*>(p) = v;
#endif
}
__device__ __forceinline__ void st_cs_f2(void* p, float2 v) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v2.f32 [%0], {%1,%2};"
                 :: "l"(p), "f"(v.x), "f"(v.y));
#else
    *reinterpret_cast<float2*>(p) = v;
#endif
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
// Volta/Turing mma.sync.aligned.m8n8k4 FP16->FP32 accumulator (sm_70..75 native HMMA.884)
struct M8N8K4Acc {
    float v0, v1, v2, v3, v4, v5, v6, v7;
    __device__ __forceinline__ void zero() { v0 = v1 = v2 = v3 = v4 = v5 = v6 = v7 = 0.0f; }
    __device__ __forceinline__ void mma_rc(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
        asm volatile(
            "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
            : "+f"(v0), "+f"(v1), "+f"(v2), "+f"(v3), "+f"(v4), "+f"(v5), "+f"(v6), "+f"(v7)
            : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
        (void) a0; (void) a1; (void) b0; (void) b1;
#endif
    }
    __device__ __forceinline__ void mma_rr(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
        asm volatile(
            "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
            : "+f"(v0), "+f"(v1), "+f"(v2), "+f"(v3), "+f"(v4), "+f"(v5), "+f"(v6), "+f"(v7)
            : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
        (void) a0; (void) a1; (void) b0; (void) b1;
#endif
    }
    __device__ __forceinline__ void rescale(float sA, float sB) {
        v0 *= sA; v1 *= sA; v2 *= sB; v3 *= sB;
        v4 *= sA; v5 *= sA; v6 *= sB; v7 *= sB;
    }
};
#endif

__device__ __forceinline__ float fp8_rt(float v) { return e4m3_round(v); }   // E4M3, nearest even (input clamped)

__device__ __forceinline__ float e2m1_rt(float v) {   // E2M1 magnitudes 0 .5 1 1.5 2 3 4 6, nearest, ties to even
    const float a = fabsf(v);
    float r;
    if (a <= 0.25f) r = 0.0f;
    else if (a < 0.75f) r = 0.5f;
    else if (a <= 1.25f) r = 1.0f;
    else if (a < 1.75f) r = 1.5f;
    else if (a <= 2.5f) r = 2.0f;
    else if (a < 3.5f) r = 3.0f;
    else if (a <= 5.0f) r = 4.0f;
    else r = 6.0f;
    return copysignf(r, v);
}

// ---------------------------------------------------------------- the caches' packed rows (kv_row_bytes)
// the E2M1 code of a value e2m1_rt returned (bit 3 the sign, -0 kept; magnitudes 0 .5 1 1.5 2 3 4 6 as 0 .. 7)
__device__ __forceinline__ uint32_t e2m1_code(float q) {
    const float a = fabsf(q);
    const uint32_t m = a <= 1.5f ? (uint32_t) (a * 2.0f) : a <= 2.0f ? 4u : a <= 3.0f ? 5u : a <= 4.0f ? 6u : 7u;
    return m | ((__float_as_uint(q) >> 31) << 3);
}
// the E4M3 code of v / 2^k for a v whose quotient is an E4M3 value (|v / 2^k| <= 448, at most 4 significant bits, a
// multiple of 2^-9; v 0 or a normal F32): integer arithmetic, exact, -0 kept
__device__ __forceinline__ uint32_t e4m3_code(float v, int k = 0) {
    const uint32_t b = __float_as_uint(v), sg = (b >> 24) & 0x80u, a = b & 0x7fffffffu;
    if (a == 0u) return sg;
    const int e = (int) (a >> 23) - 127 - k;   // the quotient's binade
    if (e >= -6) return sg | ((uint32_t) (e + 7) << 3) | ((a >> 20) & 7u);
    return sg | (((a & 0x7fffffu) | 0x800000u) >> (14 - e));   // a subnormal: m 2^-9
}
// an E2M1 code's value times 2^-14, by the conversion of an FP16 (the code's sign, exponent and mantissa bit are an
// FP16's at bits 15 and 11..9: exact, subnormals too) - the readers' decode: (value 2^-14) (scale 2^14) is value * scale
// exactly, both products exact
__device__ __forceinline__ float e2m1_val14(uint32_t c) {
    return __half2float(__ushort_as_half((unsigned short) (((c & 8u) << 12) | ((c & 7u) << 9))));
}
// a UE8M0 scale byte's value (the byte the F32 exponent: 2^(b - 127); 0 -> 0, an unwritten row's)
__device__ __forceinline__ float ue8m0_val(uint32_t b) { return __uint_as_float(b << 23); }

// ---------------------------------------------------------------- embed
__global__ void embed_kernel(const uint16_t* __restrict__ rows, float* __restrict__ h, int dim, int hc) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    const float v = bf16f(rows[(size_t) t * dim + e]);
    for (int s = 0; s < hc; ++s) h[((size_t) t * hc + s) * dim + e] = v;
}

// ---------------------------------------------------------------- finish
constexpr int kFinMax = 32;   // values a thread holds: len <= 32 * 256

// kPack: the rounded rows packed to f.pdst (f.quant's cache format) instead of written to x or f.dst.
// Only instantiated for kMaxJ <= 2 (len <= 512); full compile-time unroll keeps r[0..1] in scalar registers (0 B stack).
template <bool kPack, int kMaxJ = 2>
__device__ __forceinline__ void finish_vec(float* v, int len, const Finish& f, int pos, uint16_t* dst, int vec_idx) {
    float r[kMaxJ];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxJ; ++j) {
        const int e = (int) threadIdx.x + j * kThreads;
        r[j] = e < len ? v[e] : 0.0f;
        ss += r[j] * r[j];
    }
    if (f.w != nullptr) {
        const float tot = block_sum(ss);
        const float inv = rsqrtf(tot / (float) len + f.eps);
#pragma unroll
        for (int j = 0; j < kMaxJ; ++j) {
            const int e = (int) threadIdx.x + j * kThreads;
            if (e < len) r[j] = r[j] * inv * f.w[e];
        }
    }
    if (f.rd > 0) {
        const int r0 = len - f.rd;
#pragma unroll
        for (int j = 0; j < kMaxJ; ++j) {
            const int e = (int) threadIdx.x + j * kThreads;
            const float other = __shfl_xor_sync(0xffffffffu, r[j], 1);
            if (e >= r0 && e < len) {
                const int i = (e - r0) >> 1;
                const float ang = (float) pos * f.freqs[i];
                float sn, c;
                rope_sincosf(ang, sn, c);
                if (f.inverse) sn = -sn;
                if (((e - r0) & 1) == 0) r[j] = r[j] * c - other * sn;   // re = a c - b s
                else r[j] = other * sn + r[j] * c;                          // im = a s + b c
            }
        }
    }
    if (f.quant != 0 && !kPack) {
        const int g = f.quant == 2 ? 16 : 32;
#pragma unroll
        for (int j = 0; j < kMaxJ; ++j) {
            const int e = (int) threadIdx.x + j * kThreads;
            float a = e < len ? fabsf(r[j]) : 0.0f;
            for (int o = g / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            if (e >= len) continue;
            if (f.quant == 1) {
                const float s = pow2_ceil(fmaxf(a, 1e-4f) * (1.0f / 448.0f));
                r[j] = fp8_rt(fminf(fmaxf(div_pow2_exact(r[j], s), -448.0f), 448.0f)) * s;
            } else if (f.quant == 2) {
                const float s = fp8_rt(fmaxf(a, 6.0f * 0.001953125f) * (1.0f / 6.0f));
                r[j] = e2m1_rt(fminf(fmaxf(r[j] / s, -6.0f), 6.0f)) * s;
            } else {
                const float s = pow2_ceil(fmaxf(a, 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
                r[j] = e2m1_rt(fminf(fmaxf(div_pow2_exact(r[j], s), -6.0f), 6.0f)) * s;
            }
        }
    }
    if (kPack) {   // the same roundings, written as their codes and each group's scale (the readers' q * s: r exactly)
        const int g = f.quant == 2 ? 16 : 32;
        uint8_t* pr = f.pdst + (long long) vec_idx * f.pdst_stride;
#pragma unroll
        for (int j = 0; j < kMaxJ; ++j) {
            const int e = (int) threadIdx.x + j * kThreads;
            float a = e < len ? fabsf(r[j]) : 0.0f;
            for (int o = g / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            float q = 0.0f, s = 1.0f;
            if (e < len) {
                if (f.quant == 1) {
                    s = pow2_ceil(fmaxf(a, 1e-4f) * (1.0f / 448.0f));
                    q = fp8_rt(fminf(fmaxf(div_pow2_exact(r[j], s), -448.0f), 448.0f));
                } else if (f.quant == 2) {
                    s = fp8_rt(fmaxf(a, 6.0f * 0.001953125f) * (1.0f / 6.0f));
                    q = e2m1_rt(fminf(fmaxf(r[j] / s, -6.0f), 6.0f));
                } else {
                    s = pow2_ceil(fmaxf(a, 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
                    q = e2m1_rt(fminf(fmaxf(div_pow2_exact(r[j], s), -6.0f), 6.0f));
                }
                r[j] = q * s;
            }
            if (f.quant == 1) {
                if (e < len) pr[e] = (uint8_t) e4m3_code(q);
            } else {
                const uint32_t c = e2m1_code(q);
                const uint32_t hi = __shfl_down_sync(0xffffffffu, c, 1);   // (value e + 1: the next lane's)
                if (e < len && (e & 1) == 0) pr[e >> 1] = (uint8_t) (c | (hi << 4));
            }
            if (e < len && (e & (g - 1)) == 0)
                pr[(f.quant == 1 ? len : len / 2) + (e >> (f.quant == 2 ? 4 : 5))] =
                    (uint8_t) (f.quant == 2 ? e4m3_code(s) : __float_as_uint(s) >> 23);
        }
    }
#pragma unroll
    for (int j = 0; j < kMaxJ; ++j) {
        const int e = (int) threadIdx.x + j * kThreads;
        if (e >= len) continue;
        if (dst != nullptr) dst[e] = f.dst_f16 ? __half_as_ushort(__float2half_rn(r[j])) : f2bf16(r[j]);
        else if (!kPack) v[e] = r[j];
    }
}

// Streaming 0-spill finish for len > 2 * kThreads (e.g. len=1280, 5120): keeps 1 scalar register instead of r[32],
// cutting finish_kernel<false,32> from 22,302 SASS insts (356 KB I-cache, 495 spills) to ~300 insts and 0 B stack (0-ULP).
template <bool kPack>
__device__ __forceinline__ void finish_vec_stream(float* v, int len, const Finish& f, int pos, uint16_t* dst, int vec_idx) {
    const int nj = (len + kThreads - 1) / kThreads;
    float inv = 1.0f;
    if (f.w != nullptr) {
        float ss = 0.0f;
        for (int j = 0; j < nj; ++j) {
            const int e = (int) threadIdx.x + j * kThreads;
            const float x = e < len ? v[e] : 0.0f;
            ss += x * x;
        }
        inv = rsqrtf(block_sum(ss) / (float) len + f.eps);
    }
    const int r0 = len - f.rd;
    const int g = f.quant == 2 ? 16 : 32;
    uint8_t* pr = kPack ? (f.pdst + (long long) vec_idx * f.pdst_stride) : nullptr;
    for (int j = 0; j < nj; ++j) {
        const int e = (int) threadIdx.x + j * kThreads;
        float val = e < len ? v[e] : 0.0f;
        if (f.w != nullptr && e < len) val = val * inv * f.w[e];
        if (f.rd > 0) {
            const float other = __shfl_xor_sync(0xffffffffu, val, 1);
            if (e >= r0 && e < len) {
                const int i = (e - r0) >> 1;
                const float ang = (float) pos * f.freqs[i];
                float sn, c;
                rope_sincosf(ang, sn, c);
                if (f.inverse) sn = -sn;
                if (((e - r0) & 1) == 0) val = val * c - other * sn;
                else val = other * sn + val * c;
            }
        }
        if (f.quant != 0 && !kPack) {
            float a = e < len ? fabsf(val) : 0.0f;
            for (int o = g / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            if (e < len) {
                if (f.quant == 1) {
                    const float s = pow2_ceil(fmaxf(a, 1e-4f) * (1.0f / 448.0f));
                    val = fp8_rt(fminf(fmaxf(div_pow2_exact(val, s), -448.0f), 448.0f)) * s;
                } else if (f.quant == 2) {
                    const float s = fp8_rt(fmaxf(a, 6.0f * 0.001953125f) * (1.0f / 6.0f));
                    val = e2m1_rt(fminf(fmaxf(val / s, -6.0f), 6.0f)) * s;
                } else {
                    const float s = pow2_ceil(fmaxf(a, 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
                    val = e2m1_rt(fminf(fmaxf(div_pow2_exact(val, s), -6.0f), 6.0f)) * s;
                }
            }
        }
        if (kPack) {
            float a = e < len ? fabsf(val) : 0.0f;
            for (int o = g / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            float q = 0.0f, s = 1.0f;
            if (e < len) {
                if (f.quant == 1) {
                    s = pow2_ceil(fmaxf(a, 1e-4f) * (1.0f / 448.0f));
                    q = fp8_rt(fminf(fmaxf(div_pow2_exact(val, s), -448.0f), 448.0f));
                } else if (f.quant == 2) {
                    s = fp8_rt(fmaxf(a, 6.0f * 0.001953125f) * (1.0f / 6.0f));
                    q = e2m1_rt(fminf(fmaxf(val / s, -6.0f), 6.0f));
                } else {
                    s = pow2_ceil(fmaxf(a, 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
                    q = e2m1_rt(fminf(fmaxf(div_pow2_exact(val, s), -6.0f), 6.0f));
                }
                val = q * s;
            }
            if (f.quant == 1) {
                if (e < len) pr[e] = (uint8_t) e4m3_code(q);
            } else {
                const uint32_t c = e2m1_code(q);
                const uint32_t hi = __shfl_down_sync(0xffffffffu, c, 1);
                if (e < len && (e & 1) == 0) pr[e >> 1] = (uint8_t) (c | (hi << 4));
            }
            if (e < len && (e & (g - 1)) == 0)
                pr[(f.quant == 1 ? len : len / 2) + (e >> (f.quant == 2 ? 4 : 5))] =
                    (uint8_t) (f.quant == 2 ? e4m3_code(s) : __float_as_uint(s) >> 23);
        }
        if (e < len) {
            if (dst != nullptr) dst[e] = f.dst_f16 ? __half_as_ushort(__float2half_rn(val)) : f2bf16(val);
            else if (!kPack) v[e] = val;
        }
    }
}

template <bool kPack, int kMaxJ = kFinMax>
__global__ void __launch_bounds__(kThreads) finish_kernel(float* x, int len, long long stride, Finish f) {
    const int v = (int) blockIdx.x;
    const int base_pos = f.pos_ptr != nullptr ? *f.pos_ptr : f.pos;
    const int pos = f.rd > 0 ? base_pos + (v / f.vpp) * f.pos_step : 0;
    uint16_t* dst = f.dst != nullptr ? f.dst + (long long) v * f.dst_stride : nullptr;
    if constexpr (kMaxJ <= 2) {
        finish_vec<kPack, kMaxJ>(x + (long long) v * stride, len, f, pos, dst, v);
    } else {
        finish_vec_stream<kPack>(x + (long long) v * stride, len, f, pos, dst, v);
    }
}

// Fast bit-exact in-place RoPE-only path (f.w == nullptr && f.quant == 0 && f.dst == nullptr && f.pdst == nullptr):
// touches only the rotated tail [len - f.rd, len) instead of reading/writing all `len` values (8x less traffic on d=512, rd=64).
__global__ void __launch_bounds__(kThreads) finish_rope_only_kernel(float* __restrict__ x, int n_vec, int len,
                                                                    long long stride, Finish f) {
    const uint32_t pairs = (uint32_t) (f.rd >> 1);
    const uint32_t idx = (uint32_t) blockIdx.x * (uint32_t) kThreads + (uint32_t) threadIdx.x;
    const uint32_t vec = ((pairs & (pairs - 1u)) == 0u) ? (idx >> (__ffs((int) pairs) - 1)) : (idx / pairs);
    if ((int) vec >= n_vec) return;
    const int i = (int) (idx - vec * pairs);
    const int base_pos = f.pos_ptr != nullptr ? *f.pos_ptr : f.pos;
    const uint32_t vpp = (uint32_t) max(1, f.vpp);
    const int qv = (vpp == 1u) ? (int) vec : (((vpp & (vpp - 1u)) == 0u) ? (int) (vec >> (__ffs((int) vpp) - 1)) : (int) (vec / vpp));
    const int pos = base_pos + qv * f.pos_step;
    const float ang = (float) pos * f.freqs[i];
    float sn, c;
    rope_sincosf(ang, sn, c);
    if (f.inverse) sn = -sn;
    float2* p = (float2*) (x + (long long) vec * stride + (len - f.rd) + 2 * i);
    const float2 v = *p;
    *p = make_float2(__fmaf_rn(v.x, c, -(v.y * sn)), __fmaf_rn(v.x, sn, v.y * c));
}

// Fast bit-exact in-place len == 512 path for optional RoPE + FP8 (quant == 1), zero stack frame/spills.
__global__ void __launch_bounds__(kThreads) finish_512_q1_kernel(float* __restrict__ x, long long stride, Finish f) {
    float* v = x + (long long) blockIdx.x * stride;
    float r[2];
    r[0] = v[threadIdx.x];
    r[1] = v[threadIdx.x + kThreads];
    if (f.rd > 0) {
        const int r0 = 512 - f.rd;
        const int base_pos = f.pos_ptr != nullptr ? *f.pos_ptr : f.pos;
        const int pos = base_pos + (int) (blockIdx.x / f.vpp) * f.pos_step;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = threadIdx.x + j * kThreads;
            const float other = __shfl_xor_sync(0xffffffffu, r[j], 1);
            if (e >= r0) {
                const int i = (e - r0) >> 1;
                const float ang = (float) pos * f.freqs[i];
                float sn, c;
                rope_sincosf(ang, sn, c);
                if (f.inverse) sn = -sn;
                if (((e - r0) & 1) == 0) r[j] = __fmaf_rn(r[j], c, -(other * sn));
                else r[j] = __fmaf_rn(other, sn, r[j] * c);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float a = warp_max(fabsf(r[j]));
        const float s = pow2_ceil(fmaxf(a, 1e-4f) * (1.0f / 448.0f));
        r[j] = fp8_rt(fminf(fmaxf(div_pow2_exact(r[j], s), -448.0f), 448.0f)) * s;
    }
    if (f.dst != nullptr && f.dst_f16) {
        uint16_t* d = f.dst + (long long) blockIdx.x * f.dst_stride;
        d[threadIdx.x] = __half_as_ushort(__float2half_rn(r[0]));
        d[threadIdx.x + kThreads] = __half_as_ushort(__float2half_rn(r[1]));
    } else {
        v[threadIdx.x] = r[0];
        v[threadIdx.x + kThreads] = r[1];
    }
}

// Batched-row equivalents of finish_rope_only_kernel / finish_512_q1_kernel (0-ULP bit-exact to finish_rows_kernel).
__global__ void __launch_bounds__(kThreads) finish_rows_rope_only_kernel(float* __restrict__ x, int n_vec, int len,
                                                                         long long stride, Finish f, FinishRows fr) {
    const uint32_t pairs = (uint32_t) (f.rd >> 1);
    const uint32_t idx = (uint32_t) blockIdx.x * (uint32_t) kThreads + (uint32_t) threadIdx.x;
    const uint32_t vec = ((pairs & (pairs - 1u)) == 0u) ? (idx >> (__ffs((int) pairs) - 1)) : (idx / pairs);
    if ((int) vec >= n_vec) return;
    const int i = (int) (idx - vec * pairs);
    const uint32_t vpp = (uint32_t) max(1, f.vpp);
    const int row = (vpp == 1u) ? (int) vec : (((vpp & (vpp - 1u)) == 0u) ? (int) (vec >> (__ffs((int) vpp) - 1)) : (int) (vec / vpp));
    const int pos = fr.pos_ptr != nullptr ? fr.pos_ptr[row] : fr.pos[row];
    const float ang = (float) pos * f.freqs[i];
    float sn, c;
    rope_sincosf(ang, sn, c);
    if (f.inverse) sn = -sn;
    float2* p = (float2*) (x + (long long) vec * stride + (len - f.rd) + 2 * i);
    const float2 v = *p;
    *p = make_float2(__fmaf_rn(v.x, c, -(v.y * sn)), __fmaf_rn(v.x, sn, v.y * c));
}

__global__ void __launch_bounds__(kThreads) finish_rows_512_q1_kernel(float* __restrict__ x, long long stride,
                                                                      Finish f, FinishRows fr) {
    float* v = x + (long long) blockIdx.x * stride;
    float r[2];
    r[0] = v[threadIdx.x];
    r[1] = v[threadIdx.x + kThreads];
    if (f.rd > 0) {
        const int r0 = 512 - f.rd;
        const int row = (int) blockIdx.x / f.vpp;
        const int pos = fr.pos_ptr != nullptr ? fr.pos_ptr[row] : fr.pos[row];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = threadIdx.x + j * kThreads;
            const float other = __shfl_xor_sync(0xffffffffu, r[j], 1);
            if (e >= r0) {
                const int i = (e - r0) >> 1;
                const float ang = (float) pos * f.freqs[i];
                float sn, c;
                rope_sincosf(ang, sn, c);
                if (f.inverse) sn = -sn;
                if (((e - r0) & 1) == 0) r[j] = __fmaf_rn(r[j], c, -(other * sn));
                else r[j] = __fmaf_rn(other, sn, r[j] * c);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float a = warp_max(fabsf(r[j]));
        const float s = pow2_ceil(fmaxf(a, 1e-4f) * (1.0f / 448.0f));
        r[j] = fp8_rt(fminf(fmaxf(div_pow2_exact(r[j], s), -448.0f), 448.0f)) * s;
    }
    v[threadIdx.x] = r[0];
    v[threadIdx.x + kThreads] = r[1];
}

template <bool kPack = false, int kMaxJ = kFinMax>
__global__ void __launch_bounds__(kThreads) finish_rows_kernel(float* x, int len, long long stride, Finish f,
                                                               FinishRows fr) {
    const int v = (int) blockIdx.x, row = v / f.vpp;
    const int pos = fr.pos_ptr != nullptr ? fr.pos_ptr[row] : fr.pos[row];
    uint16_t* dst = f.dst != nullptr ? f.dst + ((long long) fr.dst[row] * f.vpp + v % f.vpp) * f.dst_stride : nullptr;
    if constexpr (kMaxJ <= 2) {
        finish_vec<kPack, kMaxJ>(x + (long long) v * stride, len, f, pos, dst, v);
    } else {
        finish_vec_stream<kPack>(x + (long long) v * stride, len, f, pos, dst, v);
    }
}

// Wave S68-D1: 0-ULP packed FP4 (quant=2) / FP4p (quant=3) finish to per-slot destinations (+ optional d.mstage mirror).
__global__ void __launch_bounds__(kThreads) finish_rows_scatter_kernel(
    const float* __restrict__ x, int len, long long stride, Finish f, FinishScatter sc) {
    const int row = (int) blockIdx.x;
    uint8_t* pr = sc.pdst[row];
    if (pr == nullptr) return;
    uint8_t* spr = sc.stage_dst != nullptr ? (sc.stage_dst + (long long) row * sc.stage_stride) : nullptr;
    const int pos = sc.pos[row];
    const float* v = x + (long long) row * stride;
    float r[2];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int e = (int) threadIdx.x + j * kThreads;
        r[j] = e < len ? v[e] : 0.0f;
        ss += r[j] * r[j];
    }
    if (f.w != nullptr) {
        const float tot = block_sum(ss);
        const float inv = rsqrtf(tot / (float) len + f.eps);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = (int) threadIdx.x + j * kThreads;
            if (e < len) r[j] = r[j] * inv * f.w[e];
        }
    }
    if (f.rd > 0) {
        const int r0 = len - f.rd;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = (int) threadIdx.x + j * kThreads;
            const float other = __shfl_xor_sync(0xffffffffu, r[j], 1);
            if (e >= r0 && e < len) {
                const int i = (e - r0) >> 1;
                const float ang = (float) pos * f.freqs[i];
                float sn, c;
                rope_sincosf(ang, sn, c);
                if (f.inverse) sn = -sn;
                if (((e - r0) & 1) == 0) r[j] = r[j] * c - other * sn;
                else r[j] = other * sn + r[j] * c;
            }
        }
    }
    const int g = f.quant == 2 ? 16 : 32;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int e = (int) threadIdx.x + j * kThreads;
        float a = e < len ? fabsf(r[j]) : 0.0f;
        for (int o = g / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        float q = 0.0f, s = 1.0f;
        if (e < len) {
            if (f.quant == 2) {
                s = fp8_rt(fmaxf(a, 6.0f * 0.001953125f) * (1.0f / 6.0f));
                q = e2m1_rt(fminf(fmaxf(r[j] / s, -6.0f), 6.0f));
            } else {
                s = pow2_ceil(fmaxf(a, 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
                q = e2m1_rt(fminf(fmaxf(div_pow2_exact(r[j], s), -6.0f), 6.0f));
            }
        }
        const uint32_t c = e2m1_code(q);
        const uint32_t hi = __shfl_down_sync(0xffffffffu, c, 1);
        if (e < len && (e & 1) == 0) {
            const uint8_t pk = (uint8_t) (c | (hi << 4));
            pr[e >> 1] = pk;
            if (spr != nullptr) spr[e >> 1] = pk;
        }
        if (e < len && (e & (g - 1)) == 0) {
            const int si = (len / 2) + (e >> (f.quant == 2 ? 4 : 5));
            const uint8_t sb = (uint8_t) (f.quant == 2 ? e4m3_code(s) : (__float_as_uint(s) >> 23));
            pr[si] = sb;
            if (spr != nullptr) spr[si] = sb;
        }
    }
}

// ---------------------------------------------------------------- hyper-connections
__global__ void __launch_bounds__(kThreads) hc_mix_kernel(const float* __restrict__ h, const float* __restrict__ fn,
                                                          int hcdim, float eps, float* __restrict__ mixes) {
    const int m = blockIdx.x, t = blockIdx.y;
    const bool reuse_w = (gridDim.y > 1u);
    const float* w = fn + (size_t) m * hcdim;
    const float* x = h + (size_t) t * hcdim;
    float acc = 0.0f, ss = 0.0f;
    for (int k = threadIdx.x * 4; k < hcdim; k += kThreads * 4) {
        const float4 hv = *(const float4*) (x + k);
        const float4 wv = reuse_w ? ld_ca_f4(w + k) : ld_cs_f4(w + k);
        acc += hv.x * wv.x + hv.y * wv.y + hv.z * wv.z + hv.w * wv.w;
        ss += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    }
    acc = block_sum(acc);
    ss = block_sum(ss);
    if (threadIdx.x == 0) mixes[(size_t) t * 32 + m] = acc * rsqrtf(ss / (float) hcdim + eps);
}

// Cold hc != 4 Sinkhorn fallback isolated with __noinline__ using caller-provided SMEM (0 B stack, 0 spills).
__device__ __noinline__ void hc_split_generic(const float* mx, const float* __restrict__ scale,
                                              const float* __restrict__ base, int hc, int iters, float eps,
                                              float* comb, float* sm_c) {
    for (int j = 0; j < hc; ++j) {
        float m = -FLT_MAX;
        for (int k = 0; k < hc; ++k) {
            const float v = mx[2 * hc + j * hc + k] * scale[2] + base[2 * hc + j * hc + k];
            sm_c[j * 8 + k] = v;
            m = fmaxf(m, v);
        }
        float s = 0.0f;
        for (int k = 0; k < hc; ++k) {
            const float e = expf(sm_c[j * 8 + k] - m);
            sm_c[j * 8 + k] = e;
            s += e;
        }
        for (int k = 0; k < hc; ++k) sm_c[j * 8 + k] = sm_c[j * 8 + k] / s + eps;
    }
    for (int k = 0; k < hc; ++k) {
        float s = 0.0f;
        for (int j = 0; j < hc; ++j) s += sm_c[j * 8 + k];
        for (int j = 0; j < hc; ++j) sm_c[j * 8 + k] /= s + eps;
    }
    for (int it = 1; it < iters; ++it) {
        for (int j = 0; j < hc; ++j) {
            float s = 0.0f;
            for (int k = 0; k < hc; ++k) s += sm_c[j * 8 + k];
            for (int k = 0; k < hc; ++k) sm_c[j * 8 + k] /= s + eps;
        }
        for (int k = 0; k < hc; ++k) {
            float s = 0.0f;
            for (int j = 0; j < hc; ++j) s += sm_c[j * 8 + k];
            for (int j = 0; j < hc; ++j) sm_c[j * 8 + k] /= s + eps;
        }
    }
    for (int j = 0; j < hc; ++j)
        for (int k = 0; k < hc; ++k) comb[j * hc + k] = sm_c[j * 8 + k];
}

// a warp a token: lane j * hc + k holds comb[j][k] (kHc4=true: 0 B stack, 0 spills, fast __fdividef/__expf Sinkhorn).
template <bool kHc4>
__device__ __forceinline__ void hc_split_body(const float* mx, int t, int lane, const float* __restrict__ scale,
                                              const float* __restrict__ base, int hc, int iters, float eps, float* pre,
                                              float* post, float* comb) {
    pre += (size_t) t * 8;
    post += (size_t) t * 8;
    comb += (size_t) t * 64;
    if constexpr (kHc4) {
        if (lane < 4) {
            pre[lane] = fast_div_pos(1.0f, 1.0f + __expf(-(mx[lane] * scale[0] + base[lane]))) + eps;
            post[lane] = fast_div_pos(2.0f, 1.0f + __expf(-(mx[4 + lane] * scale[1] + base[4 + lane])));
        }
        const bool on = lane < 16;
        float c = on ? mx[8 + lane] * scale[2] + base[8 + lane] : -FLT_MAX;
        auto row_sum = [&](float v) {
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v + __shfl_xor_sync(0xffffffffu, v, 2);
        };
        auto col_sum = [&](float v) {
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            return v + __shfl_xor_sync(0xffffffffu, v, 8);
        };
        float m = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        c = on ? __expf(c - m) : 0.0f;
        c = fast_div_pos(c, row_sum(c)) + eps;
        c = on ? c : 0.0f;
        c = fast_div_pos(c, col_sum(c) + eps);
        for (int it = 1; it < iters; ++it) {
            c = fast_div_pos(c, row_sum(c) + eps);
            c = fast_div_pos(c, col_sum(c) + eps);
        }
        if (on) comb[lane] = c;
    } else {
        __shared__ float sm_c[64];
        if (lane < hc) {
            pre[lane] = 1.0f / (1.0f + expf(-(mx[lane] * scale[0] + base[lane]))) + eps;
            post[lane] = 2.0f / (1.0f + expf(-(mx[hc + lane] * scale[1] + base[hc + lane])));
        }
        if (lane == 0) hc_split_generic(mx, scale, base, hc, iters, eps, comb, sm_c);
    }
}
template <bool kHc4>
__global__ void hc_split_kernel(const float* __restrict__ mixes, const float* __restrict__ scale,
                                const float* __restrict__ base, int hc, int iters, float eps, float* pre, float* post,
                                float* comb) {
    const int t = blockIdx.x;
    hc_split_body<kHc4>(mixes + (size_t) t * 32, t, threadIdx.x, scale, base, hc, iters, eps, pre, post, comb);
}

// hc_mix_kernel with hc_split_kernel behind it: the block that finishes the token's last mix (an atomic count, reset by it) runs
// the split on warp 0 - the same arithmetic as the two launches, one launch less and no round trip through the launch gap
template <bool kHc4>
__global__ void __launch_bounds__(kThreads) hc_mix_split_kernel(const float* __restrict__ h, const float* __restrict__ fn,
                                                                int hcdim, float eps, float* mixes, unsigned* cnt,
                                                                const float* __restrict__ scale,
                                                                const float* __restrict__ base, int hc, int iters,
                                                                float hc_eps, float* pre, float* post, float* comb) {
    const int m = blockIdx.x, t = blockIdx.y;
    const float* w = fn + (size_t) m * hcdim;
    const float* x = h + (size_t) t * hcdim;
    float acc = 0.0f, ss = 0.0f;
    for (int k = threadIdx.x * 4; k < hcdim; k += kThreads * 4) {
        const float4 hv = *(const float4*) (x + k);
        const float4 wv = (kHc4 && gridDim.y > 1u) ? ld_ca_f4(w + k) : ld_cs_f4(w + k);
        acc += hv.x * wv.x + hv.y * wv.y + hv.z * wv.z + hv.w * wv.w;
        ss += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    }
    acc = block_sum(acc);
    ss = block_sum(ss);
    __shared__ unsigned last;
    __shared__ float smx[32];
    if (threadIdx.x == 0) {
        mixes[(size_t) t * 32 + m] = acc * rsqrtf(fast_div_pos(ss, (float) hcdim) + eps);
        __threadfence();
        last = atomicAdd(cnt + t, 1u) == gridDim.x - 1 ? 1u : 0u;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < 32) {
        const int n = gridDim.x;   // the mixes of the token (n_mix <= 32); read past the L1
        smx[threadIdx.x] = threadIdx.x < n ? *(const volatile float*) (mixes + (size_t) t * 32 + threadIdx.x) : 0.0f;
        __syncwarp();
        hc_split_body<kHc4>(smx, t, threadIdx.x, scale, base, hc, iters, hc_eps, pre, post, comb);
    }
    if (threadIdx.x == 0) cnt[t] = 0u;
}

template<bool kFP16>
__device__ __forceinline__ float hc_unpack16(uint16_t u) {
    if constexpr (kFP16) return __half2float(__ushort_as_half(u));
    return __int_as_float((int) ((unsigned) u << 16));
}

template<bool kFP16>
__global__ void __launch_bounds__(kThreads) hc_mix_16_kernel(const float* __restrict__ h, const uint16_t* __restrict__ fn,
                                                             int hcdim, float eps, float* __restrict__ mixes) {
    const int m = blockIdx.x, t = blockIdx.y;
    const bool reuse_w = (gridDim.y > 1u);
    const uint16_t* w = fn + (size_t) m * hcdim;
    const float* x = h + (size_t) t * hcdim;
    float acc = 0.0f, ss = 0.0f;
    for (int k = threadIdx.x * 4; k < hcdim; k += kThreads * 4) {
        const float4 hv = *(const float4*) (x + k);
        const ushort4 wv = reuse_w ? ld_ca_us4(w + k) : ld_cs_us4(w + k);
        acc += hv.x * hc_unpack16<kFP16>(wv.x) + hv.y * hc_unpack16<kFP16>(wv.y) +
               hv.z * hc_unpack16<kFP16>(wv.z) + hv.w * hc_unpack16<kFP16>(wv.w);
        ss += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    }
    acc = block_sum(acc);
    ss = block_sum(ss);
    if (threadIdx.x == 0) mixes[(size_t) t * 32 + m] = acc * rsqrtf(ss / (float) hcdim + eps);
}

template<bool kFP16, bool kHc4>
__global__ void __launch_bounds__(kThreads) hc_mix_split_16_kernel(const float* __restrict__ h,
                                                                   const uint16_t* __restrict__ fn,
                                                                   int hcdim, float eps, float* mixes, unsigned* cnt,
                                                                   const float* __restrict__ scale,
                                                                   const float* __restrict__ base, int hc, int iters,
                                                                   float hc_eps, float* pre, float* post, float* comb) {
    const int m = blockIdx.x, t = blockIdx.y;
    const uint16_t* w = fn + (size_t) m * hcdim;
    const float* x = h + (size_t) t * hcdim;
    float acc = 0.0f, ss = 0.0f;
    for (int k = threadIdx.x * 4; k < hcdim; k += kThreads * 4) {
        const float4 hv = *(const float4*) (x + k);
        const ushort4 wv = (kHc4 && gridDim.y > 1u) ? ld_ca_us4(w + k) : ld_cs_us4(w + k);
        acc += hv.x * hc_unpack16<kFP16>(wv.x) + hv.y * hc_unpack16<kFP16>(wv.y) +
               hv.z * hc_unpack16<kFP16>(wv.z) + hv.w * hc_unpack16<kFP16>(wv.w);
        ss += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    }
    acc = block_sum(acc);
    ss = block_sum(ss);
    __shared__ unsigned last;
    __shared__ float smx[32];
    if (threadIdx.x == 0) {
        mixes[(size_t) t * 32 + m] = acc * rsqrtf(fast_div_pos(ss, (float) hcdim) + eps);
        __threadfence();
        last = atomicAdd(cnt + t, 1u) == gridDim.x - 1 ? 1u : 0u;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < 32) {
        const int n = gridDim.x;
        smx[threadIdx.x] = threadIdx.x < n ? *(const volatile float*) (mixes + (size_t) t * 32 + threadIdx.x) : 0.0f;
        __syncwarp();
        hc_split_body<kHc4>(smx, t, threadIdx.x, scale, base, hc, iters, hc_eps, pre, post, comb);
    }
    if (threadIdx.x == 0) cnt[t] = 0u;
}

// Wave S40-A: Single-read SMEM-tiled 1-CTA/token mHC mix & mix-split (n_mix=24, hc=4, 256 threads = 8 warps x 3 outputs).
// Cuts HBM2 reads of 81.9 KB/token h by 24x (saves 4.63 TB/30K prefill & 9.6 GB/step at T=64), 0 atomics, 0 spills, 0 B stack!
template<bool kFP16, bool kDoSplit>
__global__ void __launch_bounds__(256, 4) hc_mix_16_1cta_kernel(
    const float* __restrict__ h, const uint16_t* __restrict__ fn, int hcdim, float eps,
    float* __restrict__ mixes, const float* __restrict__ scale, const float* __restrict__ base,
    int iters, float hc_eps, float* __restrict__ pre, float* __restrict__ post, float* __restrict__ comb) {
    constexpr int kTile4 = 512;  // 512 float4 = 2048 floats = 8 KiB SMEM (10 tiles for hcdim=20480)
    __shared__ float4 s_h[kTile4];
    __shared__ float s_wsum[8];
    __shared__ float smx[32];

    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n4 = hcdim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(h + (size_t) t * hcdim);

    const int m0 = wid * 3;
    const uint16_t* w0 = fn + (size_t) (m0 + 0) * hcdim;
    const uint16_t* w1 = fn + (size_t) (m0 + 1) * hcdim;
    const uint16_t* w2 = fn + (size_t) (m0 + 2) * hcdim;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, ss = 0.0f;
    for (int base4 = 0; base4 < n4; base4 += kTile4) {
        const int lim = (n4 - base4 < kTile4) ? (n4 - base4) : kTile4;
        // All 256 threads cooperatively load 512 float4s ONCE from HBM2 into SMEM + accumulate ss ONCE!
        for (int i = tid; i < lim; i += 256) {
            const float4 hv = __ldg(x4 + base4 + i);
            s_h[i] = hv;
            ss += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
        }
        __syncthreads();
        // Each of the 8 warps computes its 3 outputs reading h from 12 TB/s SMEM and fn from Volta 6 MB L2!
        for (int i = lane; i < lim; i += 32) {
            const float4 hv = s_h[i];
            const int k = (base4 + i) << 2;
            const ushort4 u0 = ld_ca_us4(w0 + k);
            a0 += hv.x * hc_unpack16<kFP16>(u0.x) + hv.y * hc_unpack16<kFP16>(u0.y) +
                  hv.z * hc_unpack16<kFP16>(u0.z) + hv.w * hc_unpack16<kFP16>(u0.w);
            const ushort4 u1 = ld_ca_us4(w1 + k);
            a1 += hv.x * hc_unpack16<kFP16>(u1.x) + hv.y * hc_unpack16<kFP16>(u1.y) +
                  hv.z * hc_unpack16<kFP16>(u1.z) + hv.w * hc_unpack16<kFP16>(u1.w);
            const ushort4 u2 = ld_ca_us4(w2 + k);
            a2 += hv.x * hc_unpack16<kFP16>(u2.x) + hv.y * hc_unpack16<kFP16>(u2.y) +
                  hv.z * hc_unpack16<kFP16>(u2.z) + hv.w * hc_unpack16<kFP16>(u2.w);
        }
        __syncthreads();
    }

    // Reduce ss across 8 warps
    ss = warp_sum(ss);
    if (lane == 0) s_wsum[wid] = ss;
    // Reduce each warp's 3 dot products (no cross-warp communication needed!)
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    a2 = warp_sum(a2);
    __syncthreads();
    if (wid == 0 && lane < 8) {
        float s = s_wsum[lane];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffu, s, o);
        if (lane == 0) s_wsum[0] = rsqrtf(fast_div_pos(s, (float) hcdim) + eps);
    }
    __syncthreads();
    const float inv = s_wsum[0];
    if (lane == 0) {
        const float v0 = a0 * inv, v1 = a1 * inv, v2 = a2 * inv;
        smx[m0 + 0] = v0; smx[m0 + 1] = v1; smx[m0 + 2] = v2;
        if (mixes != nullptr) {
            mixes[(size_t) t * 32 + m0 + 0] = v0;
            mixes[(size_t) t * 32 + m0 + 1] = v1;
            mixes[(size_t) t * 32 + m0 + 2] = v2;
        }
    }
    if constexpr (kDoSplit) {
        __syncthreads();
        if (tid < 32) {
            if (tid >= 24) smx[tid] = 0.0f;
            __syncwarp();
            hc_split_body<true>(smx, t, tid, scale, base, 4, iters, hc_eps, pre, post, comb);
        }
    }
}

__global__ void __launch_bounds__(kThreads) fp16_to_f32_kernel(const uint16_t* __restrict__ src,
                                                               float* __restrict__ dst, size_t n) {
    const size_t i = (size_t) blockIdx.x * kThreads + threadIdx.x;
    if (i < n) dst[i] = __half2float(__ushort_as_half(src[i]));
}

__global__ void __launch_bounds__(1024) hc_pre_norm_kernel(const float* __restrict__ h, const float* __restrict__ mix,
                                                           const float* __restrict__ w, int dim, int hc, float eps,
                                                           float* __restrict__ x) {
    const int t = blockIdx.x;
    h += (size_t) t * hc * dim;
    mix += (size_t) t * 8;
    x += (size_t) t * dim;
    // Compile-time indexed r[8] keeps all 8 accumulators in registers (0 B stack, 0 spills).
    float r[8];
    float ss = 0.0f;
    if (hc == 4) {
        const float m0 = mix[0], m1 = mix[1], m2 = mix[2], m3 = mix[3];
        const int dim4 = dim >> 2;
        if ((dim & 3) == 0 && (((uintptr_t) h & 15u) == 0u) && (((uintptr_t) x & 15u) == 0u) &&
            (w == nullptr || (((uintptr_t) w & 15u) == 0u)) && dim4 <= 2048) {
            // Wave S31: Vectorized 128-bit streaming loads (ld_cs_f4) -> 4x fewer LDG instructions, 0 L1/L2 pollution, 0-ULP!
            const float4* h0 = reinterpret_cast<const float4*>(h);
            const float4* h1 = reinterpret_cast<const float4*>(h + (size_t) dim);
            const float4* h2 = reinterpret_cast<const float4*>(h + (size_t) 2 * dim);
            const float4* h3 = reinterpret_cast<const float4*>(h + (size_t) 3 * dim);
            float4 r4[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int e4 = (int) threadIdx.x + j * 1024;
                if (e4 < dim4) {
                    const float4 a0 = ld_cs_f4(h0 + e4);
                    const float4 a1 = ld_cs_f4(h1 + e4);
                    const float4 a2 = ld_cs_f4(h2 + e4);
                    const float4 a3 = ld_cs_f4(h3 + e4);
                    const float4 c = make_float4(
                        m0 * a0.x + m1 * a1.x + m2 * a2.x + m3 * a3.x,
                        m0 * a0.y + m1 * a1.y + m2 * a2.y + m3 * a3.y,
                        m0 * a0.z + m1 * a1.z + m2 * a2.z + m3 * a3.z,
                        m0 * a0.w + m1 * a1.w + m2 * a2.w + m3 * a3.w);
                    r4[j] = c;
                    ss += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
                }
            }
            const float inv = rsqrtf(block_sum(ss) / (float) dim + eps);
            float4* x4 = reinterpret_cast<float4*>(x);
            const float4* w4 = reinterpret_cast<const float4*>(w);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int e4 = (int) threadIdx.x + j * 1024;
                if (e4 < dim4) {
                    float4 o = r4[j];
                    if (w4 != nullptr) {
                        const float4 ww = __ldg(w4 + e4);
                        o = make_float4(o.x * inv * ww.x, o.y * inv * ww.y, o.z * inv * ww.z, o.w * inv * ww.w);
                    }
                    x4[e4] = o;
                }
            }
            return;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int e = (int) threadIdx.x + j * 1024;
            if (e < dim) {
                const float a = m0 * ld_cs_f32(h + e) + m1 * ld_cs_f32(h + (size_t) dim + e) +
                                m2 * ld_cs_f32(h + (size_t) 2 * dim + e) + m3 * ld_cs_f32(h + (size_t) 3 * dim + e);
                r[j] = a;
                ss += a * a;
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int e = (int) threadIdx.x + j * 1024;
            if (e < dim) {
                float a = 0.0f;
                for (int s = 0; s < hc; ++s) a += mix[s] * h[(size_t) s * dim + e];
                r[j] = a;
                ss += a * a;
            }
        }
    }
    const float inv = rsqrtf(block_sum(ss) / (float) dim + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int e = (int) threadIdx.x + j * 1024;
        if (e < dim) x[e] = w != nullptr ? r[j] * inv * w[e] : r[j];
    }
}

__global__ void hc_post_kernel(const float* __restrict__ y, const float* __restrict__ res,
                               const float* __restrict__ post, const float* __restrict__ comb, int dim, int hc,
                               float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= dim * hc) return;
    const int k = i / dim, e = i - k * dim;
    const float* r = res + (size_t) t * hc * dim;
    float a = post[(size_t) t * 8 + k] * y[(size_t) t * dim + e];
    for (int j = 0; j < hc; ++j) a += comb[(size_t) t * 64 + j * hc + k] * r[(size_t) j * dim + e];
    out[(size_t) t * hc * dim + i] = a;
}

// Wave S39-D: Single-read 128-bit float4 4-stream hc_post_f4_hc4_kernel (16x fewer memory transactions, 0-ULP, 0 spills).
__global__ void __launch_bounds__(kThreads) hc_post_f4_hc4_kernel(
    const float* __restrict__ y, const float* __restrict__ res,
    const float* __restrict__ post, const float* __restrict__ comb, int dim4, float* __restrict__ out) {
    const int e4 = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    if (e4 >= dim4) return;
    const float4 y4 = __ldg(reinterpret_cast<const float4*>(y) + (size_t) t * dim4 + e4);
    const float4* r4 = reinterpret_cast<const float4*>(res) + (size_t) t * 4 * dim4 + e4;
    const float4 r0 = __ldg(r4);
    const float4 r1 = __ldg(r4 + dim4);
    const float4 r2 = __ldg(r4 + 2 * dim4);
    const float4 r3 = __ldg(r4 + 3 * dim4);
    const float* pp = post + (size_t) t * 8;
    const float* cc = comb + (size_t) t * 64;
    float4* o4 = reinterpret_cast<float4*>(out) + (size_t) t * 4 * dim4 + e4;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float pk = __ldg(pp + k);
        const float c0 = __ldg(cc + 0 * 4 + k);
        const float c1 = __ldg(cc + 1 * 4 + k);
        const float c2 = __ldg(cc + 2 * 4 + k);
        const float c3 = __ldg(cc + 3 * 4 + k);
        float4 a = make_float4(pk * y4.x, pk * y4.y, pk * y4.z, pk * y4.w);
        a.x += c0 * r0.x; a.y += c0 * r0.y; a.z += c0 * r0.z; a.w += c0 * r0.w;
        a.x += c1 * r1.x; a.y += c1 * r1.y; a.z += c1 * r1.z; a.w += c1 * r1.w;
        a.x += c2 * r2.x; a.y += c2 * r2.y; a.z += c2 * r2.z; a.w += c2 * r2.w;
        a.x += c3 * r3.x; a.y += c3 * r3.y; a.z += c3 * r3.z; a.w += c3 * r3.w;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(o4 + (size_t) k * dim4), "f"(a.x), "f"(a.y), "f"(a.z), "f"(a.w) : "memory");
#else
        o4[(size_t) k * dim4] = a;
#endif
    }
}

// ---------------------------------------------------------------- gemv over F16 weights, a warp a row
__global__ void __launch_bounds__(kThreads) gemv_f16_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x,
                                                            int n, int k, float alpha, float* __restrict__ y) {
    const int row = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, t = blockIdx.y;
    if (row >= n) return;
    const uint16_t* w = W + (size_t) row * k;
    const float* xv = x + (size_t) t * k;
    const bool reuse_w = (gridDim.y > 1u);
    float acc = 0.0f;
    for (int c = lane * 8; c < k; c += 32 * 8) {
        const uint4 q = reuse_w ? ld_ca_u4(w + c) : ld_cs_u4(w + c);
        const __half2* hp = (const __half2*) &q;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(hp[i]);
            acc += f.x * xv[c + 2 * i] + f.y * xv[c + 2 * i + 1];
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t) t * n + row] = alpha * acc;
}
// ... for T activations (rows ldx apart, 16-byte aligned; outputs ldy apart), kRowsT of them a block (grid y): each
// weight row read once for the block's activations, theirs in float4s - each activation's sum gemv_f16_kernel's (the
// same products in the same order), so its bits too.  (A block for all of them, 16 at most, was slower than a launch
// a token: its accumulators and guards kept the loop from unrolling - 66 against 29 us at 5 tokens on an RTX 5060 Ti,
// this 9)
constexpr int kRowsT = 2;
__global__ void __launch_bounds__(kThreads) gemv_f16_rows_kernel(const uint16_t* __restrict__ W,
                                                                 const float* __restrict__ x, size_t ldx, int n, int k,
                                                                 int T, float alpha, float* __restrict__ y, size_t ldy) {
    const int row = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int t0 = blockIdx.y * kRowsT, nt = min(kRowsT, T - t0);
    if (row >= n) return;
    const uint16_t* w = W + (size_t) row * k;
    float acc[kRowsT];
#pragma unroll
    for (int t = 0; t < kRowsT; ++t) acc[t] = 0.0f;
    const bool reuse_w = (gridDim.y > 1u);
    for (int c = lane * 8; c < k; c += 32 * 8) {
        const uint4 q = reuse_w ? ld_ca_u4(w + c) : ld_cs_u4(w + c);
        const __half2* hp = (const __half2*) &q;
        float xv[kRowsT][8];
#pragma unroll
        for (int t = 0; t < kRowsT; ++t)
            if (t < nt) {
                const float* xp = x + (size_t) (t0 + t) * ldx + c;
                const float4 a = *(const float4*) xp, b = *(const float4*) (xp + 4);
                xv[t][0] = a.x, xv[t][1] = a.y, xv[t][2] = a.z, xv[t][3] = a.w;
                xv[t][4] = b.x, xv[t][5] = b.y, xv[t][6] = b.z, xv[t][7] = b.w;
            }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(hp[i]);
#pragma unroll
            for (int t = 0; t < kRowsT; ++t)
                if (t < nt) acc[t] += f.x * xv[t][2 * i] + f.y * xv[t][2 * i + 1];
        }
    }
#pragma unroll
    for (int t = 0; t < kRowsT; ++t)
        if (t < nt) {
            const float a = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) (t0 + t) * ldy + row] = alpha * a;
        }
}

// Split-K narrow FP16 GEMV (1 CTA = 8 warps cooperating on 1 output row x KT tokens): fills 32..64 SMs on narrow
// n <= 64 projections (e.g. indexer i_wproj 32x5120) instead of 4 CTAs; 0 spills, FP32 accumulation.
template <int KT>
__global__ void __launch_bounds__(kThreads) gemv_f16_rows_sk_kernel(
    const uint16_t* __restrict__ W, const float* __restrict__ x, size_t ldx, int n, int k,
    int T, float alpha, float* __restrict__ y, size_t ldy) {
    const int row = (int) blockIdx.x;
    if (row >= n) return;
    const int t0 = (int) blockIdx.y * KT;
    const int nt = min(KT, T - t0);
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const uint16_t* w = W + (size_t) row * k;
    const bool reuse_w = (gridDim.y > 1u);

    float acc[KT];
#pragma unroll
    for (int t = 0; t < KT; ++t) acc[t] = 0.0f;

    for (int c = tid * 8; c < k; c += kThreads * 8) {
        const uint4 q = reuse_w ? __ldg(reinterpret_cast<const uint4*>(w + c)) : ld_cs_u4(w + c);
        const __half2* hp = reinterpret_cast<const __half2*>(&q);
        float2 f[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) f[i] = __half22float2(hp[i]);
#pragma unroll
        for (int t = 0; t < KT; ++t) {
            if (t < nt) {
                const float* xp = x + (size_t) (t0 + t) * ldx + c;
                const float4 a = __ldg(reinterpret_cast<const float4*>(xp));
                const float4 b = __ldg(reinterpret_cast<const float4*>(xp + 4));
                acc[t] += f[0].x * a.x + f[0].y * a.y + f[1].x * a.z + f[1].y * a.w
                        + f[2].x * b.x + f[2].y * b.y + f[3].x * b.z + f[3].y * b.w;
            }
        }
    }

    __shared__ float sm_red[KT][8];
#pragma unroll
    for (int t = 0; t < KT; ++t) {
        const float ws = warp_sum(acc[t]);
        if (lane == 0) sm_red[t][wid] = ws;
    }
    __syncthreads();
    if (tid < nt) {
        float s = 0.0f;
#pragma unroll
        for (int ww = 0; ww < 8; ++ww) s += sm_red[tid][ww];
        y[(size_t) (t0 + tid) * ldy + row] = alpha * s;
    }
}

// ---------------------------------------------------------------- gemv over F32 weights, a warp a row (the router)
__global__ void __launch_bounds__(kThreads) gemv_f32_kernel(const float* __restrict__ W, const float* __restrict__ x,
                                                            int n, int k, float* __restrict__ y, int ldy) {
    const int row = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, t = blockIdx.y;
    if (row >= n) return;
    const float4* w = (const float4*) (W + (size_t) row * k);
    const float4* xv = (const float4*) (x + (size_t) t * k);
    const bool reuse_w = (gridDim.y > 1u);
    float acc = 0.0f;
    for (int c = lane; c < k / 4; c += 32) {
        const float4 a = reuse_w ? ld_ca_f4(w + c) : ld_cs_f4(w + c), b = xv[c];
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
        acc = fmaf(a.z, b.z, acc);
        acc = fmaf(a.w, b.w, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t) t * ldy + row] = acc;
}

// ---------------------------------------------------------------- gemv over BF16 weights with exact F32 accumulation (DS4_GATE_BF16=1)
__global__ void __launch_bounds__(kThreads) gemv_bf16_f32_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x,
                                                                 int n, int k, float* __restrict__ y, int ldy) {
    const int row = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, t = blockIdx.y;
    if (row >= n) return;
    const uint2* w = (const uint2*) (W + (size_t) row * k);
    const float4* xv = (const float4*) (x + (size_t) t * k);
    const bool reuse_w = (gridDim.y > 1u);
    float acc = 0.0f;
    for (int c = lane; c < k / 4; c += 32) {
        const uint2 q = reuse_w ? ld_ca_u2(w + c) : ld_cs_u2(w + c);
        const float4 b = xv[c];
        acc = fmaf(__uint_as_float(q.x << 16), b.x, acc);
        acc = fmaf(__uint_as_float(q.x & 0xffff0000u), b.y, acc);
        acc = fmaf(__uint_as_float(q.y << 16), b.z, acc);
        acc = fmaf(__uint_as_float(q.y & 0xffff0000u), b.w, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t) t * ldy + row] = acc;
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
// Zero-barrier register-blocked router GEMV (0-ULP bitwise identical to 1x1 fmaf + warp_sum order; 0 SMEM, 0 spills).
// Each warp computes R_WARP output rows x TILE_T tokens, streaming W via ld.global.cs and caching x in L1/L2 via __ldg.
template <int R_WARP, int TILE_T, bool IS_BF16>
__global__ void __launch_bounds__(256) gemv_regblock_kernel(
    const void* __restrict__ W_raw, const float* __restrict__ x,
    int n, int k, int T, float* __restrict__ y, int ldy) {
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = ((int) blockIdx.x * 8 + wp) * R_WARP;
    if (r0 >= n) return;
    const int t0 = (int) blockIdx.y * TILE_T;
    const int nt = min(TILE_T, T - t0);
    const int k4 = k >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[R_WARP][TILE_T];
#pragma unroll
    for (int r = 0; r < R_WARP; ++r)
#pragma unroll
        for (int t = 0; t < TILE_T; ++t) acc[r][t] = 0.0f;

    if (r0 + R_WARP <= n && nt == TILE_T) {
        for (int c = lane; c < k4; c += 32) {
            float4 bx[TILE_T];
#pragma unroll
            for (int t = 0; t < TILE_T; ++t) bx[t] = __ldg(x4 + (size_t) (t0 + t) * k4 + c);
#pragma unroll
            for (int r = 0; r < R_WARP; ++r) {
                if constexpr (!IS_BF16) {
                    const float4 a = ld_cs_f4(reinterpret_cast<const float*>(W_raw) + (size_t) (r0 + r) * k + (c << 2));
#pragma unroll
                    for (int t = 0; t < TILE_T; ++t) {
                        acc[r][t] = fmaf(a.x, bx[t].x, acc[r][t]);
                        acc[r][t] = fmaf(a.y, bx[t].y, acc[r][t]);
                        acc[r][t] = fmaf(a.z, bx[t].z, acc[r][t]);
                        acc[r][t] = fmaf(a.w, bx[t].w, acc[r][t]);
                    }
                } else {
                    const uint2 q = ld_cs_u2(reinterpret_cast<const uint16_t*>(W_raw) + (size_t) (r0 + r) * k + (c << 2));
                    const float w0 = __uint_as_float(q.x << 16);
                    const float w1 = __uint_as_float(q.x & 0xffff0000u);
                    const float w2 = __uint_as_float(q.y << 16);
                    const float w3 = __uint_as_float(q.y & 0xffff0000u);
#pragma unroll
                    for (int t = 0; t < TILE_T; ++t) {
                        acc[r][t] = fmaf(w0, bx[t].x, acc[r][t]);
                        acc[r][t] = fmaf(w1, bx[t].y, acc[r][t]);
                        acc[r][t] = fmaf(w2, bx[t].z, acc[r][t]);
                        acc[r][t] = fmaf(w3, bx[t].w, acc[r][t]);
                    }
                }
            }
        }
    } else {
        for (int c = lane; c < k4; c += 32) {
            float4 bx[TILE_T];
#pragma unroll
            for (int t = 0; t < TILE_T; ++t)
                if (t < nt) bx[t] = __ldg(x4 + (size_t) (t0 + t) * k4 + c);
#pragma unroll
            for (int r = 0; r < R_WARP; ++r) {
                if (r0 + r < n) {
                    if constexpr (!IS_BF16) {
                        const float4 a = ld_cs_f4(reinterpret_cast<const float*>(W_raw) + (size_t) (r0 + r) * k + (c << 2));
#pragma unroll
                        for (int t = 0; t < TILE_T; ++t)
                            if (t < nt) {
                                acc[r][t] = fmaf(a.x, bx[t].x, acc[r][t]);
                                acc[r][t] = fmaf(a.y, bx[t].y, acc[r][t]);
                                acc[r][t] = fmaf(a.z, bx[t].z, acc[r][t]);
                                acc[r][t] = fmaf(a.w, bx[t].w, acc[r][t]);
                            }
                    } else {
                        const uint2 q = ld_cs_u2(reinterpret_cast<const uint16_t*>(W_raw) + (size_t) (r0 + r) * k + (c << 2));
                        const float w0 = __uint_as_float(q.x << 16);
                        const float w1 = __uint_as_float(q.x & 0xffff0000u);
                        const float w2 = __uint_as_float(q.y << 16);
                        const float w3 = __uint_as_float(q.y & 0xffff0000u);
#pragma unroll
                        for (int t = 0; t < TILE_T; ++t)
                            if (t < nt) {
                                acc[r][t] = fmaf(w0, bx[t].x, acc[r][t]);
                                acc[r][t] = fmaf(w1, bx[t].y, acc[r][t]);
                                acc[r][t] = fmaf(w2, bx[t].z, acc[r][t]);
                                acc[r][t] = fmaf(w3, bx[t].w, acc[r][t]);
                            }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R_WARP; ++r) {
        if (r0 + r < n) {
#pragma unroll
            for (int t = 0; t < TILE_T; ++t) {
                if (t < nt) {
                    const float v = warp_sum(acc[r][t]);
                    if (lane == 0) y[(size_t) (t0 + t) * ldy + (r0 + r)] = v;
                }
            }
        }
    }
}

// W-first register-blocked router GEMV (loads R_WARP rows of W first, streams x one token at a time; optimal for 4x8 BF16 T>=96 and 1x4 F32 T=5..15).
template <int R_WARP, int TILE_T, bool IS_BF16>
__global__ void __launch_bounds__(256) gemv_wfirst_kernel(
    const void* __restrict__ W_raw, const float* __restrict__ x,
    int n, int k, int T, float* __restrict__ y, int ldy) {
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = ((int) blockIdx.x * 8 + wp) * R_WARP;
    if (r0 >= n) return;
    const int t0 = (int) blockIdx.y * TILE_T;
    const int nt = min(TILE_T, T - t0);
    const int k4 = k >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[R_WARP][TILE_T];
#pragma unroll
    for (int r = 0; r < R_WARP; ++r)
#pragma unroll
        for (int t = 0; t < TILE_T; ++t) acc[r][t] = 0.0f;

    if (r0 + R_WARP <= n && nt == TILE_T) {
        for (int c = lane; c < k4; c += 32) {
            float4 wv[R_WARP];
#pragma unroll
            for (int r = 0; r < R_WARP; ++r) {
                if constexpr (!IS_BF16) {
                    wv[r] = ld_cs_f4(reinterpret_cast<const float*>(W_raw) + (size_t) (r0 + r) * k + (c << 2));
                } else {
                    const uint2 q = ld_cs_u2(reinterpret_cast<const uint16_t*>(W_raw) + (size_t) (r0 + r) * k + (c << 2));
                    wv[r].x = __uint_as_float(q.x << 16);
                    wv[r].y = __uint_as_float(q.x & 0xffff0000u);
                    wv[r].z = __uint_as_float(q.y << 16);
                    wv[r].w = __uint_as_float(q.y & 0xffff0000u);
                }
            }
#pragma unroll
            for (int t = 0; t < TILE_T; ++t) {
                const float4 bx = __ldg(x4 + (size_t) (t0 + t) * k4 + c);
#pragma unroll
                for (int r = 0; r < R_WARP; ++r) {
                    acc[r][t] = fmaf(wv[r].x, bx.x, acc[r][t]);
                    acc[r][t] = fmaf(wv[r].y, bx.y, acc[r][t]);
                    acc[r][t] = fmaf(wv[r].z, bx.z, acc[r][t]);
                    acc[r][t] = fmaf(wv[r].w, bx.w, acc[r][t]);
                }
            }
        }
    } else {
        for (int c = lane; c < k4; c += 32) {
            float4 wv[R_WARP];
#pragma unroll
            for (int r = 0; r < R_WARP; ++r) {
                if (r0 + r < n) {
                    if constexpr (!IS_BF16) {
                        wv[r] = ld_cs_f4(reinterpret_cast<const float*>(W_raw) + (size_t) (r0 + r) * k + (c << 2));
                    } else {
                        const uint2 q = ld_cs_u2(reinterpret_cast<const uint16_t*>(W_raw) + (size_t) (r0 + r) * k + (c << 2));
                        wv[r].x = __uint_as_float(q.x << 16);
                        wv[r].y = __uint_as_float(q.x & 0xffff0000u);
                        wv[r].z = __uint_as_float(q.y << 16);
                        wv[r].w = __uint_as_float(q.y & 0xffff0000u);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < TILE_T; ++t) {
                if (t < nt) {
                    const float4 bx = __ldg(x4 + (size_t) (t0 + t) * k4 + c);
#pragma unroll
                    for (int r = 0; r < R_WARP; ++r) {
                        if (r0 + r < n) {
                            acc[r][t] = fmaf(wv[r].x, bx.x, acc[r][t]);
                            acc[r][t] = fmaf(wv[r].y, bx.y, acc[r][t]);
                            acc[r][t] = fmaf(wv[r].z, bx.z, acc[r][t]);
                            acc[r][t] = fmaf(wv[r].w, bx.w, acc[r][t]);
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R_WARP; ++r) {
        if (r0 + r < n) {
#pragma unroll
            for (int t = 0; t < TILE_T; ++t) {
                if (t < nt) {
                    const float v = warp_sum(acc[r][t]);
                    if (lane == 0) y[(size_t) (t0 + t) * ldy + (r0 + r)] = v;
                }
            }
        }
    }
}
#endif

__global__ void __launch_bounds__(kThreads) bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst,
                                                               size_t n) {
    const size_t n4 = n / 4;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint2 q = ((const uint2*) src)[i];
        float4 o;
        o.x = __uint_as_float(q.x << 16);
        o.y = __uint_as_float(q.x & 0xffff0000u);
        o.z = __uint_as_float(q.y << 16);
        o.w = __uint_as_float(q.y & 0xffff0000u);
        ((float4*) dst)[i] = o;
    }
    if (blockIdx.x == 0) {
        const size_t base = n4 * 4 + threadIdx.x;
        if (base < n) dst[base] = __uint_as_float((uint32_t) src[base] << 16);
    }
}

// Wave S47-A: 128-bit vectorized BF16 -> FP16 (8 elements/thread via uint4 load/store).
__global__ void __launch_bounds__(kThreads) bf16_to_f16_kernel(const uint16_t* __restrict__ src,
                                                               uint16_t* __restrict__ dst, size_t n) {
    const size_t n8 = n / 8;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 q = ((const uint4*) src)[i];
        auto pack2 = [](uint32_t pair) -> uint32_t {
            const float f0 = __uint_as_float(pair << 16);
            const float f1 = __uint_as_float(pair & 0xffff0000u);
            const __half2 h2 = __floats2half2_rn(f0, f1);
            return *reinterpret_cast<const uint32_t*>(&h2);
        };
        ((uint4*) dst)[i] = make_uint4(pack2(q.x), pack2(q.y), pack2(q.z), pack2(q.w));
    }
    if (blockIdx.x == 0) {
        const size_t base = n8 * 8 + threadIdx.x;
        if (base < n) dst[base] = __half_as_ushort(__float2half_rn(__uint_as_float((uint32_t) src[base] << 16)));
    }
}

// Wave S47-A: 128-bit float4 Mary & Mikaitis 2-word FP16 residual x_lo = fp16(x - float(x_hi)).
__global__ void __launch_bounds__(kThreads) f32_f16_residual_f4_kernel(const float* __restrict__ x,
                                                                       const uint16_t* __restrict__ x_hi,
                                                                       uint16_t* __restrict__ x_lo, size_t n) {
    const size_t n4 = n / 4;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const float4 xv = ((const float4*) x)[i];
        const uint2 hv = ((const uint2*) x_hi)[i];
        const float2 h01 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
        const float2 h23 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
        const __half2 r01 = __floats2half2_rn(xv.x - h01.x, xv.y - h01.y);
        const __half2 r23 = __floats2half2_rn(xv.z - h23.x, xv.w - h23.y);
        ((uint2*) x_lo)[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&r01),
                                        *reinterpret_cast<const uint32_t*>(&r23));
    }
    if (blockIdx.x == 0) {
        const size_t base = n4 * 4 + threadIdx.x;
        if (base < n) {
            const float hi = __half2float(__ushort_as_half(x_hi[base]));
            x_lo[base] = __half_as_ushort(__float2half_rn(x[base] - hi));
        }
    }
}

// Wave S47-A: 128-bit float4 Mary & Mikaitis 2-word FP16 split w -> (w_hi, w_lo).
__global__ void __launch_bounds__(kThreads) f32_split_2f16_f4_kernel(const float* __restrict__ w,
                                                                     uint16_t* __restrict__ w_hi,
                                                                     uint16_t* __restrict__ w_lo, size_t n) {
    const size_t n4 = n / 4;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const float4 wv = ((const float4*) w)[i];
        const __half2 hi01 = __floats2half2_rn(wv.x, wv.y);
        const __half2 hi23 = __floats2half2_rn(wv.z, wv.w);
        const float2 f01 = __half22float2(hi01);
        const float2 f23 = __half22float2(hi23);
        const __half2 lo01 = __floats2half2_rn(wv.x - f01.x, wv.y - f01.y);
        const __half2 lo23 = __floats2half2_rn(wv.z - f23.x, wv.w - f23.y);
        ((uint2*) w_hi)[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&hi01),
                                        *reinterpret_cast<const uint32_t*>(&hi23));
        ((uint2*) w_lo)[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&lo01),
                                        *reinterpret_cast<const uint32_t*>(&lo23));
    }
    if (blockIdx.x == 0) {
        const size_t base = n4 * 4 + threadIdx.x;
        if (base < n) {
            const __half h = __float2half_rn(w[base]);
            w_hi[base] = __half_as_ushort(h);
            w_lo[base] = __half_as_ushort(__float2half_rn(w[base] - __half2float(h)));
        }
    }
}

// ---------------------------------------------------------------- the router
// A pick that never came out: every score left is NaN (the gate's input went non-finite), so nothing beat -FLT_MAX and the
// index is still the 0x7fffffff it started as - and the next line read sc[0x7fffffff] (shared memory), then vram[0x7fffffff] /
// vs[0x7fffffff] in the kernels after it: a memory fault far from the cause (Project Maya v1.1.45's chain: NaN routing, then an
// illegal memory access; #4825).  The lowest expert not picked yet instead - a valid index, so nothing reads outside its tables;
// the weights stay NaN, the layer's output is garbage as it was, and the host-routed path says so (its picks are checked there).
// Only reached by a kernel's one thread when a pick is missing, so a finite router pays one compare a pick.
#if !defined(STRATA_METAL)
__device__ int g_router_bad = 0;   // set by the fallback below, read and cleared by router_nonfinite_take (once a few tokens, not a token)
#endif
__device__ __forceinline__ int route_fallback_pick(const int* pick, int r, int n) {
#if !defined(STRATA_METAL)
    g_router_bad = 1;
#endif
    int ix = 0;
    for (bool again = true; again;) {   // (the picks are few and unsorted: start over when one of them is the candidate)
        again = false;
        for (int q = 0; q < r && !again; ++q)
            if (pick[q] == ix) ++ix, again = true;
    }
    return ix < n ? ix : 0;
}
__global__ void __launch_bounds__(512) route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                                    int n, int k, float route_scale, int* idx, float* w,
                                                    const float* __restrict__ bias_vl, const VlBits vl) {
    __shared__ float sc[1024], bs[1024];
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int pick[16];
    const int t = blockIdx.x;
    logits += (size_t) t * 1024;
    if (bias_vl != nullptr && ((vl.w[t >> 5] >> (t & 31)) & 1u)) bias = bias_vl;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float l = logits[i];
        const float sp = l > 20.0f ? l : log1pf(expf(l));
        sc[i] = sqrtf(sp);
        bs[i] = sc[i] + bias[i];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    for (int r = 0; r < k; ++r) {
        float best = -FLT_MAX;
        int bix = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
            if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
        }
        if (lane == 0) bv[wp] = best, bi[wp] = bix;
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = -FLT_MAX;
            int ix = 0x7fffffff;
            for (int q = 0; q < (int) (blockDim.x >> 5); ++q)
                if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
            if (ix >= n) ix = route_fallback_pick(pick, r, n);   // (a non-finite gate input: see route_fallback_pick)
            pick[r] = ix;
            bs[ix] = -FLT_MAX;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int r = 0; r < k; ++r) s += sc[pick[r]];
        for (int r = 0; r < k; ++r) {
            idx[(size_t) t * kPicks + r] = pick[r];
            w[(size_t) t * kPicks + r] = sc[pick[r]] / (s + 1e-20f) * route_scale;
        }
    }
}

// Wave S39-A (1CatRT #2277): 1-Warp Zero-SMEM Zero-Barrier MoE Router (4 rows/CTA, n <= 384, k <= 16, 0 spills, 0-ULP).
__global__ void __launch_bounds__(128) route_warp384_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int n, int k, int T, float route_scale, int* __restrict__ idx, float* __restrict__ w,
    const float* __restrict__ bias_vl, const VlBits vl) {
    const int warp_in_cta = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int t = (int) blockIdx.x * 4 + warp_in_cta;
    if (t >= T) return;
    const float* row_l = logits + (size_t) t * 1024;
    if (bias_vl != nullptr && ((vl.w[t >> 5] >> (t & 31)) & 1u)) bias = bias_vl;

    constexpr int kRegs = 12;  // 12 * 32 = 384 experts/warp in pure registers (0 SMEM, 0 spills!)
    float sc[kRegs];
    float bs[kRegs];
#pragma unroll
    for (int j = 0; j < kRegs; ++j) {
        const int e = j * 32 + lane;
        if (e < n) {
            const float l = __ldg(row_l + e);
            const float sp = l > 20.0f ? l : log1pf(expf(l));
            const float s_val = sqrtf(sp);
            sc[j] = s_val;
            bs[j] = s_val + __ldg(bias + e);
        } else {
            sc[j] = 0.0f;
            bs[j] = -FLT_MAX;
        }
    }

    // Wave S40-B: Store pick[r] & pick_sc[r] in lane r's scalar registers (0 B stack frame, 0 local mem!)
    int lane_pick = -1;
    float lane_pick_sc = 0.0f;
    for (int r = 0; r < k; ++r) {
        float best = -FLT_MAX;
        int bix = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < kRegs; ++j) {
            const int e = j * 32 + lane;
            const float v = bs[j];
            if (v > best || (v == best && e < bix)) {
                best = v;
                bix = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
            if (ov > best || (ov == best && oi < bix)) {
                best = ov;
                bix = oi;
            }
        }
        int ix = bix;
        if (ix >= n) {
            // NaN/Inf fallback: lowest expert index in [0, n) not yet in lanes 0..r-1 (exact match to route_fallback_pick!)
            int fb = 0;
            for (int c = 0; c < n; ++c) {
                const bool taken = (__ballot_sync(0xffffffffu, lane < r && lane_pick == c) != 0u);
                if (!taken) { fb = c; break; }
            }
            ix = fb;
        }
        const int win_lane = ix & 31;
        const int win_j = ix >> 5;
        float my_sc = 0.0f;
        if (lane == win_lane) {
#pragma unroll
            for (int j = 0; j < kRegs; ++j) {
                if (j == win_j) {
                    my_sc = sc[j];
                    bs[j] = -FLT_MAX;
                }
            }
        }
        const float win_sc = __shfl_sync(0xffffffffu, my_sc, win_lane);
        if (lane == r) {
            lane_pick = ix;
            lane_pick_sc = win_sc;
        }
    }
    float s = (lane < k) ? lane_pick_sc : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane < k) {
        idx[(size_t) t * kPicks + lane] = lane_pick;
        w[(size_t) t * kPicks + lane] = lane_pick_sc / (s + 1e-20f) * route_scale;
    }
}

__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, int n, float lim,
                              float* __restrict__ h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i], uv = u[i];
    if (lim > 0.0f) {
        gv = fminf(gv, lim);
        uv = fminf(fmaxf(uv, -lim), lim);
    }
    h[i] = gv / (1.0f + expf(-gv)) * uv;
}

// Wave S39-B: 128-bit float4 vectorized swiglu_f4_kernel (4x fewer HBM2 transactions, 0-ULP, 0 spills).
__global__ void __launch_bounds__(kThreads) swiglu_f4_kernel(
    const float* __restrict__ g, const float* __restrict__ u, int n4, float lim, float* __restrict__ h) {
    const int i = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    if (i >= n4) return;
    float4 gv = __ldg(reinterpret_cast<const float4*>(g) + i);
    float4 uv = __ldg(reinterpret_cast<const float4*>(u) + i);
    if (lim > 0.0f) {
        gv.x = fminf(gv.x, lim); gv.y = fminf(gv.y, lim); gv.z = fminf(gv.z, lim); gv.w = fminf(gv.w, lim);
        uv.x = fminf(fmaxf(uv.x, -lim), lim); uv.y = fminf(fmaxf(uv.y, -lim), lim);
        uv.z = fminf(fmaxf(uv.z, -lim), lim); uv.w = fminf(fmaxf(uv.w, -lim), lim);
    }
    const float4 o = make_float4(
        gv.x / (1.0f + expf(-gv.x)) * uv.x,
        gv.y / (1.0f + expf(-gv.y)) * uv.y,
        gv.z / (1.0f + expf(-gv.z)) * uv.z,
        gv.w / (1.0f + expf(-gv.w)) * uv.w);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<float4*>(h) + i), "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w) : "memory");
#else
    reinterpret_cast<float4*>(h)[i] = o;
#endif
}

// Wave S48-B: Fused 128-bit float4 SwiGLU -> FP16 (0-ULP identical to swiglu + rows_f16, eliminates 2x FP32 HBM traffic).
__global__ void __launch_bounds__(kThreads) swiglu_f16_f4_kernel(
    const float* __restrict__ g, const float* __restrict__ u, int n4, float lim, uint16_t* __restrict__ h16) {
    const int i = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    if (i >= n4) return;
    float4 gv = __ldg(reinterpret_cast<const float4*>(g) + i);
    float4 uv = __ldg(reinterpret_cast<const float4*>(u) + i);
    if (lim > 0.0f) {
        gv.x = fminf(gv.x, lim); gv.y = fminf(gv.y, lim); gv.z = fminf(gv.z, lim); gv.w = fminf(gv.w, lim);
        uv.x = fminf(fmaxf(uv.x, -lim), lim); uv.y = fminf(fmaxf(uv.y, -lim), lim);
        uv.z = fminf(fmaxf(uv.z, -lim), lim); uv.w = fminf(fmaxf(uv.w, -lim), lim);
    }
    const float o0 = gv.x / (1.0f + expf(-gv.x)) * uv.x;
    const float o1 = gv.y / (1.0f + expf(-gv.y)) * uv.y;
    const float o2 = gv.z / (1.0f + expf(-gv.z)) * uv.z;
    const float o3 = gv.w / (1.0f + expf(-gv.w)) * uv.w;
    const __half2 h01 = __floats2half2_rn(o0, o1);
    const __half2 h23 = __floats2half2_rn(o2, o3);
    reinterpret_cast<uint2*>(h16)[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                  *reinterpret_cast<const uint32_t*>(&h23));
}

__global__ void __launch_bounds__(kThreads) swiglu_f16_kernel(
    const float* __restrict__ g, const float* __restrict__ u, int n, float lim, uint16_t* __restrict__ h16) {
    const int i = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    float gv = g[i], uv = u[i];
    if (lim > 0.0f) {
        gv = fminf(gv, lim);
        uv = fminf(fmaxf(uv, -lim), lim);
    }
    h16[i] = __half_as_ushort(__float2half_rn(gv / (1.0f + expf(-gv)) * uv));
}

// Wave S50-A: Fused 128-bit float4 SwiGLU -> FP16 from row-interleaved gu[T][2*sff] (0-ULP exact!).
__global__ void __launch_bounds__(kThreads) swiglu_interleaved_f16_f4_kernel(
    const float* __restrict__ gu, int T, int sff4, float lim, uint16_t* __restrict__ h16) {
    const int idx = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    const int tot = T * sff4;
    if (idx >= tot) return;
    const int t = idx / sff4;
    const int c4 = idx - t * sff4;
    const float4* row = reinterpret_cast<const float4*>(gu + (size_t) t * (size_t) (sff4 * 8));
    float4 gv = __ldg(row + c4);
    float4 uv = __ldg(row + sff4 + c4);
    if (lim > 0.0f) {
        gv.x = fminf(gv.x, lim); gv.y = fminf(gv.y, lim); gv.z = fminf(gv.z, lim); gv.w = fminf(gv.w, lim);
        uv.x = fminf(fmaxf(uv.x, -lim), lim); uv.y = fminf(fmaxf(uv.y, -lim), lim);
        uv.z = fminf(fmaxf(uv.z, -lim), lim); uv.w = fminf(fmaxf(uv.w, -lim), lim);
    }
    const float o0 = gv.x / (1.0f + expf(-gv.x)) * uv.x;
    const float o1 = gv.y / (1.0f + expf(-gv.y)) * uv.y;
    const float o2 = gv.z / (1.0f + expf(-gv.z)) * uv.z;
    const float o3 = gv.w / (1.0f + expf(-gv.w)) * uv.w;
    const __half2 h01 = __floats2half2_rn(o0, o1);
    const __half2 h23 = __floats2half2_rn(o2, o3);
    reinterpret_cast<uint2*>(h16)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                    *reinterpret_cast<const uint32_t*>(&h23));
}

// Wave S50-C: 128-bit float4 row-wise 2-way column split src[T][n0+n1] -> dst0[T][ld0], dst1[T][ld1].
__global__ void __launch_bounds__(kThreads) split_cols_2_f4_kernel(
    const float* __restrict__ src, int T, int n0_4, int n1_4,
    float* __restrict__ dst0, int ld0, float* __restrict__ dst1, int ld1) {
    const int ntot4 = n0_4 + n1_4;
    const int idx = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    const int tot = T * ntot4;
    if (idx >= tot) return;
    const int t = idx / ntot4;
    const int c4 = idx - t * ntot4;
    const float4 v = __ldg(reinterpret_cast<const float4*>(src) + idx);
    if (c4 < n0_4) {
        reinterpret_cast<float4*>(dst0 + (size_t) t * (size_t) ld0)[c4] = v;
    } else {
        reinterpret_cast<float4*>(dst1 + (size_t) t * (size_t) ld1)[c4 - n0_4] = v;
    }
}

// ---------------------------------------------------------------- the compressor (ratio > 1), a window in order
__global__ void __launch_bounds__(512) compress_kernel(const float* __restrict__ kv, const float* __restrict__ score,
                                                       float* kv_state, float* score_state, int ratio, int p0, int T,
                                                       int d, const float* __restrict__ w, float eps,
                                                       float* __restrict__ latent, const int* __restrict__ pos_ptr) {
    const int eff_p0 = (pos_ptr != nullptr) ? *pos_ptr : p0;
    int g = 0;
    for (int t = 0; t < T; ++t) {
        const int slot = (eff_p0 + t) % ratio;
        const bool pool = (eff_p0 + t + 1) % ratio == 0;
        for (int e = threadIdx.x; e < d; e += blockDim.x) {
            kv_state[(size_t) slot * d + e] = kv[(size_t) t * d + e];
            score_state[(size_t) slot * d + e] = score[(size_t) t * d + e];
        }
        __syncthreads();
        if (!pool) continue;
        // (kv * softmax(score, over the slots)).sum: each slot's probability first, then the sum, as torch does
        float val[2] = {0.0f, 0.0f};   // d <= 2 * blockDim
        float ss = 0.0f;
        int n = 0;
        for (int e = threadIdx.x; e < d; e += blockDim.x, ++n) {
            float m = -FLT_MAX;
            for (int s = 0; s < ratio; ++s) m = fmaxf(m, score_state[(size_t) s * d + e]);
            float den = 0.0f;
            for (int s = 0; s < ratio; ++s) den += expf(score_state[(size_t) s * d + e] - m);
            float acc = 0.0f;
            for (int s = 0; s < ratio; ++s)
                acc += kv_state[(size_t) s * d + e] * (expf(score_state[(size_t) s * d + e] - m) / den);
            val[n] = acc;
            ss += acc * acc;
        }
        const float inv = rsqrtf(block_sum(ss) / (float) d + eps);
        n = 0;
        for (int e = threadIdx.x; e < d; e += blockDim.x, ++n) latent[(size_t) g * d + e] = val[n] * inv * w[e];
        ++g;
        __syncthreads();
    }
}

// Wave S68-D1: 0-ULP batched R==1 RMSNorm directly from ckr[0..T) into latent[0..T) (exact 256-thread tree).
__global__ void __launch_bounds__(kThreads) compress_win_runs_r1_kernel(
    const float* __restrict__ ckr, int d, const float* __restrict__ w, float eps, float* __restrict__ latent) {
    const int row = (int) blockIdx.x;
    const float* src = ckr + (size_t) row * d;
    float* dst = latent + (size_t) row * d;
    float r[2];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int e = (int) threadIdx.x + j * kThreads;
        r[j] = e < d ? src[e] : 0.0f;
        ss += r[j] * r[j];
    }
    const float inv = rsqrtf(block_sum(ss) / (float) d + eps);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int e = (int) threadIdx.x + j * kThreads;
        if (e < d) dst[e] = r[j] * inv * w[e];
    }
}

// Wave S68-D1: 0-ULP batched R>1 multi-run rolling compressor (1 CTA per run, optional spec_win snapshot copy).
__global__ void __launch_bounds__(512) compress_win_runs_kernel(
    const float* __restrict__ ckr, const float* __restrict__ cgr, CompressRuns r, int ratio, int d,
    const float* __restrict__ w, float eps, float* __restrict__ latent) {
    const int k = (int) blockIdx.x;
    const int r0 = r.r0[k], T = r.T[k], p0 = r.p0[k], g_off = r.g_off[k];
    const float* kv = ckr + (size_t) r0 * d;
    const float* score = cgr + (size_t) r0 * d;
    float* kv_state = r.c_kv[k];
    float* score_state = r.c_score[k];
    float* lat_out = latent + (size_t) g_off * d;
    if (r.snap_base != nullptr && r.rows_base != nullptr) {
        float* sn = r.snap_base + (size_t) k * 2 * (size_t) ratio * (size_t) d;
        const size_t ns = (size_t) ratio * (size_t) d;
        for (size_t i = (size_t) threadIdx.x; i < ns; i += (size_t) blockDim.x) {
            sn[i] = kv_state[i];
            sn[ns + i] = score_state[i];
        }
        float* rows = r.rows_base + (size_t) r0 * (size_t) d;
        const size_t nr = (size_t) T * (size_t) d;
        for (size_t i = (size_t) threadIdx.x; i < nr; i += (size_t) blockDim.x) {
            rows[i] = kv[i];
            rows[(size_t) kWin * (size_t) d + i] = score[i];
        }
        __syncthreads();
    }
    int g = 0;
    for (int t = 0; t < T; ++t) {
        const int slot = (p0 + t) % ratio;
        const bool pool = (p0 + t + 1) % ratio == 0;
        for (int e = (int) threadIdx.x; e < d; e += (int) blockDim.x) {
            kv_state[(size_t) slot * d + e] = kv[(size_t) t * d + e];
            score_state[(size_t) slot * d + e] = score[(size_t) t * d + e];
        }
        __syncthreads();
        if (!pool) continue;
        float val[2] = {0.0f, 0.0f};
        float ss = 0.0f;
        int n = 0;
        for (int e = (int) threadIdx.x; e < d; e += (int) blockDim.x, ++n) {
            float m = -FLT_MAX;
            for (int s = 0; s < ratio; ++s) m = fmaxf(m, score_state[(size_t) s * d + e]);
            float den = 0.0f;
            for (int s = 0; s < ratio; ++s) den += expf(score_state[(size_t) s * d + e] - m);
            float acc = 0.0f;
            for (int s = 0; s < ratio; ++s)
                acc += kv_state[(size_t) s * d + e] * (expf(score_state[(size_t) s * d + e] - m) / den);
            val[n] = acc;
            ss += acc * acc;
        }
        const float inv = rsqrtf(block_sum(ss) / (float) d + eps);
        n = 0;
        for (int e = (int) threadIdx.x; e < d; e += (int) blockDim.x, ++n) lat_out[(size_t) g * d + e] = val[n] * inv * w[e];
        ++g;
        __syncthreads();
    }
}

// Wave S68-D1: 1-launch 128-bit coalesced KV row scatter/gather for multi_get / multi_put fallback.
__device__ __forceinline__ void copy_kv_row_cta(uint8_t* dst, const uint8_t* src, size_t nbytes) {
    if ((((uintptr_t) dst | (uintptr_t) src) & 15u) == 0u && (nbytes & 15u) == 0u) {
        const size_t n16 = nbytes >> 4;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (size_t i = (size_t) threadIdx.x; i < n16; i += (size_t) blockDim.x) d4[i] = s4[i];
    } else {
        for (size_t i = (size_t) threadIdx.x; i < nbytes; i += (size_t) blockDim.x) dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(128) scatter_kv_rows_kernel(
    const uint8_t* __restrict__ stage, size_t ckv_rb, size_t ik_rb, size_t ik_stage_off, KvRowXfer dst) {
    const int j = (int) blockIdx.x;
    if (dst.ckv[j] != nullptr && ckv_rb > 0u) copy_kv_row_cta(dst.ckv[j], stage + (size_t) j * ckv_rb, ckv_rb);
    if (dst.ik[j] != nullptr && ik_rb > 0u) copy_kv_row_cta(dst.ik[j], stage + ik_stage_off + (size_t) j * ik_rb, ik_rb);
}

__global__ void __launch_bounds__(128) gather_kv_rows_kernel(
    uint8_t* __restrict__ stage, size_t ckv_rb, size_t ik_rb, size_t ik_stage_off, KvRowXfer src) {
    const int j = (int) blockIdx.x;
    if (src.ckv[j] != nullptr && ckv_rb > 0u) copy_kv_row_cta(stage + (size_t) j * ckv_rb, src.ckv[j], ckv_rb);
    if (src.ik[j] != nullptr && ik_rb > 0u) copy_kv_row_cta(stage + ik_stage_off + (size_t) j * ik_rb, src.ik[j], ik_rb);
}

// Parallel 0-ULP prefill compressor: 1 CTA per completed group (ng CTAs in parallel across all 80 SMs), followed by
// compress_state_tail_kernel to leave rolling kv_state/score_state bit-identical to sequential compress_kernel.
__global__ void __launch_bounds__(512) compress_groups_kernel(
    const float* __restrict__ kv, const float* __restrict__ score,
    const float* __restrict__ kv_state, const float* __restrict__ score_state,
    int ratio, int rem0, int d, const float* __restrict__ w, float eps, float* __restrict__ latent) {
    const int g = (int) blockIdx.x;
    const int base_t = g * ratio - rem0;
    float val[2] = {0.0f, 0.0f};
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int e = (int) threadIdx.x + j * 512;
        if (e < d) {
            float m = -FLT_MAX;
            for (int s = 0; s < ratio; ++s) {
                const float sc = (g == 0 && s < rem0) ? score_state[(size_t) s * d + e]
                                                      : score[(size_t) (base_t + s) * d + e];
                m = fmaxf(m, sc);
            }
            float den = 0.0f;
            for (int s = 0; s < ratio; ++s) {
                const float sc = (g == 0 && s < rem0) ? score_state[(size_t) s * d + e]
                                                      : score[(size_t) (base_t + s) * d + e];
                den += expf(sc - m);
            }
            float acc = 0.0f;
            for (int s = 0; s < ratio; ++s) {
                const float kvv = (g == 0 && s < rem0) ? kv_state[(size_t) s * d + e]
                                                       : kv[(size_t) (base_t + s) * d + e];
                const float sc = (g == 0 && s < rem0) ? score_state[(size_t) s * d + e]
                                                      : score[(size_t) (base_t + s) * d + e];
                acc += kvv * (expf(sc - m) / den);
            }
            val[j] = acc;
            ss += acc * acc;
        }
    }
    const float inv = rsqrtf(block_sum(ss) / (float) d + eps);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int e = (int) threadIdx.x + j * 512;
        if (e < d) latent[(size_t) g * d + e] = val[j] * inv * w[e];
    }
}

__global__ void __launch_bounds__(512) compress_state_tail_kernel(
    const float* __restrict__ kv, const float* __restrict__ score,
    float* __restrict__ kv_state, float* __restrict__ score_state, int ratio, int p0, int T, int d) {
    const int t0 = max(0, T - ratio);
    for (int t = t0; t < T; ++t) {
        const int slot = (p0 + t) % ratio;
        for (int e = (int) threadIdx.x; e < d; e += blockDim.x) {
            kv_state[(size_t) slot * d + e] = kv[(size_t) t * d + e];
            score_state[(size_t) slot * d + e] = score[(size_t) t * d + e];
        }
    }
}

// ---------------------------------------------------------------- per-query sizes
__device__ __forceinline__ int div_pos_fast(long long x, int d) {
    if (d == 1) return (int) x;
    if (d == 2) return (int) (x >> 1);
    if (d == 8) return (int) (x >> 3);
    if (d > 0 && (d & (d - 1)) == 0) return (int) (x >> (__ffs(d) - 1));
    // Context positions are non-negative <= 2^30: 32-bit unsigned div avoids 100-cycle 64-bit signed intDiv CALL stubs.
    return (d > 0 && x >= 0) ? (int) ((uint32_t) x / (uint32_t) d) : 0;
}

__device__ __forceinline__ int mod_pos_fast(long long x, int n) {
    if (n <= 1) return 0;
    if ((n & (n - 1)) == 0) return (int) (x & (long long) (n - 1));
    return (int) ((uint32_t) x % (uint32_t) n);
}

__device__ __forceinline__ void rows_at(const Rows& r, int t, int& n, int& k) {
    if (r.gen == 0) {
        n = r.n[t];
        k = r.k[t];
        return;
    }
    const long long pos = (r.pos_ptr != nullptr)
                              ? (r.pos_per_row ? (long long) r.pos_ptr[t] : ((long long) (*r.pos_ptr) + t))
                              : (r.p0 + t);
    const int nn = div_pos_fast(pos + 1, r.R);
    if (r.gen == 1) {
        n = nn;
        k = min(r.kcap, nn);
        return;
    }
    const int nb = div_pos_fast((long long) nn + r.blk - 1, r.blk);
    if (r.gen == 4) {
        n = nb;
        k = r.kcap;
        return;
    }
    const int cb = min(r.ccap, nb);
    if (r.gen == 2) {
        n = nn;
        k = cb;
    } else {
        n = cb * r.blk;
        k = min(r.kcap, nn);
    }
}

// ---------------------------------------------------------------- the indexer
// a thread a position: its key row (KF: kKvFp4p packed, or BF16) against every head's query (shared memory), relu,
// weighted sum
__device__ __forceinline__ const uint8_t* kv_row_ptr(const uint8_t* sfx, const uint8_t* pfx, int pfx_n, int row,
                                                     size_t rb) {
    return (row < pfx_n) ? (pfx + (size_t) row * rb) : (sfx + (size_t) (row - pfx_n) * rb);
}

template <int HD, int KF>
__global__ void __launch_bounds__(kThreads) index_score_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                                               const uint8_t* __restrict__ kc, int heads, int n,
                                                               const int* __restrict__ cand, int cand_stride, int blk,
                                                               Rows lim, float* __restrict__ out,
                                                               long long out_stride,
                                                               const uint8_t* __restrict__ kc_pfx, int kc_pfx_n,
                                                               int pos_beg = 0) {
    extern __shared__ float qs[];   // heads * HD, then heads weights
    const int t = blockIdx.y;
    for (int i = threadIdx.x; i < heads * HD; i += blockDim.x) qs[i] = q[(size_t) t * heads * HD + i];
    for (int i = threadIdx.x; i < heads; i += blockDim.x) qs[heads * HD + i] = w[(size_t) t * 64 + i];
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float* o = out + (long long) t * out_stride;
    int ln, lk;
    rows_at(lim, t, ln, lk);
    const int gidx = pos_beg + i;
    int p = gidx;
    if (cand != nullptr) {
        if (gidx >= lk * blk) {
            o[i] = -INFINITY;
            return;
        }
        p = cand[(size_t) t * cand_stride + gidx / blk] * blk + gidx % blk;
    }
    if (p >= ln) {
        o[i] = -INFINITY;
        return;
    }
    const uint8_t* kr = kv_row_ptr(kc, kc_pfx, kc_pfx_n, p, kv_row_bytes(KF, HD));
    float acc[32];
#pragma unroll
    for (int h = 0; h < 32; ++h) acc[h] = 0.0f;
#pragma unroll 2
    for (int c = 0; c < HD; c += 8) {
        float kv[8];
        if (KF == kKvFp4p) {   // 8 codes in 4 bytes, the group's power-of-two scale: the values the finish rounded to
            const uint32_t cw = *(const uint32_t*) (kr + c / 2);
            const float ks = ue8m0_val(kr[HD / 2 + c / 32]);
#pragma unroll
            for (int x = 0; x < 8; ++x) kv[x] = e2m1_val14(cw >> (4 * x)) * 16384.0f * ks;   // (any 2^k: exact)
        } else {
            const uint4 raw = *(const uint4*) (kr + c * 2);
            const uint16_t* b = (const uint16_t*) &raw;
#pragma unroll
            for (int x = 0; x < 8; ++x) kv[x] = bf16f(b[x]);
        }
#pragma unroll
        for (int h = 0; h < 32; ++h) {
            if (h >= heads) break;
            const float* qh = qs + h * HD + c;
#pragma unroll
            for (int x = 0; x < 8; ++x) acc[h] += qh[x] * kv[x];
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < 32; ++h) {
        if (h >= heads) break;
        s += fmaxf(acc[h], 0.0f) * qs[heads * HD + h];
    }
    o[i] = s;
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
// Direct 2-nibble E2M1 -> half2 (value * 2^-14) + non-FTZ HMUL2 (Volta sm_70: 0.000e+00 error across all 16 codes)
__device__ __forceinline__ uint32_t e2m1_pair_h2_mul(uint32_t byte8, __half2 fac_h2) {
    const uint32_t lo = ((byte8 & 0x08u) << 12) | ((byte8 & 0x07u) << 9);
    const uint32_t hi = ((byte8 & 0x80u) << 24) | ((byte8 & 0x70u) << 21);
    const uint32_t packed = lo | hi;
    const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&packed), fac_h2);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Volta sm_70+ FP16 WMMA index_score (heads <= 32, HD == 128, DS4_FAST_INDEX=1):
// QT queries (1 or 2) x 32 heads x 64 keys per pass using 8 warps = 2x4 16x16x16 Tensor Core tiles.
// Per-head Q absmax scaling + exact power-of-2 per-key k_scale eliminate FP16 overflow/underflow.
template <int KF, int QT, int KPASS>
__global__ void __launch_bounds__(kThreads, 2) index_score_wmma_sm70_kernel(
    const float* __restrict__ q, const float* __restrict__ w,
    const uint8_t* __restrict__ kc, int heads, int T, int n,
    const int* __restrict__ cand, int cand_stride, int blk,
    Rows lim, float* __restrict__ out, long long out_stride,
    const uint8_t* __restrict__ kc_pfx, int kc_pfx_n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    constexpr int HD = 128;
    constexpr int LD = 136;   // 128 + 8 halves padding: 16B aligned, 0 SMEM bank conflicts
    __shared__ __align__(16) half qs[QT * 32 * LD];
    __shared__ __align__(16) union {
        half ks[64 * LD];
        float sc[QT * 32 * 64];
    } u;
    __shared__ float ws[QT * 32];
    __shared__ float kscale[64];
    __shared__ int kvalid[QT][64];

    const int tid = (int) threadIdx.x, wp = tid >> 5;
    const int t0 = (int) blockIdx.y * QT;
    const int wm_id = wp >> 2, wn_id = wp & 3;
    int ln_q[QT], lk_q[QT];
    int ln_max = 0;
#pragma unroll
    for (int qt = 0; qt < QT; ++qt) {
        const int t = t0 + qt;
        if (t < T) {
            rows_at(lim, t, ln_q[qt], lk_q[qt]);
            ln_max = max(ln_max, ln_q[qt]);
        } else {
            ln_q[qt] = 0;
            lk_q[qt] = 0;
        }
    }

    // Stage QT queries into qs[QT*32 x LD] with per-head absmax scaling (8 threads/head).
    // Keep __shfl_xor_sync(0xffffffffu, ...) outside lane-divergent guards for Volta sm_70 ITS safety.
#pragma unroll
    for (int qt = 0; qt < QT; ++qt) {
        const int t = t0 + qt;
        const int h = tid >> 3, l8 = tid & 7;
        const bool qok = (t < T && h < heads);
        half* qd = qs + (qt * 32 + h) * LD;
        const float* qh = qok ? (q + ((size_t) t * heads + h) * HD) : nullptr;
        float qm = 0.0f;
        if (qok) {
#pragma unroll
            for (int c = l8; c < HD; c += 8) qm = fmaxf(qm, fabsf(qh[c]));
        }
        qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 4));
        qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 2));
        qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 1));
        if (qok) {
            const float inv = qm > 16384.0f ? (1024.0f / qm) : 1.0f;
            const float qscl = qm > 16384.0f ? (qm * (1.0f / 1024.0f)) : 1.0f;
            if (l8 == 0) ws[qt * 32 + h] = w[(size_t) t * 64 + h] * qscl;
#pragma unroll
            for (int c = l8; c < HD; c += 8) qd[c] = __float2half_rn(qh[c] * inv);
        } else {
            if (l8 == 0) ws[qt * 32 + h] = 0.0f;
#pragma unroll
            for (int c = l8; c < HD; c += 8) qd[c] = __float2half_rn(0.0f);
        }
    }
    __syncthreads();

    const size_t krb = kv_row_bytes(KF, HD);
    const int base_i = (int) blockIdx.x * (64 * KPASS);
#pragma unroll 1
    for (int pass = 0; pass < KPASS; ++pass) {
        const int i0 = base_i + pass * 64;
        if (i0 >= n) break;
        // Stage 64 keys into u.ks[64 x LD]: 4 threads/key, each handles 32 consecutive dims
        {
            const int sr = tid >> 2, grp = tid & 3;
            const int idx = i0 + sr;
            int p = idx;
            bool any_ok = false;
            if constexpr (QT == 1) {
                bool ok = (idx < n);
                if (ok && cand != nullptr) {
                    if (idx >= lk_q[0] * blk) ok = false;
                    else p = cand[(size_t) t0 * cand_stride + idx / blk] * blk + idx % blk;
                }
                if (ok && (p < 0 || p >= ln_q[0])) ok = false;
                if (grp == 0) kvalid[0][sr] = ok ? 1 : 0;
                any_ok = ok;
            } else {
                // QT > 1 is only dispatched when cand == nullptr: p == idx for all queries in CTA
                any_ok = (idx < n && idx < ln_max);
                if (grp == 0) {
#pragma unroll
                    for (int qt = 0; qt < QT; ++qt) kvalid[qt][sr] = (idx < n && idx < ln_q[qt]) ? 1 : 0;
                }
            }
            half* dst = u.ks + sr * LD + grp * 32;
            const uint8_t* kr = any_ok ? kv_row_ptr(kc, kc_pfx, kc_pfx_n, p, krb) : nullptr;
            if constexpr (KF == kKvFp4p) {
                const float ks = any_ok ? ue8m0_val(kr[64 + grp]) : 0.0f;
                float kmax = ks;
                kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffffu, kmax, 1));
                kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffffu, kmax, 2));
                if (any_ok) {
                    if (grp == 0) kscale[sr] = kmax;
                    const float sc_norm = (kmax > 0.0f) ? (ks / kmax) : 0.0f;
                    const __half2 fac_h2 = __float2half2_rn(16384.0f * sc_norm);
                    const uint32_t* cwp = reinterpret_cast<const uint32_t*>(kr + grp * 16);
#pragma unroll
                    for (int w4 = 0; w4 < 4; ++w4) {
                        const uint32_t cw = cwp[w4];
                        uint4 o;
                        o.x = e2m1_pair_h2_mul(cw, fac_h2);
                        o.y = e2m1_pair_h2_mul(cw >> 8, fac_h2);
                        o.z = e2m1_pair_h2_mul(cw >> 16, fac_h2);
                        o.w = e2m1_pair_h2_mul(cw >> 24, fac_h2);
                        *reinterpret_cast<uint4*>(dst + w4 * 8) = o;
                    }
                } else {
                    if (grp == 0) kscale[sr] = 0.0f;
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                    for (int w4 = 0; w4 < 4; ++w4) *reinterpret_cast<uint4*>(dst + w4 * 8) = z;
                }
            } else {   // kKvBf16
                float fv[32];
                float km = 0.0f;
                if (any_ok) {
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(kr) + grp * 32;
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        fv[j] = bf16f(bp[j]);
                        km = fmaxf(km, fabsf(fv[j]));
                    }
                }
                km = fmaxf(km, __shfl_xor_sync(0xffffffffu, km, 1));
                km = fmaxf(km, __shfl_xor_sync(0xffffffffu, km, 2));
                if (any_ok) {
                    const float inv = km > 16384.0f ? (1024.0f / km) : 1.0f;
                    if (grp == 0) kscale[sr] = km > 16384.0f ? (km * (1.0f / 1024.0f)) : 1.0f;
#pragma unroll
                    for (int j = 0; j < 32; j += 2) {
                        const __half2 h2 = __floats2half2_rn(fv[j] * inv, fv[j + 1] * inv);
                        *reinterpret_cast<__half2*>(dst + j) = h2;
                    }
                } else {
                    if (grp == 0) kscale[sr] = 0.0f;
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                    for (int w4 = 0; w4 < 4; ++w4) *reinterpret_cast<uint4*>(dst + w4 * 8) = z;
                }
            }
        }
        __syncthreads();

        wm::fragment<wm::accumulator, 16, 16, 16, float> acc[QT];
#pragma unroll
        for (int qt = 0; qt < QT; ++qt) wm::fill_fragment(acc[qt], 0.0f);
#pragma unroll
        for (int kk = 0; kk < HD; kk += 16) {
            wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> fb;
            wm::load_matrix_sync(fb, u.ks + wn_id * 16 * LD + kk, LD);
#pragma unroll
            for (int qt = 0; qt < QT; ++qt) {
                wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> fa;
                wm::load_matrix_sync(fa, qs + (qt * 32 + wm_id * 16) * LD + kk, LD);
                wm::mma_sync(acc[qt], fa, fb, acc[qt]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int qt = 0; qt < QT; ++qt)
            wm::store_matrix_sync(u.sc + (qt * 32 + wm_id * 16) * 64 + wn_id * 16, acc[qt], 64, wm::mem_row_major);
        __syncthreads();

        const int sr = tid >> 2, g = tid & 3;
        const int idx = i0 + sr;
        const float ksc = kscale[sr];
#pragma unroll
        for (int qt = 0; qt < QT; ++qt) {
            const int t = t0 + qt;
            if (t >= T) break;
            float part = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int h = g * 8 + j;
                if (h < heads) part += fmaxf(u.sc[(qt * 32 + h) * 64 + sr], 0.0f) * ws[qt * 32 + h];
            }
            part += __shfl_xor_sync(0xffffffffu, part, 2);
            part += __shfl_xor_sync(0xffffffffu, part, 1);
            if (g == 0 && idx < n) out[(long long) t * out_stride + idx] = kvalid[qt][sr] ? (part * ksc) : -INFINITY;
        }
        if (pass + 1 < KPASS) __syncthreads();
    }
#else
    (void) q; (void) w; (void) kc; (void) heads; (void) T; (void) n;
    (void) cand; (void) cand_stride; (void) blk; (void) lim; (void) out; (void) out_stride;
#endif
}

static bool fast_index_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_FAST_INDEX");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

static bool index_v2_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_INDEX_V2");
        if (e != nullptr && e[0] != '\0') return std::atoi(e) != 0;
        return true;
    }();
    return on;
}

// Exact power-of-2 FP16x2 scale 2^(14 + eg - emax) for kKvFp4p direct-register HMMA.884 dequant (0 ldexpf/pow calls).
__device__ __forceinline__ __half2 fp4p_fac_h2(uint32_t eg, uint32_t emax) {
    const int d = (int) eg - (int) emax;
    uint32_t h = 0u;
    if (d >= -28) h = (uint32_t) (29 + d) << 10;
    else if (d >= -38) h = 1u << (38 + d);
    const uint32_t packed = h | (h << 16);
    return *reinterpret_cast<const __half2*>(&packed);
}

// Packed 64-byte row map passed as 4 uint4 words so kernels copy directly to SMEM with 0 B local stack frame.
struct IdxRowMap {
    uint4 w[4] = {};
    int use_map = 0;
    __host__ inline void set(int i, uint8_t v) {
        uint8_t* p = reinterpret_cast<uint8_t*>(w);
        p[i] = v;
    }
    __host__ inline uint8_t get(int i) const {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(w);
        return p[i];
    }
};
struct IdxStartRows {
    int start[kWin] = {};
    int use_start = 0;
};

// Volta/Turing mma.m8n8k4 Register-Key Indexer (4 warps, 128 keys/CTA held in registers across T_TILE queries,
// ping-pong SMEM Q loaded in 2x float4[4] passes -> <=128 regs, 0 spills, 4 CTAs/SM = +33% occ over S15A;
// supports arbitrary prefix-group RowMap and [pos_beg, pos_beg + n_slice) TP-split slices).
template <int T_TILE>
__global__ void __launch_bounds__(128, 4) indexer_m8n8k4_regkey_kernel(
    const float* __restrict__ q, const float* __restrict__ w,
    const uint8_t* __restrict__ kc, int heads, int T, int n_slice, int pos_beg,
    Rows lim, IdxRowMap rmap, float* __restrict__ out, long long out_stride,
    const uint8_t* __restrict__ kc_pfx, int kc_pfx_n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    constexpr int HD = 128;
    constexpr int LD_U4 = 17;   // 16 uint4s (128 halfs) + 1 pad -> 0 bank conflicts
    __shared__ __align__(16) uint4 s_q[2][32 * LD_U4];
    __shared__ float s_w[2][32];
    __shared__ __align__(16) uint4 s_rmap4[4];

    const int tid = (int) threadIdx.x;
    if (tid == 0 && rmap.use_map) {
        s_rmap4[0] = rmap.w[0];
        s_rmap4[1] = rmap.w[1];
        s_rmap4[2] = rmap.w[2];
        s_rmap4[3] = rmap.w[3];
    }
    if (rmap.use_map) __syncthreads();
    const uint8_t* const s_rmap = reinterpret_cast<const uint8_t*>(s_rmap4);

    const int wp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1);
    const bool odd = (lane & 1) != 0, is_lo = (lane < 16);

    const int local_idx = (int) blockIdx.x * 128 + wp * 32 + qp * 8 + j;
    const int key_idx = pos_beg + local_idx;
    const int t0 = (int) blockIdx.y * T_TILE;
    const int t_end = min(T, t0 + T_TILE);
    const int nt = t_end - t0;
    if (nt <= 0) return;

    int ln_max = 0;
    for (int rt = 0; rt < nt; ++rt) {
        const int t = rmap.use_map ? (int) s_rmap[t0 + rt] : (t0 + rt);
        int ln_r, lk_r;
        rows_at(lim, t, ln_r, lk_r);
        if (ln_r > ln_max) ln_max = ln_r;
    }

    uint4 kb[16];
    float my_ksc = 0.0f;
    const bool key_in_bounds = (local_idx < n_slice);
    if (key_in_bounds && key_idx < ln_max) {
        const uint8_t* kr = kv_row_ptr(kc, kc_pfx, kc_pfx_n, key_idx, kv_row_bytes(kKvFp4p, HD));
        const uint32_t sc4 = ld_cs_u32(kr + 64);
        const uint32_t emax = max(max(sc4 & 0xffu, (sc4 >> 8) & 0xffu),
                                  max((sc4 >> 16) & 0xffu, (sc4 >> 24) & 0xffu));
        my_ksc = ue8m0_val(emax);
        uint4 raw[4];
        raw[0] = ld_cs_u4(kr + 0);
        raw[1] = ld_cs_u4(kr + 16);
        raw[2] = ld_cs_u4(kr + 32);
        raw[3] = ld_cs_u4(kr + 48);
#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            const __half2 fac = fp4p_fac_h2((sc4 >> (8 * grp)) & 0xffu, emax);
            const uint32_t ws4[4] = {raw[grp].x, raw[grp].y, raw[grp].z, raw[grp].w};
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                const uint32_t cw = ws4[w4];
                kb[grp * 4 + w4] = make_uint4(
                    e2m1_pair_h2_mul(cw, fac), e2m1_pair_h2_mul(cw >> 8, fac),
                    e2m1_pair_h2_mul(cw >> 16, fac), e2m1_pair_h2_mul(cw >> 24, fac));
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) kb[i] = make_uint4(0u, 0u, 0u, 0u);
    }

    // Two-pass float4[4] Q loader keeps peak live register count <= 128 (4 CTAs/SM instead of 3).
    const int q_h = tid >> 2, q_l4 = tid & 3;
    auto load_q = [&](int t, int slot) {
        uint4* dst = s_q[slot] + q_h * LD_U4 + q_l4 * 4;
        float qm = 0.0f;
        const bool q_ok = (q_h < heads);
        const float4* src = q_ok ? (reinterpret_cast<const float4*>(q + ((size_t) t * heads + q_h) * HD) + q_l4 * 8) : nullptr;
        float4 fv0[4];
        if (q_ok) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                fv0[i] = __ldg(src + i);
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(fv0[i].x), fabsf(fv0[i].y)), fmaxf(fabsf(fv0[i].z), fabsf(fv0[i].w))));
            }
#pragma unroll
            for (int i = 4; i < 8; ++i) {
                const float4 f = __ldg(src + i);
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
            }
        }
        qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 2));
        qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 1));
        if (q_ok) {
            const float inv = qm > 16384.0f ? fast_div_pos(1024.0f, qm) : 1.0f;
            const float qscl = qm > 16384.0f ? (qm * (1.0f / 1024.0f)) : 1.0f;
            if (q_l4 == 0) s_w[slot][q_h] = __ldg(w + (size_t) t * 64 + q_h) * qscl;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const __half2 h0 = __floats2half2_rn(fv0[2 * i].x * inv, fv0[2 * i].y * inv);
                const __half2 h1 = __floats2half2_rn(fv0[2 * i].z * inv, fv0[2 * i].w * inv);
                const __half2 h2 = __floats2half2_rn(fv0[2 * i + 1].x * inv, fv0[2 * i + 1].y * inv);
                const __half2 h3 = __floats2half2_rn(fv0[2 * i + 1].z * inv, fv0[2 * i + 1].w * inv);
                dst[i] = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float4 fa = __ldg(src + 4 + 2 * i);
                const float4 fb = __ldg(src + 5 + 2 * i);
                const __half2 h0 = __floats2half2_rn(fa.x * inv, fa.y * inv);
                const __half2 h1 = __floats2half2_rn(fa.z * inv, fa.w * inv);
                const __half2 h2 = __floats2half2_rn(fb.x * inv, fb.y * inv);
                const __half2 h3 = __floats2half2_rn(fb.z * inv, fb.w * inv);
                dst[2 + i] = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                                        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
            }
        } else {
            if (q_l4 == 0) s_w[slot][q_h] = 0.0f;
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[i] = z;
        }
    };

    const int first_t = rmap.use_map ? (int) s_rmap[t0] : t0;
    load_q(first_t, 0);
    __syncthreads();

    for (int rt = 0; rt < nt; ++rt) {
        const int cur = rt & 1, nxt = cur ^ 1;
        const int t = rmap.use_map ? (int) s_rmap[t0 + rt] : (t0 + rt);
        // Wave S27.1: true s_q[2] ping-pong — populate s_q[nxt] before HMMAs consume s_q[cur]
        // so query rt+1 __ldg loads overlap with query rt's 64 Volta Tensor Core HMMAs (0 extra smem, 0-ULP).
        if (rt + 1 < nt) {
            const int nxt_t = rmap.use_map ? (int) s_rmap[t0 + rt + 1] : (t0 + rt + 1);
            load_q(nxt_t, nxt);
        }
        float s0 = 0.0f, s1 = 0.0f, s4 = 0.0f, s5 = 0.0f;
#pragma unroll
        for (int hg = 0; hg < 4; ++hg) {
            M8N8K4Acc acc;
            acc.zero();
            const uint4* qa = s_q[cur] + (hg * 8 + j) * LD_U4;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const uint4 qv = qa[k];
                const uint4 bv = kb[k];
                acc.mma_rc(qv.x, qv.y, bv.x, bv.y);
                acc.mma_rc(qv.z, qv.w, bv.z, bv.w);
            }
            const float wA = s_w[cur][hg * 8 + c_row];
            const float wB = s_w[cur][hg * 8 + c_row + 2];
            s0 += fmaxf(acc.v0, 0.0f) * wA + fmaxf(acc.v2, 0.0f) * wB;
            s1 += fmaxf(acc.v1, 0.0f) * wA + fmaxf(acc.v3, 0.0f) * wB;
            s4 += fmaxf(acc.v4, 0.0f) * wA + fmaxf(acc.v6, 0.0f) * wB;
            s5 += fmaxf(acc.v5, 0.0f) * wA + fmaxf(acc.v7, 0.0f) * wB;
        }
        const float sa = (odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, odd ? s0 : s1, 1);
        const float sb = (odd ? s5 : s4) + __shfl_xor_sync(0xffffffffu, odd ? s4 : s5, 1);
        const float score = (is_lo ? sa : sb) + __shfl_xor_sync(0xffffffffu, is_lo ? sb : sa, 16);
        int ln, lk;
        rows_at(lim, t, ln, lk);
        if (key_in_bounds)
            st_cs_f32(&out[(long long) t * out_stride + local_idx], (key_idx < ln) ? (score * my_ksc) : -INFINITY);
        if (rt + 1 < nt) __syncthreads();
    }
#else
    (void) q; (void) w; (void) kc; (void) heads; (void) T; (void) n_slice; (void) pos_beg;
    (void) lim; (void) rmap; (void) out; (void) out_stride; (void) kc_pfx; (void) kc_pfx_n;
#endif
}

// Volta/Turing mma.m8n8k4 Zero-Sync Q-Resident Stream Indexer (8 warps, 1 barrier total, all-4 uint4 ld.global.cs
// upfront, 0 spills, power-of-2 blk_shift eliminating inner-loop intDiv): handles B=1..1M, candidates, KeyRows & slices.
template <bool kUseRows>
__global__ void __launch_bounds__(256, 2) indexer_m8n8k4_stream_kernel(
    const float* __restrict__ q, const float* __restrict__ w,
    const uint8_t* __restrict__ kc_arg, const uint8_t* __restrict__ kp_arg, int kp_n_arg,
    const KeyRows k_rows, int heads, int n_slice, int pos_beg, int start_pos, IdxStartRows srows,
    const int* __restrict__ cand, int cand_stride, int blk, int blk_shift,
    Rows lim, float* __restrict__ out, long long out_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    constexpr int HD = 128, LD_U4 = 17;
    __shared__ __align__(16) uint4 s_q[32 * LD_U4];
    __shared__ float s_w[32];

    const int tid = (int) threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3, j = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1);
    const bool odd = (lane & 1) != 0, is_lo = (lane < 16);
    const int t = (int) blockIdx.y;

    const int row_start = srows.use_start ? srows.start[t] : start_pos;
    if (row_start >= n_slice) return;

    const uint8_t* const kc = kUseRows ? (const uint8_t*) k_rows.p[t] : kc_arg;
    const uint8_t* const kp = kUseRows ? (const uint8_t*) k_rows.pfx[t] : kp_arg;
    const int kp_n = kUseRows ? (kp != nullptr ? k_rows.pfx_n[t] : 0) : kp_n_arg;
    int ln, lk;
    rows_at(lim, t, ln, lk);
    const int* const cd = cand != nullptr ? cand + (size_t) t * cand_stride : nullptr;

    const int q_h = tid >> 3, q_l = tid & 7;
    {
        uint4* dst = s_q + q_h * LD_U4 + q_l * 2;
        float4 fv[4];
        float qm = 0.0f;
        const bool q_ok = (q_h < heads);
        if (q_ok) {
            const float4* src = reinterpret_cast<const float4*>(q + ((size_t) t * heads + q_h) * HD) + q_l * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                fv[i] = __ldg(src + i);
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(fv[i].x), fabsf(fv[i].y)), fmaxf(fabsf(fv[i].z), fabsf(fv[i].w))));
            }
        }
        qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 4));
        qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 2));
        qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 1));
        if (q_ok) {
            const float inv = qm > 16384.0f ? fast_div_pos(1024.0f, qm) : 1.0f;
            const float qscl = qm > 16384.0f ? (qm * (1.0f / 1024.0f)) : 1.0f;
            if (q_l == 0) s_w[q_h] = __ldg(w + (size_t) t * 64 + q_h) * qscl;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const __half2 h0 = __floats2half2_rn(fv[2 * i].x * inv, fv[2 * i].y * inv);
                const __half2 h1 = __floats2half2_rn(fv[2 * i].z * inv, fv[2 * i].w * inv);
                const __half2 h2 = __floats2half2_rn(fv[2 * i + 1].x * inv, fv[2 * i + 1].y * inv);
                const __half2 h3 = __floats2half2_rn(fv[2 * i + 1].z * inv, fv[2 * i + 1].w * inv);
                dst[i] = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
            }
        } else {
            if (q_l == 0) s_w[q_h] = 0.0f;
            dst[0] = dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    float wA[4], wB[4];
#pragma unroll
    for (int hg = 0; hg < 4; ++hg) {
        wA[hg] = s_w[hg * 8 + c_row];
        wB[hg] = s_w[hg * 8 + c_row + 2];
    }

    const int step_keys = (int) gridDim.x * 256;
    const size_t krb = kv_row_bytes(kKvFp4p, HD);
    const int blk_mask = blk - 1;
    const int lk_keys = (blk_shift >= 0) ? (lk << blk_shift) : (lk * blk);
    for (int base = row_start + (int) blockIdx.x * 256 + wp * 32; base < n_slice; base += step_keys) {
        const int idx = base + qp * 8 + j;
        const int gidx = pos_beg + idx;
        int p = gidx;
        bool ok = (idx < n_slice);
        if (ok && cd != nullptr) {
            if (gidx >= lk_keys) {
                ok = false;
            } else if (blk_shift >= 0) {
                p = (cd[gidx >> blk_shift] << blk_shift) | (gidx & blk_mask);
            } else {
                const int bi = gidx / blk;
                p = cd[bi] * blk + (gidx - bi * blk);
            }
        }
        if (ok && (p < 0 || p >= ln)) ok = false;

        uint4 raw[4];
        uint32_t sc4 = 0u, emax = 0u;
        if (ok) {
            const uint8_t* kr = kv_row_ptr(kc, kp, kp_n, p, krb);
            sc4 = ld_cs_u32(kr + 64);
            raw[0] = ld_cs_u4(kr + 0);
            raw[1] = ld_cs_u4(kr + 16);
            raw[2] = ld_cs_u4(kr + 32);
            raw[3] = ld_cs_u4(kr + 48);
            emax = max(max(sc4 & 0xffu, (sc4 >> 8) & 0xffu), max((sc4 >> 16) & 0xffu, (sc4 >> 24) & 0xffu));
        } else {
            raw[0] = raw[1] = raw[2] = raw[3] = make_uint4(0u, 0u, 0u, 0u);
        }
        const float my_ksc = ue8m0_val(emax);
        M8N8K4Acc acc[4];
#pragma unroll
        for (int hg = 0; hg < 4; ++hg) acc[hg].zero();
#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            const __half2 fac = ok ? fp4p_fac_h2((sc4 >> (8 * grp)) & 0xffu, emax) : __float2half2_rn(0.0f);
            const uint32_t words[4] = {raw[grp].x, raw[grp].y, raw[grp].z, raw[grp].w};
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                const uint32_t cw = words[w4];
                const uint32_t b0 = e2m1_pair_h2_mul(cw, fac);
                const uint32_t b1 = e2m1_pair_h2_mul(cw >> 8, fac);
                const uint32_t b2 = e2m1_pair_h2_mul(cw >> 16, fac);
                const uint32_t b3 = e2m1_pair_h2_mul(cw >> 24, fac);
                const int kcol = grp * 4 + w4;
#pragma unroll
                for (int hg = 0; hg < 4; ++hg) {
                    const uint4 qv = s_q[(hg * 8 + j) * LD_U4 + kcol];
                    acc[hg].mma_rc(qv.x, qv.y, b0, b1);
                    acc[hg].mma_rc(qv.z, qv.w, b2, b3);
                }
            }
        }
        float s0 = 0.0f, s1 = 0.0f, s4 = 0.0f, s5 = 0.0f;
#pragma unroll
        for (int hg = 0; hg < 4; ++hg) {
            s0 += fmaxf(acc[hg].v0, 0.0f) * wA[hg] + fmaxf(acc[hg].v2, 0.0f) * wB[hg];
            s1 += fmaxf(acc[hg].v1, 0.0f) * wA[hg] + fmaxf(acc[hg].v3, 0.0f) * wB[hg];
            s4 += fmaxf(acc[hg].v4, 0.0f) * wA[hg] + fmaxf(acc[hg].v6, 0.0f) * wB[hg];
            s5 += fmaxf(acc[hg].v5, 0.0f) * wA[hg] + fmaxf(acc[hg].v7, 0.0f) * wB[hg];
        }
        const float sa = (odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, odd ? s0 : s1, 1);
        const float sb = (odd ? s5 : s4) + __shfl_xor_sync(0xffffffffu, odd ? s4 : s5, 1);
        const float score = (is_lo ? sa : sb) + __shfl_xor_sync(0xffffffffu, is_lo ? sb : sa, 16);
        if (idx < n_slice) st_cs_f32(&out[(long long) t * out_stride + idx], ok ? (score * my_ksc) : -INFINITY);
    }
#else
    (void) q; (void) w; (void) kc_arg; (void) kp_arg; (void) kp_n_arg; (void) k_rows;
    (void) heads; (void) n_slice; (void) pos_beg; (void) start_pos; (void) srows;
    (void) cand; (void) cand_stride; (void) blk; (void) blk_shift;
    (void) lim; (void) out; (void) out_stride;
#endif
}

// ---- Wave S16 Shared-Prefix Candidate-Union Register-Key Indexer (blk == 8, L24/28/32/36 @ ctx > 16K) ----
// Deduplicates prefix candidate blocks across all queries sharing k_rows.pfx so each unique 8-key block is loaded
// from HBM2 ONCE into registers (1 quadpair = 1 blk=8 block, 16 blocks = 128 keys/CTA, cta_qmask skips irrelevant
// queries, zero host sync, zero per-call memset -> 19x-38x less ik traffic on par128_27k!).
namespace candunion {

constexpr int kMaxPfxBlks = 131072;   // covers full 1M context (1,048,576 / 8)
constexpr int kMaxEntries = 131072;   // covers T=64 * lk=2048

struct Scratch {
    int* head = nullptr;          // [kMaxPfxBlks], maintained at -1 between calls (0 memset/call)
    int* next = nullptr;          // [kMaxEntries]
    uint32_t* entry = nullptr;    // [kMaxEntries]: (t << 16) | bi
    int* uniq_blk = nullptr;      // [kMaxPfxBlks]
    uint32_t* sfx_entry = nullptr;// [kMaxEntries]
    int* counters = nullptr;      // [4]: [0]=u_cnt, [1]=sfx_cnt
};

static std::mutex g_mu;
static std::map<std::pair<int, cudaStream_t>, Scratch> g_map;

static bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_INDEX_CAND_UNION");
        return v != nullptr && std::atoi(v) != 0;   // opt-in: 0-VRAM stream_kernel+blk_shift ties/beats at 27K-262K on V100
    }();
    return on;
}

static bool get_or_alloc(cudaStream_t s, Scratch& out_sc, bool allow_alloc, size_t* bytes_out = nullptr) {
    if (bytes_out) *bytes_out = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_map.find({dev, s});
        if (it != g_map.end()) {
            out_sc = it->second;
            return out_sc.head != nullptr;
        }
    }
    if (!allow_alloc) return false;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;

    Scratch sc{};
    const size_t b_head = (size_t) kMaxPfxBlks * sizeof(int);
    const size_t b_next = (size_t) kMaxEntries * sizeof(int);
    const size_t b_ent  = (size_t) kMaxEntries * sizeof(uint32_t);
    const size_t b_uniq = (size_t) kMaxPfxBlks * sizeof(int);
    const size_t b_sfx  = (size_t) kMaxEntries * sizeof(uint32_t);
    const size_t b_cnt  = 4 * sizeof(int);
    if (cudaMalloc((void**) &sc.head, b_head) != cudaSuccess ||
        cudaMalloc((void**) &sc.next, b_next) != cudaSuccess ||
        cudaMalloc((void**) &sc.entry, b_ent) != cudaSuccess ||
        cudaMalloc((void**) &sc.uniq_blk, b_uniq) != cudaSuccess ||
        cudaMalloc((void**) &sc.sfx_entry, b_sfx) != cudaSuccess ||
        cudaMalloc((void**) &sc.counters, b_cnt) != cudaSuccess ||
        cudaMemsetAsync(sc.head, 0xff, b_head, s) != cudaSuccess ||
        cudaMemsetAsync(sc.counters, 0, b_cnt, s) != cudaSuccess) {
        (void) cudaGetLastError();
        if (sc.head) cudaFree(sc.head);
        if (sc.next) cudaFree(sc.next);
        if (sc.entry) cudaFree(sc.entry);
        if (sc.uniq_blk) cudaFree(sc.uniq_blk);
        if (sc.sfx_entry) cudaFree(sc.sfx_entry);
        if (sc.counters) cudaFree(sc.counters);
        std::lock_guard<std::mutex> lk(g_mu);
        g_map[{dev, s}] = Scratch{};
        return false;
    }
    if (bytes_out) *bytes_out = b_head + b_next + b_ent + b_uniq + b_sfx + b_cnt;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_map[{dev, s}] = sc;
    }
    out_sc = sc;
    return true;
}

__global__ void __launch_bounds__(256) cand_invert_kernel(
    const int* __restrict__ cand, int cand_stride, int n, int max_lk, int n_pfx_blks,
    Rows lim, IdxRowMap grp, float* __restrict__ out, long long out_stride,
    int* __restrict__ head, int* __restrict__ next, uint32_t* __restrict__ entry,
    int* __restrict__ uniq_blk, uint32_t* __restrict__ sfx_entry, int* __restrict__ counters) {
    __shared__ __align__(16) uint4 s_grp4[4];
    if (threadIdx.x == 0) {
        s_grp4[0] = grp.w[0];
        s_grp4[1] = grp.w[1];
        s_grp4[2] = grp.w[2];
        s_grp4[3] = grp.w[3];
    }
    __syncthreads();
    const int gi = (int) blockIdx.y;
    const int bi = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (bi >= max_lk) return;
    const int t = (int) reinterpret_cast<const uint8_t*>(s_grp4)[gi];
    int ln, lk;
    rows_at(lim, t, ln, lk);
    float* o = out + (long long) t * out_stride;
    if (bi >= lk) {
        const int base = bi * 8;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub)
            if (base + sub < n) o[base + sub] = -INFINITY;
        return;
    }
    const int b = cand[(size_t) t * cand_stride + bi];
    if (b < 0 || b * 8 >= ln) {
        const int base = bi * 8;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub)
            if (base + sub < n) o[base + sub] = -INFINITY;
        return;
    }
    const uint32_t packed = ((uint32_t) t << 16) | (uint32_t) bi;
    if (b < n_pfx_blks) {
        const int eid = gi * max_lk + bi;
        entry[eid] = packed;
        const int prev = atomicExch(&head[b], eid);
        next[eid] = prev;
        if (prev == -1) {
            const int u = atomicAdd(&counters[0], 1);
            uniq_blk[u] = b;
        }
    } else {
        const int si = atomicAdd(&counters[1], 1);
        if (si < kMaxEntries) sfx_entry[si] = packed;
    }
}

__global__ void __launch_bounds__(128, 3) indexer_m8n8k4_regkey_cand_kernel(
    const float* __restrict__ q, const float* __restrict__ w,
    const uint8_t* __restrict__ pfx, int heads, int n, Rows lim,
    float* __restrict__ out, long long out_stride,
    const int* __restrict__ head, const int* __restrict__ next,
    const uint32_t* __restrict__ entry, const int* __restrict__ uniq_blk,
    const int* __restrict__ counters) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    const int u_cnt = counters[0];
    const int u_base = (int) blockIdx.x * 16;
    if (u_base >= u_cnt) return;

    constexpr int HD = 128, LD_U4 = 17;
    __shared__ __align__(16) uint4 s_q[2][32 * LD_U4];
    __shared__ float s_w[2][32];
    __shared__ int s_blk[16];
    __shared__ int s_bi[16][64];
    __shared__ unsigned long long s_qmask;
    __shared__ int s_qlist[64];
    __shared__ int s_nq;
    __shared__ int s_has_dup;

    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1);
    const bool odd = (lane & 1) != 0, is_lo = (lane < 16);

    for (int i = tid; i < 16 * 64; i += 128) s_bi[i >> 6][i & 63] = -1;
    if (tid == 0) { s_qmask = 0ull; s_has_dup = 0; }
    __syncthreads();

    if (tid < 16) {
        const int u = u_base + tid;
        const int b = (u < u_cnt) ? uniq_blk[u] : -1;
        s_blk[tid] = b;
        if (b >= 0) {
            unsigned long long local_mask = 0ull;
            for (int eid = head[b]; eid != -1; eid = next[eid]) {
                const uint32_t pk = entry[eid];
                const int t = (int) (pk >> 16);
                const int bi = (int) (pk & 0xffffu);
                if (s_bi[tid][t] != -1) atomicOr(&s_has_dup, 1);
                s_bi[tid][t] = bi;
                local_mask |= (1ull << t);
            }
            if (local_mask != 0ull) atomicOr(&s_qmask, local_mask);
        }
    }
    __syncthreads();

    if (tid == 0) {
        unsigned long long m = s_qmask;
        int cnt = 0;
        while (m != 0ull) {
            const int t = __ffsll((long long) m) - 1;
            m &= m - 1ull;
            s_qlist[cnt++] = t;
        }
        s_nq = cnt;
    }
    __syncthreads();
    const int nq = s_nq;
    if (nq <= 0) return;

    const int bl = wp * 4 + qp;
    const int my_blk = s_blk[bl];
    const int key_idx = (my_blk >= 0) ? (my_blk * 8 + j) : -1;

    uint4 kb[16];
    float my_ksc = 0.0f;
    if (my_blk >= 0) {
        const uint8_t* kr = pfx + (size_t) key_idx * kv_row_bytes(kKvFp4p, HD);
        const uint32_t sc4 = ld_cs_u32(kr + 64);
        const uint32_t emax = max(max(sc4 & 0xffu, (sc4 >> 8) & 0xffu),
                                  max((sc4 >> 16) & 0xffu, (sc4 >> 24) & 0xffu));
        my_ksc = ue8m0_val(emax);
        uint4 raw[4];
        raw[0] = ld_cs_u4(kr + 0);
        raw[1] = ld_cs_u4(kr + 16);
        raw[2] = ld_cs_u4(kr + 32);
        raw[3] = ld_cs_u4(kr + 48);
#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            const __half2 fac = fp4p_fac_h2((sc4 >> (8 * grp)) & 0xffu, emax);
            const uint32_t ws4[4] = {raw[grp].x, raw[grp].y, raw[grp].z, raw[grp].w};
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                const uint32_t cw = ws4[w4];
                kb[grp * 4 + w4] = make_uint4(
                    e2m1_pair_h2_mul(cw, fac), e2m1_pair_h2_mul(cw >> 8, fac),
                    e2m1_pair_h2_mul(cw >> 16, fac), e2m1_pair_h2_mul(cw >> 24, fac));
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) kb[i] = make_uint4(0u, 0u, 0u, 0u);
    }

    const int q_h = tid >> 2, q_l4 = tid & 3;
    auto load_q = [&](int t, int slot) {
        uint4* dst = s_q[slot] + q_h * LD_U4 + q_l4 * 4;
        float qm = 0.0f;
        const bool q_ok = (q_h < heads);
        const float4* src = q_ok ? (reinterpret_cast<const float4*>(q + ((size_t) t * heads + q_h) * HD) + q_l4 * 8) : nullptr;
        float4 fv0[4];
        if (q_ok) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                fv0[i] = __ldg(src + i);
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(fv0[i].x), fabsf(fv0[i].y)), fmaxf(fabsf(fv0[i].z), fabsf(fv0[i].w))));
            }
#pragma unroll
            for (int i = 4; i < 8; ++i) {
                const float4 f = __ldg(src + i);
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
            }
        }
        qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 2));
        qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 1));
        if (q_ok) {
            const float inv = qm > 16384.0f ? fast_div_pos(1024.0f, qm) : 1.0f;
            const float qscl = qm > 16384.0f ? (qm * (1.0f / 1024.0f)) : 1.0f;
            if (q_l4 == 0) s_w[slot][q_h] = __ldg(w + (size_t) t * 64 + q_h) * qscl;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const __half2 h0 = __floats2half2_rn(fv0[2 * i].x * inv, fv0[2 * i].y * inv);
                const __half2 h1 = __floats2half2_rn(fv0[2 * i].z * inv, fv0[2 * i].w * inv);
                const __half2 h2 = __floats2half2_rn(fv0[2 * i + 1].x * inv, fv0[2 * i + 1].y * inv);
                const __half2 h3 = __floats2half2_rn(fv0[2 * i + 1].z * inv, fv0[2 * i + 1].w * inv);
                dst[i] = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float4 fa = __ldg(src + 4 + 2 * i);
                const float4 fb = __ldg(src + 5 + 2 * i);
                const __half2 h0 = __floats2half2_rn(fa.x * inv, fa.y * inv);
                const __half2 h1 = __floats2half2_rn(fa.z * inv, fa.w * inv);
                const __half2 h2 = __floats2half2_rn(fb.x * inv, fb.y * inv);
                const __half2 h3 = __floats2half2_rn(fb.z * inv, fb.w * inv);
                dst[2 + i] = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                                        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
            }
        } else {
            if (q_l4 == 0) s_w[slot][q_h] = 0.0f;
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[i] = z;
        }
    };

    load_q(s_qlist[0], 0);
    __syncthreads();

    const int has_dup = s_has_dup;
    for (int rt = 0; rt < nq; ++rt) {
        const int cur = rt & 1, nxt = cur ^ 1;
        const int t = s_qlist[rt];
        float s0 = 0.0f, s1 = 0.0f, s4 = 0.0f, s5 = 0.0f;
#pragma unroll
        for (int hg = 0; hg < 4; ++hg) {
            M8N8K4Acc acc;
            acc.zero();
            const uint4* qa = s_q[cur] + (hg * 8 + j) * LD_U4;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const uint4 qv = qa[k];
                const uint4 bv = kb[k];
                acc.mma_rc(qv.x, qv.y, bv.x, bv.y);
                acc.mma_rc(qv.z, qv.w, bv.z, bv.w);
            }
            const float wA = s_w[cur][hg * 8 + c_row];
            const float wB = s_w[cur][hg * 8 + c_row + 2];
            s0 += fmaxf(acc.v0, 0.0f) * wA + fmaxf(acc.v2, 0.0f) * wB;
            s1 += fmaxf(acc.v1, 0.0f) * wA + fmaxf(acc.v3, 0.0f) * wB;
            s4 += fmaxf(acc.v4, 0.0f) * wA + fmaxf(acc.v6, 0.0f) * wB;
            s5 += fmaxf(acc.v5, 0.0f) * wA + fmaxf(acc.v7, 0.0f) * wB;
        }
        const float sa = (odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, odd ? s0 : s1, 1);
        const float sb = (odd ? s5 : s4) + __shfl_xor_sync(0xffffffffu, odd ? s4 : s5, 1);
        const float score = (is_lo ? sa : sb) + __shfl_xor_sync(0xffffffffu, is_lo ? sb : sa, 16);
        const int bi = s_bi[bl][t];
        if (bi >= 0) {
            int ln, lk;
            rows_at(lim, t, ln, lk);
            const float val = (key_idx < ln) ? (score * my_ksc) : -INFINITY;
            if (!has_dup) {
                const int out_i = bi * 8 + j;
                if (out_i < n) st_cs_f32(&out[(long long) t * out_stride + out_i], val);
            } else {
                for (int eid = head[my_blk]; eid != -1; eid = next[eid]) {
                    const uint32_t pk = entry[eid];
                    if ((int) (pk >> 16) == t) {
                        const int out_i = (int) (pk & 0xffffu) * 8 + j;
                        if (out_i < n) st_cs_f32(&out[(long long) t * out_stride + out_i], val);
                    }
                }
            }
        }
        if (rt + 1 < nq) {
            load_q(s_qlist[rt + 1], nxt);
            __syncthreads();
        }
    }
#else
    (void) q; (void) w; (void) pfx; (void) heads; (void) n; (void) lim;
    (void) out; (void) out_stride; (void) head; (void) next; (void) entry; (void) uniq_blk; (void) counters;
#endif
}

// Scores any suffix candidate blocks (b >= n_pfx_blks) emitted into sfx_entry[0..sfx_cnt-1] (1 warp/block = 8 keys).
__global__ void __launch_bounds__(256) indexer_m8n8k4_cand_sfx_kernel(
    const float* __restrict__ q, const float* __restrict__ w, const KeyRows k_rows,
    const int* __restrict__ cand, int cand_stride, int heads, int n, Rows lim,
    float* __restrict__ out, long long out_stride,
    const uint32_t* __restrict__ sfx_entry, const int* __restrict__ counters) {
    const int sfx_cnt = min(counters[1], kMaxEntries);
    const int warp_id = (int) blockIdx.x * 8 + ((int) threadIdx.x >> 5);
    const int warp_stride = (int) gridDim.x * 8;
    const int lane = (int) threadIdx.x & 31;
    const int sub = lane & 7;
    const int h_grp = lane >> 3;   // 0..3 -> 8 heads each
    for (int si = warp_id; si < sfx_cnt; si += warp_stride) {
        const uint32_t pk = sfx_entry[si];
        const int t = (int) (pk >> 16);
        const int bi = (int) (pk & 0xffffu);
        const int out_i = bi * 8 + sub;
        if (out_i >= n) continue;
        int ln, lk;
        rows_at(lim, t, ln, lk);
        const int b = cand[(size_t) t * cand_stride + bi];
        const int p = b * 8 + sub;
        if (p < 0 || p >= ln) {
            if (h_grp == 0) st_cs_f32(&out[(long long) t * out_stride + out_i], -INFINITY);
            continue;
        }
        const uint8_t* const kc = (const uint8_t*) k_rows.p[t];
        const uint8_t* const kp = (const uint8_t*) k_rows.pfx[t];
        const int kp_n = kp != nullptr ? k_rows.pfx_n[t] : 0;
        const uint8_t* kr = kv_row_ptr(kc, kp, kp_n, p, kv_row_bytes(kKvFp4p, 128));
        const uint32_t sc4 = ld_cs_u32(kr + 64);
        uint4 raw[4];
        raw[0] = ld_cs_u4(kr + 0);
        raw[1] = ld_cs_u4(kr + 16);
        raw[2] = ld_cs_u4(kr + 32);
        raw[3] = ld_cs_u4(kr + 48);
        float part = 0.0f;
        for (int h = h_grp; h < heads; h += 4) {
            const float* qh = q + ((size_t) t * heads + h) * 128;
            float dot = 0.0f;
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const float ks = ue8m0_val((sc4 >> (8 * grp)) & 0xffu) * 16384.0f;
                const uint32_t ws[4] = {raw[grp].x, raw[grp].y, raw[grp].z, raw[grp].w};
                float gd = 0.0f;
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t cw = ws[wi];
                    const float* qc = qh + grp * 32 + wi * 8;
#pragma unroll
                    for (int x = 0; x < 8; ++x) gd += qc[x] * e2m1_val14(cw >> (4 * x));
                }
                dot += gd * ks;
            }
            part += fmaxf(dot, 0.0f) * w[(size_t) t * 64 + h];
        }
        part += __shfl_xor_sync(0xffffffffu, part, 8);
        part += __shfl_xor_sync(0xffffffffu, part, 16);
        if (h_grp == 0) st_cs_f32(&out[(long long) t * out_stride + out_i], part);
    }
}

// Restores touched head[uniq_blk[u]] = -1 and resets counters = 0 (single CTA + __syncthreads() -> zero cross-CTA race).
__global__ void __launch_bounds__(256) cand_cleanup_kernel(
    int* __restrict__ head, const int* __restrict__ uniq_blk, int* __restrict__ counters) {
    const int u_cnt = min(counters[0], kMaxPfxBlks);
    for (int u = (int) threadIdx.x; u < u_cnt; u += 256) head[uniq_blk[u]] = -1;
    __syncthreads();
    if (threadIdx.x == 0) {
        counters[0] = 0;
        counters[1] = 0;
    }
}

}  // namespace candunion
#endif

template <int HD, int KF>
__global__ void __launch_bounds__(kThreads) index_score_rows_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                                                    const KeyRows k_rows, int heads, int n,
                                                                    const int* __restrict__ cand, int cand_stride, int blk,
                                                                    Rows lim, float* __restrict__ out,
                                                                    long long out_stride, int pos_beg = 0) {
    extern __shared__ float qs[];
    const int t = blockIdx.y;
    const uint8_t* const kc = (const uint8_t*) k_rows.p[t];
    const uint8_t* const kc_pfx = (const uint8_t*) k_rows.pfx[t];
    const int kc_pfx_n = k_rows.pfx_n[t];
    for (int i = threadIdx.x; i < heads * HD; i += blockDim.x) qs[i] = q[(size_t) t * heads * HD + i];
    for (int i = threadIdx.x; i < heads; i += blockDim.x) qs[heads * HD + i] = w[(size_t) t * 64 + i];
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float* o = out + (long long) t * out_stride;
    int ln, lk;
    rows_at(lim, t, ln, lk);
    const int gidx = pos_beg + i;
    int p = gidx;
    if (cand != nullptr) {
        if (gidx >= lk * blk) {
            o[i] = -INFINITY;
            return;
        }
        p = cand[(size_t) t * cand_stride + gidx / blk] * blk + gidx % blk;
    }
    if (p >= ln) {
        o[i] = -INFINITY;
        return;
    }
    const uint8_t* kr = kv_row_ptr(kc, kc_pfx, kc_pfx_n, p, kv_row_bytes(KF, HD));
    float acc[32];
#pragma unroll
    for (int h = 0; h < 32; ++h) acc[h] = 0.0f;
#pragma unroll 2
    for (int c = 0; c < HD; c += 8) {
        float kv[8];
        if (KF == kKvFp4p) {
            const uint32_t cw = *(const uint32_t*) (kr + c / 2);
            const float ks = ue8m0_val(kr[HD / 2 + c / 32]);
#pragma unroll
            for (int x = 0; x < 8; ++x) kv[x] = e2m1_val14(cw >> (4 * x)) * 16384.0f * ks;
        } else {
            const uint4 raw = *(const uint4*) (kr + c * 2);
            const uint16_t* b = (const uint16_t*) &raw;
#pragma unroll
            for (int x = 0; x < 8; ++x) kv[x] = bf16f(b[x]);
        }
#pragma unroll
        for (int h = 0; h < 32; ++h) {
            if (h >= heads) break;
            const float* qh = qs + h * HD + c;
#pragma unroll
            for (int x = 0; x < 8; ++x) acc[h] += qh[x] * kv[x];
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < 32; ++h) {
        if (h >= heads) break;
        s += fmaxf(acc[h], 0.0f) * qs[heads * HD + h];
    }
    o[i] = s;
}

__device__ __forceinline__ uint32_t ord_key(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// a block a row: bit-exact lower-bound pre-filter (per-thread max over disjoint partition => exact 32-bit
// k-th largest thread maximum lb <= global thr; zero-atomic ascending compaction into 16 KiB SMEM => 2 CTAs/SM
// occupancy, in-SMEM radix select + tie-preserving ascending emission; falls back cleanly if > kCap survive).
__global__ void __launch_bounds__(1024, 2) topk_kernel(const float* __restrict__ vals, long long stride, Rows r,
                                                       const int* __restrict__ cand, int cand_stride, int blk,
                                                       int* __restrict__ out, int out_stride) {
    constexpr int kCap = 2048;
    __shared__ uint32_t cand_u[kCap];
    __shared__ int cand_i[kCap];
    __shared__ unsigned hist[256];
    __shared__ uint32_t prefix_s, mask_s;
    __shared__ int remaining_s, cnt_gt, cnt_eq, sh_nc;
    __shared__ int wgt[32], weq[32];

    const int t = blockIdx.x, tid = (int) threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5, nw = blockDim.x >> 5;
    const unsigned below = (1u << lane) - 1u;
    int n, k;
    rows_at(r, t, n, k);
    vals += (long long) t * stride;
    out += (size_t) t * out_stride;
    const int* cd = cand != nullptr ? cand + (size_t) t * cand_stride : nullptr;
    if (n <= 0) return;
    if (k >= n) {
        for (int i = tid; i < n; i += blockDim.x) out[i] = cd != nullptr ? cd[i / blk] * blk + i % blk : i;
        return;
    }

    bool use_smem = false;
    uint32_t lb = 0u;
    const bool try_pf = (n >= 2048 && k > 0 && k < 1024);
    const bool vec4_ok = try_pf && (n >= 4096) && (((uintptr_t) vals & 15u) == 0u);
    const int n4 = n >> 2;

    if (try_pf) {
        // Pass 0: zero-atomic per-thread max over disjoint partition of vals[0..n-1]
        uint32_t my_max = 0u;
        if (vec4_ok) {
            const float4* v4 = (const float4*) vals;
            for (int i = tid; i < n4; i += 1024) {
                const float4 f = v4[i];
                my_max = max(my_max, ord_key(f.x));
                my_max = max(my_max, ord_key(f.y));
                my_max = max(my_max, ord_key(f.z));
                my_max = max(my_max, ord_key(f.w));
            }
            for (int i = (n4 << 2) + tid; i < n; i += 1024) my_max = max(my_max, ord_key(vals[i]));
        } else {
            for (int i = tid; i < n; i += 1024) my_max = max(my_max, ord_key(vals[i]));
        }
        // Exact 32-bit k-th largest among the 1024 thread maxima (in registers, <= 1024 atomics/pass)
        if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = k; sh_nc = 0; }
        __syncthreads();
#pragma unroll
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (tid < 256) hist[tid] = 0u;
            __syncthreads();
            const uint32_t prefix = prefix_s, mask = mask_s;
            if ((my_max & mask) == prefix) atomicAdd(&hist[(my_max >> shift) & 0xffu], 1u);
            __syncthreads();
            if (tid == 0) {
                const int rem = remaining_s;
                int cum = 0;
                for (int d = 255; d >= 0; --d) {
                    const int h = (int) hist[d];
                    if (cum + h >= rem) {
                        prefix_s = prefix | ((uint32_t) d << shift);
                        mask_s = mask | (0xffu << shift);
                        remaining_s = rem - cum;
                        break;
                    }
                    cum += h;
                }
            }
            __syncthreads();
        }
        lb = prefix_s;

        // Pass 1: zero-atomic strictly-ascending compaction into SMEM cand_u/cand_i[kCap]
        const bool active = (my_max >= lb);
        if (vec4_ok) {
            const float4* v4 = (const float4*) vals;
            for (int q0 = 0; q0 < n4 && sh_nc <= kCap; q0 += 1024) {
                const int q = q0 + tid;
                uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
                int m = 0;
                if (active && q < n4) {
                    const float4 f = v4[q];
                    u0 = ord_key(f.x); u1 = ord_key(f.y); u2 = ord_key(f.z); u3 = ord_key(f.w);
                    m = (int) (u0 >= lb) + (int) (u1 >= lb) + (int) (u2 >= lb) + (int) (u3 >= lb);
                }
                int ws = m;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int a = __shfl_up_sync(0xffffffffu, ws, o);
                    if (lane >= o) ws += a;
                }
                if (lane == 31) wgt[wid] = ws;
                __syncthreads();
                if (wid == 0) {
                    const int g0 = lane < nw ? wgt[lane] : 0;
                    int gs = g0;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int a = __shfl_up_sync(0xffffffffu, gs, o);
                        if (lane >= o) gs += a;
                    }
                    if (lane < nw) wgt[lane] = sh_nc + gs - g0;
                    __syncwarp();
                    if (lane == 31) sh_nc += gs;
                }
                __syncthreads();
                if (m > 0 && sh_nc <= kCap) {
                    int pos = wgt[wid] + (ws - m);
                    const int base = q << 2;
                    if (u0 >= lb) { cand_u[pos] = u0; cand_i[pos] = base + 0; ++pos; }
                    if (u1 >= lb) { cand_u[pos] = u1; cand_i[pos] = base + 1; ++pos; }
                    if (u2 >= lb) { cand_u[pos] = u2; cand_i[pos] = base + 2; ++pos; }
                    if (u3 >= lb) { cand_u[pos] = u3; cand_i[pos] = base + 3; ++pos; }
                }
                __syncthreads();
            }
            const int tail0 = n4 << 2;
            if (tail0 < n && sh_nc <= kCap) {
                const int i = tail0 + tid;
                const uint32_t u = (active && i < n) ? ord_key(vals[i]) : 0u;
                const bool ok = active && i < n && u >= lb;
                const unsigned b = __ballot_sync(0xffffffffu, ok);
                if (lane == 0) wgt[wid] = __popc(b);
                __syncthreads();
                if (wid == 0) {
                    const int g0 = lane < nw ? wgt[lane] : 0;
                    int gs = g0;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int a = __shfl_up_sync(0xffffffffu, gs, o);
                        if (lane >= o) gs += a;
                    }
                    if (lane < nw) wgt[lane] = sh_nc + gs - g0;
                    __syncwarp();
                    if (lane == 31) sh_nc += gs;
                }
                __syncthreads();
                if (ok && sh_nc <= kCap) {
                    const int pos = wgt[wid] + __popc(b & below);
                    cand_u[pos] = u;
                    cand_i[pos] = i;
                }
                __syncthreads();
            }
        } else {
            for (int i0 = 0; i0 < n && sh_nc <= kCap; i0 += 1024) {
                const int i = i0 + tid;
                const uint32_t u = (active && i < n) ? ord_key(vals[i]) : 0u;
                const bool ok = active && i < n && u >= lb;
                const unsigned b = __ballot_sync(0xffffffffu, ok);
                if (lane == 0) wgt[wid] = __popc(b);
                __syncthreads();
                if (wid == 0) {
                    const int g0 = lane < nw ? wgt[lane] : 0;
                    int gs = g0;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int a = __shfl_up_sync(0xffffffffu, gs, o);
                        if (lane >= o) gs += a;
                    }
                    if (lane < nw) wgt[lane] = sh_nc + gs - g0;
                    __syncwarp();
                    if (lane == 31) sh_nc += gs;
                }
                __syncthreads();
                if (ok && sh_nc <= kCap) {
                    const int pos = wgt[wid] + __popc(b & below);
                    cand_u[pos] = u;
                    cand_i[pos] = i;
                }
                __syncthreads();
            }
        }
        use_smem = (sh_nc >= k && sh_nc <= kCap);
    }

    if (tid == 0) {
        prefix_s = 0u;
        mask_s = 0u;
        remaining_s = k;
        cnt_gt = 0;
        cnt_eq = 0;
    }
    __syncthreads();

    if (use_smem) {
        const int nc = sh_nc;
#pragma unroll
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (tid < 256) hist[tid] = 0u;
            __syncthreads();
            const uint32_t prefix = prefix_s, mask = mask_s;
            for (int i = tid; i < nc; i += 1024) {
                const uint32_t u = cand_u[i];
                if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 0xffu], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                const int rem = remaining_s;
                int cum = 0;
                for (int d = 255; d >= 0; --d) {
                    const int h = (int) hist[d];
                    if (cum + h >= rem) {
                        prefix_s = prefix | ((uint32_t) d << shift);
                        mask_s = mask | (0xffu << shift);
                        remaining_s = rem - cum;
                        break;
                    }
                    cum += h;
                }
            }
            __syncthreads();
        }
        const uint32_t thr = prefix_s;
        const int remaining = remaining_s;
        const int n_gt = k - remaining;
        for (int i0 = 0; i0 < nc; i0 += 1024) {
            const int idx = i0 + tid;
            const uint32_t u = idx < nc ? cand_u[idx] : 0u;
            const bool gt = idx < nc && u > thr, eq = idx < nc && u == thr;
            const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) { wgt[wid] = __popc(bg); weq[wid] = __popc(be); }
            __syncthreads();
            if (wid == 0) {
                const int g0 = lane < nw ? wgt[lane] : 0, e0 = lane < nw ? weq[lane] : 0;
                int gs = g0, es = e0;
                for (int o = 1; o < 32; o <<= 1) {
                    const int a = __shfl_up_sync(0xffffffffu, gs, o), b = __shfl_up_sync(0xffffffffu, es, o);
                    if (lane >= o) { gs += a; es += b; }
                }
                if (lane < nw) { wgt[lane] = cnt_gt + gs - g0; weq[lane] = cnt_eq + es - e0; }
                __syncwarp();
                if (lane == 31) { cnt_gt += gs; cnt_eq += es; }
            }
            __syncthreads();
            int slot = -1;
            if (gt) slot = wgt[wid] + __popc(bg & below);
            else if (eq) {
                const int e = weq[wid] + __popc(be & below);
                if (e < remaining) slot = n_gt + e;
            }
            if (slot >= 0) {
                const int ii = cand_i[idx];
                out[slot] = cd != nullptr ? cd[ii / blk] * blk + ii % blk : ii;
            }
            __syncthreads();
        }
        return;
    }

    // Exact fallback (pathological >2048 ties at threshold, n < 2048, or k >= 1024)
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();
        const uint32_t prefix = prefix_s, mask = mask_s;
        for (int i = tid; i < n; i += blockDim.x) {
            const uint32_t u = ord_key(vals[i]);
            if (u >= lb && (u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            const int rem = remaining_s;
            int cum = 0;
            for (int d = 255; d >= 0; --d) {
                const int h = (int) hist[d];
                if (cum + h >= rem) {
                    prefix_s = prefix | ((uint32_t) d << shift);
                    mask_s = mask | (0xffu << shift);
                    remaining_s = rem - cum;
                    break;
                }
                cum += h;
            }
        }
        __syncthreads();
    }
    const uint32_t thr = prefix_s;
    const int remaining = remaining_s;
    const int n_gt = k - remaining;
    for (int i0 = 0; i0 < n; i0 += blockDim.x) {
        const int i = i0 + tid;
        const uint32_t u = i < n ? ord_key(vals[i]) : 0u;
        const bool gt = i < n && u > thr, eq = i < n && u == thr;
        const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) { wgt[wid] = __popc(bg); weq[wid] = __popc(be); }
        __syncthreads();
        if (wid == 0) {
            const int g0 = lane < nw ? wgt[lane] : 0, e0 = lane < nw ? weq[lane] : 0;
            int gs = g0, es = e0;
            for (int o = 1; o < 32; o <<= 1) {
                const int a = __shfl_up_sync(0xffffffffu, gs, o), b = __shfl_up_sync(0xffffffffu, es, o);
                if (lane >= o) { gs += a; es += b; }
            }
            if (lane < nw) { wgt[lane] = cnt_gt + gs - g0; weq[lane] = cnt_eq + es - e0; }
            __syncwarp();
            if (lane == 31) { cnt_gt += gs; cnt_eq += es; }
        }
        __syncthreads();
        int slot = -1;
        if (gt) slot = wgt[wid] + __popc(bg & below);
        else if (eq) {
            const int e = weq[wid] + __popc(be & below);
            if (e < remaining) slot = n_gt + e;
        }
        if (slot >= 0) out[slot] = cd != nullptr ? cd[i / blk] * blk + i % blk : i;
        __syncthreads();
    }
}

__global__ void block_max_kernel(const float* __restrict__ score, long long stride, Rows r, int blk,
                                 float* __restrict__ bm, long long bm_stride) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    int n, k_;
    rows_at(r, t, n, k_);
    const int nb = (n + blk - 1) / blk;
    if (b >= nb) return;
    float m = -INFINITY;
    for (int j = 0; j < blk; ++j) {
        const int p = b * blk + j;
        if (p < n) m = fmaxf(m, score[(long long) t * stride + p]);
    }
    if (b == (n - 1) / blk) m = INFINITY;   // the newest position's block is pinned in
    bm[(long long) t * bm_stride + b] = m;
}

// Coalesced blk==8 specialization: 2 threads/block reading float4 via ld.global.cs + 1-step xor-1 shuffle (0-ULP).
__global__ void __launch_bounds__(kThreads) block_max_blk8_kernel(const float* __restrict__ score, long long stride,
                                                                  Rows r, float* __restrict__ bm, long long bm_stride) {
    const int tid = (int) blockIdx.x * kThreads + (int) threadIdx.x;
    const int b = tid >> 1, half = tid & 1;
    const int t = (int) blockIdx.y;
    int n, k_;
    rows_at(r, t, n, k_);
    const int nb = (n + 7) >> 3;
    const float* row = score + (long long) t * stride;
    float m = -INFINITY;
    if (b < nb) {
        const int p0 = b * 8 + half * 4;
        if (p0 + 4 <= n) {
            const uint4 raw = ld_cs_u4(row + p0);
            const float f0 = __uint_as_float(raw.x), f1 = __uint_as_float(raw.y);
            const float f2 = __uint_as_float(raw.z), f3 = __uint_as_float(raw.w);
            m = fmaxf(fmaxf(f0, f1), fmaxf(f2, f3));
        } else {
            for (int j = 0; j < 4; ++j)
                if (p0 + j < n) m = fmaxf(m, row[p0 + j]);
        }
    }
    const float other = __shfl_xor_sync(0xffffffffu, m, 1);
    if (b < nb && half == 0) {
        float mf = fmaxf(m, other);
        if (b == ((n - 1) >> 3)) mf = INFINITY;
        bm[(long long) t * bm_stride + b] = mf;
    }
}

// Warp-coalesced block_max for blk >= 32 (1 warp per block, 0-ULP).
__global__ void __launch_bounds__(kThreads) block_max_warp_kernel(const float* __restrict__ score, long long stride,
                                                                  Rows r, int blk, float* __restrict__ bm,
                                                                  long long bm_stride) {
    const int wp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const int b = (int) blockIdx.x * (kThreads / 32) + wp;
    const int t = (int) blockIdx.y;
    int n, k_;
    rows_at(r, t, n, k_);
    const int nb = (n + blk - 1) / blk;
    if (n <= 0 || b >= nb) return;
    const float* row = score + (long long) t * stride;
    const int p0 = b * blk, p1 = min(n, p0 + blk);
    float m = -INFINITY;
    for (int p = p0 + lane; p < p1; p += 32) m = fmaxf(m, row[p]);
    m = warp_max(m);
    if (lane == 0) bm[(long long) t * bm_stride + b] = (b == (n - 1) / blk) ? INFINITY : m;
}

// (DS4_TP_IDX_SPLIT) Block-max over local slice [pos_beg, pos_end) (pos_beg % blk == 0), pinning ONLY the true
// global last block (n_global - 1) / blk so rank 0 never spuriously pins mid/blk - 1.
__global__ void __launch_bounds__(kThreads) block_max_slice_blk8_kernel(
    const float* __restrict__ score, long long stride, Rows r_global, int pos_beg, int pos_end,
    float* __restrict__ bm, long long bm_stride) {
    const int tid = (int) blockIdx.x * kThreads + (int) threadIdx.x;
    const int b = tid >> 1, half = tid & 1;
    const int t = (int) blockIdx.y;
    int n_glob, k_;
    rows_at(r_global, t, n_glob, k_);
    const int n_loc = max(0, min(n_glob, pos_end) - pos_beg);
    const int nb = (n_loc + 7) >> 3;
    const float* row = score + (long long) t * stride;
    float m = -INFINITY;
    if (b < nb) {
        const int p0 = b * 8 + half * 4;
        if (p0 + 4 <= n_loc) {
            const uint4 raw = ld_cs_u4(row + p0);
            const float f0 = __uint_as_float(raw.x), f1 = __uint_as_float(raw.y);
            const float f2 = __uint_as_float(raw.z), f3 = __uint_as_float(raw.w);
            m = fmaxf(fmaxf(f0, f1), fmaxf(f2, f3));
        } else {
            for (int j = 0; j < 4; ++j)
                if (p0 + j < n_loc) m = fmaxf(m, row[p0 + j]);
        }
    }
    const float other = __shfl_xor_sync(0xffffffffu, m, 1);
    if (b < nb && half == 0) {
        float mf = fmaxf(m, other);
        const int glob_b = (pos_beg >> 3) + b;
        if (n_glob > 0 && glob_b == ((n_glob - 1) >> 3)) mf = INFINITY;
        bm[(long long) t * bm_stride + b] = mf;
    }
}

__global__ void __launch_bounds__(kThreads) block_max_slice_kernel(
    const float* __restrict__ score, long long stride, Rows r_global, int pos_beg, int pos_end, int blk,
    float* __restrict__ bm, long long bm_stride) {
    const int b = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x, t = (int) blockIdx.y;
    int n_glob, k_;
    rows_at(r_global, t, n_glob, k_);
    const int n_loc = max(0, min(n_glob, pos_end) - pos_beg);
    const int nb = (n_loc + blk - 1) / blk;
    if (b >= nb) return;
    float m = -INFINITY;
    for (int j = 0; j < blk; ++j) {
        const int p = b * blk + j;
        if (p < n_loc) m = fmaxf(m, score[(long long) t * stride + p]);
    }
    const int glob_b = (pos_beg / blk) + b;
    if (n_glob > 0 && glob_b == (n_glob - 1) / blk) m = INFINITY;
    bm[(long long) t * bm_stride + b] = m;
}

// ---------------------------------------------------------------- sparse attention, a block a (head, query)
constexpr int kAttTile = 64;

__device__ __forceinline__ void attn_rows_at(const AttnRows& ar, int t, int& w0, int& n_win, int& n_sel) {
    if (ar.gen) {
        const long long eff_p0 = (ar.pos_ptr != nullptr)
                                     ? (ar.pos_per_row ? ((long long) ar.pos_ptr[t] - (long long) (ar.t0 + t))
                                                       : (long long) (*ar.pos_ptr))
                                     : ar.p0;
        const long long ta = ar.t0 + t, pa = eff_p0 + ta;
        const long long first = max((long long) ar.win - eff_p0, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? min(ar.kcap, div_pos_fast(pa + 1, ar.R)) : 0;
    } else {
        n_win = ar.nwin[t];
        n_sel = ar.nsel[t];
        w0 = ar.win0[t];
    }
}

// kContig: query t's selected rows are ckv's rows t * sel_stride .. (the scratch of rows decoded once a query) - read
// without sel, a warp's rows of a tile loaded kPre at a time before their dots (0: as the BF16 kernel); the
// arithmetic the same
template <bool kContig, int kPre = 0>
__global__ void __launch_bounds__(kThreads) sparse_attn_kernel(const float* __restrict__ q,
                                                               const uint16_t* __restrict__ win,
                                                               const uint16_t* __restrict__ ckv,
                                                               const int* __restrict__ sel, int sel_stride,
                                                               AttnRows ar, const float* __restrict__ sink, int heads,
                                                               int d, float scale, float* __restrict__ out) {
    // d == 512: a thread owns 2 output values, a lane 16 of a row's dot
    const int h = blockIdx.x, t = blockIdx.y;
    int n_win, n_sel, w0;
    attn_rows_at(ar, t, w0, n_win, n_sel);
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    __shared__ float qs[512];
    __shared__ float sc[kAttTile];
    __shared__ const uint16_t* rows[kAttTile];
    __shared__ float m_run_s, tile_scale_s, den_s;
    for (int i = threadIdx.x; i < d; i += blockDim.x) qs[i] = q[((size_t) t * heads + h) * d + i];
    if (threadIdx.x == 0) {
        m_run_s = -1e30f;
        den_s = 0.0f;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    float o0 = 0.0f, o1 = 0.0f;
    const int total = n_win + n_sel;
    for (int t0 = 0; t0 < total; t0 += kAttTile) {
        const int nt = min(kAttTile, total - t0);
        if (threadIdx.x < nt) {
            const int j = t0 + threadIdx.x;
            rows[threadIdx.x] = j < n_win ? wbase + (size_t) j * d
                                          : ckv + (kContig ? (size_t) t * sel_stride + (j - n_win) : (size_t) sl[j - n_win]) * d;
        }
        __syncthreads();
        if (kContig && kPre > 0) {   // the warp's rows of the tile (wp, wp + 8, ..), kPre loads at a time, then dots
#pragma unroll
            for (int k0 = 0; k0 < kAttTile / 8; k0 += (kPre > 0 ? kPre : 1)) {
                uint4 ra[kPre > 0 ? kPre : 1], rb[kPre > 0 ? kPre : 1];
#pragma unroll
                for (int k = 0; k < kPre; ++k) {
                    const int jj = wp + 8 * (k0 + k);
                    if (jj < nt) {
                        ra[k] = *(const uint4*) (rows[jj] + lane * 16);
                        rb[k] = *(const uint4*) (rows[jj] + lane * 16 + 8);
                    }
                }
#pragma unroll
                for (int k = 0; k < kPre; ++k) {
                    const int jj = wp + 8 * (k0 + k);
                    if (jj < nt) {
                        const uint16_t* pa = (const uint16_t*) &ra[k];
                        const uint16_t* pb = (const uint16_t*) &rb[k];
                        float s = 0.0f;
#pragma unroll
                        for (int x = 0; x < 8; ++x) s += qs[lane * 16 + x] * bf16f(pa[x]);
#pragma unroll
                        for (int x = 0; x < 8; ++x) s += qs[lane * 16 + 8 + x] * bf16f(pb[x]);
                        s = warp_sum(s);
                        if (lane == 0) sc[jj] = s * scale;
                    }
                }
            }
        } else
            for (int jj = wp; jj < nt; jj += kThreads / 32) {
                const uint16_t* rr = rows[jj];
                const uint4 a = *(const uint4*) (rr + lane * 16);
                const uint4 b = *(const uint4*) (rr + lane * 16 + 8);
                const uint16_t* pa = (const uint16_t*) &a;
                const uint16_t* pb = (const uint16_t*) &b;
                float s = 0.0f;
#pragma unroll
                for (int x = 0; x < 8; ++x) s += qs[lane * 16 + x] * bf16f(pa[x]);
#pragma unroll
                for (int x = 0; x < 8; ++x) s += qs[lane * 16 + 8 + x] * bf16f(pb[x]);
                s = warp_sum(s);
                if (lane == 0) sc[jj] = s * scale;
            }
        __syncthreads();
        if (wp == 0) {
            float m = -INFINITY;
            for (int j = lane; j < nt; j += 32) m = fmaxf(m, sc[j]);
            m = warp_max(m);
            const float m_old = m_run_s;
            const float m_new = fmaxf(m_old, m);
            float s = 0.0f;
            for (int j = lane; j < nt; j += 32) {
                const float p = expf(sc[j] - m_new);
                sc[j] = p;
                s += p;
            }
            s = warp_sum(s);
            __syncwarp();
            if (lane == 0) {
                tile_scale_s = expf(m_old - m_new);
                den_s = den_s * tile_scale_s + s;
                m_run_s = m_new;
            }
        }
        __syncthreads();
        const float cs = tile_scale_s;
        o0 *= cs;
        o1 *= cs;
        const int c = threadIdx.x * 2;
        if (kContig && kPre > 0) {   // (eight rows' loads at once)
#pragma unroll 8
            for (int j = 0; j < nt; ++j) {
                const uint32_t pr = *(const uint32_t*) (rows[j] + c);
                o0 += sc[j] * bf16f((uint16_t) (pr & 0xffffu));
                o1 += sc[j] * bf16f((uint16_t) (pr >> 16));
            }
        } else
            for (int j = 0; j < nt; ++j) {
                const uint32_t pr = *(const uint32_t*) (rows[j] + c);
                o0 += sc[j] * bf16f((uint16_t) (pr & 0xffffu));
                o1 += sc[j] * bf16f((uint16_t) (pr >> 16));
            }
        __syncthreads();
    }
    const float den = den_s + expf(sink[h] - m_run_s);
    const int c = threadIdx.x * 2;
    float* ov = out + ((size_t) t * heads + h) * d;
    ov[c] = o0 / den;
    ov[c + 1] = o1 / den;
}

// ---------------------------------------------------------------- sparse attention over the packed compressed rows
// G heads of one query a block (8 / G warps a head): each pass stages 16 of a tile's rows in shared memory as BF16
// (the window's rows as they are; the packed rows decoded - exact in BF16), once for all G heads, through one 16-byte
// load a thread.  Each head's arithmetic is sparse_attn_kernel's, operation for operation: its tiles of 64 rows, its
// dots by a warp's lanes (16 values each, in order) and the same butterfly, its softmax by one warp the same way, each
// output value's weighted sum by the same thread in row order - the same bits for any G.
constexpr int kStage = 16;   // rows a pass stages (a thread: 32 values of one)

// values part * 32 .. + 32 of a packed compressed row (kKvFp4, 512 values) as BF16 into dst[0 .. 4) (exact: the
// values are E2M1 times an E4M3 scale)
__device__ __forceinline__ void unpack32(const uint8_t* rr, int part, uint4* dst) {
    const uint4 cw = ld_cs_u4(rr + part * 16);   // 32 codes, two scale groups
    const float k0 = e4m3_value((uint8_t) ld_cs_u8(rr + 256 + part * 2)) * 16384.0f;
    const float k1 = e4m3_value((uint8_t) ld_cs_u8(rr + 256 + part * 2 + 1)) * 16384.0f;
    const uint32_t wv[4] = {cw.x, cw.y, cw.z, cw.w};
    uint32_t o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {   // values 2i, 2i + 1 (the low and the high nibble of byte i)
        const uint32_t b = wv[i >> 2] >> (8 * (i & 3));
        const float ks = i < 8 ? k0 : k1;
        const float lo = e2m1_val14(b) * ks, hi = e2m1_val14(b >> 4) * ks;   // (exact: their BF16 bits)
        o[i] = (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
    }
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
    dst[2] = make_uint4(o[8], o[9], o[10], o[11]);
    dst[3] = make_uint4(o[12], o[13], o[14], o[15]);
}

// a few queries' attention (a decode step, a short window): the rows each query selects decoded once to BF16 rows -
// out[t * cap + i] = ckv[sel[t][i]] for i < the query's n_sel - for the BF16 kernel reading them in place (once a
// query, not once a head)
__global__ void __launch_bounds__(kThreads) unpack_sel_kernel(const uint8_t* __restrict__ ckv,
                                                              const int* __restrict__ sel, int sel_stride, AttnRows ar,
                                                              int cap, uint16_t* __restrict__ out,
                                                              const uint8_t* __restrict__ ckv_pfx, int ckv_pfx_n) {
    const int t = blockIdx.y, i = blockIdx.x * kStage + (int) (threadIdx.x >> 4), part = threadIdx.x & 15;
    int w0, n_win, n_sel;
    attn_rows_at(ar, t, w0, n_win, n_sel);
    if (i >= n_sel) return;
    const size_t r = (size_t) t * cap + i;
    const uint8_t* row = kv_row_ptr(ckv, ckv_pfx, ckv_pfx_n, sel[(size_t) t * sel_stride + i], kv_row_bytes(kKvFp4, 512));
    unpack32(row, part, (uint4*) (out + r * 512 + part * 32));
}

__global__ void __launch_bounds__(kThreads) unpack_sel_rows_kernel(const AttnCkv c, const int* __restrict__ sel,
                                                                   int sel_stride, AttnRows ar, int cap,
                                                                   uint16_t* __restrict__ out) {
    const int t = blockIdx.y, i = blockIdx.x * kStage + (int) (threadIdx.x >> 4), part = threadIdx.x & 15;
    if (i >= ar.nsel[t]) return;
    const size_t r = (size_t) t * cap + i;
    const uint8_t* row = kv_row_ptr((const uint8_t*) c.ckv[t], (const uint8_t*) c.pfx[t], c.pfx_n[t],
                                    sel[(size_t) t * sel_stride + i], kv_row_bytes(kKvFp4, 512));
    unpack32(row, part, (uint4*) (out + r * 512 + part * 32));
}

template <int G>
__global__ void __launch_bounds__(kThreads) sparse_attn_packed_kernel(const float* __restrict__ q,
                                                                      const uint16_t* __restrict__ win,
                                                                      const uint8_t* __restrict__ ckv,
                                                                      const int* __restrict__ sel, int sel_stride,
                                                                      AttnRows ar, const float* __restrict__ sink,
                                                                      int heads, float scale, float* __restrict__ out,
                                                                      const uint8_t* __restrict__ ckv_pfx, int ckv_pfx_n) {
    constexpr int d = 512, W = 8 / G;   // (kThreads / 32 warps)
    const int hb = blockIdx.x * G, t = blockIdx.y;
    int n_win, n_sel, w0;
    attn_rows_at(ar, t, w0, n_win, n_sel);
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    __shared__ __align__(16) uint16_t tile[kStage * d];
    __shared__ float sc[G][kAttTile];
    __shared__ const uint8_t* rows[kAttTile];
    __shared__ float m_run_s[G], tile_scale_s[G], den_s[G];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, gw = wp / W, wr = wp % W;
    const float* q_lane = q + ((size_t) t * heads + hb + gw) * d + lane * 16;
    float qr[G <= 4 ? 16 : 1];   // this lane's 16 values of its warp's head (G > 4 reads from L1 on demand to avoid register spills)
    if constexpr (G <= 4) {
#pragma unroll
        for (int x = 0; x < 16; ++x) qr[x] = q_lane[x];
    }
    if (threadIdx.x < G) {
        m_run_s[threadIdx.x] = -1e30f;
        den_s[threadIdx.x] = 0.0f;
    }
    float o0[G], o1[G];
#pragma unroll
    for (int g = 0; g < G; ++g) o0[g] = o1[g] = 0.0f;
    const int c = threadIdx.x * 2;
    const int sr = threadIdx.x >> 4, part = threadIdx.x & 15;   // the staging: a thread's row and 32 values
    // rows [s0, s0 + n) of the tile at t0 into tile[] as BF16
    auto stage = [&](int t0, int s0, int n) {
        if (sr >= n) return;
        const int j = s0 + sr;
        uint4* dst = (uint4*) (tile + sr * d + part * 32);
        if (t0 + j < n_win) {   // a window row: BF16 already
            const uint4* src = (const uint4*) (rows[j] + part * 64);
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = src[3];
            return;
        }
        unpack32(rows[j], part, dst);
    };
    const int total = n_win + n_sel;
    for (int t0 = 0; t0 < total; t0 += kAttTile) {
        const int nt = min(kAttTile, total - t0);
        if (threadIdx.x < nt) {
            const int j = t0 + threadIdx.x;
            rows[threadIdx.x] = j < n_win ? (const uint8_t*) (wbase + (size_t) j * d)
                                          : kv_row_ptr(ckv, ckv_pfx, ckv_pfx_n, sl[j - n_win], crow);
        }
        __syncthreads();
        for (int s0 = 0; s0 < nt; s0 += kStage) {   // the dots
            const int n = min(kStage, nt - s0);
            stage(t0, s0, n);
            __syncthreads();
            if constexpr (G <= 4) {
#if !defined(STRATA_USE_HIP)   // (HIP leaves a loop with shuffles and a remainder rolled anyway)
#pragma unroll 2
#endif
                for (int r = wr; r < n; r += W) {   // (two rows' chains at once)
                    const uint16_t* vr = tile + r * d + lane * 16;
                    const uint4 a = *(const uint4*) vr;
                    const uint4 b = *(const uint4*) (vr + 8);
                    const uint16_t* pa = (const uint16_t*) &a;
                    const uint16_t* pb = (const uint16_t*) &b;
                    float s = 0.0f;
#pragma unroll
                    for (int x = 0; x < 8; ++x) s += qr[x] * bf16f(pa[x]);
#pragma unroll
                    for (int x = 0; x < 8; ++x) s += qr[8 + x] * bf16f(pb[x]);
                    s = warp_sum(s);
                    if (lane == 0) sc[gw][s0 + r] = s * scale;
                }
            } else {
                const float4* q4 = reinterpret_cast<const float4*>(q_lane);
#pragma unroll 1
                for (int r = wr; r < n; r += W) {
                    const uint16_t* vr = tile + r * d + lane * 16;
                    float s = 0.0f;
                    {
                        const uint4 a = *(const uint4*) vr;
                        const uint16_t* pa = (const uint16_t*) &a;
                        const float4 q0 = q4[0];
                        const float4 q1 = q4[1];
                        s += q0.x * bf16f(pa[0]);
                        s += q0.y * bf16f(pa[1]);
                        s += q0.z * bf16f(pa[2]);
                        s += q0.w * bf16f(pa[3]);
                        s += q1.x * bf16f(pa[4]);
                        s += q1.y * bf16f(pa[5]);
                        s += q1.z * bf16f(pa[6]);
                        s += q1.w * bf16f(pa[7]);
                    }
                    {
                        const uint4 b = *(const uint4*) (vr + 8);
                        const uint16_t* pb = (const uint16_t*) &b;
                        const float4 q2 = q4[2];
                        const float4 q3 = q4[3];
                        s += q2.x * bf16f(pb[0]);
                        s += q2.y * bf16f(pb[1]);
                        s += q2.z * bf16f(pb[2]);
                        s += q2.w * bf16f(pb[3]);
                        s += q3.x * bf16f(pb[4]);
                        s += q3.y * bf16f(pb[5]);
                        s += q3.z * bf16f(pb[6]);
                        s += q3.w * bf16f(pb[7]);
                    }
                    s = warp_sum(s);
                    if (lane == 0) sc[gw][s0 + r] = s * scale;
                }
            }
            __syncthreads();
        }
        if (wp < G) {   // head wp's softmax over the tile
            float* scg = sc[wp];
            float m = -INFINITY;
            for (int j = lane; j < nt; j += 32) m = fmaxf(m, scg[j]);
            m = warp_max(m);
            const float m_old = m_run_s[wp];
            const float m_new = fmaxf(m_old, m);
            float s = 0.0f;
            for (int j = lane; j < nt; j += 32) {
                const float p = expf(scg[j] - m_new);
                scg[j] = p;
                s += p;
            }
            s = warp_sum(s);
            __syncwarp();
            if (lane == 0) {
                tile_scale_s[wp] = expf(m_old - m_new);
                den_s[wp] = den_s[wp] * tile_scale_s[wp] + s;
                m_run_s[wp] = m_new;
            }
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float cs = tile_scale_s[g];
            o0[g] *= cs;
            o1[g] *= cs;
        }
        for (int s0 = 0; s0 < nt; s0 += kStage) {   // the weighted sums
            const int n = min(kStage, nt - s0);
            stage(t0, s0, n);
            __syncthreads();
            for (int r = 0; r < n; ++r) {
                const uint32_t pr = *(const uint32_t*) (tile + r * d + c);
                const float v0 = bf16f((uint16_t) (pr & 0xffffu)), v1 = bf16f((uint16_t) (pr >> 16));
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    o0[g] += sc[g][s0 + r] * v0;
                    o1[g] += sc[g][s0 + r] * v1;
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float den = den_s[g] + expf(sink[hb + g] - m_run_s[g]);
        float* ov = out + ((size_t) t * heads + hb + g) * d;
        ov[c] = o0[g] / den;
        ov[c + 1] = o1[g] / den;
    }
}

// DS4_FAST_ATTN=1: the chunked prompt's packed-KV attention on the matrix cores (gfx11/gfx12 WMMA; the R9700's gfx12).
// The matrix's rows are 16 heads of ONE query, so a block stages a 16-key tile once for all of them: Q (16 heads x 512
// dims) is the A operand of the scores' product, the key tile is B, and the same tile is B of the values' product (the
// heads' softmaxes and their 512-dim outputs are its rows).  The QK and PV sums are the matrix cores' order, not
// sparse_attn_packed_kernel's scalar lanes' - hence opt-in (DS4_FAST_ATTN).
// (HIP only: the CUDA build keeps the scalar kernels, so this and the dispatch below compile out there.)
#if defined(STRATA_USE_HIP)
constexpr int kFaHeads = 16;   // heads a tile (the matrix's rows)
constexpr int kFaKeys = 16;    // keys a tile
constexpr int kFaD = 512;      // the head dim
constexpr int kFaLd = 520;     // halves a tile row (512 + 8: the pad keeps the 16 rows off one bank)
__global__ void __launch_bounds__(kThreads) sparse_attn_wmma_kernel(const float* __restrict__ q,
                                                                    const uint16_t* __restrict__ win,
                                                                    const uint8_t* __restrict__ ckv,
                                                                    const int* __restrict__ sel, int sel_stride,
                                                                    AttnRows ar, const float* __restrict__ sink,
                                                                    int heads, float scale, float* __restrict__ out,
                                                                    const uint8_t* __restrict__ ckv_pfx, int ckv_pfx_n) {
    __shared__ __align__(16) uint16_t qs[kFaHeads * kFaLd];
    __shared__ __align__(16) uint16_t ks[kFaKeys * kFaLd];
    __shared__ float sc[kFaHeads][kFaKeys];
    __shared__ float part[8][kFaHeads][kFaKeys];   // (the 8 warps' 64-dim slices of the scores)
    __shared__ uint16_t ps[kFaHeads][kFaKeys];
    __shared__ const uint8_t* rows[kFaKeys];
    __shared__ float m_run[kFaHeads], den[kFaHeads], ts[kFaHeads];
    const int tid = (int) threadIdx.x, wp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int t = blockIdx.y, hb = blockIdx.x * kFaHeads;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * kFaD;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, kFaD);
    // the block's 16 heads' queries as FP16 (the matrix's A operand), and their running softmax state
    for (int i = tid; i < kFaHeads * kFaD; i += kThreads) {
        const int h = i / kFaD, c = i % kFaD;
        qs[h * kFaLd + c] = __builtin_bit_cast(uint16_t, (_Float16) q[((size_t) t * heads + hb + h) * kFaD + c]);
    }
    if (tid < kFaHeads) {
        m_run[tid] = -1e30f;
        den[tid] = 0.0f;
    }
    f8v o[4];
#pragma unroll
    for (int f = 0; f < 4; ++f)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[f][i] = 0.0f;
    __syncthreads();
    auto stage = [&](int t0, int n) {   // the tile's n rows into ks (BF16 rows -> FP16)
        const int sr = tid >> 4, part = tid & 15;
        if (sr >= n) {
            // Zero-fill tail rows so unused V slots stay finite in WMMA P*V (matches sm70 path).
            uint16_t* dst = ks + sr * kFaLd + part * 32;
#pragma unroll
            for (int i = 0; i < 32; ++i) dst[i] = 0;
            return;
        }
        const uint8_t* row = rows[sr];
        uint16_t tmp[32];
        if (t0 + sr < n_win) {
            const uint4* src = (const uint4*) (row + part * 64);
            const uint4 a = src[0], b = src[1], c = src[2], d = src[3];
            ((uint4*) tmp)[0] = a;
            ((uint4*) tmp)[1] = b;
            ((uint4*) tmp)[2] = c;
            ((uint4*) tmp)[3] = d;
        } else {
            unpack32(row, part, (uint4*) tmp);
        }
        uint16_t* dst = ks + sr * kFaLd + part * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) dst[i] = __builtin_bit_cast(uint16_t, (_Float16) bf16f(tmp[i]));
    };
    const int total = n_win + n_sel;
    for (int t0 = 0; t0 < total; t0 += kFaKeys) {
        const int nt = min(kFaKeys, total - t0);
        if (tid < nt) {
            const int j = t0 + tid;
            rows[tid] = j < n_win ? (const uint8_t*) (wbase + (size_t) j * kFaD)
                                  : kv_row_ptr(ckv, ckv_pfx, ckv_pfx_n, sl[j - n_win], crow);
        }
        __syncthreads();
        stage(t0, nt);
        __syncthreads();
        {   // the scores in 8 slices of 64 dims, a warp a slice, summed in shared
            f8v acc = {0, 0, 0, 0, 0, 0, 0, 0};
            const int k0 = wp * 64;
            for (int kk = k0; kk < k0 + 64; kk += 16) {
                h16v a, b;
                const uint32_t* qa = (const uint32_t*) (qs + l16 * kFaLd + kk);
                const uint32_t* kb = (const uint32_t*) (ks + l16 * kFaLd + kk);
#pragma unroll
                for (int i = 0; i < 8; ++i) {   // (two halves a load)
                    a[2 * i] = __builtin_bit_cast(_Float16, (uint16_t) (qa[i] & 0xffffu));
                    a[2 * i + 1] = __builtin_bit_cast(_Float16, (uint16_t) (qa[i] >> 16));
                    b[2 * i] = __builtin_bit_cast(_Float16, (uint16_t) (kb[i] & 0xffffu));
                    b[2 * i + 1] = __builtin_bit_cast(_Float16, (uint16_t) (kb[i] >> 16));
                }
                acc = set_wmma(a, b, acc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) part[wp][set_wmma_row(i, hi)][l16] = acc[i];
            __syncthreads();
            const int h = tid >> 4, k = tid & 15;
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) a += part[w][h][k];
            sc[h][k] = t0 + k < total ? a * scale : -INFINITY;
        }
        __syncthreads();
        {   // the online softmax: a warp per 2 heads, a lane a key (16 lanes a head)
            const int h = 2 * wp + (lane >> 4), k = lane & 15;
            float m = sc[h][k];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float mo = m_run[h], mn = fmaxf(mo, m);
            const float p = expf(sc[h][k] - mn);
            ps[h][k] = __builtin_bit_cast(uint16_t, (_Float16) p);
            float s = p;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (k == 0) {
                ts[h] = expf(mo - mn);
                den[h] = den[h] * ts[h] + s;
                m_run[h] = mn;
            }
        }
        __syncthreads();
        const int dim0 = wp * 64;
#pragma unroll
        for (int f = 0; f < 4; ++f)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[f][i] *= ts[set_wmma_row(i, hi)];
#pragma unroll
        for (int f = 0; f < 4; ++f) {   // the values: P (16 heads x 16 keys) x V (16 keys x 64 dims this warp)
            h16v a, b;
            const uint32_t* pp = (const uint32_t*) ps[l16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                a[2 * i] = __builtin_bit_cast(_Float16, (uint16_t) (pp[i] & 0xffffu));
                a[2 * i + 1] = __builtin_bit_cast(_Float16, (uint16_t) (pp[i] >> 16));
                b[2 * i] = __builtin_bit_cast(_Float16, ks[(2 * i) * kFaLd + dim0 + f * 16 + l16]);
                b[2 * i + 1] = __builtin_bit_cast(_Float16, ks[(2 * i + 1) * kFaLd + dim0 + f * 16 + l16]);
            }
            o[f] = set_wmma(a, b, o[f]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int f = 0; f < 4; ++f)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = set_wmma_row(i, hi), dm = wp * 64 + f * 16 + l16;
            const float dv = den[h] + expf(sink[hb + h] - m_run[h]);
            out[((size_t) t * heads + hb + h) * kFaD + dm] = o[f][i] / dv;
        }
}

#elif !defined(STRATA_METAL)
// CUDA Volta+ (sm_70+) FP16 Tensor Core packed-KV sparse attention (DS4_FAST_ATTN=1).
// 16 heads x 16 keys x 512 dim per CTA: stages and unpacks each 16-key FP4 tile ONCE (not twice),
// runs QK (16x512 * 512x16) and PV (16x16 * 16x512) on native HMMA Tensor Cores with FP32 accumulation,
// and guards per-head Q scaling against FP16 overflow.
constexpr int kFaHeads = 16;
constexpr int kFaKeys = 16;
constexpr int kFaD = 512;
constexpr int kFaLd = 520;   // +8 halves padding avoids SMEM bank conflicts and preserves 16B alignment

__global__ void __launch_bounds__(kThreads, 2) sparse_attn_wmma_sm70_kernel(
    const float* __restrict__ q,
    const uint16_t* __restrict__ win,
    const uint8_t* __restrict__ ckv,
    const int* __restrict__ sel, int sel_stride,
    AttnRows ar, const float* __restrict__ sink,
    int heads, float scale, float* __restrict__ out,
    const uint8_t* __restrict__ ckv_pfx, int ckv_pfx_n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ __align__(16) half qs[kFaHeads * kFaLd];
    __shared__ __align__(16) half ks[kFaKeys * kFaLd];
    __shared__ __align__(16) float part[8][kFaHeads][kFaKeys];
    __shared__ __align__(16) half ps[kFaHeads][kFaKeys];
    __shared__ float sc[kFaHeads][kFaKeys];
    __shared__ const uint8_t* rows[kFaKeys];
    __shared__ float m_run[kFaHeads], den[kFaHeads], ts[kFaHeads], q_scale[kFaHeads];

    const int tid = (int) threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int t = (int) blockIdx.y, hb = (int) blockIdx.x * kFaHeads;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * kFaD;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, kFaD);

    // Compute per-head absmax of Q to prevent any FP16 saturation/Inf on outlier heads (16 threads/head)
    {
        const int h = tid >> 4, l16 = tid & 15;
        const float* qh = q + ((size_t) t * heads + hb + h) * kFaD;
        float qm = 0.0f;
        for (int c = l16; c < kFaD; c += 16) qm = fmaxf(qm, fabsf(qh[c]));
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
        const float inv = qm > 16384.0f ? (1024.0f / qm) : 1.0f;
        if (l16 == 0) {
            q_scale[h] = qm > 16384.0f ? (qm * (1.0f / 1024.0f)) : 1.0f;
            m_run[h] = -1e30f;
            den[h] = 0.0f;
        }
        half* qd = qs + h * kFaLd;
        for (int c = l16; c < kFaD; c += 16) qd[c] = __float2half_rn(qh[c] * inv);
    }

    // Per-thread FP32 output accumulator: 4 tiles (64 dims/warp) x 8 elements/thread = 32 regs
    float o_reg[4][8];
#pragma unroll
    for (int f = 0; f < 4; ++f)
#pragma unroll
        for (int i = 0; i < 8; ++i) o_reg[f][i] = 0.0f;
    __syncthreads();

    auto stage = [&](int t0, int nt) {
        const int sr = tid >> 4, p = tid & 15;
        half* dst = ks + sr * kFaLd + p * 32;
        if (sr >= nt) {
#pragma unroll
            for (int i = 0; i < 32; ++i) dst[i] = __float2half_rn(0.0f);
            return;
        }
        const uint8_t* row = rows[sr];
        uint16_t tmp[32];
        if (t0 + sr < n_win) {
            const uint4* src = (const uint4*) (row + p * 64);
            ((uint4*) tmp)[0] = src[0];
            ((uint4*) tmp)[1] = src[1];
            ((uint4*) tmp)[2] = src[2];
            ((uint4*) tmp)[3] = src[3];
        } else {
            unpack32(row, p, (uint4*) tmp);
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) dst[i] = __float2half_rn(bf16f(tmp[i]));
    };

    const int total = n_win + n_sel;
    const int dim0 = wp * 64;
    for (int t0 = 0; t0 < total; t0 += kFaKeys) {
        const int nt = min(kFaKeys, total - t0);
        if (tid < nt) {
            const int j = t0 + tid;
            rows[tid] = j < n_win ? (const uint8_t*) (wbase + (size_t) j * kFaD)
                                  : kv_row_ptr(ckv, ckv_pfx, ckv_pfx_n, sl[j - n_win], crow);
        }
        __syncthreads();
        stage(t0, nt);
        __syncthreads();

        // Phase 1: QK^T via Volta FP16 WMMA (8 warps x 64 dims = 512 dims)
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            const int k0 = wp * 64;
#pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, qs + k0 + kk, kFaLd);
                wmma::load_matrix_sync(fb, ks + k0 + kk, kFaLd);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(&part[wp][0][0], acc, kFaKeys, wmma::mem_row_major);
            __syncthreads();
            const int h = tid >> 4, k = tid & 15;
            float s_val = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s_val += part[w][h][k];
            sc[h][k] = (t0 + k < total) ? (s_val * scale * q_scale[h]) : -INFINITY;
        }
        __syncthreads();

        // Phase 2: Online softmax (8 warps = 2 heads/warp, 16 lanes/head)
        {
            const int h = 2 * wp + (lane >> 4), k = lane & 15;
            float m = sc[h][k];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float mo = m_run[h], mn = fmaxf(mo, m);
            const float p_val = (t0 + k < total) ? expf(sc[h][k] - mn) : 0.0f;
            ps[h][k] = __float2half_rn(p_val);
            float s_sum = p_val;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s_sum += __shfl_xor_sync(0xffffffffu, s_sum, o);
            if (k == 0) {
                ts[h] = expf(mo - mn);
                den[h] = den[h] * ts[h] + s_sum;
                m_run[h] = mn;
            }
        }
        __syncthreads();

        // Phase 3: PV via Volta FP16 WMMA (each warp owns 4 tiles = 64 output dims)
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fp;
        wmma::load_matrix_sync(fp, &ps[0][0], kFaKeys);
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fv;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv;
            wmma::fill_fragment(pv, 0.0f);
            wmma::load_matrix_sync(fv, ks + dim0 + f * 16, kFaLd);
            wmma::mma_sync(pv, fp, fv, pv);
            wmma::store_matrix_sync(&part[wp][0][0], pv, 16, wmma::mem_row_major);
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = i * 32 + lane;
                const int h = idx >> 4, col = idx & 15;
                o_reg[f][i] = o_reg[f][i] * ts[h] + part[wp][h][col];
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // Final normalization with attention sink
#pragma unroll
    for (int f = 0; f < 4; ++f) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = i * 32 + lane;
            const int h = idx >> 4, col = idx & 15;
            const float dv = den[h] + expf(sink[hb + h] - m_run[h]);
            out[((size_t) t * heads + hb + h) * kFaD + dim0 + f * 16 + col] = o_reg[f][i] / dv;
        }
    }
#endif
}
#endif   // STRATA_USE_HIP

// the ring's rows are kKvFp8: E4M3 codes, a UE8M0 scale per 32 (decoded: exactly the BF16 values they were made from)
__device__ __forceinline__ void ring_row_to_ext(const uint8_t* __restrict__ ring, uint16_t* __restrict__ dst,
                                                long long p, int n, int d) {
    const uint8_t* row = ring + (size_t) (p >= 0 ? mod_pos_fast(p, n) : 0) * kv_row_bytes(kKvFp8, d);
    for (int e = threadIdx.x; e < d; e += blockDim.x)
        dst[e] = p >= 0 ? f2bf16(e4m3_value(row[e]) * ue8m0_val(row[d + e / 32])) : (uint16_t) 0;
}
__global__ void ring_to_ext_kernel(const uint8_t* __restrict__ ring, uint16_t* __restrict__ ext, long long p0, int n,
                                   int d, const int* __restrict__ pos_ptr) {
    const long long eff_p0 = pos_ptr != nullptr ? (long long) (*pos_ptr) : p0;
    const int r = blockIdx.x;
    ring_row_to_ext(ring, ext + (size_t) r * d, eff_p0 - n + r, n, d);
}
__global__ void ring_to_ext_runs_kernel(const RingRuns rr, uint16_t* __restrict__ ext, int n, int d) {
    const int r = blockIdx.x, k = blockIdx.y;
    ring_row_to_ext(rr.ring[k], ext + ((size_t) rr.e0[k] + r) * d, rr.p0[k] - n + r, n, d);
}

// Vectorized 4-row/CTA ring_to_ext (d == 512, 1 warp/row, uint4 ld_cs + sm_e4m3 LUT + 2x uint4 BF16 stores; 0-ULP).
__device__ __forceinline__ void ring_row_to_ext_512_warp(const uint8_t* __restrict__ ring, uint16_t* __restrict__ dst_row,
                                                         long long p, int n, int lane, const float* __restrict__ sm_e4m3) {
    uint4* dst = reinterpret_cast<uint4*>(dst_row + lane * 16);
    if (p < 0) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        dst[0] = z;
        dst[1] = z;
        return;
    }
    const uint8_t* row = ring + (size_t) mod_pos_fast(p, n) * 528;
    const uint4 raw = ld_cs_u4(row + lane * 16);
    const float sc = ue8m0_val(ld_cs_u8(row + 512 + (lane >> 1)));
    const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = ws[i];
        const uint16_t b0 = f2bf16(sm_e4m3[(w >> 0) & 0xffu] * sc);
        const uint16_t b1 = f2bf16(sm_e4m3[(w >> 8) & 0xffu] * sc);
        const uint16_t b2 = f2bf16(sm_e4m3[(w >> 16) & 0xffu] * sc);
        const uint16_t b3 = f2bf16(sm_e4m3[(w >> 24) & 0xffu] * sc);
        o[2 * i + 0] = (uint32_t) b0 | ((uint32_t) b1 << 16);
        o[2 * i + 1] = (uint32_t) b2 | ((uint32_t) b3 << 16);
    }
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

__global__ void __launch_bounds__(128) ring_to_ext_512_kernel(const uint8_t* __restrict__ ring, uint16_t* __restrict__ ext,
                                                              long long p0, int n, const int* __restrict__ pos_ptr) {
    __shared__ float sm_e4m3[256];
    const int tid = (int) threadIdx.x;
    sm_e4m3[tid] = e4m3_value((uint8_t) tid);
    sm_e4m3[tid + 128] = e4m3_value((uint8_t) (tid + 128));
    __syncthreads();
    const int r = (int) blockIdx.x * 4 + (tid >> 5);
    if (r >= n) return;
    const long long eff_p0 = pos_ptr != nullptr ? (long long) (*pos_ptr) : p0;
    ring_row_to_ext_512_warp(ring, ext + (size_t) r * 512, eff_p0 - n + r, n, tid & 31, sm_e4m3);
}

__global__ void __launch_bounds__(128) ring_to_ext_runs_512_kernel(const RingRuns rr, uint16_t* __restrict__ ext, int n) {
    __shared__ float sm_e4m3[256];
    const int tid = (int) threadIdx.x;
    sm_e4m3[tid] = e4m3_value((uint8_t) tid);
    sm_e4m3[tid + 128] = e4m3_value((uint8_t) (tid + 128));
    __syncthreads();
    const int r = (int) blockIdx.x * 4 + (tid >> 5), k = (int) blockIdx.y;
    if (r >= n) return;
    ring_row_to_ext_512_warp(rr.ring[k], ext + ((size_t) rr.e0[k] + r) * 512, rr.p0[k] - n + r, n, tid & 31, sm_e4m3);
}

// a window row's BF16 values (FP8 roundings: each an E4M3 value times its group's power of two) as E4M3 codes at the
// smallest power-of-two scale 2^k their group fits under (max |v| <= 448 * 2^k = 1.75 * 2^(8 + k)): never above the
// rounding's own scale, so each v / 2^k is that E4M3 value times a power of two >= 1, at most 448 - an E4M3 value again
__device__ __forceinline__ void ext_row_to_ring(const uint16_t* __restrict__ src, uint8_t* __restrict__ ring,
                                                long long p0, int n, int T, int t, int d, uint8_t* __restrict__ backup) {
    if (T - t > n) return;   // overwritten by a later row of the window anyway
    const size_t rb = kv_row_bytes(kKvFp8, d);
    uint8_t* row = ring + (size_t) mod_pos_fast(p0 + t, n) * rb;
    if (backup != nullptr) {
        for (size_t i = threadIdx.x; i < rb; i += blockDim.x)
            st_cs_u8(&backup[(size_t) t * rb + i], (uint8_t) ld_cs_u8(row + i));
        __syncthreads();
    }
    for (int e0 = 0; e0 < d; e0 += blockDim.x) {   // (d a multiple of 32: a warp's 32 values one group)
        const int e = e0 + (int) threadIdx.x;
        const float v = e < d ? bf16f(src[e]) : 0.0f;
        uint32_t a = __float_as_uint(v) & 0x7fffffffu;   // (the magnitudes' order as bits)
        for (int o = 16; o > 0; o >>= 1) a = max(a, (uint32_t) __shfl_xor_sync(0xffffffffu, a, o));
        const int k = a == 0u ? 0 : (int) (a >> 23) - 135 + ((a & 0x7fffffu) > 0x600000u ? 1 : 0);
        if (e >= d) continue;
        st_cs_u8(&row[e], (uint8_t) e4m3_code(v, k));
        if ((e & 31) == 0) st_cs_u8(&row[d + e / 32], (uint8_t) (k + 127));
    }
}
__global__ void __launch_bounds__(kThreads) ext_to_ring_kernel(const uint16_t* __restrict__ ext,
                                                               uint8_t* __restrict__ ring, long long p0, int n, int T,
                                                               int d, uint8_t* __restrict__ backup,
                                                               const int* __restrict__ pos_ptr) {
    const long long eff_p0 = pos_ptr != nullptr ? (long long) (*pos_ptr) : p0;
    const int t = blockIdx.x;
    ext_row_to_ring(ext + (size_t) (n + t) * d, ring, eff_p0, n, T, t, d, backup);
}
__global__ void __launch_bounds__(kThreads) ext_to_ring_runs_kernel(const RingRuns rr, const uint16_t* __restrict__ ext,
                                                                    int n, int d) {
    const int t = blockIdx.x, k = blockIdx.y;
    if (t >= rr.T[k]) return;
    ext_row_to_ring(ext + ((size_t) rr.e0[k] + n + t) * d, rr.ring[k], rr.p0[k], n, rr.T[k], t, d, rr.bak[k]);
}

__global__ void ring_restore_kernel(uint8_t* __restrict__ ring, const uint8_t* __restrict__ backup, long long p0, int n,
                                    int keep, size_t rb, const int* __restrict__ pos_ptr) {
    const long long eff_p0 = pos_ptr != nullptr ? (long long) (*pos_ptr) : p0;
    const int t = keep + blockIdx.x;
    uint8_t* row = ring + (size_t) mod_pos_fast(eff_p0 + t, n) * rb;
    for (size_t i = threadIdx.x; i < rb; i += blockDim.x) row[i] = backup[(size_t) t * rb + i];
}
__global__ void ring_restore_batch_kernel(const RingBatch b, long long p0, int n, int keep, size_t rb,
                                          const int* __restrict__ pos_ptr) {
    const long long eff_p0 = pos_ptr != nullptr ? (long long) (*pos_ptr) : p0;
    const int t = keep + blockIdx.x, li = blockIdx.y;
    uint8_t* row = b.ring[li] + (size_t) mod_pos_fast(eff_p0 + t, n) * rb;
    const uint8_t* src = b.bak[li] + (size_t) t * rb;
    for (size_t i = threadIdx.x; i < rb; i += blockDim.x) row[i] = src[i];
}

__global__ void hc_mean_kernel(const float* __restrict__ h, int hc, int dim, float* __restrict__ out,
                               long long out_stride) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    float a = 0.0f;
    for (int s = 0; s < hc; ++s) a += h[((size_t) t * hc + s) * dim + e];
    out[(long long) t * out_stride + e] = a / (float) hc;
}

// Wave S44-C: 128-bit float4 vectorized hc_mean for hc==4 && dim%4==0 (exact 0-ULP left-to-right sum * 0.25f).
__global__ void __launch_bounds__(256) hc_mean_f4_hc4_kernel(const float* __restrict__ h, int dim,
                                                             float* __restrict__ out, long long out_stride) {
    const int e4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (e4 >= dim) return;
    const size_t base = (size_t) blockIdx.y * 4u * (size_t) dim + (size_t) e4;
    const float4 s0 = *reinterpret_cast<const float4*>(h + base);
    const float4 s1 = *reinterpret_cast<const float4*>(h + base + (size_t) dim);
    const float4 s2 = *reinterpret_cast<const float4*>(h + base + (size_t) dim * 2u);
    const float4 s3 = *reinterpret_cast<const float4*>(h + base + (size_t) dim * 3u);
    float4 o;
    o.x = (((s0.x + s1.x) + s2.x) + s3.x) * 0.25f;
    o.y = (((s0.y + s1.y) + s2.y) + s3.y) * 0.25f;
    o.z = (((s0.z + s1.z) + s2.z) + s3.z) * 0.25f;
    o.w = (((s0.w + s1.w) + s2.w) + s3.w) * 0.25f;
    *reinterpret_cast<float4*>(out + (long long) blockIdx.y * out_stride + e4) = o;
}

__global__ void iota_rows_kernel(int* out, int n, int stride) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(size_t) t * stride + i] = i;
}
__global__ void iota_rows_at_kernel(int* out, IotaRows r, int stride) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < r.n[t]; i += blockDim.x) out[(size_t) t * stride + i] = r.base[t] + i;
}

// a warp a vocabulary row: E[*tok] (shared memory) . H[v]
__global__ void __launch_bounds__(kThreads) markov_kernel(float* __restrict__ logits, const uint16_t* __restrict__ E,
                                                          const uint16_t* __restrict__ H, const int* __restrict__ tok,
                                                          int V, int R) {
    extern __shared__ float er[];
    const uint16_t* erow = E + (size_t) (*tok) * R;
    for (int i = threadIdx.x; i < R; i += blockDim.x) er[i] = bf16f(erow[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (v >= V) return;
    const uint16_t* hr = H + (size_t) v * R;
    float a = 0.0f;
    for (int c = lane * 8; c < R; c += 32 * 8) {
        const uint4 q = ld_cs_u4(hr + c);
        const __half2* hp = (const __half2*) &q;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(hp[i]);
            a += f.x * er[c + 2 * i] + f.y * er[c + 2 * i + 1];
        }
    }
    a = warp_sum(a);
    if (lane == 0) logits[v] += a;
}

// the same bias with the head quantised to Q8_0 blocks of 32 (34 B: an F16 d and 32 int8): half the bytes read for the same sums.
// A lane's 8 values sit inside one block (8 divides 32), so a lane reads one d and 8 codes; the sums are the same terms, in the
// block's own order, with the quantisation's error the only difference.
__global__ void __launch_bounds__(kThreads) markov_kernel_q8(float* __restrict__ logits, const uint16_t* __restrict__ E,
                                                            const uint8_t* __restrict__ Hq, const int* __restrict__ tok,
                                                            int V, int R) {
    extern __shared__ float er[];
    const uint16_t* erow = E + (size_t) (*tok) * R;
    for (int i = threadIdx.x; i < R; i += blockDim.x) er[i] = bf16f(erow[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (v >= V) return;
    const uint8_t* hr = Hq + (size_t) v * (size_t) (R / 32) * 34;
    float a = 0.0f;
    for (int c = lane * 8; c < R; c += 32 * 8) {
        const uint8_t* blk = hr + (size_t) (c >> 5) * 34;
        const float d = __half2float(*(const __half*) blk);
        const int8_t* q = (const int8_t*) (blk + 2 + (c & 31));
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t += (float) q[i] * er[c + i];
        a += d * t;
    }
    a = warp_sum(a);
    if (lane == 0) logits[v] += a;
}

// a member's rows [v0, v0 + vn) of the bias (markov_kernel's sums, the prev token's E row already on the device, BF16)
__global__ void __launch_bounds__(kThreads) markov_share_kernel(float* __restrict__ logits,
                                                                const uint16_t* __restrict__ H,
                                                                const uint16_t* __restrict__ erow, int vn, int R) {
    extern __shared__ float er[];
    for (int i = threadIdx.x; i < R; i += blockDim.x) er[i] = bf16f(erow[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (v >= vn) return;
    const uint16_t* hr = H + (size_t) v * R;
    float a = 0.0f;
    for (int c = lane * 8; c < R; c += 32 * 8) {
        const uint4 q = ld_cs_u4(hr + c);
        const __half2* hp = (const __half2*) &q;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(hp[i]);
            a += f.x * er[c + 2 * i] + f.y * er[c + 2 * i + 1];
        }
    }
    a = warp_sum(a);
    if (lane == 0) logits[v] += a;
}
// the share's argmax (the greedy sampler's rule: the larger value, on a tie the lower index) -> slot {value, v0 + i,
// seq}, the seq last
__global__ void __launch_bounds__(1024) argmax_share_kernel(const float* __restrict__ row, int vn, int v0,
                                                           unsigned* slot, unsigned seq) {
    __shared__ float sv[32];
    __shared__ int si[32];
    float bv = __int_as_float(0xff800000);
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < vn; i += blockDim.x) {
        const float x = row[i];
        if (x > bv) bv = x, bi = i;   // (ascending: the lowest index of a tie stays)
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = bv, si[threadIdx.x >> 5] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) (blockDim.x >> 5); ++w)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) bv = sv[w], bi = si[w];
        slot[0] = __float_as_uint(bv);
        slot[1] = (unsigned) (v0 + (bi == 0x7fffffff ? 0 : bi));
        __threadfence_system();
        *(volatile unsigned*) (slot + 2) = seq;
    }
}
// every member's share argmax of this step (slots nm apart) -> the global one into *tok, and its E row (host-mapped
// BF16 [V][R]) into erow for the next step's bias
__global__ void markov_pick_kernel(const unsigned* slots, int nm, unsigned seq, int* tok, const uint16_t* E,
                                   uint16_t* erow, int R) {
    __shared__ int pick;
    if ((int) threadIdx.x < nm)
        while ((int) (*(volatile const unsigned*) (slots + (size_t) threadIdx.x * 4 + 2) - seq) < 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
        }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = __int_as_float(0xff800000);
        int bi = 0x7fffffff;
        for (int m = 0; m < nm; ++m) {   // (members in vocabulary order: a tie keeps the lower index)
            const float v = __uint_as_float(*(volatile const unsigned*) (slots + (size_t) m * 4));
            const int i = (int) *(volatile const unsigned*) (slots + (size_t) m * 4 + 1);
            if (v > bv || (v == bv && i < bi)) bv = v, bi = i;
        }
        if (bi < 0 || bi == 0x7fffffff) bi = 0;
        pick = bi;
        *tok = bi;
    }
    __syncthreads();
#if defined(STRATA_USE_HIP)   // (E is fixed once loaded: a plain load is as fresh)
    for (int i = threadIdx.x; i < R; i += blockDim.x) erow[i] = E[(size_t) pick * R + i];
#else
    for (int i = threadIdx.x; i < R; i += blockDim.x) erow[i] = __ldcv(E + (size_t) pick * R + i);
#endif
}

__global__ void __launch_bounds__(1024) confidence_kernel(const float* __restrict__ x, const uint16_t* __restrict__ E,
                                                          const int* __restrict__ tok, const float* __restrict__ w,
                                                          int dim, int R, float* __restrict__ out) {
    const int t = blockIdx.x;
    const float* xt = x + (size_t) t * dim;
    const uint16_t* er = E + (size_t) tok[t] * R;
    float a = 0.0f;
    for (int i = threadIdx.x; i < dim + R; i += blockDim.x) a += w[i] * (i < dim ? xt[i] : bf16f(er[i - dim]));
    a = block_sum(a);
    if (threadIdx.x == 0) out[t] = 1.0f / (1.0f + expf(-a));
}

// Batched multi-conversation Markov share: reads H[v, :] ONCE for all n conversations in [c0, c0 + nc) at step `step`.
template <int MAX_N>
__global__ void __launch_bounds__(kThreads) markov_share_batch_kernel(
    float* __restrict__ logits_base, size_t row_stride, const uint16_t* __restrict__ H,
    const uint16_t* __restrict__ erows, int c0, int nc, int T, int step, int vn, int R) {
    extern __shared__ float er[];   // [nc][R]
    const int tot = nc * R;
    const uint16_t* esrc = erows + (size_t) c0 * R;
    for (int i = threadIdx.x; i < tot; i += blockDim.x) er[i] = bf16f(esrc[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (v >= vn) return;
    const uint16_t* hr = H + (size_t) v * R;
    float a[MAX_N];
#pragma unroll
    for (int s = 0; s < MAX_N; ++s) a[s] = 0.0f;
    for (int c = lane * 8; c < R; c += 32 * 8) {
        const uint4 q = ld_cs_u4(hr + c);
        const __half2* hp = (const __half2*) &q;
        float2 fv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) fv[i] = __half22float2(hp[i]);
        for (int s = 0; s < nc; ++s) {
            const float* es = er + (size_t) s * R + c;
            float acc = a[s];
#pragma unroll
            for (int i = 0; i < 4; ++i) acc += fv[i].x * es[2 * i] + fv[i].y * es[2 * i + 1];
            a[s] = acc;
        }
    }
    for (int s = 0; s < nc; ++s) {
        const float sum = warp_sum(a[s]);
        if (lane == 0) logits_base[(size_t) ((c0 + s) * T + step) * row_stride + v] += sum;
    }
}

__global__ void __launch_bounds__(1024) argmax_share_batch_kernel(
    const float* __restrict__ logits_base, size_t row_stride, int n, int T, int step,
    int vn, int v0, unsigned* slots_base, int nm, int m, unsigned seq) {
    __shared__ float sv[32];
    __shared__ int si[32];
    const int c = (int) blockIdx.x;
    if (c >= n) return;
    const int r = c * T + step;
    const float* row = logits_base + (size_t) r * row_stride;
    unsigned* slot = slots_base + ((size_t) r * nm + m) * 4;

    float bv = __int_as_float(0xff800000);
    int bi = 0x7fffffff;
    if ((((uintptr_t) row & 15u) == 0u) && (vn >= 4)) {
        const int vn4 = vn >> 2;
        const float4* r4 = (const float4*) row;
        for (int q = threadIdx.x; q < vn4; q += blockDim.x) {
            const float4 f = ld_cs_f4(r4 + q);
            const int b = q << 2;
            if (f.x > bv) bv = f.x, bi = b;
            if (f.y > bv) bv = f.y, bi = b + 1;
            if (f.z > bv) bv = f.z, bi = b + 2;
            if (f.w > bv) bv = f.w, bi = b + 3;
        }
        for (int i = (vn4 << 2) + (int) threadIdx.x; i < vn; i += blockDim.x) {
            const float x = ld_cs_f32(row + i);
            if (x > bv) bv = x, bi = i;
        }
    } else {
        for (int i = threadIdx.x; i < vn; i += blockDim.x) {
            const float x = ld_cs_f32(row + i);
            if (x > bv) bv = x, bi = i;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = bv, si[threadIdx.x >> 5] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) (blockDim.x >> 5); ++w)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) bv = sv[w], bi = si[w];
        slot[0] = __float_as_uint(bv);
        slot[1] = (unsigned) (v0 + (bi == 0x7fffffff ? 0 : bi));
        __threadfence_system();
        *(volatile unsigned*) (slot + 2) = seq;
    }
}

__global__ void __launch_bounds__(256) markov_pick_batch_kernel(
    const unsigned* slots_base, int n, int T, int step, int W, int nm, unsigned seq,
    int* toks_base, const uint16_t* E, uint16_t* erows_base, int R) {
    __shared__ int pick;
    const int c = (int) blockIdx.x;
    if (c >= n) return;
    const int r = c * T + step;
    const unsigned* slots = slots_base + (size_t) r * nm * 4;
    if ((int) threadIdx.x < nm)
        while ((int) (*(volatile const unsigned*) (slots + (size_t) threadIdx.x * 4 + 2) - seq) < 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
        }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = __int_as_float(0xff800000);
        int bi = 0x7fffffff;
        for (int m = 0; m < nm; ++m) {
            const float v = __uint_as_float(*(volatile const unsigned*) (slots + (size_t) m * 4));
            const int i = (int) *(volatile const unsigned*) (slots + (size_t) m * 4 + 1);
            if (v > bv || (v == bv && i < bi)) bv = v, bi = i;
        }
        if (bi < 0 || bi == 0x7fffffff) bi = 0;
        pick = bi;
        toks_base[(size_t) c * W + step + 1] = bi;
    }
    __syncthreads();
    uint16_t* erow = erows_base + (size_t) c * R;
#if defined(STRATA_USE_HIP)
    for (int i = threadIdx.x; i < R; i += blockDim.x) erow[i] = E[(size_t) pick * R + i];
#else
    for (int i = threadIdx.x; i < R; i += blockDim.x) erow[i] = __ldcv(E + (size_t) pick * R + i);
#endif
}

__global__ void __launch_bounds__(1024) confidence_multi_kernel(
    const float* __restrict__ x, const uint16_t* __restrict__ E, const int* __restrict__ toks,
    const float* __restrict__ w, int T, int W, int dim, int R, float* __restrict__ out) {
    const int r = (int) blockIdx.x;
    const int c = r / T, i = r % T;
    const float* xt = x + (size_t) r * dim;
    const uint16_t* er = E + (size_t) toks[(size_t) c * W + i] * R;
    float a = 0.0f;
    for (int k = threadIdx.x; k < dim + R; k += blockDim.x) a += w[k] * (k < dim ? xt[k] : bf16f(er[k - dim]));
    a = block_sum(a);
    if (threadIdx.x == 0) out[r] = 1.0f / (1.0f + expf(-a));
}


// ---------------------------------------------------------------- engram
// ggml's IQ4_NL: a block of 32 values is 18 bytes, an fp16 d then 16 packed nibble bytes; the low nibble of qs[j] is
// value j and its high nibble value j + 16, each an index into this codebook (ggml-common.h's kvalues_iq4nl,
// dequantize_row_iq4_nl).  A row is hd / 32 of these blocks, the d of every one inside it - no separate scales.
__device__ __constant__ int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                             1,    13,   25,   38,   53,   69,   89,   113};
__device__ __forceinline__ float iq4nl_value(const uint8_t* b, int e) {
    const uint8_t q = b[2 + (e & 15)];
    const int v = (e & 16) ? (q >> 4) : (q & 15);
    return __half2float(__ushort_as_half(*(const uint16_t*) b)) * (float) kIq4nl[v];
}

__device__ __forceinline__ float q80_engram_value(const uint8_t* blk, int e_in_blk) {
    const uint16_t dh = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    return __half2float(__ushort_as_half(dh)) * static_cast<float>(static_cast<int8_t>(blk[2 + e_in_blk]));
}

__global__ void engram_dequant_kernel(const uint8_t* __restrict__ rows, const uint8_t* __restrict__ scales, int hd,
                                      float* __restrict__ out, int fmt, size_t rs) {
    const int r = blockIdx.x;
    const uint8_t* row = rows + (size_t) r * rs;
    if (fmt == 4) {   // BF16 (2 bytes per element, official 1214 safetensors)
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(row);
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            out[(size_t) r * hd + e] = bf16f(bp[e]);
        return;
    }
    if (fmt == 5) {   // Q8_0 (34 bytes per 32 elements: fp16 d + 32 int8)
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            out[(size_t) r * hd + e] = q80_engram_value(row + (size_t) (e / 32) * 34, e & 31);
        return;
    }
    if (fmt == 1) {   // Q6_K superblocks at the row's start
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            out[(size_t) r * hd + e] = q6k_value(row + (size_t) (e / 256) * kQ6kBytes, e % 256);
        return;
    }
    if (fmt == 2) {   // IQ4_NL blocks at the row's start, their scales inside
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            out[(size_t) r * hd + e] = iq4nl_value(row + (size_t) (e / 32) * 18, e % 32);
        return;
    }
    for (int e = threadIdx.x; e < hd; e += blockDim.x) {
        const float hv = e4m3_value(row[e]);
        const uint8_t sb = scales[(size_t) r * (hd / 32) + e / 32];
        const float s = sb == 0xffu ? __int_as_float(0x7fc00000) : (sb == 0 ? 5.877471754111438e-39f
                                                                            : __uint_as_float((uint32_t) sb << 23));
        out[(size_t) r * hd + e] = hv * s;
    }
}

__global__ void __launch_bounds__(1024) engram_gate_kernel(float* __restrict__ h, const float* __restrict__ kv,
                                                           const float* __restrict__ w, int hc, int dim, float eps) {
    const int k = blockIdx.x, t = blockIdx.y;
    float* hk = h + ((size_t) t * hc + k) * dim;
    const float* kvt = kv + (size_t) t * (hc + 1) * dim;
    const float* key = kvt + (size_t) k * dim;
    const float* val = kvt + (size_t) hc * dim;
    const float* wk = w + (size_t) k * dim;
    const int dim4 = dim >> 2;
    if ((dim & 3) == 0 && dim4 <= 2048 &&
        (((uintptr_t) hk | (uintptr_t) key | (uintptr_t) val | (uintptr_t) wk) & 15u) == 0u) {
        // Wave S53-C: 128-bit float4 + register-resident hv4[2] eliminates 100% of second hk HBM2 read!
        float4* hk4 = reinterpret_cast<float4*>(hk);
        const float4* key4 = reinterpret_cast<const float4*>(key);
        const float4* val4 = reinterpret_cast<const float4*>(val);
        const float4* wk4 = reinterpret_cast<const float4*>(wk);
        float4 hv_reg[2];
        float sh = 0.0f, sk = 0.0f, sd = 0.0f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e4 = (int) threadIdx.x + j * 1024;
            if (e4 < dim4) {
                const float4 hv = hk4[e4];
                const float4 kvv = __ldg(key4 + e4);
                const float4 wv = __ldg(wk4 + e4);
                hv_reg[j] = hv;
                sh += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
                sk += kvv.x * kvv.x + kvv.y * kvv.y + kvv.z * kvv.z + kvv.w * kvv.w;
                sd += hv.x * wv.x * kvv.x + hv.y * wv.y * kvv.y + hv.z * wv.z * kvv.z + hv.w * wv.w * kvv.w;
            }
        }
        sh = block_sum(sh);
        sk = block_sum(sk);
        sd = block_sum(sd);
        const float rstd = rsqrtf(sh / (float) dim + eps) * rsqrtf(sk / (float) dim + eps);
        const float dot = sd * rstd * rsqrtf((float) dim);
        const float sq = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
        const float gate = 1.0f / (1.0f + expf(-sq));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e4 = (int) threadIdx.x + j * 1024;
            if (e4 < dim4) {
                const float4 vv = __ldg(val4 + e4);
                const float4 hv = hv_reg[j];
                hk4[e4] = make_float4(hv.x + gate * vv.x, hv.y + gate * vv.y, hv.z + gate * vv.z, hv.w + gate * vv.w);
            }
        }
        return;
    }
    float sh = 0.0f, sk = 0.0f, sd = 0.0f;
    for (int e = threadIdx.x; e < dim; e += blockDim.x) {
        const float hv = hk[e], kv_ = key[e];
        sh += hv * hv;
        sk += kv_ * kv_;
        sd += hv * wk[e] * kv_;
    }
    sh = block_sum(sh);
    sk = block_sum(sk);
    sd = block_sum(sd);
    const float rstd = rsqrtf(sh / (float) dim + eps) * rsqrtf(sk / (float) dim + eps);
    const float dot = sd * rstd * rsqrtf((float) dim);
    const float sq = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
    const float gate = 1.0f / (1.0f + expf(-sq));
    for (int e = threadIdx.x; e < dim; e += blockDim.x) hk[e] = hk[e] + gate * val[e];
}

__global__ void gather_kernel(const float* __restrict__ x, Gather g, int cols, float* __restrict__ out) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cols) out[(size_t) r * cols + c] = x[(size_t) g.src[r] * cols + c];
}

// Wave S53-D: 128-bit float4 gather_rows kernel (4x wider memory bus, 0-ULP exact!).
__global__ void __launch_bounds__(kThreads) gather_f4_kernel(const float* __restrict__ x, Gather g, int cols4,
                                                             float* __restrict__ out) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cols4) {
        const float4* src4 = reinterpret_cast<const float4*>(x + (size_t) g.src[r] * (size_t) (cols4 * 4));
        float4* dst4 = reinterpret_cast<float4*>(out + (size_t) r * (size_t) (cols4 * 4));
        dst4[c] = __ldg(src4 + c);
    }
}

constexpr int kCombineChunk = 32;
struct CombineChunk {
    int n[kCombineChunk];
    int row[kCombineChunk][kPicks];
    float w[kCombineChunk][kPicks];
    int cpu[kCombineChunk];
};
__global__ void combine_kernel(const float* __restrict__ ed, const float* __restrict__ cpu,
                               const float* __restrict__ sh, CombineChunk cm, int dim, float* __restrict__ out) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    float a = 0.0f;
    for (int j = 0; j < cm.n[t]; ++j) a += cm.w[t][j] * ed[(size_t) cm.row[t][j] * dim + e];
    if (cpu != nullptr && cm.cpu[t]) a += cpu[(size_t) t * dim + e];
    if (sh != nullptr) a += sh[(size_t) t * dim + e];
    out[(size_t) t * dim + e] = a;
}

// Wave S39-C: 128-bit float4 vectorized combine_f4_kernel (4x fewer HBM2 transactions across 524 MB/step, 0-ULP, 0 spills).
__global__ void __launch_bounds__(kThreads) combine_f4_kernel(
    const float* __restrict__ ed, const float* __restrict__ cpu,
    const float* __restrict__ sh, CombineChunk cm, int dim4, float* __restrict__ out) {
    const int e4 = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    if (e4 >= dim4) return;
    const float4* ed4 = reinterpret_cast<const float4*>(ed);
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int nj = cm.n[t];
    for (int j = 0; j < nj; ++j) {
        const float wj = cm.w[t][j];
        const float4 v = __ldg(ed4 + (size_t) cm.row[t][j] * dim4 + e4);
        a.x += wj * v.x; a.y += wj * v.y; a.z += wj * v.z; a.w += wj * v.w;
    }
    if (cpu != nullptr && cm.cpu[t]) {
        const float4 c = __ldg(reinterpret_cast<const float4*>(cpu) + (size_t) t * dim4 + e4);
        a.x += c.x; a.y += c.y; a.z += c.z; a.w += c.w;
    }
    if (sh != nullptr) {
        const float4 s = __ldg(reinterpret_cast<const float4*>(sh) + (size_t) t * dim4 + e4);
        a.x += s.x; a.y += s.y; a.z += s.z; a.w += s.w;
    }
    float4* o4 = reinterpret_cast<float4*>(out) + (size_t) t * dim4 + e4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(o4), "f"(a.x), "f"(a.y), "f"(a.z), "f"(a.w) : "memory");
#else
    *o4 = a;
#endif
}

__global__ void __launch_bounds__(512) route_publish_kernel(const float* __restrict__ logits,
                                                            const float* __restrict__ bias, int n, int k,
                                                            float route_scale, const unsigned long long* __restrict__ vram,
                                                            const float* __restrict__ x, int dim, int* idx, float* w,
                                                            unsigned long long* plan_ptr, Req* req,
                                                            const float* __restrict__ bias_vl, uint64_t vl) {
    __shared__ float sc[1024], bs[1024];
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int pick[16];
    __shared__ int on_cpu;
    const int t = blockIdx.x;
    logits += (size_t) t * 1024;
    if (bias_vl != nullptr && ((vl >> t) & 1ull)) bias = bias_vl;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float l = logits[i];
        const float sp = l > 20.0f ? l : log1pf(expf(l));
        sc[i] = sqrtf(sp);
        bs[i] = sc[i] + bias[i];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    for (int r = 0; r < k; ++r) {
        float best = -FLT_MAX;
        int bix = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
            if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
        }
        if (lane == 0) bv[wp] = best, bi[wp] = bix;
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = -FLT_MAX;
            int ix = 0x7fffffff;
            for (int q = 0; q < (int) (blockDim.x >> 5); ++q)
                if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
            if (ix >= n) ix = route_fallback_pick(pick, r, n);   // (a non-finite gate input: see route_fallback_pick)
            pick[r] = ix;
            bs[ix] = -FLT_MAX;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int r = 0; r < k; ++r) s += sc[pick[r]];
        int cpu = 0;
        for (int r = 0; r < k; ++r) {
            const float wv = sc[pick[r]] / (s + 1e-20f) * route_scale;
            idx[(size_t) t * kPicks + r] = pick[r];
            w[(size_t) t * kPicks + r] = wv;
            plan_ptr[(size_t) t * kPicks + r] = vram[pick[r]];
            cpu |= vram[pick[r]] == 0ull;
            if (req != nullptr) {
                req->ids[t][r] = pick[r];
                req->w[t][r] = wv;
            }
        }
        on_cpu = cpu;
    }
    // the token's FFN input to the host only where the CPU lane reads it (a pick of its on the CPU lane): each row
    // 20 KB over PCIe, where most windows have none
    __syncthreads();
    if (req != nullptr && on_cpu)
        for (int i = threadIdx.x; i < dim; i += blockDim.x) req->x[t][i] = x[(size_t) t * dim + i];
}

// a later layer's m likely picks (route_kernel's choice from its logits) into req->ahead[t][off ..)
__global__ void __launch_bounds__(512) route_ahead_kernel(const float* __restrict__ logits,
                                                          const float* __restrict__ bias, int n, int m, Req* req,
                                                          int off) {
    __shared__ float bs[1024];
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int t = blockIdx.x;
    logits += (size_t) t * 1024;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float l = logits[i];
        const float sp = l > 20.0f ? l : log1pf(expf(l));
        bs[i] = sqrtf(sp) + bias[i];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    for (int r = 0; r < m; ++r) {
        float best = -FLT_MAX;
        int bix = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
            if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
        }
        if (lane == 0) bv[wp] = best, bi[wp] = bix;
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = -FLT_MAX;
            int ix = 0x7fffffff;
            for (int q = 0; q < (int) (blockDim.x >> 5); ++q)
                if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
            req->ahead[t][off + r] = ix < n ? ix : -1;
            if (ix < n) bs[ix] = -FLT_MAX;
        }
        __syncthreads();
    }
}

__global__ void publish_kernel(Req* req, int T, unsigned seq, int na0, int na1) {
    __threadfence_system();
    req->na[0] = na0;
    req->na[1] = na1;
    req->T = T;
    __threadfence_system();
    *(volatile unsigned*) &req->seq = seq;
}

// Wave S68-D3 (DS4_P2P_WATCHDOG_MS, voltasm#46 pattern): constant-cache watchdog params (0 extra hot-path ops).
__constant__ uint64_t c_p2p_wd_timeout_ns = 0ull;
__constant__ unsigned* c_p2p_wd_abort_ptr = nullptr;
__device__ __forceinline__ void st_release_sys_u32(unsigned* flag, unsigned val);
__device__ __forceinline__ unsigned ld_acquire_sys_u32(const unsigned* flag);

__device__ __forceinline__ uint64_t ptx_globaltimer_ns() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint64_t ns;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(ns));
    return ns;
#else
    return 0ull;
#endif
}

__global__ void wait_seq_kernel(const unsigned* seq_ptr, unsigned seq) {
    if (threadIdx.x != 0) return;
    if (*(volatile const unsigned*) seq_ptr == seq) {
        __threadfence_system();
        return;
    }
    const uint64_t timeout_ns = c_p2p_wd_timeout_ns;
    unsigned* const abort_p = c_p2p_wd_abort_ptr;
    const uint64_t t0 = timeout_ns != 0ull ? ptx_globaltimer_ns() : 0ull;
    uint32_t misses = 0u;
    while (*(volatile const unsigned*) seq_ptr != seq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(200);
#endif
        if (strata::ds4::s68::should_poll_watchdog(++misses)) {
            if (abort_p != nullptr && ld_acquire_sys_u32(abort_p) != 0u) return;
            if (strata::ds4::s68::watchdog_timed_out(t0, ptx_globaltimer_ns(), timeout_ns)) {
                if (abort_p != nullptr) st_release_sys_u32(abort_p, strata::ds4::s68::kWdStatusTimeout);
                return;
            }
        }
    }
    __threadfence_system();
}

__global__ void init_pre_kernel(float* pre, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T * 8) pre[i] = (i % 8) == 0 ? 1.0f : 0.0f;
}


// the hand-offs through host-mapped memory: a grid-stride copy of the segments (16 bytes a thread), then (put, flag
// given) the last block to finish sets the flag after a system fence; a get first waits for the flag
__device__ __forceinline__ void xfer_copy(const Xfer& x, bool from_host) {
    // Compile-time constant segment indexing keeps Xfer in param memory (0 B local stack, 0 spills).
    const size_t n0 = (x.n > 0) ? (x.bytes[0] >> 4) : 0u;
    const size_t n1 = (x.n > 1) ? (x.bytes[1] >> 4) : 0u;
    const size_t n2 = (x.n > 2) ? (x.bytes[2] >> 4) : 0u;
    const size_t n3 = (x.n > 3) ? (x.bytes[3] >> 4) : 0u;
    const size_t c1 = n0 + n1;
    const size_t c2 = c1 + n2;
    const size_t total = c2 + n3;
    for (size_t q = (size_t) blockIdx.x * blockDim.x + threadIdx.x; q < total; q += (size_t) gridDim.x * blockDim.x) {
        const uint4* src;
        uint4* dst;
        if (q < n0) {
            src = (const uint4*) x.src[0] + q;
            dst = (uint4*) x.dst[0] + q;
        } else if (q < c1) {
            const size_t r = q - n0;
            src = (const uint4*) x.src[1] + r;
            dst = (uint4*) x.dst[1] + r;
        } else if (q < c2) {
            const size_t r = q - c1;
            src = (const uint4*) x.src[2] + r;
            dst = (uint4*) x.dst[2] + r;
        } else {
            const size_t r = q - c2;
            src = (const uint4*) x.src[3] + r;
            dst = (uint4*) x.dst[3] + r;
        }
        *dst = from_host ? ld_fresh(src) : *src;
    }
}

// Wave S38-A (1CatRT #2327): SM70+ PTX ISA system-scope release/acquire primitives.
__device__ __forceinline__ void st_release_sys_u32(unsigned* flag, unsigned val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(flag), "r"(val) : "memory");
#else
    __threadfence_system();
    *(volatile unsigned*) flag = val;
#endif
}

__device__ __forceinline__ unsigned ld_acquire_sys_u32(const unsigned* flag) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
    return v;
#else
    return *(volatile const unsigned*) flag;
#endif
}

__global__ void __launch_bounds__(kThreads) xfer_put_kernel(const Xfer x, unsigned* flag, unsigned seq, unsigned* cnt) {
    xfer_copy(x, false);
    if (flag == nullptr) return;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(cnt, 1u) == gridDim.x - 1u) {
            *cnt = 0u;
            st_release_sys_u32(flag, seq);
        }
    }
}

// Bounded spin-wait (Wave S68-D3 / voltasm#46): 0 extra ops on 1st-poll hit; polls abort + globaltimer every 4,096 misses.
__device__ __forceinline__ bool wait_at_least(const unsigned* flag, unsigned seq) {
    if ((int) (ld_acquire_sys_u32(flag) - seq) >= 0) return true;
    const uint64_t timeout_ns = c_p2p_wd_timeout_ns;
    unsigned* const abort_p = c_p2p_wd_abort_ptr;
    const uint64_t t0 = timeout_ns != 0ull ? ptx_globaltimer_ns() : 0ull;
    uint32_t misses = 0u;
    while ((int) (ld_acquire_sys_u32(flag) - seq) < 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(strata::ds4::s38::kWaitPollNanos);
#endif
        if (strata::ds4::s68::should_poll_watchdog(++misses)) {
            if (abort_p != nullptr && ld_acquire_sys_u32(abort_p) != 0u) return false;
            if (strata::ds4::s68::watchdog_timed_out(t0, ptx_globaltimer_ns(), timeout_ns)) {
                if (abort_p != nullptr) st_release_sys_u32(abort_p, strata::ds4::s68::kWdStatusTimeout);
                return false;
            }
        }
    }
    return true;
}

__global__ void __launch_bounds__(kThreads) xfer_get_kernel(const Xfer x, const unsigned* flag, unsigned seq) {
    __shared__ int sh_ok;
    if (threadIdx.x == 0) sh_ok = wait_at_least(flag, seq) ? 1 : 0;
    __syncthreads();
    if (!sh_ok) return;
    xfer_copy(x, true);
}

__global__ void wait_flags_kernel(const unsigned* flags, int n, int stride, unsigned seq) {
    if (threadIdx.x != 0) return;
    for (int i = 0; i < n; ++i) {
        if (!wait_at_least(flags + (size_t) i * stride, seq)) return;
    }
    __threadfence_system();
}
// a batch of table entries: *pairs[2i] = pairs[2i + 1] (the expert cache's recent slots, between windows;
// Project Maya #344)
__global__ void tab_set_kernel(const unsigned long long* __restrict__ pairs, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) *(unsigned long long*) pairs[2 * i] = pairs[2 * i + 1];
}
__global__ void set_flag_kernel(unsigned* flag, unsigned v) {
    st_release_sys_u32(flag, v);
}

// three members or more: a reduce-scatter and an all-gather in one launch, a block a contiguous range of the row cut
// in nm chunks.  The block puts its range of this member's partial out and flags it; once every member's flag of the
// range is up it sums chunk mi of the range in member order (ar_sum_kernel's sums, bit for bit), puts that out and
// flags it; once every member's sum flag is up it reads the other chunks' sums.  Each member reads about two rows over
// PCIe whatever nm is, where every member reading every other row grows with nm
__global__ void __launch_bounds__(kThreads) ar_rs_kernel(float* x, int n4, float* rows, float* sums, size_t stride,
                                                        unsigned* bflags, int nm, int mi, int slot, int slots,
                                                        unsigned seq) {
    float4* x4 = (float4*) x;
    const int per = (n4 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = blockIdx.x * per, hi = min(n4, lo + per), cs = (hi - lo + nm - 1) / nm;
    auto rflag = [&](int m) { return bflags + (((size_t) m * slots + slot) * kArBlocks + blockIdx.x) * 8; };
    auto sflag = [&](int m) {
        return bflags + ((((size_t) nm + m) * slots + slot) * kArBlocks + blockIdx.x) * 8;
    };
    auto row = [&](int m) { return (float4*) (rows + ((size_t) m * slots + slot) * stride); };
    float4* sum = (float4*) (sums + (size_t) slot * stride);
    if (lo < hi) {
        float4* mine = row(mi);
        for (int q = lo + threadIdx.x; q < hi; q += blockDim.x) mine[q] = x4[q];
    }
    __shared__ int sh_abort;
    if (threadIdx.x == 0) sh_abort = 0;
    __syncthreads();
    if (threadIdx.x == 0) st_release_sys_u32(rflag(mi), seq);
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) {
        if (!wait_at_least(rflag(threadIdx.x), seq)) atomicExch(&sh_abort, 1);
    }
    __syncthreads();
    if (sh_abort) return;
    const int c0 = min(hi, lo + mi * cs), c1 = min(hi, c0 + cs);
    for (int q = c0 + threadIdx.x; q < c1; q += blockDim.x) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const float4 p = m == mi ? x4[q] : ld_fresh(row(m) + q);
            if (m == 0) v = p;
            else {
                v.x = __fadd_rn(v.x, p.x);
                v.y = __fadd_rn(v.y, p.y);
                v.z = __fadd_rn(v.z, p.z);
                v.w = __fadd_rn(v.w, p.w);
            }
        }
        sum[q] = v;
        x4[q] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) st_release_sys_u32(sflag(mi), seq);
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) {
        if (!wait_at_least(sflag(threadIdx.x), seq)) atomicExch(&sh_abort, 1);
    }
    __syncthreads();
    if (sh_abort) return;
    for (int q = lo + threadIdx.x; q < hi; q += blockDim.x)
        if (q < c0 || q >= c1) x4[q] = ld_fresh(sum + q);
}

// ar_rs_kernel with the rows and the sums in FP16 (DS4_AR_F16): half the bytes over PCIe.  Every member's partial is
// rounded to FP16 (the owner's too), summed in F32 in member order, the sum rounded to FP16 - and every member, the
// owner too, takes that rounded sum, so the members' copies of the stream stay the same
__device__ __forceinline__ uint2 to_h4(float4 v) {
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    return make_uint2(*(const unsigned*) &a, *(const unsigned*) &b);
}
__device__ __forceinline__ float4 from_h4(uint2 u) {
    const float2 a = __half22float2(*(const __half2*) &u.x), b = __half22float2(*(const __half2*) &u.y);
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 sat4(float4 v) {   // (FP16's range: a partial past it saturates instead of inf)
    const float m = 65504.0f;
    return make_float4(fminf(fmaxf(v.x, -m), m), fminf(fmaxf(v.y, -m), m), fminf(fmaxf(v.z, -m), m), fminf(fmaxf(v.w, -m), m));
}
__global__ void __launch_bounds__(kThreads) ar_rs16_kernel(float* x, int n4, float* rows, float* sums, size_t stride,
                                                          unsigned* bflags, int nm, int mi, int slot, int slots,
                                                          unsigned seq) {
    float4* x4 = (float4*) x;
    const int per = (n4 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = blockIdx.x * per, hi = min(n4, lo + per), cs = (hi - lo + nm - 1) / nm;
    auto rflag = [&](int m) { return bflags + (((size_t) m * slots + slot) * kArBlocks + blockIdx.x) * 8; };
    auto sflag = [&](int m) {
        return bflags + ((((size_t) nm + m) * slots + slot) * kArBlocks + blockIdx.x) * 8;
    };
    auto row = [&](int m) { return (uint2*) (rows + ((size_t) m * slots + slot) * stride); };   // (FP16: half a row)
    uint2* sum = (uint2*) (sums + (size_t) slot * stride);
    if (lo < hi) {
        uint2* mine = row(mi);
        for (int q = lo + threadIdx.x; q < hi; q += blockDim.x) mine[q] = to_h4(sat4(x4[q]));
    }
    __shared__ int sh_abort;
    if (threadIdx.x == 0) sh_abort = 0;
    __syncthreads();
    if (threadIdx.x == 0) st_release_sys_u32(rflag(mi), seq);
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) {
        if (!wait_at_least(rflag(threadIdx.x), seq)) atomicExch(&sh_abort, 1);
    }
    __syncthreads();
    if (sh_abort) return;
    const int c0 = min(hi, lo + mi * cs), c1 = min(hi, c0 + cs);
    for (int q = c0 + threadIdx.x; q < c1; q += blockDim.x) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const uint2 u = m == mi ? to_h4(sat4(x4[q])) : ld_fresh(row(m) + q);
            const float4 p = from_h4(u);
            if (m == 0) v = p;
            else {
                v.x = __fadd_rn(v.x, p.x);
                v.y = __fadd_rn(v.y, p.y);
                v.z = __fadd_rn(v.z, p.z);
                v.w = __fadd_rn(v.w, p.w);
            }
        }
        const uint2 s16 = to_h4(sat4(v));
        sum[q] = s16;
        x4[q] = from_h4(s16);
    }
    __syncthreads();
    if (threadIdx.x == 0) st_release_sys_u32(sflag(mi), seq);
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) {
        if (!wait_at_least(sflag(threadIdx.x), seq)) atomicExch(&sh_abort, 1);
    }
    __syncthreads();
    if (sh_abort) return;
    for (int q = lo + threadIdx.x; q < hi; q += blockDim.x)
        if (q < c0 || q >= c1) x4[q] = from_h4(ld_fresh(sum + q));
}


// 2-member direct NVLink P2P all-reduce (peer VRAM write + local VRAM wait & add; zero PCIe traffic).
// Supports optional device-side seq_ptr + seq_off so captured CUDA graphs advance slot & epoch safely!
__global__ void __launch_bounds__(kThreads) ar2_p2p_put_f32_kernel(const float* __restrict__ x, int n4,
                                                                   float* __restrict__ peer_base,
                                                                   unsigned* __restrict__ peer_flags_base,
                                                                   size_t stride, int slots,
                                                                   unsigned seq, const unsigned* __restrict__ seq_ptr,
                                                                   unsigned seq_off, unsigned* __restrict__ cnt) {
    const unsigned eff_seq = seq_ptr != nullptr ? (*seq_ptr + seq_off) : seq;
    const int slot = (int) (eff_seq % (unsigned) slots);
    const float4* x4 = (const float4*) x;
    float4* d4 = (float4*) (peer_base + (size_t) slot * stride);
    unsigned* peer_flag = peer_flags_base + (size_t) slot * 32;
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x)
        st_cg_f4(d4 + q, ld_cs_f4_ar(x4 + q));
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(cnt, 1u) == gridDim.x - 1u) {
            *cnt = 0u;
            st_release_sys_u32(peer_flag, eff_seq);
        }
    }
}

__global__ void __launch_bounds__(kThreads) ar2_p2p_sum_f32_kernel(float* __restrict__ x, int n4,
                                                                   const float* __restrict__ my_base,
                                                                   const unsigned* __restrict__ my_flags_base,
                                                                   size_t stride, int slots,
                                                                   unsigned seq, const unsigned* __restrict__ seq_ptr,
                                                                   unsigned seq_off) {
    const unsigned eff_seq = seq_ptr != nullptr ? (*seq_ptr + seq_off) : seq;
    const int slot = (int) (eff_seq % (unsigned) slots);
    const unsigned* my_flag = my_flags_base + (size_t) slot * 32;
    __shared__ int sh_ok;
    if (threadIdx.x == 0) sh_ok = wait_at_least(my_flag, eff_seq) ? 1 : 0;
    __syncthreads();
    if (!sh_ok) return;
    float4* x4 = (float4*) x;
    const float4* s4 = (const float4*) (my_base + (size_t) slot * stride);
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x) {
        const float4 a = ld_cs_f4_ar(x4 + q);
        const float4 b = ld_fresh(s4 + q);
        x4[q] = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
    }
}

__global__ void __launch_bounds__(kThreads) ar2_p2p_put_f16_kernel(const float* __restrict__ x, int n4,
                                                                   float* __restrict__ peer_base,
                                                                   unsigned* __restrict__ peer_flags_base,
                                                                   size_t stride, int slots,
                                                                   unsigned seq, const unsigned* __restrict__ seq_ptr,
                                                                   unsigned seq_off, unsigned* __restrict__ cnt) {
    const unsigned eff_seq = seq_ptr != nullptr ? (*seq_ptr + seq_off) : seq;
    const int slot = (int) (eff_seq % (unsigned) slots);
    const float4* x4 = (const float4*) x;
    uint2* peer_dst2 = (uint2*) (peer_base + (size_t) slot * stride);
    unsigned* peer_flag = peer_flags_base + (size_t) slot * 32;
    // Wave S34: pair 2x float4 -> 1x uint4 (128-bit, 8x FP16) streaming NVLink 2.0 store when aligned.
    const int n8 = n4 >> 1;
    if (((uintptr_t) peer_dst2 & 15u) == 0u) {
        uint4* peer_dst4 = (uint4*) peer_dst2;
        for (int q8 = blockIdx.x * blockDim.x + threadIdx.x; q8 < n8; q8 += gridDim.x * blockDim.x) {
            const uint2 h0 = to_h4(sat4(ld_cs_f4_ar(x4 + (q8 << 1))));
            const uint2 h1 = to_h4(sat4(ld_cs_f4_ar(x4 + (q8 << 1) + 1)));
            st_cg_u4(peer_dst4 + q8, make_uint4(h0.x, h0.y, h1.x, h1.y));
        }
        if ((n4 & 1) != 0 && blockIdx.x == 0 && threadIdx.x == 0)
            st_cg_u2(peer_dst2 + (n4 - 1), to_h4(sat4(ld_cs_f4_ar(x4 + (n4 - 1)))));
    } else {
        for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x)
            st_cg_u2(peer_dst2 + q, to_h4(sat4(ld_cs_f4_ar(x4 + q))));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(cnt, 1u) == gridDim.x - 1u) {
            *cnt = 0u;
            st_release_sys_u32(peer_flag, eff_seq);
        }
    }
}

__global__ void __launch_bounds__(kThreads) ar2_p2p_sum_f16_kernel(float* __restrict__ x, int n4,
                                                                   const float* __restrict__ my_base,
                                                                   const unsigned* __restrict__ my_flags_base,
                                                                   size_t stride, int slots,
                                                                   unsigned seq, const unsigned* __restrict__ seq_ptr,
                                                                   unsigned seq_off) {
    const unsigned eff_seq = seq_ptr != nullptr ? (*seq_ptr + seq_off) : seq;
    const int slot = (int) (eff_seq % (unsigned) slots);
    const unsigned* my_flag = my_flags_base + (size_t) slot * 32;
    __shared__ int sh_ok;
    if (threadIdx.x == 0) sh_ok = wait_at_least(my_flag, eff_seq) ? 1 : 0;
    __syncthreads();
    if (!sh_ok) return;
    float4* x4 = (float4*) x;
    const uint2* my_src2 = (const uint2*) (my_base + (size_t) slot * stride);
    const int n8 = n4 >> 1;
    if (((uintptr_t) my_src2 & 15u) == 0u) {
        const uint4* my_src4 = (const uint4*) my_src2;
        for (int q8 = blockIdx.x * blockDim.x + threadIdx.x; q8 < n8; q8 += gridDim.x * blockDim.x) {
            const uint4 pk = ld_fresh(my_src4 + q8);
            const int q0 = q8 << 1;
            const float4 a0 = ld_cs_f4_ar(x4 + q0);
            const float4 b0 = from_h4(make_uint2(pk.x, pk.y));
            x4[q0] = make_float4(__fadd_rn(a0.x, b0.x), __fadd_rn(a0.y, b0.y), __fadd_rn(a0.z, b0.z), __fadd_rn(a0.w, b0.w));
            const float4 a1 = ld_cs_f4_ar(x4 + q0 + 1);
            const float4 b1 = from_h4(make_uint2(pk.z, pk.w));
            x4[q0 + 1] = make_float4(__fadd_rn(a1.x, b1.x), __fadd_rn(a1.y, b1.y), __fadd_rn(a1.z, b1.z), __fadd_rn(a1.w, b1.w));
        }
        if ((n4 & 1) != 0 && blockIdx.x == 0 && threadIdx.x == 0) {
            const int q = n4 - 1;
            const float4 a = ld_cs_f4_ar(x4 + q);
            const float4 b = from_h4(ld_fresh(my_src2 + q));
            x4[q] = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
        }
    } else {
        for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x) {
            const float4 a = ld_cs_f4_ar(x4 + q);
            const float4 b = from_h4(ld_fresh(my_src2 + q));
            x4[q] = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
        }
    }
}

// Wave S35-A: Direct NV6 NVLink 2.0 2D logits scatter (peer logits_part -> lead d.logits[:, v0:v0+vn]).
// Strictly ordered: waits on ack_flag >= seq (set by lead before its own head mv), blasts 128-bit st.global.cg.v4.u32,
// then last CTA publishes done_flag = seq. Zero host PCIe bounce, zero extra VRAM, 0-ULP bit-exact, 0 spills.
__global__ void __launch_bounds__(kThreads) logits_p2p_put_2d_kernel(
    const float* __restrict__ src_part, float* __restrict__ lead_logits,
    int rows, int vn4, int V4, int v04,
    const unsigned* __restrict__ ack_flag, unsigned* __restrict__ done_flag,
    unsigned seq, unsigned* __restrict__ cnt) {
    __shared__ int sh_ok;
    if (threadIdx.x == 0) sh_ok = wait_at_least(ack_flag, seq) ? 1 : 0;
    __syncthreads();
    if (!sh_ok) return;
    const float4* src4 = reinterpret_cast<const float4*>(src_part);
    float4* dst4 = reinterpret_cast<float4*>(lead_logits) + v04;
    const size_t total = (size_t) rows * (size_t) vn4;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const size_t r = idx / (size_t) vn4;
        const size_t c = idx - r * (size_t) vn4;
        st_cg_f4(dst4 + r * (size_t) V4 + c, ld_cs_f4_ar(src4 + idx));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(cnt, 1u) == gridDim.x - 1u) {
            *cnt = 0u;
            st_release_sys_u32(done_flag, seq);
        }
    }
}

// x[i] = the members' partials summed in member order (this member's from x, the others' from their host rows)
__global__ void __launch_bounds__(kThreads) ar_sum_kernel(float* x, int n4, const float* peers, size_t stride,
                                                         const unsigned* flags, int nm, int mi, int slot, int slots,
                                                         unsigned seq) {
    __shared__ int sh_ok;
    if (threadIdx.x == 0) {
        int ok = 1;
        for (int m = 0; m < nm; ++m) {
            if (m != mi && !wait_at_least(flags + ((size_t) m * slots + slot) * 32, seq)) { ok = 0; break; }
        }
        sh_ok = ok;
    }
    __syncthreads();
    if (!sh_ok) return;
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const float4 p = m == mi ? ((const float4*) x)[q]
                                     : ld_fresh((const float4*) (peers + ((size_t) m * slots + slot) * stride) + q);
            if (m == 0) v = p;
            else {
                v.x = __fadd_rn(v.x, p.x);
                v.y = __fadd_rn(v.y, p.y);
                v.z = __fadd_rn(v.z, p.z);
                v.w = __fadd_rn(v.w, p.w);
            }
        }
        ((float4*) x)[q] = v;
    }
}


// a thread a (token, value): every stream's value read before any is written
__global__ void hc_post_inplace_kernel(const float* __restrict__ y, float* h, const float* __restrict__ post,
                                       const float* __restrict__ comb, int dim, int hc) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    float* r = h + (size_t) t * hc * dim;
    float rv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) rv[j] = (j < hc) ? r[(size_t) j * dim + e] : 0.0f;
    const float yv = y[(size_t) t * dim + e];
    for (int k = 0; k < hc; ++k) {
        float a = post[(size_t) t * 8 + k] * yv;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < hc) a += comb[(size_t) t * 64 + j * hc + k] * rv[j];
        }
        r[(size_t) k * dim + e] = a;
    }
}

__global__ void __launch_bounds__(kThreads) hc_mix_scale_kernel(const float* __restrict__ h, int hcdim, int n_mix,
                                                                float eps, float* mixes) {
    const int t = blockIdx.x;
    const float* x = h + (size_t) t * hcdim;
    float ss = 0.0f;
    for (int k = threadIdx.x * 4; k < hcdim; k += kThreads * 4) {
        const float4 hv = *(const float4*) (x + k);
        ss += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    }
    ss = block_sum(ss);
    const float inv = rsqrtf(ss / (float) hcdim + eps);
    if (threadIdx.x < n_mix) mixes[(size_t) t * 32 + threadIdx.x] *= inv;
}

// Fused prefill hc_mix_scale + hc_split(hc=4) + hc_pre_norm (+ optional FP16 rows_f16) in 1 pass over h (0-ULP).
// Supports dim <= 8192, hc == 4; reads h once (ld.global.cs), computes both rms(h) and pre_norm(h), and optionally writes x16.
__global__ void __launch_bounds__(1024) hc_chunk_scale_split_prenorm_kernel(
    const float* __restrict__ h, const float* __restrict__ in_pre, const float* __restrict__ norm_w,
    int dim, float eps,
    float* __restrict__ mixes, int n_mix, bool do_scale, bool do_split,
    const float* __restrict__ scale, const float* __restrict__ base, int iters, float hc_eps,
    float* __restrict__ out_pre, float* __restrict__ out_post, float* __restrict__ out_comb,
    float* __restrict__ x, uint16_t* __restrict__ x16) {
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const float* ht = h + (size_t) t * 4 * (size_t) dim;
    const float* mpre = in_pre + (size_t) t * 8;
    float* xt = x + (size_t) t * (size_t) dim;
    uint16_t* x16t = x16 != nullptr ? (x16 + (size_t) t * (size_t) dim) : nullptr;

    const float m0 = mpre[0], m1 = mpre[1], m2 = mpre[2], m3 = mpre[3];
    __shared__ float sh_ss[32];
    __shared__ float sh_sq[32];
    __shared__ float smx[32];

    const int dim4 = dim >> 2;
    const bool use_f4 = ((dim & 3) == 0) && dim4 <= 2048 &&
                        (((uintptr_t) ht & 15u) == 0u) &&
                        (norm_w == nullptr || (((uintptr_t) norm_w & 15u) == 0u)) &&
                        (((uintptr_t) xt & 15u) == 0u) &&
                        (x16t == nullptr || (((uintptr_t) x16t & 7u) == 0u));
    if (use_f4) {
        // Wave S53-A: 128-bit float4 ld_cs_f4 loads + float4 xt stores + uint2 x16t stores (4x fewer mem ops!)
        const float4* h0p = reinterpret_cast<const float4*>(ht);
        const float4* h1p = reinterpret_cast<const float4*>(ht + (size_t) dim);
        const float4* h2p = reinterpret_cast<const float4*>(ht + (size_t) 2 * dim);
        const float4* h3p = reinterpret_cast<const float4*>(ht + (size_t) 3 * dim);
        float4 r4[2];
        float ss_x = 0.0f, sq_h = 0.0f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e4 = tid + j * 1024;
            if (e4 < dim4) {
                const float4 a0 = ld_cs_f4(h0p + e4);
                const float4 a1 = ld_cs_f4(h1p + e4);
                const float4 a2 = ld_cs_f4(h2p + e4);
                const float4 a3 = ld_cs_f4(h3p + e4);
                if (do_scale) {
                    sq_h += (a0.x * a0.x + a1.x * a1.x + a2.x * a2.x + a3.x * a3.x) +
                            (a0.y * a0.y + a1.y * a1.y + a2.y * a2.y + a3.y * a3.y) +
                            (a0.z * a0.z + a1.z * a1.z + a2.z * a2.z + a3.z * a3.z) +
                            (a0.w * a0.w + a1.w * a1.w + a2.w * a2.w + a3.w * a3.w);
                }
                const float4 c = make_float4(
                    m0 * a0.x + m1 * a1.x + m2 * a2.x + m3 * a3.x,
                    m0 * a0.y + m1 * a1.y + m2 * a2.y + m3 * a3.y,
                    m0 * a0.z + m1 * a1.z + m2 * a2.z + m3 * a3.z,
                    m0 * a0.w + m1 * a1.w + m2 * a2.w + m3 * a3.w);
                r4[j] = c;
                ss_x += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
            }
        }
        ss_x = warp_sum(ss_x);
        if (lane == 0) sh_ss[wid] = ss_x;
        if (do_scale) {
            sq_h = warp_sum(sq_h);
            if (lane == 0) sh_sq[wid] = sq_h;
        }
        __syncthreads();
        if (wid == 0) {
            const float tot_ss = warp_sum(sh_ss[lane]);
            if (lane == 0) sh_ss[0] = rsqrtf(fast_div_pos(tot_ss, (float) dim) + eps);
            if (do_scale || do_split) {
                float mv = (lane < n_mix) ? mixes[(size_t) t * 32 + lane] : 0.0f;
                if (do_scale) {
                    const float tot_sq = warp_sum(sh_sq[lane]);
                    const float inv_h = rsqrtf(fast_div_pos(tot_sq, (float) (4 * dim)) + eps);
                    mv *= inv_h;
                    if (lane < n_mix) mixes[(size_t) t * 32 + lane] = mv;
                }
                if (do_split) {
                    smx[lane] = mv;
                    __syncwarp();
                    hc_split_body<true>(smx, t, lane, scale, base, 4, iters, hc_eps, out_pre, out_post, out_comb);
                }
            }
        }
        __syncthreads();
        const float inv_x = sh_ss[0];
        const float4* nw4 = norm_w != nullptr ? reinterpret_cast<const float4*>(norm_w) : nullptr;
        float4* xt4 = reinterpret_cast<float4*>(xt);
        uint2* x16t2 = x16t != nullptr ? reinterpret_cast<uint2*>(x16t) : nullptr;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e4 = tid + j * 1024;
            if (e4 < dim4) {
                float4 o = r4[j];
                if (nw4 != nullptr) {
                    const float4 wv = __ldg(nw4 + e4);
                    o.x = o.x * inv_x * wv.x;
                    o.y = o.y * inv_x * wv.y;
                    o.z = o.z * inv_x * wv.z;
                    o.w = o.w * inv_x * wv.w;
                }
                xt4[e4] = o;
                if (x16t2 != nullptr) {
                    const __half2 h01 = __floats2half2_rn(o.x, o.y);
                    const __half2 h23 = __floats2half2_rn(o.z, o.w);
                    x16t2[e4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                           *reinterpret_cast<const uint32_t*>(&h23));
                }
            }
        }
        return;
    }

    float r[8];
    float ss_x = 0.0f;
    float sq_h = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int e = tid + j * 1024;
        if (e < dim) {
            const float h0 = ld_cs_f32(ht + e);
            const float h1 = ld_cs_f32(ht + (size_t) dim + e);
            const float h2 = ld_cs_f32(ht + (size_t) 2 * dim + e);
            const float h3 = ld_cs_f32(ht + (size_t) 3 * dim + e);
            if (do_scale) sq_h += h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3;
            const float a = m0 * h0 + m1 * h1 + m2 * h2 + m3 * h3;
            r[j] = a;
            ss_x += a * a;
        }
    }

    ss_x = warp_sum(ss_x);
    if (lane == 0) sh_ss[wid] = ss_x;
    if (do_scale) {
        sq_h = warp_sum(sq_h);
        if (lane == 0) sh_sq[wid] = sq_h;
    }
    __syncthreads();

    if (wid == 0) {
        const float tot_ss = warp_sum(sh_ss[lane]);
        if (lane == 0) sh_ss[0] = rsqrtf(fast_div_pos(tot_ss, (float) dim) + eps);
        if (do_scale || do_split) {
            float mv = (lane < n_mix) ? mixes[(size_t) t * 32 + lane] : 0.0f;
            if (do_scale) {
                const float tot_sq = warp_sum(sh_sq[lane]);
                const float inv_h = rsqrtf(fast_div_pos(tot_sq, (float) (4 * dim)) + eps);
                mv *= inv_h;
                if (lane < n_mix) mixes[(size_t) t * 32 + lane] = mv;
            }
            if (do_split) {
                smx[lane] = mv;
                __syncwarp();
                hc_split_body<true>(smx, t, lane, scale, base, 4, iters, hc_eps, out_pre, out_post, out_comb);
            }
        }
    }
    __syncthreads();

    const float inv_x = sh_ss[0];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int e = tid + j * 1024;
        if (e < dim) {
            const float val = norm_w != nullptr ? (r[j] * inv_x * norm_w[e]) : r[j];
            xt[e] = val;
            if (x16t != nullptr) x16t[e] = __half_as_ushort(__float2half_rn(val));
        }
    }
}

__global__ void engram_dequant_tok_kernel(const uint8_t* __restrict__ src, size_t per, int cols, int hd,
                                          float* __restrict__ out, int fmt, size_t rs) {
    const int r = blockIdx.x, t = r / cols, c = r - t * cols;
    const uint8_t* rows = src + (size_t) t * per + (size_t) c * rs;
    const uint8_t* scales = src + (size_t) t * per + (size_t) cols * rs + (size_t) c * (hd / 32);
    if (fmt == 4) {   // BF16 (2 bytes per element)
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(rows);
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            out[(size_t) r * hd + e] = bf16f(bp[e]);
        return;
    }
    if (fmt == 5) {   // Q8_0 (34 bytes per 32 elements)
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            out[(size_t) r * hd + e] = q80_engram_value(rows + (size_t) (e / 32) * 34, e & 31);
        return;
    }
    if (fmt == 1) {   // Q6_K superblocks at the row's start
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            out[(size_t) r * hd + e] = q6k_value(rows + (size_t) (e / 256) * kQ6kBytes, e % 256);
        return;
    }
    if (fmt == 2) {   // IQ4_NL blocks at the row's start, their scales inside
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            out[(size_t) r * hd + e] = iq4nl_value(rows + (size_t) (e / 32) * 18, e % 32);
        return;
    }
    for (int e = threadIdx.x; e < hd; e += blockDim.x) {
        const float hv = e4m3_value(rows[e]);
        const uint8_t sb = scales[e / 32];
        const float s = sb == 0xffu ? __int_as_float(0x7fc00000) : (sb == 0 ? 5.877471754111438e-39f
                                                                            : __uint_as_float((uint32_t) sb << 23));
        out[(size_t) r * hd + e] = hv * s;
    }
}

// Wave S50-B: Direct FP16 Engram dequant (eliminates dead FP32 c.eg_x write + re-read + rows_f16 launch!).
__global__ void __launch_bounds__(kThreads) engram_dequant_tok_f16_kernel(
    const uint8_t* __restrict__ src, size_t per, int cols, int hd, uint16_t* __restrict__ out16, int fmt, size_t rs) {
    const int r = blockIdx.x, t = r / cols, c = r - t * cols;
    const uint8_t* rows = src + (size_t) t * per + (size_t) c * rs;
    const uint8_t* scales = src + (size_t) t * per + (size_t) cols * rs + (size_t) c * (hd / 32);
    uint16_t* dst = out16 + (size_t) r * (size_t) hd;
    if (fmt == 4) {
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(rows);
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            dst[e] = __half_as_ushort(__float2half_rn(bf16f(bp[e])));
        return;
    }
    if (fmt == 5) {
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            dst[e] = __half_as_ushort(__float2half_rn(q80_engram_value(rows + (size_t) (e / 32) * 34, e & 31)));
        return;
    }
    if (fmt == 1) {
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            dst[e] = __half_as_ushort(__float2half_rn(q6k_value(rows + (size_t) (e / 256) * kQ6kBytes, e % 256)));
        return;
    }
    if (fmt == 2) {
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            dst[e] = __half_as_ushort(__float2half_rn(iq4nl_value(rows + (size_t) (e / 32) * 18, e % 32)));
        return;
    }
    for (int e = threadIdx.x; e < hd; e += blockDim.x) {
        const float hv = e4m3_value(rows[e]);
        const uint8_t sb = scales[e / 32];
        const float s = sb == 0xffu ? __int_as_float(0x7fc00000) : (sb == 0 ? 5.877471754111438e-39f
                                                                            : __uint_as_float((uint32_t) sb << 23));
        dst[e] = __half_as_ushort(__float2half_rn(hv * s));
    }
}

// a block a virtual slot: its picks counted (sort pass 1), or (fill) placed in token order by a block-wide scan
template <bool FILL>
__global__ void __launch_bounds__(kThreads) moe_sort_kernel(const int* __restrict__ idx, int T, int k,
                                                            const int* __restrict__ vs, int* bounds, int* row_tok,
                                                            int* pos) {
    const int slot = blockIdx.x;
    __shared__ int warp_n[kThreads / 32];
    __shared__ int base_s;
    if (threadIdx.x == 0) base_s = FILL ? bounds[slot] : 0;
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int n = T * k;
    for (int q0 = 0; q0 < n; q0 += kThreads) {
        const int q = q0 + threadIdx.x;
        const int t = q / k, i = q - t * k;
        const int ex = (q < n) ? idx[(size_t) t * kPicks + i] : -1;
        const int sl = (ex >= 0) ? vs[ex] : -1;
        const bool hit = (q < n) && (sl == slot);
        const unsigned m = __ballot_sync(0xffffffffu, hit);
        if (lane == 0) warp_n[wp] = __popc(m);
        __syncthreads();
        int before = 0, total = 0;
        for (int w = 0; w < kThreads / 32; ++w) {
            if (w < wp) before += warp_n[w];
            total += warp_n[w];
        }
        if (FILL && hit) {
            const int r = base_s + before + __popc(m & ((1u << lane) - 1u));
            row_tok[r] = t;
            pos[(size_t) t * kPicks + i] = r;
        } else if (FILL && q < n && slot == 0 && (unsigned) sl >= (unsigned) gridDim.x) {
            pos[(size_t) t * kPicks + i] = -1;
        }
        __syncthreads();
        if (threadIdx.x == 0) base_s += total;
        __syncthreads();
    }
    if (!FILL && threadIdx.x == 0) bounds[slot + 1] = base_s;   // (the counts; the scan makes them bounds)
}

__global__ void bounds_scan_kernel(int* bounds, int n_vs) {   // one thread: bounds[0] = 0, bounds[s + 1] += bounds[s]
    if (threadIdx.x != 0) return;
    bounds[0] = 0;
    for (int s = 0; s < n_vs; ++s) bounds[s + 1] += bounds[s];
}

__global__ void moe_combine_kernel(float* acc, const float* __restrict__ y, const int* __restrict__ pos,
                                   const float* __restrict__ w, int k, int r0, int r1, int dim) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    float a = acc[(size_t) t * dim + e];
    bool any = false;
    for (int i = 0; i < k; ++i) {
        const int r = pos[(size_t) t * kPicks + i];
        if (r < r0 || r >= r1) continue;
        a = __fmaf_rn(w[(size_t) t * kPicks + i], y[(size_t) (r - r0) * dim + e], a);
        any = true;
    }
    if (any) acc[(size_t) t * dim + e] = a;
}

// Vectorized float4 moe_combine with empty-token early-exit before loading acc and streaming ld_cs_f4 on y (0-ULP).
__global__ void __launch_bounds__(kThreads) moe_combine_f4_kernel(float* __restrict__ acc, const float* __restrict__ y,
                                                                  const int* __restrict__ pos,
                                                                  const float* __restrict__ w, int k, int r0, int r1,
                                                                  int dim4) {
    const int e4 = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    if (e4 >= dim4) return;
    const int* tp = pos + (size_t) t * kPicks;
    uint32_t mask = 0u;
    for (int i = 0; i < k; ++i) {
        const int r = tp[i];
        if (r >= r0 && r < r1) mask |= (1u << i);
    }
    if (mask == 0u) return;
    float4* acc4 = reinterpret_cast<float4*>(acc) + (size_t) t * dim4;
    float4 a = acc4[e4];
    const float* tw = w + (size_t) t * kPicks;
    const float4* y4 = reinterpret_cast<const float4*>(y);
    while (mask != 0u) {
        const int i = __ffs((int) mask) - 1;
        mask &= mask - 1u;
        const int r = tp[i] - r0;
        const float wi = tw[i];
        const float4 yv = ld_cs_f4(y4 + (size_t) r * dim4 + e4);
        a.x = __fmaf_rn(wi, yv.x, a.x);
        a.y = __fmaf_rn(wi, yv.y, a.y);
        a.z = __fmaf_rn(wi, yv.z, a.z);
        a.w = __fmaf_rn(wi, yv.w, a.w);
    }
    if (gridDim.y >= 512u) st_cs_f4(acc4 + e4, a);
    else acc4[e4] = a;
}

// 3-pass O(T*k) blocked moe_sort for prefill (T >= 256, 1 <= n_vs <= 1024; 0-ULP bit-exact ascending token order).
namespace moesort {

constexpr int kMaxSlots = 1024;
constexpr int kMaxTiles = 256;

struct Scratch {
    int* tile_offs = nullptr;   // [kMaxTiles * kMaxSlots] = 1 MiB
};

static std::mutex g_mu;
static std::map<std::pair<int, cudaStream_t>, Scratch> g_map;

static bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_MOE_SORT_BLOCKED");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

static bool get_or_alloc(cudaStream_t s, Scratch& out_sc, bool allow_alloc, size_t* bytes_out = nullptr) {
    if (bytes_out) *bytes_out = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_map.find({dev, s});
        if (it != g_map.end()) {
            out_sc = it->second;
            return out_sc.tile_offs != nullptr;
        }
    }
    if (!allow_alloc) return false;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;
    Scratch sc{};
    const size_t bytes = (size_t) kMaxTiles * (size_t) kMaxSlots * sizeof(int);
    if (cudaMalloc((void**) &sc.tile_offs, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        std::lock_guard<std::mutex> lk(g_mu);
        g_map[{dev, s}] = Scratch{};
        return false;
    }
    if (bytes_out) *bytes_out = bytes;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_map[{dev, s}] = sc;
    }
    out_sc = sc;
    return true;
}

__global__ void __launch_bounds__(256) moe_sort_hist_kernel(
    const int* __restrict__ idx, int T, int k, const int* __restrict__ vs, int n_vs,
    int tile_q, int* __restrict__ tile_offs) {
    __shared__ int sh[kMaxSlots];
    const int tid = (int) threadIdx.x;
    const int tile = (int) blockIdx.x;
    for (int sl = tid; sl < n_vs; sl += 256) sh[sl] = 0;
    __syncthreads();
    const int n = T * k;
    const int q_beg = tile * tile_q;
    const int q_end = min(n, q_beg + tile_q);
    for (int q = q_beg + tid; q < q_end; q += 256) {
        const int t = q / k, i = q - t * k;
        const int ex = idx[(size_t) t * kPicks + i];
        const int sl = (ex >= 0) ? vs[ex] : -1;
        if ((unsigned) sl < (unsigned) n_vs) atomicAdd(&sh[sl], 1);
    }
    __syncthreads();
    int* dst = tile_offs + (size_t) tile * n_vs;
    for (int sl = tid; sl < n_vs; sl += 256) dst[sl] = sh[sl];
}

__global__ void __launch_bounds__(1024, 1) moe_sort_scan_kernel(
    int* __restrict__ tile_offs, int n_tiles, int n_vs, int* __restrict__ bounds) {
    __shared__ int wsum[32];
    const int sl = (int) threadIdx.x;
    const int lane = sl & 31, wid = sl >> 5;
    int sum = 0;
    if (sl < n_vs) {
        for (int tile = 0; tile < n_tiles; ++tile) {
            int* p = tile_offs + (size_t) tile * n_vs + sl;
            const int c = *p;
            *p = sum;
            sum += c;
        }
    }
    int ws = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, ws, o);
        if (lane >= o) ws += a;
    }
    if (lane == 31) wsum[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        int gs = wsum[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int a = __shfl_up_sync(0xffffffffu, gs, o);
            if (lane >= o) gs += a;
        }
        wsum[lane] = gs;
    }
    __syncthreads();
    const int base = (wid > 0 ? wsum[wid - 1] : 0) + (ws - sum);
    if (sl == 0) bounds[0] = 0;
    if (sl < n_vs) bounds[sl + 1] = base + sum;
}

__global__ void __launch_bounds__(128) moe_sort_fill_kernel(
    const int* __restrict__ idx, int T, int k, const int* __restrict__ vs, int n_vs,
    int tile_q, const int* __restrict__ bounds, const int* __restrict__ tile_offs,
    int* __restrict__ row_tok, int* __restrict__ pos) {
    __shared__ int sm_cur[kMaxSlots];
    __shared__ int sm_sl[128];
    __shared__ int sm_r[128];
    const int tid = (int) threadIdx.x;
    const int tile = (int) blockIdx.x;
    const int* toff = tile_offs + (size_t) tile * n_vs;
    for (int sl = tid; sl < n_vs; sl += 128) sm_cur[sl] = bounds[sl] + toff[sl];
    __syncthreads();

    const int n = T * k;
    const int q_beg = tile * tile_q;
    const int q_end = min(n, q_beg + tile_q);
    for (int qb = q_beg; qb < q_end; qb += 128) {
        const int cnt = min(128, q_end - qb);
        const int q = qb + tid;
        int t = 0, i = 0, sl = -1;
        if (tid < cnt) {
            t = q / k;
            i = q - t * k;
            const int ex = idx[(size_t) t * kPicks + i];
            sl = (ex >= 0) ? vs[ex] : -1;
            if ((unsigned) sl >= (unsigned) n_vs) sl = -1;
        }
        sm_sl[tid] = sl;
        __syncthreads();
        if (tid == 0) {
            for (int j = 0; j < cnt; ++j) {
                const int s = sm_sl[j];
                sm_r[j] = (s >= 0) ? (sm_cur[s]++) : -1;
            }
        }
        __syncthreads();
        if (tid < cnt) {
            const int r = sm_r[tid];
            if (sl >= 0) row_tok[r] = t;
            pos[(size_t) t * kPicks + i] = r;
        }
        __syncthreads();
    }
}

}  // namespace moesort

int cdiv(int a, int b) { return (a + b - 1) / b; }

}  // namespace

namespace {

// ---- the split-KV attention's scratch: pre-allocated via init_attn_split() before place_experts() to avoid runtime
// cudaMalloc deadlocks under DS4_AR_P2P=1 / CUDA Graphs (18 * 40 = 720 rows covers 128 win + 16 + 512 topk = 656)
constexpr int kSplitG = 4, kSplitR = 40, kSplitR1 = 32, kSplitCap = 18, kSplitMaxT = 8;
bool split_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_ATTN_SPLIT");
        return e != nullptr && std::atoi(e) != 0;   // opt-in: no gain measured on 4x R9700 (21.8 vs 21.9 tok/s)
    }();
    return on;
}
// DS4_FAST_ATTN: the chunked prompt's packed-KV attention on the matrix cores (sparse_attn_wmma_kernel).  The
// QK/PV sums are the matrix cores' order, so the outputs differ from the scalar kernel's in the last places (the owner
// approved the trade for the prefill; the decode path stays on the scalar kernels).
// 0.2.7: ON by default on gfx1200 / gfx1201 (RDNA4: the R9700, RX 9000), where it was measured and gated (KL 0.0003 against the
// 0.006 gate, ids identical); gfx11 and gfx1151 (Strix Halo) are untested and keep the scalar kernels.  DS4_FAST_ATTN=0 is the
// off switch (exactly the 0.2.6 arithmetic), DS4_FAST_ATTN=1 turns it on elsewhere.  Decided per device (the first call there).
// The Marlin stream measured it ON on 4x R9700 (gfx1201), 2.25 bpw, 8K code prompts: 1180 -> 1354 ppts (+14.7%), the same ids,
// KL 0.10833 against 0.10925 for the scalar path.  gfx1151 on Windows was the untested part; measured on Strix Halo 2026-10-28
// (32K prompt, 2.00 bpw): 101.6 -> 70.8 s (+43.6%), the sparse-attention stage 38.3 -> 7.0 s, the same greedy first token
// (27408,), so it joins the default there and stays opt-in on every other gfx11 part.
#if defined(STRATA_USE_HIP)
bool device_is_gfx12() {
    static std::atomic<int> cache[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    int c = cache[dev].load();
    if (c == 0) {
        cudaDeviceProp prop{};
        const bool yes = cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                         (std::strncmp(prop.gcnArchName, "gfx1200", 7) == 0 || std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0);
        c = yes ? 2 : 1;
        cache[dev].store(c);
    }
    return c == 2;
}
bool device_is_gfx1100() {
    static std::atomic<int> cache[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    int c = cache[dev].load();
    if (c == 0) {
        cudaDeviceProp prop{};
        const bool yes = cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                         (std::strncmp(prop.gcnArchName, "gfx1100", 7) == 0 || std::strncmp(prop.gcnArchName, "gfx1101", 7) == 0);
        c = yes ? 2 : 1;
        cache[dev].store(c);
    }
    return c == 2;
}
#if defined(_WIN32)
bool device_is_gfx1151win() {
    static std::atomic<int> cache[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    int c = cache[dev].load();
    if (c == 0) {
        cudaDeviceProp prop{};
        const bool yes = cudaGetDeviceProperties(&prop, dev) == cudaSuccess && std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0;
        c = yes ? 2 : 1;
        cache[dev].store(c);
    }
    return c == 2;
}
#endif
#endif
bool fast_attn_enabled() {
    static const int env = [] {
        const char* e = std::getenv("DS4_FAST_ATTN");
        return e == nullptr ? -1 : (std::atoi(e) != 0 ? 1 : 0);
    }();
#if defined(STRATA_USE_HIP)
#if defined(_WIN32)
    return strata::ds4::fast_attn_default(env, device_is_gfx12(), device_is_gfx1151win(), strata::ds4::defaults_026(), device_is_gfx1100());
#else
    return strata::ds4::fast_attn_default(env, device_is_gfx12(), false, strata::ds4::defaults_026(), device_is_gfx1100());
#endif
#else
    return env == 1;
#endif
}
std::mutex g_split_mu;
std::map<std::pair<int, cudaStream_t>, attnsplit::AttnSplitScratch> g_split_map;
std::atomic<bool> g_split_preinit{false};

attnsplit::AttnSplitScratch split_scratch(cudaStream_t s, int heads) {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_split_mu);
    auto it = g_split_map.find({dev, s});
    if (it != g_split_map.end())
        return (it->second.part != nullptr && it->second.max_heads >= heads) ? it->second : attnsplit::AttnSplitScratch{};
    // Never call cudaMalloc lazily at runtime once init_attn_split() has run (prevents P2P spin-kernel deadlock).
    if (g_split_preinit.load(std::memory_order_acquire)) return attnsplit::AttnSplitScratch{};
    attnsplit::AttnSplitScratch sc;
    sc.nsplit = kSplitCap;
    sc.max_t = kSplitMaxT;
    sc.max_heads = heads;
    const size_t np = (size_t) kSplitMaxT * heads * kSplitCap;
    if (cudaMalloc((void**) &sc.part, np * 512 * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &sc.ml, np * 2 * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        if (sc.part != nullptr) cudaFree(sc.part);
        sc = attnsplit::AttnSplitScratch{};
    }
    g_split_map[{dev, s}] = sc;
    return sc;
}
}  // namespace

void route_publish(const float* logits, const float* bias, int n, int k, int T, float route_scale,
                   const unsigned long long* vram, const float* x, int dim, int* idx, float* w,
                   unsigned long long* plan_ptr, Req* req, unsigned seq, cudaStream_t s, const float* bias_vl,
                   uint64_t vl, int na0, int na1) {
#if defined(STRATA_METAL)
    // selection only: the prefetch schedule (req) is published by the CUDA kernel, and is turned on separately here
    if (strata::dsv41::metal_host::route_publish(logits, bias, n, k, T, route_scale, vram, idx, w, plan_ptr,
            vl != 0 ? bias_vl : nullptr, (unsigned) vl)) {
        // no prefetcher on the Mac path, so publish_kernel has no consumer: the selection is the whole job here
        (void) req; (void) seq; (void) na0; (void) na1; (void) x; (void) dim;
        return;
    }
#endif
    strata_ds4_launch(route_publish_kernel, T, 512, 0, s, logits, bias, n, k, route_scale, vram, x, dim, idx, w, plan_ptr, req,
                                           vl != 0 ? bias_vl : nullptr, vl);
    if (req != nullptr) strata_ds4_launch(publish_kernel, 1, 1, 0, s, req, T, seq, na0, na1);
}
void route_ahead(const float* logits, const float* bias, int n, int m, int T, Req* req, int off, cudaStream_t s) {
#if defined(STRATA_METAL)
    // no prefetch schedule on the Mac path yet: the router publishes no requests, so there is nothing to look ahead for
    (void) logits; (void) bias; (void) n; (void) m; (void) T; (void) req; (void) off; (void) s;
    return;
#endif
    if (req != nullptr && m > 0 && T > 0 && n <= 1024 && off + m <= kAhead)
        strata_ds4_launch(route_ahead_kernel, T, 512, 0, s, logits, bias, n, m, req, off);
}
bool router_nonfinite_take(cudaStream_t s) {
#if defined(STRATA_METAL)
    // the MSL router kernels raise a flag in a buffer of the Metal host (ds4_route_fallback_pick); the stream's work is done first
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return strata::dsv41::metal_host::router_bad_take();
#else
    int v = 0;
    if (cudaStreamSynchronize(s) != cudaSuccess || cudaMemcpyFromSymbol(&v, g_router_bad, sizeof v) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (v != 0) {
        const int zero = 0;
        if (cudaMemcpyToSymbol(g_router_bad, &zero, sizeof zero) != cudaSuccess) (void) cudaGetLastError();
    }
    return v != 0;
#endif
}
void wait_seq(const unsigned* seq_ptr, unsigned seq, cudaStream_t s) {
#if defined(STRATA_METAL)
    // nothing is published, so nothing is waited for: the CUDA path spins until the host's prefetcher acknowledges
    (void) seq_ptr; (void) seq; (void) s;
    return;
#endif
    strata_ds4_launch(wait_seq_kernel, 1, 32, 0, s, seq_ptr, seq);
}

// the RAM store's experts for the device (a decode token, window of one): a pick the VRAM table left at 0 whose expert the store holds
// (zc_tab[expert] = the slot's device address over PCIe, 0: not) is copied to staging slot i with wide coalesced loads (the PCIe
// rate; the expert kernels' own small loads over PCIe ran at a tenth of it), then the plan points at the copy
__global__ void zc_copy_kernel(const unsigned long long* __restrict__ plan, const int* __restrict__ idx,
                               const unsigned long long* __restrict__ zc_tab, uint8_t* __restrict__ stage, size_t stride, size_t bytes) {
    const int i = blockIdx.y;
    if (plan[i] != 0) return;
    const unsigned long long p = zc_tab[idx[i]];
    if (p == 0) return;
    const uint4* src = (const uint4*) p;
    uint4* dst = (uint4*) (stage + (size_t) i * stride);
    const size_t n = bytes / 16;
    for (size_t o = (size_t) blockIdx.x * blockDim.x + threadIdx.x; o < n; o += (size_t) gridDim.x * blockDim.x) dst[o] = src[o];
}
__global__ void zc_fix_kernel(unsigned long long* __restrict__ plan, const int* __restrict__ idx, const unsigned long long* __restrict__ zc_tab,
                              int k, uint8_t* __restrict__ stage, size_t stride) {
    const int i = threadIdx.x;
    if (i >= k || plan[i] != 0) return;
    if (zc_tab[idx[i]] != 0) plan[i] = (unsigned long long) (stage + (size_t) i * stride);
}
void zc_stage(unsigned long long* plan, const int* idx, const unsigned long long* zc_tab, int k, uint8_t* stage, size_t stride, size_t bytes,
              cudaStream_t s) {
    strata_ds4_launch(zc_copy_kernel, dim3(64, k), 256, 0, s, plan, idx, zc_tab, stage, stride, bytes);
    strata_ds4_launch(zc_fix_kernel, 1, 32, 0, s, plan, idx, zc_tab, k, stage, stride);
}

void init_pre(float* pre, int T, cudaStream_t s) {
#if defined(STRATA_METAL)
    if (ds4_dbg("DS4_SKIP_INITPRE")) return;
#endif
#if defined(STRATA_METAL)
    if (strata::dsv41::metal_host::init_pre(pre, T, s)) return;   // the ported MSL kernel
#endif
    strata_ds4_launch(init_pre_kernel, cdiv(T * 8, 128), 128, 0, s, pre, T);
}

void embed(const uint16_t* rows, int T, float* h, int dim, int hc, cudaStream_t s) {
#if defined(STRATA_METAL)
    if (strata::dsv41::metal_host::embed_addr(rows, T, h, dim, hc)) return;
#endif
#if defined(STRATA_METAL)
    if (strata::dsv41::metal_host::embed(rows, T, h, dim, hc, s)) return;
#endif
    strata_ds4_launch(embed_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s, rows, h, dim, hc);
}

void finish(float* x, int n_vec, int len, long long stride, const Finish& f, cudaStream_t s) {
    if (len > kFinMax * kThreads) {
        std::fprintf(stderr, "ds4 finish: a vector of %d values is more than %d\n", len, kFinMax * kThreads);
        return;
    }
    if (n_vec <= 0) return;
    if (f.pdst != nullptr) {
        if (f.quant < kKvFp8 || f.quant > kKvFp4p || len % 32 != 0) {
            std::fprintf(stderr, "ds4 finish: packed rows of quant %d, %d values not covered\n", f.quant, len);
            return;
        }
#if defined(STRATA_METAL)
        const auto& mp = *reinterpret_cast<const strata::dsv41::metal_host::FinishIn*>(&f);
        if (strata::dsv41::metal_host::finish(x, n_vec, len, stride, mp)) return;   // finish_kernel<true> (the KV pack)
#endif
        if (len <= 2 * kThreads) strata_ds4_launch((finish_kernel<true, 2>), n_vec, kThreads, 0, s, x, len, stride, f);
        else if (len <= 5 * kThreads) strata_ds4_launch((finish_kernel<true, 5>), n_vec, kThreads, 0, s, x, len, stride, f);
        else strata_ds4_launch(finish_kernel<true>, n_vec, kThreads, 0, s, x, len, stride, f);
    } else {
#if defined(STRATA_METAL)
        const auto& mf = *reinterpret_cast<const strata::dsv41::metal_host::FinishIn*>(&f);
        if (strata::dsv41::metal_host::finish(x, n_vec, len, stride, mf)) return;   // the ported MSL kernel
#endif
        if (f.w == nullptr && f.dst == nullptr) {
            if (f.quant == 0 && f.rd > 0 && (f.rd & 1) == 0 && f.rd <= len && ((len - f.rd) & 1) == 0 && (stride & 1) == 0) {
                const long long total_pairs = (long long) n_vec * (f.rd >> 1);
                const int blocks = (int) ((total_pairs + kThreads - 1) / kThreads);
                strata_ds4_launch(finish_rope_only_kernel, blocks, kThreads, 0, s, x, n_vec, len, stride, f);
                return;
            }
        }
        if (f.w == nullptr && (f.dst == nullptr || f.dst_f16 != 0) &&
            f.quant == 1 && len == 512 && (f.rd == 0 || (f.rd > 0 && (f.rd & 1) == 0 && f.rd <= 512))) {
            strata_ds4_launch(finish_512_q1_kernel, n_vec, kThreads, 0, s, x, stride, f);
            return;
        }
        if (len <= 2 * kThreads) strata_ds4_launch((finish_kernel<false, 2>), n_vec, kThreads, 0, s, x, len, stride, f);
        else if (len <= 5 * kThreads) strata_ds4_launch((finish_kernel<false, 5>), n_vec, kThreads, 0, s, x, len, stride, f);
        else strata_ds4_launch(finish_kernel<false>, n_vec, kThreads, 0, s, x, len, stride, f);
    }
}

bool finish_rows(float* x, int n_vec, int len, long long stride, const Finish& f, const FinishRows& r, cudaStream_t s) {
    if (len > kFinMax * kThreads || f.vpp < 1 || f.pdst != nullptr || n_vec < 0 || n_vec > kWin * f.vpp) {
        std::fprintf(stderr, "ds4 finish_rows: %d vectors of %d values (%d a row) not covered\n", n_vec, len, f.vpp);
        return false;
    }
    if (n_vec <= 0) return true;
    if (f.w == nullptr && f.dst == nullptr) {
        if (f.quant == 0 && f.rd > 0 && (f.rd & 1) == 0 && f.rd <= len && ((len - f.rd) & 1) == 0 && (stride & 1) == 0) {
            const long long total_pairs = (long long) n_vec * (f.rd >> 1);
            const int blocks = (int) ((total_pairs + kThreads - 1) / kThreads);
            strata_ds4_launch(finish_rows_rope_only_kernel, blocks, kThreads, 0, s, x, n_vec, len, stride, f, r);
            return true;
        }
        if (f.quant == 1 && len == 512 && (f.rd == 0 || (f.rd > 0 && (f.rd & 1) == 0 && f.rd <= 512))) {
            strata_ds4_launch(finish_rows_512_q1_kernel, n_vec, kThreads, 0, s, x, stride, f, r);
            return true;
        }
    }
    if (len <= 2 * kThreads) strata_ds4_launch((finish_rows_kernel<false, 2>), n_vec, kThreads, 0, s, x, len, stride, f, r);
    else if (len <= 5 * kThreads) strata_ds4_launch((finish_rows_kernel<false, 5>), n_vec, kThreads, 0, s, x, len, stride, f, r);
    else strata_ds4_launch(finish_rows_kernel<false>, n_vec, kThreads, 0, s, x, len, stride, f, r);
    return true;
}

bool finish_rows_scatter(const float* x, int len, long long stride, const Finish& f, const FinishScatter& sc,
                         cudaStream_t s) {
    if (len <= 0 || len > 2 * kThreads || (f.quant != 2 && f.quant != 3) || sc.n < 0 || sc.n > kWin) return false;
    if (sc.n == 0) return true;
    strata_ds4_launch(finish_rows_scatter_kernel, sc.n, kThreads, 0, s, x, len, stride, f, sc);
    return true;
}

void scatter_kv_rows(const uint8_t* stage, size_t ckv_rb, size_t ik_rb, size_t ik_stage_off,
                     const KvRowXfer& dst, cudaStream_t s) {
    if (dst.n <= 0 || dst.n > kWin) return;
    strata_ds4_launch(scatter_kv_rows_kernel, dst.n, 128, 0, s, stage, ckv_rb, ik_rb, ik_stage_off, dst);
}

void gather_kv_rows(uint8_t* stage, size_t ckv_rb, size_t ik_rb, size_t ik_stage_off,
                    const KvRowXfer& src, cudaStream_t s) {
    if (src.n <= 0 || src.n > kWin) return;
    strata_ds4_launch(gather_kv_rows_kernel, src.n, 128, 0, s, stage, ckv_rb, ik_rb, ik_stage_off, src);
}

void hc_mix(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s) {
#if defined(STRATA_METAL)
    if (strata::dsv41::metal_host::hc_mix(h, fn, hcdim, n_mix, T, eps, mixes)) return;
#endif
    strata_ds4_launch(hc_mix_kernel, dim3(n_mix, T), kThreads, 0, s, h, fn, hcdim, eps, mixes);
}
void hc_mix_split(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, unsigned* cnt,
                  const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre, float* post,
                  float* comb, cudaStream_t s) {
    if (hc == 4)
        strata_ds4_launch((hc_mix_split_kernel<true>), dim3(n_mix, T), kThreads, 0, s, h, fn, hcdim, eps, mixes, cnt,
                          scale, base, hc, iters, hc_eps, pre, post, comb);
    else
        strata_ds4_launch((hc_mix_split_kernel<false>), dim3(n_mix, T), kThreads, 0, s, h, fn, hcdim, eps, mixes, cnt,
                          scale, base, hc, iters, hc_eps, pre, post, comb);
}
void hc_split(const float* mixes, const float* scale, const float* base, int hc, int iters, float hc_eps, int T,
              float* pre, float* post, float* comb, cudaStream_t s) {
#if defined(STRATA_METAL)
    if (strata::dsv41::metal_host::hc_split(mixes, scale, base, hc, iters, hc_eps, T, pre, post, comb)) return;
#endif
    if (hc == 4)
        strata_ds4_launch((hc_split_kernel<true>), T, 32, 0, s, mixes, scale, base, hc, iters, hc_eps, pre, post, comb);
    else
        strata_ds4_launch((hc_split_kernel<false>), T, 32, 0, s, mixes, scale, base, hc, iters, hc_eps, pre, post, comb);
}
void hc_mix_split(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes,
                  const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre, float* post,
                  float* comb, cudaStream_t s) {
#if defined(STRATA_METAL)
    // one dispatch: the mix and the sinkhorn split of its result (bit-identical to the two, see ds4_init.metal)
    if (strata::dsv41::metal_host::hc_mix_split(h, fn, hcdim, n_mix, T, eps, mixes, scale, base, hc, iters, hc_eps,
                                                pre, post, comb))
        return;
#endif
    hc_mix(h, fn, hcdim, n_mix, T, eps, mixes, s);
    hc_split(mixes, scale, base, hc, iters, hc_eps, T, pre, post, comb, s);
}
void hc_mix_bf16(const float* h, const uint16_t* fn_bf16, int hcdim, int n_mix, int T, float eps, float* mixes,
                 cudaStream_t s) {
#if !defined(STRATA_METAL)
    if (strata::ds4::s40::can_use_mhc_1cta(n_mix, 4, hcdim, T, strata::ds4::s40::mhc_1cta_enabled(),
                                           strata::ds4::s40::mhc_1cta_min_t())) {
        strata_ds4_launch((hc_mix_16_1cta_kernel<false, false>), T, 256, 0, s, h, fn_bf16, hcdim, eps, mixes,
                          nullptr, nullptr, 0, 0.0f, nullptr, nullptr, nullptr);
        return;
    }
#endif
    strata_ds4_launch((hc_mix_16_kernel<false>), dim3(n_mix, T), kThreads, 0, s, h, fn_bf16, hcdim, eps, mixes);
}
void hc_mix_split_bf16(const float* h, const uint16_t* fn_bf16, int hcdim, int n_mix, int T, float eps, float* mixes,
                       unsigned* cnt, const float* scale, const float* base, int hc, int iters, float hc_eps,
                       float* pre, float* post, float* comb, cudaStream_t s) {
#if !defined(STRATA_METAL)
    if (strata::ds4::s40::can_use_mhc_1cta(n_mix, hc, hcdim, T, strata::ds4::s40::mhc_1cta_enabled(),
                                           strata::ds4::s40::mhc_1cta_min_t())) {
        strata_ds4_launch((hc_mix_16_1cta_kernel<false, true>), T, 256, 0, s, h, fn_bf16, hcdim, eps, mixes,
                          scale, base, iters, hc_eps, pre, post, comb);
        return;
    }
#endif
    if (hc == 4)
        strata_ds4_launch((hc_mix_split_16_kernel<false, true>), dim3(n_mix, T), kThreads, 0, s, h, fn_bf16, hcdim, eps,
                          mixes, cnt, scale, base, hc, iters, hc_eps, pre, post, comb);
    else
        strata_ds4_launch((hc_mix_split_16_kernel<false, false>), dim3(n_mix, T), kThreads, 0, s, h, fn_bf16, hcdim,
                          eps, mixes, cnt, scale, base, hc, iters, hc_eps, pre, post, comb);
}
void hc_mix_fp16(const float* h, const uint16_t* fn_fp16, int hcdim, int n_mix, int T, float eps, float* mixes,
                 cudaStream_t s) {
#if !defined(STRATA_METAL)
    if (strata::ds4::s40::can_use_mhc_1cta(n_mix, 4, hcdim, T, strata::ds4::s40::mhc_1cta_enabled(),
                                           strata::ds4::s40::mhc_1cta_min_t())) {
        strata_ds4_launch((hc_mix_16_1cta_kernel<true, false>), T, 256, 0, s, h, fn_fp16, hcdim, eps, mixes,
                          nullptr, nullptr, 0, 0.0f, nullptr, nullptr, nullptr);
        return;
    }
#endif
    strata_ds4_launch((hc_mix_16_kernel<true>), dim3(n_mix, T), kThreads, 0, s, h, fn_fp16, hcdim, eps, mixes);
}
void hc_mix_split_fp16(const float* h, const uint16_t* fn_fp16, int hcdim, int n_mix, int T, float eps, float* mixes,
                       unsigned* cnt, const float* scale, const float* base, int hc, int iters, float hc_eps,
                       float* pre, float* post, float* comb, cudaStream_t s) {
#if !defined(STRATA_METAL)
    if (strata::ds4::s40::can_use_mhc_1cta(n_mix, hc, hcdim, T, strata::ds4::s40::mhc_1cta_enabled(),
                                           strata::ds4::s40::mhc_1cta_min_t())) {
        strata_ds4_launch((hc_mix_16_1cta_kernel<true, true>), T, 256, 0, s, h, fn_fp16, hcdim, eps, mixes,
                          scale, base, iters, hc_eps, pre, post, comb);
        return;
    }
#endif
    if (hc == 4)
        strata_ds4_launch((hc_mix_split_16_kernel<true, true>), dim3(n_mix, T), kThreads, 0, s, h, fn_fp16, hcdim, eps,
                          mixes, cnt, scale, base, hc, iters, hc_eps, pre, post, comb);
    else
        strata_ds4_launch((hc_mix_split_16_kernel<true, false>), dim3(n_mix, T), kThreads, 0, s, h, fn_fp16, hcdim, eps,
                          mixes, cnt, scale, base, hc, iters, hc_eps, pre, post, comb);
}
void fp16_to_f32(const uint16_t* src, float* dst, size_t n, cudaStream_t s) {
    if (n == 0) return;
    const unsigned blocks = (unsigned) ((n + kThreads - 1) / kThreads);
    strata_ds4_launch(fp16_to_f32_kernel, blocks, kThreads, 0, s, src, dst, n);
}

void hc_pre_norm(const float* h, const float* mix, const float* w, int dim, int hc, int T, float eps, float* x,
                 cudaStream_t s) {
#if defined(STRATA_METAL)
    if (strata::dsv41::metal_host::hc_pre_norm(h, mix, w, dim, hc, T, eps, x)) return;
#endif
    strata_ds4_launch(hc_pre_norm_kernel, T, 1024, 0, s, h, mix, w, dim, hc, eps, x);
}
void hc_post(const float* y, const float* res, const float* post, const float* comb, int dim, int hc, int T,
             float* out, cudaStream_t s) {
#if defined(STRATA_METAL)
    if (strata::dsv41::metal_host::hc_post_v(y, res, post, comb, dim, hc, T, out)) return;
#else
    if (strata::ds4::s39::can_use_hc_post_hc4(
            dim, hc, T, (uintptr_t) y | (uintptr_t) res | (uintptr_t) out, strata::ds4::s39::vec_s39_enabled())) {
        const int dim4 = dim >> 2;
        strata_ds4_launch(hc_post_f4_hc4_kernel, dim3(cdiv(dim4, kThreads), T), kThreads, 0, s, y, res, post, comb, dim4, out);
        return;
    }
#endif
    strata_ds4_launch(hc_post_kernel, dim3(cdiv(dim * hc, kThreads), T), kThreads, 0, s, y, res, post, comb, dim, hc, out);
}


// ---- Wave S9a Decode & Prefill Kernel Fusions (0-ULP bit-exact, STACK:0 LOCAL:0) ----

__device__ __forceinline__ void hc_post4(const float4 v, int t, int e0, const HcPost& hp) {
    const float* rr = hp.res + (size_t) t * hp.hc * hp.dim + e0;
    float* oo = hp.out + (size_t) t * hp.hc * hp.dim + e0;
    const float* pp = hp.post + (size_t) t * 8;
    const float* cc = hp.comb + (size_t) t * 64;
    if (hp.hc == 4) {
        float4 r[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) r[j] = *(const float4*) (rr + (size_t) j * hp.dim);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float pk = pp[kk];
            float4 a = make_float4(__fmul_rn(pk, v.x), __fmul_rn(pk, v.y), __fmul_rn(pk, v.z), __fmul_rn(pk, v.w));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float c = cc[j * 4 + kk];
                a.x = __fmaf_rn(c, r[j].x, a.x);
                a.y = __fmaf_rn(c, r[j].y, a.y);
                a.z = __fmaf_rn(c, r[j].z, a.z);
                a.w = __fmaf_rn(c, r[j].w, a.w);
            }
            *(float4*) (oo + (size_t) kk * hp.dim) = a;
        }
        return;
    }
    const float vv[4] = {v.x, v.y, v.z, v.w};
    for (int u = 0; u < 4; ++u)
        for (int kk = 0; kk < hp.hc; ++kk) {
            float acc = __fmul_rn(pp[kk], vv[u]);
            for (int j = 0; j < hp.hc; ++j) acc = __fmaf_rn(cc[j * hp.hc + kk], rr[(size_t) j * hp.dim + u], acc);
            oo[(size_t) kk * hp.dim + u] = acc;
        }
}

__global__ void __launch_bounds__(kThreads) hc_post_inplace_v4_kernel(const float* __restrict__ y, float* __restrict__ h,
                                                                      const float* __restrict__ post,
                                                                      const float* __restrict__ comb, int dim4) {
    const int e4 = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    if (e4 >= dim4) return;
    float4* r4 = (float4*) (h + (size_t) t * 4 * (size_t) dim4 * 4);
    const float4 yv = ((const float4*) (y + (size_t) t * (size_t) dim4 * 4))[e4];
    const float* pt = post + (size_t) t * 8;
    const float* ct = comb + (size_t) t * 64;
    float4 rv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) rv[j] = r4[(size_t) j * dim4 + e4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float pk = pt[k];
        float4 a = make_float4(__fmul_rn(pk, yv.x), __fmul_rn(pk, yv.y), __fmul_rn(pk, yv.z), __fmul_rn(pk, yv.w));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float c = ct[j * 4 + k];
            a.x = __fmaf_rn(c, rv[j].x, a.x);
            a.y = __fmaf_rn(c, rv[j].y, a.y);
            a.z = __fmaf_rn(c, rv[j].z, a.z);
            a.w = __fmaf_rn(c, rv[j].w, a.w);
        }
        if (gridDim.y >= 128u) st_cs_f4(r4 + (size_t) k * dim4 + e4, a);
        else r4[(size_t) k * dim4 + e4] = a;
    }
}

__global__ void __launch_bounds__(kThreads) hc_mix_scale_chunk_kernel(const float* __restrict__ h,
                                                                      const float* __restrict__ fn, int hcdim,
                                                                      int n_mix, int T, float eps,
                                                                      float* __restrict__ mixes) {
    constexpr int kMT = 8;
    constexpr int kKT = 256;
    const int t0 = (int) blockIdx.x * kMT;
    const int tid = (int) threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int rload = tid >> 6;
    const int c4 = (tid & 63) * 4;
    __shared__ float hs[kMT][kKT];
    __shared__ float ss_part[kMT][2];
    __shared__ float inv_s[kMT];

    float acc[4][kMT];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) acc[mi][mt] = 0.0f;

    float ss0 = 0.0f, ss1 = 0.0f;
    const int t_a = t0 + rload, t_b = t0 + rload + 4;
    const float* ha = t_a < T ? h + (size_t) t_a * hcdim : nullptr;
    const float* hb = t_b < T ? h + (size_t) t_b * hcdim : nullptr;

    for (int k = 0; k < hcdim; k += kKT) {
        if (ha != nullptr) {
            const float4 v = __ldg((const float4*) (ha + k + c4));
            *(float4*) (&hs[rload][c4]) = v;
            ss0 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        if (hb != nullptr) {
            const float4 v = __ldg((const float4*) (hb + k + c4));
            *(float4*) (&hs[rload + 4][c4]) = v;
            ss1 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        __syncthreads();
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int m = w + mi * 8;
            if (m >= n_mix) break;
            const float* wm = fn + (size_t) m * hcdim + k;
            const float4 w0 = __ldg((const float4*) (wm + lane * 4));
            const float4 w1 = __ldg((const float4*) (wm + 128 + lane * 4));
#pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                if (t0 + mt >= T) break;
                const float4 h0 = *(const float4*) (&hs[mt][lane * 4]);
                const float4 h1 = *(const float4*) (&hs[mt][128 + lane * 4]);
                acc[mi][mt] += h0.x * w0.x + h0.y * w0.y + h0.z * w0.z + h0.w * w0.w +
                               h1.x * w1.x + h1.y * w1.y + h1.z * w1.z + h1.w * w1.w;
            }
        }
        __syncthreads();
    }
    ss0 = warp_sum(ss0);
    ss1 = warp_sum(ss1);
    if (lane == 0) {
        ss_part[rload][w & 1] = ss0;
        ss_part[rload + 4][w & 1] = ss1;
    }
    __syncthreads();
    if (tid < kMT) inv_s[tid] = rsqrtf((ss_part[tid][0] + ss_part[tid][1]) / (float) hcdim + eps);
    __syncthreads();
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int m = w + mi * 8;
        if (m >= n_mix) break;
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            if (t0 + mt >= T) break;
            const float s_val = warp_sum(acc[mi][mt]);
            if (lane == 0) mixes[(size_t) (t0 + mt) * 32 + m] = s_val * inv_s[mt];
        }
    }
}

// (DS4_HC_MSN) Fused hc_mix_split (F32/BF16/FP16) + hc_pre_norm (+ optional FFN pre_copy) in 1 launch (0-ULP).
template <int WKind>
__global__ void __launch_bounds__(1024) hc_msn_kernel(const HcMsn a) {
    const size_t t = blockIdx.y;
    const HcFuse& f = a.f;
    const int dim = f.dim, hc = f.hc, hcdim = hc * dim;
    const int nmb = (a.n_mix + 3) / 4;
    if ((int) blockIdx.x == nmb) {
        const float* mix = f.mix + 8 * t;
        const float* h = f.h + t * (size_t) hcdim;
        float* x = f.x + t * (size_t) dim;
        float ss = 0.0f;
        const int dim4 = dim >> 2;
        if (hc == 4 && (dim & 3) == 0 && dim4 <= 2 * (int) blockDim.x &&
            (((uintptr_t) h & 15u) == 0u) && (((uintptr_t) x & 15u) == 0u) &&
            (f.w == nullptr || (((uintptr_t) f.w & 15u) == 0u))) {
            // Wave S53-B: 128-bit float4 ld_cs_f4 decode mHC pre-norm (80x/decode step: 48 -> 12 mem ops/thread!)
            const float m0 = mix[0], m1 = mix[1], m2 = mix[2], m3 = mix[3];
            const float4* h0 = reinterpret_cast<const float4*>(h);
            const float4* h1 = reinterpret_cast<const float4*>(h + (size_t) dim);
            const float4* h2 = reinterpret_cast<const float4*>(h + (size_t) 2 * dim);
            const float4* h3 = reinterpret_cast<const float4*>(h + (size_t) 3 * dim);
            const float4* w4 = f.w != nullptr ? reinterpret_cast<const float4*>(f.w) : nullptr;
            float4 r4[2], wn4[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int e4 = (int) threadIdx.x + u * (int) blockDim.x;
                if (e4 < dim4) {
                    const float4 a0 = ld_cs_f4(h0 + e4);
                    const float4 a1 = ld_cs_f4(h1 + e4);
                    const float4 a2 = ld_cs_f4(h2 + e4);
                    const float4 a3 = ld_cs_f4(h3 + e4);
                    const float4 c = make_float4(
                        m0 * a0.x + m1 * a1.x + m2 * a2.x + m3 * a3.x,
                        m0 * a0.y + m1 * a1.y + m2 * a2.y + m3 * a3.y,
                        m0 * a0.z + m1 * a1.z + m2 * a2.z + m3 * a3.z,
                        m0 * a0.w + m1 * a1.w + m2 * a2.w + m3 * a3.w);
                    r4[u] = c;
                    if (w4 != nullptr) wn4[u] = __ldg(w4 + e4);
                    ss += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
                }
            }
            const float inv = rsqrtf(fast_div_pos(block_sum(ss), (float) dim) + f.eps);
            float4* x4 = reinterpret_cast<float4*>(x);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int e4 = (int) threadIdx.x + u * (int) blockDim.x;
                if (e4 < dim4) {
                    if (w4 != nullptr) {
                        x4[e4] = make_float4(r4[u].x * inv * wn4[u].x, r4[u].y * inv * wn4[u].y,
                                             r4[u].z * inv * wn4[u].z, r4[u].w * inv * wn4[u].w);
                    } else {
                        x4[e4] = r4[u];
                    }
                }
            }
            return;
        }
        const bool four = hc == 4 && dim <= 8 * (int) blockDim.x;
        if (four) {
            float r[8], wn[8];
            const float m0 = mix[0], m1 = mix[1], m2 = mix[2], m3 = mix[3];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int e = (int) threadIdx.x + u * (int) blockDim.x;
                if (e < dim) {
                    float v = 0.0f;
                    v += m0 * h[e];
                    v += m1 * h[(size_t) dim + e];
                    v += m2 * h[(size_t) 2 * dim + e];
                    v += m3 * h[(size_t) 3 * dim + e];
                    r[u] = v;
                    wn[u] = f.w != nullptr ? f.w[e] : 0.0f;
                    ss += v * v;
                }
            }
            const float inv = rsqrtf(fast_div_pos(block_sum(ss), (float) dim) + f.eps);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int e = (int) threadIdx.x + u * (int) blockDim.x;
                if (e < dim) x[e] = f.w != nullptr ? r[u] * inv * wn[u] : r[u];
            }
            return;
        }
        for (int e = threadIdx.x; e < dim; e += blockDim.x) {
            float v = 0.0f;
            for (int s = 0; s < hc; ++s) v += mix[s] * h[(size_t) s * dim + e];
            ss += v * v;
        }
        const float inv = rsqrtf(fast_div_pos(block_sum(ss), (float) dim) + f.eps);
        for (int e = threadIdx.x; e < dim; e += blockDim.x) {
            float v = 0.0f;
            for (int s = 0; s < hc; ++s) v += mix[s] * h[(size_t) s * dim + e];
            x[e] = f.w != nullptr ? v * inv * f.w[e] : v;
        }
        return;
    }
    __shared__ float red[4][2][8];
    __shared__ float tot[4][2];
    __shared__ unsigned last[4];
    __shared__ float mx[32];
    const int gq = threadIdx.x >> 8, st = threadIdx.x & 255, lane = threadIdx.x & 31, wg = st >> 5;
    const int m = 4 * (int) blockIdx.x + gq;
    float acc = 0.0f, sq = 0.0f;
    if (m < a.n_mix) {
        const float* xh = f.h + t * (size_t) hcdim;
        const bool reuse_w = (gridDim.y > 1u);
        constexpr int kStep = kThreads * 4;
        if constexpr (WKind == 0) {
            const float* w = a.fn + (size_t) m * hcdim;
            for (int k = st * 4; k < hcdim; k += kStep) {
                const float4 hv = *(const float4*) (xh + k);
                const float4 wv = reuse_w ? ld_ca_f4(w + k) : ld_cs_f4(w + k);
                acc += hv.x * wv.x + hv.y * wv.y + hv.z * wv.z + hv.w * wv.w;
                sq += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
            }
        } else {
            const uint16_t* w16 = a.fn16 + (size_t) m * hcdim;
            constexpr bool kIsF16 = (WKind == 2);
            for (int k = st * 4; k < hcdim; k += kStep) {
                const float4 hv = *(const float4*) (xh + k);
                const ushort4 wv = reuse_w ? ld_ca_us4(w16 + k) : ld_cs_us4(w16 + k);
                acc += hv.x * hc_unpack16<kIsF16>(wv.x) + hv.y * hc_unpack16<kIsF16>(wv.y) +
                       hv.z * hc_unpack16<kIsF16>(wv.z) + hv.w * hc_unpack16<kIsF16>(wv.w);
                sq += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
            }
        }
    }
    acc = warp_sum(acc);
    sq = warp_sum(sq);
    if (lane == 0) {
        red[gq][0][wg] = acc;
        red[gq][1][wg] = sq;
    }
    __syncthreads();
    if (wg == 0) {
        const float ua = warp_sum(lane < 8 ? red[gq][0][lane] : 0.0f);
        const float us = warp_sum(lane < 8 ? red[gq][1][lane] : 0.0f);
        if (lane == 0) {
            tot[gq][0] = ua;
            tot[gq][1] = us;
        }
    }
    __syncthreads();
    float* mixes = (float*) f.mixes;
    if (st == 0) {
        last[gq] = 0u;
        if (m < a.n_mix) {
            mixes[t * 32 + m] = tot[gq][0] * rsqrtf(fast_div_pos(tot[gq][1], (float) hcdim) + a.mix_eps);
            __threadfence();
            last[gq] = atomicAdd(a.cnt + t, 1u) == (unsigned) a.n_mix - 1u ? 1u : 0u;
        }
    }
    __syncthreads();
    if (last[gq] == 0u || wg != 0) return;
    __threadfence();
    mx[lane] = lane < a.n_mix ? ld_fresh(mixes + t * 32 + lane) : 0.0f;
    __syncwarp();
    if (lane == 0) a.cnt[t] = 0u;
    float* pre = f.pre + 8 * t;
    float* post = f.post + 8 * t;
    float* comb = f.comb + 64 * t;
    float* pre_copy = f.pre_copy != nullptr ? f.pre_copy + 8 * t : nullptr;
    const float eps = f.hc_eps;
    float pv = 0.0f;
    if (lane < hc) {
        pv = fast_div_pos(1.0f, 1.0f + expf(-(mx[lane] * f.scale[0] + f.base[lane]))) + eps;
        pre[lane] = pv;
        post[lane] = fast_div_pos(2.0f, 1.0f + expf(-(mx[hc + lane] * f.scale[1] + f.base[hc + lane])));
    }
    if (pre_copy != nullptr && lane < 8) {
        if (lane < hc) pre_copy[lane] = pv;
        else ((uint32_t*) pre_copy)[lane] = ((const uint32_t*) pre)[lane];
    }
    const bool on = lane < 16;
    float c = on ? mx[8 + lane] * f.scale[2] + f.base[8 + lane] : -FLT_MAX;
    auto row_sum = [&](float u) {
        u += __shfl_xor_sync(0xffffffffu, u, 1);
        return u + __shfl_xor_sync(0xffffffffu, u, 2);
    };
    auto col_sum = [&](float u) {
        u += __shfl_xor_sync(0xffffffffu, u, 4);
        return u + __shfl_xor_sync(0xffffffffu, u, 8);
    };
    float mm = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
    c = on ? expf(c - mm) : 0.0f;
    c = fast_div_pos(c, row_sum(c)) + eps;
    c = on ? c : 0.0f;
    c = fast_div_pos(c, col_sum(c) + eps);
    for (int it = 1; it < f.iters; ++it) {
        c = fast_div_pos(c, row_sum(c) + eps);
        c = fast_div_pos(c, col_sum(c) + eps);
    }
    if (on) comb[lane] = c;
}

// (DS4_KV_ONE + DS4_FIN_FOLD) ring_to_ext + finish(KV) + ext_to_ring (+ optional finish(Q)) in 1 launch (0-ULP).
__global__ void __launch_bounds__(kThreads) kv_rows_kernel(uint8_t* ring, uint16_t* __restrict__ ext, long long p0, int n,
                                                           int d, float* x, int len, long long stride, Finish f, int T,
                                                           uint8_t* __restrict__ backup, float* qx, long long qstride,
                                                           Finish fq, const int* __restrict__ pos_ptr) {
    const long long eff_p0 = pos_ptr != nullptr ? (long long) (*pos_ptr) : p0;
    const int r = (int) blockIdx.x;
    const bool is_q = (r >= n);
    if (!is_q) {
        ring_row_to_ext(ring, ext + (size_t) r * d, eff_p0 - n + r, n, d);
        if (r >= T) return;
        __syncthreads();
    }
    const Finish fa = is_q ? fq : f;
    const int vi = is_q ? (r - n) : r;
    const uint32_t vpp = (uint32_t) max(1, fa.vpp);
    const int qv = (vpp == 1u) ? vi
                               : (((vpp & (vpp - 1u)) == 0u) ? (int) ((uint32_t) vi >> (__ffs((int) vpp) - 1))
                                                             : (int) ((uint32_t) vi / vpp));
    const int vp = fa.rd > 0 ? (fa.pos_ptr != nullptr ? *fa.pos_ptr : fa.pos) + qv * fa.pos_step : 0;
    float* const vx = is_q ? (qx + (long long) vi * qstride) : (x + (long long) vi * stride);
    uint16_t* const vdst = fa.dst != nullptr ? fa.dst + (long long) vi * fa.dst_stride : nullptr;
    finish_vec<false, 2>(vx, len, fa, vp, vdst, vi);
    if (is_q) return;
    __syncthreads();
    ext_row_to_ring(ext + (size_t) (n + r) * d, ring, eff_p0, n, T, r, d, backup);
}

// (DS4_MOE_LATE_PART / DS4_LATE_POST) Add host-mapped CPU-lane MoE rows after TP allreduce (+ fused hc_post, 0-ULP).
__global__ void __launch_bounds__(kThreads) add_part_rows_kernel(float* out, int n4, const float* part, size_t stride,
                                                                 const int* flag) {
    const int t = (int) blockIdx.y;
    __shared__ int on;
    if (threadIdx.x == 0) on = flag[t];
    __syncthreads();
    if (on == 0) return;
    float4* o = reinterpret_cast<float4*>(out) + (size_t) t * n4;
    const float4* p = reinterpret_cast<const float4*>(part + (size_t) t * stride);
    for (int q = (int) blockIdx.x * blockDim.x + (int) threadIdx.x; q < n4; q += (int) gridDim.x * blockDim.x) {
        const float4 a = o[q], b = p[q];
        o[q] = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
    }
}

__global__ void __launch_bounds__(kThreads) late_post_kernel(float* out, int n4, const float* part, size_t stride,
                                                             const int* flag, HcPost hp) {
    const int t = (int) blockIdx.y;
    __shared__ int on;
    if (threadIdx.x == 0) on = flag[t];
    __syncthreads();
    float4* o = reinterpret_cast<float4*>(out) + (size_t) t * n4;
    const float4* p = reinterpret_cast<const float4*>(part + (size_t) t * stride);
    for (int q = (int) blockIdx.x * blockDim.x + (int) threadIdx.x; q < n4; q += (int) gridDim.x * blockDim.x) {
        float4 v = o[q];
        if (on != 0) {
            const float4 b = p[q];
            v = make_float4(__fadd_rn(v.x, b.x), __fadd_rn(v.y, b.y), __fadd_rn(v.z, b.z), __fadd_rn(v.w, b.w));
            o[q] = v;
        }
        hc_post4(v, t, 4 * q, hp);
    }
}

// (DS4_AR_POST) 1-launch NVLink P2P allreduce + hc_post for small decode windows (gridDim.x <= 32, uses p2p_flags[slot*32 + blockIdx.x]).
template <bool F16>
__global__ void __launch_bounds__(kThreads) ar2_p2p_post_kernel(
    float* __restrict__ x, int n4, float* __restrict__ peer_base, const float* __restrict__ local_base,
    unsigned* __restrict__ peer_flags_base, const unsigned* __restrict__ local_flags_base,
    size_t stride, int slots, unsigned seq, const unsigned* __restrict__ seq_ptr, unsigned seq_off,
    int mi, HcPost hp) {
    const unsigned eff_seq = seq_ptr != nullptr ? (*seq_ptr + seq_off) : seq;
    const int slot = (int) (eff_seq % (unsigned) slots);
    float4* x4 = (float4*) x;
    const int per = (n4 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = min(n4, (int) blockIdx.x * per), hi = min(n4, lo + per);
    float* peer_buf = peer_base + (size_t) slot * stride;
    const float* local_buf = local_base + (size_t) slot * stride;
    for (int q = lo + (int) threadIdx.x; q < hi; q += blockDim.x) {
        if constexpr (F16) st_cg_u2(((uint2*) peer_buf) + q, to_h4(sat4(ld_cs_f4_ar(x4 + q))));
        else st_cg_f4(((float4*) peer_buf) + q, ld_cs_f4_ar(x4 + q));
    }
    // Wave S38-A (1CatRT #2327): __syncthreads() puts all CTA stores before thread 0's st.release.sys.global.u32!
    __syncthreads();
    __shared__ int sh_ok;
    if (threadIdx.x == 0) {
        st_release_sys_u32(peer_flags_base + (size_t) slot * 32 + blockIdx.x, eff_seq);
        sh_ok = wait_at_least(local_flags_base + (size_t) slot * 32 + blockIdx.x, eff_seq) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_ok) return;
    for (int q = lo + (int) threadIdx.x; q < hi; q += blockDim.x) {
        float4 a, b;
        if constexpr (F16) {
            a = from_h4(to_h4(sat4(x4[q])));
            b = from_h4(ld_fresh((const uint2*) local_buf + q));
        } else {
            a = x4[q];
            b = ld_fresh((const float4*) local_buf + q);
        }
        const float4 p = mi == 0 ? a : b, r = mi == 0 ? b : a;
        const float4 v = make_float4(__fadd_rn(p.x, r.x), __fadd_rn(p.y, r.y), __fadd_rn(p.z, r.z), __fadd_rn(p.w, r.w));
        x4[q] = v;
        const int t = (4 * q) / hp.dim;
        hc_post4(v, t, 4 * q - t * hp.dim, hp);
    }
}

void hc_post_inplace(const float* y, float* h, const float* post, const float* comb, int dim, int hc, int T,
                     cudaStream_t s) {
#if defined(STRATA_METAL)
    if (strata::dsv41::metal_host::hc_post(y, h, post, comb, dim, hc, T)) return;
#else
    static const bool v4 = [] {
        const char* e = std::getenv("DS4_VEC4_POST");
        return e == nullptr || std::atoi(e) != 0;   // default ON (4x fewer memory txns on T>=64, 0-ULP)
    }();
    if (v4 && hc == 4 && T >= 1 && (dim & 3) == 0 && (((uintptr_t) y | (uintptr_t) h) & 15u) == 0) {
        strata_ds4_launch(hc_post_inplace_v4_kernel, dim3(cdiv(dim / 4, kThreads), T), kThreads, 0, s, y, h, post, comb,
                          dim / 4);
        return;
    }
#endif
    strata_ds4_launch(hc_post_inplace_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s, y, h, post, comb, dim, hc);
}
void hc_mix_scale(const float* h, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s) {
#if defined(STRATA_METAL)
    if (strata::dsv41::metal_host::hc_mix_scale(h, hcdim, n_mix, T, eps, mixes)) return;
#endif
    strata_ds4_launch(hc_mix_scale_kernel, T, kThreads, 0, s, h, hcdim, n_mix, eps, mixes);
}
bool hc_mix_scale_chunk(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes,
                        cudaStream_t s) {
    if (T <= 0 || hcdim <= 0 || (hcdim & 255) != 0 || n_mix <= 0 || n_mix > 32) return false;
    strata_ds4_launch(hc_mix_scale_chunk_kernel, cdiv(T, 8), kThreads, 0, s, h, fn, hcdim, n_mix, T, eps, mixes);
    return true;
}
bool hc_chunk_scale_split_prenorm(const float* h, const float* in_pre, const float* norm_w, int dim, int T, float eps,
                                  float* mixes, int n_mix, bool do_scale, bool do_split,
                                  const float* scale, const float* base, int iters, float hc_eps,
                                  float* out_pre, float* out_post, float* out_comb,
                                  float* x, uint16_t* x16, cudaStream_t s) {
    if (T <= 0 || dim <= 0 || dim > 8192) return false;
    strata_ds4_launch(hc_chunk_scale_split_prenorm_kernel, T, 1024, 0, s,
                      h, in_pre, norm_w, dim, eps, mixes, n_mix, do_scale, do_split,
                      scale, base, iters, hc_eps, out_pre, out_post, out_comb, x, x16);
    return true;
}

// Wave S11: Wide-column hc_msn (6 cols/CTA, 256t: reads h ONCE per 6 cols => 6x less h traffic, 1.98x faster at T=32, 0 spills)
template <int WKind, int KCOLS>
__global__ void __launch_bounds__(256) hc_msn_wide_kernel(const HcMsn a) {
    const size_t t = blockIdx.y;
    const HcFuse& f = a.f;
    const int dim = f.dim, hc = f.hc, hcdim = hc * dim;
    const int nmb = (a.n_mix + KCOLS - 1) / KCOLS;
    if ((int) blockIdx.x == nmb) {
        const float* mix = f.mix + 8 * t;
        const float* h = f.h + t * (size_t) hcdim;
        float* x = f.x + t * (size_t) dim;
        const float m0 = mix[0], m1 = mix[1], m2 = mix[2], m3 = mix[3];
        float ss = 0.0f;
        for (int e = (int) threadIdx.x; e < dim; e += 256) {
            const float v = m0 * h[e] + m1 * h[(size_t) dim + e] + m2 * h[(size_t) 2 * dim + e] + m3 * h[(size_t) 3 * dim + e];
            ss += v * v;
        }
        const float inv = rsqrtf(fast_div_pos(block_sum(ss), (float) dim) + f.eps);
        for (int e = (int) threadIdx.x; e < dim; e += 256) {
            const float v = m0 * h[e] + m1 * h[(size_t) dim + e] + m2 * h[(size_t) 2 * dim + e] + m3 * h[(size_t) 3 * dim + e];
            x[e] = f.w != nullptr ? v * inv * f.w[e] : v;
        }
        return;
    }
    __shared__ float red[KCOLS + 1][8];
    __shared__ unsigned is_last;
    __shared__ float mx[32];
    const int tid = (int) threadIdx.x, lane = tid & 31, wg = tid >> 5;
    const int m0 = (int) blockIdx.x * KCOLS;
    const float* xh = f.h + t * (size_t) hcdim;
    float acc[KCOLS];
#pragma unroll
    for (int c = 0; c < KCOLS; ++c) acc[c] = 0.0f;
    const bool reuse_w = (gridDim.y > 1u);
    float sq = 0.0f;
    if constexpr (WKind == 0) {
        for (int k = tid * 4; k < hcdim; k += 256 * 4) {
            const float4 hv = *(const float4*) (xh + k);
            sq += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
#pragma unroll
            for (int c = 0; c < KCOLS; ++c) {
                const int m = m0 + c;
                if (m < a.n_mix) {
                    const float4 wv = reuse_w ? ld_ca_f4(a.fn + (size_t) m * hcdim + k) : ld_cs_f4(a.fn + (size_t) m * hcdim + k);
                    acc[c] += hv.x * wv.x + hv.y * wv.y + hv.z * wv.z + hv.w * wv.w;
                }
            }
        }
    } else {
        constexpr bool kIsF16 = (WKind == 2);
        for (int k = tid * 4; k < hcdim; k += 256 * 4) {
            const float4 hv = *(const float4*) (xh + k);
            sq += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
#pragma unroll
            for (int c = 0; c < KCOLS; ++c) {
                const int m = m0 + c;
                if (m < a.n_mix) {
                    const ushort4 wv = reuse_w ? ld_ca_us4(a.fn16 + (size_t) m * hcdim + k) : ld_cs_us4(a.fn16 + (size_t) m * hcdim + k);
                    acc[c] += hv.x * hc_unpack16<kIsF16>(wv.x) + hv.y * hc_unpack16<kIsF16>(wv.y) +
                              hv.z * hc_unpack16<kIsF16>(wv.z) + hv.w * hc_unpack16<kIsF16>(wv.w);
                }
            }
        }
    }
    sq = warp_sum(sq);
    if (lane == 0) red[KCOLS][wg] = sq;
#pragma unroll
    for (int c = 0; c < KCOLS; ++c) {
        acc[c] = warp_sum(acc[c]);
        if (lane == 0) red[c][wg] = acc[c];
    }
    __syncthreads();
    float* mixes = (float*) f.mixes;
    if (wg == 0) {
        const float us = warp_sum(lane < 8 ? red[KCOLS][lane] : 0.0f);
        const float inv = rsqrtf(fast_div_pos(us, (float) hcdim) + a.mix_eps);
#pragma unroll
        for (int c = 0; c < KCOLS; ++c) {
            const float ua = warp_sum(lane < 8 ? red[c][lane] : 0.0f);
            if (lane == 0 && m0 + c < a.n_mix) mixes[t * 32 + m0 + c] = ua * inv;
        }
        if (lane == 0) {
            __threadfence();
            is_last = atomicAdd(a.cnt + t, 1u) == (unsigned) (nmb - 1) ? 1u : 0u;
        }
    }
    __syncthreads();
    if (is_last == 0u || wg != 0) return;
    __threadfence();
    mx[lane] = lane < a.n_mix ? ld_fresh(mixes + t * 32 + lane) : 0.0f;
    __syncwarp();
    if (lane == 0) a.cnt[t] = 0u;
    float* pre = f.pre + 8 * t;
    float* post = f.post + 8 * t;
    float* comb = f.comb + 64 * t;
    float* pre_copy = f.pre_copy != nullptr ? f.pre_copy + 8 * t : nullptr;
    const float eps = f.hc_eps;
    float pv = 0.0f;
    if (lane < hc) {
        pv = fast_div_pos(1.0f, 1.0f + expf(-(mx[lane] * f.scale[0] + f.base[lane]))) + eps;
        pre[lane] = pv;
        post[lane] = fast_div_pos(2.0f, 1.0f + expf(-(mx[hc + lane] * f.scale[1] + f.base[hc + lane])));
    }
    if (pre_copy != nullptr && lane < 8) {
        if (lane < hc) pre_copy[lane] = pv;
        else ((uint32_t*) pre_copy)[lane] = ((const uint32_t*) pre)[lane];
    }
    const bool on = lane < 16;
    float c = on ? mx[8 + lane] * f.scale[2] + f.base[8 + lane] : -FLT_MAX;
    auto row_sum = [&](float u) {
        u += __shfl_xor_sync(0xffffffffu, u, 1);
        return u + __shfl_xor_sync(0xffffffffu, u, 2);
    };
    auto col_sum = [&](float u) {
        u += __shfl_xor_sync(0xffffffffu, u, 4);
        return u + __shfl_xor_sync(0xffffffffu, u, 8);
    };
    float mm = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
    c = on ? expf(c - mm) : 0.0f;
    c = fast_div_pos(c, row_sum(c)) + eps;
    c = on ? c : 0.0f;
    c = fast_div_pos(c, col_sum(c) + eps);
    for (int it = 1; it < f.iters; ++it) {
        c = fast_div_pos(c, row_sum(c) + eps);
        c = fast_div_pos(c, col_sum(c) + eps);
    }
    if (on) comb[lane] = c;
}

template <int KCOLS>
static inline void launch_hc_msn_wide_kcols(const HcMsn& a, cudaStream_t s, int T) {
    const unsigned nmb = (unsigned) ((a.n_mix + KCOLS - 1) / KCOLS);
    const dim3 wgrid(nmb + 1u, (unsigned) T);
    if (a.fn16 != nullptr) {
        if (a.fn_is_fp16) strata_ds4_launch(hc_msn_wide_kernel<2, KCOLS>, wgrid, 256, 0, s, a);
        else strata_ds4_launch(hc_msn_wide_kernel<1, KCOLS>, wgrid, 256, 0, s, a);
    } else {
        strata_ds4_launch(hc_msn_wide_kernel<0, KCOLS>, wgrid, 256, 0, s, a);
    }
}

void hc_msn(const HcMsn& a, cudaStream_t s, int T) {
    if (T <= 0) return;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    static const bool wide_on = [] {
        const char* e = std::getenv("DS4_HC_MSN_WIDE");
        return e == nullptr || std::atoi(e) != 0;
    }();
    const s69::HcMsnWidePlan wpl = s69::plan_hc_msn_wide(
        wide_on, s69::hc_msn_wide_min_t(), T, a.n_mix, a.f.hc, a.f.dim);
    if (wpl.use_wide) {
        if (wpl.kcols == 1)      launch_hc_msn_wide_kcols<1>(a, s, T);
        else if (wpl.kcols == 2) launch_hc_msn_wide_kcols<2>(a, s, T);
        else if (wpl.kcols == 3) launch_hc_msn_wide_kcols<3>(a, s, T);
        else                     launch_hc_msn_wide_kcols<6>(a, s, T);
        return;
    }
#endif
    const dim3 grid((unsigned) ((a.n_mix + 3) / 4 + 1), (unsigned) T);
    if (a.fn16 != nullptr) {
        if (a.fn_is_fp16) strata_ds4_launch(hc_msn_kernel<2>, grid, 1024, 0, s, a);
        else strata_ds4_launch(hc_msn_kernel<1>, grid, 1024, 0, s, a);
    } else {
        strata_ds4_launch(hc_msn_kernel<0>, grid, 1024, 0, s, a);
    }
}
void engram_dequant_tok(const uint8_t* src, size_t per, int cols, int T, int hd, float* out, cudaStream_t s, int fmt,
                        size_t row_stride) {
    const size_t rs = row_stride ? row_stride : (size_t) hd;
#if defined(STRATA_METAL)
    if (strata::dsv41::metal_host::engram_dequant_tok(src, per, cols, T, hd, out, fmt, rs)) return;
#endif
    if (T > 0) strata_ds4_launch(engram_dequant_tok_kernel, T * cols, kThreads, 0, s, src, per, cols, hd, out, fmt, rs);
}

void engram_dequant_tok_f16(const uint8_t* src, size_t per, int cols, int T, int hd, uint16_t* out16, cudaStream_t s,
                            int fmt, size_t row_stride) {
    const size_t rs = row_stride ? row_stride : (size_t) hd;
    if (T > 0) strata_ds4_launch(engram_dequant_tok_f16_kernel, T * cols, kThreads, 0, s, src, per, cols, hd, out16, fmt, rs);
}
bool init_moe_sort(cudaStream_t s, size_t* bytes_out) {
    if (bytes_out) *bytes_out = 0;
#if defined(STRATA_METAL)
    (void) s;
    return true;
#else
    if (!moesort::enabled()) return true;
    moesort::Scratch sc{};
    return moesort::get_or_alloc(s, sc, true, bytes_out);
#endif
}

void moe_sort(const int* idx, int T, int k, const int* vs, int n_vs, int* bounds, int* row_tok, int* pos,
              cudaStream_t s) {
    if (T <= 0 || k <= 0 || n_vs <= 0) return;
#if defined(STRATA_METAL)
    if (strata::dsv41::metal_host::moe_sort(idx, T, k, vs, n_vs, bounds, row_tok, pos)) return;
#else
    if (moesort::enabled() && T >= 256 && k >= 1 && k <= kPicks && n_vs >= 1 && n_vs <= moesort::kMaxSlots) {
        moesort::Scratch sc{};
        if (moesort::get_or_alloc(s, sc, true)) {
            const int n = T * k;
            const int n_tiles = std::min(moesort::kMaxTiles, std::max(1, cdiv(n, 128)));
            const int tile_q = cdiv(n, n_tiles);
            strata_ds4_launch(moesort::moe_sort_hist_kernel, n_tiles, 256, 0, s, idx, T, k, vs, n_vs, tile_q,
                              sc.tile_offs);
            strata_ds4_launch(moesort::moe_sort_scan_kernel, 1, 1024, 0, s, sc.tile_offs, n_tiles, n_vs, bounds);
            strata_ds4_launch(moesort::moe_sort_fill_kernel, n_tiles, 128, 0, s, idx, T, k, vs, n_vs, tile_q, bounds,
                              sc.tile_offs, row_tok, pos);
            return;
        }
    }
#endif
    strata_ds4_launch(moe_sort_kernel<false>, n_vs, kThreads, 0, s, idx, T, k, vs, bounds, row_tok, pos);
    strata_ds4_launch(bounds_scan_kernel, 1, 32, 0, s, bounds, n_vs);
    strata_ds4_launch(moe_sort_kernel<true>, n_vs, kThreads, 0, s, idx, T, k, vs, bounds, row_tok, pos);
}
void moe_combine(float* acc, const float* y, const int* pos, const float* w, int T, int k, int r0, int r1, int dim,
                 cudaStream_t s) {
    if (r1 > r0 && T > 0) {
#if defined(STRATA_METAL)
        if (strata::dsv41::metal_host::moe_combine(acc, y, pos, w, T, k, r0, r1, dim)) return;
#else
        static const bool f4_on = [] {
            const char* v = std::getenv("DS4_MOE_COMBINE_F4");
            return v == nullptr || std::atoi(v) != 0;
        }();
        if (f4_on && (dim & 3) == 0 && k >= 1 && k <= kPicks && (((uintptr_t) acc | (uintptr_t) y) & 15u) == 0) {
            const int dim4 = dim >> 2;
            strata_ds4_launch(moe_combine_f4_kernel, dim3(cdiv(dim4, kThreads), T), kThreads, 0, s, acc, y, pos, w, k,
                              r0, r1, dim4);
            return;
        }
#endif
        strata_ds4_launch(moe_combine_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s, acc, y, pos, w, k, r0, r1, dim);
    }
}

void gemv_f16(const uint16_t* W, const float* x, int n, int k, int T, float alpha, float* y, cudaStream_t s) {
    strata_ds4_launch(gemv_f16_kernel, dim3(cdiv(n, kThreads / 32), T), kThreads, 0, s, W, x, n, k, alpha, y);
}
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
static bool gemv_tiled_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DS4_GEMV_TILED");
        return e == nullptr || std::strcmp(e, "0") != 0;
    }();
    return on;
}
#endif

void gemv_f16_rows(const uint16_t* W, const float* x, size_t ldx, int n, int k, int T, float alpha, float* y, size_t ldy,
                   cudaStream_t s) {
#if defined(STRATA_METAL)
    // gemv_f16_rows_kernel on the Metal dispatch; the launch below is the fallback
    if (strata::dsv41::metal_host::gemv_f16_rows(W, x, ldx, n, k, T, alpha, y, ldy)) return;
#endif
    if (T <= 0 || n <= 0) return;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (gemv_tiled_enabled() && n <= 64 && k >= 1024 && (k & 7) == 0 && (ldx & 3) == 0 && T <= 16 &&
        (((uintptr_t) W | (uintptr_t) x) & 15u) == 0) {
        if (T == 1) {
            strata_ds4_launch(gemv_f16_rows_sk_kernel<1>, dim3(n, 1), kThreads, 0, s, W, x, ldx, n, k, T, alpha, y, ldy);
            return;
        }
        if (T == 2) {
            strata_ds4_launch(gemv_f16_rows_sk_kernel<2>, dim3(n, 1), kThreads, 0, s, W, x, ldx, n, k, T, alpha, y, ldy);
            return;
        }
        strata_ds4_launch(gemv_f16_rows_sk_kernel<4>, dim3(n, cdiv(T, 4)), kThreads, 0, s, W, x, ldx, n, k, T, alpha, y, ldy);
        return;
    }
#endif
    strata_ds4_launch(gemv_f16_rows_kernel, dim3(cdiv(n, kThreads / 32), cdiv(T, kRowsT)), kThreads, 0, s, W, x, ldx, n, k, T, alpha,
                      y, ldy);
}

void gemv_f32(const float* W, const float* x, int n, int k, int T, float* y, int ldy, cudaStream_t s) {
#if defined(STRATA_METAL)
    if (T > 0 && ::strata::dsv41::metal_host::gemv_f32(W, x, n, k, T, y, ldy)) return;
#endif
    if (T <= 0 || n <= 0) return;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (gemv_tiled_enabled() && k >= 4 && T >= 2) {
        if (T <= 4) {
            strata_ds4_launch(gemv_wfirst_kernel<1, 4, false>, dim3(cdiv(n, 8), 1), 256, 0, s,
                              W, x, n, k, T, y, ldy);
            return;
        }
        if (T <= 15) {
            strata_ds4_launch(gemv_wfirst_kernel<1, 8, false>, dim3(cdiv(n, 8), cdiv(T, 8)), 256, 0, s,
                              W, x, n, k, T, y, ldy);
            return;
        }
        if (T <= 24) {
            strata_ds4_launch(gemv_regblock_kernel<2, 4, false>, dim3(cdiv(n, 16), cdiv(T, 4)), 256, 0, s,
                              W, x, n, k, T, y, ldy);
            return;
        }
        strata_ds4_launch(gemv_regblock_kernel<2, 8, false>, dim3(cdiv(n, 16), cdiv(T, 8)), 256, 0, s,
                          W, x, n, k, T, y, ldy);
        return;
    }
#endif
    strata_ds4_launch(gemv_f32_kernel, dim3(cdiv(n, kThreads / 32), T), kThreads, 0, s, W, x, n, k, y, ldy);
}

void gemv_bf16_f32(const uint16_t* W, const float* x, int n, int k, int T, float* y, int ldy, cudaStream_t s) {
    if (T <= 0 || n <= 0) return;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (gemv_tiled_enabled() && k >= 4 && T >= 2) {
        if (T <= 4) {
            strata_ds4_launch(gemv_wfirst_kernel<1, 4, true>, dim3(cdiv(n, 8), 1), 256, 0, s,
                              W, x, n, k, T, y, ldy);
            return;
        }
        if (T <= 15) {
            strata_ds4_launch(gemv_wfirst_kernel<1, 8, true>, dim3(cdiv(n, 8), cdiv(T, 8)), 256, 0, s,
                              W, x, n, k, T, y, ldy);
            return;
        }
        if (T <= 24) {
            strata_ds4_launch(gemv_regblock_kernel<2, 4, true>, dim3(cdiv(n, 16), cdiv(T, 4)), 256, 0, s,
                              W, x, n, k, T, y, ldy);
            return;
        }
        if (T >= 96 && n >= 128) {
            strata_ds4_launch(gemv_wfirst_kernel<4, 8, true>, dim3(cdiv(n, 32), cdiv(T, 8)), 256, 0, s,
                              W, x, n, k, T, y, ldy);
            return;
        }
        strata_ds4_launch(gemv_regblock_kernel<2, 8, true>, dim3(cdiv(n, 16), cdiv(T, 8)), 256, 0, s,
                          W, x, n, k, T, y, ldy);
        return;
    }
#endif
    strata_ds4_launch(gemv_bf16_f32_kernel, dim3(cdiv(n, kThreads / 32), T), kThreads, 0, s, W, x, n, k, y, ldy);
}

void bf16_to_f32(const uint16_t* src, float* dst, size_t n, cudaStream_t s) {
    if (n == 0) return;
    const size_t n4 = n / 4;
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(4096, (n4 + kThreads - 1) / kThreads));
    strata_ds4_launch(bf16_to_f32_kernel, blocks, kThreads, 0, s, src, dst, n);
}

void bf16_to_f16(const uint16_t* src, uint16_t* dst, size_t n, cudaStream_t s) {
    if (n == 0) return;
    const size_t n8 = n / 8;
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(4096, (n8 + kThreads - 1) / kThreads));
    strata_ds4_launch(bf16_to_f16_kernel, blocks, kThreads, 0, s, src, dst, n);
}

void f32_f16_residual_f4(const float* x, const uint16_t* x_hi, uint16_t* x_lo, size_t n, cudaStream_t s) {
    if (n == 0) return;
    const size_t n4 = n / 4;
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(4096, (n4 + kThreads - 1) / kThreads));
    strata_ds4_launch(f32_f16_residual_f4_kernel, blocks, kThreads, 0, s, x, x_hi, x_lo, n);
}

void f32_split_2f16_f4(const float* w, uint16_t* w_hi, uint16_t* w_lo, size_t n, cudaStream_t s) {
    if (n == 0) return;
    const size_t n4 = n / 4;
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(4096, (n4 + kThreads - 1) / kThreads));
    strata_ds4_launch(f32_split_2f16_f4_kernel, blocks, kThreads, 0, s, w, w_hi, w_lo, n);
}

void route(const float* logits, const float* bias, int n, int k, int T, float route_scale, int* idx, float* w,
           cudaStream_t s, const float* bias_vl, const VlBits* vl) {
    static const VlBits none = {};
#if defined(STRATA_METAL)
    // route_kernel on the Metal dispatch; the launch below is the fallback
    if (strata::dsv41::metal_host::route(logits, bias, n, k, T, route_scale, idx, w, bias_vl, vl)) return;
#else
    if (strata::ds4::s39::can_use_route_warp384(n, k, T, strata::ds4::s39::vec_s39_enabled())) {
        strata_ds4_launch(route_warp384_kernel, cdiv(T, 4), 128, 0, s, logits, bias, n, k, T, route_scale, idx, w,
                          vl != nullptr ? bias_vl : nullptr, vl != nullptr ? *vl : none);
        return;
    }
#endif
    strata_ds4_launch(route_kernel, T, 512, 0, s, logits, bias, n, k, route_scale, idx, w, vl != nullptr ? bias_vl : nullptr,
                                   vl != nullptr ? *vl : none);
}

void swiglu(const float* g, const float* u, int n, float lim, float* h, cudaStream_t s) {
#if defined(STRATA_METAL)
    // declared here rather than in the header: the header carries the other entry points, this one is only used here
    namespace mh = strata::dsv41::metal_host;
    if (n > 0 && mh::swiglu(g, u, n, lim, h)) return;
#else
    if (strata::ds4::s39::can_use_f4_aligned(
            n, (uintptr_t) g | (uintptr_t) u | (uintptr_t) h, strata::ds4::s39::vec_s39_enabled())) {
        const int n4 = n >> 2;
        strata_ds4_launch(swiglu_f4_kernel, cdiv(n4, kThreads), kThreads, 0, s, g, u, n4, lim, h);
        return;
    }
#endif
    if (n > 0) strata_ds4_launch(swiglu_kernel, cdiv(n, kThreads), kThreads, 0, s, g, u, n, lim, h);
}

void swiglu_f16(const float* g, const float* u, int n, float lim, uint16_t* h16, cudaStream_t s) {
    if (n <= 0) return;
#if !defined(STRATA_METAL)
    if ((n & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(g) | reinterpret_cast<uintptr_t>(u)) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(h16) & 7u) == 0u) {
        const int n4 = n >> 2;
        strata_ds4_launch(swiglu_f16_f4_kernel, cdiv(n4, kThreads), kThreads, 0, s, g, u, n4, lim, h16);
        return;
    }
#endif
    strata_ds4_launch(swiglu_f16_kernel, cdiv(n, kThreads), kThreads, 0, s, g, u, n, lim, h16);
}

void swiglu_interleaved_f16(const float* gu, int T, int sff, float lim, uint16_t* h16, cudaStream_t s) {
    if (T <= 0 || sff <= 0) return;
    const int sff4 = sff >> 2;
    strata_ds4_launch(swiglu_interleaved_f16_f4_kernel, cdiv(T * sff4, kThreads), kThreads, 0, s, gu, T, sff4, lim, h16);
}

void split_cols_2_f4(const float* src, int T, int n0, int n1, float* dst0, int ld0, float* dst1, int ld1, cudaStream_t s) {
    if (T <= 0 || (n0 + n1) <= 0) return;
    const int n0_4 = n0 >> 2, n1_4 = n1 >> 2;
    strata_ds4_launch(split_cols_2_f4_kernel, cdiv(T * (n0_4 + n1_4), kThreads), kThreads, 0, s,
                      src, T, n0_4, n1_4, dst0, ld0, dst1, ld1);
}

void compress_win(const float* kv, const float* score, float* kv_state, float* score_state, int ratio, int p0, int T,
                  int d, const float* w, float eps, float* latent, cudaStream_t s, const int* pos_ptr) {
#if defined(STRATA_METAL)
    // compress_kernel on the Metal dispatch; the launch below is the fallback
    if (pos_ptr == nullptr &&
        strata::dsv41::metal_host::compress_win(kv, score, kv_state, score_state, ratio, p0, T, d, w, eps, latent))
        return;
#endif
    if (pos_ptr == nullptr && p0 >= 0 && ratio >= 2 && ratio <= 16 && d <= 1024 && T > 0) {
        const int rem0 = p0 % ratio;
        const int ng = (rem0 + T) / ratio;
        if (ng >= 2) {
            strata_ds4_launch(compress_groups_kernel, ng, 512, 0, s, kv, score, kv_state, score_state, ratio, rem0, d,
                              w, eps, latent);
            strata_ds4_launch(compress_state_tail_kernel, 1, 512, 0, s, kv, score, kv_state, score_state, ratio, p0, T,
                              d);
            return;
        }
    }
    strata_ds4_launch(compress_kernel, 1, 512, 0, s, kv, score, kv_state, score_state, ratio, p0, T, d, w, eps, latent,
                      pos_ptr);
}

void compress_win_runs(const float* ckr, const float* cgr, const CompressRuns& r, int ratio, int d,
                       const float* w, float eps, float* latent, cudaStream_t s) {
    if (r.runs <= 0 || r.runs > kWin) return;
    if (ratio == 1) {
        int total_t = 0;
        for (int k = 0; k < r.runs; ++k) total_t += r.T[k];
        if (total_t <= 0) return;
        strata_ds4_launch(compress_win_runs_r1_kernel, total_t, kThreads, 0, s, ckr, d, w, eps, latent);
        return;
    }
    strata_ds4_launch(compress_win_runs_kernel, r.runs, 512, 0, s, ckr, cgr, r, ratio, d, w, eps, latent);
}

static int sm_count();

static inline int pow2_shift(int v) {
    if (v <= 0 || (v & (v - 1)) != 0) return -1;
    int sh = 0;
    while ((1 << sh) < v) ++sh;
    return sh;
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
static bool index_sm7x_ready() {
    static std::atomic<uint64_t> checked{0}, ok_mask{0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    const uint64_t bit = 1ull << dev;
    if ((checked.load(std::memory_order_acquire) & bit) == 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            if (prop.major == 7) {
                (void) cudaFuncSetAttribute(indexer_m8n8k4_regkey_kernel<4>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                (void) cudaFuncSetAttribute(indexer_m8n8k4_regkey_kernel<16>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                (void) cudaFuncSetAttribute(indexer_m8n8k4_regkey_kernel<32>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                (void) cudaFuncSetAttribute(indexer_m8n8k4_regkey_kernel<64>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                (void) cudaFuncSetAttribute(candunion::indexer_m8n8k4_regkey_cand_kernel,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                (void) cudaFuncSetAttribute(indexer_m8n8k4_stream_kernel<false>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                (void) cudaFuncSetAttribute(indexer_m8n8k4_stream_kernel<true>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                (void) cudaGetLastError();
                ok_mask.fetch_or(bit, std::memory_order_relaxed);
            }
            checked.fetch_or(bit, std::memory_order_release);
        }
    }
    return (ok_mask.load(std::memory_order_acquire) & bit) != 0;
}

static void launch_regkey_adaptive(const float* q, const float* w, const uint8_t* kc, int heads, int T_cnt,
                                   int n_slice, int pos_beg, const Rows& lim, const IdxRowMap& rmap, float* out,
                                   long long out_stride, const uint8_t* kp, int kp_n, cudaStream_t s) {
    const int bx = cdiv(n_slice, 128);
    const int sm = std::max(1, sm_count());
    const int tile = strata::ds4::s25::choose_regkey_tile(T_cnt, bx, sm, 1);
    if (tile == 64) {
        strata_ds4_launch(indexer_m8n8k4_regkey_kernel<64>, dim3(bx, cdiv(T_cnt, 64)), 128, 0, s, q, w, kc, heads,
                          T_cnt, n_slice, pos_beg, lim, rmap, out, out_stride, kp, kp_n);
    } else if (tile == 32) {
        strata_ds4_launch(indexer_m8n8k4_regkey_kernel<32>, dim3(bx, cdiv(T_cnt, 32)), 128, 0, s, q, w, kc, heads,
                          T_cnt, n_slice, pos_beg, lim, rmap, out, out_stride, kp, kp_n);
    } else if (tile == 4) {
        strata_ds4_launch(indexer_m8n8k4_regkey_kernel<4>, dim3(bx, cdiv(T_cnt, 4)), 128, 0, s, q, w, kc, heads,
                          T_cnt, n_slice, pos_beg, lim, rmap, out, out_stride, kp, kp_n);
    } else {
        strata_ds4_launch(indexer_m8n8k4_regkey_kernel<16>, dim3(bx, cdiv(T_cnt, 16)), 128, 0, s, q, w, kc, heads,
                          T_cnt, n_slice, pos_beg, lim, rmap, out, out_stride, kp, kp_n);
    }
}
#endif

bool init_index_cand_union(cudaStream_t s, size_t* bytes_out) {
    if (bytes_out) *bytes_out = 0;
#if defined(STRATA_USE_HIP) || defined(STRATA_METAL)
    (void) s;
    return true;
#else
    if (!candunion::enabled()) return true;
    candunion::Scratch sc{};
    return candunion::get_or_alloc(s, sc, true, bytes_out);
#endif
}

void index_score_slice(const float* q, const float* w, const void* k, int heads, int hd, int T, int pos_beg,
                       int pos_end, const int* cand, int cand_stride, int blk, const Rows& lim, float* out,
                       long long out_stride, cudaStream_t s, int kfmt, const void* k_pfx, int k_pfx_n) {
    if (hd != 128 || heads > 32 || (kfmt != kKvFp4p && kfmt != kKvBf16)) {
        std::fprintf(stderr, "ds4 index_score_slice: %d heads of %d (keys %d) not covered\n", heads, hd, kfmt);
        return;
    }
    const int n_slice = pos_end - pos_beg;
    if (n_slice <= 0 || T <= 0) return;
    if (pos_beg == 0) {
        index_score(q, w, k, heads, hd, T, pos_end, cand, cand_stride, blk, lim, out, out_stride, s, kfmt, k_pfx,
                    k_pfx_n);
        return;
    }
    const uint8_t* const kp = (const uint8_t*) k_pfx;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (fast_index_enabled() && index_v2_enabled() && kfmt == kKvFp4p && heads >= 1 && heads <= 32 && hd == 128 &&
        index_sm7x_ready()) {
        if (cand == nullptr && T >= strata::ds4::s25::idx_regkey_min_t() && n_slice >= 256) {
            const IdxRowMap rmap{};
            launch_regkey_adaptive(q, w, (const uint8_t*) k, heads, T, n_slice, pos_beg, lim, rmap, out, out_stride, kp,
                                   k_pfx_n, s);
        } else {
            const int sm = std::max(1, sm_count());
            const int bx = std::min(cdiv(n_slice, 256), std::max(1, (2 * sm) / std::max(1, T)));
            const KeyRows dummy_kr{};
            const IdxStartRows dummy_sr{};
            strata_ds4_launch(indexer_m8n8k4_stream_kernel<false>, dim3(bx, T), kThreads, 0, s, q, w, (const uint8_t*) k,
                              kp, k_pfx_n, dummy_kr, heads, n_slice, pos_beg, 0, dummy_sr, cand, cand_stride, blk,
                              pow2_shift(blk), lim, out, out_stride);
        }
        return;
    }
#endif
    // Generic fallback for non-sm_7x or non-fast path: offset pointer only when lim.gen == 0 & no cand/prefix split.
    if (lim.gen == 0 && cand == nullptr && k_pfx == nullptr && k_pfx_n == 0) {
        Rows adj = lim;
        for (int t = 0; t < T; ++t) adj.n[t] = std::max(0, lim.n[t] - pos_beg);
        const uint8_t* k_off = (const uint8_t*) k + (size_t) pos_beg * kv_row_bytes(kfmt, hd);
        index_score(q, w, k_off, heads, hd, T, n_slice, nullptr, 0, 1, adj, out, out_stride, s, kfmt, nullptr, 0);
        return;
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (kfmt == kKvFp4p && index_sm7x_ready()) {
        const KeyRows dummy_kr{};
        const IdxStartRows dummy_sr{};
        strata_ds4_launch(indexer_m8n8k4_stream_kernel<false>, dim3(cdiv(n_slice, 256), T), kThreads, 0, s, q, w,
                          (const uint8_t*) k, kp, k_pfx_n, dummy_kr, heads, n_slice, pos_beg, 0, dummy_sr, cand,
                          cand_stride, blk, pow2_shift(blk), lim, out, out_stride);
        return;
    }
#endif
    const size_t smem = (size_t) (heads * hd + heads) * sizeof(float);
    const dim3 grid(cdiv(n_slice, kThreads), T);
    if (kfmt == kKvFp4p)
        strata_ds4_launch(index_score_kernel<128, kKvFp4p>, grid, kThreads, smem, s, q, w, (const uint8_t*) k, heads,
                          n_slice, cand, cand_stride, blk, lim, out, out_stride, kp, k_pfx_n, pos_beg);
    else
        strata_ds4_launch(index_score_kernel<128, kKvBf16>, grid, kThreads, smem, s, q, w, (const uint8_t*) k, heads,
                          n_slice, cand, cand_stride, blk, lim, out, out_stride, kp, k_pfx_n, pos_beg);
}

void index_score(const float* q, const float* w, const void* k, int heads, int hd, int T, int n, const int* cand,
                 int cand_stride, int blk, const Rows& lim, float* out, long long out_stride, cudaStream_t s,
                 int kfmt, const void* k_pfx, int k_pfx_n) {
    if (hd != 128 || heads > 32 || (kfmt != kKvFp4p && kfmt != kKvBf16)) {
        std::fprintf(stderr, "ds4 index_score: %d heads of %d (keys %d) not covered\n", heads, hd, kfmt);
        return;
    }
    if (n <= 0) return;
#if defined(STRATA_METAL)
    // index_score_kernel<128, kfmt> on the Metal dispatch; the launches below are the fallback
    if (k_pfx_n == 0 &&
        strata::dsv41::metal_host::index_score(q, w, (const uint8_t*) k, heads, hd, T, n, cand, cand_stride, blk, &lim,
                                               out, out_stride, kfmt))
        return;
#endif
    const uint8_t* const kp = (const uint8_t*) k_pfx;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (fast_index_enabled() && index_v2_enabled() && kfmt == kKvFp4p && heads >= 1 && heads <= 32 && hd == 128 &&
        n >= 64 && index_sm7x_ready()) {
        if (cand == nullptr && T >= strata::ds4::s25::idx_regkey_min_t() && n >= 256) {
            const IdxRowMap rmap{};
            launch_regkey_adaptive(q, w, (const uint8_t*) k, heads, T, n, 0, lim, rmap, out, out_stride, kp, k_pfx_n, s);
        } else {
            const int sm = std::max(1, sm_count());
            const int bx = std::min(cdiv(n, 256), std::max(1, (2 * sm) / std::max(1, T)));
            const KeyRows dummy_kr{};
            const IdxStartRows dummy_sr{};
            strata_ds4_launch(indexer_m8n8k4_stream_kernel<false>, dim3(bx, T), kThreads, 0, s, q, w, (const uint8_t*) k,
                              kp, k_pfx_n, dummy_kr, heads, n, 0, 0, dummy_sr, cand, cand_stride, blk, pow2_shift(blk),
                              lim, out, out_stride);
        }
        return;
    }
    if (fast_index_enabled() && heads >= 1 && heads <= 32 && hd == 128 && n >= 64) {
        static std::atomic<uint64_t> fi_checked{0}, fi_cfg{0};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            const uint64_t bit = 1ull << dev;
            if ((fi_checked.load(std::memory_order_acquire) & bit) == 0) {
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                    if (prop.major >= 7) {
                        (void) cudaFuncSetAttribute(index_score_wmma_sm70_kernel<kKvFp4p, 1, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                        (void) cudaFuncSetAttribute(index_score_wmma_sm70_kernel<kKvFp4p, 1, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                        (void) cudaFuncSetAttribute(index_score_wmma_sm70_kernel<kKvFp4p, 2, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                        (void) cudaFuncSetAttribute(index_score_wmma_sm70_kernel<kKvBf16, 1, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                        (void) cudaFuncSetAttribute(index_score_wmma_sm70_kernel<kKvBf16, 1, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                        (void) cudaFuncSetAttribute(index_score_wmma_sm70_kernel<kKvBf16, 2, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                        fi_cfg.fetch_or(bit, std::memory_order_relaxed);
                    }
                    fi_checked.fetch_or(bit, std::memory_order_release);
                }
            }
            if ((fi_cfg.load(std::memory_order_acquire) & bit) != 0) {
                if (cand == nullptr && T >= 4 && n >= 256) {
                    const dim3 wgrid(cdiv(n, 256), cdiv(T, 2));
                    if (kfmt == kKvFp4p)
                        strata_ds4_launch(index_score_wmma_sm70_kernel<kKvFp4p, 2, 4>, wgrid, kThreads, 0, s, q, w, (const uint8_t*) k,
                                          heads, T, n, cand, cand_stride, blk, lim, out, out_stride, kp, k_pfx_n);
                    else
                        strata_ds4_launch(index_score_wmma_sm70_kernel<kKvBf16, 2, 4>, wgrid, kThreads, 0, s, q, w, (const uint8_t*) k,
                                          heads, T, n, cand, cand_stride, blk, lim, out, out_stride, kp, k_pfx_n);
                } else if (T >= 16 && n >= 1024) {
                    const dim3 wgrid(cdiv(n, 256), T);
                    if (kfmt == kKvFp4p)
                        strata_ds4_launch(index_score_wmma_sm70_kernel<kKvFp4p, 1, 4>, wgrid, kThreads, 0, s, q, w, (const uint8_t*) k,
                                          heads, T, n, cand, cand_stride, blk, lim, out, out_stride, kp, k_pfx_n);
                    else
                        strata_ds4_launch(index_score_wmma_sm70_kernel<kKvBf16, 1, 4>, wgrid, kThreads, 0, s, q, w, (const uint8_t*) k,
                                          heads, T, n, cand, cand_stride, blk, lim, out, out_stride, kp, k_pfx_n);
                } else {
                    const dim3 wgrid(cdiv(n, 64), T);
                    if (kfmt == kKvFp4p)
                        strata_ds4_launch(index_score_wmma_sm70_kernel<kKvFp4p, 1, 1>, wgrid, kThreads, 0, s, q, w, (const uint8_t*) k,
                                          heads, T, n, cand, cand_stride, blk, lim, out, out_stride, kp, k_pfx_n);
                    else
                        strata_ds4_launch(index_score_wmma_sm70_kernel<kKvBf16, 1, 1>, wgrid, kThreads, 0, s, q, w, (const uint8_t*) k,
                                          heads, T, n, cand, cand_stride, blk, lim, out, out_stride, kp, k_pfx_n);
                }
                return;
            }
        }
    }
#endif
    const size_t smem = (size_t) (heads * hd + heads) * sizeof(float);
    const dim3 grid(cdiv(n, kThreads), T);
    if (kfmt == kKvFp4p)
        strata_ds4_launch(index_score_kernel<128, kKvFp4p>, grid, kThreads, smem, s, q, w, (const uint8_t*) k, heads, n, cand,
                                                                       cand_stride, blk, lim, out, out_stride, kp, k_pfx_n, 0);
    else
        strata_ds4_launch(index_score_kernel<128, kKvBf16>, grid, kThreads, smem, s, q, w, (const uint8_t*) k, heads, n, cand,
                                                                       cand_stride, blk, lim, out, out_stride, kp, k_pfx_n, 0);
}

bool index_score_rows(const float* q, const float* w, const KeyRows& k_rows, int heads, int hd, int T, int n,
                      const int* cand, int cand_stride, int blk, const Rows& lim, float* out, long long out_stride,
                      cudaStream_t s, int kfmt) {
    if (hd != 128 || heads > 32 || (kfmt != kKvFp4p && kfmt != kKvBf16) || T < 1 || T > kWin) {
        std::fprintf(stderr, "ds4 index_score_rows: %d heads of %d (keys %d, T %d) not covered\n", heads, hd, kfmt, T);
        return false;
    }
    if (n <= 0) return true;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (fast_index_enabled() && index_v2_enabled() && kfmt == kKvFp4p && heads >= 1 && heads <= 32 && hd == 128 &&
        n >= 64 && index_sm7x_ready()) {
        IdxStartRows srows{};
        const int rk_min_t = strata::ds4::s25::idx_regkey_min_t();
        if (cand == nullptr && T >= rk_min_t) {
            bool all_same = true;
            const void* const p0 = k_rows.p[0];
            const void* const pfx0 = k_rows.pfx[0];
            const int pfx_n0 = pfx0 != nullptr ? k_rows.pfx_n[0] : 0;
            for (int t = 1; t < T; ++t) {
                const int pnt = k_rows.pfx[t] != nullptr ? k_rows.pfx_n[t] : 0;
                if (k_rows.p[t] != p0 || k_rows.pfx[t] != pfx0 || pnt != pfx_n0) {
                    all_same = false;
                    break;
                }
            }
            if (all_same && n >= 256) {
                const IdxRowMap rmap{};
                launch_regkey_adaptive(q, w, (const uint8_t*) p0, heads, T, n, 0, lim, rmap, out, out_stride,
                                       (const uint8_t*) pfx0, pfx_n0, s);
                return true;
            }
            // Group-by-pfx: bucket queries by shared prefix pointer so 1 unshared agent never disables regkey.
            bool visited[kWin] = {};
            int max_rem = 0;
            bool any_grp = false;
            for (int i = 0; i < T; ++i) {
                if (visited[i]) continue;
                const void* const gp = k_rows.pfx[i];
                if (gp == nullptr || k_rows.pfx_n[i] < 256) continue;
                IdxRowMap rmap{};
                rmap.use_map = 1;
                int cnt = 0;
                int min_pn = k_rows.pfx_n[i];
                for (int t = i; t < T; ++t) {
                    if (!visited[t] && k_rows.pfx[t] == gp && k_rows.pfx_n[t] >= 256) {
                        rmap.set(cnt++, (uint8_t) t);
                        if (k_rows.pfx_n[t] < min_pn) min_pn = k_rows.pfx_n[t];
                    }
                }
                if (cnt >= rk_min_t) {
                    const int n_shared = std::min(n, min_pn);
                    if (n_shared >= 256) {
                        launch_regkey_adaptive(q, w, (const uint8_t*) gp, heads, cnt, n_shared, 0, lim, rmap, out,
                                               out_stride, (const uint8_t*) gp, n_shared, s);
                        for (int j = 0; j < cnt; ++j) {
                            const int t = (int) rmap.get(j);
                            visited[t] = true;
                            srows.start[t] = n_shared;
                        }
                        any_grp = true;
                    }
                }
            }
            if (strata::ds4::s66::idx_seq_group_enabled()) {
                int lim_n_arr[kWin] = {};
                for (int t = 0; t < T; ++t)
                    lim_n_arr[t] = lim.gen != 0 ? (int) ((lim.p0 + t + 1) / std::max(1, lim.R)) : lim.n[t];
                const auto splan = strata::ds4::s66::plan_seq_regkey_groups(
                    k_rows.p, k_rows.pfx, k_rows.pfx_n, lim_n_arr, srows.start, T, 0, n, rk_min_t);
                for (int gi = 0; gi < splan.n_groups; ++gi) {
                    const auto& grp = splan.groups[gi];
                    const int eff_end = std::min(n, grp.max_ln);
                    const int n_rem = eff_end - grp.start;
                    if (n_rem < 256) continue;
                    IdxRowMap rmap{};
                    rmap.use_map = 1;
                    for (int j = 0; j < grp.count; ++j) rmap.set(j, grp.rows[j]);
                    launch_regkey_adaptive(q, w, (const uint8_t*) grp.p, heads, grp.count, n_rem, grp.start, lim,
                                           rmap, out + grp.start, out_stride, (const uint8_t*) grp.pfx,
                                           grp.pfx_n, s);
                    for (int j = 0; j < grp.count; ++j) srows.start[grp.rows[j]] = n;
                    any_grp = true;
                }
            }
            if (any_grp) {
                srows.use_start = 1;
                max_rem = 0;
                int heavy_T = 0;
                for (int t = 0; t < T; ++t) {
                    const int rem_t = n - srows.start[t];
                    if (rem_t > max_rem) max_rem = rem_t;
                    if (rem_t > 256) ++heavy_T;
                }
                if (max_rem <= 0) return true;
                const int sm = std::max(1, sm_count());
                const int eff_T = std::max(1, heavy_T > 0 ? heavy_T : T);
                const int bx = std::min(cdiv(max_rem, 256), std::max(1, (2 * sm) / eff_T));
                strata_ds4_launch(indexer_m8n8k4_stream_kernel<true>, dim3(bx, T), kThreads, 0, s, q, w, nullptr,
                                  nullptr, 0, k_rows, heads, n, 0, 0, srows, cand, cand_stride, blk, pow2_shift(blk),
                                  lim, out, out_stride);
                return true;
            }
        } else if (cand != nullptr && blk == 8 && T >= 4 && candunion::enabled()) {
            // Shared-prefix candidate-block union regkey (L24/28/32/36 @ ctx > 16K): deduplicates unique blk=8
            // prefix blocks across all queries sharing k_rows.pfx (19x-38x less ik HBM2 traffic on par128_27k!).
            const int max_lk = cdiv(n, 8);
            candunion::Scratch cu_sc{};
            if (max_lk >= 1 && candunion::get_or_alloc(s, cu_sc, true)) {
                bool visited[kWin] = {};
                bool any_grp = false;
                for (int i = 0; i < T; ++i) {
                    if (visited[i]) continue;
                    const void* const gp = k_rows.pfx[i];
                    if (gp == nullptr || k_rows.pfx_n[i] < 256) continue;
                    IdxRowMap rmap{};
                    rmap.use_map = 1;
                    int cnt = 0;
                    int min_pn = k_rows.pfx_n[i];
                    for (int t = i; t < T; ++t) {
                        if (!visited[t] && k_rows.pfx[t] == gp && k_rows.pfx_n[t] >= 256) {
                            rmap.set(cnt++, (uint8_t) t);
                            if (k_rows.pfx_n[t] < min_pn) min_pn = k_rows.pfx_n[t];
                        }
                    }
                    const int n_pfx_blks = min_pn / 8;
                    if (cnt >= 4 && n_pfx_blks >= 32 && n_pfx_blks <= candunion::kMaxPfxBlks &&
                        cnt * max_lk <= candunion::kMaxEntries) {
                        const int max_uniq = std::min(n_pfx_blks, cnt * max_lk);
                        strata_ds4_launch(candunion::cand_invert_kernel, dim3(cdiv(max_lk, 256), cnt), 256, 0, s, cand,
                                          cand_stride, n, max_lk, n_pfx_blks, lim, rmap, out, out_stride, cu_sc.head,
                                          cu_sc.next, cu_sc.entry, cu_sc.uniq_blk, cu_sc.sfx_entry, cu_sc.counters);
                        strata_ds4_launch(candunion::indexer_m8n8k4_regkey_cand_kernel, cdiv(max_uniq, 16), 128, 0, s,
                                          q, w, (const uint8_t*) gp, heads, n, lim, out, out_stride, cu_sc.head,
                                          cu_sc.next, cu_sc.entry, cu_sc.uniq_blk, cu_sc.counters);
                        const int max_sfx_blks = std::min(candunion::kMaxEntries, cnt * max_lk);
                        const int sfx_grid = std::min(160, std::max(1, cdiv(max_sfx_blks, 8)));
                        strata_ds4_launch(candunion::indexer_m8n8k4_cand_sfx_kernel, sfx_grid, 256, 0, s,
                                          q, w, k_rows, cand, cand_stride, heads, n, lim, out, out_stride,
                                          cu_sc.sfx_entry, cu_sc.counters);
                        strata_ds4_launch(candunion::cand_cleanup_kernel, 1, 256, 0, s,
                                          cu_sc.head, cu_sc.uniq_blk, cu_sc.counters);
                        for (int j = 0; j < cnt; ++j) {
                            const int t = (int) rmap.get(j);
                            visited[t] = true;
                            srows.start[t] = n;
                        }
                        any_grp = true;
                    }
                }
                if (any_grp) {
                    srows.use_start = 1;
                    int active_T = 0;
                    for (int t = 0; t < T; ++t)
                        if (srows.start[t] < n) ++active_T;
                    if (active_T == 0) return true;
                    const int sm = std::max(1, sm_count());
                    const int bx = std::min(cdiv(n, 256), std::max(1, (2 * sm) / active_T));
                    strata_ds4_launch(indexer_m8n8k4_stream_kernel<true>, dim3(bx, T), kThreads, 0, s, q, w, nullptr,
                                      nullptr, 0, k_rows, heads, n, 0, 0, srows, cand, cand_stride, blk, pow2_shift(blk),
                                      lim, out, out_stride);
                    return true;
                }
            }
        }
        const int sm = std::max(1, sm_count());
        const int bx = std::min(cdiv(n, 256), std::max(1, (2 * sm) / std::max(1, T)));
        strata_ds4_launch(indexer_m8n8k4_stream_kernel<true>, dim3(bx, T), kThreads, 0, s, q, w, nullptr, nullptr, 0,
                          k_rows, heads, n, 0, 0, srows, cand, cand_stride, blk, pow2_shift(blk), lim, out, out_stride);
        return true;
    }
#endif
    const size_t smem = (size_t) (heads * hd + heads) * sizeof(float);
    const dim3 grid(cdiv(n, kThreads), T);
    if (kfmt == kKvFp4p)
        strata_ds4_launch(index_score_rows_kernel<128, kKvFp4p>, grid, kThreads, smem, s, q, w, k_rows, heads, n, cand,
                          cand_stride, blk, lim, out, out_stride, 0);
    else
        strata_ds4_launch(index_score_rows_kernel<128, kKvBf16>, grid, kThreads, smem, s, q, w, k_rows, heads, n, cand,
                          cand_stride, blk, lim, out, out_stride, 0);
    return true;
}

bool index_score_rows_slice(const float* q, const float* w, const KeyRows& k_rows, int heads, int hd, int T,
                            int pos_beg, int pos_end, const int* cand, int cand_stride, int blk, const Rows& lim,
                            float* out, long long out_stride, cudaStream_t s, int kfmt) {
    if (hd != 128 || heads > 32 || (kfmt != kKvFp4p && kfmt != kKvBf16) || T < 1 || T > kWin) {
        std::fprintf(stderr, "ds4 index_score_rows_slice: %d heads of %d (keys %d, T %d) not covered\n", heads, hd, kfmt, T);
        return false;
    }
    const int n_slice = pos_end - pos_beg;
    if (n_slice <= 0) return true;
    if (pos_beg == 0) {
        return index_score_rows(q, w, k_rows, heads, hd, T, pos_end, cand, cand_stride, blk, lim, out, out_stride, s, kfmt);
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (fast_index_enabled() && index_v2_enabled() && kfmt == kKvFp4p && heads >= 1 && heads <= 32 && hd == 128 &&
        index_sm7x_ready()) {
        IdxStartRows srows{};
        const int rk_min_t = strata::ds4::s25::idx_regkey_min_t();
        if (cand == nullptr && T >= rk_min_t && n_slice >= 256) {
            bool all_same = true;
            const void* const p0 = k_rows.p[0];
            const void* const pfx0 = k_rows.pfx[0];
            const int pfx_n0 = pfx0 != nullptr ? k_rows.pfx_n[0] : 0;
            for (int t = 1; t < T; ++t) {
                const int pnt = k_rows.pfx[t] != nullptr ? k_rows.pfx_n[t] : 0;
                if (k_rows.p[t] != p0 || k_rows.pfx[t] != pfx0 || pnt != pfx_n0) {
                    all_same = false;
                    break;
                }
            }
            if (all_same) {
                const IdxRowMap rmap{};
                launch_regkey_adaptive(q, w, (const uint8_t*) p0, heads, T, n_slice, pos_beg, lim, rmap, out,
                                       out_stride, (const uint8_t*) pfx0, pfx_n0, s);
                return true;
            }
            // Group-by-pfx slice: score shared prefix portion [pos_beg, min(pos_end, min_pn)) with regkey!
            bool visited[kWin] = {};
            bool any_grp = false;
            for (int i = 0; i < T; ++i) {
                if (visited[i]) continue;
                const void* const gp = k_rows.pfx[i];
                if (gp == nullptr || k_rows.pfx_n[i] <= pos_beg + 255) continue;
                IdxRowMap rmap{};
                rmap.use_map = 1;
                int cnt = 0;
                int min_pn = k_rows.pfx_n[i];
                for (int t = i; t < T; ++t) {
                    if (!visited[t] && k_rows.pfx[t] == gp && k_rows.pfx_n[t] > pos_beg + 255) {
                        rmap.set(cnt++, (uint8_t) t);
                        if (k_rows.pfx_n[t] < min_pn) min_pn = k_rows.pfx_n[t];
                    }
                }
                if (cnt >= rk_min_t) {
                    const int n_shared = std::min(n_slice, min_pn - pos_beg);
                    if (n_shared >= 256) {
                        launch_regkey_adaptive(q, w, (const uint8_t*) gp, heads, cnt, n_shared, pos_beg, lim, rmap, out,
                                               out_stride, (const uint8_t*) gp, pos_beg + n_shared, s);
                        for (int j = 0; j < cnt; ++j) {
                            const int t = (int) rmap.get(j);
                            visited[t] = true;
                            srows.start[t] = n_shared;
                        }
                        any_grp = true;
                    }
                }
            }
            if (strata::ds4::s66::idx_seq_group_enabled()) {
                int lim_n_arr[kWin] = {};
                for (int t = 0; t < T; ++t)
                    lim_n_arr[t] = lim.gen != 0 ? (int) ((lim.p0 + t + 1) / std::max(1, lim.R)) : lim.n[t];
                const auto splan = strata::ds4::s66::plan_seq_regkey_groups(
                    k_rows.p, k_rows.pfx, k_rows.pfx_n, lim_n_arr, srows.start, T, pos_beg, n_slice, rk_min_t);
                for (int gi = 0; gi < splan.n_groups; ++gi) {
                    const auto& grp = splan.groups[gi];
                    const int eff_end = std::min(pos_beg + n_slice, grp.max_ln);
                    const int n_rem = eff_end - (pos_beg + grp.start);
                    if (n_rem < 256) continue;
                    IdxRowMap rmap{};
                    rmap.use_map = 1;
                    for (int j = 0; j < grp.count; ++j) rmap.set(j, grp.rows[j]);
                    launch_regkey_adaptive(q, w, (const uint8_t*) grp.p, heads, grp.count, n_rem,
                                           pos_beg + grp.start, lim, rmap, out + grp.start, out_stride,
                                           (const uint8_t*) grp.pfx, grp.pfx_n, s);
                    for (int j = 0; j < grp.count; ++j) srows.start[grp.rows[j]] = n_slice;
                    any_grp = true;
                }
            }
            if (any_grp) {
                srows.use_start = 1;
                int max_rem = 0, heavy_T = 0;
                for (int t = 0; t < T; ++t) {
                    const int rem_t = n_slice - srows.start[t];
                    if (rem_t > max_rem) max_rem = rem_t;
                    if (rem_t > 256) ++heavy_T;
                }
                if (max_rem <= 0) return true;
                const int sm = std::max(1, sm_count());
                const int eff_T = std::max(1, heavy_T > 0 ? heavy_T : T);
                const int bx = std::min(cdiv(max_rem, 256), std::max(1, (2 * sm) / eff_T));
                strata_ds4_launch(indexer_m8n8k4_stream_kernel<true>, dim3(bx, T), kThreads, 0, s, q, w, nullptr,
                                  nullptr, 0, k_rows, heads, n_slice, pos_beg, 0, srows, cand, cand_stride, blk,
                                  pow2_shift(blk), lim, out, out_stride);
                return true;
            }
        }
        const int sm = std::max(1, sm_count());
        const int bx = std::min(cdiv(n_slice, 256), std::max(1, (2 * sm) / std::max(1, T)));
        strata_ds4_launch(indexer_m8n8k4_stream_kernel<true>, dim3(bx, T), kThreads, 0, s, q, w, nullptr, nullptr, 0,
                          k_rows, heads, n_slice, pos_beg, 0, srows, cand, cand_stride, blk, pow2_shift(blk), lim, out,
                          out_stride);
        return true;
    }
#endif
    const size_t smem = (size_t) (heads * hd + heads) * sizeof(float);
    const dim3 grid(cdiv(n_slice, kThreads), T);
    if (kfmt == kKvFp4p)
        strata_ds4_launch(index_score_rows_kernel<128, kKvFp4p>, grid, kThreads, smem, s, q, w, k_rows, heads, n_slice,
                          cand, cand_stride, blk, lim, out, out_stride, pos_beg);
    else
        strata_ds4_launch(index_score_rows_kernel<128, kKvBf16>, grid, kThreads, smem, s, q, w, k_rows, heads, n_slice,
                          cand, cand_stride, blk, lim, out, out_stride, pos_beg);
    return true;
}


// ---------------------------------------------------------------- parallel multi-CTA exact top-k (DS4_TOPK_PAR)
// For long-context decode (N >= 16K, T <= 16) and >=131K prefill, saturates all SMs via 12-bit coarse histogram +
// parallel filter + exact in-SMEM radix finish with lowest-index tie-break (0 stack spills, 100% bit-exact).
#if !defined(STRATA_METAL)
namespace topkpar {

constexpr int kMaxT = 16;
constexpr int kBins = 4096;
constexpr int kCandCap = 8192;

struct Meta {
    uint32_t b_thr;
    int n_above;
    int rem;
    int bucket_cnt;
    unsigned gt_pos;
    unsigned cand_pos;
    int fallback;   // 0=normal, 1=radix fallback, 2=n<=0, 3=k>=n
};

struct Scratch {
    unsigned* hist = nullptr;   // [kMaxT * kBins]
    Meta* meta = nullptr;       // [kMaxT]
    uint32_t* cand_u = nullptr; // [kMaxT * kCandCap]
    int* cand_i = nullptr;      // [kMaxT * kCandCap]
};

static std::mutex g_mu;
static std::map<std::pair<int, cudaStream_t>, Scratch> g_map;
static std::atomic<bool> g_preinit{false};

static bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_TOPK_PAR");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

__global__ void __launch_bounds__(256, 4) hist12_kernel(
    const float* __restrict__ vals, long long stride, Rows r, int n_ctas, unsigned* __restrict__ g_hist) {
    __shared__ unsigned sh[kBins];
    const int tid = (int) threadIdx.x;
    const int cta = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    int n, k;
    rows_at(r, t, n, k);
    if (n <= 0 || k <= 0 || k >= n) return;

    for (int i = tid; i < kBins; i += blockDim.x) sh[i] = 0u;
    __syncthreads();

    const float* row = vals + (long long) t * stride;
    const int chunk = (n + n_ctas - 1) / n_ctas;
    const int lo = cta * chunk;
    const int hi = min(n, lo + chunk);
    if (lo < hi) {
        const bool aligned = (((uintptr_t) row & 15u) == 0u);
        if (aligned) {
            const int lo4 = (lo + 3) & ~3;
            const int hi4 = hi & ~3;
            for (int j = lo + tid; j < min(lo4, hi); j += blockDim.x)
                atomicAdd(&sh[ord_key(ld_cs_f32(row + j)) >> 20], 1u);
            const float4* v4 = (const float4*) row;
            for (int q = (lo4 >> 2) + tid; q < (hi4 >> 2); q += blockDim.x) {
                const float4 f = ld_cs_f4(v4 + q);
                atomicAdd(&sh[ord_key(f.x) >> 20], 1u);
                atomicAdd(&sh[ord_key(f.y) >> 20], 1u);
                atomicAdd(&sh[ord_key(f.z) >> 20], 1u);
                atomicAdd(&sh[ord_key(f.w) >> 20], 1u);
            }
            for (int j = max(lo, hi4) + tid; j < hi; j += blockDim.x)
                atomicAdd(&sh[ord_key(ld_cs_f32(row + j)) >> 20], 1u);
        } else {
            for (int j = lo + tid; j < hi; j += blockDim.x)
                atomicAdd(&sh[ord_key(ld_cs_f32(row + j)) >> 20], 1u);
        }
    }
    __syncthreads();
    unsigned* gh = g_hist + (size_t) t * kBins;
    for (int b = tid; b < kBins; b += blockDim.x) {
        const unsigned c = sh[b];
        if (c != 0u) atomicAdd(&gh[b], c);
    }
}

__global__ void __launch_bounds__(1024, 1) pivot12_kernel(
    unsigned* __restrict__ g_hist, Rows r, Meta* __restrict__ meta) {
    __shared__ unsigned wsum[32];
    const int tid = (int) threadIdx.x;
    const int t = (int) blockIdx.x;
    const int lane = tid & 31, wid = tid >> 5;

    unsigned* gh = g_hist + (size_t) t * kBins;
    unsigned local_sum = 0u;
    unsigned v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int rev = tid * 4 + j;
        const int bin = (kBins - 1) - rev;
        const unsigned c = gh[bin];
        gh[bin] = 0u;
        v[j] = c;
        local_sum += c;
    }
    int n, k;
    rows_at(r, t, n, k);
    if (n <= 0 || k <= 0) {
        if (tid == 0) meta[t] = {0u, 0, 0, 0, 0u, 0u, 2};
        return;
    }
    if (k >= n) {
        if (tid == 0) meta[t] = {0u, 0, 0, 0, 0u, 0u, 3};
        return;
    }
    unsigned ws = local_sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned a = __shfl_up_sync(0xffffffffu, ws, o);
        if (lane >= o) ws += a;
    }
    if (lane == 31) wsum[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        unsigned gs = wsum[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned a = __shfl_up_sync(0xffffffffu, gs, o);
            if (lane >= o) gs += a;
        }
        wsum[lane] = gs;
    }
    __syncthreads();
    const unsigned base = (wid > 0 ? wsum[wid - 1] : 0u) + (ws - local_sum);
    unsigned run = base;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned prev = run;
        run += v[j];
        if (prev < (unsigned) k && run >= (unsigned) k) {
            const int rev = tid * 4 + j;
            const uint32_t b_thr = (uint32_t) ((kBins - 1) - rev);
            Meta m;
            m.b_thr = b_thr;
            m.n_above = (int) prev;
            m.rem = k - (int) prev;
            m.bucket_cnt = (int) v[j];
            m.gt_pos = 0u;
            m.cand_pos = 0u;
            m.fallback = ((int) v[j] > kCandCap) ? 1 : 0;
            meta[t] = m;
        }
    }
}

__global__ void __launch_bounds__(256, 4) collect12_kernel(
    const float* __restrict__ vals, long long stride, Rows r,
    const int* __restrict__ cand, int cand_stride, int blk, int n_ctas,
    Meta* __restrict__ meta, uint32_t* __restrict__ cand_u, int* __restrict__ cand_i,
    int* __restrict__ out, int out_stride) {
    const int tid = (int) threadIdx.x;
    const int cta = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    int n, k;
    rows_at(r, t, n, k);
    if (n <= 0 || k <= 0) return;

    Meta& mt = meta[t];
    const int fb = mt.fallback;
    if (fb == 1 || fb == 2) return;

    int* o = out + (size_t) t * out_stride;
    const int* cd = cand != nullptr ? cand + (size_t) t * cand_stride : nullptr;
    const int chunk = (n + n_ctas - 1) / n_ctas;
    const int lo = cta * chunk;
    const int hi = min(n, lo + chunk);
    if (lo >= hi) return;

    if (fb == 3) {
        for (int j = lo + tid; j < hi; j += blockDim.x)
            o[j] = cd != nullptr ? cd[j / blk] * blk + j % blk : j;
        return;
    }

    const uint32_t b_thr = mt.b_thr;
    const float* row = vals + (long long) t * stride;
    uint32_t* cu = cand_u + (size_t) t * kCandCap;
    int* ci = cand_i + (size_t) t * kCandCap;

    auto emit = [&](uint32_t u, int idx) {
        const uint32_t b = u >> 20;
        if (b > b_thr) {
            const unsigned pos = atomicAdd(&mt.gt_pos, 1u);
            o[pos] = cd != nullptr ? cd[idx / blk] * blk + idx % blk : idx;
        } else if (b == b_thr) {
            const unsigned pos = atomicAdd(&mt.cand_pos, 1u);
            if (pos < (unsigned) kCandCap) {
                cu[pos] = u;
                ci[pos] = idx;
            }
        }
    };

    const bool aligned = (((uintptr_t) row & 15u) == 0u);
    if (aligned) {
        const int lo4 = (lo + 3) & ~3;
        const int hi4 = hi & ~3;
        for (int j = lo + tid; j < min(lo4, hi); j += blockDim.x) emit(ord_key(row[j]), j);
        const float4* v4 = (const float4*) row;
        for (int q = (lo4 >> 2) + tid; q < (hi4 >> 2); q += blockDim.x) {
            const float4 f = v4[q];
            const int base = q << 2;
            emit(ord_key(f.x), base + 0);
            emit(ord_key(f.y), base + 1);
            emit(ord_key(f.z), base + 2);
            emit(ord_key(f.w), base + 3);
        }
        for (int j = max(lo, hi4) + tid; j < hi; j += blockDim.x) emit(ord_key(row[j]), j);
    } else {
        for (int j = lo + tid; j < hi; j += blockDim.x) emit(ord_key(row[j]), j);
    }
}

__global__ void __launch_bounds__(1024, 1) finish12_kernel(
    const float* __restrict__ vals, long long stride, Rows r,
    const int* __restrict__ cand, int cand_stride, int blk,
    const Meta* __restrict__ meta, const uint32_t* __restrict__ cand_u, const int* __restrict__ cand_i,
    int* __restrict__ out, int out_stride) {
    __shared__ unsigned hist[256];
    __shared__ uint32_t prefix_s, mask_s;
    __shared__ int remaining_s, cnt_gt, cnt_eq;
    __shared__ int wgt[32], weq[32];

    const int t = (int) blockIdx.x, tid = (int) threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5, nw = blockDim.x >> 5;
    const unsigned below = (1u << lane) - 1u;
    int n, k;
    rows_at(r, t, n, k);
    if (n <= 0 || k <= 0 || k >= n) return;

    const Meta mt = meta[t];
    if (mt.fallback == 2 || mt.fallback == 3) return;
    int* o = out + (size_t) t * out_stride;
    const int* cd = cand != nullptr ? cand + (size_t) t * cand_stride : nullptr;

    if (mt.fallback == 0) {
        const int nc = mt.bucket_cnt;
        const int rem0 = mt.rem;
        if (rem0 <= 0) return;
        const uint32_t* cu = cand_u + (size_t) t * kCandCap;
        const int* ci = cand_i + (size_t) t * kCandCap;
        const int out_off = mt.n_above;

        if (nc == rem0) {
            for (int i = tid; i < nc; i += blockDim.x) {
                const int ii = ci[i];
                o[out_off + i] = cd != nullptr ? cd[ii / blk] * blk + ii % blk : ii;
            }
            return;
        }
        if (tid == 0) {
            prefix_s = mt.b_thr << 20;
            mask_s = 0xfff00000u;
            remaining_s = rem0;
            cnt_gt = 0;
            cnt_eq = 0;
        }
        __syncthreads();
        const int shifts[3] = {16, 8, 0};
        const uint32_t bmasks[3] = {0x0fu, 0xffu, 0xffu};
        const int nbins[3] = {16, 256, 256};
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int sh = shifts[p];
            const uint32_t bm = bmasks[p];
            const int nb = nbins[p];
            if (tid < nb) hist[tid] = 0u;
            __syncthreads();
            const uint32_t prefix = prefix_s, mask = mask_s;
            for (int i = tid; i < nc; i += blockDim.x) {
                const uint32_t u = cu[i];
                if ((u & mask) == prefix) atomicAdd(&hist[(u >> sh) & bm], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                const int rem = remaining_s;
                int cum = 0;
                for (int d = nb - 1; d >= 0; --d) {
                    const int h = (int) hist[d];
                    if (cum + h >= rem) {
                        prefix_s = prefix | ((uint32_t) d << sh);
                        mask_s = mask | (bm << sh);
                        remaining_s = rem - cum;
                        break;
                    }
                    cum += h;
                }
            }
            __syncthreads();
        }
        const uint32_t thr = prefix_s;
        const int remaining = remaining_s;
        const int n_gt = rem0 - remaining;

        for (int i0 = 0; i0 < nc; i0 += blockDim.x) {
            const int idx = i0 + tid;
            const uint32_t u = idx < nc ? cu[idx] : 0u;
            const bool gt = idx < nc && u > thr;
            const bool eq = idx < nc && u == thr;
            const unsigned bg = __ballot_sync(0xffffffffu, gt);
            const unsigned be = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) { wgt[wid] = __popc(bg); weq[wid] = __popc(be); }
            __syncthreads();
            if (wid == 0) {
                const int g0 = lane < nw ? wgt[lane] : 0, e0 = lane < nw ? weq[lane] : 0;
                int gs = g0, es = e0;
                for (int oo = 1; oo < 32; oo <<= 1) {
                    const int a = __shfl_up_sync(0xffffffffu, gs, oo), b = __shfl_up_sync(0xffffffffu, es, oo);
                    if (lane >= oo) { gs += a; es += b; }
                }
                if (lane < nw) { wgt[lane] = cnt_gt + gs - g0; weq[lane] = cnt_eq + es - e0; }
                __syncwarp();
                if (lane == 31) { cnt_gt += gs; cnt_eq += es; }
            }
            __syncthreads();
            if (gt) {
                const int ii = ci[idx];
                o[out_off + wgt[wid] + __popc(bg & below)] = cd != nullptr ? cd[ii / blk] * blk + ii % blk : ii;
            }
            __syncthreads();
        }
        if (remaining > 0) {
            if (cnt_eq <= remaining) {
                if (tid == 0) cnt_eq = 0;
                __syncthreads();
                for (int i0 = 0; i0 < nc; i0 += blockDim.x) {
                    const int idx = i0 + tid;
                    const bool eq = idx < nc && cu[idx] == thr;
                    const unsigned be = __ballot_sync(0xffffffffu, eq);
                    if (lane == 0) weq[wid] = __popc(be);
                    __syncthreads();
                    if (wid == 0) {
                        const int e0 = lane < nw ? weq[lane] : 0;
                        int es = e0;
                        for (int oo = 1; oo < 32; oo <<= 1) {
                            const int b = __shfl_up_sync(0xffffffffu, es, oo);
                            if (lane >= oo) es += b;
                        }
                        if (lane < nw) weq[lane] = cnt_eq + es - e0;
                        __syncwarp();
                        if (lane == 31) cnt_eq += es;
                    }
                    __syncthreads();
                    if (eq) {
                        const int ii = ci[idx];
                        o[out_off + n_gt + weq[wid] + __popc(be & below)] = cd != nullptr ? cd[ii / blk] * blk + ii % blk : ii;
                    }
                    __syncthreads();
                }
            } else {
                if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = remaining; cnt_eq = 0; }
                __syncthreads();
#pragma unroll
                for (int sh = 24; sh >= 0; sh -= 8) {
                    if (tid < 256) hist[tid] = 0u;
                    __syncthreads();
                    const uint32_t prefix = prefix_s, mask = mask_s;
                    for (int i = tid; i < nc; i += blockDim.x) {
                        if (cu[i] == thr) {
                            const uint32_t id = (uint32_t) ci[i];
                            if ((id & mask) == prefix) atomicAdd(&hist[(id >> sh) & 0xffu], 1u);
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        const int rem = remaining_s;
                        int cum = 0;
                        for (int d = 0; d < 256; ++d) {
                            const int h = (int) hist[d];
                            if (cum + h >= rem) {
                                prefix_s = prefix | ((uint32_t) d << sh);
                                mask_s = mask | (0xffu << sh);
                                remaining_s = rem - cum;
                                break;
                            }
                            cum += h;
                        }
                    }
                    __syncthreads();
                }
                const uint32_t id_thr = prefix_s;
                for (int i0 = 0; i0 < nc; i0 += blockDim.x) {
                    const int idx = i0 + tid;
                    const bool keep = idx < nc && cu[idx] == thr && (uint32_t) ci[idx] <= id_thr;
                    const unsigned be = __ballot_sync(0xffffffffu, keep);
                    if (lane == 0) weq[wid] = __popc(be);
                    __syncthreads();
                    if (wid == 0) {
                        const int e0 = lane < nw ? weq[lane] : 0;
                        int es = e0;
                        for (int oo = 1; oo < 32; oo <<= 1) {
                            const int b = __shfl_up_sync(0xffffffffu, es, oo);
                            if (lane >= oo) es += b;
                        }
                        if (lane < nw) weq[lane] = cnt_eq + es - e0;
                        __syncwarp();
                        if (lane == 31) cnt_eq += es;
                    }
                    __syncthreads();
                    if (keep) {
                        const int ii = ci[idx];
                        o[out_off + n_gt + weq[wid] + __popc(be & below)] = cd != nullptr ? cd[ii / blk] * blk + ii % blk : ii;
                    }
                    __syncthreads();
                }
            }
        }
        return;
    }

    // Exact fallback (when > kCandCap elements fall in the exact same 12-bit float bucket)
    const float* row = vals + (long long) t * stride;
    if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = k; cnt_gt = 0; cnt_eq = 0; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();
        const uint32_t prefix = prefix_s, mask = mask_s;
        for (int i = tid; i < n; i += blockDim.x) {
            const uint32_t u = ord_key(row[i]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            const int rem = remaining_s;
            int cum = 0;
            for (int d = 255; d >= 0; --d) {
                const int h = (int) hist[d];
                if (cum + h >= rem) {
                    prefix_s = prefix | ((uint32_t) d << shift);
                    mask_s = mask | (0xffu << shift);
                    remaining_s = rem - cum;
                    break;
                }
                cum += h;
            }
        }
        __syncthreads();
    }
    const uint32_t thr = prefix_s;
    const int remaining = remaining_s;
    const int n_gt = k - remaining;
    for (int i0 = 0; i0 < n; i0 += blockDim.x) {
        const int idx = i0 + tid;
        const uint32_t u = idx < n ? ord_key(ld_cs_f32(row + idx)) : 0u;
        const bool gt = idx < n && u > thr, eq = idx < n && u == thr;
        const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) { wgt[wid] = __popc(bg); weq[wid] = __popc(be); }
        __syncthreads();
        if (wid == 0) {
            const int g0 = lane < nw ? wgt[lane] : 0, e0 = lane < nw ? weq[lane] : 0;
            int gs = g0, es = e0;
            for (int oo = 1; oo < 32; oo <<= 1) {
                const int a = __shfl_up_sync(0xffffffffu, gs, oo), b = __shfl_up_sync(0xffffffffu, es, oo);
                if (lane >= oo) { gs += a; es += b; }
            }
            if (lane < nw) { wgt[lane] = cnt_gt + gs - g0; weq[lane] = cnt_eq + es - e0; }
            __syncwarp();
            if (lane == 31) { cnt_gt += gs; cnt_eq += es; }
        }
        __syncthreads();
        int slot = -1;
        if (gt) slot = wgt[wid] + __popc(bg & below);
        else if (eq) {
            const int e = weq[wid] + __popc(be & below);
            if (e < remaining) slot = n_gt + e;
        }
        if (slot >= 0) o[slot] = cd != nullptr ? cd[idx / blk] * blk + idx % blk : idx;
        __syncthreads();
    }
}

static int rows_nmax(const Rows& r, int T) {
    if (T <= 0) return 0;
    if (r.gen == 0) {
        int mx = 0;
        for (int t = 0; t < T; ++t) if (r.n[t] > mx) mx = r.n[t];
        return mx;
    }
    const int nn = (int) ((r.p0 + T) / std::max(1, r.R));
    const int cb = std::min(r.ccap, (nn + std::max(1, r.blk) - 1) / std::max(1, r.blk));
    switch (r.gen) {
    case 1:
    case 2: return nn;
    case 3: return cb * r.blk;
    default: return (nn + std::max(1, r.blk) - 1) / std::max(1, r.blk);
    }
}

static bool launch_strip(const Scratch& sc, const float* vals, long long stride, int T, const Rows& r,
                         const int* cand, int cand_stride, int blk, int* out, int out_stride, int n_max, cudaStream_t s) {
    const int n_ctas = std::min(160, std::max(1, (n_max + 4095) / 4096));
    strata_ds4_launch(hist12_kernel, dim3((unsigned) n_ctas, (unsigned) T), 256, 0, s, vals, stride, r, n_ctas, sc.hist);
    strata_ds4_launch(pivot12_kernel, (unsigned) T, 1024, 0, s, sc.hist, r, sc.meta);
    strata_ds4_launch(collect12_kernel, dim3((unsigned) n_ctas, (unsigned) T), 256, 0, s, vals, stride, r, cand,
                      cand_stride, blk, n_ctas, sc.meta, sc.cand_u, sc.cand_i, out, out_stride);
    strata_ds4_launch(finish12_kernel, (unsigned) T, 1024, 0, s, vals, stride, r, cand, cand_stride, blk, sc.meta,
                      sc.cand_u, sc.cand_i, out, out_stride);
    return true;
}

#if !defined(STRATA_USE_HIP)
// ---------------------------------------------------------------- Wave S15B zero-spill exact Top-K v2 (DS4_TOPK_V2)
// Distribution-invariant 2-kernel warp/sub-warp-coalesced bucket-max multi-CTA Top-K (0 B extra VRAM, reusing
// topkpar::Scratch; 0 atomicMax; 0 per-call memset; CUDA-Graph idempotent) + zero-spill 1-CTA parallel-radix Top-K
// supporting k <= 2048 (including cand_blocks k=2048). Exact lowest-index tie-break across all paths.
constexpr int kBmaxGtCap = 7168;  // disjoint [0..7167] region in cand_u/cand_i for u > lb
constexpr int kBmaxEqCap = 1024;  // disjoint [7168..8191] region in cand_u/cand_i for u == lb
static_assert(kBmaxGtCap + kBmaxEqCap == kCandCap, "bmax cand split");

struct BmaxMeta {
    uint32_t lb;
    unsigned gt_cnt;
    unsigned eq_cnt;
    unsigned done1;
    unsigned done2;
};
static_assert(sizeof(BmaxMeta) <= sizeof(Meta), "BmaxMeta fits inside topkpar::Meta");

static bool v2_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_TOPK_V2");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

static void rows_nkmax(const Rows& r, int T, int& n_max, int& k_max) {
    n_max = 0;
    k_max = 0;
    if (T <= 0) return;
    if (r.gen == 0) {
        for (int t = 0; t < T; ++t) {
            if (r.n[t] > n_max) n_max = r.n[t];
            if (r.k[t] > k_max) k_max = r.k[t];
        }
        return;
    }
    const int nn = (int) ((r.p0 + T) / std::max(1, r.R));
    const int cb = std::min(r.ccap, (nn + std::max(1, r.blk) - 1) / std::max(1, r.blk));
    switch (r.gen) {
    case 1:
        n_max = nn;
        k_max = std::min(r.kcap, nn);
        break;
    case 2:
        n_max = nn;
        k_max = cb;
        break;
    case 3:
        n_max = cb * r.blk;
        k_max = std::min(r.kcap, nn);
        break;
    default:
        n_max = (nn + std::max(1, r.blk) - 1) / std::max(1, r.blk);
        k_max = r.kcap;
        break;
    }
}

template <int NTHREADS, int NB, bool DESC>
__device__ __forceinline__ void parallel_radix_pick(
    unsigned* __restrict__ hist, unsigned* __restrict__ wsum,
    uint32_t& prefix_s, uint32_t& mask_s, int& remaining_s,
    uint32_t prefix, uint32_t mask, int shift, uint32_t bmask,
    int tid, int lane, int wid) {
    constexpr int kWarps = NTHREADS >> 5;
    constexpr int kPerT = NB / NTHREADS;
    const unsigned rem = (unsigned) remaining_s;
    unsigned v[kPerT];
    unsigned local_sum = 0u;
#pragma unroll
    for (int j = 0; j < kPerT; ++j) {
        const int rev = tid * kPerT + j;
        const int bin = DESC ? ((NB - 1) - rev) : rev;
        const unsigned c = hist[bin];
        hist[bin] = 0u;
        v[j] = c;
        local_sum += c;
    }
    unsigned ws = local_sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned a = __shfl_up_sync(0xffffffffu, ws, o);
        if (lane >= o) ws += a;
    }
    if (lane == 31) wsum[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        unsigned gs = (lane < kWarps) ? wsum[lane] : 0u;
#pragma unroll
        for (int o = 1; o < kWarps; o <<= 1) {
            const unsigned a = __shfl_up_sync(0xffffffffu, gs, o);
            if (lane >= o) gs += a;
        }
        if (lane < kWarps) wsum[lane] = gs;
    }
    __syncthreads();
    const unsigned base = (wid > 0 ? wsum[wid - 1] : 0u) + (ws - local_sum);
    unsigned run = base;
#pragma unroll
    for (int j = 0; j < kPerT; ++j) {
        const unsigned prev = run;
        run += v[j];
        if (prev < rem && run >= rem) {
            const int rev = tid * kPerT + j;
            const int bin = DESC ? ((NB - 1) - rev) : rev;
            prefix_s = prefix | ((uint32_t) bin << shift);
            mask_s = mask | (bmask << shift);
            remaining_s = (int) (rem - prev);
        }
    }
    __syncthreads();
}

template <int LG, int M>
__global__ void __launch_bounds__(256, 4) bmax_warp_s1_kernel(
    const float* __restrict__ vals, long long stride, Rows r,
    int p_grid, unsigned* __restrict__ g_bmax_all, Meta* __restrict__ meta_raw) {
    __shared__ unsigned hist[2048];
    __shared__ unsigned wsum[8];
    __shared__ uint32_t prefix_s, mask_s;
    __shared__ int remaining_s, is_last;

    const int cta = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    int n, k;
    rows_at(r, t, n, k);
    constexpr int kMinN = M * LG * 4;
    if (n < kMinN || k <= 0 || k >= n || k >= M) return;

    const float* row = vals + (long long) t * stride;
    unsigned* g_bmax = g_bmax_all + (size_t) t * kBins;
    BmaxMeta& mt = *reinterpret_cast<BmaxMeta*>(meta_raw + t);

    const int g_in_cta = tid / LG;
    const int glane = tid & (LG - 1);
    const int grps_per_cta = 256 / LG;
    const int total_grps = p_grid * grps_per_cta;
    const int gid = cta * grps_per_cta + g_in_cta;

    const bool aligned = (((uintptr_t) row & 15u) == 0u);
    const int n4 = n >> 2;
    const float4* v4 = (const float4*) row;

    for (int b = gid; b < M; b += total_grps) {
        uint32_t my_max = 0u;
        if (aligned) {
            for (int q = b * LG + glane; q < n4; q += M * LG) {
                const float4 f = v4[q];
                my_max = max(my_max, max(max(ord_key(f.x), ord_key(f.y)), max(ord_key(f.z), ord_key(f.w))));
            }
            if (b == 0) {
                for (int j = (n4 << 2) + glane; j < n; j += LG) my_max = max(my_max, ord_key(row[j]));
            }
        } else {
            for (int j = b * (LG * 4) + glane; j < n; j += M * (LG * 4)) {
                my_max = max(my_max, ord_key(row[j]));
                if (j + LG < n) my_max = max(my_max, ord_key(row[j + LG]));
                if (j + 2 * LG < n) my_max = max(my_max, ord_key(row[j + 2 * LG]));
                if (j + 3 * LG < n) my_max = max(my_max, ord_key(row[j + 3 * LG]));
            }
        }
#pragma unroll
        for (int o = LG >> 1; o > 0; o >>= 1) {
            my_max = max(my_max, __shfl_xor_sync(0xffffffffu, my_max, o, LG));
        }
        if (glane == 0) g_bmax[b] = my_max;
    }

    __syncthreads();
    __threadfence();

    if (tid == 0) {
        const unsigned prev = atomicAdd(&mt.done1, 1u);
        is_last = (prev == (unsigned) (p_grid - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;

    for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
    if (tid == 0) {
        prefix_s = 0u;
        mask_s = 0u;
        remaining_s = k;
        mt.done1 = 0u;
        mt.gt_cnt = 0u;
        mt.eq_cnt = 0u;
        mt.done2 = 0u;
    }
    __syncthreads();

    constexpr int kPerT = M / 256;
    uint32_t bv[kPerT];
#pragma unroll
    for (int j = 0; j < kPerT; ++j) {
        const uint32_t u = g_bmax[j * 256 + tid];
        bv[j] = u;
        atomicAdd(&hist[u >> 21], 1u);
    }
    __syncthreads();
    parallel_radix_pick<256, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, 0u, 0u, 21, 0x7ffu, tid, lane, wid);
    {
        const uint32_t pfx = prefix_s, msk = mask_s;
#pragma unroll
        for (int j = 0; j < kPerT; ++j)
            if ((bv[j] & msk) == pfx) atomicAdd(&hist[(bv[j] >> 10) & 0x7ffu], 1u);
        __syncthreads();
        parallel_radix_pick<256, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 10, 0x7ffu, tid, lane, wid);
    }
    {
        const uint32_t pfx = prefix_s, msk = mask_s;
#pragma unroll
        for (int j = 0; j < kPerT; ++j)
            if ((bv[j] & msk) == pfx) atomicAdd(&hist[bv[j] & 0x3ffu], 1u);
        __syncthreads();
        parallel_radix_pick<256, 1024, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 0, 0x3ffu, tid, lane, wid);
    }
    if (tid == 0) mt.lb = prefix_s;
}

// Warp-register + SMEM ascending bitonic sort of Top-K selected indices (k <= 2048), reusing dead hist[2048] (0 B extra SMEM).
// All strides <= 16 run purely in warp registers via __shfl_xor_sync (0 barriers, 0 SMEM); only cross-warp strides >= 32 hit SMEM.
__device__ __forceinline__ int warp_bitonic_merge32(int v, int lane, bool asc) {
#pragma unroll
    for (int st = 16; st >= 1; st >>= 1) {
        const int other = __shfl_xor_sync(0xffffffffu, v, st);
        const bool want_max = (((lane & st) != 0) == asc);
        v = want_max ? max(v, other) : min(v, other);
    }
    return v;
}

__device__ __forceinline__ int warp_bitonic_sort32(int v, int lane, bool final_asc) {
#pragma unroll
    for (int sz = 2; sz <= 16; sz <<= 1) {
        const bool sub_asc = ((lane & sz) == 0);
#pragma unroll
        for (int st = sz >> 1; st >= 1; st >>= 1) {
            const int other = __shfl_xor_sync(0xffffffffu, v, st);
            const bool want_max = (((lane & st) != 0) == sub_asc);
            v = want_max ? max(v, other) : min(v, other);
        }
    }
    return warp_bitonic_merge32(v, lane, final_asc);
}

template <int NT>
__device__ __forceinline__ void sort_topk_smem(int* o, int k, unsigned* hist_u32, int tid) {
    if (k <= 1 || k > 2048) return;
    int np = 32;
    while (np < k) np <<= 1;
    int* sbuf = reinterpret_cast<int*>(hist_u32);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int kWarps = NT >> 5;

    __syncthreads();
    for (int base = wid * 32; base < np; base += kWarps * 32) {
        const int idx = base + lane;
        int v = (idx < k) ? o[idx] : INT_MAX;
        v = warp_bitonic_sort32(v, lane, (np == 32) ? true : ((base & 32) == 0));
        if (np == 32) {
            if (idx < k) o[idx] = v;
        } else {
            sbuf[idx] = v;
        }
    }
    if (np == 32) return;
    __syncthreads();

    for (int size = 64; size <= np; size <<= 1) {
        for (int stride = size >> 1; stride >= 32; stride >>= 1) {
            const int smask = stride - 1;
            for (int idx = tid; idx < (np >> 1); idx += NT) {
                const int pos = ((idx & ~smask) << 1) | (idx & smask);
                const int partner = pos + stride;
                const bool asc = ((pos & size) == 0);
                const int a = sbuf[pos], b = sbuf[partner];
                if ((a > b) == asc) { sbuf[pos] = b; sbuf[partner] = a; }
            }
            __syncthreads();
        }
        for (int base = wid * 32; base < np; base += kWarps * 32) {
            const int idx = base + lane;
            const bool asc = ((base & size) == 0);
            const int v = warp_bitonic_merge32(sbuf[idx], lane, asc);
            if (size == np) {
                if (idx < k) o[idx] = v;
            } else {
                sbuf[idx] = v;
            }
        }
        if (size < np) __syncthreads();
    }
}

template <int LG, int M>
__global__ void __launch_bounds__(256, 4) bmax_warp_s2_kernel(
    const float* __restrict__ vals, long long stride, Rows r,
    const int* __restrict__ cand, int cand_stride, int blk,
    int p_grid, const unsigned* __restrict__ g_bmax_all, Meta* __restrict__ meta_raw,
    uint32_t* __restrict__ cand_u_all, int* __restrict__ cand_i_all,
    int* __restrict__ out, int out_stride, int sort_out) {
    __shared__ unsigned hist[2048];
    __shared__ unsigned wsum[8];
    __shared__ uint32_t prefix_s, mask_s;
    __shared__ int remaining_s, is_last;
    __shared__ unsigned cnt_gt, cnt_eq;

    const int cta = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const unsigned below = (1u << lane) - 1u;

    int n, k;
    rows_at(r, t, n, k);
    if (n <= 0 || k <= 0) return;

    const float* row = vals + (long long) t * stride;
    int* o = out + (size_t) t * out_stride;
    const int* cd = cand != nullptr ? cand + (size_t) t * cand_stride : nullptr;

    if (k >= n) {
        if (cta == 0) {
            for (int i = tid; i < n; i += 256) o[i] = cd != nullptr ? cd[i / blk] * blk + i % blk : i;
            if (sort_out && cd != nullptr) sort_topk_smem<256>(o, n, hist, tid);
        }
        return;
    }

    constexpr int kMinN = M * LG * 4;
    if (n < kMinN || k >= M) {
        if (cta != 0) return;
        for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
        if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = k; cnt_gt = 0u; cnt_eq = 0u; }
        __syncthreads();
        const bool al = (((uintptr_t) row & 15u) == 0u);
        const int n4 = n >> 2;
        const float4* v4 = (const float4*) row;
        auto hpass = [&](int sh, uint32_t bm) {
            const uint32_t pfx = prefix_s, msk = mask_s;
            if (al) {
                for (int q = tid; q < n4; q += 256) {
                    const float4 f = v4[q];
                    const uint32_t u0 = ord_key(f.x), u1 = ord_key(f.y), u2 = ord_key(f.z), u3 = ord_key(f.w);
                    if ((u0 & msk) == pfx) atomicAdd(&hist[(u0 >> sh) & bm], 1u);
                    if ((u1 & msk) == pfx) atomicAdd(&hist[(u1 >> sh) & bm], 1u);
                    if ((u2 & msk) == pfx) atomicAdd(&hist[(u2 >> sh) & bm], 1u);
                    if ((u3 & msk) == pfx) atomicAdd(&hist[(u3 >> sh) & bm], 1u);
                }
                for (int i = (n4 << 2) + tid; i < n; i += 256) {
                    const uint32_t u = ord_key(row[i]);
                    if ((u & msk) == pfx) atomicAdd(&hist[(u >> sh) & bm], 1u);
                }
            } else {
                for (int i = tid; i < n; i += 256) {
                    const uint32_t u = ord_key(row[i]);
                    if ((u & msk) == pfx) atomicAdd(&hist[(u >> sh) & bm], 1u);
                }
            }
            __syncthreads();
        };
        hpass(21, 0x7ffu);
        parallel_radix_pick<256, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, 0u, 0u, 21, 0x7ffu, tid, lane, wid);
        {
            const uint32_t pfx = prefix_s, msk = mask_s;
            hpass(10, 0x7ffu);
            parallel_radix_pick<256, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 10, 0x7ffu, tid, lane, wid);
        }
        {
            const uint32_t pfx = prefix_s, msk = mask_s;
            hpass(0, 0x3ffu);
            parallel_radix_pick<256, 1024, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 0, 0x3ffu, tid, lane, wid);
        }
        const uint32_t thr = prefix_s;
        const int rem = remaining_s, n_gt = k - rem;
        __shared__ int wgt[8], weq[8];
        for (int i0 = 0; i0 < n; i0 += 256) {
            if ((int) cnt_gt >= n_gt && (int) cnt_eq >= rem) break;
            const int idx = i0 + tid;
            const uint32_t u = idx < n ? ord_key(row[idx]) : 0u;
            const bool gt = idx < n && u > thr, eq = idx < n && u == thr && ((int) cnt_eq < rem);
            const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) { wgt[wid] = __popc(bg); weq[wid] = __popc(be); }
            __syncthreads();
            if (wid == 0) {
                const int g0 = lane < 8 ? wgt[lane] : 0, e0 = lane < 8 ? weq[lane] : 0;
                int gs = g0, es = e0;
#pragma unroll
                for (int oo = 1; oo < 8; oo <<= 1) {
                    const int a = __shfl_up_sync(0xffffffffu, gs, oo), b2 = __shfl_up_sync(0xffffffffu, es, oo);
                    if (lane >= oo) { gs += a; es += b2; }
                }
                if (lane < 8) { wgt[lane] = (int) cnt_gt + gs - g0; weq[lane] = (int) cnt_eq + es - e0; }
                __syncwarp();
                if (lane == 7) { cnt_gt += (unsigned) gs; cnt_eq += (unsigned) es; }
            }
            __syncthreads();
            int slot = -1;
            if (gt) slot = wgt[wid] + __popc(bg & below);
            else if (eq) { const int e = weq[wid] + __popc(be & below); if (e < rem) slot = n_gt + e; }
            if (slot >= 0) o[slot] = cd != nullptr ? cd[idx / blk] * blk + idx % blk : idx;
            __syncthreads();
        }
        if (sort_out) sort_topk_smem<256>(o, k, hist, tid);
        return;
    }

    const unsigned* g_bmax = g_bmax_all + (size_t) t * kBins;
    BmaxMeta& mt = *reinterpret_cast<BmaxMeta*>(meta_raw + t);
    uint32_t* cu = cand_u_all + (size_t) t * kCandCap;
    int* ci = cand_i_all + (size_t) t * kCandCap;

    const uint32_t lb = mt.lb;
    const int g_in_cta = tid / LG;
    const int glane = tid & (LG - 1);
    const int grps_per_cta = 256 / LG;
    const int total_grps = p_grid * grps_per_cta;
    const int gid = cta * grps_per_cta + g_in_cta;

    const bool aligned = (((uintptr_t) row & 15u) == 0u);
    const int n4 = n >> 2;
    const float4* v4 = (const float4*) row;

    auto emit_one = [&](uint32_t u, int idx) {
        if (u > lb) {
            const unsigned pos = atomicAdd(&mt.gt_cnt, 1u);
            if (pos < (unsigned) kBmaxGtCap) { cu[pos] = u; ci[pos] = idx; }
        } else if (u == lb) {
            const unsigned ep = atomicAdd(&mt.eq_cnt, 1u);
            if (ep < (unsigned) kBmaxEqCap) {
                const unsigned pos = (unsigned) kBmaxGtCap + ep;
                cu[pos] = u; ci[pos] = idx;
            }
        }
    };

    for (int b = gid; b < M; b += total_grps) {
        if (g_bmax[b] < lb) continue;
        if (aligned) {
            for (int q = b * LG + glane; q < n4; q += M * LG) {
                const float4 f = v4[q];
                const uint32_t u0 = ord_key(f.x), u1 = ord_key(f.y);
                const uint32_t u2 = ord_key(f.z), u3 = ord_key(f.w);
                if (max(max(u0, u1), max(u2, u3)) >= lb) {
                    const int base = q << 2;
                    if (u0 >= lb) emit_one(u0, base + 0);
                    if (u1 >= lb) emit_one(u1, base + 1);
                    if (u2 >= lb) emit_one(u2, base + 2);
                    if (u3 >= lb) emit_one(u3, base + 3);
                }
            }
            if (b == 0) {
                for (int j = (n4 << 2) + glane; j < n; j += LG) {
                    const uint32_t u = ord_key(row[j]);
                    if (u >= lb) emit_one(u, j);
                }
            }
        } else {
            for (int j = b * (LG * 4) + glane; j < n; j += M * (LG * 4)) {
                uint32_t u = ord_key(row[j]);
                if (u >= lb) emit_one(u, j);
                if (j + LG < n) { u = ord_key(row[j + LG]); if (u >= lb) emit_one(u, j + LG); }
                if (j + 2 * LG < n) { u = ord_key(row[j + 2 * LG]); if (u >= lb) emit_one(u, j + 2 * LG); }
                if (j + 3 * LG < n) { u = ord_key(row[j + 3 * LG]); if (u >= lb) emit_one(u, j + 3 * LG); }
            }
        }
    }

    __syncthreads();
    __threadfence();
    if (tid == 0) {
        const unsigned prev = atomicAdd(&mt.done2, 1u);
        is_last = (prev == (unsigned) (p_grid - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;

    const unsigned gt_tot = mt.gt_cnt;
    const unsigned eq_tot = mt.eq_cnt;
    if (tid == 0) mt.done2 = 0u;

    do {
    if ((int) gt_tot < k) {
        for (int i = tid; i < (int) gt_tot; i += 256) {
            const int ii = ci[i];
            o[i] = cd != nullptr ? cd[ii / blk] * blk + ii % blk : ii;
        }
        const int rem = k - (int) gt_tot;
        if ((int) eq_tot <= rem && (int) eq_tot <= kBmaxEqCap) {
            for (int i = tid; i < (int) eq_tot; i += 256) {
                const int ii = ci[kBmaxGtCap + i];
                o[(int) gt_tot + i] = cd != nullptr ? cd[ii / blk] * blk + ii % blk : ii;
            }
            break;
        }
        if ((int) eq_tot <= kBmaxEqCap) {
            for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
            if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = rem; cnt_eq = 0u; }
            __syncthreads();
            for (int i = tid; i < (int) eq_tot; i += 256) {
                const uint32_t id = (uint32_t) strata::ds4::mla_s20::topk_global_idx(ci[kBmaxGtCap + i], cd, blk);
                atomicAdd(&hist[id >> 21], 1u);
            }
            __syncthreads();
            parallel_radix_pick<256, 2048, false>(hist, wsum, prefix_s, mask_s, remaining_s, 0u, 0u, 21, 0x7ffu, tid, lane, wid);
            {
                const uint32_t pfx = prefix_s, msk = mask_s;
                for (int i = tid; i < (int) eq_tot; i += 256) {
                    const uint32_t id = (uint32_t) strata::ds4::mla_s20::topk_global_idx(ci[kBmaxGtCap + i], cd, blk);
                    if ((id & msk) == pfx) atomicAdd(&hist[(id >> 10) & 0x7ffu], 1u);
                }
                __syncthreads();
                parallel_radix_pick<256, 2048, false>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 10, 0x7ffu, tid, lane, wid);
            }
            {
                const uint32_t pfx = prefix_s, msk = mask_s;
                for (int i = tid; i < (int) eq_tot; i += 256) {
                    const uint32_t id = (uint32_t) strata::ds4::mla_s20::topk_global_idx(ci[kBmaxGtCap + i], cd, blk);
                    if ((id & msk) == pfx) atomicAdd(&hist[id & 0x3ffu], 1u);
                }
                __syncthreads();
                parallel_radix_pick<256, 1024, false>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 0, 0x3ffu, tid, lane, wid);
            }
            const uint32_t id_thr = prefix_s;
            for (int i0 = 0; i0 < (int) eq_tot; i0 += 256) {
                const int idx = i0 + tid;
                const int gi = idx < (int) eq_tot ? strata::ds4::mla_s20::topk_global_idx(ci[kBmaxGtCap + idx], cd, blk) : 0;
                const bool keep = idx < (int) eq_tot && (uint32_t) gi <= id_thr;
                const unsigned be = __ballot_sync(0xffffffffu, keep);
                unsigned wbase = 0u;
                if (lane == 0) { const int ce = __popc(be); if (ce > 0) wbase = atomicAdd(&cnt_eq, (unsigned) ce); }
                wbase = __shfl_sync(0xffffffffu, wbase, 0);
                if (keep) {
                    const unsigned slot = gt_tot + wbase + (unsigned) __popc(be & below);
                    o[slot] = gi;
                }
            }
            break;
        }
        if (tid == 0) cnt_eq = 0u;
        __syncthreads();
        __shared__ int weq[8];
        for (int i0 = 0; i0 < n; i0 += 256) {
            if ((int) cnt_eq >= rem) break;
            const int idx = i0 + tid;
            const bool eq = idx < n && ord_key(row[idx]) == lb;
            const unsigned be = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) weq[wid] = __popc(be);
            __syncthreads();
            if (wid == 0) {
                const int e0 = lane < 8 ? weq[lane] : 0;
                int es = e0;
#pragma unroll
                for (int oo = 1; oo < 8; oo <<= 1) {
                    const int b2 = __shfl_up_sync(0xffffffffu, es, oo);
                    if (lane >= oo) es += b2;
                }
                if (lane < 8) weq[lane] = (int) cnt_eq + es - e0;
                __syncwarp();
                if (lane == 7) cnt_eq += (unsigned) es;
            }
            __syncthreads();
            if (eq) {
                const int e = weq[wid] + __popc(be & below);
                if (e < rem) o[(int) gt_tot + e] = cd != nullptr ? cd[idx / blk] * blk + idx % blk : idx;
            }
            __syncthreads();
        }
        break;
    }

    if (gt_tot <= (unsigned) kBmaxGtCap) {
        const int nc = (int) gt_tot;
        if (nc == k) {
            for (int i = tid; i < k; i += 256) {
                const int ii = ci[i];
                o[i] = cd != nullptr ? cd[ii / blk] * blk + ii % blk : ii;
            }
            break;
        }
        for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
        if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = k; cnt_gt = 0u; cnt_eq = 0u; }
        __syncthreads();
        for (int i = tid; i < nc; i += 256) atomicAdd(&hist[cu[i] >> 21], 1u);
        __syncthreads();
        parallel_radix_pick<256, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, 0u, 0u, 21, 0x7ffu, tid, lane, wid);
        {
            const uint32_t pfx = prefix_s, msk = mask_s;
            for (int i = tid; i < nc; i += 256) {
                const uint32_t u = cu[i];
                if ((u & msk) == pfx) atomicAdd(&hist[(u >> 10) & 0x7ffu], 1u);
            }
            __syncthreads();
            parallel_radix_pick<256, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 10, 0x7ffu, tid, lane, wid);
        }
        {
            const uint32_t pfx = prefix_s, msk = mask_s;
            for (int i = tid; i < nc; i += 256) {
                const uint32_t u = cu[i];
                if ((u & msk) == pfx) atomicAdd(&hist[u & 0x3ffu], 1u);
            }
            __syncthreads();
            parallel_radix_pick<256, 1024, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 0, 0x3ffu, tid, lane, wid);
        }
        const uint32_t thr = prefix_s;
        const int rem = remaining_s, n_gt = k - rem;
        for (int i0 = 0; i0 < nc; i0 += 256) {
            const int idx = i0 + tid;
            const uint32_t u = idx < nc ? cu[idx] : 0u;
            const bool gt = idx < nc && u > thr, eq = idx < nc && u == thr;
            const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
            unsigned wbase = 0u;
            if (lane == 0) {
                const int cg = __popc(bg), ce = __popc(be);
                if (cg > 0) wbase = atomicAdd(&cnt_gt, (unsigned) cg);
                if (ce > 0) atomicAdd(&cnt_eq, (unsigned) ce);
            }
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (gt) {
                const unsigned slot = wbase + (unsigned) __popc(bg & below);
                const int ii = ci[idx];
                o[slot] = cd != nullptr ? cd[ii / blk] * blk + ii % blk : ii;
            }
        }
        __syncthreads();
        if (rem > 0) {
            if ((int) cnt_eq <= rem) {
                if (tid == 0) cnt_eq = 0u;
                __syncthreads();
                for (int i0 = 0; i0 < nc; i0 += 256) {
                    const int idx = i0 + tid;
                    const bool eq = idx < nc && cu[idx] == thr;
                    const unsigned be = __ballot_sync(0xffffffffu, eq);
                    unsigned wbase = 0u;
                    if (lane == 0) { const int ce = __popc(be); if (ce > 0) wbase = atomicAdd(&cnt_eq, (unsigned) ce); }
                    wbase = __shfl_sync(0xffffffffu, wbase, 0);
                    if (eq) {
                        const unsigned slot = (unsigned) n_gt + wbase + (unsigned) __popc(be & below);
                        const int ii = ci[idx];
                        o[slot] = cd != nullptr ? cd[ii / blk] * blk + ii % blk : ii;
                    }
                }
            } else {
                if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = rem; cnt_eq = 0u; }
                __syncthreads();
                for (int i = tid; i < nc; i += 256) {
                    if (cu[i] == thr) {
                        const uint32_t id = (uint32_t) strata::ds4::mla_s20::topk_global_idx(ci[i], cd, blk);
                        atomicAdd(&hist[id >> 21], 1u);
                    }
                }
                __syncthreads();
                parallel_radix_pick<256, 2048, false>(hist, wsum, prefix_s, mask_s, remaining_s, 0u, 0u, 21, 0x7ffu, tid, lane, wid);
                {
                    const uint32_t pfx = prefix_s, msk = mask_s;
                    for (int i = tid; i < nc; i += 256) {
                        if (cu[i] == thr) {
                            const uint32_t id = (uint32_t) strata::ds4::mla_s20::topk_global_idx(ci[i], cd, blk);
                            if ((id & msk) == pfx) atomicAdd(&hist[(id >> 10) & 0x7ffu], 1u);
                        }
                    }
                    __syncthreads();
                    parallel_radix_pick<256, 2048, false>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 10, 0x7ffu, tid, lane, wid);
                }
                {
                    const uint32_t pfx = prefix_s, msk = mask_s;
                    for (int i = tid; i < nc; i += 256) {
                        if (cu[i] == thr) {
                            const uint32_t id = (uint32_t) strata::ds4::mla_s20::topk_global_idx(ci[i], cd, blk);
                            if ((id & msk) == pfx) atomicAdd(&hist[id & 0x3ffu], 1u);
                        }
                    }
                    __syncthreads();
                    parallel_radix_pick<256, 1024, false>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 0, 0x3ffu, tid, lane, wid);
                }
                const uint32_t id_thr = prefix_s;
                for (int i0 = 0; i0 < nc; i0 += 256) {
                    const int idx = i0 + tid;
                    const bool is_eq = idx < nc && cu[idx] == thr;
                    const int gi = is_eq ? strata::ds4::mla_s20::topk_global_idx(ci[idx], cd, blk) : 0;
                    const bool keep = is_eq && (uint32_t) gi <= id_thr;
                    const unsigned be = __ballot_sync(0xffffffffu, keep);
                    unsigned wbase = 0u;
                    if (lane == 0) { const int ce = __popc(be); if (ce > 0) wbase = atomicAdd(&cnt_eq, (unsigned) ce); }
                    wbase = __shfl_sync(0xffffffffu, wbase, 0);
                    if (keep) {
                        const unsigned slot = (unsigned) n_gt + wbase + (unsigned) __popc(be & below);
                        o[slot] = gi;
                    }
                }
            }
        }
        break;
    }

    for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
    if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = k; cnt_gt = 0u; cnt_eq = 0u; }
    __syncthreads();
    auto hpass_gt = [&](int sh, uint32_t bm) {
        const uint32_t pfx = prefix_s, msk = mask_s;
        if (aligned) {
            for (int q = tid; q < n4; q += 256) {
                const float4 f = v4[q];
                const uint32_t u0 = ord_key(f.x), u1 = ord_key(f.y), u2 = ord_key(f.z), u3 = ord_key(f.w);
                if (u0 > lb && (u0 & msk) == pfx) atomicAdd(&hist[(u0 >> sh) & bm], 1u);
                if (u1 > lb && (u1 & msk) == pfx) atomicAdd(&hist[(u1 >> sh) & bm], 1u);
                if (u2 > lb && (u2 & msk) == pfx) atomicAdd(&hist[(u2 >> sh) & bm], 1u);
                if (u3 > lb && (u3 & msk) == pfx) atomicAdd(&hist[(u3 >> sh) & bm], 1u);
            }
            for (int i = (n4 << 2) + tid; i < n; i += 256) {
                const uint32_t u = ord_key(row[i]);
                if (u > lb && (u & msk) == pfx) atomicAdd(&hist[(u >> sh) & bm], 1u);
            }
        } else {
            for (int i = tid; i < n; i += 256) {
                const uint32_t u = ord_key(row[i]);
                if (u > lb && (u & msk) == pfx) atomicAdd(&hist[(u >> sh) & bm], 1u);
            }
        }
        __syncthreads();
    };
    hpass_gt(21, 0x7ffu);
    parallel_radix_pick<256, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, 0u, 0u, 21, 0x7ffu, tid, lane, wid);
    {
        const uint32_t pfx = prefix_s, msk = mask_s;
        hpass_gt(10, 0x7ffu);
        parallel_radix_pick<256, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 10, 0x7ffu, tid, lane, wid);
    }
    {
        const uint32_t pfx = prefix_s, msk = mask_s;
        hpass_gt(0, 0x3ffu);
        parallel_radix_pick<256, 1024, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 0, 0x3ffu, tid, lane, wid);
    }
    const uint32_t thr = prefix_s;
    const int rem = remaining_s, n_gt = k - rem;
    __shared__ int wgt[8], weq[8];
    for (int i0 = 0; i0 < n; i0 += 256) {
        if ((int) cnt_gt >= n_gt && (int) cnt_eq >= rem) break;
        const int idx = i0 + tid;
        const uint32_t u = idx < n ? ord_key(ld_cs_f32(row + idx)) : 0u;
        const bool gt = idx < n && u > thr, eq = idx < n && u == thr && ((int) cnt_eq < rem);
        const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) { wgt[wid] = __popc(bg); weq[wid] = __popc(be); }
        __syncthreads();
        if (wid == 0) {
            const int g0 = lane < 8 ? wgt[lane] : 0, e0 = lane < 8 ? weq[lane] : 0;
            int gs = g0, es = e0;
#pragma unroll
            for (int oo = 1; oo < 8; oo <<= 1) {
                const int a = __shfl_up_sync(0xffffffffu, gs, oo), b2 = __shfl_up_sync(0xffffffffu, es, oo);
                if (lane >= oo) { gs += a; es += b2; }
            }
            if (lane < 8) { wgt[lane] = (int) cnt_gt + gs - g0; weq[lane] = (int) cnt_eq + es - e0; }
            __syncwarp();
            if (lane == 7) { cnt_gt += (unsigned) gs; cnt_eq += (unsigned) es; }
        }
        __syncthreads();
        int slot = -1;
        if (gt) slot = wgt[wid] + __popc(bg & below);
        else if (eq) { const int e = weq[wid] + __popc(be & below); if (e < rem) slot = n_gt + e; }
        if (slot >= 0) o[slot] = cd != nullptr ? cd[idx / blk] * blk + idx % blk : idx;
        __syncthreads();
    }
    } while (0);
    if (sort_out) sort_topk_smem<256>(o, k, hist, tid);
}

template <bool K_LARGE>
__global__ void __launch_bounds__(512, 2) topk_single_v2_kernel(
    const float* __restrict__ vals, long long stride, Rows r,
    const int* __restrict__ cand, int cand_stride, int blk,
    int* __restrict__ out, int out_stride, int sort_out) {
    constexpr int kCap = K_LARGE ? 4096 : 2048;
    __shared__ uint32_t cand_u[kCap];
    __shared__ int cand_i[kCap];
    __shared__ unsigned hist[2048];
    __shared__ unsigned wsum[16];
    __shared__ uint32_t prefix_s, mask_s;
    __shared__ int remaining_s, sh_nc;
    __shared__ unsigned cnt_gt, cnt_eq;

    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const unsigned below = (1u << lane) - 1u;

    int n, k;
    rows_at(r, t, n, k);
    if (n <= 0 || k <= 0) return;

    const float* row = vals + (long long) t * stride;
    int* o = out + (size_t) t * out_stride;
    const int* cd = cand != nullptr ? cand + (size_t) t * cand_stride : nullptr;

    if (k >= n) {
        for (int i = tid; i < n; i += 512) o[i] = cd != nullptr ? cd[i / blk] * blk + i % blk : i;
        if (sort_out && cd != nullptr) sort_topk_smem<512>(o, n, hist, tid);
        return;
    }

    for (int i = tid; i < 2048; i += 512) hist[i] = 0u;
    if (tid == 0) sh_nc = 0;
    __syncthreads();

    const bool aligned = (((uintptr_t) row & 15u) == 0u);
    const int n4 = n >> 2;
    const float4* v4 = (const float4*) row;

    uint32_t lb = 0u;
    bool use_smem = false;

    if (n <= kCap) {
        if (aligned && n >= 4) {
            for (int q = tid; q < n4; q += 512) {
                const float4 f = ld_cs_f4(v4 + q);
                const int b = q << 2;
                cand_u[b + 0] = ord_key(f.x); cand_i[b + 0] = b + 0;
                cand_u[b + 1] = ord_key(f.y); cand_i[b + 1] = b + 1;
                cand_u[b + 2] = ord_key(f.z); cand_i[b + 2] = b + 2;
                cand_u[b + 3] = ord_key(f.w); cand_i[b + 3] = b + 3;
            }
            for (int i = (n4 << 2) + tid; i < n; i += 512) { cand_u[i] = ord_key(ld_cs_f32(row + i)); cand_i[i] = i; }
        } else {
            for (int i = tid; i < n; i += 512) { cand_u[i] = ord_key(ld_cs_f32(row + i)); cand_i[i] = i; }
        }
        if (tid == 0) sh_nc = n;
        __syncthreads();
        use_smem = true;
    } else if ((!K_LARGE && k < 1024 && n >= 2048) || (K_LARGE && k <= 2048 && n >= 4096)) {
        uint32_t m0 = 0u, m1 = 0u;
        uint32_t m2 = 0u, m3 = 0u, m4 = 0u, m5 = 0u, m6 = 0u;
        auto push_m = [&](uint32_t u) {
            if constexpr (!K_LARGE) {
                if (u > m1) {
                    if (u > m0) { m1 = m0; m0 = u; }
                    else { m1 = u; }
                }
            } else {
                if (u > m6) {
                    if (u > m3) {
                        if (u > m1) {
                            if (u > m0) { m6 = m5; m5 = m4; m4 = m3; m3 = m2; m2 = m1; m1 = m0; m0 = u; }
                            else        { m6 = m5; m5 = m4; m4 = m3; m3 = m2; m2 = m1; m1 = u; }
                        } else if (u > m2) { m6 = m5; m5 = m4; m4 = m3; m3 = m2; m2 = u; }
                        else               { m6 = m5; m5 = m4; m4 = m3; m3 = u; }
                    } else if (u > m4) { m6 = m5; m5 = m4; m4 = u; }
                    else if (u > m5)   { m6 = m5; m5 = u; }
                    else               { m6 = u; }
                }
            }
        };
        if (aligned) {
            for (int q = tid; q < n4; q += 512) {
                const float4 f = ld_cs_f4(v4 + q);
                push_m(ord_key(f.x)); push_m(ord_key(f.y));
                push_m(ord_key(f.z)); push_m(ord_key(f.w));
            }
            for (int i = (n4 << 2) + tid; i < n; i += 512) push_m(ord_key(ld_cs_f32(row + i)));
        } else {
            for (int i = tid; i < n; i += 512) push_m(ord_key(ld_cs_f32(row + i)));
        }
        if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = k; }
        __syncthreads();
        auto add_m = [&](int shift, uint32_t bmask, uint32_t pfx, uint32_t msk) {
            if ((m0 & msk) == pfx) atomicAdd(&hist[(m0 >> shift) & bmask], 1u);
            if ((m1 & msk) == pfx) atomicAdd(&hist[(m1 >> shift) & bmask], 1u);
            if constexpr (K_LARGE) {
                if ((m2 & msk) == pfx) atomicAdd(&hist[(m2 >> shift) & bmask], 1u);
                if ((m3 & msk) == pfx) atomicAdd(&hist[(m3 >> shift) & bmask], 1u);
                if ((m4 & msk) == pfx) atomicAdd(&hist[(m4 >> shift) & bmask], 1u);
                if ((m5 & msk) == pfx) atomicAdd(&hist[(m5 >> shift) & bmask], 1u);
                if ((m6 & msk) == pfx) atomicAdd(&hist[(m6 >> shift) & bmask], 1u);
            }
        };
        add_m(21, 0x7ffu, 0u, 0u);
        __syncthreads();
        parallel_radix_pick<512, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, 0u, 0u, 21, 0x7ffu, tid, lane, wid);
        {
            const uint32_t pfx = prefix_s, msk = mask_s;
            add_m(10, 0x7ffu, pfx, msk);
            __syncthreads();
            parallel_radix_pick<512, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 10, 0x7ffu, tid, lane, wid);
        }
        {
            const uint32_t pfx = prefix_s, msk = mask_s;
            add_m(0, 0x3ffu, pfx, msk);
            __syncthreads();
            parallel_radix_pick<512, 1024, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 0, 0x3ffu, tid, lane, wid);
        }
        lb = prefix_s;

        if (m0 >= lb) {
            if (aligned) {
                for (int q = tid; q < n4; q += 512) {
                    const float4 f = ld_cs_f4(v4 + q);
                    const uint32_t u0 = ord_key(f.x), u1 = ord_key(f.y);
                    const uint32_t u2 = ord_key(f.z), u3 = ord_key(f.w);
                    const int m = (int) (u0 >= lb) + (int) (u1 >= lb) + (int) (u2 >= lb) + (int) (u3 >= lb);
                    if (m > 0) {
                        int pos = atomicAdd(&sh_nc, m);
                        if (pos >= kCap) break;
                        const int base = q << 2;
                        if (u0 >= lb && pos < kCap) { cand_u[pos] = u0; cand_i[pos] = base + 0; ++pos; }
                        if (u1 >= lb && pos < kCap) { cand_u[pos] = u1; cand_i[pos] = base + 1; ++pos; }
                        if (u2 >= lb && pos < kCap) { cand_u[pos] = u2; cand_i[pos] = base + 2; ++pos; }
                        if (u3 >= lb && pos < kCap) { cand_u[pos] = u3; cand_i[pos] = base + 3; ++pos; }
                    }
                }
                for (int i = (n4 << 2) + tid; i < n; i += 512) {
                    const uint32_t u = ord_key(ld_cs_f32(row + i));
                    if (u >= lb) {
                        const int pos = atomicAdd(&sh_nc, 1);
                        if (pos < kCap) { cand_u[pos] = u; cand_i[pos] = i; }
                    }
                }
            } else {
                for (int i = tid; i < n; i += 512) {
                    const uint32_t u = ord_key(ld_cs_f32(row + i));
                    if (u >= lb) {
                        const int pos = atomicAdd(&sh_nc, 1);
                        if (pos >= kCap) break;
                        cand_u[pos] = u; cand_i[pos] = i;
                    }
                }
            }
        }
        __syncthreads();
        use_smem = (sh_nc >= k && sh_nc <= kCap);
    }

    if (use_smem) {
        const int nc = sh_nc;
        if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = k; cnt_gt = 0u; cnt_eq = 0u; }
        __syncthreads();
        for (int i = tid; i < nc; i += 512) atomicAdd(&hist[cand_u[i] >> 21], 1u);
        __syncthreads();
        parallel_radix_pick<512, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, 0u, 0u, 21, 0x7ffu, tid, lane, wid);
        {
            const uint32_t pfx = prefix_s, msk = mask_s;
            for (int i = tid; i < nc; i += 512) {
                const uint32_t u = cand_u[i];
                if ((u & msk) == pfx) atomicAdd(&hist[(u >> 10) & 0x7ffu], 1u);
            }
            __syncthreads();
            parallel_radix_pick<512, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 10, 0x7ffu, tid, lane, wid);
        }
        {
            const uint32_t pfx = prefix_s, msk = mask_s;
            for (int i = tid; i < nc; i += 512) {
                const uint32_t u = cand_u[i];
                if ((u & msk) == pfx) atomicAdd(&hist[u & 0x3ffu], 1u);
            }
            __syncthreads();
            parallel_radix_pick<512, 1024, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 0, 0x3ffu, tid, lane, wid);
        }
        const uint32_t thr = prefix_s;
        const int rem = remaining_s, n_gt = k - rem;
        for (int i0 = 0; i0 < nc; i0 += 512) {
            const int idx = i0 + tid;
            const uint32_t u = idx < nc ? cand_u[idx] : 0u;
            const bool gt = idx < nc && u > thr, eq = idx < nc && u == thr;
            const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
            unsigned wbase = 0u;
            if (lane == 0) {
                const int cg = __popc(bg), ce = __popc(be);
                if (cg > 0) wbase = atomicAdd(&cnt_gt, (unsigned) cg);
                if (ce > 0) atomicAdd(&cnt_eq, (unsigned) ce);
            }
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (gt) {
                const unsigned slot = wbase + (unsigned) __popc(bg & below);
                const int ii = cand_i[idx];
                o[slot] = cd != nullptr ? cd[ii / blk] * blk + ii % blk : ii;
            }
        }
        __syncthreads();
        if (rem > 0) {
            if ((int) cnt_eq <= rem) {
                if (tid == 0) cnt_eq = 0u;
                __syncthreads();
                for (int i0 = 0; i0 < nc; i0 += 512) {
                    const int idx = i0 + tid;
                    const bool eq = idx < nc && cand_u[idx] == thr;
                    const unsigned be = __ballot_sync(0xffffffffu, eq);
                    unsigned wbase = 0u;
                    if (lane == 0) { const int ce = __popc(be); if (ce > 0) wbase = atomicAdd(&cnt_eq, (unsigned) ce); }
                    wbase = __shfl_sync(0xffffffffu, wbase, 0);
                    if (eq) {
                        const unsigned slot = (unsigned) n_gt + wbase + (unsigned) __popc(be & below);
                        const int ii = cand_i[idx];
                        o[slot] = cd != nullptr ? cd[ii / blk] * blk + ii % blk : ii;
                    }
                }
            } else {
                if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = rem; cnt_eq = 0u; }
                __syncthreads();
                for (int i = tid; i < nc; i += 512) {
                    if (cand_u[i] == thr) {
                        const uint32_t id = (uint32_t) strata::ds4::mla_s20::topk_global_idx(cand_i[i], cd, blk);
                        atomicAdd(&hist[id >> 21], 1u);
                    }
                }
                __syncthreads();
                parallel_radix_pick<512, 2048, false>(hist, wsum, prefix_s, mask_s, remaining_s, 0u, 0u, 21, 0x7ffu, tid, lane, wid);
                {
                    const uint32_t pfx = prefix_s, msk = mask_s;
                    for (int i = tid; i < nc; i += 512) {
                        if (cand_u[i] == thr) {
                            const uint32_t id = (uint32_t) strata::ds4::mla_s20::topk_global_idx(cand_i[i], cd, blk);
                            if ((id & msk) == pfx) atomicAdd(&hist[(id >> 10) & 0x7ffu], 1u);
                        }
                    }
                    __syncthreads();
                    parallel_radix_pick<512, 2048, false>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 10, 0x7ffu, tid, lane, wid);
                }
                {
                    const uint32_t pfx = prefix_s, msk = mask_s;
                    for (int i = tid; i < nc; i += 512) {
                        if (cand_u[i] == thr) {
                            const uint32_t id = (uint32_t) strata::ds4::mla_s20::topk_global_idx(cand_i[i], cd, blk);
                            if ((id & msk) == pfx) atomicAdd(&hist[id & 0x3ffu], 1u);
                        }
                    }
                    __syncthreads();
                    parallel_radix_pick<512, 1024, false>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 0, 0x3ffu, tid, lane, wid);
                }
                const uint32_t id_thr = prefix_s;
                for (int i0 = 0; i0 < nc; i0 += 512) {
                    const int idx = i0 + tid;
                    const bool is_eq = idx < nc && cand_u[idx] == thr;
                    const int gi = is_eq ? strata::ds4::mla_s20::topk_global_idx(cand_i[idx], cd, blk) : 0;
                    const bool keep = is_eq && (uint32_t) gi <= id_thr;
                    const unsigned be = __ballot_sync(0xffffffffu, keep);
                    unsigned wbase = 0u;
                    if (lane == 0) { const int ce = __popc(be); if (ce > 0) wbase = atomicAdd(&cnt_eq, (unsigned) ce); }
                    wbase = __shfl_sync(0xffffffffu, wbase, 0);
                    if (keep) {
                        const unsigned slot = (unsigned) n_gt + wbase + (unsigned) __popc(be & below);
                        o[slot] = gi;
                    }
                }
            }
        }
        if (sort_out) sort_topk_smem<512>(o, k, hist, tid);
        return;
    }

    if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = k; cnt_gt = 0u; cnt_eq = 0u; }
    __syncthreads();
    auto hist_pass = [&](int shift, uint32_t bmask) {
        const uint32_t pfx = prefix_s, msk = mask_s;
        if (aligned) {
            for (int q = tid; q < n4; q += 512) {
                const float4 f = ld_cs_f4(v4 + q);
                const uint32_t u0 = ord_key(f.x), u1 = ord_key(f.y), u2 = ord_key(f.z), u3 = ord_key(f.w);
                if (u0 >= lb && (u0 & msk) == pfx) atomicAdd(&hist[(u0 >> shift) & bmask], 1u);
                if (u1 >= lb && (u1 & msk) == pfx) atomicAdd(&hist[(u1 >> shift) & bmask], 1u);
                if (u2 >= lb && (u2 & msk) == pfx) atomicAdd(&hist[(u2 >> shift) & bmask], 1u);
                if (u3 >= lb && (u3 & msk) == pfx) atomicAdd(&hist[(u3 >> shift) & bmask], 1u);
            }
            for (int i = (n4 << 2) + tid; i < n; i += 512) {
                const uint32_t u = ord_key(ld_cs_f32(row + i));
                if (u >= lb && (u & msk) == pfx) atomicAdd(&hist[(u >> shift) & bmask], 1u);
            }
        } else {
            for (int i = tid; i < n; i += 512) {
                const uint32_t u = ord_key(ld_cs_f32(row + i));
                if (u >= lb && (u & msk) == pfx) atomicAdd(&hist[(u >> shift) & bmask], 1u);
            }
        }
        __syncthreads();
    };
    hist_pass(21, 0x7ffu);
    parallel_radix_pick<512, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, 0u, 0u, 21, 0x7ffu, tid, lane, wid);
    {
        const uint32_t pfx = prefix_s, msk = mask_s;
        hist_pass(10, 0x7ffu);
        parallel_radix_pick<512, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 10, 0x7ffu, tid, lane, wid);
    }
    {
        const uint32_t pfx = prefix_s, msk = mask_s;
        hist_pass(0, 0x3ffu);
        parallel_radix_pick<512, 1024, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 0, 0x3ffu, tid, lane, wid);
    }
    const uint32_t thr = prefix_s;
    const int rem = remaining_s, n_gt = k - rem;
    __shared__ int wgt[16], weq[16];
    for (int i0 = 0; i0 < n; i0 += 512) {
        if ((int) cnt_gt >= n_gt && (int) cnt_eq >= rem) break;
        const int idx = i0 + tid;
        const uint32_t u = idx < n ? ord_key(ld_cs_f32(row + idx)) : 0u;
        const bool gt = idx < n && u > thr, eq = idx < n && u == thr && ((int) cnt_eq < rem);
        const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) { wgt[wid] = __popc(bg); weq[wid] = __popc(be); }
        __syncthreads();
        if (wid == 0) {
            const int g0 = lane < 16 ? wgt[lane] : 0, e0 = lane < 16 ? weq[lane] : 0;
            int gs = g0, es = e0;
#pragma unroll
            for (int oo = 1; oo < 16; oo <<= 1) {
                const int a = __shfl_up_sync(0xffffffffu, gs, oo), b2 = __shfl_up_sync(0xffffffffu, es, oo);
                if (lane >= oo) { gs += a; es += b2; }
            }
            if (lane < 16) { wgt[lane] = (int) cnt_gt + gs - g0; weq[lane] = (int) cnt_eq + es - e0; }
            __syncwarp();
            if (lane == 15) { cnt_gt += (unsigned) gs; cnt_eq += (unsigned) es; }
        }
        __syncthreads();
        int slot = -1;
        if (gt) slot = wgt[wid] + __popc(bg & below);
        else if (eq) { const int e = weq[wid] + __popc(be & below); if (e < rem) slot = n_gt + e; }
        if (slot >= 0) o[slot] = cd != nullptr ? cd[idx / blk] * blk + idx % blk : idx;
        __syncthreads();
    }
    if (sort_out) sort_topk_smem<512>(o, k, hist, tid);
}

static bool sort_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("DS4_TOPK_SORT");
        return e != nullptr && std::strcmp(e, "0") != 0;
    }();
    return on;
}

static void v2_carveout_init() {
    static std::atomic<uint64_t> done{0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
    const uint64_t bit = 1ull << dev;
    if ((done.load(std::memory_order_acquire) & bit) != 0) return;
    (void) cudaFuncSetAttribute(topk_single_v2_kernel<false>,
                                cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void) cudaFuncSetAttribute(topk_single_v2_kernel<true>,
                                cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void) cudaGetLastError();
    done.fetch_or(bit, std::memory_order_release);
}

static void launch_single_v2(const float* vals, long long stride, int T, const Rows& r,
                             const int* cand, int cand_stride, int blk, int* out, int out_stride,
                             int k_max, cudaStream_t s) {
    v2_carveout_init();
    const int so = sort_enabled() ? 1 : 0;
    if (k_max >= 1024)
        strata_ds4_launch(topk_single_v2_kernel<true>, (unsigned) T, 512, 0, s, vals, stride, r, cand, cand_stride, blk,
                          out, out_stride, so);
    else
        strata_ds4_launch(topk_single_v2_kernel<false>, (unsigned) T, 512, 0, s, vals, stride, r, cand, cand_stride, blk,
                          out, out_stride, so);
}

static bool launch_bmax_strip(const Scratch& sc, const float* vals, long long stride, int T, const Rows& r,
                              const int* cand, int cand_stride, int blk, int* out, int out_stride,
                              int n_max, int k_max, cudaStream_t s) {
    if (n_max < 32768 || k_max <= 0 || k_max > 2048) return false;
    const int sm = std::max(1, sm_count());
    const int so = sort_enabled() ? 1 : 0;
    if (n_max >= 524288) {
        const int p = std::min(512, std::min(2 * sm, std::max(8, (2 * sm + T - 1) / T)));
        strata_ds4_launch(bmax_warp_s1_kernel<32, 4096>, dim3((unsigned) p, (unsigned) T), 256, 0, s,
                          vals, stride, r, p, sc.hist, sc.meta);
        strata_ds4_launch(bmax_warp_s2_kernel<32, 4096>, dim3((unsigned) p, (unsigned) T), 256, 0, s,
                          vals, stride, r, cand, cand_stride, blk, p, sc.hist, sc.meta, sc.cand_u, sc.cand_i, out, out_stride, so);
        return true;
    }
    if (n_max >= 262144 && k_max <= 1024) {
        const int p = std::min(256, std::min(2 * sm, std::max(8, (2 * sm + T - 1) / T)));
        strata_ds4_launch(bmax_warp_s1_kernel<32, 2048>, dim3((unsigned) p, (unsigned) T), 256, 0, s,
                          vals, stride, r, p, sc.hist, sc.meta);
        strata_ds4_launch(bmax_warp_s2_kernel<32, 2048>, dim3((unsigned) p, (unsigned) T), 256, 0, s,
                          vals, stride, r, cand, cand_stride, blk, p, sc.hist, sc.meta, sc.cand_u, sc.cand_i, out, out_stride, so);
        return true;
    }
    if (n_max >= 131072) {
        const int p = std::min(128, std::max(8, (128 + T - 1) / T));
        strata_ds4_launch(bmax_warp_s1_kernel<8, 4096>, dim3((unsigned) p, (unsigned) T), 256, 0, s,
                          vals, stride, r, p, sc.hist, sc.meta);
        strata_ds4_launch(bmax_warp_s2_kernel<8, 4096>, dim3((unsigned) p, (unsigned) T), 256, 0, s,
                          vals, stride, r, cand, cand_stride, blk, p, sc.hist, sc.meta, sc.cand_u, sc.cand_i, out, out_stride, so);
        return true;
    }
    if (k_max > 1024) {
        if (n_max >= 65536) {
            const int p = std::min(64, std::max(8, (sm + T - 1) / T));
            strata_ds4_launch(bmax_warp_s1_kernel<4, 4096>, dim3((unsigned) p, (unsigned) T), 256, 0, s,
                              vals, stride, r, p, sc.hist, sc.meta);
            strata_ds4_launch(bmax_warp_s2_kernel<4, 4096>, dim3((unsigned) p, (unsigned) T), 256, 0, s,
                              vals, stride, r, cand, cand_stride, blk, p, sc.hist, sc.meta, sc.cand_u, sc.cand_i, out, out_stride, so);
            return true;
        }
        const int p = std::min(32, std::max(4, (sm + T - 1) / T));
        strata_ds4_launch(bmax_warp_s1_kernel<2, 4096>, dim3((unsigned) p, (unsigned) T), 256, 0, s,
                          vals, stride, r, p, sc.hist, sc.meta);
        strata_ds4_launch(bmax_warp_s2_kernel<2, 4096>, dim3((unsigned) p, (unsigned) T), 256, 0, s,
                          vals, stride, r, cand, cand_stride, blk, p, sc.hist, sc.meta, sc.cand_u, sc.cand_i, out, out_stride, so);
        return true;
    }
    const int p = std::min(32, std::max(4, (64 + T - 1) / T));
    strata_ds4_launch(bmax_warp_s1_kernel<4, 2048>, dim3((unsigned) p, (unsigned) T), 256, 0, s,
                      vals, stride, r, p, sc.hist, sc.meta);
    strata_ds4_launch(bmax_warp_s2_kernel<4, 2048>, dim3((unsigned) p, (unsigned) T), 256, 0, s,
                      vals, stride, r, cand, cand_stride, blk, p, sc.hist, sc.meta, sc.cand_u, sc.cand_i, out, out_stride, so);
    return true;
}

static bool try_launch_v2(const float* vals, long long stride, int T, const Rows& r,
                          const int* cand, int cand_stride, int blk, int* out, int out_stride, cudaStream_t s) {
    if (!v2_enabled() || T <= 0) return false;
    int n_max = 0, k_max = 0;
    rows_nkmax(r, T, n_max, k_max);
    if (n_max <= 0 || k_max <= 0) return true;

    const bool want_par = enabled() && k_max <= 2048 &&
                          ((T <= kMaxT && n_max >= 32768) ||
                           (T > kMaxT && T <= 2 * kMaxT && n_max >= 524288));
    if (want_par) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            Scratch sc{};
            {
                std::lock_guard<std::mutex> lk(g_mu);
                auto it = g_map.find({dev, s});
                if (it != g_map.end() && it->second.hist != nullptr && it->second.meta != nullptr) sc = it->second;
            }
            if (sc.hist != nullptr) {
                if (T <= kMaxT) {
                    if (launch_bmax_strip(sc, vals, stride, T, r, cand, cand_stride, blk, out, out_stride, n_max, k_max, s))
                        return true;
                } else {
                    for (int t0 = 0; t0 < T; t0 += kMaxT) {
                        const int nt = std::min(kMaxT, T - t0);
                        Rows sub{};
                        if (r.gen == 0) {
                            sub.gen = 0;
                            for (int j = 0; j < nt; ++j) {
                                sub.n[j] = r.n[t0 + j];
                                sub.k[j] = r.k[t0 + j];
                            }
                        } else {
                            sub = r;
                            sub.p0 = r.p0 + t0;
                        }
                        int sn = 0, sk = 0;
                        rows_nkmax(sub, nt, sn, sk);
                        const float* vp = vals + (long long) t0 * stride;
                        const int* cp = cand != nullptr ? cand + (size_t) t0 * cand_stride : nullptr;
                        int* op = out + (size_t) t0 * out_stride;
                        if (!launch_bmax_strip(sc, vp, stride, nt, sub, cp, cand_stride, blk, op, out_stride, sn, sk, s))
                            launch_single_v2(vp, stride, nt, sub, cp, cand_stride, blk, op, out_stride, sk, s);
                    }
                    return true;
                }
            }
        }
    }
    launch_single_v2(vals, stride, T, r, cand, cand_stride, blk, out, out_stride, k_max, s);
    return true;
}
#endif

static bool try_launch(const float* vals, long long stride, int T, const Rows& r,
                       const int* cand, int cand_stride, int blk, int* out, int out_stride, cudaStream_t s) {
    // At T > kMaxT (16), 1-CTA topk_kernel already saturates V100's 80 SMs, whereas strip-serialized topkpar
    // regresses 1.6x-32.9x at N=128K-256K (kCandCap=8192 overflow + T/16 sequential 4-kernel strips).
    if (!enabled() || T <= 0 || T > kMaxT) return false;
    const int n_max = rows_nmax(r, T);
    if (n_max < 16384) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    Scratch sc{};
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_map.find({dev, s});
        if (it == g_map.end() || it->second.hist == nullptr) return false;
        sc = it->second;
    }
    if (T <= kMaxT) return launch_strip(sc, vals, stride, T, r, cand, cand_stride, blk, out, out_stride, n_max, s);
    for (int t0 = 0; t0 < T; t0 += kMaxT) {
        const int nt = std::min(kMaxT, T - t0);
        Rows sub{};
        if (r.gen == 0) {
            sub.gen = 0;
            for (int j = 0; j < nt; ++j) {
                sub.n[j] = r.n[t0 + j];
                sub.k[j] = r.k[t0 + j];
            }
        } else {
            sub = r;
            sub.p0 = r.p0 + t0;
        }
        const int sn = rows_nmax(sub, nt);
        const float* vp = vals + (long long) t0 * stride;
        const int* cp = cand != nullptr ? cand + (size_t) t0 * cand_stride : nullptr;
        int* op = out + (size_t) t0 * out_stride;
        if (sn >= 16384) launch_strip(sc, vp, stride, nt, sub, cp, cand_stride, blk, op, out_stride, sn, s);
        else strata_ds4_launch(topk_kernel, nt, 1024, 0, s, vp, stride, sub, cp, cand_stride, blk, op, out_stride);
    }
    return true;
}

}  // namespace topkpar
#endif

bool init_topk_par(cudaStream_t s, size_t* bytes_out) {
    if (bytes_out) *bytes_out = 0;
#if defined(STRATA_METAL)
    (void) s;
    return true;
#else
    if (!topkpar::enabled()) return true;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    std::lock_guard<std::mutex> lk(topkpar::g_mu);
    auto it = topkpar::g_map.find({dev, s});
    if (it != topkpar::g_map.end() && it->second.hist != nullptr) {
        topkpar::g_preinit.store(true, std::memory_order_release);
        return true;
    }
    topkpar::Scratch sc{};
    const size_t b_h = (size_t) topkpar::kMaxT * topkpar::kBins * sizeof(unsigned);
    const size_t b_m = (size_t) topkpar::kMaxT * sizeof(topkpar::Meta);
    const size_t b_u = (size_t) topkpar::kMaxT * topkpar::kCandCap * sizeof(uint32_t);
    const size_t b_i = (size_t) topkpar::kMaxT * topkpar::kCandCap * sizeof(int);
    if (cudaMalloc((void**) &sc.hist, b_h) != cudaSuccess ||
        cudaMalloc((void**) &sc.meta, b_m) != cudaSuccess ||
        cudaMalloc((void**) &sc.cand_u, b_u) != cudaSuccess ||
        cudaMalloc((void**) &sc.cand_i, b_i) != cudaSuccess ||
        cudaMemsetAsync(sc.hist, 0, b_h, s) != cudaSuccess ||
        cudaMemsetAsync(sc.meta, 0, b_m, s) != cudaSuccess) {
        cudaGetLastError();
        if (sc.hist) cudaFree(sc.hist);
        if (sc.meta) cudaFree(sc.meta);
        if (sc.cand_u) cudaFree(sc.cand_u);
        if (sc.cand_i) cudaFree(sc.cand_i);
        topkpar::g_map[{dev, s}] = topkpar::Scratch{};
        topkpar::g_preinit.store(true, std::memory_order_release);
        return false;
    }
    topkpar::g_map[{dev, s}] = sc;
    topkpar::g_preinit.store(true, std::memory_order_release);
    if (bytes_out) *bytes_out = b_h + b_m + b_u + b_i;
    return true;
#endif
}

void topk(const float* vals, long long stride, int T, const Rows& r, const int* cand, int cand_stride, int blk,
          int* out, int out_stride, cudaStream_t s) {
    if (T <= 0) return;
#if defined(STRATA_METAL)
    // topk_kernel on the Metal dispatch; the launch below is the fallback
    if (strata::dsv41::metal_host::topk(vals, stride, T, &r, cand, cand_stride, blk, out, out_stride)) return;
#else
#if !defined(STRATA_USE_HIP)
    if (topkpar::try_launch_v2(vals, stride, T, r, cand, cand_stride, blk, out, out_stride, s)) return;
#endif
    if (topkpar::try_launch(vals, stride, T, r, cand, cand_stride, blk, out, out_stride, s)) return;
#endif
    strata_ds4_launch(topk_kernel, T, 1024, 0, s, vals, stride, r, cand, cand_stride, blk, out, out_stride);
}

__global__ void __launch_bounds__(256) topk_gather_vals_kernel(
    const float* __restrict__ vals, long long stride, Rows r, int idx_bias,
    const int* __restrict__ cand, int cand_stride, int blk, int blk_shift,
    int* __restrict__ out_idx, float* __restrict__ out_val, int out_stride) {
    const int t = (int) blockIdx.x;
    int n, k;
    rows_at(r, t, n, k);
    const int m = min(n, k);
    if (m <= 0) return;
    const float* row = vals + (long long) t * stride;
    int* oi = out_idx + (size_t) t * out_stride;
    float* ov = out_val + (size_t) t * out_stride;
    const int* cd = cand != nullptr ? cand + (size_t) t * cand_stride : nullptr;
    const int blk_mask = blk - 1;
    for (int j = (int) threadIdx.x; j < m; j += 256) {
        const int ii = oi[j];
        ov[j] = row[ii];
        if (cd != nullptr) {
            oi[j] = (blk_shift >= 0) ? ((cd[ii >> blk_shift] << blk_shift) | (ii & blk_mask))
                                     : (cd[ii / blk] * blk + ii % blk);
        } else {
            oi[j] = ii + idx_bias;
        }
    }
}

// Exact 2-way TP Top-K merge (n0, n1 <= 2048 each -> M <= 4096 in SMEM, 0-ULP lowest-global-index tie-break, 0 spills).
__global__ void __launch_bounds__(512, 2) topk_merge2_kernel(
    const int* __restrict__ idx0, const float* __restrict__ val0, int n0_stride,
    const int* __restrict__ idx1, const float* __restrict__ val1, int n1_stride,
    Rows r0, Rows r1, int kcap, int* __restrict__ out_idx, int out_stride, int sort_out) {
#if !defined(STRATA_METAL) && !defined(STRATA_USE_HIP)
    __shared__ uint32_t su[4096];
    __shared__ int si[4096];
    __shared__ unsigned hist[2048];
    __shared__ unsigned wsum[16];
    __shared__ uint32_t prefix_s, mask_s;
    __shared__ int remaining_s;
    __shared__ unsigned cnt_gt, cnt_eq;

    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const unsigned below = (1u << lane) - 1u;

    int n0, k0, n1, k1;
    rows_at(r0, t, n0, k0);
    rows_at(r1, t, n1, k1);
    const int c0 = min(2048, max(0, min(n0, k0)));
    const int c1 = min(2048, max(0, min(n1, k1)));
    const int M = c0 + c1;
    const int K = min(kcap, M);
    if (K <= 0) return;

    const int* i0 = idx0 + (size_t) t * n0_stride;
    const float* v0 = val0 + (size_t) t * n0_stride;
    const int* i1 = idx1 + (size_t) t * n1_stride;
    const float* v1 = val1 + (size_t) t * n1_stride;
    int* o = out_idx + (size_t) t * out_stride;

    for (int j = tid; j < c0; j += 512) {
        su[j] = ord_key(v0[j]);
        si[j] = i0[j];
    }
    for (int j = tid; j < c1; j += 512) {
        su[c0 + j] = ord_key(v1[j]);
        si[c0 + j] = i1[j];
    }
    __syncthreads();

    if (K >= M) {
        for (int j = tid; j < M; j += 512) o[j] = si[j];
        if (sort_out) topkpar::sort_topk_smem<512>(o, K, hist, tid);
        return;
    }

    for (int j = tid; j < 2048; j += 512) hist[j] = 0u;
    if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = K; cnt_gt = 0u; cnt_eq = 0u; }
    __syncthreads();
    for (int j = tid; j < M; j += 512) atomicAdd(&hist[su[j] >> 21], 1u);
    __syncthreads();
    topkpar::parallel_radix_pick<512, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, 0u, 0u, 21, 0x7ffu, tid, lane, wid);
    {
        const uint32_t pfx = prefix_s, msk = mask_s;
        for (int j = tid; j < M; j += 512) {
            const uint32_t u = su[j];
            if ((u & msk) == pfx) atomicAdd(&hist[(u >> 10) & 0x7ffu], 1u);
        }
        __syncthreads();
        topkpar::parallel_radix_pick<512, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 10, 0x7ffu, tid, lane, wid);
    }
    {
        const uint32_t pfx = prefix_s, msk = mask_s;
        for (int j = tid; j < M; j += 512) {
            const uint32_t u = su[j];
            if ((u & msk) == pfx) atomicAdd(&hist[u & 0x3ffu], 1u);
        }
        __syncthreads();
        topkpar::parallel_radix_pick<512, 1024, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 0, 0x3ffu, tid, lane, wid);
    }
    const uint32_t thr = prefix_s;
    const int rem = remaining_s;
    const int n_gt = K - rem;

    for (int j0 = 0; j0 < M; j0 += 512) {
        const int j = j0 + tid;
        const uint32_t u = j < M ? su[j] : 0u;
        const bool gt = j < M && u > thr;
        const bool eq = j < M && u == thr;
        const unsigned bg = __ballot_sync(0xffffffffu, gt);
        const unsigned be = __ballot_sync(0xffffffffu, eq);
        unsigned wbase = 0u;
        if (lane == 0) {
            const int cg = __popc(bg), ce = __popc(be);
            if (cg > 0) wbase = atomicAdd(&cnt_gt, (unsigned) cg);
            if (ce > 0) atomicAdd(&cnt_eq, (unsigned) ce);
        }
        wbase = __shfl_sync(0xffffffffu, wbase, 0);
        if (gt) o[wbase + (unsigned) __popc(bg & below)] = si[j];
    }
    __syncthreads();
    if (rem > 0) {
        if ((int) cnt_eq <= rem) {
            if (tid == 0) cnt_eq = 0u;
            __syncthreads();
            for (int j0 = 0; j0 < M; j0 += 512) {
                const int j = j0 + tid;
                const bool eq = j < M && su[j] == thr;
                const unsigned be = __ballot_sync(0xffffffffu, eq);
                unsigned wbase = 0u;
                if (lane == 0) { const int ce = __popc(be); if (ce > 0) wbase = atomicAdd(&cnt_eq, (unsigned) ce); }
                wbase = __shfl_sync(0xffffffffu, wbase, 0);
                if (eq) o[(unsigned) n_gt + wbase + (unsigned) __popc(be & below)] = si[j];
            }
        } else {
            if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = rem; cnt_eq = 0u; }
            __syncthreads();
            for (int j = tid; j < M; j += 512)
                if (su[j] == thr) atomicAdd(&hist[((uint32_t) si[j]) >> 21], 1u);
            __syncthreads();
            topkpar::parallel_radix_pick<512, 2048, false>(hist, wsum, prefix_s, mask_s, remaining_s, 0u, 0u, 21, 0x7ffu, tid, lane, wid);
            {
                const uint32_t pfx = prefix_s, msk = mask_s;
                for (int j = tid; j < M; j += 512) {
                    if (su[j] == thr) {
                        const uint32_t id = (uint32_t) si[j];
                        if ((id & msk) == pfx) atomicAdd(&hist[(id >> 10) & 0x7ffu], 1u);
                    }
                }
                __syncthreads();
                topkpar::parallel_radix_pick<512, 2048, false>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 10, 0x7ffu, tid, lane, wid);
            }
            {
                const uint32_t pfx = prefix_s, msk = mask_s;
                for (int j = tid; j < M; j += 512) {
                    if (su[j] == thr) {
                        const uint32_t id = (uint32_t) si[j];
                        if ((id & msk) == pfx) atomicAdd(&hist[id & 0x3ffu], 1u);
                    }
                }
                __syncthreads();
                topkpar::parallel_radix_pick<512, 1024, false>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 0, 0x3ffu, tid, lane, wid);
            }
            const uint32_t id_thr = prefix_s;
            for (int j0 = 0; j0 < M; j0 += 512) {
                const int j = j0 + tid;
                const bool keep = j < M && su[j] == thr && (uint32_t) si[j] <= id_thr;
                const unsigned be = __ballot_sync(0xffffffffu, keep);
                unsigned wbase = 0u;
                if (lane == 0) { const int ce = __popc(be); if (ce > 0) wbase = atomicAdd(&cnt_eq, (unsigned) ce); }
                wbase = __shfl_sync(0xffffffffu, wbase, 0);
                if (keep) o[(unsigned) n_gt + wbase + (unsigned) __popc(be & below)] = si[j];
            }
        }
    }
    if (sort_out) topkpar::sort_topk_smem<512>(o, K, hist, tid);
#else
    (void) idx0; (void) val0; (void) n0_stride; (void) idx1; (void) val1; (void) n1_stride;
    (void) r0; (void) r1; (void) kcap; (void) out_idx; (void) out_stride; (void) sort_out;
#endif
}

void topk_vals(const float* vals, long long stride, int T, const Rows& r, int idx_bias, const int* cand,
               int cand_stride, int blk, int* out_idx, float* out_val, int out_stride, cudaStream_t s) {
    if (T <= 0 || vals == nullptr || out_idx == nullptr || out_val == nullptr) return;
    topk(vals, stride, T, r, nullptr, 0, 1, out_idx, out_stride, s);
    strata_ds4_launch(topk_gather_vals_kernel, T, 256, 0, s, vals, stride, r, idx_bias, cand, cand_stride, blk,
                      cand != nullptr ? pow2_shift(blk) : -1, out_idx, out_val, out_stride);
}

void topk_merge2(const int* idx0, const float* val0, int n0_stride, const int* idx1, const float* val1, int n1_stride,
                 int T, const Rows& r0, const Rows& r1, int kcap, int* out_idx, int out_stride, cudaStream_t s,
                 bool sort_idx) {
    if (T <= 0 || kcap <= 0 || idx0 == nullptr || val0 == nullptr || idx1 == nullptr || val1 == nullptr ||
        out_idx == nullptr)
        return;
    strata_ds4_launch(topk_merge2_kernel, T, 512, 0, s, idx0, val0, n0_stride, idx1, val1, n1_stride, r0, r1, kcap,
                      out_idx, out_stride, sort_idx ? 1 : 0);
}

// Cleanroom blk_max-pruned exact Top-K for blk == 8 (DS4_TOPK_BMAX_PRUNE, 0 B extra VRAM, 0-ULP bit-exact):
// Reuses L2-hot bm[0..nb-1] written by block_max_blk8_kernel to compute lb = (k + 1)-th largest of 1,536 per-thread
// bm maxima (accounting for the 1 pinned +INF block -> guaranteed thr >= lb!), then inspects ONLY surviving 8-elem
// blocks with bm[b] >= lb (~525 blocks vs 65,536 at 1M ctx = 128x less Pass-2 score traffic!), with exact fallback
// if adversarial ties push sh_nc > 4096.
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
__global__ void __launch_bounds__(512, 2) topk_from_bmax_blk8_kernel(
    const float* __restrict__ score, long long stride, const float* __restrict__ bm, long long bm_stride,
    Rows r, int* __restrict__ out, int out_stride, int sort_out) {
    constexpr int kCap = 4096;
    __shared__ uint32_t cand_u[kCap];
    __shared__ int cand_i[kCap];
    __shared__ unsigned hist[2048];
    __shared__ unsigned wsum[16];
    __shared__ uint32_t prefix_s, mask_s;
    __shared__ int remaining_s, sh_nc;
    __shared__ unsigned cnt_gt, cnt_eq;

    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const unsigned below = (1u << lane) - 1u;

    int n, k;
    rows_at(r, t, n, k);
    if (n <= 0 || k <= 0) return;

    const float* row = score + (long long) t * stride;
    const float* bmr = bm + (long long) t * bm_stride;
    int* o = out + (size_t) t * out_stride;

    if (k >= n) {
        for (int i = tid; i < n; i += 512) o[i] = i;
        return;
    }

    for (int i = tid; i < 2048; i += 512) hist[i] = 0u;
    if (tid == 0) { sh_nc = 0; }
    __syncthreads();

    const int nb = (n + 7) >> 3;
    const bool bm_al = (((uintptr_t) bmr & 15u) == 0u);
    const bool sc_al = (((uintptr_t) row & 15u) == 0u);
    uint32_t lb = 0u;
    bool use_smem = false;

    if (nb >= 1536 && k <= 512) {
        uint32_t m0 = 0u, m1 = 0u, m2 = 0u;
        auto push3 = [&](uint32_t u) {
            if (u > m2) {
                if (u > m0) { m2 = m1; m1 = m0; m0 = u; }
                else if (u > m1) { m2 = m1; m1 = u; }
                else { m2 = u; }
            }
        };
        const int nb4 = nb >> 2;
        if (bm_al) {
            const float4* b4 = reinterpret_cast<const float4*>(bmr);
            for (int q = tid; q < nb4; q += 512) {
                const float4 f = ld_cs_f4(b4 + q);
                push3(ord_key(f.x)); push3(ord_key(f.y)); push3(ord_key(f.z)); push3(ord_key(f.w));
            }
            for (int b = (nb4 << 2) + tid; b < nb; b += 512) push3(ord_key(ld_cs_f32(bmr + b)));
        } else {
            for (int b = tid; b < nb; b += 512) push3(ord_key(ld_cs_f32(bmr + b)));
        }
        // Rank k + 1 among 1,536 real block-maxes guarantees >= k distinct unpinned blocks with max >= lb => thr >= lb!
        if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = k + 1; }
        __syncthreads();
        auto add_m = [&](int shift, uint32_t bmask, uint32_t pfx, uint32_t msk) {
            if ((m0 & msk) == pfx) atomicAdd(&hist[(m0 >> shift) & bmask], 1u);
            if ((m1 & msk) == pfx) atomicAdd(&hist[(m1 >> shift) & bmask], 1u);
            if ((m2 & msk) == pfx) atomicAdd(&hist[(m2 >> shift) & bmask], 1u);
        };
        add_m(21, 0x7ffu, 0u, 0u);
        __syncthreads();
        topkpar::parallel_radix_pick<512, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, 0u, 0u, 21, 0x7ffu, tid, lane, wid);
        {
            const uint32_t pfx = prefix_s, msk = mask_s;
            add_m(10, 0x7ffu, pfx, msk);
            __syncthreads();
            topkpar::parallel_radix_pick<512, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 10, 0x7ffu, tid, lane, wid);
        }
        {
            const uint32_t pfx = prefix_s, msk = mask_s;
            add_m(0, 0x3ffu, pfx, msk);
            __syncthreads();
            topkpar::parallel_radix_pick<512, 1024, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 0, 0x3ffu, tid, lane, wid);
        }
        lb = prefix_s;

        auto inspect_blk = [&](int b) {
            const int p0 = b << 3;
            if (sc_al && p0 + 8 <= n) {
                const float4 f0 = ld_cs_f4(row + p0);
                const float4 f1 = ld_cs_f4(row + p0 + 4);
                const uint32_t u0 = ord_key(f0.x), u1 = ord_key(f0.y), u2 = ord_key(f0.z), u3 = ord_key(f0.w);
                const uint32_t u4 = ord_key(f1.x), u5 = ord_key(f1.y), u6 = ord_key(f1.z), u7 = ord_key(f1.w);
                const int mc = (int) (u0 >= lb) + (int) (u1 >= lb) + (int) (u2 >= lb) + (int) (u3 >= lb) +
                               (int) (u4 >= lb) + (int) (u5 >= lb) + (int) (u6 >= lb) + (int) (u7 >= lb);
                if (mc > 0) {
                    int pos = atomicAdd(&sh_nc, mc);
                    if (pos < kCap) {
                        if (u0 >= lb && pos < kCap) { cand_u[pos] = u0; cand_i[pos] = p0 + 0; ++pos; }
                        if (u1 >= lb && pos < kCap) { cand_u[pos] = u1; cand_i[pos] = p0 + 1; ++pos; }
                        if (u2 >= lb && pos < kCap) { cand_u[pos] = u2; cand_i[pos] = p0 + 2; ++pos; }
                        if (u3 >= lb && pos < kCap) { cand_u[pos] = u3; cand_i[pos] = p0 + 3; ++pos; }
                        if (u4 >= lb && pos < kCap) { cand_u[pos] = u4; cand_i[pos] = p0 + 4; ++pos; }
                        if (u5 >= lb && pos < kCap) { cand_u[pos] = u5; cand_i[pos] = p0 + 5; ++pos; }
                        if (u6 >= lb && pos < kCap) { cand_u[pos] = u6; cand_i[pos] = p0 + 6; ++pos; }
                        if (u7 >= lb && pos < kCap) { cand_u[pos] = u7; cand_i[pos] = p0 + 7; ++pos; }
                    }
                }
            } else {
                const int p1 = min(n, p0 + 8);
                int mc = 0;
                for (int p = p0; p < p1; ++p) mc += (int) (ord_key(ld_cs_f32(row + p)) >= lb);
                if (mc > 0) {
                    int pos = atomicAdd(&sh_nc, mc);
                    if (pos < kCap) {
                        for (int p = p0; p < p1 && pos < kCap; ++p) {
                            const uint32_t uv = ord_key(ld_cs_f32(row + p));
                            if (uv >= lb) { cand_u[pos] = uv; cand_i[pos] = p; ++pos; }
                        }
                    }
                }
            }
        };

        if (m0 >= lb) {
            if (bm_al) {
                const float4* b4 = reinterpret_cast<const float4*>(bmr);
                for (int q = tid; q < nb4; q += 512) {
                    if (*(volatile int*) &sh_nc > kCap) break;
                    const float4 f = ld_cs_f4(b4 + q);
                    const int b0 = q << 2;
                    if (ord_key(f.x) >= lb) inspect_blk(b0 + 0);
                    if (ord_key(f.y) >= lb) inspect_blk(b0 + 1);
                    if (ord_key(f.z) >= lb) inspect_blk(b0 + 2);
                    if (ord_key(f.w) >= lb) inspect_blk(b0 + 3);
                }
                for (int b = (nb4 << 2) + tid; b < nb; b += 512) {
                    if (*(volatile int*) &sh_nc > kCap) break;
                    if (ord_key(ld_cs_f32(bmr + b)) >= lb) inspect_blk(b);
                }
            } else {
                for (int b = tid; b < nb; b += 512) {
                    if (*(volatile int*) &sh_nc > kCap) break;
                    if (ord_key(ld_cs_f32(bmr + b)) >= lb) inspect_blk(b);
                }
            }
        }
        __syncthreads();
        use_smem = (sh_nc >= k && sh_nc <= kCap);
    }

    if (use_smem) {
        const int nc = sh_nc;
        if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = k; cnt_gt = 0u; cnt_eq = 0u; }
        __syncthreads();
        for (int i = tid; i < nc; i += 512) atomicAdd(&hist[cand_u[i] >> 21], 1u);
        __syncthreads();
        topkpar::parallel_radix_pick<512, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, 0u, 0u, 21, 0x7ffu, tid, lane, wid);
        {
            const uint32_t pfx = prefix_s, msk = mask_s;
            for (int i = tid; i < nc; i += 512) {
                const uint32_t u = cand_u[i];
                if ((u & msk) == pfx) atomicAdd(&hist[(u >> 10) & 0x7ffu], 1u);
            }
            __syncthreads();
            topkpar::parallel_radix_pick<512, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 10, 0x7ffu, tid, lane, wid);
        }
        {
            const uint32_t pfx = prefix_s, msk = mask_s;
            for (int i = tid; i < nc; i += 512) {
                const uint32_t u = cand_u[i];
                if ((u & msk) == pfx) atomicAdd(&hist[u & 0x3ffu], 1u);
            }
            __syncthreads();
            topkpar::parallel_radix_pick<512, 1024, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 0, 0x3ffu, tid, lane, wid);
        }
        const uint32_t thr = prefix_s;
        const int rem = remaining_s, n_gt = k - rem;
        for (int i0 = 0; i0 < nc; i0 += 512) {
            const int idx = i0 + tid;
            const uint32_t u = idx < nc ? cand_u[idx] : 0u;
            const bool gt = idx < nc && u > thr, eq = idx < nc && u == thr;
            const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
            unsigned wbase = 0u;
            if (lane == 0) {
                const int cg = __popc(bg), ce = __popc(be);
                if (cg > 0) wbase = atomicAdd(&cnt_gt, (unsigned) cg);
                if (ce > 0) atomicAdd(&cnt_eq, (unsigned) ce);
            }
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (gt) o[wbase + (unsigned) __popc(bg & below)] = cand_i[idx];
        }
        __syncthreads();
        if (rem > 0) {
            if ((int) cnt_eq <= rem) {
                if (tid == 0) cnt_eq = 0u;
                __syncthreads();
                for (int i0 = 0; i0 < nc; i0 += 512) {
                    const int idx = i0 + tid;
                    const bool eq = idx < nc && cand_u[idx] == thr;
                    const unsigned be = __ballot_sync(0xffffffffu, eq);
                    unsigned wbase = 0u;
                    if (lane == 0) { const int ce = __popc(be); if (ce > 0) wbase = atomicAdd(&cnt_eq, (unsigned) ce); }
                    wbase = __shfl_sync(0xffffffffu, wbase, 0);
                    if (eq) o[(unsigned) n_gt + wbase + (unsigned) __popc(be & below)] = cand_i[idx];
                }
            } else {
                if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = rem; cnt_eq = 0u; }
                __syncthreads();
                for (int i = tid; i < nc; i += 512)
                    if (cand_u[i] == thr) atomicAdd(&hist[((uint32_t) cand_i[i]) >> 21], 1u);
                __syncthreads();
                topkpar::parallel_radix_pick<512, 2048, false>(hist, wsum, prefix_s, mask_s, remaining_s, 0u, 0u, 21, 0x7ffu, tid, lane, wid);
                {
                    const uint32_t pfx = prefix_s, msk = mask_s;
                    for (int i = tid; i < nc; i += 512) {
                        if (cand_u[i] == thr) {
                            const uint32_t id = (uint32_t) cand_i[i];
                            if ((id & msk) == pfx) atomicAdd(&hist[(id >> 10) & 0x7ffu], 1u);
                        }
                    }
                    __syncthreads();
                    topkpar::parallel_radix_pick<512, 2048, false>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 10, 0x7ffu, tid, lane, wid);
                }
                {
                    const uint32_t pfx = prefix_s, msk = mask_s;
                    for (int i = tid; i < nc; i += 512) {
                        if (cand_u[i] == thr) {
                            const uint32_t id = (uint32_t) cand_i[i];
                            if ((id & msk) == pfx) atomicAdd(&hist[id & 0x3ffu], 1u);
                        }
                    }
                    __syncthreads();
                    topkpar::parallel_radix_pick<512, 1024, false>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 0, 0x3ffu, tid, lane, wid);
                }
                const uint32_t id_thr = prefix_s;
                for (int i0 = 0; i0 < nc; i0 += 512) {
                    const int idx = i0 + tid;
                    const bool keep = idx < nc && cand_u[idx] == thr && (uint32_t) cand_i[idx] <= id_thr;
                    const unsigned be = __ballot_sync(0xffffffffu, keep);
                    unsigned wbase = 0u;
                    if (lane == 0) { const int ce = __popc(be); if (ce > 0) wbase = atomicAdd(&cnt_eq, (unsigned) ce); }
                    wbase = __shfl_sync(0xffffffffu, wbase, 0);
                    if (keep) o[(unsigned) n_gt + wbase + (unsigned) __popc(be & below)] = cand_i[idx];
                }
            }
        }
        if (sort_out) topkpar::sort_topk_smem<512>(o, k, hist, tid);
        return;
    }

    // Exact fallback (adversarial >4096 ties at lb, nb < 1536, or k > 512)
    if (tid == 0) { prefix_s = 0u; mask_s = 0u; remaining_s = k; cnt_gt = 0u; cnt_eq = 0u; }
    __syncthreads();
    const int n4 = n >> 2;
    const float4* v4 = reinterpret_cast<const float4*>(row);
    auto hpass = [&](int shift, uint32_t bmask) {
        const uint32_t pfx = prefix_s, msk = mask_s;
        if (sc_al) {
            for (int q = tid; q < n4; q += 512) {
                const float4 f = ld_cs_f4(v4 + q);
                const uint32_t u0 = ord_key(f.x), u1 = ord_key(f.y), u2 = ord_key(f.z), u3 = ord_key(f.w);
                if (u0 >= lb && (u0 & msk) == pfx) atomicAdd(&hist[(u0 >> shift) & bmask], 1u);
                if (u1 >= lb && (u1 & msk) == pfx) atomicAdd(&hist[(u1 >> shift) & bmask], 1u);
                if (u2 >= lb && (u2 & msk) == pfx) atomicAdd(&hist[(u2 >> shift) & bmask], 1u);
                if (u3 >= lb && (u3 & msk) == pfx) atomicAdd(&hist[(u3 >> shift) & bmask], 1u);
            }
            for (int i = (n4 << 2) + tid; i < n; i += 512) {
                const uint32_t u = ord_key(ld_cs_f32(row + i));
                if (u >= lb && (u & msk) == pfx) atomicAdd(&hist[(u >> shift) & bmask], 1u);
            }
        } else {
            for (int i = tid; i < n; i += 512) {
                const uint32_t u = ord_key(ld_cs_f32(row + i));
                if (u >= lb && (u & msk) == pfx) atomicAdd(&hist[(u >> shift) & bmask], 1u);
            }
        }
        __syncthreads();
    };
    hpass(21, 0x7ffu);
    topkpar::parallel_radix_pick<512, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, 0u, 0u, 21, 0x7ffu, tid, lane, wid);
    {
        const uint32_t pfx = prefix_s, msk = mask_s;
        hpass(10, 0x7ffu);
        topkpar::parallel_radix_pick<512, 2048, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 10, 0x7ffu, tid, lane, wid);
    }
    {
        const uint32_t pfx = prefix_s, msk = mask_s;
        hpass(0, 0x3ffu);
        topkpar::parallel_radix_pick<512, 1024, true>(hist, wsum, prefix_s, mask_s, remaining_s, pfx, msk, 0, 0x3ffu, tid, lane, wid);
    }
    const uint32_t thr = prefix_s;
    const int rem = remaining_s, n_gt = k - rem;
    __shared__ int wgt[16], weq[16];
    for (int i0 = 0; i0 < n; i0 += 512) {
        if ((int) cnt_gt >= n_gt && (int) cnt_eq >= rem) break;
        const int idx = i0 + tid;
        const uint32_t u = idx < n ? ord_key(ld_cs_f32(row + idx)) : 0u;
        const bool gt = idx < n && u > thr, eq = idx < n && u == thr && ((int) cnt_eq < rem);
        const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) { wgt[wid] = __popc(bg); weq[wid] = __popc(be); }
        __syncthreads();
        if (wid == 0) {
            const int g0 = lane < 16 ? wgt[lane] : 0, e0 = lane < 16 ? weq[lane] : 0;
            int gs = g0, es = e0;
#pragma unroll
            for (int oo = 1; oo < 16; oo <<= 1) {
                const int a = __shfl_up_sync(0xffffffffu, gs, oo), b2 = __shfl_up_sync(0xffffffffu, es, oo);
                if (lane >= oo) { gs += a; es += b2; }
            }
            if (lane < 16) { wgt[lane] = (int) cnt_gt + gs - g0; weq[lane] = (int) cnt_eq + es - e0; }
            __syncwarp();
            if (lane == 15) { cnt_gt += (unsigned) gs; cnt_eq += (unsigned) es; }
        }
        __syncthreads();
        int slot = -1;
        if (gt) slot = wgt[wid] + __popc(bg & below);
        else if (eq) { const int e = weq[wid] + __popc(be & below); if (e < rem) slot = n_gt + e; }
        if (slot >= 0) o[slot] = idx;
        __syncthreads();
    }
    if (sort_out) topkpar::sort_topk_smem<512>(o, k, hist, tid);
}
#endif

void block_max_slice(const float* score, long long stride, int T, const Rows& r_global, int pos_beg, int pos_end,
                     int blk, float* bm, long long bm_stride, cudaStream_t s) {
    const int n_slice = pos_end - pos_beg;
    if (T <= 0 || n_slice <= 0 || blk <= 0) return;
    const int nb_max = cdiv(n_slice, blk);
    if (blk == 8 && (pos_beg & 7) == 0 && (((uintptr_t) score & 15u) == 0u) && ((stride & 3LL) == 0LL)) {
        strata_ds4_launch(block_max_slice_blk8_kernel, dim3(cdiv(nb_max * 2, kThreads), T), kThreads, 0, s,
                          score, stride, r_global, pos_beg, pos_end, bm, bm_stride);
    } else {
        strata_ds4_launch(block_max_slice_kernel, dim3(cdiv(nb_max, kThreads), T), kThreads, 0, s,
                          score, stride, r_global, pos_beg, pos_end, blk, bm, bm_stride);
    }
}

void cand_blocks_and_topk(const float* score, long long stride, int T, const Rows& r_cand, const Rows& r_topk, int blk,
                          float* bm, long long bm_stride, int* cand_out, int cand_stride, int* topk_out,
                          int topk_stride, cudaStream_t s) {
    if (T <= 0) return;
    cand_blocks(score, stride, T, r_cand, blk, bm, bm_stride, cand_out, cand_stride, s);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    static const bool prune_on = [] {
        const char* e = std::getenv("DS4_TOPK_BMAX_PRUNE");
        return e == nullptr || std::atoi(e) != 0;
    }();
    int n_max = 0, k_max = 0;
    topkpar::rows_nkmax(r_topk, T, n_max, k_max);
    // Wave S30: Also enable 0-ULP blk8 block-max pruning for long-context decode (n >= 65536, T >= 1),
    // cutting Pass-2 score traffic ~128x on 64K..1M contexts (e.g. 691K live DSH sessions on WS2)!
    static const bool long_dec_bmax = [] {
        const char* e = std::getenv("DS4_TOPK_BMAX_LONG_DECODE");
        return e == nullptr || std::atoi(e) != 0;
    }();
    const bool bmax_wins = (n_max >= 16384 && n_max <= 32768 && T <= 32) || (n_max >= 32768 && T >= 8) ||
                           (long_dec_bmax && n_max >= 65536 && T >= 1);
    if (prune_on && blk == 8 && bmax_wins && k_max > 0 && k_max <= 512) {
        static std::atomic<uint64_t> carve_done{0};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            const uint64_t bit = 1ull << dev;
            if ((carve_done.load(std::memory_order_acquire) & bit) == 0) {
                (void) cudaFuncSetAttribute(topk_from_bmax_blk8_kernel,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                (void) cudaGetLastError();
                carve_done.fetch_or(bit, std::memory_order_release);
            }
        }
        strata_ds4_launch(topk_from_bmax_blk8_kernel, (unsigned) T, 512, 0, s, score, stride, bm, bm_stride, r_topk,
                          topk_out, topk_stride, topkpar::sort_enabled() ? 1 : 0);
        return;
    }
#endif
    topk(score, stride, T, r_topk, nullptr, 0, 1, topk_out, topk_stride, s);
}

void cand_blocks(const float* score, long long stride, int T, const Rows& r, int blk, float* bm, long long bm_stride,
                 int* out, int out_stride, cudaStream_t s) {
    int nb_max = 1;
    Rows rb = r;
    if (r.gen != 0) {   // (a chunk: the widest query's blocks, made on the device per query)
        rb.gen = 4;
        rb.blk = blk;
        nb_max = cdiv((int) ((r.p0 + T) / std::max(1, r.R)), blk);
    } else
        for (int t = 0; t < T; ++t) {
            rb.n[t] = cdiv(r.n[t], blk);
            rb.k[t] = r.k[t];
            nb_max = rb.n[t] > nb_max ? rb.n[t] : nb_max;
        }
#if defined(STRATA_METAL)
    // block_max_kernel on the Metal dispatch; the launch below is the fallback.  The selection of the best blocks (topk) follows either way:
    // returning here skipped it, the candidate list stayed unwritten and every context past 16K tokens (4,096 compressed rows) read garbage.
    if (!strata::dsv41::metal_host::block_max(score, stride, T, &r, blk, bm, bm_stride, nb_max))
#endif
    {
        if (blk == 8 && (((uintptr_t) score & 15u) == 0u) && ((stride & 3LL) == 0LL))
            strata_ds4_launch(block_max_blk8_kernel, dim3(cdiv(nb_max * 2, kThreads), T), kThreads, 0, s, score, stride,
                              r, bm, bm_stride);
        else if (blk >= 32)
            strata_ds4_launch(block_max_warp_kernel, dim3(cdiv(nb_max, kThreads / 32), T), kThreads, 0, s, score,
                              stride, r, blk, bm, bm_stride);
        else
            strata_ds4_launch(block_max_kernel, dim3(cdiv(nb_max, kThreads), T), kThreads, 0, s, score, stride, r, blk,
                              bm, bm_stride);
    }
    topk(bm, bm_stride, T, rb, nullptr, 0, 1, out, out_stride, s);
}

// the multiprocessors of the current device (cached a device)
static int sm_count() {
    static std::atomic<int> cached[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v <= 0) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || v <= 0) v = 1;
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

bool init_attn_split(cudaStream_t s, int heads, size_t* bytes_out) {
    if (bytes_out) *bytes_out = 0;
    if (!split_enabled() || heads <= 0) return true;
#if defined(STRATA_METAL)
    (void) s;
    return true;
#else
    int dev = 0;
    cudaGetDevice(&dev);
#if !defined(STRATA_USE_HIP)
    // Prefer 96 KiB shared memory carveout on Volta+ so two 42.3 KiB attn_part<4, 40> blocks co-reside per SM.
    (void) cudaFuncSetAttribute(attnsplit::attn_part<kSplitG, kSplitR>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(attnsplit::attn_part<kSplitG, kSplitR1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
#endif
    std::lock_guard<std::mutex> lk(g_split_mu);
    auto it = g_split_map.find({dev, s});
    if (it != g_split_map.end() && it->second.part != nullptr && it->second.max_heads >= heads) {
        g_split_preinit.store(true, std::memory_order_release);
        return true;
    }
    if (it != g_split_map.end()) {
        if (it->second.part != nullptr) cudaFree(it->second.part);
        if (it->second.ml != nullptr) cudaFree(it->second.ml);
        g_split_map.erase(it);
    }
    attnsplit::AttnSplitScratch sc;
    sc.nsplit = kSplitCap;
    sc.max_t = kSplitMaxT;
    sc.max_heads = heads;
    const size_t np = (size_t) kSplitMaxT * (size_t) heads * (size_t) kSplitCap;
    const size_t b_part = np * 512 * sizeof(float);
    const size_t b_ml = np * 2 * sizeof(float);
    if (cudaMalloc((void**) &sc.part, b_part) != cudaSuccess ||
        cudaMalloc((void**) &sc.ml, b_ml) != cudaSuccess) {
        cudaGetLastError();
        if (sc.part != nullptr) cudaFree(sc.part);
        if (sc.ml != nullptr) cudaFree(sc.ml);
        g_split_map[{dev, s}] = attnsplit::AttnSplitScratch{};
        g_split_preinit.store(true, std::memory_order_release);
        return false;
    }
    g_split_map[{dev, s}] = sc;
    g_split_preinit.store(true, std::memory_order_release);
    if (bytes_out) *bytes_out = b_part + b_ml;
    return true;
#endif
}


// ---- Volta/Turing FP16 WMMA Tensor-Core Sparse Attention (DS4_ATTN_V7) ----
constexpr int kV7Threads = 512;   // 16 warps: one block fills a V100's shared memory, so the warps come from the block
constexpr int kV7Max = 640, kV7LdQ = 520, kV7LdK = 72, kV7LdS = kV7Max + 8, kV7KRows = 128, kV7RowsV = 32;
constexpr float kV7RowScale = 0.0625f, kV7PScale = 16384.0f;
constexpr size_t kV7RegA = (size_t) 2 * 16 * kV7LdQ * 2;           // Q high / low; later the V rows, then O (floats)
constexpr size_t kV7RegB = (size_t) kV7KRows * kV7LdK * 2;         // phase 1's key rows, 64 values a pass
constexpr size_t kV7RegC = (size_t) 16 * kV7LdS * 4;               // S (floats); later P high / low (halves)
constexpr size_t kV7Smem = kV7RegA + kV7RegB + kV7RegC;
static_assert(kV7RegA >= (size_t) kV7RowsV * kV7LdQ * 2 && kV7RegA >= (size_t) 16 * 512 * 4, "region A");
static_assert(kV7RegC >= (size_t) 2 * 16 * kV7LdS * 2, "region C");
static_assert(kV7Smem <= 96 * 1024, "a V100's shared memory");
__global__ void __launch_bounds__(kV7Threads, 1) sparse_attn_v7_kernel(const float* __restrict__ q,
                                                                       const uint16_t* __restrict__ win,
                                                                       const uint8_t* __restrict__ ckv,
                                                                       const int* __restrict__ sel, int sel_stride,
                                                                       AttnRows ar, const float* __restrict__ sink,
                                                                       int heads, float scale, float* __restrict__ out,
                                                                       const uint8_t* __restrict__ ckv_pfx = nullptr,
                                                                       int ckv_pfx_n = 0) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    namespace wm = nvcuda::wmma;
    constexpr int d = 512;
    extern __shared__ __align__(32) unsigned char v7_smem[];
    __half* Qh = (__half*) v7_smem;
    __half* Ql = Qh + 16 * kV7LdQ;
    __half* Vs = (__half*) v7_smem;                        // (phase 3: region A)
    float* Os = (float*) v7_smem;                          // (the end: region A)
    __half* Ks = (__half*) (v7_smem + kV7RegA);
    float* S = (float*) (v7_smem + kV7RegA + kV7RegB);
    __half* Ph = (__half*) (v7_smem + kV7RegA + kV7RegB);   // (after the softmax: region C)
    __half* Pl = Ph + 16 * kV7LdS;
    __shared__ float qf[16], den_s[16];
    __shared__ uint32_t sm_e2m1[256], sm_e4m3[256];
    __shared__ int s_sel[kV7Max];
    const int hb = blockIdx.x * 16, t = blockIdx.y;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const int total = n_win + n_sel;   // (<= kV7Max: the caller's check)
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    // 0-ULP FP16 LUTs for compressed KV unpack (__hmul2 on SMEM LUTs, exact for all E2M1 x E4M3 pairs) + SMEM sel cache
    if (tid < 256) {
        const __half2 h = __floats2half2_rn(e2m1_val14((uint32_t) tid) * (16384.0f * kV7RowScale),
                                            e2m1_val14((uint32_t) tid >> 4) * (16384.0f * kV7RowScale));
        sm_e2m1[tid] = *reinterpret_cast<const uint32_t*>(&h);
    } else {
        const __half2 s = __float2half2_rn(e4m3_value((uint8_t) (tid - 256)));
        sm_e4m3[tid - 256] = *reinterpret_cast<const uint32_t*>(&s);
    }
    for (int i = tid; i < n_sel; i += kV7Threads) s_sel[i] = sl[i];
    {   // head `warp`'s query: to a largest value of ~2^12, as FP16 high + low
        const float* qr = q + ((size_t) t * heads + hb + warp) * d;
        float a = 0.0f;
        for (int c = lane; c < d; c += 32) a = fmaxf(a, fabsf(qr[c]));
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        const int e = a > 0.0f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
        const float up = ldexpf(1.0f, 12 - e);
        for (int c = lane; c < d; c += 32) {
            const float v = qr[c] * up;
            const __half hi = __float2half_rn(v);
            Qh[warp * kV7LdQ + c] = hi;
            Ql[warp * kV7LdQ + c] = __float2half_rn(v - __half2float(hi));
        }
        if (lane == 0) qf[warp] = scale / (up * kV7RowScale);   // (S as computed -> the scaled score)
    }
    __syncthreads();
    // row j's values [v0, v0 + N): fetched into registers (in flight while the tensor cores work), then as FP16 times
    // 2^-4 into shared memory; zeros past the rows.  N 16 (phase 1) or 32 (phase 3)
    struct Raw {
        uint4 a[4];
        uint32_t sc;
        int kind;   // 0 none, 1 a window row (BF16), 2 a compressed row (FP4 codes, E4M3 scales a 16 values)
    };
    auto fetch = [&](int j, int v0, int N, Raw& r) {
        if (j >= total) {
            r.kind = 0;
        } else if (j < n_win) {
            const uint4* src = (const uint4*) (wbase + (size_t) j * d + v0);
            r.kind = 1;
            for (int i = 0; i < N / 8; ++i) r.a[i] = ld_cs_u4(src + i);
        } else {
            const int si = s_sel[j - n_win];
            const uint8_t* rr = (ckv_pfx != nullptr && si < ckv_pfx_n)
                                    ? (ckv_pfx + (size_t) si * crow)
                                    : (ckv + (size_t) (si - ckv_pfx_n) * crow);
            r.kind = 2;
            if (N == 32) {
                r.a[0] = ld_cs_u4(rr + v0 / 2);
                r.sc = ld_cs_u8(rr + 256 + v0 / 16) | (ld_cs_u8(rr + 256 + v0 / 16 + 1) << 8);
            } else {
                const uint2 c = ld_cs_u2(rr + v0 / 2);
                r.a[0] = make_uint4(c.x, c.y, 0u, 0u);
                r.sc = ld_cs_u8(rr + 256 + v0 / 16);
            }
        }
    };
    auto put = [&](const Raw& r, int N, __half* dst) {   // (8 values a 16-byte store: fewer and wider stores)
        union H8 {
            uint4 v;
            __half2 h[4];
        };
        if (r.kind == 1) {
            const uint16_t* bv = (const uint16_t*) r.a;
            for (int g = 0; g < N; g += 8) {
                H8 u;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    u.h[i] = __floats2half2_rn(bf16f(bv[g + 2 * i]) * kV7RowScale, bf16f(bv[g + 2 * i + 1]) * kV7RowScale);
                *(uint4*) (dst + g) = u.v;
            }
        } else if (r.kind == 2) {   // (0-ULP exact in FP16 via SMEM LUTs + __hmul2)
            const uint32_t sk0 = sm_e4m3[r.sc & 0xffu];
            const uint32_t sk1 = (N == 32) ? sm_e4m3[(r.sc >> 8) & 0xffu] : sk0;
            const __half2 hsk0 = *reinterpret_cast<const __half2*>(&sk0);
            const __half2 hsk1 = *reinterpret_cast<const __half2*>(&sk1);
            const uint32_t wv[4] = {r.a[0].x, r.a[0].y, r.a[0].z, r.a[0].w};
            for (int g = 0; g < N / 8; ++g) {   // (a word: 8 codes, 8 values)
                const __half2 hsk = (g < 2) ? hsk0 : hsk1;
                H8 u;
                const uint32_t w = wv[g];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t p2 = sm_e2m1[(w >> (8 * i)) & 0xffu];
                    u.h[i] = __hmul2(*reinterpret_cast<const __half2*>(&p2), hsk);
                }
                *(uint4*) (dst + 8 * g) = u.v;
            }
        } else {
            for (int i = 0; i < N; i += 8) *(uint4*) (dst + i) = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    // 1. the scores: a round of 128 rows (5x128 = 640 exact, 100% warp util), 8 warps Qh*K^T + 8 warps Ql*K^T,
    // 512 values in passes of 64 (8 steps/strip -> 40 steps vs 48, half the barriers per strip)
    {
        constexpr int P1 = d / 64;
        const int steps = (total + kV7KRows - 1) / kV7KRows * P1;
        const int fr = tid >> 2, fc = (tid & 3) * 16;   // 128 rows x 4 (16-col) = 512 threads
        const int rw_id = warp & 7;
        const bool is_lo = (warp >= 8);
        const __half* Qsrc = is_lo ? Ql : Qh;
        Raw rw;
        if (steps > 0) fetch(fr, fc, 16, rw);
        wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
        wm::fill_fragment(acc, 0.0f);
        for (int st = 0; st < steps; ++st) {
            const int r0 = st / P1 * kV7KRows, kc = st % P1 * 64;
            __syncthreads();   // (the step before's MMAs / Slo reads done with Ks)
            put(rw, 16, Ks + fr * kV7LdK + fc);
            __syncthreads();
            if (st + 1 < steps) fetch((st + 1) / P1 * kV7KRows + fr, (st + 1) % P1 * 64 + fc, 16, rw);
            if (r0 + rw_id * 16 < total) {
#pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a;
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
                    wm::load_matrix_sync(a, Qsrc + kc + kk, kV7LdQ);
                    wm::load_matrix_sync(b, Ks + rw_id * 16 * kV7LdK + kk, kV7LdK);
                    wm::mma_sync(acc, a, b, acc);
                }
            }
            if (kc == d - 64) {
                __syncthreads();   // Ks is dead for this strip; reuse Ks (18.4 KB) for 16x128 float lo-scores (8.2 KB)
                float* Slo = reinterpret_cast<float*>(Ks);
                if (r0 + rw_id * 16 < total) {
                    if (!is_lo) wm::store_matrix_sync(S + r0 + rw_id * 16, acc, kV7LdS, wm::mem_row_major);
                    else wm::store_matrix_sync(Slo + rw_id * 16, acc, 128, wm::mem_row_major);
                }
                __syncthreads();
                for (int c = lane; c < 128; c += 32)
                    if (r0 + c < total) S[warp * kV7LdS + r0 + c] += Slo[warp * 128 + c];
                wm::fill_fragment(acc, 0.0f);
            }
        }
    }
    __syncthreads();
    // 2. the softmax of head `warp`, FP32: a lane its 20 columns in registers (S's room becomes P's)
    constexpr int PL = kV7Max / 32;
    float pv[PL];
    {
        float m = -INFINITY;
#pragma unroll
        for (int i = 0; i < PL; ++i) {
            const int j = lane + 32 * i;
            pv[i] = j < total ? S[warp * kV7LdS + j] * qf[warp] : -INFINITY;
            m = fmaxf(m, pv[i]);
        }
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < PL; ++i) {
            pv[i] = lane + 32 * i < total ? expf(pv[i] - m) : 0.0f;
            s += pv[i];
        }
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) den_s[warp] = s + expf(sink[hb + warp] - m);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < PL; ++i) {
        const int j = lane + 32 * i;
        const float v = pv[i] * kV7PScale;
        const __half hi = __float2half_rn(v);
        Ph[warp * kV7LdS + j] = hi;
        Pl[warp * kV7LdS + j] = __float2half_rn(v - __half2float(hi));
    }
    if (lane < kV7LdS - kV7Max) Ph[warp * kV7LdS + kV7Max + lane] = Pl[warp * kV7LdS + kV7Max + lane] = __float2half_rn(0.0f);
    // 3. O = P V: a round of 32 rows; a warp its 32 of the 512 columns (2 accumulators, and 2 for the low parts)
    wm::fragment<wm::accumulator, 16, 16, 16, float> o[2], ol[2];
    for (int f = 0; f < 2; ++f) {
        wm::fill_fragment(o[f], 0.0f);
        wm::fill_fragment(ol[f], 0.0f);
    }
    {
        const int r = tid >> 4, v0 = (tid & 15) * 32;
        Raw rv;
        if (total > 0) fetch(r, v0, 32, rv);
        for (int r0 = 0; r0 < total; r0 += kV7RowsV) {
            __syncthreads();   // (the V rows' room free: the last round's MMAs / phase 2's writes done)
            put(rv, 32, Vs + r * kV7LdQ + v0);
            __syncthreads();
            if (r0 + kV7RowsV < total) fetch(r0 + kV7RowsV + r, v0, 32, rv);
#pragma unroll
            for (int rt = 0; rt < kV7RowsV; rt += 16) {
                if (r0 + rt >= total) break;
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> ah, al;
                wm::load_matrix_sync(ah, Ph + r0 + rt, kV7LdS);
                wm::load_matrix_sync(al, Pl + r0 + rt, kV7LdS);
#pragma unroll
                for (int f = 0; f < 2; ++f) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> b;
                    wm::load_matrix_sync(b, Vs + rt * kV7LdQ + warp * 32 + f * 16, kV7LdQ);
                    wm::mma_sync(o[f], ah, b, o[f]);
                    wm::mma_sync(ol[f], al, b, ol[f]);
                }
            }
        }
    }
    __syncthreads();
    for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int i = 0; i < o[f].num_elements; ++i) o[f].x[i] += ol[f].x[i];
        wm::store_matrix_sync(Os + warp * 32 + f * 16, o[f], 512, wm::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < 16 * d; i += kV7Threads) {
        const int h = i / d, c = i % d;
        out[((size_t) t * heads + hb + h) * d + c] = Os[i] / (kV7RowScale * kV7PScale) / den_s[h];
    }
#else
    __trap();
#endif
}

// Split-K Volta/Turing FP16 tensor-core sparse attention for decode and multi-conversation windows (a.gen == 0,
// per-row AttnCkv). Splits the total KV rows (window + selected, <= kV7Max) across n_splits blocks along gridDim.z to
// fill SMs at small T, reusing the caller's AttnScratch buffer for (part_o, part_ml) when n_splits > 1 (+0 B VRAM).
constexpr int kV7MaxSplits = 8;

__global__ void __launch_bounds__(kV7Threads, 1)
sparse_attn_v7_rows_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ win, AttnCkv ckv_rows,
                                 const int* __restrict__ sel, int sel_stride, AttnRows ar,
                                 const float* __restrict__ sink, int heads, float scale, int n_splits,
                                 float* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_ml) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    namespace wm = nvcuda::wmma;
    constexpr int d = 512;
    extern __shared__ __align__(32) unsigned char v7_smem[];
    __half* Qh = (__half*) v7_smem;
    __half* Ql = Qh + 16 * kV7LdQ;
    __half* Vs = (__half*) v7_smem;                        // (phase 3: region A)
    float* Os = (float*) v7_smem;                          // (the end: region A)
    __half* Ks = (__half*) (v7_smem + kV7RegA);
    float* S = (float*) (v7_smem + kV7RegA + kV7RegB);
    __half* Ph = (__half*) (v7_smem + kV7RegA + kV7RegB);   // (after the softmax: region C)
    __half* Pl = Ph + 16 * kV7LdS;
    __shared__ float qf[16], den_s[16], m_s[16];
    __shared__ uint32_t sm_e2m1[256], sm_e4m3[256];
    __shared__ int s_sel[kV7Max];
    const int hb = (int) blockIdx.x * 16, t = (int) blockIdx.y, sp = (int) blockIdx.z;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    const int total = n_win + n_sel;   // (<= kV7Max: the caller's check)
    const int chunk = n_splits == 1 ? total : (((total + n_splits - 1) / n_splits + 15) & ~15);
    const int r_beg = sp * chunk;
    const int r_end = min(total, r_beg + chunk);
    const int n_loc = max(0, r_end - r_beg);
    if (n_loc == 0) {
        if (n_splits == 1) {
            for (int i = tid; i < 16 * d; i += kV7Threads) {
                const int h = i / d, c = i % d;
                out[((size_t) t * heads + hb + h) * d + c] = 0.0f;
            }
        } else if (tid < 16) {
            const size_t ml_idx = (((size_t) t * n_splits + sp) * heads + hb + tid) * 2;
            part_ml[ml_idx] = -INFINITY;
            part_ml[ml_idx + 1] = 0.0f;
        }
        return;
    }
    const uint16_t* wbase = win + (size_t) w0 * d;
    const uint8_t* ckv = (const uint8_t*) ckv_rows.ckv[t];
    const uint8_t* ckv_pfx = (const uint8_t*) ckv_rows.pfx[t];
    const int ckv_pfx_n = ckv_pfx != nullptr ? ckv_rows.pfx_n[t] : 0;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    if (tid < 256) {
        const __half2 h = __floats2half2_rn(e2m1_val14((uint32_t) tid) * (16384.0f * kV7RowScale),
                                            e2m1_val14((uint32_t) tid >> 4) * (16384.0f * kV7RowScale));
        sm_e2m1[tid] = *reinterpret_cast<const uint32_t*>(&h);
    } else {
        const __half2 s = __float2half2_rn(e4m3_value((uint8_t) (tid - 256)));
        sm_e4m3[tid - 256] = *reinterpret_cast<const uint32_t*>(&s);
    }
    {
        const int sel0 = max(0, r_beg - n_win);
        const int sel1 = max(0, r_end - n_win);
        for (int i = sel0 + tid; i < sel1; i += kV7Threads) s_sel[i] = sl[i];
    }
    {   // head `warp`'s query: to a largest value of ~2^12, as FP16 high + low
        const float* qr = q + ((size_t) t * heads + hb + warp) * d;
        float a = 0.0f;
        for (int c = lane; c < d; c += 32) a = fmaxf(a, fabsf(qr[c]));
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        const int e = a > 0.0f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
        const float up = ldexpf(1.0f, 12 - e);
        for (int c = lane; c < d; c += 32) {
            const float v = qr[c] * up;
            const __half hi = __float2half_rn(v);
            Qh[warp * kV7LdQ + c] = hi;
            Ql[warp * kV7LdQ + c] = __float2half_rn(v - __half2float(hi));
        }
        if (lane == 0) qf[warp] = scale / (up * kV7RowScale);
    }
    __syncthreads();
    struct Raw {
        uint4 a[4];
        uint32_t sc;
        int kind;
    };
    auto fetch = [&](int j_loc, int v0, int N, Raw& r) {
        const int j = r_beg + j_loc;
        if (j_loc >= n_loc || j >= total) {
            r.kind = 0;
        } else if (j < n_win) {
            const uint4* src = (const uint4*) (wbase + (size_t) j * d + v0);
            r.kind = 1;
            for (int i = 0; i < N / 8; ++i) r.a[i] = ld_cs_u4(src + i);
        } else {
            const int si = s_sel[j - n_win];
            const uint8_t* rr = (ckv_pfx != nullptr && si < ckv_pfx_n)
                                    ? (ckv_pfx + (size_t) si * crow)
                                    : (ckv + (size_t) (si - ckv_pfx_n) * crow);
            r.kind = 2;
            if (N == 32) {
                r.a[0] = ld_cs_u4(rr + v0 / 2);
                r.sc = ld_cs_u8(rr + 256 + v0 / 16) | (ld_cs_u8(rr + 256 + v0 / 16 + 1) << 8);
            } else {
                const uint2 c = ld_cs_u2(rr + v0 / 2);
                r.a[0] = make_uint4(c.x, c.y, 0u, 0u);
                r.sc = ld_cs_u8(rr + 256 + v0 / 16);
            }
        }
    };
    auto put = [&](const Raw& r, int N, __half* dst) {
        union H8 {
            uint4 v;
            __half2 h[4];
        };
        if (r.kind == 1) {
            const uint16_t* bv = (const uint16_t*) r.a;
            for (int g = 0; g < N; g += 8) {
                H8 u;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    u.h[i] = __floats2half2_rn(bf16f(bv[g + 2 * i]) * kV7RowScale, bf16f(bv[g + 2 * i + 1]) * kV7RowScale);
                *(uint4*) (dst + g) = u.v;
            }
        } else if (r.kind == 2) {
            const uint32_t sk0 = sm_e4m3[r.sc & 0xffu];
            const uint32_t sk1 = (N == 32) ? sm_e4m3[(r.sc >> 8) & 0xffu] : sk0;
            const __half2 hsk0 = *reinterpret_cast<const __half2*>(&sk0);
            const __half2 hsk1 = *reinterpret_cast<const __half2*>(&sk1);
            const uint32_t wv[4] = {r.a[0].x, r.a[0].y, r.a[0].z, r.a[0].w};
            for (int g = 0; g < N / 8; ++g) {
                const __half2 hsk = (g < 2) ? hsk0 : hsk1;
                H8 u;
                const uint32_t w = wv[g];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t p2 = sm_e2m1[(w >> (8 * i)) & 0xffu];
                    u.h[i] = __hmul2(*reinterpret_cast<const __half2*>(&p2), hsk);
                }
                *(uint4*) (dst + 8 * g) = u.v;
            }
        } else {
            for (int i = 0; i < N; i += 8) *(uint4*) (dst + i) = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    // 1. S = Q K^T over [0, n_loc) (128-row strips, 64-col passes, 8 hi + 8 lo warps)
    {
        constexpr int P1 = d / 64;
        const int steps = (n_loc + kV7KRows - 1) / kV7KRows * P1;
        const int fr = tid >> 2, fc = (tid & 3) * 16;
        const int rw_id = warp & 7;
        const bool is_lo = (warp >= 8);
        const __half* Qsrc = is_lo ? Ql : Qh;
        Raw rw;
        if (steps > 0) fetch(fr, fc, 16, rw);
        wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
        wm::fill_fragment(acc, 0.0f);
        for (int st = 0; st < steps; ++st) {
            const int r0 = st / P1 * kV7KRows, kc = st % P1 * 64;
            __syncthreads();
            put(rw, 16, Ks + fr * kV7LdK + fc);
            __syncthreads();
            if (st + 1 < steps) fetch((st + 1) / P1 * kV7KRows + fr, (st + 1) % P1 * 64 + fc, 16, rw);
            if (r0 + rw_id * 16 < n_loc) {
#pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a;
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
                    wm::load_matrix_sync(a, Qsrc + kc + kk, kV7LdQ);
                    wm::load_matrix_sync(b, Ks + rw_id * 16 * kV7LdK + kk, kV7LdK);
                    wm::mma_sync(acc, a, b, acc);
                }
            }
            if (kc == d - 64) {
                __syncthreads();
                float* Slo = reinterpret_cast<float*>(Ks);
                if (r0 + rw_id * 16 < n_loc) {
                    if (!is_lo) wm::store_matrix_sync(S + r0 + rw_id * 16, acc, kV7LdS, wm::mem_row_major);
                    else wm::store_matrix_sync(Slo + rw_id * 16, acc, 128, wm::mem_row_major);
                }
                __syncthreads();
                for (int c = lane; c < 128; c += 32)
                    if (r0 + c < n_loc) S[warp * kV7LdS + r0 + c] += Slo[warp * 128 + c];
                wm::fill_fragment(acc, 0.0f);
            }
        }
    }
    __syncthreads();
    // 2. local FP32 softmax over [0, n_loc)
    constexpr int PL = kV7Max / 32;
    const int n_pl = (n_loc + 31) / 32;
    float pv[PL];
    {
        float m = -INFINITY;
#pragma unroll
        for (int i = 0; i < PL; ++i) {
            const int j = lane + 32 * i;
            pv[i] = j < n_loc ? S[warp * kV7LdS + j] * qf[warp] : -INFINITY;
            if (i < n_pl) m = fmaxf(m, pv[i]);
        }
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < PL; ++i) {
            const int j = lane + 32 * i;
            pv[i] = j < n_loc ? expf(pv[i] - m) : 0.0f;
            if (i < n_pl) s += pv[i];
        }
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) {
            m_s[warp] = m;
            den_s[warp] = n_splits == 1 ? (s + expf(sink[hb + warp] - m)) : s;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < PL; ++i) {
        if (i < n_pl) {
            const int j = lane + 32 * i;
            const float v = pv[i] * kV7PScale;
            const __half hi = __float2half_rn(v);
            Ph[warp * kV7LdS + j] = hi;
            Pl[warp * kV7LdS + j] = __float2half_rn(v - __half2float(hi));
        }
    }
    // 3. O = P V over [0, n_loc)
    wm::fragment<wm::accumulator, 16, 16, 16, float> o[2], ol[2];
    for (int f = 0; f < 2; ++f) {
        wm::fill_fragment(o[f], 0.0f);
        wm::fill_fragment(ol[f], 0.0f);
    }
    {
        const int r = tid >> 4, v0 = (tid & 15) * 32;
        Raw rv;
        fetch(r, v0, 32, rv);
        for (int r0 = 0; r0 < n_loc; r0 += kV7RowsV) {
            __syncthreads();
            put(rv, 32, Vs + r * kV7LdQ + v0);
            __syncthreads();
            if (r0 + kV7RowsV < n_loc) fetch(r0 + kV7RowsV + r, v0, 32, rv);
#pragma unroll
            for (int rt = 0; rt < kV7RowsV; rt += 16) {
                if (r0 + rt >= n_loc) break;
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> ah, al;
                wm::load_matrix_sync(ah, Ph + r0 + rt, kV7LdS);
                wm::load_matrix_sync(al, Pl + r0 + rt, kV7LdS);
#pragma unroll
                for (int f = 0; f < 2; ++f) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> b;
                    wm::load_matrix_sync(b, Vs + rt * kV7LdQ + warp * 32 + f * 16, kV7LdQ);
                    wm::mma_sync(o[f], ah, b, o[f]);
                    wm::mma_sync(ol[f], al, b, ol[f]);
                }
            }
        }
    }
    __syncthreads();
    for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int i = 0; i < o[f].num_elements; ++i) o[f].x[i] += ol[f].x[i];
        wm::store_matrix_sync(Os + warp * 32 + f * 16, o[f], 512, wm::mem_row_major);
    }
    __syncthreads();
    if (n_splits == 1) {
        const float inv_s = 1.0f / (kV7RowScale * kV7PScale);
        for (int i = tid; i < 16 * d; i += kV7Threads) {
            const int h = i / d, c = i % d;
            out[((size_t) t * heads + hb + h) * d + c] = Os[i] * inv_s / den_s[h];
        }
    } else {
        const size_t base = (((size_t) t * n_splits + sp) * heads + hb) * d;
        const float inv_s = 1.0f / (kV7RowScale * kV7PScale);
        for (int i = tid; i < 16 * d; i += kV7Threads) part_o[base + i] = Os[i] * inv_s;
        if (tid < 16) {
            const size_t ml_idx = (((size_t) t * n_splits + sp) * heads + hb + tid) * 2;
            part_ml[ml_idx] = m_s[tid];
            part_ml[ml_idx + 1] = den_s[tid];
        }
    }
#else
    __trap();
#endif
}

__global__ void __launch_bounds__(kThreads)
reduce_v7_split_kernel(const float* __restrict__ part_o, const float* __restrict__ part_ml,
                       const float* __restrict__ sink, int heads, int n_splits, float* __restrict__ out,
                       int h_off = 0) {
    const int h = h_off + (int) blockIdx.x, t = (int) blockIdx.y;
    const int c0 = (int) threadIdx.x, c1 = c0 + 256;
    float m_all = sink[h];
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t ml_idx = (((size_t) t * n_splits + sp) * heads + h) * 2;
        const float m_sp = part_ml[ml_idx];
        const float l_sp = part_ml[ml_idx + 1];
        if (l_sp > 0.0f) m_all = fmaxf(m_all, m_sp);
    }
    float den = expf(sink[h] - m_all);
    float o0 = 0.0f, o1 = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t ml_idx = (((size_t) t * n_splits + sp) * heads + h) * 2;
        const float m_sp = part_ml[ml_idx];
        const float l_sp = part_ml[ml_idx + 1];
        if (l_sp <= 0.0f) continue;
        const float w = expf(m_sp - m_all);
        den += l_sp * w;
        const float* po = part_o + (((size_t) t * n_splits + sp) * heads + h) * 512;
        o0 += po[c0] * w;
        o1 += po[c1] * w;
    }
    const float inv_d = 1.0f / den;
    float* dst = out + ((size_t) t * heads + h) * 512;
    dst[c0] = o0 * inv_d;
    dst[c1] = o1 * inv_d;
}

// ---- Volta/Turing Single-Pass Online-Softmax mma.m8n8k4 Flash-MLA Sparse Attention (DS4_ATTN_V8) ----
// Replaces v7's 2-pass S-materialized WMMA kernel (162K SASS insns, 640-row cap) with compact online-softmax
// mma.m8n8k4 kernels (<2K SASS insns, 0 spills, no row cap, relL2 ~5e-5 < 1e-4 vs FP32 scalar oracle):
//   - sparse_attn_v8_h32_kernel: 32 heads/CTA (1x KV load per query, BK=16, 2-acc QK^T), optimal for T >= 16.
//   - sparse_attn_v8_h16_kernel: 16 heads/CTA (BK=32, 4 barriers/32 keys, 8-slice part), optimal for T = 2..15 / heads%32!=0.
// Set DS4_ATTN_V8=0 to revert to v7 for A/B comparison.
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
constexpr int kV8Ld = 520;
constexpr int kV8H32PartLd = 18;
constexpr int kV8H16PartLd = 34;
constexpr int kV8H8PartLd = 18;
constexpr float kV8RowScale = 0.0625f;
constexpr float kV8PScale = 16384.0f;
constexpr int kV8MaxSplits = strata::ds4::mla_s20::kV8MaxSplits;
constexpr size_t kV8H32Smem   = (size_t) 2 * 32 * kV8Ld * sizeof(__half) +
                                (size_t) 16 * kV8Ld * sizeof(__half) +
                                (size_t) 4 * 32 * kV8H32PartLd * sizeof(float);   // 92,416 B (2-way xor8 -> 4 slices, 0 Bar#2, 0 bank conflicts!)
constexpr size_t kV8H16Smem   = (size_t) 2 * 16 * kV8Ld * sizeof(__half) +
                                (size_t) 32 * kV8Ld * sizeof(__half) +
                                (size_t) 8 * 16 * kV8H16PartLd * sizeof(float);   // 83,968 B (0-conflict kk^32 QK^T, 0 fdiv!)
constexpr size_t kV8H8Smem    = (size_t) 2 * 8 * kV8Ld * sizeof(__half) +
                                (size_t) 16 * kV8Ld * sizeof(__half) +
                                (size_t) 4 * 8 * kV8H8PartLd * sizeof(float);     // 35,584 B (4-way in-warp xor8+xor4 -> 4 slices, 2 CTAs/SM!)
constexpr size_t kV8H32QhSmem = (size_t) 1 * 32 * kV8Ld * sizeof(__half) +
                                (size_t) 16 * kV8Ld * sizeof(__half) +
                                (size_t) 4 * 32 * kV8H32PartLd * sizeof(float);   // 59,136 B (Qh-only, -33% HMMA/LDS)
constexpr size_t kV8H16QhSmem = (size_t) 1 * 16 * kV8Ld * sizeof(__half) +
                                (size_t) 32 * kV8Ld * sizeof(__half) +
                                (size_t) 8 * 16 * kV8H16PartLd * sizeof(float);   // 67,328 B (Qh-only, -33% HMMA/LDS)
constexpr size_t kV8H8QhSmem  = (size_t) 1 * 8 * kV8Ld * sizeof(__half) +
                                (size_t) 16 * kV8Ld * sizeof(__half) +
                                (size_t) 4 * 8 * kV8H8PartLd * sizeof(float);     // 27,264 B (Qh-only, 2 CTAs/SM)

__device__ __forceinline__ float v8_ld_cg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float4 v8_ld_cg_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

// Deadlock-free last-CTA L2 merge for split-KV sparse_attn_v8 (zero spin-wait barriers; CUDA-Graph idempotent).
// Precondition: ALL CTAs for (hb, t) (including n_loc == 0 CTAs!) have written their part_o/part_ml and call this.
template <int H_BLK, int N_THREADS>
__device__ __forceinline__ void v8_fused_split_reduce(
    float* __restrict__ smem_f, const float* __restrict__ part_o, const float* __restrict__ part_ml,
    const float* __restrict__ sink, unsigned* __restrict__ split_done, float* __restrict__ out,
    int heads, int hb, int t, int n_splits) {
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        const int slot = t * (int) gridDim.x + (int) blockIdx.x;
        const unsigned prev = atomicAdd(&split_done[slot], 1u);
        if (prev + 1u == (unsigned) n_splits) {
            split_done[slot] = 0u;
            s_last = 1;
        } else {
            s_last = 0;
        }
    }
    __syncthreads();
    if (!s_last) return;

    float* s_w = smem_f;
    float* s_invd = smem_f + H_BLK * n_splits;
    if (tid < H_BLK) {
        const int h = hb + tid;
        const float sh = sink[h];
        float m_all = sh;
        for (int sp = 0; sp < n_splits; ++sp) {
            const size_t ml_idx = (((size_t) t * n_splits + sp) * heads + h) * 2;
            const float m_sp = v8_ld_cg_f32(&part_ml[ml_idx]);
            const float l_sp = v8_ld_cg_f32(&part_ml[ml_idx + 1]);
            if (l_sp > 0.0f) m_all = fmaxf(m_all, m_sp);
        }
        float den = __expf(sh - m_all);
        for (int sp = 0; sp < n_splits; ++sp) {
            const size_t ml_idx = (((size_t) t * n_splits + sp) * heads + h) * 2;
            const float m_sp = v8_ld_cg_f32(&part_ml[ml_idx]);
            const float l_sp = v8_ld_cg_f32(&part_ml[ml_idx + 1]);
            float w = 0.0f;
            if (l_sp > 0.0f) {
                w = __expf(m_sp - m_all);
                den += l_sp * w;
            }
            s_w[tid * n_splits + sp] = w;
        }
        s_invd[tid] = fast_div_pos(1.0f, den);
    }
    __syncthreads();

    constexpr int total_f4 = H_BLK * 128;
    for (int idx = tid; idx < total_f4; idx += N_THREADS) {
        const int lh = idx >> 7;
        const int c4 = idx & 127;
        const int h = hb + lh;
        const float* w_row = s_w + lh * n_splits;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            const float w = w_row[sp];
            if (w != 0.0f) {
                const float4* po4 = reinterpret_cast<const float4*>(
                    part_o + (((size_t) t * n_splits + sp) * heads + h) * 512) + c4;
                const float4 v = v8_ld_cg_f4(po4);
                a0 += v.x * w;
                a1 += v.y * w;
                a2 += v.z * w;
                a3 += v.w * w;
            }
        }
        const float inv_d = s_invd[lh];
        float4* dst4 = reinterpret_cast<float4*>(out + ((size_t) t * heads + h) * 512) + c4;
        *dst4 = make_float4(a0 * inv_d, a1 * inv_d, a2 * inv_d, a3 * inv_d);
    }
}

__device__ __forceinline__ float pow2_12_minus_e(int e) {
    const int bi = max(1, min(254, 139 - e));
    return __uint_as_float((uint32_t) bi << 23);
}

__device__ __forceinline__ uint32_t e2m1_pair_h2_scale(uint32_t byte8, __half2 h1024, __half2 hsk) {
    const uint32_t scaled = e2m1_pair_h2_mul(byte8, h1024);
    const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&scaled), hsk);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <bool kUseRows, bool kQhOnly = false>
__global__ void __launch_bounds__(512, 1)
sparse_attn_v8_h32_kernel(const float* __restrict__ q, const uint16_t* __restrict__ win,
                          const uint8_t* __restrict__ ckv_arg, const uint8_t* __restrict__ ckv_pfx_arg, int ckv_pfx_n_arg,
                          AttnCkv ckv_rows, const int* __restrict__ sel, int sel_stride, AttnRows ar,
                          const float* __restrict__ sink, int heads, float scale, int n_splits,
                          float* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_ml,
                          unsigned* __restrict__ split_done = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    constexpr int D = 512, BK = 16;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* Qh = reinterpret_cast<__half*>(smem_raw);
    __half* Ql = kQhOnly ? Qh : (Qh + 32 * kV8Ld);
    __half* KVs = kQhOnly ? (Qh + 32 * kV8Ld) : (Ql + 32 * kV8Ld);
    float* part = reinterpret_cast<float*>(KVs + BK * kV8Ld);

    __shared__ uint32_t sm_e4m3[256];
    __shared__ __align__(16) __half Ps[32][24];
    __shared__ float qf[32], m_run[32], den[32], ts[32];
    __shared__ int tile_sel[2][BK];

    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int k_row = lane & 3, col4 = ((lane >> 4) & 1) * 4;
    const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1), c_col = 2 * ((lane >> 1) & 1);
    const int hb = (int) blockIdx.x * 32, t = (int) blockIdx.y, sp = (int) blockIdx.z;

    int n_win, n_sel, w0;
    attn_rows_at(ar, t, w0, n_win, n_sel);
    const int total = n_win + n_sel;
    int r_beg = 0, r_end = 0;
    strata::ds4::mla_s20::v8_split_range(total, BK, n_splits, sp, r_beg, r_end);
    const int n_loc = r_end - r_beg;

    if (n_loc == 0) {
        if (n_splits == 1) {
            for (int i = tid; i < 32 * D; i += 512)
                out[((size_t) t * heads + hb + i / D) * D + (i % D)] = 0.0f;
            return;
        }
        if (tid < 32) {
            const size_t ml_idx = (((size_t) t * n_splits + sp) * heads + hb + tid) * 2;
            part_ml[ml_idx] = -INFINITY;
            part_ml[ml_idx + 1] = 0.0f;
        }
    } else {

    if (tid < 256) {
        const __half2 s = __float2half2_rn(e4m3_value((uint8_t) tid));
        sm_e4m3[tid] = *reinterpret_cast<const uint32_t*>(&s);
    }

    // Load 32 heads of Q into Qh + Ql (16 threads/head = 512 threads)
    {
        const int h = tid >> 4, l16 = tid & 15;
        const float* qr = q + ((size_t) t * heads + hb + h) * D;
        float a = 0.0f;
        float4 fv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            fv[i] = *reinterpret_cast<const float4*>(qr + i * 64 + l16 * 4);
            a = fmaxf(a, fmaxf(fmaxf(fabsf(fv[i].x), fabsf(fv[i].y)), fmaxf(fabsf(fv[i].z), fabsf(fv[i].w))));
        }
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
        const int e = a > 0.0f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
        const float up = pow2_12_minus_e(e);
        if (l16 == 0) {
            qf[h] = fast_div_pos(scale, up * kV8RowScale);
            m_run[h] = -INFINITY;
            den[h] = 0.0f;
        }
        __half* qdh = Qh + h * kV8Ld;
        __half* qdl = Ql + h * kV8Ld;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = i * 64 + l16 * 4;
            const float x0 = fv[i].x * up, x1 = fv[i].y * up, x2 = fv[i].z * up, x3 = fv[i].w * up;
            const __half2 hi0 = __floats2half2_rn(x0, x1), hi1 = __floats2half2_rn(x2, x3);
            *reinterpret_cast<__half2*>(qdh + c) = hi0;
            *reinterpret_cast<__half2*>(qdh + c + 2) = hi1;
            if constexpr (!kQhOnly) {
                const float2 f0 = __half22float2(hi0), f1 = __half22float2(hi1);
                *reinterpret_cast<__half2*>(qdl + c) = __floats2half2_rn(x0 - f0.x, x1 - f0.y);
                *reinterpret_cast<__half2*>(qdl + c + 2) = __floats2half2_rn(x2 - f1.x, x3 - f1.y);
            }
        }
    }

    const uint16_t* wbase = win + (size_t) w0 * D;
    const uint8_t* ckv = kUseRows ? (const uint8_t*) ckv_rows.ckv[t] : ckv_arg;
    const uint8_t* ckv_pfx = kUseRows ? (const uint8_t*) ckv_rows.pfx[t] : ckv_pfx_arg;
    const int ckv_pfx_n = kUseRows ? (ckv_pfx != nullptr ? ckv_rows.pfx_n[t] : 0) : ckv_pfx_n_arg;
    const int* sl = sel + (size_t) t * sel_stride;
    constexpr size_t crow = kv_row_bytes(kKvFp4, D);

    // QK^T: 4 head-groups (8h) x 4 d-slices (128d), qp>>1 splits 128d into 2x64d + in-warp xor 8 (ZERO Bar #2,
    // -50% STS, ZERO RMW LDS!), qp&1 splits keys [0..7]/[8..15] with kk^32 bank-swizzle (0-conflict 32-bank LDS!).
    const int wp_hg = wp >> 2, wp_d4 = wp & 3;
    const int qk_h0 = wp_hg * 8, qk_k0 = (qp & 1) * 8, qk_d0 = wp_d4 * 128 + (qp >> 1) * 64;
    const int qk_swz = (qp & 1) << 5;

    const int pv_h16 = wp >> 3, pv_w8 = wp & 7;
    const int pv_h0 = pv_h16 * 16 + (qp >> 1) * 8;
    const int pv_c0 = pv_w8 * 64 + (qp & 1) * 8;
    const int pv_hA = pv_h0 + c_row, pv_hB = pv_h0 + c_row + 2;

    M8N8K4Acc o[4];
#pragma unroll
    for (int f = 0; f < 4; ++f) o[f].zero();

    const int sr = tid >> 5, seg = tid & 31;
    const __half2 h1024 = __float2half2_rn(1024.0f);
    struct Raw16 { uint4 a[2]; uint32_t sc; int kind; };
    auto load_sel = [&](int t0, int nt, int sbuf) {
        if (tid < nt) {
            const int jg = r_beg + t0 + tid;
            tile_sel[sbuf][tid] = (jg >= n_win) ? sl[jg - n_win] : -1;
        }
    };
    auto fetch16 = [&](int t0, int nt, int sbuf, Raw16& r) {
        if (sr >= nt) { r.kind = 0; return; }
        const int jg = r_beg + t0 + sr;
        if (jg < n_win) {
            const uint4* src = reinterpret_cast<const uint4*>(wbase + (size_t) jg * D + seg * 16);
            r.kind = 1;
            r.a[0] = ld_cs_u4(src + 0);
            r.a[1] = ld_cs_u4(src + 1);
        } else {
            const uint8_t* rr = kv_row_ptr(ckv, ckv_pfx, ckv_pfx_n, tile_sel[sbuf][sr], crow);
            r.kind = 2;
            const uint2 c2 = ld_cs_u2(rr + seg * 8);
            r.a[0].x = c2.x;
            r.a[0].y = c2.y;
            r.sc = ld_cs_u8(rr + 256 + seg);
        }
    };
    auto store16 = [&](const Raw16& r) {
        __half* dst = KVs + sr * kV8Ld + seg * 16;
        if (r.kind == 1) {
            const uint16_t* bv = reinterpret_cast<const uint16_t*>(r.a);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                __half2 h[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    h[i] = __floats2half2_rn(bf16f(bv[g * 8 + 2 * i]) * kV8RowScale,
                                             bf16f(bv[g * 8 + 2 * i + 1]) * kV8RowScale);
                *reinterpret_cast<uint4*>(dst + g * 8) = *reinterpret_cast<const uint4*>(h);
            }
        } else if (r.kind == 2) {
            const uint32_t sk = sm_e4m3[r.sc & 0xffu];
            const __half2 hsk = *reinterpret_cast<const __half2*>(&sk);
            const uint32_t wv[2] = {r.a[0].x, r.a[0].y};
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t w = wv[g];
                *reinterpret_cast<uint4*>(dst + g * 8) = make_uint4(
                    e2m1_pair_h2_scale(w, h1024, hsk), e2m1_pair_h2_scale(w >> 8, h1024, hsk),
                    e2m1_pair_h2_scale(w >> 16, h1024, hsk), e2m1_pair_h2_scale(w >> 24, h1024, hsk));
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst + 0) = z;
            *reinterpret_cast<uint4*>(dst + 8) = z;
        }
    };

    int sbuf = 0;
    load_sel(0, min(BK, n_loc), 0);
    __syncthreads();
    Raw16 cur;
    fetch16(0, min(BK, n_loc), 0, cur);

    for (int t0 = 0; t0 < n_loc; t0 += BK) {
        const int nt = min(BK, n_loc - t0);
        const int nbuf = sbuf ^ 1;
        store16(cur);
        if (t0 + BK < n_loc) load_sel(t0 + BK, min(BK, n_loc - (t0 + BK)), nbuf);
        __syncthreads();
        if (t0 + BK < n_loc) fetch16(t0 + BK, min(BK, n_loc - (t0 + BK)), nbuf, cur);
        sbuf = nbuf;

        // Phase 1: QK^T (2-way in-warp xor8 + kk^32 bank-conflict-free LDS, ZERO Bar #2!)
        {
            M8N8K4Acc sh, sl_acc;
            sh.zero();
            if constexpr (!kQhOnly) sl_acc.zero();
            const __half* qha = Qh + (qk_h0 + j) * kV8Ld + qk_d0;
            const __half* qla = Ql + (qk_h0 + j) * kV8Ld + qk_d0;
            const __half* kb = KVs + (qk_k0 + j) * kV8Ld + qk_d0;
#pragma unroll
            for (int kk = 0; kk < 64; kk += 8) {
                const int kc = kk ^ qk_swz;
                const uint4 kv = *reinterpret_cast<const uint4*>(kb + kc);
                const uint4 qhv = *reinterpret_cast<const uint4*>(qha + kc);
                sh.mma_rc(qhv.x, qhv.y, kv.x, kv.y);
                sh.mma_rc(qhv.z, qhv.w, kv.z, kv.w);
                if constexpr (!kQhOnly) {
                    const uint4 qlv = *reinterpret_cast<const uint4*>(qla + kc);
                    sl_acc.mma_rc(qlv.x, qlv.y, kv.x, kv.y);
                    sl_acc.mma_rc(qlv.z, qlv.w, kv.z, kv.w);
                }
            }
            float v0 = sh.v0, v1 = sh.v1, v2 = sh.v2, v3 = sh.v3;
            float v4 = sh.v4, v5 = sh.v5, v6 = sh.v6, v7 = sh.v7;
            if constexpr (!kQhOnly) {
                v0 += sl_acc.v0; v1 += sl_acc.v1; v2 += sl_acc.v2; v3 += sl_acc.v3;
                v4 += sl_acc.v4; v5 += sl_acc.v5; v6 += sl_acc.v6; v7 += sl_acc.v7;
            }
            v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
            v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
            v3 += __shfl_xor_sync(0xffffffffu, v3, 8);
            v4 += __shfl_xor_sync(0xffffffffu, v4, 8);
            v5 += __shfl_xor_sync(0xffffffffu, v5, 8);
            v6 += __shfl_xor_sync(0xffffffffu, v6, 8);
            v7 += __shfl_xor_sync(0xffffffffu, v7, 8);
            if (qp < 2) {
                float* pw = part + wp_d4 * (32 * kV8H32PartLd);
                const int r0 = qk_h0 + c_row, k0 = qk_k0 + c_col;
                pw[(r0 + 0) * kV8H32PartLd + (k0 + 0)] = v0;
                pw[(r0 + 0) * kV8H32PartLd + (k0 + 1)] = v1;
                pw[(r0 + 2) * kV8H32PartLd + (k0 + 0)] = v2;
                pw[(r0 + 2) * kV8H32PartLd + (k0 + 1)] = v3;
                pw[(r0 + 0) * kV8H32PartLd + (k0 + 4)] = v4;
                pw[(r0 + 0) * kV8H32PartLd + (k0 + 5)] = v5;
                pw[(r0 + 2) * kV8H32PartLd + (k0 + 4)] = v6;
                pw[(r0 + 2) * kV8H32PartLd + (k0 + 5)] = v7;
            }
        }
        __syncthreads();

        // Phase 2: Reduce 4 d-slices + Online Softmax (2 heads/warp -> all 32 heads in 1 step)
        {
            const int h = 2 * wp + (lane >> 4), k = lane & 15;
            const float sv = part[0 * (32 * kV8H32PartLd) + h * kV8H32PartLd + k]
                           + part[1 * (32 * kV8H32PartLd) + h * kV8H32PartLd + k]
                           + part[2 * (32 * kV8H32PartLd) + h * kV8H32PartLd + k]
                           + part[3 * (32 * kV8H32PartLd) + h * kV8H32PartLd + k];
            const float logit = (k < nt) ? (sv * qf[h]) : -INFINITY;
            float m = logit;
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            const float mo = m_run[h];
            const float mn = fmaxf(mo, m);
            const float p_val = (k < nt && isfinite(logit)) ? __expf(logit - mn) : 0.0f;
            Ps[h][k] = __float2half_rn(p_val * kV8PScale);
            float lsum = p_val;
            lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
            lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
            lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
            lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
            if (k == 0) {
                const float alpha = (mo > -INFINITY && isfinite(mn)) ? __expf(mo - mn) : 0.0f;
                ts[h] = alpha;
                den[h] = den[h] * alpha + lsum;
                m_run[h] = mn;
            }
        }
        __syncthreads();

        // Phase 3: Rescale O + PV (4 Acc8 x 4 k-steps)
        {
            const float alphaA = ts[pv_hA], alphaB = ts[pv_hB];
#pragma unroll
            for (int f = 0; f < 4; ++f) o[f].rescale(alphaA, alphaB);
            const __half* p_row = &Ps[pv_h0 + j][0];
#pragma unroll
            for (int kk = 0; kk < BK; kk += 4) {
                const uint2 pa = *reinterpret_cast<const uint2*>(p_row + kk);
                const __half* v_row = KVs + (kk + k_row) * kV8Ld + pv_c0 + col4;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const uint2 vb = *reinterpret_cast<const uint2*>(v_row + f * 16);
                    o[f].mma_rr(pa.x, pa.y, vb.x, vb.y);
                }
            }
        }
        __syncthreads();
    }

    const float inv_s = 1.0f / (kV8RowScale * kV8PScale);
    if (n_splits == 1) {
        const float dvA = fast_div_pos(inv_s, den[pv_hA] + __expf(sink[hb + pv_hA] - m_run[pv_hA]));
        const float dvB = fast_div_pos(inv_s, den[pv_hB] + __expf(sink[hb + pv_hB] - m_run[pv_hB]));
        float* oA = out + ((size_t) t * heads + hb + pv_hA) * D + pv_c0 + c_col;
        float* oB = out + ((size_t) t * heads + hb + pv_hB) * D + pv_c0 + c_col;
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            oA[f * 16 + 0] = o[f].v0 * dvA;
            oA[f * 16 + 1] = o[f].v1 * dvA;
            oB[f * 16 + 0] = o[f].v2 * dvB;
            oB[f * 16 + 1] = o[f].v3 * dvB;
            oA[f * 16 + 4] = o[f].v4 * dvA;
            oA[f * 16 + 5] = o[f].v5 * dvA;
            oB[f * 16 + 4] = o[f].v6 * dvB;
            oB[f * 16 + 5] = o[f].v7 * dvB;
        }
    } else {
        const size_t baseA = (((size_t) t * n_splits + sp) * heads + hb + pv_hA) * D + pv_c0 + c_col;
        const size_t baseB = (((size_t) t * n_splits + sp) * heads + hb + pv_hB) * D + pv_c0 + c_col;
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            part_o[baseA + f * 16 + 0] = o[f].v0 * inv_s;
            part_o[baseA + f * 16 + 1] = o[f].v1 * inv_s;
            part_o[baseB + f * 16 + 0] = o[f].v2 * inv_s;
            part_o[baseB + f * 16 + 1] = o[f].v3 * inv_s;
            part_o[baseA + f * 16 + 4] = o[f].v4 * inv_s;
            part_o[baseA + f * 16 + 5] = o[f].v5 * inv_s;
            part_o[baseB + f * 16 + 4] = o[f].v6 * inv_s;
            part_o[baseB + f * 16 + 5] = o[f].v7 * inv_s;
        }
        if (tid < 32) {
            const size_t ml_idx = (((size_t) t * n_splits + sp) * heads + hb + tid) * 2;
            part_ml[ml_idx] = m_run[tid];
            part_ml[ml_idx + 1] = den[tid];
        }
    }
    }
    if (n_splits > 1 && split_done != nullptr) {
        v8_fused_split_reduce<32, 512>(reinterpret_cast<float*>(smem_raw), part_o, part_ml, sink, split_done, out,
                                       heads, hb, t, n_splits);
    }
#else
    (void) q; (void) win; (void) ckv_arg; (void) ckv_pfx_arg; (void) ckv_pfx_n_arg; (void) ckv_rows;
    (void) sel; (void) sel_stride; (void) ar; (void) sink; (void) heads; (void) scale; (void) n_splits;
    (void) out; (void) part_o; (void) part_ml; (void) split_done;
#endif
}

template <bool kUseRows, bool kQhOnly = false>
__global__ void __launch_bounds__(512, 1)
sparse_attn_v8_h16_kernel(const float* __restrict__ q, const uint16_t* __restrict__ win,
                          const uint8_t* __restrict__ ckv_arg, const uint8_t* __restrict__ ckv_pfx_arg, int ckv_pfx_n_arg,
                          AttnCkv ckv_rows, const int* __restrict__ sel, int sel_stride, AttnRows ar,
                          const float* __restrict__ sink, int heads, float scale, int n_splits,
                          float* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_ml,
                          unsigned* __restrict__ split_done = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    constexpr int D = 512, BK = 32;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* Qh = reinterpret_cast<__half*>(smem_raw);
    __half* Ql = kQhOnly ? Qh : (Qh + 16 * kV8Ld);
    __half* KVs = kQhOnly ? (Qh + 16 * kV8Ld) : (Ql + 16 * kV8Ld);
    float* part = reinterpret_cast<float*>(KVs + BK * kV8Ld);

    __shared__ uint32_t sm_e4m3[256];
    __shared__ __align__(16) __half Ps[16][36];
    __shared__ float qf[16], m_run[16], den[16], ts[16];
    __shared__ int tile_sel[2][BK];

    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int k_row = lane & 3, col4 = ((lane >> 4) & 1) * 4;
    const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1), c_col = 2 * ((lane >> 1) & 1);
    const int hb = (int) blockIdx.x * 16, t = (int) blockIdx.y, sp = (int) blockIdx.z;

    int n_win, n_sel, w0;
    attn_rows_at(ar, t, w0, n_win, n_sel);
    const int total = n_win + n_sel;
    int r_beg = 0, r_end = 0;
    strata::ds4::mla_s20::v8_split_range(total, BK, n_splits, sp, r_beg, r_end);
    const int n_loc = r_end - r_beg;

    if (n_loc == 0) {
        if (n_splits == 1) {
            for (int i = tid; i < 16 * D; i += 512)
                out[((size_t) t * heads + hb + i / D) * D + (i % D)] = 0.0f;
            return;
        }
        if (tid < 16) {
            const size_t ml_idx = (((size_t) t * n_splits + sp) * heads + hb + tid) * 2;
            part_ml[ml_idx] = -INFINITY;
            part_ml[ml_idx + 1] = 0.0f;
        }
    } else {

    if (tid < 256) {
        const __half2 s = __float2half2_rn(e4m3_value((uint8_t) tid));
        sm_e4m3[tid] = *reinterpret_cast<const uint32_t*>(&s);
    }

    // Load 16 heads of Q into Qh (+ Ql unless kQhOnly) (32 threads/head = 512 threads)
    {
        const int h = wp, l32 = lane;
        const float* qr = q + ((size_t) t * heads + hb + h) * D;
        float a = 0.0f;
        float4 fv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            fv[i] = *reinterpret_cast<const float4*>(qr + i * 128 + l32 * 4);
            a = fmaxf(a, fmaxf(fmaxf(fabsf(fv[i].x), fabsf(fv[i].y)), fmaxf(fabsf(fv[i].z), fabsf(fv[i].w))));
        }
        a = warp_max(a);
        const int e = a > 0.0f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
        const float up = pow2_12_minus_e(e);
        if (l32 == 0) {
            qf[h] = fast_div_pos(scale, up * kV8RowScale);
            m_run[h] = -INFINITY;
            den[h] = 0.0f;
        }
        __half* qdh = Qh + h * kV8Ld;
        __half* qdl = Ql + h * kV8Ld;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = i * 128 + l32 * 4;
            const float x0 = fv[i].x * up, x1 = fv[i].y * up, x2 = fv[i].z * up, x3 = fv[i].w * up;
            const __half2 hi0 = __floats2half2_rn(x0, x1), hi1 = __floats2half2_rn(x2, x3);
            *reinterpret_cast<__half2*>(qdh + c) = hi0;
            *reinterpret_cast<__half2*>(qdh + c + 2) = hi1;
            if constexpr (!kQhOnly) {
                const float2 f0 = __half22float2(hi0), f1 = __half22float2(hi1);
                *reinterpret_cast<__half2*>(qdl + c) = __floats2half2_rn(x0 - f0.x, x1 - f0.y);
                *reinterpret_cast<__half2*>(qdl + c + 2) = __floats2half2_rn(x2 - f1.x, x3 - f1.y);
            }
        }
    }

    const uint16_t* wbase = win + (size_t) w0 * D;
    const uint8_t* ckv = kUseRows ? (const uint8_t*) ckv_rows.ckv[t] : ckv_arg;
    const uint8_t* ckv_pfx = kUseRows ? (const uint8_t*) ckv_rows.pfx[t] : ckv_pfx_arg;
    const int ckv_pfx_n = kUseRows ? (ckv_pfx != nullptr ? ckv_rows.pfx_n[t] : 0) : ckv_pfx_n_arg;
    const int* sl = sel + (size_t) t * sel_stride;
    constexpr size_t crow = kv_row_bytes(kKvFp4, D);

    // QK^T: 2 (k0..15 / k16..31) x 8 (d=64 dims/warp) + kk^32 bank-swizzle (0-conflict 32-bank KVs LDS!)
    const int wp_k16 = wp >> 3, wp_d8 = wp & 7;
    const int qk_h0 = (qp >> 1) * 8, qk_k0 = wp_k16 * 16 + (qp & 1) * 8, qk_d0 = wp_d8 * 64;
    const int qk_swz = (qp & 1) << 5;

    // PV: 16 warps x 32 cols/warp (2 Acc8/thread)
    const int pv_h0 = (qp >> 1) * 8, pv_c0 = wp * 32 + (qp & 1) * 8;
    const int pv_hA = pv_h0 + c_row, pv_hB = pv_h0 + c_row + 2;

    M8N8K4Acc o[2];
    o[0].zero();
    o[1].zero();

    // Stage 32 rows across 512 threads = 16 threads/row (32 dims/thread = 1 uint4 FP4 + 1 u16 scale OR 4 uint4 BF16)
    const int sr = tid >> 4, seg = tid & 15;
    const __half2 h1024 = __float2half2_rn(1024.0f);
    struct Raw32 { uint4 a[4]; uint32_t sc16; int kind; };
    auto load_sel = [&](int t0, int nt, int sbuf) {
        if (tid < nt) {
            const int jg = r_beg + t0 + tid;
            tile_sel[sbuf][tid] = (jg >= n_win) ? sl[jg - n_win] : -1;
        }
    };
    auto fetch32 = [&](int t0, int nt, int sbuf, Raw32& r) {
        if (sr >= nt) { r.kind = 0; return; }
        const int jg = r_beg + t0 + sr;
        if (jg < n_win) {
            const uint4* src = reinterpret_cast<const uint4*>(wbase + (size_t) jg * D + seg * 32);
            r.kind = 1;
            r.a[0] = ld_cs_u4(src + 0);
            r.a[1] = ld_cs_u4(src + 1);
            r.a[2] = ld_cs_u4(src + 2);
            r.a[3] = ld_cs_u4(src + 3);
        } else {
            const uint8_t* rr = kv_row_ptr(ckv, ckv_pfx, ckv_pfx_n, tile_sel[sbuf][sr], crow);
            r.kind = 2;
            r.a[0] = ld_cs_u4(rr + seg * 16);
            r.sc16 = ld_cs_u16(rr + 256 + seg * 2);
        }
    };
    auto store32 = [&](const Raw32& r) {
        __half* dst = KVs + sr * kV8Ld + seg * 32;
        if (r.kind == 1) {
            const uint16_t* bv = reinterpret_cast<const uint16_t*>(r.a);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                __half2 h[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    h[i] = __floats2half2_rn(bf16f(bv[g * 8 + 2 * i]) * kV8RowScale,
                                             bf16f(bv[g * 8 + 2 * i + 1]) * kV8RowScale);
                *reinterpret_cast<uint4*>(dst + g * 8) = *reinterpret_cast<const uint4*>(h);
            }
        } else if (r.kind == 2) {
            const uint32_t sk0 = sm_e4m3[r.sc16 & 0xffu];
            const uint32_t sk1 = sm_e4m3[(r.sc16 >> 8) & 0xffu];
            const __half2 hsk0 = *reinterpret_cast<const __half2*>(&sk0);
            const __half2 hsk1 = *reinterpret_cast<const __half2*>(&sk1);
            const uint32_t wv[4] = {r.a[0].x, r.a[0].y, r.a[0].z, r.a[0].w};
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t w = wv[g];
                const __half2 hsk = (g < 2) ? hsk0 : hsk1;
                *reinterpret_cast<uint4*>(dst + g * 8) = make_uint4(
                    e2m1_pair_h2_scale(w, h1024, hsk), e2m1_pair_h2_scale(w >> 8, h1024, hsk),
                    e2m1_pair_h2_scale(w >> 16, h1024, hsk), e2m1_pair_h2_scale(w >> 24, h1024, hsk));
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int g = 0; g < 4; ++g) *reinterpret_cast<uint4*>(dst + g * 8) = z;
        }
    };

    int sbuf = 0;
    load_sel(0, min(BK, n_loc), 0);
    __syncthreads();
    Raw32 cur;
    fetch32(0, min(BK, n_loc), 0, cur);

    for (int t0 = 0; t0 < n_loc; t0 += BK) {
        const int nt = min(BK, n_loc - t0);
        const int nbuf = sbuf ^ 1;
        store32(cur);
        if (t0 + BK < n_loc) load_sel(t0 + BK, min(BK, n_loc - (t0 + BK)), nbuf);
        __syncthreads();
        if (t0 + BK < n_loc) fetch32(t0 + BK, min(BK, n_loc - (t0 + BK)), nbuf, cur);
        sbuf = nbuf;

        // Phase 1: QK^T (kk^32 bank-conflict-free LDS, 4 barriers total per 32-key tile!)
        {
            M8N8K4Acc sh, sl_acc;
            sh.zero();
            if constexpr (!kQhOnly) sl_acc.zero();
            const __half* qha = Qh + (qk_h0 + j) * kV8Ld + qk_d0;
            const __half* qla = Ql + (qk_h0 + j) * kV8Ld + qk_d0;
            const __half* kb = KVs + (qk_k0 + j) * kV8Ld + qk_d0;
#pragma unroll
            for (int kk = 0; kk < 64; kk += 8) {
                const int kc = kk ^ qk_swz;
                const uint4 kv = *reinterpret_cast<const uint4*>(kb + kc);
                const uint4 qhv = *reinterpret_cast<const uint4*>(qha + kc);
                sh.mma_rc(qhv.x, qhv.y, kv.x, kv.y);
                sh.mma_rc(qhv.z, qhv.w, kv.z, kv.w);
                if constexpr (!kQhOnly) {
                    const uint4 qlv = *reinterpret_cast<const uint4*>(qla + kc);
                    sl_acc.mma_rc(qlv.x, qlv.y, kv.x, kv.y);
                    sl_acc.mma_rc(qlv.z, qlv.w, kv.z, kv.w);
                }
            }
            float* pw = part + wp_d8 * (16 * kV8H16PartLd);
            const int r0 = qk_h0 + c_row, k0 = qk_k0 + c_col;
            float p0 = sh.v0, p1 = sh.v1, p2 = sh.v2, p3 = sh.v3;
            float p4 = sh.v4, p5 = sh.v5, p6 = sh.v6, p7 = sh.v7;
            if constexpr (!kQhOnly) {
                p0 += sl_acc.v0; p1 += sl_acc.v1; p2 += sl_acc.v2; p3 += sl_acc.v3;
                p4 += sl_acc.v4; p5 += sl_acc.v5; p6 += sl_acc.v6; p7 += sl_acc.v7;
            }
            pw[(r0 + 0) * kV8H16PartLd + (k0 + 0)] = p0;
            pw[(r0 + 0) * kV8H16PartLd + (k0 + 1)] = p1;
            pw[(r0 + 2) * kV8H16PartLd + (k0 + 0)] = p2;
            pw[(r0 + 2) * kV8H16PartLd + (k0 + 1)] = p3;
            pw[(r0 + 0) * kV8H16PartLd + (k0 + 4)] = p4;
            pw[(r0 + 0) * kV8H16PartLd + (k0 + 5)] = p5;
            pw[(r0 + 2) * kV8H16PartLd + (k0 + 4)] = p6;
            pw[(r0 + 2) * kV8H16PartLd + (k0 + 5)] = p7;
        }
        __syncthreads();

        // Phase 2: Online Softmax (1 warp/head, 32 lanes = all 32 keys!)
        {
            const int h = wp, k = lane;
            float sv = 0.0f;
#pragma unroll
            for (int ds = 0; ds < 8; ++ds) sv += part[ds * (16 * kV8H16PartLd) + h * kV8H16PartLd + k];
            const float logit = (k < nt) ? (sv * qf[h]) : -INFINITY;
            const float m = warp_max(logit);
            const float mo = m_run[h];
            const float mn = fmaxf(mo, m);
            const float p_val = (k < nt && isfinite(logit)) ? __expf(logit - mn) : 0.0f;
            Ps[h][k] = __float2half_rn(p_val * kV8PScale);
            const float lsum = warp_sum(p_val);
            if (k == 0) {
                const float alpha = (mo > -INFINITY && isfinite(mn)) ? __expf(mo - mn) : 0.0f;
                ts[h] = alpha;
                den[h] = den[h] * alpha + lsum;
                m_run[h] = mn;
            }
        }
        __syncthreads();

        // Phase 3: Rescale O + PV (2 Acc8 x 8 k-steps)
        {
            const float alphaA = ts[pv_hA], alphaB = ts[pv_hB];
            o[0].rescale(alphaA, alphaB);
            o[1].rescale(alphaA, alphaB);
            const __half* p_row = &Ps[pv_h0 + j][0];
#pragma unroll
            for (int kk = 0; kk < BK; kk += 4) {
                const uint2 pa = *reinterpret_cast<const uint2*>(p_row + kk);
                const __half* v_row = KVs + (kk + k_row) * kV8Ld + pv_c0 + col4;
                const uint2 vb0 = *reinterpret_cast<const uint2*>(v_row + 0);
                const uint2 vb1 = *reinterpret_cast<const uint2*>(v_row + 16);
                o[0].mma_rr(pa.x, pa.y, vb0.x, vb0.y);
                o[1].mma_rr(pa.x, pa.y, vb1.x, vb1.y);
            }
        }
        __syncthreads();
    }

    const float inv_s = 1.0f / (kV8RowScale * kV8PScale);
    if (n_splits == 1) {
        const float dvA = fast_div_pos(inv_s, den[pv_hA] + __expf(sink[hb + pv_hA] - m_run[pv_hA]));
        const float dvB = fast_div_pos(inv_s, den[pv_hB] + __expf(sink[hb + pv_hB] - m_run[pv_hB]));
        float* oA = out + ((size_t) t * heads + hb + pv_hA) * D + pv_c0 + c_col;
        float* oB = out + ((size_t) t * heads + hb + pv_hB) * D + pv_c0 + c_col;
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            oA[f * 16 + 0] = o[f].v0 * dvA;
            oA[f * 16 + 1] = o[f].v1 * dvA;
            oB[f * 16 + 0] = o[f].v2 * dvB;
            oB[f * 16 + 1] = o[f].v3 * dvB;
            oA[f * 16 + 4] = o[f].v4 * dvA;
            oA[f * 16 + 5] = o[f].v5 * dvA;
            oB[f * 16 + 4] = o[f].v6 * dvB;
            oB[f * 16 + 5] = o[f].v7 * dvB;
        }
    } else {
        const size_t baseA = (((size_t) t * n_splits + sp) * heads + hb + pv_hA) * D + pv_c0 + c_col;
        const size_t baseB = (((size_t) t * n_splits + sp) * heads + hb + pv_hB) * D + pv_c0 + c_col;
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            part_o[baseA + f * 16 + 0] = o[f].v0 * inv_s;
            part_o[baseA + f * 16 + 1] = o[f].v1 * inv_s;
            part_o[baseB + f * 16 + 0] = o[f].v2 * inv_s;
            part_o[baseB + f * 16 + 1] = o[f].v3 * inv_s;
            part_o[baseA + f * 16 + 4] = o[f].v4 * inv_s;
            part_o[baseA + f * 16 + 5] = o[f].v5 * inv_s;
            part_o[baseB + f * 16 + 4] = o[f].v6 * inv_s;
            part_o[baseB + f * 16 + 5] = o[f].v7 * inv_s;
        }
        if (tid < 16) {
            const size_t ml_idx = (((size_t) t * n_splits + sp) * heads + hb + tid) * 2;
            part_ml[ml_idx] = m_run[tid];
            part_ml[ml_idx + 1] = den[tid];
        }
    }
    }
    if (n_splits > 1 && split_done != nullptr) {
        v8_fused_split_reduce<16, 512>(reinterpret_cast<float*>(smem_raw), part_o, part_ml, sink, split_done, out,
                                       heads, hb, t, n_splits);
    }
#else
    (void) q; (void) win; (void) ckv_arg; (void) ckv_pfx_arg; (void) ckv_pfx_n_arg; (void) ckv_rows;
    (void) sel; (void) sel_stride; (void) ar; (void) sink; (void) heads; (void) scale; (void) n_splits;
    (void) out; (void) part_o; (void) part_ml; (void) split_done;
#endif
}

// Volta/Turing 8-head online-softmax mma.m8n8k4 Flash-MLA Sparse Attention (T=1..6 high-split-K decode & --tp 8).
// 256 threads (8 warps), BK=16, 37.2 KiB total SMEM -> 2 CTAs/SM (160 CTAs on 80-SM V100!), 0 dead splits, 0 spills.
template <bool kUseRows, bool kQhOnly = false>
__global__ void __launch_bounds__(256, 2)
sparse_attn_v8_h8_kernel(const float* __restrict__ q, const uint16_t* __restrict__ win,
                         const uint8_t* __restrict__ ckv_arg, const uint8_t* __restrict__ ckv_pfx_arg, int ckv_pfx_n_arg,
                         AttnCkv ckv_rows, const int* __restrict__ sel, int sel_stride, AttnRows ar,
                         const float* __restrict__ sink, int heads, float scale, int n_splits,
                         float* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_ml,
                         unsigned* __restrict__ split_done = nullptr, int h_off = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    constexpr int D = 512, BK = 16;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* Qh = reinterpret_cast<__half*>(smem_raw);
    __half* Ql = kQhOnly ? Qh : (Qh + 8 * kV8Ld);
    __half* KVs = kQhOnly ? (Qh + 8 * kV8Ld) : (Ql + 8 * kV8Ld);
    float* part = reinterpret_cast<float*>(KVs + BK * kV8Ld);

    __shared__ uint32_t sm_e4m3[256];
    __shared__ __align__(16) __half Ps[8][24];
    __shared__ float qf[8], m_run[8], den[8], ts[8];
    __shared__ int tile_sel[2][BK];

    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int k_row = lane & 3, col4 = ((lane >> 4) & 1) * 4;
    const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1), c_col = 2 * ((lane >> 1) & 1);
    const int hb = h_off + (int) blockIdx.x * 8, t = (int) blockIdx.y, sp = (int) blockIdx.z;

    int n_win, n_sel, w0;
    attn_rows_at(ar, t, w0, n_win, n_sel);
    const int total = n_win + n_sel;
    int r_beg = 0, r_end = 0;
    strata::ds4::mla_s20::v8_split_range(total, BK, n_splits, sp, r_beg, r_end);
    const int n_loc = r_end - r_beg;

    if (n_loc == 0) {
        if (n_splits == 1) {
            for (int i = tid; i < 8 * D; i += 256)
                out[((size_t) t * heads + hb + i / D) * D + (i % D)] = 0.0f;
            return;
        }
        if (tid < 8) {
            const size_t ml_idx = (((size_t) t * n_splits + sp) * heads + hb + tid) * 2;
            part_ml[ml_idx] = -INFINITY;
            part_ml[ml_idx + 1] = 0.0f;
        }
    } else {

    {
        const __half2 s = __float2half2_rn(e4m3_value((uint8_t) tid));
        sm_e4m3[tid] = *reinterpret_cast<const uint32_t*>(&s);
    }

    // Load 8 heads of Q into Qh (+ Ql unless kQhOnly) (1 warp/head = 256 threads)
    {
        const int h = wp, l32 = lane;
        const float* qr = q + ((size_t) t * heads + hb + h) * D;
        float a = 0.0f;
        float4 fv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            fv[i] = *reinterpret_cast<const float4*>(qr + i * 128 + l32 * 4);
            a = fmaxf(a, fmaxf(fmaxf(fabsf(fv[i].x), fabsf(fv[i].y)), fmaxf(fabsf(fv[i].z), fabsf(fv[i].w))));
        }
        a = warp_max(a);
        const int e = a > 0.0f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
        const float up = pow2_12_minus_e(e);
        if (l32 == 0) {
            qf[h] = fast_div_pos(scale, up * kV8RowScale);
            m_run[h] = -INFINITY;
            den[h] = 0.0f;
        }
        __half* qdh = Qh + h * kV8Ld;
        __half* qdl = Ql + h * kV8Ld;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = i * 128 + l32 * 4;
            const float x0 = fv[i].x * up, x1 = fv[i].y * up, x2 = fv[i].z * up, x3 = fv[i].w * up;
            const __half2 hi0 = __floats2half2_rn(x0, x1), hi1 = __floats2half2_rn(x2, x3);
            *reinterpret_cast<__half2*>(qdh + c) = hi0;
            *reinterpret_cast<__half2*>(qdh + c + 2) = hi1;
            if constexpr (!kQhOnly) {
                const float2 f0 = __half22float2(hi0), f1 = __half22float2(hi1);
                *reinterpret_cast<__half2*>(qdl + c) = __floats2half2_rn(x0 - f0.x, x1 - f0.y);
                *reinterpret_cast<__half2*>(qdl + c + 2) = __floats2half2_rn(x2 - f1.x, x3 - f1.y);
            }
        }
    }

    const uint16_t* wbase = win + (size_t) w0 * D;
    const uint8_t* ckv = kUseRows ? (const uint8_t*) ckv_rows.ckv[t] : ckv_arg;
    const uint8_t* ckv_pfx = kUseRows ? (const uint8_t*) ckv_rows.pfx[t] : ckv_pfx_arg;
    const int ckv_pfx_n = kUseRows ? (ckv_pfx != nullptr ? ckv_rows.pfx_n[t] : 0) : ckv_pfx_n_arg;
    const int* sl = sel + (size_t) t * sel_stride;
    constexpr size_t crow = kv_row_bytes(kKvFp4, D);

    // QK^T: 2 key-groups (8k) x 4 d-slices (128d); all 4 quad-pairs split 128d into 4x32d + xor8+xor4 -> 4 slices!
    const int wp_k = wp >> 2, wp_d4 = wp & 3;
    const int qk_k0 = wp_k * 8;
    const int qk_d0 = wp_d4 * 128 + qp * 32;

    // PV: 8 warps x 64 cols/warp (qp=0..3 covers [0..31] in o[0] and [32..63] in o[1]); all 8 heads!
    const int pv_c0 = wp * 64 + qp * 8;
    const int pv_hA = c_row, pv_hB = c_row + 2;

    M8N8K4Acc o[2];
    o[0].zero();
    o[1].zero();

    // Stage 16 rows across 256 threads = 16 threads/row (32 dims/thread = 1 uint4 FP4 + 1 u16 scale OR 4 uint4 BF16)
    const int sr = tid >> 4, seg = tid & 15;
    const __half2 h1024 = __float2half2_rn(1024.0f);
    struct Raw16 { uint4 a[4]; uint32_t sc16; int kind; };
    auto load_sel = [&](int t0, int nt, int sbuf) {
        if (tid < nt) {
            const int jg = r_beg + t0 + tid;
            tile_sel[sbuf][tid] = (jg >= n_win) ? sl[jg - n_win] : -1;
        }
    };
    auto fetch16 = [&](int t0, int nt, int sbuf, Raw16& r) {
        if (sr >= nt) { r.kind = 0; return; }
        const int jg = r_beg + t0 + sr;
        if (jg < n_win) {
            const uint4* src = reinterpret_cast<const uint4*>(wbase + (size_t) jg * D + seg * 32);
            r.kind = 1;
            r.a[0] = ld_cs_u4(src + 0);
            r.a[1] = ld_cs_u4(src + 1);
            r.a[2] = ld_cs_u4(src + 2);
            r.a[3] = ld_cs_u4(src + 3);
        } else {
            const uint8_t* rr = kv_row_ptr(ckv, ckv_pfx, ckv_pfx_n, tile_sel[sbuf][sr], crow);
            r.kind = 2;
            r.a[0] = ld_cs_u4(rr + seg * 16);
            r.sc16 = ld_cs_u16(rr + 256 + seg * 2);
        }
    };
    auto store16 = [&](const Raw16& r) {
        __half* dst = KVs + sr * kV8Ld + seg * 32;
        if (r.kind == 1) {
            const uint16_t* bv = reinterpret_cast<const uint16_t*>(r.a);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                __half2 h[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    h[i] = __floats2half2_rn(bf16f(bv[g * 8 + 2 * i]) * kV8RowScale,
                                             bf16f(bv[g * 8 + 2 * i + 1]) * kV8RowScale);
                *reinterpret_cast<uint4*>(dst + g * 8) = *reinterpret_cast<const uint4*>(h);
            }
        } else if (r.kind == 2) {
            const uint32_t sk0 = sm_e4m3[r.sc16 & 0xffu];
            const uint32_t sk1 = sm_e4m3[(r.sc16 >> 8) & 0xffu];
            const __half2 hsk0 = *reinterpret_cast<const __half2*>(&sk0);
            const __half2 hsk1 = *reinterpret_cast<const __half2*>(&sk1);
            const uint32_t wv[4] = {r.a[0].x, r.a[0].y, r.a[0].z, r.a[0].w};
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t w = wv[g];
                const __half2 hsk = (g < 2) ? hsk0 : hsk1;
                *reinterpret_cast<uint4*>(dst + g * 8) = make_uint4(
                    e2m1_pair_h2_scale(w, h1024, hsk), e2m1_pair_h2_scale(w >> 8, h1024, hsk),
                    e2m1_pair_h2_scale(w >> 16, h1024, hsk), e2m1_pair_h2_scale(w >> 24, h1024, hsk));
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int g = 0; g < 4; ++g) *reinterpret_cast<uint4*>(dst + g * 8) = z;
        }
    };

    int sbuf = 0;
    load_sel(0, min(BK, n_loc), 0);
    __syncthreads();
    Raw16 cur;
    fetch16(0, min(BK, n_loc), 0, cur);

    for (int t0 = 0; t0 < n_loc; t0 += BK) {
        const int nt = min(BK, n_loc - t0);
        const int nbuf = sbuf ^ 1;
        store16(cur);
        if (t0 + BK < n_loc) load_sel(t0 + BK, min(BK, n_loc - (t0 + BK)), nbuf);
        __syncthreads();
        if (t0 + BK < n_loc) fetch16(t0 + BK, min(BK, n_loc - (t0 + BK)), nbuf, cur);
        sbuf = nbuf;

        // Phase 1: QK^T (4-way in-warp xor8+xor4 -> 4 slices, -75% STS, -75% Softmax LDS!)
        {
            M8N8K4Acc sh, sl_acc;
            sh.zero();
            if constexpr (!kQhOnly) sl_acc.zero();
            const __half* qha = Qh + j * kV8Ld + qk_d0;
            const __half* qla = Ql + j * kV8Ld + qk_d0;
            const __half* kb = KVs + (qk_k0 + j) * kV8Ld + qk_d0;
#pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                const uint4 kv = *reinterpret_cast<const uint4*>(kb + kk);
                const uint4 qhv = *reinterpret_cast<const uint4*>(qha + kk);
                sh.mma_rc(qhv.x, qhv.y, kv.x, kv.y);
                sh.mma_rc(qhv.z, qhv.w, kv.z, kv.w);
                if constexpr (!kQhOnly) {
                    const uint4 qlv = *reinterpret_cast<const uint4*>(qla + kk);
                    sl_acc.mma_rc(qlv.x, qlv.y, kv.x, kv.y);
                    sl_acc.mma_rc(qlv.z, qlv.w, kv.z, kv.w);
                }
            }
            float v0 = sh.v0, v1 = sh.v1, v2 = sh.v2, v3 = sh.v3;
            float v4 = sh.v4, v5 = sh.v5, v6 = sh.v6, v7 = sh.v7;
            if constexpr (!kQhOnly) {
                v0 += sl_acc.v0; v1 += sl_acc.v1; v2 += sl_acc.v2; v3 += sl_acc.v3;
                v4 += sl_acc.v4; v5 += sl_acc.v5; v6 += sl_acc.v6; v7 += sl_acc.v7;
            }
            v0 += __shfl_xor_sync(0xffffffffu, v0, 8); v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 8); v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
            v2 += __shfl_xor_sync(0xffffffffu, v2, 8); v2 += __shfl_xor_sync(0xffffffffu, v2, 4);
            v3 += __shfl_xor_sync(0xffffffffu, v3, 8); v3 += __shfl_xor_sync(0xffffffffu, v3, 4);
            v4 += __shfl_xor_sync(0xffffffffu, v4, 8); v4 += __shfl_xor_sync(0xffffffffu, v4, 4);
            v5 += __shfl_xor_sync(0xffffffffu, v5, 8); v5 += __shfl_xor_sync(0xffffffffu, v5, 4);
            v6 += __shfl_xor_sync(0xffffffffu, v6, 8); v6 += __shfl_xor_sync(0xffffffffu, v6, 4);
            v7 += __shfl_xor_sync(0xffffffffu, v7, 8); v7 += __shfl_xor_sync(0xffffffffu, v7, 4);
            if (qp == 0) {
                float* pw = part + wp_d4 * (8 * kV8H8PartLd);
                const int r0 = c_row, k0 = qk_k0 + c_col;
                pw[(r0 + 0) * kV8H8PartLd + (k0 + 0)] = v0;
                pw[(r0 + 0) * kV8H8PartLd + (k0 + 1)] = v1;
                pw[(r0 + 2) * kV8H8PartLd + (k0 + 0)] = v2;
                pw[(r0 + 2) * kV8H8PartLd + (k0 + 1)] = v3;
                pw[(r0 + 0) * kV8H8PartLd + (k0 + 4)] = v4;
                pw[(r0 + 0) * kV8H8PartLd + (k0 + 5)] = v5;
                pw[(r0 + 2) * kV8H8PartLd + (k0 + 4)] = v6;
                pw[(r0 + 2) * kV8H8PartLd + (k0 + 5)] = v7;
            }
        }
        __syncthreads();

        // Phase 2: Online Softmax (1 warp/head, 2 halves reduce 4 d-slices in parallel -> only 2 LDS/thread!)
        {
            const int h = wp, k = lane & 15, ds_half = lane >> 4;
            float sv = part[(ds_half * 2 + 0) * (8 * kV8H8PartLd) + h * kV8H8PartLd + k]
                     + part[(ds_half * 2 + 1) * (8 * kV8H8PartLd) + h * kV8H8PartLd + k];
            sv += __shfl_xor_sync(0xffffffffu, sv, 16);
            const float logit = (k < nt) ? (sv * qf[h]) : -INFINITY;
            float m = logit;
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            const float mo = m_run[h];
            const float mn = fmaxf(mo, m);
            const float p_val = (k < nt && isfinite(logit)) ? __expf(logit - mn) : 0.0f;
            if (lane < 16) Ps[h][k] = __float2half_rn(p_val * kV8PScale);
            float lsum = p_val;
            lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
            lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
            lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
            lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
            if (lane == 0) {
                const float alpha = (mo > -INFINITY && isfinite(mn)) ? __expf(mo - mn) : 0.0f;
                ts[h] = alpha;
                den[h] = den[h] * alpha + lsum;
                m_run[h] = mn;
            }
        }
        __syncthreads();

        // Phase 3: Rescale O + PV (2 Acc8 x 4 k-steps)
        {
            const float alphaA = ts[pv_hA], alphaB = ts[pv_hB];
            o[0].rescale(alphaA, alphaB);
            o[1].rescale(alphaA, alphaB);
            const __half* p_row = &Ps[j][0];
#pragma unroll
            for (int kk = 0; kk < BK; kk += 4) {
                const uint2 pa = *reinterpret_cast<const uint2*>(p_row + kk);
                const __half* v_row = KVs + (kk + k_row) * kV8Ld + pv_c0 + col4;
                const uint2 vb0 = *reinterpret_cast<const uint2*>(v_row + 0);
                const uint2 vb1 = *reinterpret_cast<const uint2*>(v_row + 32);
                o[0].mma_rr(pa.x, pa.y, vb0.x, vb0.y);
                o[1].mma_rr(pa.x, pa.y, vb1.x, vb1.y);
            }
        }
        __syncthreads();
    }

    const float inv_s = 1.0f / (kV8RowScale * kV8PScale);
    if (n_splits == 1) {
        const float dvA = fast_div_pos(inv_s, den[pv_hA] + __expf(sink[hb + pv_hA] - m_run[pv_hA]));
        const float dvB = fast_div_pos(inv_s, den[pv_hB] + __expf(sink[hb + pv_hB] - m_run[pv_hB]));
        float* oA = out + ((size_t) t * heads + hb + pv_hA) * D + pv_c0 + c_col;
        float* oB = out + ((size_t) t * heads + hb + pv_hB) * D + pv_c0 + c_col;
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            oA[f * 32 + 0] = o[f].v0 * dvA;
            oA[f * 32 + 1] = o[f].v1 * dvA;
            oB[f * 32 + 0] = o[f].v2 * dvB;
            oB[f * 32 + 1] = o[f].v3 * dvB;
            oA[f * 32 + 4] = o[f].v4 * dvA;
            oA[f * 32 + 5] = o[f].v5 * dvA;
            oB[f * 32 + 4] = o[f].v6 * dvB;
            oB[f * 32 + 5] = o[f].v7 * dvB;
        }
    } else {
        const size_t baseA = (((size_t) t * n_splits + sp) * heads + hb + pv_hA) * D + pv_c0 + c_col;
        const size_t baseB = (((size_t) t * n_splits + sp) * heads + hb + pv_hB) * D + pv_c0 + c_col;
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            part_o[baseA + f * 32 + 0] = o[f].v0 * inv_s;
            part_o[baseA + f * 32 + 1] = o[f].v1 * inv_s;
            part_o[baseB + f * 32 + 0] = o[f].v2 * inv_s;
            part_o[baseB + f * 32 + 1] = o[f].v3 * inv_s;
            part_o[baseA + f * 32 + 4] = o[f].v4 * inv_s;
            part_o[baseA + f * 32 + 5] = o[f].v5 * inv_s;
            part_o[baseB + f * 32 + 4] = o[f].v6 * inv_s;
            part_o[baseB + f * 32 + 5] = o[f].v7 * inv_s;
        }
        if (tid < 8) {
            const size_t ml_idx = (((size_t) t * n_splits + sp) * heads + hb + tid) * 2;
            part_ml[ml_idx] = m_run[tid];
            part_ml[ml_idx + 1] = den[tid];
        }
    }
    }
    if (n_splits > 1 && split_done != nullptr) {
        v8_fused_split_reduce<8, 256>(reinterpret_cast<float*>(smem_raw), part_o, part_ml, sink, split_done, out,
                                      heads, hb, t, n_splits);
    }
#else
    (void) q; (void) win; (void) ckv_arg; (void) ckv_pfx_arg; (void) ckv_pfx_n_arg; (void) ckv_rows;
    (void) sel; (void) sel_stride; (void) ar; (void) sink; (void) heads; (void) scale; (void) n_splits;
    (void) out; (void) part_o; (void) part_ml; (void) split_done; (void) h_off;
#endif
}

static bool attn_v8_now() {
    static const bool off = (std::getenv("DS4_ATTN_V7") != nullptr && std::atoi(std::getenv("DS4_ATTN_V7")) == 0) ||
                            (std::getenv("DS4_ATTN_V8") != nullptr && std::atoi(std::getenv("DS4_ATTN_V8")) == 0);
    static std::atomic<int> known[64];
    int dev = 0;
    if (off || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp p{};
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.major == 7 &&
            cudaFuncSetAttribute(sparse_attn_v8_h32_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kV8H32Smem) == cudaSuccess &&
            cudaFuncSetAttribute(sparse_attn_v8_h32_kernel<true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kV8H32Smem) == cudaSuccess &&
            cudaFuncSetAttribute(sparse_attn_v8_h16_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kV8H16Smem) == cudaSuccess &&
            cudaFuncSetAttribute(sparse_attn_v8_h16_kernel<true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kV8H16Smem) == cudaSuccess &&
            cudaFuncSetAttribute(sparse_attn_v8_h8_kernel<false,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kV8H8Smem) == cudaSuccess &&
            cudaFuncSetAttribute(sparse_attn_v8_h8_kernel<true,   false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kV8H8Smem) == cudaSuccess &&
            cudaFuncSetAttribute(sparse_attn_v8_h32_kernel<false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kV8H32QhSmem) == cudaSuccess &&
            cudaFuncSetAttribute(sparse_attn_v8_h32_kernel<true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kV8H32QhSmem) == cudaSuccess &&
            cudaFuncSetAttribute(sparse_attn_v8_h16_kernel<false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kV8H16QhSmem) == cudaSuccess &&
            cudaFuncSetAttribute(sparse_attn_v8_h16_kernel<true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kV8H16QhSmem) == cudaSuccess &&
            cudaFuncSetAttribute(sparse_attn_v8_h8_kernel<false,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kV8H8QhSmem) == cudaSuccess &&
            cudaFuncSetAttribute(sparse_attn_v8_h8_kernel<true,   true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kV8H8QhSmem) == cudaSuccess;
        if (ok) {
            (void) cudaFuncSetAttribute(sparse_attn_v8_h32_kernel<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(sparse_attn_v8_h32_kernel<true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(sparse_attn_v8_h16_kernel<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(sparse_attn_v8_h16_kernel<true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(sparse_attn_v8_h8_kernel<false,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(sparse_attn_v8_h8_kernel<true,   false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(sparse_attn_v8_h32_kernel<false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(sparse_attn_v8_h32_kernel<true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(sparse_attn_v8_h16_kernel<false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(sparse_attn_v8_h16_kernel<true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(sparse_attn_v8_h8_kernel<false,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(sparse_attn_v8_h8_kernel<true,   true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        (void) cudaGetLastError();
        v = ok ? 2 : 1;
        if (v == 2) std::fprintf(stderr, "ds4: CUDA%d sparse MLA online-softmax m8n8k4 attention v8 (sm_%d%d, h32/h16/h8, qh_only=%d, h8_dec=%d, h8_min_ctx=%lld, fused_reduce=%d)\n",
                                 dev, p.major, p.minor,
                                 strata::ds4::mla_s20::attn_v8_qh_only_enabled() ? 1 : 0,
                                 strata::ds4::mla_s20::attn_v8_h8_dec_enabled() ? 1 : 0,
                                 (long long) strata::ds4::mla_s20::attn_v8_h8_min_ctx_setting(),
                                 strata::ds4::mla_s20::attn_v8_fused_reduce_enabled() ? 1 : 0);
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
}

// Wave S25 Track 2 (HorizonKV): coalesced 128-bit Top-K host->GPU gather for spilled FP4 c_KV rows (288 B = 18 x uint4).
// Reads each selected host-RAM c_KV row ONCE per query instead of 4x-16x across head groups & split-KV CTAs (0-ULP, 0 B VRAM).
struct SpillSlotMap {
    int slot[kWin];
};

__global__ void __launch_bounds__(256) gather_spilled_fp4_ckv_kernel(
    AttnCkv c_src, const int* __restrict__ sel_in, int sel_stride,
    AttnRows ar, SpillSlotMap smap, int kcap,
    uint8_t* __restrict__ dst_ckv, int* __restrict__ sel_out) {
    const int t = (int) blockIdx.y;
    int w0, n_win, n_sel;
    attn_rows_at(ar, t, w0, n_win, n_sel);
    const int sl = smap.slot[t];
    if (sl < 0) {
        // HBM2-resident query in mixed batch: copy sel indices through so one uniform sel_out stride works for all T.
        const int idx0 = (int) blockIdx.x * 256 + (int) threadIdx.x;
        if (idx0 < n_sel && idx0 < kcap) {
            sel_out[(size_t) t * (size_t) kcap + (size_t) idx0] = sel_in[(size_t) t * (size_t) sel_stride + (size_t) idx0];
        }
        return;
    }
    // Spilled query: 16 rows per CTA, 16 threads per row -> 18 uint4s (288 B) copied in 2 coalesced 128-bit waves.
    const int r_in_cta = (int) threadIdx.x >> 4;
    const int lane = (int) threadIdx.x & 15;
    const int i = (int) blockIdx.x * 16 + r_in_cta;
    if (i >= n_sel || i >= kcap) return;

    const int src_row = sel_in[(size_t) t * (size_t) sel_stride + (size_t) i];
    if (src_row < 0) {
        if (lane == 0) sel_out[(size_t) t * (size_t) kcap + (size_t) i] = -1;
        return;
    }
    const uint8_t* src = kv_row_ptr((const uint8_t*) c_src.ckv[t], (const uint8_t*) c_src.pfx[t], c_src.pfx_n[t],
                                    src_row, strata::ds4::s25::kFp4CkvRowBytes);
    uint8_t* dst = dst_ckv + ((size_t) sl * (size_t) kcap + (size_t) i) * strata::ds4::s25::kFp4CkvRowBytes;
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[lane] = src4[lane];
    if (lane < 2) dst4[16 + lane] = src4[16 + lane];
    if (lane == 0) sel_out[(size_t) t * (size_t) kcap + (size_t) i] = i;
}

static bool attn_v8_split_run(const float* q, const uint16_t* win, const AttnCkv& c, const int* sel, int sel_stride,
                              const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out,
                              cudaStream_t s, const AttnScratch* scr) {
    const bool graphed_gen = (a.gen != 0 && a.pos_ptr != nullptr && T <= 16);
    if (d != 512 || (a.gen != 0 && !graphed_gen) || heads <= 0 || (heads % 8) != 0 || T < 1 || T > kWin || !attn_v8_now())
        return false;
    int explicit_total_max = 0;
    if (!graphed_gen) {
        for (int t = 0; t < T; ++t) explicit_total_max = std::max(explicit_total_max, a.nwin[t] + a.nsel[t]);
    }
    int64_t ctx_est = 0;
    int total_eff = 0;
    strata::ds4::mla_s20::estimate_v8_ctx_and_total(
        graphed_gen, a.p0, a.win, a.R, a.kcap, T, explicit_total_max, ctx_est, total_eff);
    const bool has_scr = (scr != nullptr && scr->rows != nullptr);
    const size_t avail_f = has_scr ? (((size_t) scr->max_t * (size_t) scr->cap * (size_t) d) / 2) : 0u;
    const bool has_done = (scr != nullptr && scr->split_done != nullptr);
    const strata::ds4::s68::V8AsymPlan aplan = strata::ds4::s68::plan_v8_asym_split(
        heads, T, total_eff, sm_count(), avail_f, has_scr, has_done,
        strata::ds4::mla_s20::attn_v8_h8_dec_enabled(),
        strata::ds4::mla_s20::attn_v8_fused_reduce_enabled(),
        ctx_est, strata::ds4::mla_s20::attn_v8_h8_min_ctx_setting(),
        strata::ds4::s68::v8_asym_split_enabled());
    const int max_S = aplan.max_splits;
    const bool qh_only = strata::ds4::mla_s20::attn_v8_qh_only_enabled();

    // Wave S25 Track 2 (HorizonKV): coalesce scattered zero-copy PCIe reads into 1 single 128-bit gather pass in HBM2!
    AttnCkv c_eff = c;
    const int* sel_eff = sel;
    int sel_stride_eff = sel_stride;
    if (c.spilled_mask != 0u && has_scr && sel != nullptr && sel_stride > 0 &&
        strata::ds4::s68::should_use_spill_gather(
            aplan.total_kv_passes, 1, strata::ds4::s68::spill_gather_coalesce_h32_enabled())) {
        int nsel_cap = 0;
        if (graphed_gen) {
            nsel_cap = std::min(sel_stride, std::max(0, a.kcap));
        } else {
            for (int t = 0; t < T; ++t) nsel_cap = std::max(nsel_cap, a.nsel[t]);
            nsel_cap = std::min(sel_stride, nsel_cap);
        }
        const size_t scr_bytes = (size_t) scr->max_t * (size_t) scr->cap * (size_t) d * sizeof(uint16_t);
        const size_t part_bytes =
            max_S > 1 ? ((size_t) T * (size_t) max_S * (size_t) heads * (size_t) (d + 2) * sizeof(float)) : 0u;
        const auto gplan = strata::ds4::s25::plan_spill_gather(
            T, nsel_cap, c.spilled_mask, scr_bytes, part_bytes, strata::ds4::s25::spill_gather_enabled());
        if (gplan.active) {
            uint8_t* scr_b = reinterpret_cast<uint8_t*>(scr->rows);
            uint8_t* dst_ckv = scr_b + gplan.ckv_offset_b;
            int* dst_sel = reinterpret_cast<int*>(scr_b + gplan.sel_offset_b);
            SpillSlotMap smap{};
            for (int t = 0; t < kWin; ++t) smap.slot[t] = (t < T) ? gplan.slot_of_t[t] : -1;
            const int gx = std::max(1, cdiv(gplan.kcap, 16));
            strata_ds4_launch(gather_spilled_fp4_ckv_kernel, dim3(gx, T), 256, 0, s,
                              c, sel, sel_stride, a, smap, gplan.kcap, dst_ckv, dst_sel);
            for (int t = 0; t < T; ++t) {
                if (gplan.slot_of_t[t] >= 0) {
                    c_eff.ckv[t] = dst_ckv + (size_t) gplan.slot_of_t[t] * (size_t) gplan.kcap * strata::ds4::s25::kFp4CkvRowBytes;
                    c_eff.pfx[t] = nullptr;
                    c_eff.pfx_n[t] = 0;
                }
            }
            c_eff.spilled_mask = 0u;
            sel_eff = dst_sel;
            sel_stride_eff = gplan.kcap;
        }
    }

    for (int pi = 0; pi < aplan.n_parts; ++pi) {
        const auto& pt = aplan.parts[pi];
        const auto& plan = pt.plan;
        const int hb = plan.hb;
        const int S = plan.n_splits;
        float* part_o = S > 1 ? (float*) scr->rows : nullptr;
        float* part_ml = S > 1 ? part_o + (size_t) T * (size_t) S * (size_t) heads * (size_t) d : nullptr;
        unsigned* done_ptr = plan.fused_reduce ? scr->split_done : nullptr;
        if (plan.variant == 32) {
            if (qh_only)
                strata_ds4_launch((sparse_attn_v8_h32_kernel<true, true>), dim3(hb, T, S), 512, kV8H32QhSmem, s, q, win,
                                  nullptr, nullptr, 0, c_eff, sel_eff, sel_stride_eff, a, sink, heads, scale, S, out, part_o, part_ml, done_ptr);
            else
                strata_ds4_launch((sparse_attn_v8_h32_kernel<true, false>), dim3(hb, T, S), 512, kV8H32Smem, s, q, win,
                                  nullptr, nullptr, 0, c_eff, sel_eff, sel_stride_eff, a, sink, heads, scale, S, out, part_o, part_ml, done_ptr);
        } else if (plan.variant == 16) {
            if (qh_only)
                strata_ds4_launch((sparse_attn_v8_h16_kernel<true, true>), dim3(hb, T, S), 512, kV8H16QhSmem, s, q, win,
                                  nullptr, nullptr, 0, c_eff, sel_eff, sel_stride_eff, a, sink, heads, scale, S, out, part_o, part_ml, done_ptr);
            else
                strata_ds4_launch((sparse_attn_v8_h16_kernel<true, false>), dim3(hb, T, S), 512, kV8H16Smem, s, q, win,
                                  nullptr, nullptr, 0, c_eff, sel_eff, sel_stride_eff, a, sink, heads, scale, S, out, part_o, part_ml, done_ptr);
        } else {
            if (qh_only)
                strata_ds4_launch((sparse_attn_v8_h8_kernel<true, true>), dim3(hb, T, S), 256, kV8H8QhSmem, s, q, win,
                                  nullptr, nullptr, 0, c_eff, sel_eff, sel_stride_eff, a, sink, heads, scale, S, out, part_o, part_ml, done_ptr, pt.h_off);
            else
                strata_ds4_launch((sparse_attn_v8_h8_kernel<true, false>), dim3(hb, T, S), 256, kV8H8Smem, s, q, win,
                                  nullptr, nullptr, 0, c_eff, sel_eff, sel_stride_eff, a, sink, heads, scale, S, out, part_o, part_ml, done_ptr, pt.h_off);
        }
        if (S > 1 && !plan.fused_reduce)
            strata_ds4_launch(reduce_v7_split_kernel, dim3(pt.n_heads, T), kThreads, 0, s, part_o, part_ml, sink, heads, S, out, pt.h_off);
    }
    return true;
}
#endif

// sparse_attn_v7_kernel's device: compute capability 7.x (V100, RTX 20) on CUDA, unless DS4_ATTN_V7=0
static bool attn_v7_now() {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    static const bool off = std::getenv("DS4_ATTN_V7") != nullptr && std::atoi(std::getenv("DS4_ATTN_V7")) == 0;
    static std::atomic<int> known[64];
    int dev = 0;
    if (off || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp p{};
        v = cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.major == 7 &&
                    cudaFuncSetAttribute(sparse_attn_v7_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int) kV7Smem) == cudaSuccess &&
                    cudaFuncSetAttribute(sparse_attn_v7_rows_split_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int) kV7Smem) == cudaSuccess
                ? 2 : 1;
        (void) cudaGetLastError();
        if (v == 2) std::fprintf(stderr, "ds4: CUDA%d prompt/decode attention on the tensor cores (sm_%d%d, FP16)\n", dev, p.major, p.minor);
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#else
    return false;
#endif
}

static bool attn_v7_split_run(const float* q, const uint16_t* win, const AttnCkv& c, const int* sel, int sel_stride,
                              const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out,
                              cudaStream_t s, const AttnScratch* scr) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (d != 512 || a.gen != 0 || heads <= 0 || (heads % 16) != 0 || T < 1 || T > kWin || !attn_v7_now()) return false;
    for (int t = 0; t < T; ++t) {
        if (a.nwin[t] + a.nsel[t] > kV7Max) return false;
    }
    const int hb = heads / 16;
    int S = std::max(1, sm_count() / (hb * T));
    S = std::min(S, kV7MaxSplits);
    if (S > 1) {
        if (scr == nullptr || scr->rows == nullptr) {
            S = 1;
        } else {
            const size_t avail_f = ((size_t) scr->max_t * (size_t) scr->cap * (size_t) d) / 2;
            const size_t per_s_f = (size_t) T * (size_t) heads * (size_t) (d + 2);
            const int max_s = per_s_f > 0 ? (int) (avail_f / per_s_f) : 1;
            S = std::min(S, std::max(1, max_s));
        }
    }
    float* part_o = S > 1 ? (float*) scr->rows : nullptr;
    float* part_ml = S > 1 ? part_o + (size_t) T * (size_t) S * (size_t) heads * (size_t) d : nullptr;
    strata_ds4_launch(sparse_attn_v7_rows_split_kernel, dim3(hb, T, S), kV7Threads, kV7Smem, s, q, win, c, sel, sel_stride, a,
               sink, heads, scale, S, out, part_o, part_ml);
    if (S > 1) strata_ds4_launch(reduce_v7_split_kernel, dim3(heads, T), kThreads, 0, s, part_o, part_ml, sink, heads, S, out, 0);
    return true;
#else
    (void) q; (void) win; (void) c; (void) sel; (void) sel_stride; (void) a; (void) sink;
    (void) heads; (void) d; (void) T; (void) scale; (void) out; (void) s; (void) scr;
    return false;
#endif
}

static int attn_v7_dec_mode() {
    static const int v = [] {
        const char* e = std::getenv("DS4_ATTN_V7_DEC");
        if (e != nullptr && e[0] != '\0') return std::atoi(e);
        return 1;   // default 1: prefill + multi-query/rows decode on sm_70 (keeps faster DS4_ATTN_SPLIT at 1-seq T==1; =2 forces T==1 too)
    }();
    return v;
}


void sparse_attn(const float* q, const uint16_t* win, const void* ckv, const int* sel, int sel_stride,
                 const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out, cudaStream_t s,
                 int ckv_fmt, int heads_per_block, const AttnScratch* scr,
                 const void* ckv_pfx, int ckv_pfx_n, bool ckv_spilled) {
    if (d != 512 || (ckv_fmt != kKvFp4 && ckv_fmt != kKvBf16)) {
        std::fprintf(stderr, "ds4 sparse_attn: head dim %d (rows %d) not covered\n", d, ckv_fmt);
        return;
    }
#if defined(STRATA_METAL)
    // sparse_attn_packed_kernel<G> / sparse_attn_kernel<false> on the Metal dispatch; the launches below are the fallback
    if (ckv_pfx_n == 0 &&
        strata::dsv41::metal_host::sparse_attn(q, win, ckv, sel, sel_stride, &a, sink, heads, d, T, scale, out, ckv_fmt))
        return;
#endif
    if (ckv_fmt == kKvBf16) {
        strata_ds4_launch(sparse_attn_kernel<false>, dim3(heads, T), kThreads, 0, s, q, win, (const uint16_t*) ckv, sel, sel_stride, a,
                                                                       sink, heads, d, scale, out);
        return;
    }
    const uint8_t* const cp = (const uint8_t*) ckv_pfx;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (ckv_fmt == kKvFp4 && a.gen != 0 && a.pos_ptr != nullptr && T <= 16 && (heads % 8) == 0 && attn_v8_now()) {
        AttnCkv ac{};
        for (int t = 0; t < T; ++t) {
            ac.ckv[t] = ckv;
            ac.pfx[t] = cp;
            ac.pfx_n[t] = ckv_pfx_n;
            if (ckv_spilled) ac.spilled_mask |= (uint64_t{1} << t);
        }
        if (attn_v8_split_run(q, win, ac, sel, sel_stride, a, sink, heads, d, T, scale, out, s, scr)) return;
    }
    if (ckv_fmt == kKvFp4 && a.gen != 0 && (heads % 8) == 0 && attn_v8_now()) {
        const AttnCkv dummy_c{};
        const bool qh_only = strata::ds4::mla_s20::attn_v8_qh_only_enabled();
        const auto aplan = strata::ds4::s68::plan_v8_asym_prefill(heads, T, strata::ds4::s68::v8_asym_split_enabled());
        for (int pi = 0; pi < aplan.n_parts; ++pi) {
            const auto& pt = aplan.parts[pi];
            if (pt.plan.variant == 32) {
                if (qh_only)
                    strata_ds4_launch((sparse_attn_v8_h32_kernel<false, true>), dim3(pt.plan.hb, T, 1), 512, kV8H32QhSmem, s, q, win,
                                      (const uint8_t*) ckv, cp, ckv_pfx_n, dummy_c, sel, sel_stride, a, sink, heads, scale, 1,
                                      out, nullptr, nullptr, nullptr);
                else
                    strata_ds4_launch((sparse_attn_v8_h32_kernel<false, false>), dim3(pt.plan.hb, T, 1), 512, kV8H32Smem, s, q, win,
                                      (const uint8_t*) ckv, cp, ckv_pfx_n, dummy_c, sel, sel_stride, a, sink, heads, scale, 1,
                                      out, nullptr, nullptr, nullptr);
            } else if (pt.plan.variant == 16) {
                if (qh_only)
                    strata_ds4_launch((sparse_attn_v8_h16_kernel<false, true>), dim3(pt.plan.hb, T, 1), 512, kV8H16QhSmem, s, q, win,
                                      (const uint8_t*) ckv, cp, ckv_pfx_n, dummy_c, sel, sel_stride, a, sink, heads, scale, 1,
                                      out, nullptr, nullptr, nullptr);
                else
                    strata_ds4_launch((sparse_attn_v8_h16_kernel<false, false>), dim3(pt.plan.hb, T, 1), 512, kV8H16Smem, s, q, win,
                                      (const uint8_t*) ckv, cp, ckv_pfx_n, dummy_c, sel, sel_stride, a, sink, heads, scale, 1,
                                      out, nullptr, nullptr, nullptr);
            } else {
                if (qh_only)
                    strata_ds4_launch((sparse_attn_v8_h8_kernel<false, true>), dim3(pt.plan.hb, T, 1), 256, kV8H8QhSmem, s, q, win,
                                      (const uint8_t*) ckv, cp, ckv_pfx_n, dummy_c, sel, sel_stride, a, sink, heads, scale, 1,
                                      out, nullptr, nullptr, nullptr, pt.h_off);
                else
                    strata_ds4_launch((sparse_attn_v8_h8_kernel<false, false>), dim3(pt.plan.hb, T, 1), 256, kV8H8Smem, s, q, win,
                                      (const uint8_t*) ckv, cp, ckv_pfx_n, dummy_c, sel, sel_stride, a, sink, heads, scale, 1,
                                      out, nullptr, nullptr, nullptr, pt.h_off);
            }
        }
        return;
    }
    if (ckv_fmt == kKvFp4 && a.gen != 0 && a.kcap + a.win <= kV7Max && (heads % 16) == 0 && attn_v7_now()) {
        strata_ds4_launch(sparse_attn_v7_kernel, dim3(heads / 16, T), kV7Threads, kV7Smem, s, q, win,
                          (const uint8_t*) ckv, sel, sel_stride, a, sink, heads, scale, out, cp, ckv_pfx_n);
        return;
    }
    if (ckv_fmt == kKvFp4 && a.gen == 0 && (heads % 8) == 0 &&
        ((attn_v7_dec_mode() >= 2) || (attn_v7_dec_mode() >= 1 && T >= 2) || ((heads % 16) != 0 && attn_v7_dec_mode() >= 1) ||
         (ckv_spilled && strata::ds4::s25::spill_gather_enabled()))) {
        AttnCkv ac{};
        for (int t = 0; t < T; ++t) {
            ac.ckv[t] = ckv;
            ac.pfx[t] = cp;
            ac.pfx_n[t] = ckv_pfx_n;
            if (ckv_spilled) ac.spilled_mask |= (uint64_t{1} << t);
        }
        if (attn_v8_split_run(q, win, ac, sel, sel_stride, a, sink, heads, d, T, scale, out, s, scr)) return;
        if (attn_v7_now() && attn_v7_split_run(q, win, ac, sel, sel_stride, a, sink, heads, d, T, scale, out, s, scr)) return;
    }
#endif
    // a decode step / short verify window of packed rows: the split-KV kernel (Strata's CUDA lab, ds4_attn_split.cuh; 2.9x at
    // one query on an A4000).  The same inputs; the merge sums the chunks in another order, so the bits differ in the last
    // place (4e-7 against a double reference).  DS4_ATTN_SPLIT=1 turns it on (off by default: no measurable decode gain on the R9700 box, the decode is bound elsewhere).
    if (ckv_fmt == kKvFp4 && a.gen == 0 && T >= 1 && T <= kSplitMaxT && heads % kSplitG == 0 && split_enabled()) {
        int total_max = 0;
        for (int t = 0; t < T; ++t) total_max = std::max(total_max, a.nwin[t] + a.nsel[t]);
        if (total_max > 0 && total_max <= kSplitCap * kSplitR) {
            const attnsplit::AttnSplitScratch sc = split_scratch(s, heads);
            if (sc.part != nullptr && sc.max_heads >= heads) {
                if (T == 1 && total_max <= kSplitCap * kSplitR1)
                    attnsplit::sparse_attn_split<kSplitG, kSplitR1>(q, win, (const uint8_t*) ckv, kv_row_bytes(kKvFp4, d), sel,
                                                                    sel_stride, a, sink, heads, T, scale, out, sc, total_max, s, cp, ckv_pfx_n);
                else
                    attnsplit::sparse_attn_split<kSplitG, kSplitR>(q, win, (const uint8_t*) ckv, kv_row_bytes(kKvFp4, d), sel,
                                                                   sel_stride, a, sink, heads, T, scale, out, sc, total_max, s, cp, ckv_pfx_n);
                return;
            }
        }
    }
    // a few queries (a decode step, a short window): their selected rows decoded once a query into the scratch, then
    // the BF16 rows' kernel itself (heads_per_block -1: this way at any T)
    const bool few = heads_per_block == -1 || (heads_per_block == 0 && T <= kAttnScratchT);
    if (few && scr != nullptr && scr->rows != nullptr && T <= scr->max_t && sel_stride <= scr->cap) {
#if defined(STRATA_METAL)
        if (ckv_pfx_n == 0 &&
            strata::dsv41::metal_host::unpack_sel(ckv, sel, sel_stride, a.gen, a.p0, a.t0, a.R, a.kcap, a.nsel,
                scr->cap, scr->rows, T, a.gen ? 1 : (T < kWin ? T : kWin), kv_row_bytes(kKvFp4, 512))) return;
#endif
        strata_ds4_launch(unpack_sel_kernel, dim3(cdiv(sel_stride, kStage), T), kThreads, 0, s, (const uint8_t*) ckv, sel, sel_stride, a,
                                                                               scr->cap, scr->rows, cp, ckv_pfx_n);
#if !defined(STRATA_USE_HIP)
        if (T == 1)   // (V100: the loads ahead pay for the decode's kernel at one query, not at more)
            strata_ds4_launch(sparse_attn_kernel<true, 8>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr, scr->cap, a, sink,
                                                                             heads, d, scale, out);
        else
#endif
            strata_ds4_launch(sparse_attn_kernel<true, 0>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr, scr->cap, a, sink,
                                                                             heads, d, scale, out);
        return;
    }
    // DS4_FAST_ATTN=1: the chunked prompt's matrix-core path (16 heads a block, a 16-key tile).  The decode and the
    // verify windows keep the scalar kernels: one query's heads are not the matrix's rows there.
#if defined(STRATA_USE_HIP)
    if (fast_attn_enabled() && a.gen != 0 && T >= kFaKeys && heads % kFaHeads == 0) {
        strata_ds4_launch(sparse_attn_wmma_kernel, dim3(heads / kFaHeads, T), kThreads, 0, s, q, win, (const uint8_t*) ckv, sel, sel_stride,
                                                                              a, sink, heads, scale, out, cp, ckv_pfx_n);
        return;
    }
#elif !defined(STRATA_METAL)
    if (fast_attn_enabled() && a.gen != 0 && T >= kFaKeys && heads % kFaHeads == 0) {
        static std::once_flag carve_once;
        std::call_once(carve_once, [] {
            (void) cudaFuncSetAttribute(sparse_attn_wmma_sm70_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        });
        strata_ds4_launch(sparse_attn_wmma_sm70_kernel, dim3(heads / kFaHeads, T), kThreads, 0, s, q, win, (const uint8_t*) ckv, sel, sel_stride,
                                                                                   a, sink, heads, scale, out, cp, ckv_pfx_n);
        return;
    }
#endif
    // packed rows: as many heads a block as still leaves two blocks a multiprocessor (a decoded row serves them all)
    int G = heads_per_block;    if (G != 1 && G != 2 && G != 4 && G != 8) {
        G = 8;
        while (G > 1 && (heads % G != 0 || (heads / G) * T < 2 * sm_count())) G /= 2;
    }
    if (heads % G != 0) G = 1;
    const dim3 grid(heads / G, T);
    const uint8_t* c = (const uint8_t*) ckv;
    if (G == 8) strata_ds4_launch(sparse_attn_packed_kernel<8>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out, cp, ckv_pfx_n);
    else if (G == 4) strata_ds4_launch(sparse_attn_packed_kernel<4>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out, cp, ckv_pfx_n);
    else if (G == 2) strata_ds4_launch(sparse_attn_packed_kernel<2>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out, cp, ckv_pfx_n);
    else strata_ds4_launch(sparse_attn_packed_kernel<1>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out, cp, ckv_pfx_n);
}

bool attn_few(int T, int sel_stride, const AttnScratch* scr) {
    return T >= 1 && T <= kAttnScratchT && scr != nullptr && scr->rows != nullptr && T <= scr->max_t && sel_stride <= scr->cap;
}

bool attn_v8_active() {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    return attn_v7_dec_mode() >= 1 && attn_v8_now();
#else
    return false;
#endif
}

int active_sm_count() {
    return sm_count();
}

void gather_spilled_fp4_ckv(const AttnCkv& c, const int* sel, int sel_stride, const AttnRows& a,
                            const int* slot_of_t, int T, int kcap, uint8_t* dst_ckv, int* dst_sel,
                            cudaStream_t s) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (T < 1 || T > kWin || kcap <= 0 || sel == nullptr || sel_stride <= 0 ||
        dst_ckv == nullptr || dst_sel == nullptr || slot_of_t == nullptr) return;
    SpillSlotMap smap{};
    for (int t = 0; t < kWin; ++t) smap.slot[t] = (t < T) ? slot_of_t[t] : -1;
    const int gx = std::max(1, cdiv(kcap, 16));
    strata_ds4_launch(gather_spilled_fp4_ckv_kernel, dim3(gx, T), 256, 0, s,
                      c, sel, sel_stride, a, smap, kcap, dst_ckv, dst_sel);
#else
    (void) c; (void) sel; (void) sel_stride; (void) a; (void) slot_of_t;
    (void) T; (void) kcap; (void) dst_ckv; (void) dst_sel; (void) s;
#endif
}

bool sparse_attn_rows(const float* q, const uint16_t* win, const AttnCkv& c, const int* sel, int sel_stride,
                      const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out,
                      cudaStream_t s, bool one, const AttnScratch* scr) {
    if (d != 512 || a.gen != 0 || T < 1 || T > kWin) return false;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if ((heads % 8) == 0 && attn_v7_dec_mode() >= 1) {
        if (attn_v8_split_run(q, win, c, sel, sel_stride, a, sink, heads, d, T, scale, out, s, scr)) return true;
        if (attn_v7_now() && attn_v7_split_run(q, win, c, sel, sel_stride, a, sink, heads, d, T, scale, out, s, scr)) return true;
    }
#endif
    if (scr == nullptr || scr->rows == nullptr || T > scr->max_t || sel_stride > scr->cap) return false;
    int nsel_max = 0;
    for (int t = 0; t < T; ++t)
        if (a.nsel[t] > nsel_max) nsel_max = a.nsel[t];
    if (nsel_max > 0)
        strata_ds4_launch(unpack_sel_rows_kernel, dim3(cdiv(nsel_max, kStage), T), kThreads, 0, s, c, sel, sel_stride, a,
                          scr->cap, scr->rows);
#if !defined(STRATA_USE_HIP)
    if (one && T == 1)   // (V100: prefetch-8 pays only at T == 1, not batched multi-query T >= 2)
        strata_ds4_launch(sparse_attn_kernel<true, 8>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr,
                          scr->cap, a, sink, heads, d, scale, out);
    else
#else
    (void) one;
#endif
        strata_ds4_launch(sparse_attn_kernel<true, 0>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr,
                          scr->cap, a, sink, heads, d, scale, out);
    return true;
}

void ring_to_ext(const uint8_t* ring, uint16_t* ext, int64_t p0, int n, int d, cudaStream_t s, const int* pos_ptr) {
#if defined(STRATA_METAL)
    if (pos_ptr == nullptr && strata::dsv41::metal_host::ring_to_ext(ring, ext, (long long) p0, n, d, kv_row_bytes(kKvFp8, d))) return;
#endif
    if (d == 512 && (((uintptr_t) ring & 15u) == 0u) && (((uintptr_t) ext & 15u) == 0u)) {
        strata_ds4_launch(ring_to_ext_512_kernel, cdiv(n, 4), 128, 0, s, ring, ext, (long long) p0, n, pos_ptr);
        return;
    }
    strata_ds4_launch(ring_to_ext_kernel, n, kThreads, 0, s, ring, ext, (long long) p0, n, d, pos_ptr);
}
void ext_to_ring(const uint16_t* ext, uint8_t* ring, int64_t p0, int n, int T, int d, cudaStream_t s, uint8_t* backup,
                 const int* pos_ptr) {
    if (d % 32 != 0) {
        std::fprintf(stderr, "ds4 ext_to_ring: row of %d not covered\n", d);
        return;
    }
#if defined(STRATA_METAL)
    if (pos_ptr == nullptr && strata::dsv41::metal_host::ext_to_ring(ext, ring, (long long) p0, n, T, d, kv_row_bytes(kKvFp8, d), backup)) return;
#endif
    strata_ds4_launch(ext_to_ring_kernel, T, kThreads, 0, s, ext, ring, (long long) p0, n, T, d, backup, pos_ptr);
}
void ring_to_ext_runs(const RingRuns& r, uint16_t* ext, int n, int d, cudaStream_t s) {
    if (r.runs <= 0) return;
    if (d == 512 && (((uintptr_t) ext & 15u) == 0u)) {
        bool aligned = true;
        for (int k = 0; k < r.runs; ++k) {
            if (((uintptr_t) r.ring[k] & 15u) != 0u) { aligned = false; break; }
        }
        if (aligned) {
            strata_ds4_launch(ring_to_ext_runs_512_kernel, dim3(cdiv(n, 4), r.runs), 128, 0, s, r, ext, n);
            return;
        }
    }
    strata_ds4_launch(ring_to_ext_runs_kernel, dim3(n, r.runs), kThreads, 0, s, r, ext, n, d);
}
void ext_to_ring_runs(const RingRuns& r, const uint16_t* ext, int n, int d, cudaStream_t s) {
    if (d % 32 != 0) {
        std::fprintf(stderr, "ds4 ext_to_ring_runs: row of %d not covered\n", d);
        return;
    }
    int tmax = 0;
    for (int k = 0; k < r.runs; ++k) tmax = tmax > r.T[k] ? tmax : r.T[k];
    if (tmax > 0) strata_ds4_launch(ext_to_ring_runs_kernel, dim3(tmax, r.runs), kThreads, 0, s, r, ext, n, d);
}
void ring_restore(uint8_t* ring, const uint8_t* backup, int64_t p0, int n, int keep, int T, int d, cudaStream_t s,
                  const int* pos_ptr) {
#if defined(STRATA_METAL)
    {   // (row copies on the context queue: the drafter's rollback is a few rows)
        const size_t rb = kv_row_bytes(kKvFp8, d);
        for (int t = keep; t < T; ++t) cudaMemcpyAsync(ring + (size_t) ((p0 + t) % n) * rb, backup + (size_t) t * rb, rb, cudaMemcpyDeviceToDevice, s);
        return;
    }
#endif
    if (T > keep)
        strata_ds4_launch(ring_restore_kernel, T - keep, kThreads, 0, s, ring, backup, (long long) p0, n, keep,
                          kv_row_bytes(kKvFp8, d), pos_ptr);
}
void ring_restore_batch(const RingBatch& b, int64_t p0, int n, int keep, int T, int d, cudaStream_t s,
                        const int* pos_ptr) {
#if defined(STRATA_METAL)
    {
        const size_t rb = kv_row_bytes(kKvFp8, d);
        for (int li = 0; li < b.n; ++li)
            for (int t = keep; t < T; ++t)
                cudaMemcpyAsync(b.ring[li] + (size_t) ((p0 + t) % n) * rb, b.bak[li] + (size_t) t * rb, rb, cudaMemcpyDeviceToDevice, s);
        return;
    }
#endif
    if (T > keep && b.n > 0)
        strata_ds4_launch(ring_restore_batch_kernel, dim3(T - keep, b.n), kThreads, 0, s, b, (long long) p0, n, keep,
                          kv_row_bytes(kKvFp8, d), pos_ptr);
}
void hc_mean(const float* h, int T, int hc, int dim, float* out, long long out_stride, cudaStream_t s) {
#if defined(STRATA_METAL)
    if (ds4_dbg("DS4_SKIP_HCMEAN")) return;
#endif
#if defined(STRATA_METAL)
    // hc_mean_kernel on the Metal dispatch; the launch below is the fallback
    if (strata::dsv41::metal_host::hc_mean(h, T, hc, dim, out, out_stride)) return;
#endif
    if (hc == 4 && (dim % 4 == 0) && (out_stride % 4 == 0) &&
        (((uintptr_t) h | (uintptr_t) out) & 15u) == 0u) {
        strata_ds4_launch(hc_mean_f4_hc4_kernel, dim3(cdiv(dim / 4, kThreads), T), kThreads, 0, s, h, dim, out, out_stride);
    } else {
        strata_ds4_launch(hc_mean_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s, h, hc, dim, out, out_stride);
    }
}
void iota_rows(int* out, int T, int n, int stride, cudaStream_t s) {
#if defined(STRATA_METAL)
    // iota_rows_kernel on the Metal dispatch; the launch below is the fallback
    if (strata::dsv41::metal_host::iota_rows(out, T, n, stride)) return;
#endif
    strata_ds4_launch(iota_rows_kernel, T, 64, 0, s, out, n, stride);
}
void iota_rows_at(int* out, int T, const IotaRows& r, int stride, cudaStream_t s) {
    if (T > 0) strata_ds4_launch(iota_rows_at_kernel, T, 64, 0, s, out, r, stride);
}
void markov_add(float* logits, const uint16_t* E, const uint16_t* H, const int* tok, int V, int R, cudaStream_t s) {
#if defined(STRATA_METAL)
    // markov_kernel on the Metal dispatch (the drafter's Markov bias); the launch below is the fallback
    if (strata::dsv41::metal_host::markov_add(logits, E, H, tok, V, R)) return;
#endif
    strata_ds4_launch(markov_kernel, cdiv(V, kThreads / 32), kThreads, (size_t) R * sizeof(float), s, logits, E, H, tok, V, R);
}
void markov_add_q8(float* logits, const uint16_t* E, const uint8_t* Hq, const int* tok, int V, int R, cudaStream_t s) {
#if defined(STRATA_METAL)
    if (strata::dsv41::metal_host::markov_add_q8(logits, E, Hq, tok, V, R)) return;
#endif
    strata_ds4_launch(markov_kernel_q8, cdiv(V, kThreads / 32), kThreads, (size_t) R * sizeof(float), s, logits, E, Hq, tok, V, R);
}
void markov_share(float* logits, const uint16_t* H, const uint16_t* erow, int vn, int R, cudaStream_t s) {
    strata_ds4_launch(markov_share_kernel, cdiv(vn, kThreads / 32), kThreads, (size_t) R * sizeof(float), s, logits, H, erow, vn, R);
}
void argmax_share(const float* row, int vn, int v0, unsigned* slot, unsigned seq, cudaStream_t s) {
    strata_ds4_launch(argmax_share_kernel, 1, 1024, 0, s, row, vn, v0, slot, seq);
}
void markov_pick(const unsigned* slots, int nm, unsigned seq, int* tok, const uint16_t* E, uint16_t* erow, int R,
                 cudaStream_t s) {
    strata_ds4_launch(markov_pick_kernel, 1, 256, 0, s, slots, nm, seq, tok, E, erow, R);
}
void markov_share_batch(float* logits_base, size_t row_stride, const uint16_t* H, const uint16_t* erows,
                        int n, int T, int step, int vn, int R, cudaStream_t s) {
    const int grid = cdiv(vn, kThreads / 32);
    const int max_nc = std::max(1, std::min(12, (int) (49152u / std::max<size_t>(1u, (size_t) R * sizeof(float)))));
    for (int c0 = 0; c0 < n; c0 += max_nc) {
        const int nc = std::min(max_nc, n - c0);
        const size_t smem = (size_t) nc * (size_t) R * sizeof(float);
        if (nc <= 4)
            strata_ds4_launch(markov_share_batch_kernel<4>, grid, kThreads, smem, s, logits_base, row_stride, H, erows,
                              c0, nc, T, step, vn, R);
        else if (nc <= 8)
            strata_ds4_launch(markov_share_batch_kernel<8>, grid, kThreads, smem, s, logits_base, row_stride, H, erows,
                              c0, nc, T, step, vn, R);
        else
            strata_ds4_launch(markov_share_batch_kernel<12>, grid, kThreads, smem, s, logits_base, row_stride, H, erows,
                              c0, nc, T, step, vn, R);
    }
}
void argmax_share_batch(const float* logits_base, size_t row_stride, int n, int T, int step, int vn, int v0,
                        unsigned* slots_base, int nm, int m, unsigned seq, cudaStream_t s) {
    if (n > 0)
        strata_ds4_launch(argmax_share_batch_kernel, (unsigned) n, 1024, 0, s, logits_base, row_stride, n, T, step,
                          vn, v0, slots_base, nm, m, seq);
}
void markov_pick_batch(const unsigned* slots_base, int n, int T, int step, int W, int nm, unsigned seq,
                       int* toks_base, const uint16_t* E, uint16_t* erows_base, int R, cudaStream_t s) {
    if (n > 0)
        strata_ds4_launch(markov_pick_batch_kernel, (unsigned) n, 256, 0, s, slots_base, n, T, step, W, nm, seq,
                          toks_base, E, erows_base, R);
}
void confidence(const float* x, const uint16_t* E, const int* tok, const float* w, int T, int dim, int R, float* out,
                cudaStream_t s) {
#if defined(STRATA_METAL)
    // confidence_kernel on the Metal dispatch; the launch below is the fallback
    if (strata::dsv41::metal_host::confidence(x, E, tok, w, T, dim, R, out)) return;
#endif
    strata_ds4_launch(confidence_kernel, T, 1024, 0, s, x, E, tok, w, dim, R, out);
}
void confidence_multi(const float* x, const uint16_t* E, const int* toks, const float* w, int n, int T, int W,
                      int dim, int R, float* out, cudaStream_t s) {
    if (n > 0 && T > 0)
        strata_ds4_launch(confidence_multi_kernel, (unsigned) (n * T), 1024, 0, s, x, E, toks, w, T, W, dim, R, out);
}

void engram_dequant(const uint8_t* rows, const uint8_t* scales, int n, int hd, float* out, cudaStream_t s, int fmt,
                    size_t row_stride) {
    const size_t rs = row_stride ? row_stride : (size_t) hd;
#if defined(STRATA_METAL)
    if (strata::dsv41::metal_host::engram_dequant(rows, scales, n, hd, out, fmt, rs)) return;
#endif
    strata_ds4_launch(engram_dequant_kernel, n, kThreads, 0, s, rows, scales, hd, out, fmt, rs);
}

void engram_gate(float* h, const float* kv, const float* w, int hc, int dim, int T, float eps, cudaStream_t s) {
#if defined(STRATA_METAL)
    // engram_gate_kernel on the Metal dispatch; the launch below is the fallback
    if (strata::dsv41::metal_host::engram_gate(h, kv, w, hc, dim, T, eps)) return;
#endif
    strata_ds4_launch(engram_gate_kernel, dim3(hc, T), 1024, 0, s, h, kv, w, hc, dim, eps);
}

void gather_rows(const float* x, const Gather& g, int n, int cols, float* out, cudaStream_t s) {
#if defined(STRATA_METAL)
    // gather_kernel on the Metal dispatch; the launch below is the fallback
    if (strata::dsv41::metal_host::gather_rows(x, &g, n, cols, out)) return;
#endif
#if !defined(STRATA_METAL)
    if (n > 0 && strata::ds4::s53::gather_f4_ok(cols, (uintptr_t) x, (uintptr_t) out)) {
        const int cols4 = cols >> 2;
        strata_ds4_launch(gather_f4_kernel, dim3(cdiv(cols4, kThreads), n), kThreads, 0, s, x, g, cols4, out);
        return;
    }
#endif
    if (n > 0) strata_ds4_launch(gather_kernel, dim3(cdiv(cols, kThreads), n), kThreads, 0, s, x, g, cols, out);
}

void combine(const float* ed, const float* cpu, const float* sh, const Combine& c, int T, int dim, float* out,
             cudaStream_t s) {
#if defined(STRATA_METAL)
    // combine_kernel on the Metal dispatch; the launch below is the fallback
    if (strata::dsv41::metal_host::combine(ed, cpu, sh, &c, T, dim, out)) return;
#endif
    for (int t0 = 0; t0 < T; t0 += kCombineChunk) {
        const int nt = T - t0 < kCombineChunk ? T - t0 : kCombineChunk;
        CombineChunk cc{};
        for (int t = 0; t < nt; ++t) {
            cc.n[t] = c.n[t0 + t];
            cc.cpu[t] = c.cpu[t0 + t];
            for (int j = 0; j < kPicks; ++j) {
                cc.row[t][j] = c.row[t0 + t][j];
                cc.w[t][j] = c.w[t0 + t][j];
            }
        }
        const float* cpu_p = cpu != nullptr ? cpu + (size_t) t0 * dim : nullptr;
        const float* sh_p = sh != nullptr ? sh + (size_t) t0 * dim : nullptr;
        float* out_p = out + (size_t) t0 * dim;
#if !defined(STRATA_METAL)
        if (strata::ds4::s39::can_use_f4_aligned(
                dim, (uintptr_t) ed | (uintptr_t) cpu_p | (uintptr_t) sh_p | (uintptr_t) out_p,
                strata::ds4::s39::vec_s39_enabled())) {
            const int dim4 = dim >> 2;
            strata_ds4_launch(combine_f4_kernel, dim3(cdiv(dim4, kThreads), nt), kThreads, 0, s,
                              ed, cpu_p, sh_p, cc, dim4, out_p);
        } else
#endif
        strata_ds4_launch(combine_kernel, dim3(cdiv(dim, kThreads), nt), kThreads, 0, s,
                          ed, cpu_p, sh_p, cc, dim, out_p);
    }
}

void logits_p2p_put_2d(const float* src_part, float* lead_logits, int rows, int vn, int V, int v0,
                       const unsigned* ack_flag, unsigned* done_flag, unsigned seq, unsigned* cnt, cudaStream_t s) {
    if (rows <= 0 || vn <= 0 || V <= 0) return;
    const int vn4 = vn >> 2, V4 = V >> 2, v04 = v0 >> 2;
    const size_t total = (size_t) rows * (size_t) vn4;
    const int blocks = std::max(1, std::min(64, (int) ((total + kThreads - 1) / kThreads)));
    strata_ds4_launch(logits_p2p_put_2d_kernel, blocks, kThreads, 0, s,
                      src_part, lead_logits, rows, vn4, V4, v04, ack_flag, done_flag, seq, cnt);
}

void xfer_put(const Xfer& x, unsigned* flag, unsigned seq, unsigned* cnt, cudaStream_t s) {
    size_t total = 0;
    for (int i = 0; i < x.n; ++i) total += x.bytes[i] / 16;
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(64, (total + kThreads - 1) / kThreads));
    strata_ds4_launch(xfer_put_kernel, blocks, kThreads, 0, s, x, flag, seq, cnt);
    // (another GPU, or the host, waits for this flag: on Windows the put must not sit in the queue - #303: two RTX 3080s
    //  hung at the first hand-off, the receiver spinning on a flag whose writer had never been submitted)
    win_submit(s);
}
void win_submit(cudaStream_t s) {
#if defined(_WIN32)
    static const bool on = [] {
        const char* v = std::getenv("DS4_WIN_SUBMIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (on) {
        (void) cudaStreamQuery(s);
        (void) cudaGetLastError();
    }
#else
    (void) s;
#endif
}
void xfer_get(const Xfer& x, const unsigned* flag, unsigned seq, cudaStream_t s) {
    size_t total = 0;
    for (int i = 0; i < x.n; ++i) total += x.bytes[i] / 16;
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(64, (total + kThreads - 1) / kThreads));
    strata_ds4_launch(xfer_get_kernel, blocks, kThreads, 0, s, x, flag, seq);
}
void wait_flags(const unsigned* flags, int n, int stride, unsigned seq, cudaStream_t s) {
    if (n > 0) strata_ds4_launch(wait_flags_kernel, 1, 32, 0, s, flags, n, stride, seq);
}
void tab_set(const unsigned long long* pairs, int n, cudaStream_t s) {
    if (n > 0) strata_ds4_launch(tab_set_kernel, (n + 127) / 128, 128, 0, s, pairs, n);
}
namespace {
struct P2pWatchdogHostState {
    std::mutex mu;
    unsigned* host_word = nullptr;
    unsigned* dev_word = nullptr;
};
P2pWatchdogHostState& p2p_wd_state() {
    static P2pWatchdogHostState st;
    return st;
}
}  // namespace

bool init_p2p_watchdog() {
#if defined(STRATA_METAL)
    return true;
#else
    auto& st = p2p_wd_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.host_word == nullptr) {
        void* ptr = nullptr;
        if (cudaHostAlloc(&ptr, 64, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        std::memset(ptr, 0, 64);
        void* dptr = nullptr;
        if (cudaHostGetDevicePointer(&dptr, ptr, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            cudaFreeHost(ptr);
            return false;
        }
        st.host_word = reinterpret_cast<unsigned*>(ptr);
        st.dev_word = reinterpret_cast<unsigned*>(dptr);
    }
    *reinterpret_cast<volatile unsigned*>(st.host_word) = strata::ds4::s68::kWdStatusOk;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const uint64_t t_ns = strata::ds4::s68::watchdog_timeout_ns(strata::ds4::s68::p2p_watchdog_ms_setting());
    unsigned* const dptr = st.dev_word;
    const bool ok = (cudaMemcpyToSymbol(c_p2p_wd_timeout_ns, &t_ns, sizeof(t_ns)) == cudaSuccess) &&
                    (cudaMemcpyToSymbol(c_p2p_wd_abort_ptr, &dptr, sizeof(dptr)) == cudaSuccess);
    if (!ok) (void) cudaGetLastError();
    return ok;
#endif
}

void p2p_watchdog_trigger_abort() {
    auto& st = p2p_wd_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.host_word != nullptr) {
        *reinterpret_cast<volatile unsigned*>(st.host_word) = strata::ds4::s68::kWdStatusHostAbort;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
}

uint32_t p2p_watchdog_status() {
    auto& st = p2p_wd_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.host_word == nullptr) return strata::ds4::s68::kWdStatusOk;
    std::atomic_thread_fence(std::memory_order_acquire);
    return static_cast<uint32_t>(*reinterpret_cast<volatile unsigned*>(st.host_word));
}

void set_flag(unsigned* flag, unsigned v, cudaStream_t s) {
    strata_ds4_launch(set_flag_kernel, 1, 1, 0, s, flag, v);
    win_submit(s);   // (the writer on another GPU waits for this acknowledgement before its next put - #384)
}
void allreduce(float* x, int n, const ArGroup& a, int mi, unsigned seq, unsigned* cnt, cudaStream_t s,
               const unsigned* seq_ptr, unsigned seq_off) {
    const int slot = (int) (seq % (unsigned) a.slots);
    if (a.nm == 2 && a.p2p_mode > 0 && a.p2p_data[0] != nullptr && a.p2p_data[1] != nullptr) {
        const int peer = 1 - mi;
        const int n4 = n / 4;
        const int blocks = std::max(1, std::min(64, cdiv(n4, kThreads)));
        if (a.p2p_mode == 2) {
            strata_ds4_launch(ar2_p2p_put_f16_kernel, blocks, kThreads, 0, s, x, n4, a.p2p_data[peer], a.p2p_flags[peer],
                              a.stride, a.slots, seq, seq_ptr, seq_off, cnt);
            strata_ds4_launch(ar2_p2p_sum_f16_kernel, blocks, kThreads, 0, s, x, n4, a.p2p_data[mi], a.p2p_flags[mi],
                              a.stride, a.slots, seq, seq_ptr, seq_off);
        } else {
            strata_ds4_launch(ar2_p2p_put_f32_kernel, blocks, kThreads, 0, s, x, n4, a.p2p_data[peer], a.p2p_flags[peer],
                              a.stride, a.slots, seq, seq_ptr, seq_off, cnt);
            strata_ds4_launch(ar2_p2p_sum_f32_kernel, blocks, kThreads, 0, s, x, n4, a.p2p_data[mi], a.p2p_flags[mi],
                              a.stride, a.slots, seq, seq_ptr, seq_off);
        }
        return;
    }
    if (a.nm > 2 && a.sums != nullptr && a.bflags != nullptr) {   // (the reduce-scatter: ar_rs_kernel)
        static const bool f16 = [] {
            const char* e = std::getenv("DS4_AR_F16");
            return e != nullptr && std::atoi(e) != 0;   // opt-in: no gain measured on 4x R9700 (21.8 vs 21.9 tok/s)   // (on unless DS4_AR_F16=0)
        }();
        const int n4 = n / 4;
        const int blocks = std::max(1, std::min(kArBlocks, cdiv(n4, kThreads)));
        if (f16)
            strata_ds4_launch(ar_rs16_kernel, blocks, kThreads, 0, s, x, n4, a.data, a.sums, a.stride, a.bflags, a.nm, mi, slot, a.slots, seq);
        else
            strata_ds4_launch(ar_rs_kernel, blocks, kThreads, 0, s, x, n4, a.data, a.sums, a.stride, a.bflags, a.nm, mi, slot, a.slots, seq);
        return;
    }
    Xfer xp;
    xp.n = 1;
    xp.src[0] = x;
    xp.dst[0] = a.data + ((size_t) mi * a.slots + slot) * a.stride;
    xp.bytes[0] = (size_t) n * 4;
    xfer_put(xp, a.flags + ((size_t) mi * a.slots + slot) * 32, seq, cnt, s);
    const int n4 = n / 4;
    const int blocks = std::max(1, std::min(64, cdiv(n4, kThreads)));
    strata_ds4_launch(ar_sum_kernel, blocks, kThreads, 0, s, x, n4, a.data, a.stride, a.flags, a.nm, mi, slot, a.slots, seq);
}

void kv_rows(uint8_t* ring, uint16_t* ext, int64_t p0, int n, int d, float* x, int len, long long stride,
             const Finish& f, int T, uint8_t* backup, cudaStream_t s, float* qx, int nq, long long qstride,
             const Finish* fq, const int* pos_ptr) {
    if (len > 2 * kThreads) {
        if (qx != nullptr && fq != nullptr && nq > 0) finish(qx, nq, len, qstride, *fq, s);
        ring_to_ext(ring, ext, p0, n, d, s, pos_ptr);
        finish(x, T, len, stride, f, s);
        ext_to_ring(ext, ring, p0, n, T, d, s, backup, pos_ptr);
        return;
    }
    const int blocks = n + (qx != nullptr && fq != nullptr && nq > 0 ? nq : 0);
    strata_ds4_launch(kv_rows_kernel, blocks, kThreads, 0, s, ring, ext, (long long) p0, n, d, x, len, stride, f, T,
                      backup, qx, qstride, fq != nullptr ? *fq : Finish(), pos_ptr);
}

void add_part_rows(float* out, int T, int dim, const float* part, size_t stride, const int* flag, cudaStream_t s) {
    if (T < 1 || dim <= 0 || (dim & 3) != 0) return;
    strata_ds4_launch(add_part_rows_kernel, dim3(std::max(1, cdiv(dim / 4, kThreads)), T), kThreads, 0, s, out, dim / 4,
                      part, stride, flag);
}

bool late_post(float* out, int T, int dim, const float* part, size_t stride, const int* flag, const HcPost& hp,
               cudaStream_t s) {
    if (T < 1 || dim <= 0 || (dim & 3) != 0 || hp.dim != dim || hp.hc < 1 || hp.hc > 8 || hp.res == nullptr ||
        hp.out == nullptr)
        return false;
    strata_ds4_launch(late_post_kernel, dim3(std::max(1, cdiv(dim / 4, kThreads)), T), kThreads, 0, s, out, dim / 4,
                      part, stride, flag, hp);
    return true;
}

bool allreduce_post(float* x, int n, const ArGroup& a, int mi, unsigned seq, unsigned* cnt, cudaStream_t s,
                    const HcPost& hp, const unsigned* seq_ptr, unsigned seq_off) {
    (void) cnt;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (a.p2p_data[0] != nullptr && a.p2p_data[1] != nullptr &&
        a.p2p_flags[0] != nullptr && a.p2p_flags[1] != nullptr && hp.res != nullptr && hp.out != nullptr &&
        strata::ds4::s34::ar2_p2p_post_eligible(a.nm, a.p2p_mode, a.slots, hp.hc, hp.dim, n, a.stride,
                                                strata::ds4::s34::ar_post_max_t())) {
        {
            const int peer = 1 - mi;
            const int n4 = n / 4;
            const int blocks = strata::ds4::s34::ar2_p2p_post_blocks(n4, kThreads);
            if (a.p2p_mode == 2)
                strata_ds4_launch(ar2_p2p_post_kernel<true>, blocks, kThreads, 0, s, x, n4, a.p2p_data[peer],
                                  a.p2p_data[mi], a.p2p_flags[peer], a.p2p_flags[mi], a.stride, a.slots, seq, seq_ptr,
                                  seq_off, mi, hp);
            else
                strata_ds4_launch(ar2_p2p_post_kernel<false>, blocks, kThreads, 0, s, x, n4, a.p2p_data[peer],
                                  a.p2p_data[mi], a.p2p_flags[peer], a.p2p_flags[mi], a.stride, a.slots, seq, seq_ptr,
                                  seq_off, mi, hp);
            return true;
        }
    }
#else
    (void) x; (void) n; (void) a; (void) mi; (void) seq; (void) s; (void) hp; (void) seq_ptr; (void) seq_off;
#endif
    return false;
}

// Wave S29: Zero-spill Volta SM70 FP16 + per-row FP32 absmax scale pack/unpack kernels (1CatRT #2345 math).
// 1 CTA (512 threads, 2 CTAs/SM) per row r in [0, n_rows), dim multiple of 8 (e.g. 5120 -> 1280 float4s / 640 uint4s).
// Wave S37-B: Single-read register-cached pack_h_fp16_scaled_kernel (2.00x fewer HBM2 reads for dim <= 6144, 0 spills).
__global__ void __launch_bounds__(512, 2) pack_h_fp16_scaled_kernel(
    const float* __restrict__ src_f32, uint16_t* __restrict__ dst_f16, float* __restrict__ dst_scales, int dim) {
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float4* row4 = reinterpret_cast<const float4*>(src_f32 + (size_t) r * (size_t) dim);
    const int n4 = dim >> 2;

    float amax = 0.0f;
    float4 c0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 c1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 c2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const bool reg_fast = (n4 <= 1536);
    if (reg_fast) {
        if (tid < n4) {
            c0 = __ldg(row4 + tid);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c0.z), fabsf(c0.w))));
        }
        if (tid + 512 < n4) {
            c1 = __ldg(row4 + tid + 512);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(c1.x), fabsf(c1.y)), fmaxf(fabsf(c1.z), fabsf(c1.w))));
        }
        if (tid + 1024 < n4) {
            c2 = __ldg(row4 + tid + 1024);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(c2.x), fabsf(c2.y)), fmaxf(fabsf(c2.z), fabsf(c2.w))));
        }
    } else {
        for (int i = tid; i < n4; i += 512) {
            const float4 v = __ldg(row4 + i);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    __shared__ float s_wmax[16];
    if (lane == 0) s_wmax[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 16) ? s_wmax[lane] : 0.0f;
#pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, mask));
        if (lane == 0) {
            const float sc = (m > 0.0f) ? (m / 65504.0f) : 1.0f;
            dst_scales[r] = sc;
            s_wmax[0] = (m > 0.0f) ? (65504.0f / m) : 0.0f;
        }
    }
    __syncthreads();
    const float inv_s = s_wmax[0];
    uint2* out2 = reinterpret_cast<uint2*>(dst_f16 + (size_t) r * (size_t) dim);
    auto store_f4 = [&](int idx, float4 v) {
        const __half2 lo = __floats2half2_rn(v.x * inv_s, v.y * inv_s);
        const __half2 hi = __floats2half2_rn(v.z * inv_s, v.w * inv_s);
        const uint2 p = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(out2 + idx), "r"(p.x), "r"(p.y) : "memory");
#else
        out2[idx] = p;
#endif
    };
    if (reg_fast) {
        if (tid < n4) store_f4(tid, c0);
        if (tid + 512 < n4) store_f4(tid + 512, c1);
        if (tid + 1024 < n4) store_f4(tid + 1024, c2);
    } else {
        for (int i = tid; i < n4; i += 512) store_f4(i, __ldg(row4 + i));
    }
}

// Wave S37-B: 128-bit uint4 vectorized unpack_h_fp16_scaled_kernel (2.00x fewer NV6 P2P read transactions, 0 spills).
__global__ void __launch_bounds__(512, 2) unpack_h_fp16_scaled_kernel(
    const uint16_t* __restrict__ src_f16, const float* __restrict__ src_scales, float* __restrict__ dst_f32, int dim) {
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float sc = __ldg(src_scales + r);
    const int n8 = dim >> 3;
    const uint4* in4 = reinterpret_cast<const uint4*>(src_f16 + (size_t) r * (size_t) dim);
    float4* out4 = reinterpret_cast<float4*>(dst_f32 + (size_t) r * (size_t) dim);
    if ((dim & 7) == 0) {
        for (int i = tid; i < n8; i += 512) {
            const uint4 q = __ldg(in4 + i);
            const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&q.x));
            const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&q.y));
            const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&q.z));
            const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&q.w));
            const float4 o0 = make_float4(a0.x * sc, a0.y * sc, a1.x * sc, a1.y * sc);
            const float4 o1 = make_float4(b0.x * sc, b0.y * sc, b1.x * sc, b1.y * sc);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out4 + 2 * i),     "f"(o0.x), "f"(o0.y), "f"(o0.z), "f"(o0.w) : "memory");
            asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out4 + 2 * i + 1), "f"(o1.x), "f"(o1.y), "f"(o1.z), "f"(o1.w) : "memory");
#else
            out4[2 * i] = o0;
            out4[2 * i + 1] = o1;
#endif
        }
        return;
    }
    const uint2* in2 = reinterpret_cast<const uint2*>(src_f16 + (size_t) r * (size_t) dim);
    const int n4 = dim >> 2;
    for (int i = tid; i < n4; i += 512) {
        const uint2 p = in2[i];
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&p.x));
        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&p.y));
        const float4 o = make_float4(lo.x * sc, lo.y * sc, hi.x * sc, hi.y * sc);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out4 + i), "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w) : "memory");
#else
        out4[i] = o;
#endif
    }
}

void pack_h_fp16_scaled(const float* src_f32, uint16_t* dst_f16, float* dst_scales, int n_rows, int dim, cudaStream_t s) {
    if (n_rows <= 0 || dim <= 0) return;
    strata_ds4_launch(pack_h_fp16_scaled_kernel, n_rows, 512, 0, s, src_f32, dst_f16, dst_scales, dim);
}

void unpack_h_fp16_scaled(const uint16_t* src_f16, const float* src_scales, float* dst_f32, int n_rows, int dim, cudaStream_t s) {
    if (n_rows <= 0 || dim <= 0) return;
    strata_ds4_launch(unpack_h_fp16_scaled_kernel, n_rows, 512, 0, s, src_f16, src_scales, dst_f32, dim);
}

// Wave S66-C: 1-launch 0-spill gather/scatter helpers for non-contiguous mixed uses_cand indexer partitions.
#if !defined(STRATA_METAL)
__global__ void __launch_bounds__(256) idx_pack_rows_kernel(
    const float* __restrict__ iq_src, const float* __restrict__ iw_src, const int* __restrict__ cand_src,
    int iq_stride, int cand_stride, IdxPackMap map, float* __restrict__ iq_dst, float* __restrict__ iw_dst,
    int* __restrict__ cand_dst) {
    const int dst_r = (int) blockIdx.x;
    const int src_r = (int) map.get(dst_r);
    const int tid = (int) threadIdx.x;
    const float* qin = iq_src + (size_t) src_r * (size_t) iq_stride;
    float* qout = iq_dst + (size_t) dst_r * (size_t) iq_stride;
    if ((iq_stride & 3) == 0) {
        const float4* qin4 = reinterpret_cast<const float4*>(qin);
        float4* qout4 = reinterpret_cast<float4*>(qout);
        const int n4 = iq_stride >> 2;
        for (int i = tid; i < n4; i += 256) qout4[i] = qin4[i];
    } else {
        for (int i = tid; i < iq_stride; i += 256) qout[i] = qin[i];
    }
    if (tid < 16) {
        const float4* win4 = reinterpret_cast<const float4*>(iw_src + (size_t) src_r * 64u);
        float4* wout4 = reinterpret_cast<float4*>(iw_dst + (size_t) dst_r * 64u);
        wout4[tid] = win4[tid];
    }
    if (cand_src != nullptr && cand_dst != nullptr && cand_stride > 0) {
        const int* cin = cand_src + (size_t) src_r * (size_t) cand_stride;
        int* cout = cand_dst + (size_t) dst_r * (size_t) cand_stride;
        if ((cand_stride & 3) == 0) {
            const int4* cin4 = reinterpret_cast<const int4*>(cin);
            int4* cout4 = reinterpret_cast<int4*>(cout);
            const int c4 = cand_stride >> 2;
            for (int i = tid; i < c4; i += 256) cout4[i] = cin4[i];
        } else {
            for (int i = tid; i < cand_stride; i += 256) cout[i] = cin[i];
        }
    }
}

__global__ void __launch_bounds__(256) idx_unpack_topk_kernel(
    const int* __restrict__ topk_src, int topk_stride, IdxPackMap map, int* __restrict__ topk_dst) {
    const int src_r = (int) blockIdx.x;
    const int dst_r = (int) map.get(src_r);
    const int tid = (int) threadIdx.x;
    const int* tin = topk_src + (size_t) src_r * (size_t) topk_stride;
    int* tout = topk_dst + (size_t) dst_r * (size_t) topk_stride;
    if ((topk_stride & 3) == 0) {
        const int4* tin4 = reinterpret_cast<const int4*>(tin);
        int4* tout4 = reinterpret_cast<int4*>(tout);
        const int t4 = topk_stride >> 2;
        for (int i = tid; i < t4; i += 256) tout4[i] = tin4[i];
    } else {
        for (int i = tid; i < topk_stride; i += 256) tout[i] = tin[i];
    }
}
#endif

void idx_pack_rows(const float* iq_src, const float* iw_src, const int* cand_src, int heads, int hd,
                   int cand_stride, const IdxPackMap& map, int n_rows, float* iq_dst, float* iw_dst,
                   int* cand_dst, cudaStream_t s) {
    if (n_rows <= 0 || heads <= 0 || hd <= 0) return;
    const int iq_stride = heads * hd;
#if defined(STRATA_METAL)
    for (int i = 0; i < n_rows; ++i) {
        const int src_r = (int) map.get(i);
        (void) cudaMemcpyAsync(iq_dst + (size_t) i * (size_t) iq_stride,
                               iq_src + (size_t) src_r * (size_t) iq_stride,
                               (size_t) iq_stride * sizeof(float), cudaMemcpyDeviceToDevice, s);
        (void) cudaMemcpyAsync(iw_dst + (size_t) i * 64u, iw_src + (size_t) src_r * 64u,
                               64u * sizeof(float), cudaMemcpyDeviceToDevice, s);
        if (cand_src != nullptr && cand_dst != nullptr && cand_stride > 0) {
            (void) cudaMemcpyAsync(cand_dst + (size_t) i * (size_t) cand_stride,
                                   cand_src + (size_t) src_r * (size_t) cand_stride,
                                   (size_t) cand_stride * sizeof(int), cudaMemcpyDeviceToDevice, s);
        }
    }
#else
    strata_ds4_launch(idx_pack_rows_kernel, n_rows, 256, 0, s, iq_src, iw_src, cand_src, iq_stride, cand_stride,
                      map, iq_dst, iw_dst, cand_dst);
#endif
}

void idx_unpack_topk(const int* topk_src, int topk_stride, const IdxPackMap& map, int n_rows, int* topk_dst,
                     cudaStream_t s) {
    if (n_rows <= 0 || topk_stride <= 0) return;
#if defined(STRATA_METAL)
    for (int i = 0; i < n_rows; ++i) {
        const int dst_r = (int) map.get(i);
        (void) cudaMemcpyAsync(topk_dst + (size_t) dst_r * (size_t) topk_stride,
                               topk_src + (size_t) i * (size_t) topk_stride,
                               (size_t) topk_stride * sizeof(int), cudaMemcpyDeviceToDevice, s);
    }
#else
    strata_ds4_launch(idx_unpack_topk_kernel, n_rows, 256, 0, s, topk_src, topk_stride, map, topk_dst);
#endif
}

int apply_uniform_carveout_kernels(int mode) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDACC__)
    if (!s69::carveout_applies_glue(mode)) return 0;
    int n = 0;
    auto set_c = [&](auto k) { n += s69::set_max_shared_carveout(k); };
    // Mode 1: interleaved glue/streaming decode kernels (eliminates Default <-> MaxShared L1TEX flushes).
    set_c(hc_msn_kernel<0>);
    set_c(hc_msn_kernel<1>);
    set_c(hc_msn_kernel<2>);
    set_c(hc_msn_wide_kernel<0, 1>); set_c(hc_msn_wide_kernel<1, 1>); set_c(hc_msn_wide_kernel<2, 1>);
    set_c(hc_msn_wide_kernel<0, 2>); set_c(hc_msn_wide_kernel<1, 2>); set_c(hc_msn_wide_kernel<2, 2>);
    set_c(hc_msn_wide_kernel<0, 3>); set_c(hc_msn_wide_kernel<1, 3>); set_c(hc_msn_wide_kernel<2, 3>);
    set_c(hc_msn_wide_kernel<0, 6>); set_c(hc_msn_wide_kernel<1, 6>); set_c(hc_msn_wide_kernel<2, 6>);
    set_c(hc_pre_norm_kernel);
    set_c(hc_post_kernel);
    set_c(hc_post_f4_hc4_kernel);
    set_c(hc_post_inplace_kernel);
    set_c(hc_post_inplace_v4_kernel);
    set_c(hc_mean_f4_hc4_kernel);
    set_c(finish_kernel<true, 2>);  set_c(finish_kernel<true, 5>);  set_c(finish_kernel<true>);
    set_c(finish_kernel<false, 2>); set_c(finish_kernel<false, 5>); set_c(finish_kernel<false>);
    set_c(finish_rope_only_kernel);
    set_c(finish_512_q1_kernel);
    set_c(finish_rows_rope_only_kernel);
    set_c(finish_rows_512_q1_kernel);
    set_c(finish_rows_kernel<false, 2>); set_c(finish_rows_kernel<false, 5>); set_c(finish_rows_kernel<false>);
    set_c(finish_rows_scatter_kernel);
    set_c(scatter_kv_rows_kernel);
    set_c(gather_kv_rows_kernel);
    set_c(kv_rows_kernel);
    set_c(ring_to_ext_kernel);
    set_c(ring_to_ext_512_kernel);
    set_c(ring_to_ext_runs_kernel);
    set_c(ring_to_ext_runs_512_kernel);
    set_c(ext_to_ring_kernel);
    set_c(ext_to_ring_runs_kernel);
    set_c(compress_win_runs_r1_kernel);
    set_c(compress_win_runs_kernel);
    set_c(route_publish_kernel);
    set_c(route_ahead_kernel);
    set_c(route_kernel);
    set_c(route_warp384_kernel);
    set_c(publish_kernel);
    set_c(wait_seq_kernel);
    set_c(add_part_rows_kernel);
    set_c(late_post_kernel);
    set_c(ar2_p2p_post_kernel<false>);
    set_c(ar2_p2p_post_kernel<true>);
    set_c(ar2_p2p_put_f32_kernel); set_c(ar2_p2p_sum_f32_kernel);
    set_c(ar2_p2p_put_f16_kernel); set_c(ar2_p2p_sum_f16_kernel);
    set_c(block_max_kernel);
    set_c(block_max_blk8_kernel);
    set_c(block_max_warp_kernel);
    set_c(block_max_slice_blk8_kernel);
    set_c(block_max_slice_kernel);
    set_c(reduce_v7_split_kernel);
    set_c(topkpar::bmax_warp_s1_kernel<32, 4096>); set_c(topkpar::bmax_warp_s2_kernel<32, 4096>);
    set_c(topkpar::bmax_warp_s1_kernel<32, 2048>); set_c(topkpar::bmax_warp_s2_kernel<32, 2048>);
    set_c(topkpar::bmax_warp_s1_kernel<8, 4096>);  set_c(topkpar::bmax_warp_s2_kernel<8, 4096>);
    set_c(topkpar::bmax_warp_s1_kernel<4, 4096>);  set_c(topkpar::bmax_warp_s2_kernel<4, 4096>);
    set_c(topkpar::bmax_warp_s1_kernel<2, 4096>);  set_c(topkpar::bmax_warp_s2_kernel<2, 4096>);
    set_c(topkpar::bmax_warp_s1_kernel<4, 2048>);  set_c(topkpar::bmax_warp_s2_kernel<4, 2048>);
    set_c(topkpar::hist12_kernel);
    set_c(topkpar::pivot12_kernel);
    set_c(topkpar::collect12_kernel);
    set_c(topkpar::finish12_kernel);
    set_c(topk_gather_vals_kernel);
    set_c(topk_merge2_kernel);
    set_c(candunion::cand_invert_kernel);
    set_c(candunion::indexer_m8n8k4_cand_sfx_kernel);
    set_c(candunion::cand_cleanup_kernel);
    set_c(pack_h_fp16_scaled_kernel);
    set_c(unpack_h_fp16_scaled_kernel);
    set_c(idx_pack_rows_kernel);
    set_c(idx_unpack_topk_kernel);
    set_c(engram_gate_kernel);
    set_c(engram_dequant_tok_kernel);
    set_c(engram_dequant_tok_f16_kernel);
    set_c(gather_spilled_fp4_ckv_kernel);
    set_c(iota_rows_kernel);
    set_c(iota_rows_at_kernel);
    if (s69::carveout_applies_dense(mode)) {
        set_c(gemv_f16_kernel);
        set_c(gemv_f16_rows_kernel);
        set_c(gemv_f16_rows_sk_kernel<1>); set_c(gemv_f16_rows_sk_kernel<2>); set_c(gemv_f16_rows_sk_kernel<4>);
        set_c(gemv_bf16_f32_kernel);
        set_c(gemv_regblock_kernel<2, 4, false>); set_c(gemv_regblock_kernel<2, 8, false>);
        set_c(gemv_regblock_kernel<2, 4, true>);  set_c(gemv_regblock_kernel<2, 8, true>);
        set_c(gemv_wfirst_kernel<1, 4, false>);   set_c(gemv_wfirst_kernel<1, 8, false>);
        set_c(gemv_wfirst_kernel<1, 4, true>);    set_c(gemv_wfirst_kernel<1, 8, true>);
        set_c(gemv_wfirst_kernel<4, 8, true>);
    }
    return n;
#else
    (void) mode;
    return 0;
#endif
}

// Wave S69-VMM (DS4_VMM_TOPK_CHECK=0|1, default 0): separate diagnostic topk OOB checker kernel.
// Writes first OOB (layer, row, slot, val, max_valid, p0) into pinned host-mapped memory with system fence
// so the report survives even if a subsequent sparse_attn launch faults the CUDA context.
namespace {
struct VmmTopkCheckState {
    std::mutex mu;
    TopkOobReport* host_rep = nullptr;
    TopkOobReport* dev_rep = nullptr;
};
VmmTopkCheckState& vmm_topk_check_state() {
    static VmmTopkCheckState st;
    return st;
}
}  // namespace

#if !defined(STRATA_METAL)
__global__ void __launch_bounds__(256) vmm_check_topk_bounds_kernel(
    const int* __restrict__ sel, int sel_stride, AttnRows ar, int layer_id, int max_valid_rows,
    TopkOobReport* __restrict__ rep) {
    const int t = (int) blockIdx.x;
    int w0 = 0, n_win = 0, n_sel = 0;
    attn_rows_at(ar, t, w0, n_win, n_sel);
    const int* sl = sel + (size_t) t * (size_t) sel_stride;
    for (int i = (int) threadIdx.x; i < n_sel; i += (int) blockDim.x) {
        const int v = sl[i];
        if (v < 0 || v >= max_valid_rows) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
            const uint32_t prev = atomicAdd_system(&rep->count, 1u);
#else
            const uint32_t prev = atomicAdd(&rep->count, 1u);
#endif
            if (prev == 0u) {
                rep->first_layer = layer_id;
                rep->first_row = t;
                rep->first_slot = i;
                rep->first_bad_val = v;
                rep->first_max_valid = max_valid_rows;
                const uint64_t p0u = (uint64_t) (ar.p0 + ar.t0 + t);
                rep->first_p0_lo = (uint32_t) (p0u & 0xffffffffull);
                rep->first_p0_hi = (uint32_t) (p0u >> 32);
#if !defined(STRATA_USE_HIP)
                __threadfence_system();
#endif
            }
            return;
        }
    }
}
#endif

bool init_vmm_topk_check() {
#if defined(STRATA_METAL)
    return false;
#else
    auto& st = vmm_topk_check_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.host_rep == nullptr) {
        void* ptr = nullptr;
        if (cudaHostAlloc(&ptr, sizeof(TopkOobReport), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        std::memset(ptr, 0, sizeof(TopkOobReport));
        void* dptr = nullptr;
        if (cudaHostGetDevicePointer(&dptr, ptr, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            cudaFreeHost(ptr);
            return false;
        }
        st.host_rep = static_cast<TopkOobReport*>(ptr);
        st.dev_rep = static_cast<TopkOobReport*>(dptr);
    }
    return st.dev_rep != nullptr;
#endif
}

void vmm_check_topk_bounds(const int* sel, int sel_stride, AttnRows ar, int T, int layer_id,
                           int max_valid_rows, cudaStream_t s) {
#if defined(STRATA_METAL)
    (void) sel; (void) sel_stride; (void) ar; (void) T; (void) layer_id; (void) max_valid_rows; (void) s;
#else
    if (sel == nullptr || T <= 0 || sel_stride <= 0) return;
    TopkOobReport* dev_rep = vmm_topk_check_state().dev_rep;
    if (dev_rep == nullptr) return;
    strata_ds4_launch(vmm_check_topk_bounds_kernel, (unsigned) T, 256, 0, s,
                      sel, sel_stride, ar, layer_id, max_valid_rows, dev_rep);
#endif
}

bool read_vmm_topk_oob(TopkOobReport& out, bool reset) {
    out = TopkOobReport{};
#if defined(STRATA_METAL)
    (void) reset;
    return false;
#else
    auto& st = vmm_topk_check_state();
    TopkOobReport* hr = st.host_rep;
    if (hr == nullptr) return false;
    const volatile uint32_t cnt = hr->count;
    if (cnt == 0u) return false;
    std::memcpy(&out, hr, sizeof(TopkOobReport));
    if (reset) std::memset(hr, 0, sizeof(TopkOobReport));
    return true;
#endif
}

}  // namespace strata::ds4
