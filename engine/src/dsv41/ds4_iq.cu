// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/dsv41/ds4_iq.cu - a GGUF's low-bit routed experts on the device (see ds4_iq.cuh).
// Uses Strata's generated GGUF block-layout & codebook header (strata/quant/strata-quant-common.h)
// plus cleanroom Q1_0 (1-bit, 18 B / 128 values) CUDA kernels.
#include "ds4_launch.h"   // strata_ds4_launch: <<<>>> on CUDA and HIP, a dispatch on Metal
#include "ds4_iq.cuh"
#include "ds4_s69_gv100.hpp"
#include "ds4_bsoa_s43.hpp"
#include "ds4_s46_bsoa_shadow.hpp"
#include "ds4_s47_multiword.hpp"
#include "ds4_s48_woa_batch.hpp"
#include "ds4_s52_lt_fullwarm.hpp"
#include "ds4_s57_pigeonhole_grid.hpp"
#include "ds4_s63_bsoa_4cta.hpp"
#include "ds4_sample_s36.hpp"
#if defined(STRATA_METAL)
#include <ds4_metal_host.h>
#endif
#include "ds4_numerics.cuh"
#include "ds4_experts_rule.hpp"

#include <cuda_fp16.h>
#if !defined(STRATA_USE_HIP)
#include <mma.h>
#endif

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <map>
#include <mutex>
#include <unordered_map>

namespace strata::ds4::gguf::iq {
namespace {

constexpr int kWarps = 8, kThreads = kWarps * 32;

// ---------------------------------------------------------------- the types
template <int T>
struct Ty;
template <> struct Ty<kIQ2_XXS> { static constexpr int B = 66, TAB = 512, MIN = 0; };
template <> struct Ty<kIQ2_XS> { static constexpr int B = 74, TAB = 1024, MIN = 0; };
template <> struct Ty<kIQ2_S> { static constexpr int B = 82, TAB = 2048, MIN = 0; };
template <> struct Ty<kIQ3_XXS> { static constexpr int B = 98, TAB = 256, MIN = 0; };
template <> struct Ty<kIQ3_S> { static constexpr int B = 110, TAB = 512, MIN = 0; };
template <> struct Ty<kIQ4_XS> { static constexpr int B = 136, TAB = 4, MIN = 0; };
template <> struct Ty<kQ4_K> { static constexpr int B = 144, TAB = 0, MIN = 1; };
// The 1.5- and 1.75-bit types (IQ1_S, IQ1_M: an 11-bit index into iq1s_grid_gpu, whose 8 values are 4-bit codes) and
// IQ4_NL (32 values a block: its codebook's 16 int8 values are the first 4 words of its table)
template <> struct Ty<kIQ1_S> { static constexpr int B = 50, TAB = 2048, MIN = 0; };
template <> struct Ty<kIQ1_M> { static constexpr int B = 56, TAB = 2048, MIN = 0; };
template <> struct Ty<kIQ4_NL> { static constexpr int B = 18, TAB = 16, MIN = 0; };
template <> struct Ty<kQ2_K> { static constexpr int B = 84, TAB = 0, MIN = 1; };
template <> struct Ty<kQ3_K> { static constexpr int B = 110, TAB = 0, MIN = 0; };
// the dense matrices' 5- and 6-bit K-quants (GEMV only: ds4_iq's mv; not an expert type)
template <> struct Ty<kQ5_K> { static constexpr int B = 176, TAB = 0, MIN = 1; };
template <> struct Ty<kQ6_K> { static constexpr int B = 210, TAB = 0, MIN = 0; };
// Q1_0 (type 41): 128 values = fp16 scale d + 16 bytes of LSB-first sign bits (1 => +d, 0 => -d), 18 bytes/block.
template <> struct Ty<kQ1_0> { static constexpr int B = 18, TAB = 0, MIN = 0; };
// MXFP4 (ds4_gguf.cu's own kernels everywhere else): a block of 32 values, an E8M0 scale then 16 code bytes; the light
// sets take it too
constexpr int kMXFP4 = 39;
template <> struct Ty<kMXFP4> { static constexpr int B = 17, TAB = 0, MIN = 0; };
template <int T> constexpr int kQK = (T == kMXFP4 || T == kIQ4_NL) ? 32 : (T == kQ1_0) ? 128 : 256;   // values a block
template <int T> constexpr int kSB = kQK<T> / 32;   // 32-value sub-blocks per block (1, 4, or 8)
static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82 &&
                  sizeof(block_iq3_xxs) == 98 &&
                  sizeof(block_iq3_s) == 110 && sizeof(block_iq4_xs) == 136 && sizeof(block_q4_K) == 144 &&
                  sizeof(block_q2_K) == 84 && sizeof(block_q3_K) == 110 && sizeof(block_iq1_s) == 50 &&
                  sizeof(block_iq1_m) == 56 && sizeof(block_iq4_nl) == 18 && sizeof(block_q1_0) == 18,
              "block sizes");

template <int T>
__host__ __device__ __forceinline__ size_t row_bytes_t(int k) { return (size_t) (k / kQK<T>) * Ty<T>::B; }

// the type's codebook into shared memory (u32 words; IQ4_XS: its 16 values, from bytes - an int8 table's alignment)
template <int T>
__device__ __forceinline__ void load_tab(uint32_t* tab) {
    if constexpr (T == kIQ4_XS || T == kIQ4_NL) {
        if (threadIdx.x < 4) {
            const uint8_t* kv = (const uint8_t*) kvalues_iq4nl + 4 * threadIdx.x;
            tab[threadIdx.x] = (uint32_t) kv[0] | (uint32_t) kv[1] << 8 | (uint32_t) kv[2] << 16 | (uint32_t) kv[3] << 24;
        }
    } else if constexpr (Ty<T>::TAB > 0) {
        const uint32_t* src = T == kIQ2_XXS  ? (const uint32_t*) iq2xxs_grid
                              : T == kIQ2_XS ? (const uint32_t*) iq2xs_grid
                              : T == kIQ2_S  ? (const uint32_t*) iq2s_grid
                              : T == kIQ3_XXS ? (const uint32_t*) iq3xxs_grid
                              : T == kIQ1_S || T == kIQ1_M ? (const uint32_t*) iq1s_grid_gpu
                                              : (const uint32_t*) iq3s_grid;
        for (int i = threadIdx.x; i < Ty<T>::TAB; i += blockDim.x) tab[i] = src[i];
    }
}

__device__ __forceinline__ uint32_t ld2(const uint8_t* p) {   // 4 bytes from a 2-byte aligned address
    const uint16_t* q = (const uint16_t*) p;
    return (uint32_t) q[0] | ((uint32_t) q[1] << 16);
}
__device__ __forceinline__ uint32_t ld4(const uint8_t* p) { return *(const uint32_t*) p; }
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
__device__ __forceinline__ uint2 ld_cs_u2(const uint2* p) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
#else
    return *p;
#endif
}
__device__ __forceinline__ uint32_t ld4_cs(const uint8_t* p) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *(const uint32_t*) p;
#endif
}
__device__ __forceinline__ uint16_t ld_cs_u16(const uint8_t* p) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint16_t v;
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
#else
    return *(const uint16_t*) p;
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
__device__ __forceinline__ uint32_t ld2_cs(const uint8_t* p) {
    return (uint32_t) ld_cs_u16(p) | ((uint32_t) ld_cs_u16(p + 2) << 16);
}
__device__ __forceinline__ float h2f(const uint8_t* p) { return __half2float(__ushort_as_half(*(const uint16_t*) p)); }
__device__ __forceinline__ float h2f_cs(const uint8_t* p) { return __half2float(__ushort_as_half(ld_cs_u16(p))); }
template <bool CS> __device__ __forceinline__ uint32_t ld2_m(const uint8_t* p) { return CS ? ld2_cs(p) : ld2(p); }
template <bool CS> __device__ __forceinline__ uint32_t ld4_m(const uint8_t* p) { return CS ? ld4_cs(p) : ld4(p); }
template <bool CS> __device__ __forceinline__ uint16_t ldu16_m(const uint8_t* p) { return CS ? ld_cs_u16(p) : *(const uint16_t*) p; }
template <bool CS> __device__ __forceinline__ uint8_t ldu8_m(const uint8_t* p) { return CS ? ld_cs_u8(p) : *p; }
template <bool CS> __device__ __forceinline__ float h2f_m(const uint8_t* p) { return CS ? h2f_cs(p) : h2f(p); }
// 7 sign bits (bits 0..6 of v) -> the 8 signs, bit 7 their parity (ggml's ksigns_iq2xs)
__device__ __forceinline__ uint32_t ksigns8(uint32_t v) {
    v &= 127u;
    return v | ((__popc(v) & 1u) << 7);
}
// 4 grid bytes with the signs of bits 0..3 of b applied (bit i: byte i negative) - llama.cpp's HIP form, cheap where the
// SIMD byte instructions (__vcmpne4 / __vsub4) are emulated (Volta, RDNA): every grid byte is nonzero and <= 62, so
// (g ^ 0xff) + 1 = -g in each byte with no carry into the next
__device__ __forceinline__ int sgn4(uint32_t g, uint32_t b) {
    const uint32_t lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return (int) ((g ^ (lo * 255u)) + lo);
}
__device__ __forceinline__ int2 tab16(uint32_t q4, const uint32_t* t) {   // vecdotq's get_int_from_table_16
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(t[0], t[1], q4 >> sh), hi = __byte_perm(t[2], t[3], q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}
// iq1s_grid_gpu's 8 values in 4 bytes, 4 bits each (low nibbles: values 0..3, high: 4..7; 0 is -1, 2 is +1) -> the 4
// values as int8 codes 8 (n - 1) + 1, or - 1 when the group's delta is negative: ggml's weight dl ((n - 1) +- 0.125), whose
// dl (2 sc + 1) / 8 is this kernel's per-sub-block scale, is then d * (s0 lo + s1 hi) exactly
__device__ __forceinline__ uint32_t iq1_codes(uint32_t n, bool neg) {
    // Bit-exact 3-inst SWAR (zero __vsub4 emulation on sm_70): n in [0..15] => n*8 <= 120 < 128; bit 7 guards borrow
    const uint32_t bias = neg ? 0x09090909u : 0x07070707u;
    return (((n * 8u) | 0x80808080u) - bias) ^ 0x80808080u;
}
// IQ1_M has no d field: its F16 scale is the top nibbles of its four u16 scales (ggml's dequantize_row_iq1_m)
template <bool CS = false>
__device__ __forceinline__ uint16_t iq1m_d(const uint8_t* b) {
    const uint32_t w0 = ld2_m<CS>(b + 48), w1 = ld2_m<CS>(b + 52);
    return (uint16_t) (((w0 >> 12) & 0x000fu) | ((w0 >> 24) & 0x00f0u) | ((w1 >> 4) & 0x0f00u) | ((w1 >> 16) & 0xf000u));
}
template <bool CS = false>
__device__ __forceinline__ int q3k_scale(const uint8_t* sc, int is) {
    const int lo = is < 8 ? (ldu8_m<CS>(sc + is) & 15) : (ldu8_m<CS>(sc + is - 8) >> 4);
    const int hi = (ldu8_m<CS>(sc + 8 + (is & 3)) >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}
template <bool CS = false>
__device__ __forceinline__ void q4k_scale(const uint8_t* q, int j, int& d, int& m) {   // ggml's get_scale_min_k4
    if (j < 4) {
        d = ldu8_m<CS>(q + j) & 63;
        m = ldu8_m<CS>(q + j + 4) & 63;
    } else {
        const uint8_t qj4 = ldu8_m<CS>(q + j + 4);
        d = (qj4 & 0xF) | ((ldu8_m<CS>(q + j - 4) >> 6) << 4);
        m = (qj4 >> 4) | ((ldu8_m<CS>(q + j) >> 6) << 4);
    }
}

// 4 sign bits -> 4 packed signed int8 bytes: bit == 1 -> +1 (0x01), bit == 0 -> -1 (0xFF).
__device__ __forceinline__ int q10_signs4(uint32_t bits4) {
    const uint32_t e = ((bits4 & 15u) * 0x00204081u) & 0x01010101u;
    return (int) ~(e * 0xFEu);
}

// a 32-value sub-block (kb: its index in the row) as 32 int8 codes and its scales: weight i = d s q_i - m, s and m of
// its half (i < 16: s0, m0; else s1, m1)
struct Sub {
    int q[8];
    float d, m0, m1;
    int s0, s1;
};
// (b: the block's address, ib: the sub-block in it (0 for the 32-value types, 0..3 for Q1_0); the token kernels keep ib fixed a lane)
// CS=true uses ld.global.cs for global streaming weights; strictly CS=false when decoding from SMEM staging buffers.
template <int T, bool CS = false>
__device__ __forceinline__ void decode_b(const uint8_t* __restrict__ b, int ib, const uint32_t* tab, Sub& s) {
    if constexpr (T == kQ1_0) {   // fp16 d, qs[16] (128 sign bits: 4 bytes = 32 bits per sub-block ib in 0..3)
        const uint32_t m32 = ld2_m<CS>(b + 2 + 4 * ib);
#pragma unroll
        for (int t = 0; t < 8; ++t) s.q[t] = q10_signs4(m32 >> (4 * t));
        s.s0 = s.s1 = 1;
        s.d = h2f_m<CS>(b);
        (void) tab;
    } else if constexpr (T == kMXFP4) {   // codes: value j in byte j's low nibble, j + 16 in its high one (any alignment)
        const uint32_t t[4] = {0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu};   // ggml's kvalues_mxfp4
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t* q = b + 1 + 4 * i;
            const int2 v = tab16((uint32_t) ldu8_m<CS>(q) | ((uint32_t) ldu8_m<CS>(q + 1) << 8) |
                                 ((uint32_t) ldu8_m<CS>(q + 2) << 16) | ((uint32_t) ldu8_m<CS>(q + 3) << 24), t);
            s.q[i] = v.x;
            s.q[4 + i] = v.y;
        }
        const uint32_t e = ldu8_m<CS>(b);   // 2^(e - 128): ggml's GGML_E8M0_TO_FP32_HALF (the codes are the E2M1 values doubled)
        s.d = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
        s.s0 = s.s1 = 1;
        (void) ib;
        (void) tab;
    } else if constexpr (T == kIQ2_XXS) {
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t a0 = ld2_m<CS>(q), a1 = ld2_m<CS>(q + 4);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 g = ((const uint2*) tab)[(a0 >> (8 * l)) & 255u];
            const uint32_t sg = ksigns8(a1 >> (7 * l));
            s.q[2 * l] = sgn4(g.x, sg);
            s.q[2 * l + 1] = sgn4(g.y, sg >> 4);
        }
        s.s0 = s.s1 = 2 * (int) (a1 >> 28) + 1;
        s.d = h2f_m<CS>(b) * 0.125f;
    } else if constexpr (T == kIQ2_XS) {   // d, qs[32] u16 (9-bit grid index, 7-bit sign index), scales[8] (two 4-bit)
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t a0 = ld2_m<CS>(q), a1 = ld2_m<CS>(q + 4);
        const uint32_t v[4] = {a0 & 0xffffu, a0 >> 16, a1 & 0xffffu, a1 >> 16};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 g = ((const uint2*) tab)[v[l] & 511u];
            const uint32_t sg = ksigns8(v[l] >> 9);
            s.q[2 * l] = sgn4(g.x, sg);
            s.q[2 * l + 1] = sgn4(g.y, sg >> 4);
        }
        const uint8_t sc = ldu8_m<CS>(b + 66 + ib);
        s.s0 = 2 * (int) (sc & 15) + 1;
        s.s1 = 2 * (int) (sc >> 4) + 1;
        s.d = h2f_m<CS>(b) * 0.125f;
    } else if constexpr (T == kIQ2_S) {
        const uint8_t* qs = b + 2;
        const uint32_t i4 = ld2_m<CS>(qs + 4 * ib), sg4 = ld2_m<CS>(qs + 32 + 4 * ib);
        const uint32_t h = ldu8_m<CS>(b + 66 + ib), sc = ldu8_m<CS>(b + 74 + ib);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 g = ((const uint2*) tab)[((i4 >> (8 * l)) & 255u) | ((h << (8 - 2 * l)) & 0x300u)];
            const uint32_t sg = sg4 >> (8 * l);
            s.q[2 * l] = sgn4(g.x, sg);
            s.q[2 * l + 1] = sgn4(g.y, sg >> 4);
        }
        s.s0 = 2 * (int) (sc & 15) + 1;
        s.s1 = 2 * (int) (sc >> 4) + 1;
        s.d = h2f_m<CS>(b) * 0.125f;
    } else if constexpr (T == kIQ3_XXS) {
        const uint8_t* qs = b + 2;
        const uint32_t w0 = ld2_m<CS>(qs + 8 * ib), w1 = ld2_m<CS>(qs + 8 * ib + 4), aux = ld2_m<CS>(qs + 64 + 4 * ib);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t w = l < 2 ? w0 : w1, sh = 16 * (l & 1);
            const uint32_t sg = ksigns8(aux >> (7 * l));
            s.q[2 * l] = sgn4(tab[(w >> sh) & 255u], sg);
            s.q[2 * l + 1] = sgn4(tab[(w >> (sh + 8)) & 255u], sg >> 4);
        }
        s.s0 = s.s1 = 2 * (int) (aux >> 28) + 1;
        s.d = h2f_m<CS>(b) * 0.25f;
    } else if constexpr (T == kIQ3_S) {
        const uint8_t* qs = b + 2;
        const uint32_t w0 = ld2_m<CS>(qs + 8 * ib), w1 = ld2_m<CS>(qs + 8 * ib + 4);
        const uint32_t h = ldu8_m<CS>(b + 66 + ib), s4 = ld2_m<CS>(b + 74 + 4 * ib);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t w = l < 2 ? w0 : w1, sh = 16 * (l & 1);
            const uint32_t i1 = ((w >> sh) & 255u) | ((h << (8 - 2 * l)) & 256u);
            const uint32_t i2 = ((w >> (sh + 8)) & 255u) | ((h << (7 - 2 * l)) & 256u);
            const uint32_t sg = s4 >> (8 * l);
            s.q[2 * l] = sgn4(tab[i1], sg);
            s.q[2 * l + 1] = sgn4(tab[i2], sg >> 4);
        }
        s.s0 = s.s1 = 1 + 2 * (int) ((ldu8_m<CS>(b + 106 + (ib >> 1)) >> (4 * (ib & 1))) & 15);
        s.d = h2f_m<CS>(b);
    } else if constexpr (T == kIQ4_XS) {
        const uint32_t sh = ldu16_m<CS>(b + 2);
        const int ls = ((ldu8_m<CS>(b + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const uint8_t* qs = b + 8 + 16 * ib;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int2 v = tab16(ld4_m<CS>(qs + 4 * t), tab);
            s.q[t] = v.x;
            s.q[4 + t] = v.y;
        }
        s.s0 = s.s1 = ls - 32;
        s.d = h2f_m<CS>(b);
    } else if constexpr (T == kIQ1_S) {   // d, qs[32] (4 a 32-value sub-block), qh[8] u16: 11-bit grid, 3-bit scale, delta
        const uint32_t qsw = ld2_m<CS>(b + 2 + 4 * ib);
        const uint16_t qh = ldu16_m<CS>(b + 34 + 2 * ib);
        const bool neg = (qh & 0x8000u) != 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g = tab[((qsw >> (8 * l)) & 0xFFu) | (((qh >> (3 * l)) & 7u) << 8)];
            s.q[2 * l] = (int) iq1_codes(g & 0x0F0F0F0Fu, neg);
            s.q[2 * l + 1] = (int) iq1_codes((g >> 4) & 0x0F0F0F0Fu, neg);
        }
        s.s0 = s.s1 = 2 * (int) ((qh >> 12) & 7u) + 1;
        s.d = h2f_m<CS>(b) * 0.125f;
    } else if constexpr (T == kIQ1_M) {   // qs[32], qh[16], scales[8]: no d field; 11-bit grid, two 3-bit scales a 32
        const uint32_t qsw = ld4_m<CS>(b + 4 * ib);
        const uint16_t qh = ldu16_m<CS>(b + 32 + 2 * ib);
        const uint8_t qh0 = (uint8_t) (qh & 0xFFu), qh1 = (uint8_t) (qh >> 8);
        const uint16_t sc = ldu16_m<CS>(b + 48 + 2 * (ib >> 1));
        const int sh = 6 * (ib & 1);
        const uint32_t ii[4] = {(qsw & 0xFFu) | ((uint32_t) (qh0 << 8) & 0x700u),
                                ((qsw >> 8) & 0xFFu) | ((uint32_t) (qh0 << 4) & 0x700u),
                                ((qsw >> 16) & 0xFFu) | ((uint32_t) (qh1 << 8) & 0x700u),
                                ((qsw >> 24) & 0xFFu) | ((uint32_t) (qh1 << 4) & 0x700u)};
        const bool neg[4] = {(qh0 & 0x08u) != 0, (qh0 & 0x80u) != 0, (qh1 & 0x08u) != 0, (qh1 & 0x80u) != 0};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g = tab[ii[l]];
            s.q[2 * l] = (int) iq1_codes(g & 0x0F0F0F0Fu, neg[l]);
            s.q[2 * l + 1] = (int) iq1_codes((g >> 4) & 0x0F0F0F0Fu, neg[l]);
        }
        s.s0 = 2 * (int) ((sc >> sh) & 7u) + 1;
        s.s1 = 2 * (int) ((sc >> (sh + 3)) & 7u) + 1;
        s.d = __half2float(__ushort_as_half(iq1m_d<CS>(b))) * 0.125f;
    } else if constexpr (T == kIQ4_NL) {   // d, qs[16]: a block of 32 values, its codebook's int8 a nibble
        const uint8_t* qs = b + 2;   // (18-byte blocks: even, so ld2's 2-byte alignment - not ld4's 4)
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int2 v = tab16(ld2_m<CS>(qs + 4 * t), tab);
            s.q[t] = v.x;
            s.q[4 + t] = v.y;
        }
        s.s0 = s.s1 = 1;
        s.d = h2f_m<CS>(b);
    } else if constexpr (T == kQ4_K) {
        int sc, m;
        q4k_scale<CS>(b + 4, ib, sc, m);
        const uint8_t* qs = b + 16 + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
#pragma unroll
        for (int t = 0; t < 8; ++t) s.q[t] = (int) ((ld4_m<CS>(qs + 4 * t) >> sh) & 0x0f0f0f0fu);
        s.s0 = s.s1 = sc;
        s.d = h2f_m<CS>(b);
        s.m0 = s.m1 = h2f_m<CS>(b + 2) * (float) m;
    } else if constexpr (T == kQ5_K) {   // d, dmin, scales[12], qh[32], qs[128]: weight = d sc (nibble + 16 hbit) - dmin m
        int sc, m;
        q4k_scale<CS>(b + 4, ib, sc, m);
        const uint8_t* qs = b + 48 + 32 * (ib >> 1);
        const uint8_t* qh = b + 16;
        const int sh = 4 * (ib & 1);
#pragma unroll
        for (int t = 0; t < 8; ++t)
            s.q[t] = (int) (((ld4_m<CS>(qs + 4 * t) >> sh) & 0x0f0f0f0fu) | (((ld4_m<CS>(qh + 4 * t) >> ib) & 0x01010101u) << 4));
        s.s0 = s.s1 = sc;
        s.d = h2f_m<CS>(b);
        s.m0 = s.m1 = h2f_m<CS>(b + 2) * (float) m;
    } else if constexpr (T == kQ6_K) {   // ql[128], qh[64], scales int8[16], d: weight = d sc (q - 32), q 6 bits
        const int h = ib >> 2, quarter = ib & 3;
        const uint8_t* ql = b + 64 * h + (quarter & 1 ? 32 : 0);
        const uint8_t* qh = b + 128 + 32 * h;
        const int sh = 4 * (quarter >> 1);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t x = ((ld2_m<CS>(ql + 4 * t) >> sh) & 0x0f0f0f0fu) | (((ld2_m<CS>(qh + 4 * t) >> (2 * quarter)) & 0x03030303u) << 4);
            s.q[t] = (int) ((((x) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }
        const int off_s = 192 + 8 * h + 2 * quarter;
        s.s0 = (int) (int8_t) ldu8_m<CS>(b + off_s);
        s.s1 = (int) (int8_t) ldu8_m<CS>(b + off_s + 1);
        s.d = h2f_m<CS>(b + 208);
    } else if constexpr (T == kQ2_K) {
        const int n = ib >> 2, j = ib & 3;
        const uint8_t* qs = b + 16 + 32 * n;
#pragma unroll
        for (int t = 0; t < 8; ++t) s.q[t] = (int) ((ld4_m<CS>(qs + 4 * t) >> (2 * j)) & 0x03030303u);
        const int c0 = ldu8_m<CS>(b + 8 * n + 2 * j), c1 = ldu8_m<CS>(b + 8 * n + 2 * j + 1);
        const float dmin = h2f_m<CS>(b + 82);
        s.s0 = c0 & 15;
        s.s1 = c1 & 15;
        s.d = h2f_m<CS>(b + 80);
        s.m0 = dmin * (float) (c0 >> 4);
        s.m1 = dmin * (float) (c1 >> 4);
    } else {   // Q3_K
        const int n = ib >> 2, j = ib & 3;
        const uint8_t* qs = b + 32 + 32 * n;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t ql = (ld2_m<CS>(qs + 4 * t) >> (2 * j)) & 0x03030303u;
            const uint32_t neg = ((~ld2_m<CS>(b + 4 * t)) >> (4 * n + j)) & 0x01010101u;
            s.q[t] = (int) (ql | (neg * 0xFCu));   // (q - 4 in a byte: q + 0xFC, no carry for q <= 3)
        }
        s.s0 = q3k_scale<CS>(b + 96, 8 * n + 2 * j);
        s.s1 = q3k_scale<CS>(b + 96, 8 * n + 2 * j + 1);
        s.d = h2f_m<CS>(b + 108);
    }
}
template <int T, bool CS = false>
__device__ __forceinline__ void decode(const uint8_t* __restrict__ row, int kb, const uint32_t* tab, Sub& s) {
    decode_b<T, CS>(row + (size_t) (kb / kSB<T>) * Ty<T>::B, kb & (kSB<T> - 1), tab, s);
}
// the sub-block against 32 int8 activations (xa: values 0..15, xb: 16..31), before their scale: an exact integer dot,
// its scales in F32 (explicit roundings: every instantiation the same bits)
template <int T>
__device__ __forceinline__ float sub_dot(const Sub& s, const int4& xa, const int4& xb) {
    if constexpr (T == kQ1_0 || T == kMXFP4 || T == kIQ4_NL) {
        // s.s0 == 1 && s.s1 == 1 && Ty<T>::MIN == 0: single exact int32 accumulator chain (bit-exact to lo + hi).
        int acc = __dp4a(s.q[0], xa.x, 0);
        acc = __dp4a(s.q[1], xa.y, acc);
        acc = __dp4a(s.q[2], xa.z, acc);
        acc = __dp4a(s.q[3], xa.w, acc);
        acc = __dp4a(s.q[4], xb.x, acc);
        acc = __dp4a(s.q[5], xb.y, acc);
        acc = __dp4a(s.q[6], xb.z, acc);
        acc = __dp4a(s.q[7], xb.w, acc);
        return __fmul_rn(s.d, (float) acc);
    }
    int lo = __dp4a(s.q[0], xa.x, 0);
    lo = __dp4a(s.q[1], xa.y, lo);
    lo = __dp4a(s.q[2], xa.z, lo);
    lo = __dp4a(s.q[3], xa.w, lo);
    int hi = __dp4a(s.q[4], xb.x, 0);
    hi = __dp4a(s.q[5], xb.y, hi);
    hi = __dp4a(s.q[6], xb.z, hi);
    hi = __dp4a(s.q[7], xb.w, hi);
    float v = __fmul_rn(s.d, (float) (s.s0 * lo + s.s1 * hi));
    if constexpr (Ty<T>::MIN) {
        int sl = __dp4a(0x01010101, xa.x, 0);
        sl = __dp4a(0x01010101, xa.y, sl);
        sl = __dp4a(0x01010101, xa.z, sl);
        sl = __dp4a(0x01010101, xa.w, sl);
        int sh = __dp4a(0x01010101, xb.x, 0);
        sh = __dp4a(0x01010101, xb.y, sh);
        sh = __dp4a(0x01010101, xb.z, sh);
        sh = __dp4a(0x01010101, xb.w, sh);
        v = __fsub_rn(v, __fadd_rn(__fmul_rn(s.m0, (float) sl), __fmul_rn(s.m1, (float) sh)));
    }
    return v;
}

// values [8 p, 8 p + 8) of sub-block kb, as F32 (the prompt sets' tiles)
template <int T>
__device__ __forceinline__ void deq8(const uint8_t* __restrict__ row, int kb, int p, const uint32_t* tab, float* w) {
    const int ib = kb & (kSB<T> - 1);
    const uint8_t* b = row + (size_t) (kb / kSB<T>) * Ty<T>::B;
    if constexpr (T == kQ1_0) {
        const float d = h2f(b), nd = -d;
        const uint8_t bits = b[2 + 4 * ib + p];
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = ((bits >> j) & 1u) ? d : nd;
        (void) tab;
    } else if constexpr (T == kIQ2_XXS) {
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t a1 = ld2(q + 4);
        const uint2 g = ((const uint2*) tab)[q[p]];
        const uint32_t v = (a1 >> (7 * p)) & 127u, sg = v | ((__popc(v) & 1u) << 7);
        const float dl = h2f(b) * (float) (2 * (int) (a1 >> 28) + 1) * 0.125f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = (float) ((j < 4 ? g.x >> (8 * j) : g.y >> (8 * (j - 4))) & 255u);
            w[j] = (sg >> j) & 1u ? -(dl * gv) : dl * gv;
        }
    } else if constexpr (T == kIQ2_XS) {
        const uint16_t v = ((const uint16_t*) (b + 2 + 8 * ib))[p];
        const uint2 g = ((const uint2*) tab)[v & 511u];
        const uint32_t sg = ksigns8(v >> 9);
        const uint8_t sc = b[66 + ib];
        const float dl = h2f(b) * (float) (2 * (int) (p < 2 ? sc & 15 : sc >> 4) + 1) * 0.125f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = (float) ((j < 4 ? g.x >> (8 * j) : g.y >> (8 * (j - 4))) & 255u);
            w[j] = (sg >> j) & 1u ? -(dl * gv) : dl * gv;
        }
    } else if constexpr (T == kIQ2_S) {
        const uint8_t* qs = b + 2;
        const uint32_t idx = qs[4 * ib + p] | ((((uint32_t) b[66 + ib]) << (8 - 2 * p)) & 0x300u);
        const uint32_t sg = qs[32 + 4 * ib + p], sc = b[74 + ib];
        const uint2 g = ((const uint2*) tab)[idx];
        const float dl = h2f(b) * (float) (2 * (int) (p < 2 ? sc & 15 : sc >> 4) + 1) * 0.125f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = (float) ((j < 4 ? g.x >> (8 * j) : g.y >> (8 * (j - 4))) & 255u);
            w[j] = (sg >> j) & 1u ? -(dl * gv) : dl * gv;
        }
    } else if constexpr (T == kIQ3_XXS || T == kIQ3_S) {
        const uint8_t* qs = b + 2;
        uint32_t g1, g2, sg;
        float dl;
        if constexpr (T == kIQ3_XXS) {
            const uint32_t aux = ld2(qs + 64 + 4 * ib), v = (aux >> (7 * p)) & 127u;
            g1 = tab[qs[8 * ib + 2 * p]];
            g2 = tab[qs[8 * ib + 2 * p + 1]];
            sg = v | ((__popc(v) & 1u) << 7);
            dl = h2f(b) * (float) (2 * (int) (aux >> 28) + 1) * 0.25f;
        } else {
            const uint32_t h = b[66 + ib];
            g1 = tab[qs[8 * ib + 2 * p] | ((h << (8 - 2 * p)) & 256u)];
            g2 = tab[qs[8 * ib + 2 * p + 1] | ((h << (7 - 2 * p)) & 256u)];
            sg = b[74 + 4 * ib + p];
            dl = h2f(b) * (float) (1 + 2 * (int) ((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15));
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = (float) ((j < 4 ? g1 >> (8 * j) : g2 >> (8 * (j - 4))) & 255u);
            w[j] = (sg >> j) & 1u ? -(dl * gv) : dl * gv;
        }
    } else if constexpr (T == kIQ4_XS) {
        const uint32_t sh = *(const uint16_t*) (b + 2);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = h2f(b) * (float) (ls - 32);
        const uint8_t* qs = b + 8 + 16 * ib + 8 * (p & 1);
        const int8_t* kv = (const int8_t*) tab;
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = dl * (float) kv[p < 2 ? qs[j] & 15 : qs[j] >> 4];
    } else if constexpr (T == kIQ1_S) {
        const uint16_t qh = ((const uint16_t*) (b + 34))[ib];
        const uint32_t g = tab[b[2 + 4 * ib + p] | (((qh >> (3 * p)) & 7u) << 8)];
        const uint32_t c0 = iq1_codes(g & 0x0F0F0F0Fu, (qh & 0x8000u) != 0);
        const uint32_t c1 = iq1_codes((g >> 4) & 0x0F0F0F0Fu, (qh & 0x8000u) != 0);
        const float dl = h2f(b) * (float) (2 * (int) ((qh >> 12) & 7u) + 1) * 0.125f;
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = dl * (float) (int8_t) (c0 >> (8 * j));
#pragma unroll
        for (int j = 0; j < 4; ++j) w[4 + j] = dl * (float) (int8_t) (c1 >> (8 * j));
    } else if constexpr (T == kIQ1_M) {
        const uint8_t* qs = b + 4 * ib;
        const uint8_t qh0 = b[32 + 2 * ib], qh1 = b[33 + 2 * ib], qh = p < 2 ? qh0 : qh1;
        const uint16_t sc = ((const uint16_t*) (b + 48))[ib >> 1];
        const uint32_t g = tab[qs[p] | ((uint32_t) (qh << (p & 1 ? 4 : 8)) & 0x700u)];
        const bool neg = (p & 1 ? qh & 0x80u : qh & 0x08u) != 0;
        const uint32_t c0 = iq1_codes(g & 0x0F0F0F0Fu, neg), c1 = iq1_codes((g >> 4) & 0x0F0F0F0Fu, neg);
        const int sh = (int) ((sc >> (6 * (ib & 1) + (p < 2 ? 0 : 3))) & 7u);
        const float dl = __half2float(__ushort_as_half(iq1m_d(b))) * (float) (2 * sh + 1) * 0.125f;
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = dl * (float) (int8_t) (c0 >> (8 * j));
#pragma unroll
        for (int j = 0; j < 4; ++j) w[4 + j] = dl * (float) (int8_t) (c1 >> (8 * j));
    } else if constexpr (T == kIQ4_NL) {
        const float dl = h2f(b);
        const uint8_t* qs = b + 2 + 8 * (p & 1);
        const int8_t* kv = (const int8_t*) tab;
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = dl * (float) kv[p < 2 ? qs[j] & 15 : qs[j] >> 4];
    } else if constexpr (T == kQ4_K) {
        int sc, m;
        q4k_scale(b + 4, ib, sc, m);
        const float d1 = h2f(b) * (float) sc, m1 = h2f(b + 2) * (float) m;
        const uint8_t* qs = b + 16 + 32 * (ib >> 1) + 8 * p;
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = d1 * (float) ((ib & 1) ? qs[j] >> 4 : qs[j] & 15) - m1;
    } else if constexpr (T == kQ2_K) {
        const int n = ib >> 2, jj = ib & 3;
        const int c = b[8 * n + 2 * jj + (p >> 1)];
        const float dl = h2f(b + 80) * (float) (c & 15), ml = h2f(b + 82) * (float) (c >> 4);
        const uint8_t* qs = b + 16 + 32 * n + 8 * p;
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = dl * (float) ((qs[j] >> (2 * jj)) & 3) - ml;
    } else {   // Q3_K
        const int n = ib >> 2, jj = ib & 3;
        const float dl = h2f(b + 108) * (float) q3k_scale(b + 96, 8 * n + 2 * jj + (p >> 1));
        const uint8_t* qs = b + 32 + 32 * n + 8 * p;
        const uint8_t* hm = b + 8 * p;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            w[j] = dl * (float) ((int) ((qs[j] >> (2 * jj)) & 3) - (((hm[j] >> (4 * n + jj)) & 1) ? 0 : 4));
    }
}


// ---------------------------------------------------------------- the token kernels' faster decode (CUDA only)
// The token kernels (gate_up_kernel / down_kernel) are bound by instructions per weight, not by memory, so on CUDA a type may
// decode through a larger shared-memory table that folds more of the work into one lookup.  The arithmetic is unchanged
// (the same integer codes into the same dp4a sums, the same F32 scales in the same order), so the results are the same bits.
#if !defined(STRATA_USE_HIP)
template <int T> struct Fast { static constexpr int WORDS = 0; };   // 0: this type decodes as decode<T>
// IQ1_M: the 12-bit (neg, 11-bit grid index) -> its 8 int8 codes (iq1_codes with the sub-block delta's sign), 2 words
template <> struct Fast<kIQ1_M> { static constexpr int WORDS = 8192; };
// Q1_0: 256-entry byte -> 8 signed int8 codes (+1/-1), 2 KiB shared memory (computed in 1 step across 256 threads, zero global reads).
template <> struct Fast<kQ1_0> { static constexpr int WORDS = 512; };
__device__ __align__(16) const uint2 kIq1mCodes[4096] = {
#include "ds4_iq1m_codes.inc"
};
#else
template <int T> struct Fast { static constexpr int WORDS = 0; };
#endif
// F: whether the fast form is wanted (the kernels of many rows a pass are bound by the dot products and their registers, and the
// larger codebook's shared memory costs them occupancy: they keep decode<T>)
template <int T, bool F = true> constexpr int kTabWords = F && Fast<T>::WORDS > 0 ? Fast<T>::WORDS : (Ty<T>::TAB > 0 ? Ty<T>::TAB : 1);

// Persistent grids (blocks looping over work items) only for the types with a codebook worth keeping in the block (8 KiB and
// more); the others run a block (tile, group) as before - their blocks leave at once when the group is empty.
#if defined(STRATA_USE_HIP)
template <int T>
constexpr bool kPersist = false;   // (HIP keeps the release grids)
#else
template <int T>
constexpr bool kPersist = false;   // Volta sm_70: direct grid beats persistent loop on IQ1_S/IQ1_M/IQ2_S
#endif

template <int T, bool F = true>
__device__ __forceinline__ void load_tab_fast(uint32_t* tab) {
    if constexpr (!F || Fast<T>::WORDS == 0) {
        load_tab<T>(tab);
#if !defined(STRATA_USE_HIP)
    } else if constexpr (T == kIQ1_M) {   // a copy of the generated table (ds4_iq1m_codes.inc): 2048 x 16 bytes
        const uint4* src = (const uint4*) kIq1mCodes;
        uint4* dst = (uint4*) tab;
        for (int j = threadIdx.x; j < 2048; j += blockDim.x) dst[j] = src[j];
    } else if constexpr (T == kQ1_0) {   // 256-entry byte -> 8 signed int8s (+1/-1), 1 op per thread
        static_assert(kThreads == 256, "Q1_0 fast table requires 256 threads");
        const uint32_t i = threadIdx.x;
        ((uint2*) tab)[i] = make_uint2((uint32_t) q10_signs4(i & 15u), (uint32_t) q10_signs4(i >> 4));
#endif
    }
}
template <int T, bool F = true, bool CS = true>
__device__ __forceinline__ void decode_fast_b(const uint8_t* __restrict__ b, int ib, const uint32_t* tab, Sub& s) {
    if constexpr (!F || Fast<T>::WORDS == 0) {
        decode_b<T, CS>(b, ib, tab, s);
    } else if constexpr (T == kQ1_0) {
        const uint32_t m32 = ld2_m<CS>(b + 2 + 4 * ib);
        const uint2* t2 = (const uint2*) tab;
        const uint2 c0 = t2[m32 & 255u];
        const uint2 c1 = t2[(m32 >> 8) & 255u];
        const uint2 c2 = t2[(m32 >> 16) & 255u];
        const uint2 c3 = t2[m32 >> 24];
        s.q[0] = (int) c0.x;
        s.q[1] = (int) c0.y;
        s.q[2] = (int) c1.x;
        s.q[3] = (int) c1.y;
        s.q[4] = (int) c2.x;
        s.q[5] = (int) c2.y;
        s.q[6] = (int) c3.x;
        s.q[7] = (int) c3.y;
        s.s0 = s.s1 = 1;
        s.d = h2f_m<CS>(b);
    } else if constexpr (T == kIQ1_M) {   // (56-byte blocks in 1120-byte rows at 256-aligned offsets: 8-byte aligned)
        const uint32_t qsw = ld4_m<CS>(b + 4 * ib);
        const uint32_t qhw = ldu16_m<CS>(b + 32 + 2 * ib);
        const uint2 sw = make_uint2(ld4_m<CS>(b + 48), ld4_m<CS>(b + 52));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i = ((qsw >> (8 * l)) & 255u) | ((l < 3 ? qhw << (8 - 4 * l) : qhw >> 4) & 0xF00u);
            const uint2 c = ((const uint2*) tab)[i];
            s.q[2 * l] = (int) c.x;
            s.q[2 * l + 1] = (int) c.y;
        }
        const uint32_t word = ib < 4 ? sw.x : sw.y;
        const uint32_t sc16 = (ib & 2 ? word >> 16 : word) & 0xffffu;
        const int sh = 6 * (ib & 1);
        s.s0 = 2 * (int) ((sc16 >> sh) & 7u) + 1;
        s.s1 = 2 * (int) ((sc16 >> (sh + 3)) & 7u) + 1;
        const uint32_t d16 = (sw.x >> 12 & 0xfu) | ((sw.x >> 24) & 0xf0u) | ((sw.y >> 4) & 0xf00u) | ((sw.y >> 16) & 0xf000u);
        s.d = __half2float(__ushort_as_half((uint16_t) d16)) * 0.125f;
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float swiglu(float gv, float uv, float limit) {   // (ds4_gguf.cu's)
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    return __fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv))), uv);
}
__device__ __forceinline__ bool group(const Args& a, int grp, const uint8_t*& blob, int& m0, int& m1) {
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

// ---------------------------------------------------------------- token / window experts
// RW rows a warp, 32 / RW lanes a row (a lane a sub-block a step), their sums over those lanes
template <int RW>
__device__ __forceinline__ float lanes_sum(float v) {
#pragma unroll
    for (int o = 16 / RW; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
constexpr int kGuRW = 1, kDnRW = 2;   // rows a warp: gate / up (n_embd 5120: 10 sub-blocks a lane), down (2304: 9)

// grid (n_ff / (8 RW TILES), groups): RW rows of the gate and of the up a warp, NE of the group's entries a pass (each
// sub-block decoded once for them) -> h = the clamped swiglu; TILES > 1 amortizes 8 KiB codebook SMEM init across rows.
template <int T, int NE, int RW = kGuRW, bool F = true, int TILES = 1>
__global__ void __launch_bounds__(kThreads, 2) gate_up_kernel(const Args a, int groups) {
    constexpr int LPR = 32 / RW;
    constexpr int kBPS = kSB<T>, kStep = LPR / kBPS;   // sub-blocks a block; blocks a lane steps
    static_assert(LPR % kBPS == 0, "a lane keeps one sub-block position");
    __shared__ __align__(16) uint32_t tab[kTabWords<T, F>];
    bool loaded = false;   // (the codebook once a block, when its first live item comes: a block of empty groups leaves at once)
    const int lane32 = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int row_off = wp * RW + lane32 / LPR, lane = lane32 % LPR;
    const int ib0 = lane & (kBPS - 1), blk0 = lane / kBPS;
    const size_t rb = row_bytes_t<T>(a.n_embd);
    const int nsb = a.n_embd / 32, nblk = nsb / kBPS;
    const int ntile = a.n_ff / (kWarps * RW);
    const int ng = a.grp_ptr != nullptr ? *a.n_groups : groups;
    const int total = kPersist<T> ? ng * ntile : 1;
    for (int item = kPersist<T> ? blockIdx.x : 0; item < total; item += kPersist<T> ? gridDim.x : 1) {
        const int grp = kPersist<T> ? item / ntile : blockIdx.y, tile = kPersist<T> ? item % ntile : blockIdx.x;
        const uint8_t* blob;
        int m0, m1;
        if (!group(a, grp, blob, m0, m1)) continue;   // (uniform)
        if (!loaded) {
            load_tab_fast<T, F>(tab);
            __syncthreads();
            loaded = true;
        }
        const int row_base = (kPersist<T> ? tile : tile * TILES) * (kWarps * RW) + row_off;
        for (int mm = m0; mm < m1; mm += NE) {
            const int ne = min(NE, m1 - mm);
            if (NE == 1 || ne == 1) {
                const int e = a.grp_ptr != nullptr ? a.grp_ent[mm] : mm;
                const int xr0 = a.grp_ptr != nullptr ? e >> 3 : 0;
#pragma unroll 1
                for (int ti = 0; ti < TILES; ++ti) {
                    const int row = row_base + ti * (kWarps * RW);
                    if (row >= a.n_ff) break;
                    const uint8_t* g = blob + a.tr[0] + (size_t) row * rb;
                    const uint8_t* u = blob + a.tr[1] + (size_t) row * rb;
                    float ag0 = 0.0f, au0 = 0.0f;
                    for (int blk = blk0; blk < nblk; blk += kStep) {
                        const int kb = blk * kBPS + ib0;
                        Sub sg, su;
                        decode_fast_b<T, F>(g + (size_t) blk * Ty<T>::B, ib0, tab, sg);
                        decode_fast_b<T, F>(u + (size_t) blk * Ty<T>::B, ib0, tab, su);
                        const int4* xp = (const int4*) (a.xq + (size_t) xr0 * a.n_embd + (size_t) kb * 32);
                        const int4 xa = xp[0], xb = xp[1];
                        const float dx = a.xd[(size_t) xr0 * nsb + kb];
                        ag0 = fmaf(dx, sub_dot<T>(sg, xa, xb), ag0);
                        au0 = fmaf(dx, sub_dot<T>(su, xa, xb), au0);
                    }
                    const float gv = lanes_sum<RW>(ag0), uv = lanes_sum<RW>(au0);
                    if (lane == 0) a.h[(size_t) e * a.n_ff + row] = swiglu(gv, uv, a.limit);
                }
                continue;
            }
            if constexpr (NE > 1) {
                int es[NE];
#pragma unroll
                for (int i = 0; i < NE; ++i)
                    es[i] = i < ne ? (a.grp_ptr != nullptr ? a.grp_ent[mm + i] : mm + i) : 0;
#pragma unroll 1
                for (int ti = 0; ti < TILES; ++ti) {
                    const int row = row_base + ti * (kWarps * RW);
                    if (row >= a.n_ff) break;
                    const uint8_t* g = blob + a.tr[0] + (size_t) row * rb;
                    const uint8_t* u = blob + a.tr[1] + (size_t) row * rb;
                    float ag[NE], au[NE];
#pragma unroll
                    for (int i = 0; i < NE; ++i) ag[i] = au[i] = 0.0f;
                    for (int blk = blk0; blk < nblk; blk += kStep) {
                        const int kb = blk * kBPS + ib0;
                        Sub sg, su;
                        decode_fast_b<T, F>(g + (size_t) blk * Ty<T>::B, ib0, tab, sg);
                        decode_fast_b<T, F>(u + (size_t) blk * Ty<T>::B, ib0, tab, su);
#pragma unroll
                        for (int i = 0; i < NE; ++i)
                            if (i < ne) {
                                const int xr = a.grp_ptr != nullptr ? es[i] >> 3 : 0;
                                const int4* xp = (const int4*) (a.xq + (size_t) xr * a.n_embd + (size_t) kb * 32);
                                const int4 xa = xp[0], xb = xp[1];
                                const float dx = a.xd[(size_t) xr * nsb + kb];
                                ag[i] = fmaf(dx, sub_dot<T>(sg, xa, xb), ag[i]);
                                au[i] = fmaf(dx, sub_dot<T>(su, xa, xb), au[i]);
                            }
                    }
#pragma unroll
                    for (int i = 0; i < NE; ++i)
                        if (i < ne) {
                            const float gv = lanes_sum<RW>(ag[i]), uv = lanes_sum<RW>(au[i]);
                            if (lane == 0) a.h[(size_t) es[i] * a.n_ff + row] = swiglu(gv, uv, a.limit);
                        }
                }
            }
        }
    }
}

// grid (n_embd / (8 RW), groups): RW rows of the down a warp for NE entries a pass, against their int8 h -> part
template <int T, int NE, int RW = kDnRW, bool F = true>
__global__ void __launch_bounds__(kThreads, 2) down_kernel(const Args a, int groups) {
    constexpr int LPR = 32 / RW;
    constexpr int kBPS = kSB<T>, kStep = LPR / kBPS;   // sub-blocks a block; blocks a lane steps
    static_assert(LPR % kBPS == 0, "a lane keeps one sub-block position");
    __shared__ __align__(16) uint32_t tab[kTabWords<T, F>];
    bool loaded = false;
    const int lane32 = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int row_off = wp * RW + lane32 / LPR, lane = lane32 % LPR;
    const int ib0 = lane & (kBPS - 1), blk0 = lane / kBPS;
    const size_t rb = row_bytes_t<T>(a.n_ff);
    const int nsb = a.n_ff / 32, nblk = nsb / kBPS;
    const int ntile = a.n_embd / (kWarps * RW);
    const int ng = a.grp_ptr != nullptr ? *a.n_groups : groups;
    const int total = kPersist<T> ? ng * ntile : 1;
    for (int item = kPersist<T> ? blockIdx.x : 0; item < total; item += kPersist<T> ? gridDim.x : 1) {
        const int grp = kPersist<T> ? item / ntile : blockIdx.y, tile = kPersist<T> ? item % ntile : blockIdx.x;
        const uint8_t* blob;
        int m0, m1;
        if (!group(a, grp, blob, m0, m1)) continue;
        if (!loaded) {
            load_tab_fast<T, F>(tab);
            __syncthreads();
            loaded = true;
        }
        const int row = tile * (kWarps * RW) + row_off;
        const uint8_t* d = blob + a.tr[2] + (size_t) row * rb;
        for (int mm = m0; mm < m1; mm += NE) {
            const int ne = min(NE, m1 - mm);
            if (NE == 1 || ne == 1) {
                const int e = a.grp_ptr != nullptr ? a.grp_ent[mm] : mm;
                float ad0 = 0.0f;
                for (int blk = blk0; blk < nblk; blk += kStep) {
                    const int kb = blk * kBPS + ib0;
                    Sub sd;
                    decode_fast_b<T, F>(d + (size_t) blk * Ty<T>::B, ib0, tab, sd);
                    const int4* hp = (const int4*) (a.hq + (size_t) e * a.n_ff + (size_t) kb * 32);
                    const int4 ha = hp[0], hb = hp[1];
                    ad0 = fmaf(a.hd[(size_t) e * nsb + kb], sub_dot<T>(sd, ha, hb), ad0);
                }
                const float v = lanes_sum<RW>(ad0);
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
                for (int blk = blk0; blk < nblk; blk += kStep) {
                    const int kb = blk * kBPS + ib0;
                    Sub sd;
                    decode_fast_b<T, F>(d + (size_t) blk * Ty<T>::B, ib0, tab, sd);
#pragma unroll
                    for (int i = 0; i < NE; ++i)
                        if (i < ne) {
                            const int4* hp = (const int4*) (a.hq + (size_t) es[i] * a.n_ff + (size_t) kb * 32);
                            const int4 ha = hp[0], hb = hp[1];
                            ad[i] = fmaf(a.hd[(size_t) es[i] * nsb + kb], sub_dot<T>(sd, ha, hb), ad[i]);
                        }
                }
#pragma unroll
                for (int i = 0; i < NE; ++i)
                    if (i < ne) {
                        const float v = lanes_sum<RW>(ad[i]);
                        if (lane == 0) a.part[(size_t) es[i] * a.n_embd + row] = v;
                    }
            }
        }
    }
}

// Volta 2-rows-per-subwarp down_kernel (8 rows/warp = 4 x 8-lane sub-warps x 2 rows, LPR=8, kStep=1):
// eliminates half-warp tail waste on odd nblk (TP=2 member 0 n_ff=1280 => nblk=5), cuts codebook loads 4x,
// and reuses hq/hd across 2 output rows. Bit-exact (0 ULP) with down_kernel<T, NE, 4> across all NE!
template <int T, int NE, bool F = true, int TILES = 1>
__global__ void __launch_bounds__(kThreads, 2) down_pair_kernel(const Args a, int groups) {
    static_assert(kSB<T> == 8, "down_pair_kernel requires 256-value block types (kSB == 8)");
    __shared__ __align__(16) uint32_t tab[kTabWords<T, F>];
    const int grp = (int) blockIdx.y, tile = (int) blockIdx.x;
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, grp, blob, m0, m1)) return;
    load_tab_fast<T, F>(tab);
    __syncthreads();
    const int lane32 = threadIdx.x & 31;
    const int subw = lane32 >> 3;   // 0..3
    const int ib0 = lane32 & 7;     // 0..7
    const int nsb = a.n_ff / 32, nblk = nsb / 8;
    const size_t rb = row_bytes_t<T>(a.n_ff);
    const int row_base = (tile * TILES * kWarps + (threadIdx.x >> 5)) * 8 + subw * 2;
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        if (NE == 1 || ne == 1) {
            const int e = a.grp_ptr != nullptr ? a.grp_ent[mm] : mm;
#pragma unroll 1
            for (int ti = 0; ti < TILES; ++ti) {
                const int row0 = row_base + ti * (kWarps * 8);
                if (row0 >= a.n_embd) break;
                const uint8_t* d0 = blob + a.tr[2] + (size_t) row0 * rb;
                const uint8_t* d1 = d0 + rb;
                float ad0 = 0.0f, ad1 = 0.0f;
                for (int blk = 0; blk < nblk; ++blk) {
                    const int kb = blk * 8 + ib0;
                    const int4* hp = (const int4*) (a.hq + (size_t) e * a.n_ff + (size_t) kb * 32);
                    const int4 ha = hp[0], hb = hp[1];
                    const float hdv = a.hd[(size_t) e * nsb + kb];
                    Sub sd;
                    decode_fast_b<T, F>(d0 + (size_t) blk * Ty<T>::B, ib0, tab, sd);
                    ad0 = fmaf(hdv, sub_dot<T>(sd, ha, hb), ad0);
                    decode_fast_b<T, F>(d1 + (size_t) blk * Ty<T>::B, ib0, tab, sd);
                    ad1 = fmaf(hdv, sub_dot<T>(sd, ha, hb), ad1);
                }
                const float v0 = lanes_sum<4>(ad0);
                const float v1 = lanes_sum<4>(ad1);
                if (ib0 == 0) {
                    a.part[(size_t) e * a.n_embd + row0] = v0;
                    a.part[(size_t) e * a.n_embd + row0 + 1] = v1;
                }
            }
            continue;
        }
        if constexpr (NE > 1) {
            int es[NE];
#pragma unroll
            for (int i = 0; i < NE; ++i)
                es[i] = i < ne ? (a.grp_ptr != nullptr ? a.grp_ent[mm + i] : mm + i) : 0;
#pragma unroll 1
            for (int ti = 0; ti < TILES; ++ti) {
                const int row0 = row_base + ti * (kWarps * 8);
                if (row0 >= a.n_embd) break;
                const uint8_t* d0 = blob + a.tr[2] + (size_t) row0 * rb;
                const uint8_t* d1 = d0 + rb;
                float ad0[NE], ad1[NE];
#pragma unroll
                for (int i = 0; i < NE; ++i) ad0[i] = ad1[i] = 0.0f;
                for (int blk = 0; blk < nblk; ++blk) {
                    const int kb = blk * 8 + ib0;
                    Sub sd0, sd1;
                    decode_fast_b<T, F>(d0 + (size_t) blk * Ty<T>::B, ib0, tab, sd0);
                    decode_fast_b<T, F>(d1 + (size_t) blk * Ty<T>::B, ib0, tab, sd1);
#pragma unroll
                    for (int i = 0; i < NE; ++i)
                        if (i < ne) {
                            const int4* hp = (const int4*) (a.hq + (size_t) es[i] * a.n_ff + (size_t) kb * 32);
                            const int4 ha = hp[0], hb = hp[1];
                            const float hdv = a.hd[(size_t) es[i] * nsb + kb];
                            ad0[i] = fmaf(hdv, sub_dot<T>(sd0, ha, hb), ad0[i]);
                            ad1[i] = fmaf(hdv, sub_dot<T>(sd1, ha, hb), ad1[i]);
                        }
                }
#pragma unroll
                for (int i = 0; i < NE; ++i)
                    if (i < ne) {
                        const float v0 = lanes_sum<4>(ad0[i]);
                        const float v1 = lanes_sum<4>(ad1[i]);
                        if (ib0 == 0) {
                            a.part[(size_t) es[i] * a.n_embd + row0] = v0;
                            a.part[(size_t) es[i] * a.n_embd + row0 + 1] = v1;
                        }
                    }
            }
        }
    }
}

// ---------------------------------------------------------------- the prompt path's sets
constexpr int BM = 64, BN = 64, TM = 4, TN = 4;
static_assert((BM / TM) * (BN / TN) == kThreads, "one output tile a thread");

// F32 FMAs (any device): a block RM rows (64, or 16 for experts of a few rows: a short prompt's) x BN outputs, a 32-value
// sub-block of K a step, the weights dequantised into shared memory (each thread 8 values of a row), each thread RT x TN
// outputs.  (deq8 is the tile loader a tensor-core form takes too.)
template <int T, bool GATE_UP, int RM = BM>
__global__ void __launch_bounds__(kThreads) set_kernel(const SetArgs a) {
    constexpr int RT = RM / (kThreads / (BN / TN));
    static_assert(RT >= 1 && RT * (kThreads / (BN / TN)) == RM, "the block's rows");
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    __shared__ float wg[32][BN + 1];
    __shared__ float wu[GATE_UP ? 32 : 1][BN + 1];
    __shared__ float xs[RM][33];
    __shared__ int src[RM];
    __shared__ int ep_meta[RM >= 64 ? 3 : 1];
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * RM;
    if (r0 >= hi || hi - lo <= a.skip_le) return;   // (uniform; skip_le: the light kernels' experts)
    if (a.skip_ge > 0 && hi - lo >= a.skip_ge) return;   // (the caller's FP16 GEMMs')
    load_tab<T>(tab);
    const int nr = min(RM, hi - r0);
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = row_bytes_t<T>(K);
    const int tid = (int) threadIdx.x;
    if (tid < RM) src[tid] = tid < nr ? (GATE_UP ? a.idx[r0 + tid] : r0 + tid) : -1;
    if constexpr (RM >= 64) {
        if (tid == 0) {
            ep_meta[0] = r0;
            ep_meta[1] = nr;
            ep_meta[2] = c0;
        }
    }
    __syncthreads();
    const int ty = tid / (BN / TN), tx = tid % (BN / TN);
    const int tr = tid >> 2, tq = tid & 3;
    float ag[RT][TN], au[RT][TN];
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) ag[i][j] = au[i][j] = 0.0f;
    for (int kb = 0; kb < K / 32; ++kb) {
        float w8[8];
        deq8<T>(blob + a.tr[GATE_UP ? 0 : 2] + (size_t) (c0 + tr) * rb, kb, tq, tab, w8);
#pragma unroll
        for (int j = 0; j < 8; ++j) wg[tq * 8 + j][tr] = w8[j];
        if (GATE_UP) {
            deq8<T>(blob + a.tr[1] + (size_t) (c0 + tr) * rb, kb, tq, tab, w8);
#pragma unroll
            for (int j = 0; j < 8; ++j) wu[tq * 8 + j][tr] = w8[j];
        }
        for (int i = tid; i < RM * 32; i += kThreads) {
            const int r = i / 32, c = i % 32, sr = src[r];
            float v = 0.0f;
            if (sr >= 0) {
                const size_t at = (size_t) sr * a.ldx + (size_t) kb * 32 + c;
                v = GATE_UP ? a.xf[at] : __half2float(__ushort_as_half(a.xh[at]));
            }
            xs[r][c] = v;
        }
        __syncthreads();
        auto step_kk = [&](int kk) {
            float xv[RT], gw[TN], uw[TN];
#pragma unroll
            for (int i = 0; i < RT; ++i) xv[i] = xs[ty * RT + i][kk];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                gw[j] = wg[kk][tx * TN + j];
                if (GATE_UP) uw[j] = wu[kk][tx * TN + j];
            }
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    ag[i][j] = fmaf(xv[i], gw[j], ag[i][j]);
                    if (GATE_UP) au[i][j] = fmaf(xv[i], uw[j], au[i][j]);
                }
        };
        if constexpr (RM >= 64) {
#pragma unroll 1
            for (int kk = 0; kk < 32; ++kk) step_kk(kk);
        } else {
#pragma unroll 8
            for (int kk = 0; kk < 32; ++kk) step_kk(kk);
        }
        __syncthreads();
    }
    const int ep_r0 = (RM >= 64) ? ep_meta[0] : r0;
    const int ep_nr = (RM >= 64) ? ep_meta[1] : nr;
    const int ep_c0 = (RM >= 64) ? ep_meta[2] : c0;
#pragma unroll
    for (int i = 0; i < RT; ++i) {
        const int r = ty * RT + i;
        if (r >= ep_nr) continue;
        const size_t lr = (size_t) (ep_r0 + r);
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int c = ep_c0 + tx * TN + j;
            if (GATE_UP) a.h[lr * a.ldo + c] = __half_as_ushort(__float2half_rn(swiglu(ag[i][j], au[i][j], a.limit)));
            else a.y[lr * a.ldo + c] = ag[i][j];
        }
    }
}

#if !defined(STRATA_USE_HIP)
// the same on the tensor cores (sm_70+): 8 warps each 16 rows x 32 outputs, the tiles F16 in shared memory
constexpr int kLdT = 40;
__device__ __forceinline__ void store_w8_half(__half* dst, const float* w8) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 530
    const __half2 h0 = __float22half2_rn(make_float2(w8[0], w8[1]));
    const __half2 h1 = __float22half2_rn(make_float2(w8[2], w8[3]));
    const __half2 h2 = __float22half2_rn(make_float2(w8[4], w8[5]));
    const __half2 h3 = __float22half2_rn(make_float2(w8[6], w8[7]));
    uint4 v;
    v.x = *reinterpret_cast<const unsigned*>(&h0);
    v.y = *reinterpret_cast<const unsigned*>(&h1);
    v.z = *reinterpret_cast<const unsigned*>(&h2);
    v.w = *reinterpret_cast<const unsigned*>(&h3);
    *reinterpret_cast<uint4*>(dst) = v;
#else
#pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = __float2half_rn(w8[j]);
#endif
}

template <int T, bool GATE_UP>
__global__ void __launch_bounds__(kThreads) set_tc_kernel(const SetArgs a) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    constexpr int BM = 64, BN = 64;
    struct Tiles {
        __half x[BM][kLdT], wg[BN][kLdT], wu[GATE_UP ? BN : 1][kLdT];
    };
    static_assert(sizeof(Tiles) >= (size_t) (kThreads / 32) * 16 * 16 * sizeof(float), "the warps' output tiles");
    __shared__ __align__(32) unsigned char smem[sizeof(Tiles)];
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    __shared__ int src[BM];
    Tiles& Tl = *reinterpret_cast<Tiles*>(smem);
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * BM;
    if (r0 >= hi) return;
    if (hi - lo <= a.skip_le || (a.skip_ge > 0 && hi - lo >= a.skip_ge)) return;
    const int nr = min(BM, hi - r0), c0 = blockIdx.y * BN;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const size_t rb = row_bytes_t<T>(K);
    const int tid = threadIdx.x, warp = tid >> 5;
    if (Ty<T>::TAB > 0) load_tab<T>(tab);
    if (tid < BM) src[tid] = tid < nr ? (GATE_UP ? a.idx[r0 + tid] : r0 + tid) : -1;
    __syncthreads();
    const int wm_ = warp >> 1, wn = (warp & 1) * 2;
    wm::fragment<wm::accumulator, 16, 16, 16, float> fg[2], fu[2];
    for (int j = 0; j < 2; ++j) {
        wm::fill_fragment(fg[j], 0.0f);
        wm::fill_fragment(fu[j], 0.0f);
    }
    const uint16_t* x16_src = GATE_UP ? a.xf16 : a.xh;
    const bool x16_vec = x16_src != nullptr && (((uintptr_t) x16_src & 15u) == 0u) && ((a.ldx & 7) == 0);
    const bool xf_vec = GATE_UP && a.xf16 == nullptr && (((uintptr_t) a.xf & 15u) == 0u) && ((a.ldx & 7) == 0);
    const int tr = tid >> 2, tq = tid & 3;
    for (int kb = 0; kb < K / 32; ++kb) {
        for (int m = 0; m < (GATE_UP ? 2 : 1); ++m) {
            float w8[8];
            deq8<T>(blob + a.tr[GATE_UP ? m : 2] + (size_t) (c0 + tr) * rb, kb, tq, tab, w8);
            __half* dst = m == 0 ? &Tl.wg[tr][tq * 8] : &Tl.wu[tr][tq * 8];
            store_w8_half(dst, w8);
        }
        const int sr = src[tr];
        if (x16_vec) {
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (sr >= 0) v = *reinterpret_cast<const uint4*>(x16_src + (size_t) sr * a.ldx + (size_t) kb * 32 + tq * 8);
            *reinterpret_cast<uint4*>(&Tl.x[tr][tq * 8]) = v;
        } else if (xf_vec) {
            if (sr >= 0) {
                const float* p = a.xf + (size_t) sr * a.ldx + (size_t) kb * 32 + tq * 8;
                const float4 f0 = *reinterpret_cast<const float4*>(p);
                const float4 f1 = *reinterpret_cast<const float4*>(p + 4);
                const float x8[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
                store_w8_half(&Tl.x[tr][tq * 8], x8);
            } else {
                *reinterpret_cast<uint4*>(&Tl.x[tr][tq * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else if (sr >= 0) {
            const size_t base = (size_t) sr * a.ldx + (size_t) kb * 32 + tq * 8;
            if constexpr (GATE_UP) {
                if (a.xf16 != nullptr) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) Tl.x[tr][tq * 8 + j] = __ushort_as_half(a.xf16[base + j]);
                } else {
                    float x8[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) x8[j] = a.xf[base + j];
                    store_w8_half(&Tl.x[tr][tq * 8], x8);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) Tl.x[tr][tq * 8 + j] = __ushort_as_half(a.xh[base + j]);
            }
        } else {
            *reinterpret_cast<uint4*>(&Tl.x[tr][tq * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
            wm::load_matrix_sync(fa, &Tl.x[wm_ * 16][kk], kLdT);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
                wm::load_matrix_sync(fb, &Tl.wg[(wn + j) * 16][kk], kLdT);
                wm::mma_sync(fg[j], fa, fb, fg[j]);
                if constexpr (GATE_UP) {
                    wm::load_matrix_sync(fb, &Tl.wu[(wn + j) * 16][kk], kLdT);
                    wm::mma_sync(fu[j], fa, fb, fu[j]);
                }
            }
        }
        __syncthreads();
    }
    float* ow = reinterpret_cast<float*>(smem) + (size_t) warp * 16 * 16;
    const int lane = tid & 31;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if constexpr (GATE_UP) {
#pragma unroll
            for (int i = 0; i < (int) fg[j].num_elements; ++i)
                fg[j].x[i] = swiglu(fg[j].x[i], fu[j].x[i], a.limit);
        }
        wm::store_matrix_sync(ow, fg[j], 16, wm::mem_row_major);
        __syncwarp();
        for (int i = lane; i < 16 * 16; i += 32) {
            const int r = wm_ * 16 + i / 16, c = c0 + (wn + j) * 16 + i % 16;
            if (r >= nr) continue;
            const size_t lr = (size_t) (r0 + r);
            if constexpr (GATE_UP) a.h[lr * a.ldo + c] = __half_as_ushort(__float2half_rn(ow[i]));
            else a.y[lr * a.ldo + c] = ow[i];
        }
        __syncwarp();
    }
#else
    (void) a;
#endif
}
#endif

// ---------------------------------------------------------------- GEMVs
constexpr int kMaxJobs = 8;
struct Jobs {
    MvJob j[kMaxJobs];
};
template <int T, int NC>
__global__ void __launch_bounds__(kThreads) mv_kernel(const Jobs J) {
    constexpr bool kUseFastQ10 = (T == kQ1_0);
    __shared__ __align__(16) uint32_t tab[kUseFastQ10 ? kTabWords<T, true> : (Ty<T>::TAB > 0 ? Ty<T>::TAB : 1)];
    if constexpr (kUseFastQ10) load_tab_fast<T, true>(tab);
    else load_tab<T>(tab);
    __syncthreads();
    const MvJob& b = J.j[blockIdx.y];
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= b.n) return;
    const uint8_t* w = b.w + (size_t) row * b.ld;
    const int nsb = b.k / 32;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int kb = lane; kb < nsb; kb += 32) {
        Sub s;
        if constexpr (kUseFastQ10)
            decode_fast_b<T, true, true>(w + (size_t) (kb / kSB<T>) * Ty<T>::B, kb & (kSB<T> - 1), tab, s);
        else
            decode<T, true>(w, kb, tab, s);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                acc[c] = fmaf(b.xd[(size_t) c * nsb + kb], sub_dot<T>(s, xp[0], xp[1]), acc[c]);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

// Helper: read packed {xd, sum(xq)} from b.xds when precomputed by q8_quant, else fall back to 8x dp4a (0-ULP exact)
__device__ __forceinline__ float2 q5k_act_ds(const float* xd, const float2* xds, size_t idx,
                                             const int4& xa, const int4& xb) {
    if (xds != nullptr) return __ldg(xds + idx);
    int xs = __dp4a(0x01010101, xa.x, 0);
    xs = __dp4a(0x01010101, xa.y, xs);
    xs = __dp4a(0x01010101, xa.z, xs);
    xs = __dp4a(0x01010101, xa.w, xs);
    xs = __dp4a(0x01010101, xb.x, xs);
    xs = __dp4a(0x01010101, xb.y, xs);
    xs = __dp4a(0x01010101, xb.z, xs);
    xs = __dp4a(0x01010101, xb.w, xs);
    return make_float2(xd[idx], (float) xs);
}

// 1x LDS.U.128 header unpack + 4x LDS.U.128 qs/qh loads (replaces scalar LDS.U.U8 & LDS.U.32 loads)
__device__ __forceinline__ void q5k_hdr_u4(const uint4& hdr, int ib, float& d_sc, float& m_val) {
    const float d = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
    uint32_t sc, m;
    if (ib < 4) {
        const uint32_t sh = (uint32_t) (ib * 8);
        sc = (hdr.y >> sh) & 63u;
        m  = (hdr.z >> sh) & 63u;
    } else {
        const uint32_t j = (uint32_t) (ib - 4);
        const uint32_t sh = j * 8u;
        const uint32_t qj4 = (hdr.w >> sh) & 0xFFu;
        sc = (qj4 & 0xFu) | (((hdr.y >> (sh + 6u)) & 3u) << 4);
        m  = (qj4 >> 4)   | (((hdr.z >> (sh + 6u)) & 3u) << 4);
    }
    d_sc = __fmul_rn(d, (float) sc);
    m_val = __fmul_rn(dmin, (float) m);
}

__device__ __forceinline__ int q5k_pack_w(uint32_t qs_w, uint32_t qh_w, int sh, int ib) {
    return (int) (((qs_w >> sh) & 0x0f0f0f0fu) | (((qh_w >> ib) & 0x01010101u) << 4));
}

__device__ __forceinline__ float q5k_swiglu_fast(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = fminf(g, lim);
        u = fminf(fmaxf(u, -lim), lim);
    }
    return __fdividef(g, 1.0f + __expf(-g)) * u;
}

// Coalesced 1-row/warp Q5_K GEMV kernel with Volta streaming loads (ld.global.cs), 1-step register prefetch,
// 5x LDS.U.128 block unpack, precomputed float2 {xd, xs}, and zero-spill NC=1 path.
template <int NC>
__global__ void __launch_bounds__(kThreads) mv_q5k_kernel(const Jobs J) {
    __shared__ __align__(16) uint4 stage[kWarps][4][11];
    const MvJob& b = J.j[blockIdx.y];
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * kWarps + warp;
    if (row >= b.n) return;
    const int lane32 = threadIdx.x & 31;
    const int bg = lane32 >> 3;
    const int ib = lane32 & 7;
    const uint8_t* w = b.w + (size_t) row * b.ld;
    const int nblk = b.k / 256;
    const int nsb = b.k / 32;
    uint4* wst = &stage[warp][0][0];
    uint4* st = stage[warp][bg];
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    uint4 pf0{}, pf1{};
    if (4 <= nblk) {
        const uint4* wsrc = (const uint4*) w;
        pf0 = ld_cs_u4(wsrc + lane32);
        if (lane32 < 12) pf1 = ld_cs_u4(wsrc + 32 + lane32);
    }
    for (int blk0 = 0; blk0 < nblk; blk0 += 4) {
        const int blk = blk0 + bg;
        const bool ok = (blk < nblk);
        if (blk0 + 4 <= nblk) {
            wst[lane32] = pf0;
            if (lane32 < 12) wst[32 + lane32] = pf1;
            if (blk0 + 8 <= nblk) {
                const uint4* wnext = (const uint4*) (w + (size_t) (blk0 + 4) * 176);
                pf0 = ld_cs_u4(wnext + lane32);
                if (lane32 < 12) pf1 = ld_cs_u4(wnext + 32 + lane32);
            }
        } else if (ok) {
            const uint4* src = (const uint4*) (w + (size_t) blk * 176);
            st[ib] = ld_cs_u4(src + ib);
            if (ib < 3) st[8 + ib] = ld_cs_u4(src + 8 + ib);
        }
        __syncwarp();
        if (ok) {
            float d_sc, m_val;
            q5k_hdr_u4(st[0], ib, d_sc, m_val);
            const uint4 qh0 = st[1], qh1 = st[2];
            const int qs_idx = 3 + 2 * (ib >> 1);
            const uint4 qs0 = st[qs_idx], qs1 = st[qs_idx + 1];
            const int sh = 4 * (ib & 1);
            const int kb = blk * 8 + ib;
            if constexpr (NC == 1) {
                const int4* xp = (const int4*) (b.xq + (size_t) kb * 32);
                const int4 xa = xp[0], xb = xp[1];
                const float2 ds = q5k_act_ds(b.xd, b.xds, (size_t) kb, xa, xb);
                int dot = __dp4a(q5k_pack_w(qs0.x, qh0.x, sh, ib), xa.x, 0);
                dot = __dp4a(q5k_pack_w(qs0.y, qh0.y, sh, ib), xa.y, dot);
                dot = __dp4a(q5k_pack_w(qs0.z, qh0.z, sh, ib), xa.z, dot);
                dot = __dp4a(q5k_pack_w(qs0.w, qh0.w, sh, ib), xa.w, dot);
                dot = __dp4a(q5k_pack_w(qs1.x, qh1.x, sh, ib), xb.x, dot);
                dot = __dp4a(q5k_pack_w(qs1.y, qh1.y, sh, ib), xb.y, dot);
                dot = __dp4a(q5k_pack_w(qs1.z, qh1.z, sh, ib), xb.z, dot);
                dot = __dp4a(q5k_pack_w(qs1.w, qh1.w, sh, ib), xb.w, dot);
                const float v = __fsub_rn(__fmul_rn(d_sc, (float) dot), __fmul_rn(m_val, ds.y));
                acc[0] = fmaf(ds.x, v, acc[0]);
            } else {
                const int q0 = q5k_pack_w(qs0.x, qh0.x, sh, ib);
                const int q1 = q5k_pack_w(qs0.y, qh0.y, sh, ib);
                const int q2 = q5k_pack_w(qs0.z, qh0.z, sh, ib);
                const int q3 = q5k_pack_w(qs0.w, qh0.w, sh, ib);
                const int q4 = q5k_pack_w(qs1.x, qh1.x, sh, ib);
                const int q5 = q5k_pack_w(qs1.y, qh1.y, sh, ib);
                const int q6 = q5k_pack_w(qs1.z, qh1.z, sh, ib);
                const int q7 = q5k_pack_w(qs1.w, qh1.w, sh, ib);
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    if (c < b.ncol) {
                        const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                        const int4 xa = xp[0], xb = xp[1];
                        const float2 ds = q5k_act_ds(b.xd, b.xds, (size_t) c * nsb + kb, xa, xb);
                        int dot = __dp4a(q0, xa.x, 0);
                        dot = __dp4a(q1, xa.y, dot);
                        dot = __dp4a(q2, xa.z, dot);
                        dot = __dp4a(q3, xa.w, dot);
                        dot = __dp4a(q4, xb.x, dot);
                        dot = __dp4a(q5, xb.y, dot);
                        dot = __dp4a(q6, xb.z, dot);
                        dot = __dp4a(q7, xb.w, dot);
                        const float v = __fsub_rn(__fmul_rn(d_sc, (float) dot), __fmul_rn(m_val, ds.y));
                        acc[c] = fmaf(ds.x, v, acc[c]);
                    }
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane32 == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

// 2-rows/warp Q5_K GEMV for nblk % 4 == 2 (wo_a k=512, wq_b k=1536, wo_b k=2560): 5x LDS.U.128 + NW=4 at NC=1 (0-ULP).
template <int NC, int NW = kWarps>
__global__ void __launch_bounds__(NW * 32) mv_q5k_nblk2_kernel(const Jobs J) {
    __shared__ __align__(16) uint4 stage[NW][4][11];
    const MvJob& b = J.j[blockIdx.y];
    const int warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * NW + warp) * 2;
    if (row0 >= b.n) return;
    const int lane32 = threadIdx.x & 31;
    const int dr = lane32 >> 4;
    const int lane16 = lane32 & 15;
    const int row = row0 + dr;
    const bool row_ok = (row < b.n);
    const int bg2 = lane16 >> 3;
    const int ib = lane16 & 7;
    const int nblk = b.k / 256;
    const int nsb = b.k / 32;
    uint4* wst = &stage[warp][0][0];
    uint4* st = stage[warp][dr * 2 + bg2];
    uint4* hst = &stage[warp][dr * 2][0];
    const bool fast_contig = (nblk == 2 && b.ld == 352 && row0 + 1 < b.n);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    uint4 pf0{}, pf1{};
    if constexpr (NC == 1) {
        if (!fast_contig && row_ok) {
            const uint4* src = (const uint4*) (b.w + (size_t) row * b.ld);
            pf0 = ld_cs_u4(src + lane16);
            if (lane16 < 6) pf1 = ld_cs_u4(src + 16 + lane16);
        }
    }
    for (int blk0 = 0; blk0 < nblk; blk0 += 2) {
        if (fast_contig) {
            const uint4* wsrc = (const uint4*) (b.w + (size_t) row0 * 352);
            wst[lane32] = ld_cs_u4(wsrc + lane32);
            if (lane32 < 12) wst[32 + lane32] = ld_cs_u4(wsrc + 32 + lane32);
        } else if (row_ok) {
            if constexpr (NC == 1) {
                hst[lane16] = pf0;
                if (lane16 < 6) hst[16 + lane16] = pf1;
                if (blk0 + 2 < nblk) {
                    const uint4* nxt = (const uint4*) (b.w + (size_t) row * b.ld + (size_t) (blk0 + 2) * 176);
                    pf0 = ld_cs_u4(nxt + lane16);
                    if (lane16 < 6) pf1 = ld_cs_u4(nxt + 16 + lane16);
                }
            } else {
                const uint4* src = (const uint4*) (b.w + (size_t) row * b.ld + (size_t) blk0 * 176);
                hst[lane16] = ld_cs_u4(src + lane16);
                if (lane16 < 6) hst[16 + lane16] = ld_cs_u4(src + 16 + lane16);
            }
        }
        __syncwarp();
        if (row_ok) {
            float d_sc, m_val;
            q5k_hdr_u4(st[0], ib, d_sc, m_val);
            const uint4 qh0 = st[1], qh1 = st[2];
            const int qs_idx = 3 + 2 * (ib >> 1);
            const uint4 qs0 = st[qs_idx], qs1 = st[qs_idx + 1];
            const int sh = 4 * (ib & 1);
            const int kb = (blk0 + bg2) * 8 + ib;
            if constexpr (NC == 1) {
                const int4* xp = (const int4*) (b.xq + (size_t) kb * 32);
                const int4 xa = xp[0], xb = xp[1];
                const float2 ds = q5k_act_ds(b.xd, b.xds, (size_t) kb, xa, xb);
                int dot = __dp4a(q5k_pack_w(qs0.x, qh0.x, sh, ib), xa.x, 0);
                dot = __dp4a(q5k_pack_w(qs0.y, qh0.y, sh, ib), xa.y, dot);
                dot = __dp4a(q5k_pack_w(qs0.z, qh0.z, sh, ib), xa.z, dot);
                dot = __dp4a(q5k_pack_w(qs0.w, qh0.w, sh, ib), xa.w, dot);
                dot = __dp4a(q5k_pack_w(qs1.x, qh1.x, sh, ib), xb.x, dot);
                dot = __dp4a(q5k_pack_w(qs1.y, qh1.y, sh, ib), xb.y, dot);
                dot = __dp4a(q5k_pack_w(qs1.z, qh1.z, sh, ib), xb.z, dot);
                dot = __dp4a(q5k_pack_w(qs1.w, qh1.w, sh, ib), xb.w, dot);
                const float v = __fsub_rn(__fmul_rn(d_sc, (float) dot), __fmul_rn(m_val, ds.y));
                acc[0] = fmaf(ds.x, v, acc[0]);
            } else {
                const int q0 = q5k_pack_w(qs0.x, qh0.x, sh, ib);
                const int q1 = q5k_pack_w(qs0.y, qh0.y, sh, ib);
                const int q2 = q5k_pack_w(qs0.z, qh0.z, sh, ib);
                const int q3 = q5k_pack_w(qs0.w, qh0.w, sh, ib);
                const int q4 = q5k_pack_w(qs1.x, qh1.x, sh, ib);
                const int q5 = q5k_pack_w(qs1.y, qh1.y, sh, ib);
                const int q6 = q5k_pack_w(qs1.z, qh1.z, sh, ib);
                const int q7 = q5k_pack_w(qs1.w, qh1.w, sh, ib);
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    if (c < b.ncol) {
                        const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                        const int4 xa = xp[0], xb = xp[1];
                        const float2 ds = q5k_act_ds(b.xd, b.xds, (size_t) c * nsb + kb, xa, xb);
                        int dot = __dp4a(q0, xa.x, 0);
                        dot = __dp4a(q1, xa.y, dot);
                        dot = __dp4a(q2, xa.z, dot);
                        dot = __dp4a(q3, xa.w, dot);
                        dot = __dp4a(q4, xb.x, dot);
                        dot = __dp4a(q5, xb.y, dot);
                        dot = __dp4a(q6, xb.z, dot);
                        dot = __dp4a(q7, xb.w, dot);
                        const float v = __fsub_rn(__fmul_rn(d_sc, (float) dot), __fmul_rn(m_val, ds.y));
                        acc[c] = fmaf(ds.x, v, acc[c]);
                    }
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            float v = acc[c];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane16 == 0 && row_ok) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

// 4-rows/warp Q5_K GEMV for nblk == 5 (wq_b, s2, engram_kv k=1280): 5x LDS.U.128 + unroll-1 + NW=4 at NC=1 (cuts REG 102->~64!).
template <int NC, int NW = kWarps>
__global__ void __launch_bounds__(NW * 32) mv_q5k_nblk5_kernel(const Jobs J) {
    __shared__ __align__(16) uint4 stage[NW][4][11];
    const MvJob& b = J.j[blockIdx.y];
    const int warp = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * NW + warp) * 4;
    if (r0 >= b.n) return;
    const int lane32 = threadIdx.x & 31;
    const int bg = lane32 >> 3;
    const int ib = lane32 & 7;
    const int nsb = 40;
    uint4* wst = &stage[warp][0][0];
    uint4* st = stage[warp][bg];
    const bool fast_contig = (b.ld == 880 && r0 + 3 < b.n);
    const uint8_t* wbase = b.w + (size_t) r0 * b.ld;
    float out_acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) out_acc[c] = 0.0f;

    uint4 pf0{}, pf1{};
    if (fast_contig) {
        const uint4* wsrc = (const uint4*) wbase;
        pf0 = ld_cs_u4(wsrc + lane32);
        if (lane32 < 12) pf1 = ld_cs_u4(wsrc + 32 + lane32);
    }
#pragma unroll 1
    for (int step = 0; step < 5; ++step) {
        const int g = step * 4 + bg;
        const int dr = g / 5;
        const int blk = g - dr * 5;
        const bool ok = (r0 + dr < b.n);
        if (fast_contig) {
            wst[lane32] = pf0;
            if (lane32 < 12) wst[32 + lane32] = pf1;
            if (step < 4) {
                const uint4* wnext = (const uint4*) (wbase + (size_t) (step + 1) * 704);
                pf0 = ld_cs_u4(wnext + lane32);
                if (lane32 < 12) pf1 = ld_cs_u4(wnext + 32 + lane32);
            }
        } else if (ok) {
            const uint4* src = (const uint4*) (b.w + (size_t) (r0 + dr) * b.ld + (size_t) blk * 176);
            st[ib] = ld_cs_u4(src + ib);
            if (ib < 3) st[8 + ib] = ld_cs_u4(src + 8 + ib);
        }
        __syncwarp();
        float d_sc = 0.0f, m_val = 0.0f;
        uint4 qh0{}, qh1{}, qs0{}, qs1{};
        const int sh = 4 * (ib & 1);
        const int kb = blk * 8 + ib;
        if (ok) {
            q5k_hdr_u4(st[0], ib, d_sc, m_val);
            qh0 = st[1];
            qh1 = st[2];
            const int qs_idx = 3 + 2 * (ib >> 1);
            qs0 = st[qs_idx];
            qs1 = st[qs_idx + 1];
        }
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                float s8 = 0.0f;
                if (ok) {
                    const int4* xp = (const int4*) (b.xq + (size_t) c * 1280 + (size_t) kb * 32);
                    const int4 xa = xp[0], xb = xp[1];
                    const float2 ds = q5k_act_ds(b.xd, b.xds, (size_t) c * nsb + kb, xa, xb);
                    int dot = __dp4a(q5k_pack_w(qs0.x, qh0.x, sh, ib), xa.x, 0);
                    dot = __dp4a(q5k_pack_w(qs0.y, qh0.y, sh, ib), xa.y, dot);
                    dot = __dp4a(q5k_pack_w(qs0.z, qh0.z, sh, ib), xa.z, dot);
                    dot = __dp4a(q5k_pack_w(qs0.w, qh0.w, sh, ib), xa.w, dot);
                    dot = __dp4a(q5k_pack_w(qs1.x, qh1.x, sh, ib), xb.x, dot);
                    dot = __dp4a(q5k_pack_w(qs1.y, qh1.y, sh, ib), xb.y, dot);
                    dot = __dp4a(q5k_pack_w(qs1.z, qh1.z, sh, ib), xb.z, dot);
                    dot = __dp4a(q5k_pack_w(qs1.w, qh1.w, sh, ib), xb.w, dot);
                    const float v = __fsub_rn(__fmul_rn(d_sc, (float) dot), __fmul_rn(m_val, ds.y));
                    s8 = __fmul_rn(ds.x, v);
                }
                s8 += __shfl_xor_sync(0xffffffffu, s8, 4);
                s8 += __shfl_xor_sync(0xffffffffu, s8, 2);
                s8 += __shfl_xor_sync(0xffffffffu, s8, 1);
                const float b0 = __shfl_sync(0xffffffffu, s8, 0);
                const float b1 = __shfl_sync(0xffffffffu, s8, 8);
                const float b2 = __shfl_sync(0xffffffffu, s8, 16);
                const float b3 = __shfl_sync(0xffffffffu, s8, 24);
                if (step == 0) {
                    if (lane32 == 0) out_acc[c] = (b0 + b2) + (b1 + b3);
                } else if (step == 1) {
                    if (lane32 == 0) out_acc[c] += b0;
                    if (lane32 == 8) out_acc[c] = (b1 + b3) + b2;
                } else if (step == 2) {
                    if (lane32 == 8) out_acc[c] += b0 + b1;
                    if (lane32 == 16) out_acc[c] = b2 + b3;
                } else if (step == 3) {
                    if (lane32 == 16) out_acc[c] += (b0 + b2) + b1;
                    if (lane32 == 24) out_acc[c] = b3;
                } else {
                    if (lane32 == 24) out_acc[c] += (b0 + b2) + (b1 + b3);
                }
            }
        __syncwarp();
    }
    if ((lane32 & 7) == 0) {
        const int row = r0 + bg;
        if (row < b.n) {
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol)
                    b.y[c * b.ycs + row] = b.alpha * out_acc[c] + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
    }
}

// Fused shared-expert Q5_K s1 + s3 + SwiGLU (4 warps/CTA = 128t): 5x LDS.U.128 + __fdividef SwiGLU, 0 spills!
template <int NC, int NW = 4>
__global__ void __launch_bounds__(NW * 32) mv_q5k_swiglu_kernel(
    const uint8_t* __restrict__ w1, size_t ld1,
    const uint8_t* __restrict__ w3, size_t ld3,
    int k, int n, int ncol, float limit,
    const int8_t* __restrict__ xq, const float* __restrict__ xd, const float2* __restrict__ xds,
    float* __restrict__ out, size_t ocs) {
    __shared__ __align__(16) uint4 stage[NW][4][11];
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * NW + warp;
    if (row >= n) return;
    const int lane32 = threadIdx.x & 31;
    const int bg = lane32 >> 3;
    const int ib = lane32 & 7;
    const int nblk = k / 256;
    const int nsb = k / 32;
    const uint8_t* r1 = w1 + (size_t) row * ld1;
    const uint8_t* r3 = w3 + (size_t) row * ld3;
    uint4* wst = &stage[warp][0][0];
    uint4* st = stage[warp][bg];
    float ag[NC], au[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) ag[c] = au[c] = 0.0f;

    auto step_one = [&](const uint8_t* rptr, int blk0, int blk, int kb, float* acc,
                        const int4& xa0, const int4& xb0, const float2& ds0,
                        uint4& pf0, uint4& pf1, const uint8_t* next_ptr, bool do_pf) {
        if (blk0 + 4 <= nblk) {
            wst[lane32] = pf0;
            if (lane32 < 12) wst[32 + lane32] = pf1;
            if (do_pf) {
                const uint4* wn = (const uint4*) next_ptr;
                pf0 = ld_cs_u4(wn + lane32);
                if (lane32 < 12) pf1 = ld_cs_u4(wn + 32 + lane32);
            }
        } else if (blk < nblk) {
            const uint4* src = (const uint4*) (rptr + (size_t) blk * 176);
            st[ib] = ld_cs_u4(src + ib);
            if (ib < 3) st[8 + ib] = ld_cs_u4(src + 8 + ib);
        }
        __syncwarp();
        if (blk < nblk) {
            float d_sc, m_val;
            q5k_hdr_u4(st[0], ib, d_sc, m_val);
            const uint4 qh0 = st[1], qh1 = st[2];
            const int qs_idx = 3 + 2 * (ib >> 1);
            const uint4 qs0 = st[qs_idx], qs1 = st[qs_idx + 1];
            const int sh = 4 * (ib & 1);
            if constexpr (NC == 1) {
                int dot = __dp4a(q5k_pack_w(qs0.x, qh0.x, sh, ib), xa0.x, 0);
                dot = __dp4a(q5k_pack_w(qs0.y, qh0.y, sh, ib), xa0.y, dot);
                dot = __dp4a(q5k_pack_w(qs0.z, qh0.z, sh, ib), xa0.z, dot);
                dot = __dp4a(q5k_pack_w(qs0.w, qh0.w, sh, ib), xa0.w, dot);
                dot = __dp4a(q5k_pack_w(qs1.x, qh1.x, sh, ib), xb0.x, dot);
                dot = __dp4a(q5k_pack_w(qs1.y, qh1.y, sh, ib), xb0.y, dot);
                dot = __dp4a(q5k_pack_w(qs1.z, qh1.z, sh, ib), xb0.z, dot);
                dot = __dp4a(q5k_pack_w(qs1.w, qh1.w, sh, ib), xb0.w, dot);
                const float v = __fsub_rn(__fmul_rn(d_sc, (float) dot), __fmul_rn(m_val, ds0.y));
                acc[0] = fmaf(ds0.x, v, acc[0]);
            } else {
                const int q0 = q5k_pack_w(qs0.x, qh0.x, sh, ib);
                const int q1 = q5k_pack_w(qs0.y, qh0.y, sh, ib);
                const int q2 = q5k_pack_w(qs0.z, qh0.z, sh, ib);
                const int q3 = q5k_pack_w(qs0.w, qh0.w, sh, ib);
                const int q4 = q5k_pack_w(qs1.x, qh1.x, sh, ib);
                const int q5 = q5k_pack_w(qs1.y, qh1.y, sh, ib);
                const int q6 = q5k_pack_w(qs1.z, qh1.z, sh, ib);
                const int q7 = q5k_pack_w(qs1.w, qh1.w, sh, ib);
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    if (c < ncol) {
                        const int4* xp = (const int4*) (xq + (size_t) c * k + (size_t) kb * 32);
                        const int4 xa = xp[0], xb = xp[1];
                        const float2 ds = q5k_act_ds(xd, xds, (size_t) c * nsb + kb, xa, xb);
                        int dot = __dp4a(q0, xa.x, 0);
                        dot = __dp4a(q1, xa.y, dot);
                        dot = __dp4a(q2, xa.z, dot);
                        dot = __dp4a(q3, xa.w, dot);
                        dot = __dp4a(q4, xb.x, dot);
                        dot = __dp4a(q5, xb.y, dot);
                        dot = __dp4a(q6, xb.z, dot);
                        dot = __dp4a(q7, xb.w, dot);
                        const float v = __fsub_rn(__fmul_rn(d_sc, (float) dot), __fmul_rn(m_val, ds.y));
                        acc[c] = fmaf(ds.x, v, acc[c]);
                    }
            }
        }
        __syncwarp();
    };

    uint4 pf0{}, pf1{};
    if (4 <= nblk) {
        const uint4* w0 = (const uint4*) r1;
        pf0 = ld_cs_u4(w0 + lane32);
        if (lane32 < 12) pf1 = ld_cs_u4(w0 + 32 + lane32);
    }
    for (int blk0 = 0; blk0 < nblk; blk0 += 4) {
        const int blk = blk0 + bg;
        const int kb = blk * 8 + ib;
        int4 xa0{}, xb0{};
        float2 ds0{};
        if constexpr (NC == 1) {
            if (blk < nblk) {
                const int4* xp = (const int4*) (xq + (size_t) kb * 32);
                xa0 = xp[0];
                xb0 = xp[1];
                ds0 = q5k_act_ds(xd, xds, (size_t) kb, xa0, xb0);
            }
        }
        step_one(r1, blk0, blk, kb, ag, xa0, xb0, ds0, pf0, pf1, r3 + (size_t) blk0 * 176, blk0 + 4 <= nblk);
        step_one(r3, blk0, blk, kb, au, xa0, xb0, ds0, pf0, pf1, r1 + (size_t) (blk0 + 4) * 176, blk0 + 8 <= nblk);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < ncol) {
            const float gv = warp_sum(ag[c]);
            const float uv = warp_sum(au[c]);
            if (lane32 == 0) out[(size_t) c * ocs + row] = q5k_swiglu_fast(gv, uv, limit);
        }
}

// ---------------------------------------------------------------- the prompt sets' light experts
// A set's experts of a few rows (<= kLightRows: a prompt of a few hundred tokens spreads ~10 over most of 384 experts)
// in the token kernels' form: each weight sub-block decoded once and dotted with every row's int8 input (rounded per 32
// values as the token path rounds them) - the weights read once at the memory's speed, where a 64-row GEMM tile did 64
// rows' work for them.  Each expert by its own rows: the light kernels take the experts of <= kLightRows rows, the tiles
// the others (SetArgs::skip_le: they skip the light ones) - every expert's sums in one fixed order whatever the set.
// Expert e's row i is input row e kLightRows + i of the scratch, output (local) row bounds[e] - row0 + i.
constexpr int kLightRows = 16;
constexpr int kLightMaxExp = 512;   // a set's experts at most (the scratch: kLightMaxExp kLightRows rows)

// grid (k / 32 / 8, n_exp kLightRows): the light experts' rows of k values (gate / up: F32 x[idx[lr]]; down: F16 h[lr],
// ldx apart) -> int8 q[e kLightRows + i][k], scales d[..][k / 32]
__global__ void __launch_bounds__(kThreads) light_q8_kernel(const float* __restrict__ xf, const uint16_t* __restrict__ xh,
                                                           const int* __restrict__ idx, int ldx, int k,
                                                           const int* __restrict__ bounds, int row0, int max_ne,
                                                           int8_t* __restrict__ q, float* __restrict__ d) {
    const int e = blockIdx.y / kLightRows, i = blockIdx.y % kLightRows;
    const int rows = bounds[e + 1] - bounds[e];
    const int b = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= rows || rows > max_ne || b * 32 >= k) return;
    const int lr = bounds[e] - row0 + i;
    const size_t at = (size_t) b * 32 + lane, qr = (size_t) blockIdx.y;
    const float v = xf != nullptr ? xf[(size_t) idx[lr] * ldx + at] : __half2float(__ushort_as_half(xh[(size_t) lr * ldx + at]));
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = am / 127.0f;   // (ds4_gguf.cu's q8_quant: the same operations)
    q[qr * k + at] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
    if (lane == 0) d[qr * (k / 32) + b] = sc;
}

// grid (n_ff / 8 or n_embd / 8, n_exp): a light expert's rows, a warp a row of the weights (gate and up, or down), every
// row of the expert a pass -> h16 (the F16 swiglu) or y
// one work item: the rows [tile kWarps, ...) of expert e (see light_kernel)
template <int T, int NE, bool GATE_UP, bool F>
__device__ __forceinline__ void light_item(const SetArgs& a, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                           const uint32_t* tab, int item, int ntile) {
    constexpr int kBPS = kSB<T>, kStep = 32 / kBPS;   // (as the token kernels: a lane keeps its sub-block position)
    const int K = GATE_UP ? a.n_embd : a.n_ff, N = GATE_UP ? a.n_ff : a.n_embd, nsb = K / 32, nblk = nsb / kBPS;
    const int lane = threadIdx.x & 31;
    const int ib0 = lane & (kBPS - 1), blk0 = lane / kBPS;
    const int e = item / ntile, row = (item % ntile) * kWarps + (threadIdx.x >> 5);
    const int lo = a.bounds[e] - a.row0, ne = a.bounds[e + 1] - a.bounds[e];
    if (ne <= 0 || ne > NE || row >= N) return;   // (ne: uniform, the tiles take an expert of more rows)
    const size_t rb = row_bytes_t<T>(K);
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const size_t q0 = (size_t) e * kLightRows;
    const uint8_t* w0 = blob + a.tr[GATE_UP ? 0 : 2] + (size_t) row * rb;
    const uint8_t* w1 = blob + a.tr[1] + (size_t) row * rb;
    float a0[NE], a1[NE];
#pragma unroll
    for (int i = 0; i < NE; ++i) a0[i] = a1[i] = 0.0f;
    for (int blk = blk0; blk < nblk; blk += kStep) {
        const int kb = blk * kBPS + ib0;
        Sub s0, s1;
        decode_fast_b<T, F>(w0 + (size_t) blk * Ty<T>::B, ib0, tab, s0);
        if (GATE_UP) decode_fast_b<T, F>(w1 + (size_t) blk * Ty<T>::B, ib0, tab, s1);
#pragma unroll
        for (int i = 0; i < NE; ++i)
            if (i < ne) {
                const int4* xp = (const int4*) (xq + (q0 + i) * K + (size_t) kb * 32);
                const int4 xa = xp[0], xb = xp[1];
                const float dx = xd[(q0 + i) * nsb + kb];
                a0[i] = fmaf(dx, sub_dot<T>(s0, xa, xb), a0[i]);
                if (GATE_UP) a1[i] = fmaf(dx, sub_dot<T>(s1, xa, xb), a1[i]);
            }
    }
#pragma unroll
    for (int i = 0; i < NE; ++i)
        if (i < ne) {
            const float v0 = warp_sum(a0[i]);
            const float v1 = GATE_UP ? warp_sum(a1[i]) : 0.0f;
            if (lane == 0) {
                const size_t lr = (size_t) (lo + i);
                if (GATE_UP) a.h[lr * a.ldo + row] = __half_as_ushort(__float2half_rn(swiglu(v0, v1, a.limit)));
                else a.y[lr * a.ldo + row] = v0;
            }
        }
}

template <int T, int NE, bool GATE_UP>
__global__ void __launch_bounds__(kThreads) light_kernel(const SetArgs a, const int8_t* __restrict__ xq,
                                                                          const float* __restrict__ xd) {
    constexpr bool kF = NE <= 4;   // (the fast codebook only for the few-row kernels, which loop over work items round the grid)
    __shared__ __align__(16) uint32_t tab[kTabWords<T, kF>];
    const int N = GATE_UP ? a.n_ff : a.n_embd, ntile = (N + kWarps - 1) / kWarps;
    bool loaded = false;   // (the codebook when the first live item comes)
    for (int item = kPersist<T> ? blockIdx.x : 0; item < (kPersist<T> ? a.n_exp * ntile : 1); item += kPersist<T> ? gridDim.x : 1) {
        const int e = kPersist<T> ? item / ntile : blockIdx.y, ne = a.bounds[e + 1] - a.bounds[e];
        if (ne <= 0 || ne > NE) continue;   // (uniform)
        if (!loaded) { load_tab_fast<T, kF>(tab); __syncthreads(); loaded = true; }
        light_item<T, NE, GATE_UP, kF>(a, xq, xd, tab, kPersist<T> ? item : (int) (blockIdx.y * ntile + blockIdx.x), ntile);
    }
}

// The release's form, for the experts of more rows (5 .. 16: compute bound, registers tuned): grid (n_ff / 8 or n_embd / 8, n_exp), a light expert's rows, a warp a row of the weights (gate and up, or down), every
// row of the expert a pass -> h16 (the F16 swiglu) or y
template <int T, int NE, bool GATE_UP>
__global__ void __launch_bounds__(kThreads, 2) light_kernel_rows(const SetArgs a, const int8_t* __restrict__ xq,
                                                          const float* __restrict__ xd) {
    constexpr bool kUseFastQ10 = (T == kQ1_0);
    __shared__ __align__(16) uint32_t tab[kUseFastQ10 ? kTabWords<T, true> : (Ty<T>::TAB > 0 ? Ty<T>::TAB : 1)];
    const int e = blockIdx.y;
    const int lo = a.bounds[e] - a.row0, ne = a.bounds[e + 1] - a.bounds[e];
    if (ne <= 0 || ne > NE) return;   // (uniform: the tiles take an expert of more rows)
    if constexpr (kUseFastQ10) load_tab_fast<T, true>(tab);
    else load_tab<T>(tab);
    __syncthreads();
    const int K = GATE_UP ? a.n_embd : a.n_ff, N = GATE_UP ? a.n_ff : a.n_embd, nsb = K / 32;
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const size_t rb = row_bytes_t<T>(K);
    const uint8_t* w0 = blob + a.tr[GATE_UP ? 0 : 2] + (size_t) row * rb;
    const uint8_t* w1 = blob + a.tr[1] + (size_t) row * rb;
    const size_t q0 = (size_t) e * kLightRows;
    float a0[NE], a1[NE];
#pragma unroll
    for (int i = 0; i < NE; ++i) a0[i] = a1[i] = 0.0f;
    for (int kb = lane; kb < nsb; kb += 32) {
        Sub s0, s1;
        if constexpr (kUseFastQ10) {
            decode_fast_b<T, true, true>(w0 + (size_t) (kb / kSB<T>) * Ty<T>::B, kb & (kSB<T> - 1), tab, s0);
            if (GATE_UP) decode_fast_b<T, true, true>(w1 + (size_t) (kb / kSB<T>) * Ty<T>::B, kb & (kSB<T> - 1), tab, s1);
        } else {
            decode<T, true>(w0, kb, tab, s0);
            if (GATE_UP) decode<T, true>(w1, kb, tab, s1);
        }
#pragma unroll
        for (int i = 0; i < NE; ++i)
            if (i < ne) {
                const int4* xp = (const int4*) (xq + (q0 + i) * K + (size_t) kb * 32);
                const int4 xa = xp[0], xb = xp[1];
                const float dx = xd[(q0 + i) * nsb + kb];
                a0[i] = fmaf(dx, sub_dot<T>(s0, xa, xb), a0[i]);
                if (GATE_UP) a1[i] = fmaf(dx, sub_dot<T>(s1, xa, xb), a1[i]);
            }
    }
#pragma unroll
    for (int i = 0; i < NE; ++i)
        if (i < ne) {
            const float v0 = warp_sum(a0[i]);
            const float v1 = GATE_UP ? warp_sum(a1[i]) : 0.0f;
            if (lane == 0) {
                const size_t lr = (size_t) (lo + i);
                if (GATE_UP) a.h[lr * a.ldo + row] = __half_as_ushort(__float2half_rn(swiglu(v0, v1, a.limit)));
                else a.y[lr * a.ldo + row] = v0;
            }
        }
}

// Strict per-architecture CUDA tuning table:
// BW_BIG (sm_120 >=128 SMs: RTX PRO 6000 / 5090) != BW_SMALL (sm_120 <128 SMs: 5070 Ti / 5060 Ti)
// != GB10 (sm_121 UMA: DGX Spark) != HOPPER (sm_90) != ADA (sm_89) != AMPERE (sm_80/86)
// != TURING (sm_75) != VOLTA (sm_70) != PASCAL (sm_61).
struct IqArchTune {
    int sm = 0;
    int sms = 0;
    bool use_tc = false;         // FP16 WMMA Tensor Core set_tc_kernel enabled (sm_70+)
    bool wmma_dense = false;     // use cleanroom WMMA FP16->FP32 GEMM for dense prefill (GB10 sm_121 under CUDA 12.x)
    bool fp32_dense = false;     // use FP32 cublasSgemm for dense prefill (Pascal sm_60/61/62, no Tensor Cores)
    int fat_rows_def = 0;        // default DS4_FAT_ROWS (cuBLAS FP16 GEMM for busy experts on BW_BIG sm_120)
    int cta_per_sm_cap = 0;      // 0 = use CUDA occupancy query
    int light_max_rows = 16;     // crossover from light_kernel_rows to set_tc_kernel / set_kernel
};

const IqArchTune& iq_arch_tune() {
#if defined(STRATA_USE_HIP)
    static const IqArchTune kHip{0, 0, false, false, false, 0, 0, kLightRows};
    return kHip;
#else
    static IqArchTune cache[16];
    static std::atomic<int> ready[16];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;
    if (ready[dev].load(std::memory_order_acquire) == 0) {
        int maj = 0, min = 0, sms = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        const int sm = maj * 10 + min;
        const char* no_tc = std::getenv("STRATA_DS4_NO_TC");
        const bool allow_tc = !(no_tc != nullptr && no_tc[0] == '1');
        IqArchTune t;
        t.sm = sm;
        t.sms = sms;
        if (sm == 121) {
            // DGX Spark GB10 (sm_121 UMA): CUDA 12.x libcublas lacks native sm_121 TC SASS (~9.8 TFLOPS fallback),
            // whereas PTX-JIT'd WMMA hits 36-50+ TFLOPS (3.7x+ faster). Keep fat_rows=0 (WMMA tiles beat cuBLAS).
            t.use_tc = allow_tc;
#ifdef CUDART_VERSION
            t.wmma_dense = allow_tc && (CUDART_VERSION < 13000);
#else
            t.wmma_dense = false;
#endif
            t.fp32_dense = false;
            t.fat_rows_def = 0;
            t.cta_per_sm_cap = 0;
            t.light_max_rows = 16;
        } else if (sm == 120 && sms >= 128) {
            // BW_BIG (RTX PRO 6000 188 SMs / RTX 5090 170 SMs): native sm_120 cuBLAS TC + fat_rows=64 for busy experts.
            t.use_tc = allow_tc;
            t.wmma_dense = false;
            t.fp32_dense = false;
            t.fat_rows_def = 64;
            t.cta_per_sm_cap = 0;
            t.light_max_rows = 16;
        } else if (sm == 120) {
            // BW_SMALL (RTX 5070 Ti / 5060 Ti): narrower bus, keep conservative fat_rows=0 to preserve expert VRAM.
            t.use_tc = allow_tc;
            t.wmma_dense = false;
            t.fp32_dense = false;
            t.fat_rows_def = 0;
            t.cta_per_sm_cap = 0;
            t.light_max_rows = 16;
        } else if (sm == 90 || sm == 100) {
            // Hopper (H100/H200) / Blackwell DC (B100/B200)
            t.use_tc = allow_tc;
            t.wmma_dense = false;
            t.fp32_dense = false;
            t.fat_rows_def = 64;
            t.cta_per_sm_cap = 0;
            t.light_max_rows = 16;
        } else if (sm == 89) {
            // Ada Lovelace (RTX 4090 / L40S): 72 MB L2, 128 SMs
            t.use_tc = allow_tc;
            t.wmma_dense = false;
            t.fp32_dense = false;
            t.fat_rows_def = 0;
            t.cta_per_sm_cap = 0;
            t.light_max_rows = 16;
        } else if (sm == 86 || sm == 87) {
            // Ampere consumer (RTX 3090 / 3060): 6 MB L2, 100 KB SMEM
            t.use_tc = allow_tc;
            t.wmma_dense = false;
            t.fp32_dense = false;
            t.fat_rows_def = 0;
            t.cta_per_sm_cap = 0;
            t.light_max_rows = 16;
        } else if (sm == 80) {
            // Ampere DC (A100)
            t.use_tc = allow_tc;
            t.wmma_dense = false;
            t.fp32_dense = false;
            t.fat_rows_def = 0;
            t.cta_per_sm_cap = 0;
            t.light_max_rows = 16;
        } else if (sm == 75) {
            // Turing (RTX 20xx / T4)
            t.use_tc = allow_tc;
            t.wmma_dense = false;
            t.fp32_dense = false;
            t.fat_rows_def = 0;
            t.cta_per_sm_cap = 0;
            t.light_max_rows = 16;
        } else if (sm == 70 || sm == 72) {
            // Volta (Tesla V100): FP16 WMMA Tensor Cores, 96 KB SMEM, 80 SMs.
            // Default DS4_V100_MOE=2 handles all 4 IQ types >16 rows faster than cuBLAS fat-row dequant.
            t.use_tc = allow_tc;
            t.wmma_dense = false;
            t.fp32_dense = false;
            t.fat_rows_def = 0;
            t.cta_per_sm_cap = 0;
            t.light_max_rows = 16;
        } else if (sm == 60 || sm == 61 || sm == 62) {
            // Pascal (GTX 1080 Ti / TITAN Xp / Tesla P40 / P100):
            // No Tensor Cores (F32 FMA set_kernel + FP32 cublasSgemm prefill), native __dp4a on sm_61, 48 KB SMEM.
            t.use_tc = false;
            t.wmma_dense = false;
            t.fp32_dense = true;
            t.fat_rows_def = 0;
            t.cta_per_sm_cap = 0;
            t.light_max_rows = 16;
        } else {
            // Unknown future or legacy sm
            t.use_tc = (maj >= 7) && allow_tc;
            t.wmma_dense = false;
            t.fp32_dense = (maj > 0 && maj < 7);
            t.fat_rows_def = 0;
            t.cta_per_sm_cap = 0;
            t.light_max_rows = 16;
        }
        cache[dev] = t;
        ready[dev].store(1, std::memory_order_release);
    }
    return cache[dev];
#endif
}

bool tc_ok() {   // per-arch Tensor Core gate (sm_70+); STRATA_DS4_NO_TC=1 keeps the F32 kernel
    return iq_arch_tune().use_tc;
}

// ---------------------------------------------------------------- dispatch
// F(T) for the type t at run time; false when it is not one of these
#define DS4_IQ_SWITCH(t, F)          \
    switch (t) {                     \
        case kQ1_0: F(kQ1_0); break;       \
        case kIQ2_XXS: F(kIQ2_XXS); break; \
        case kIQ2_XS: F(kIQ2_XS); break;   \
        case kIQ2_S: F(kIQ2_S); break;     \
        case kIQ3_XXS: F(kIQ3_XXS); break; \
        case kIQ3_S: F(kIQ3_S); break;     \
        case kIQ4_XS: F(kIQ4_XS); break;   \
        case kIQ1_S: F(kIQ1_S); break;     \
        case kIQ1_M: F(kIQ1_M); break;     \
        case kIQ4_NL: F(kIQ4_NL); break;   \
        case kQ4_K: F(kQ4_K); break;       \
        case kQ2_K: F(kQ2_K); break;       \
        case kQ3_K: F(kQ3_K); break;       \
        default: return false;       \
    }

// CUDA: a persistent grid (the resident blocks of the device, split over the groups), each block looping over row tiles with
// its codebook loaded once; HIP keeps the full grid (one tile a block)
template <auto Kernel>
int resident_ctas() {   // (a static a kernel: the occupancy differs by the codebook's shared memory)
#if defined(STRATA_USE_HIP) || defined(STRATA_METAL)
    return 1 << 30;
#else
    static std::atomic<int> cache[16];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return 1 << 30;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int sms = 0, per = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, Kernel, kThreads, 0);
        if (const char* e = std::getenv("DS4_IQ_MAX_SMS")) sms = std::min(sms, std::max(1, std::atoi(e)));   // (benchmarking: a smaller card)
        if (const char* e = std::getenv("DS4_IQ_CTA_PER_SM")) per = std::min(per, std::max(1, std::atoi(e)));
        v = std::max(1, sms * std::max(per, 1));
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v;
#endif
}
// The grid: CUDA takes the device's resident blocks (at most one a work item) and every block loops over the items (group, row
// tile) round the grid (group by group, so that the blocks work on one expert's rows together): whichever groups are active,
// they share all the blocks, and a block loads its codebook once.  HIP: a block an item (the full grid).
template <int T>
inline int items_grid(int items, int resident) { return std::max(1, std::min(items, resident)); }
static bool sm70_no_fast_iq1m() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_IQ1M_FAST");
        if (e != nullptr && *e) return std::atoi(e) == 0;
        return iq_arch_tune().sm == 70;
    }();
    return on;
}
template <int T, int NE, bool F>
void launch_gu_f(const Args& a, int groups, cudaStream_t s) {
    const int tiles = a.n_ff / (kWarps * kGuRW);
    if constexpr (kPersist<T>) {
        strata_ds4_launch(gate_up_kernel<T, NE, kGuRW, F, 1>, items_grid<T>(groups * tiles, resident_ctas<gate_up_kernel<T, NE, kGuRW, F, 1>>()), kThreads, 0, s, a, groups);
    } else {
        if constexpr (Ty<T>::TAB >= 2048 && NE <= 4) {
            if ((tiles & 3) == 0 && (NE == 1 || groups >= 48)) {
                strata_ds4_launch(gate_up_kernel<T, NE, kGuRW, F, 4>, dim3((unsigned) (tiles >> 2), (unsigned) groups), kThreads, 0, s, a, groups);
                return;
            }
        }
        strata_ds4_launch(gate_up_kernel<T, NE, kGuRW, F, 1>, dim3((unsigned) tiles, (unsigned) groups), kThreads, 0, s, a, groups);
    }
}
template <int T, int NE>
void launch_gu(const Args& a, int groups, cudaStream_t s) {
    if constexpr (T == kIQ1_M) {
        if (sm70_no_fast_iq1m()) { launch_gu_f<T, NE, false>(a, groups, s); return; }
    }
    launch_gu_f<T, NE, true>(a, groups, s);
}
static bool dn_pair_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_IQ_DN_PAIR");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}
template <int T, int NE, bool F>
void launch_dn_f(const Args& a, int groups, cudaStream_t s) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if constexpr (kSB<T> == 8 && !kPersist<T>) {
        if (dn_pair_enabled()) {
            if constexpr (NE <= 4) {
                if constexpr (Ty<T>::TAB >= 2048) {
                    if (a.n_embd % (kWarps * 16) == 0 && (NE == 1 || groups >= 48)) {
                        const int tiles = a.n_embd / (kWarps * 16);
                        strata_ds4_launch(down_pair_kernel<T, NE, F, 2>, dim3((unsigned) tiles, (unsigned) groups), kThreads, 0, s, a, groups);
                        return;
                    }
                }
                if (a.n_embd % (kWarps * 8) == 0) {
                    const int tiles = a.n_embd / (kWarps * 8);
                    strata_ds4_launch(down_pair_kernel<T, NE, F, 1>, dim3((unsigned) tiles, (unsigned) groups), kThreads, 0, s, a, groups);
                    return;
                }
            }
            if (a.n_embd % (kWarps * 4) == 0) {
                const int tiles = a.n_embd / (kWarps * 4);
                strata_ds4_launch(down_kernel<T, NE, 4, F>, dim3((unsigned) tiles, (unsigned) groups), kThreads, 0, s, a, groups);
                return;
            }
        }
    }
#endif
    const int tiles = a.n_embd / (kWarps * kDnRW);
    if constexpr (kPersist<T>)
        strata_ds4_launch(down_kernel<T, NE, kDnRW, F>, items_grid<T>(groups * tiles, resident_ctas<down_kernel<T, NE, kDnRW, F>>()), kThreads, 0, s, a, groups);
    else
        strata_ds4_launch(down_kernel<T, NE, kDnRW, F>, dim3((unsigned) tiles, (unsigned) groups), kThreads, 0, s, a, groups);
}
template <int T, int NE>
void launch_dn(const Args& a, int groups, cudaStream_t s) {
    if constexpr (T == kIQ1_M) {
        if (sm70_no_fast_iq1m()) { launch_dn_f<T, NE, false>(a, groups, s); return; }
    }
    launch_dn_f<T, NE, true>(a, groups, s);
}
static int iq_max_ne_for(int groups) {
    static const int env = [] {
        const char* e = std::getenv("DS4_IQ_MAX_NE");
        return (e != nullptr && *e) ? std::atoi(e) : -1;
    }();
    if (env > 0) return env;
    if (env == 0) return 16;
    if (iq_arch_tune().sm == 70 && groups >= 8) return 4;
    return 16;
}
template <int T>
void gu_ne(const Args& a, int groups, int ne, cudaStream_t s) {
    if (ne > 1) ne = std::min(ne, iq_max_ne_for(groups));
    if (ne <= 1) launch_gu<T, 1>(a, groups, s);
    else if (ne <= 2) launch_gu<T, 2>(a, groups, s);
    else if (ne <= 4) launch_gu<T, 4>(a, groups, s);
    else if (ne <= 6) launch_gu<T, 6>(a, groups, s);
    else launch_gu<T, 8>(a, groups, s);
}
template <int T>
void dn_ne(const Args& a, int groups, int ne, cudaStream_t s) {
    if (ne > 1) ne = std::min(ne, iq_max_ne_for(groups));
    if (ne <= 1) launch_dn<T, 1>(a, groups, s);
    else if (ne <= 2) launch_dn<T, 2>(a, groups, s);
    else if (ne <= 4) launch_dn<T, 4>(a, groups, s);
    else if (ne <= 6) launch_dn<T, 6>(a, groups, s);
    else launch_dn<T, 8>(a, groups, s);
}
#include "ds4_iq_hip.inc"
template <int T, bool GU>
void launch_set(const SetArgs& a, dim3 grid, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    if (hipk::launch<T, GU>(a, s)) return;   // (gfx12, STRATA_DS4_HIPK=1: the matrix-core tiles)
#endif
#if !defined(STRATA_USE_HIP)
    if (tc_ok()) {
        strata_ds4_launch(set_tc_kernel<T, GU>, grid, kThreads, 0, s, a);
        return;
    }
#endif
    if (a.max_rows <= 16) {   // (a block of 64 rows would do 64 rows' FMAs for the few there are)
        grid.x = (unsigned) ((a.max_rows + 15) / 16);
        strata_ds4_launch(set_kernel<T, GU, 16>, grid, kThreads, 0, s, a);
        return;
    }
    strata_ds4_launch(set_kernel<T, GU>, grid, kThreads, 0, s, a);
}
// the light sets' int8 rows, per stream (kLightMaxExp kLightRows rows of k)
struct LightBuf {
    int8_t* q = nullptr;
    float* d = nullptr;
    size_t cap = 0;
    bool owned = true;
    size_t failed_need = 0;
    unsigned retries = 0;
};
std::mutex g_lmu;
std::map<std::pair<int, cudaStream_t>, LightBuf> g_light;   // (device, stream): the default stream 0 is one handle on every device
LightBuf* light_buf(cudaStream_t s, int k) {
    std::lock_guard<std::mutex> lk(g_lmu);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    LightBuf& b = g_light[{dev, s}];
    const size_t need = (size_t) kLightMaxExp * kLightRows * (size_t) std::max(k, 8192);
    const size_t dbytes = need / 32 * sizeof(float);
    if (b.cap < need) {
        // Wave S23 / Maya #2325: throttle retries & check free VRAM first so OOM never leaves sticky CUDA errors.
        if (b.failed_need != 0) {
            if (b.failed_need == need && ++b.retries < 64u) return nullptr;
            b.retries = 0;
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void) cudaGetLastError();
                return nullptr;
            }
            if (free_b < need + dbytes + (size_t) (1u << 20)) {
                b.failed_need = need;
                return nullptr;
            }
        }
        if (b.owned) {
            if (b.q != nullptr && cudaFree(b.q) != cudaSuccess) (void) cudaGetLastError();
            if (b.d != nullptr && cudaFree(b.d) != cudaSuccess) (void) cudaGetLastError();
        }
        b.q = nullptr;
        b.d = nullptr;
        b.cap = 0;
        b.owned = true;
        if (cudaMalloc(&b.q, need) != cudaSuccess || cudaMalloc(&b.d, dbytes) != cudaSuccess) {
            (void) cudaGetLastError();
            if (b.q != nullptr && cudaFree(b.q) != cudaSuccess) (void) cudaGetLastError();
            if (b.d != nullptr && cudaFree(b.d) != cudaSuccess) (void) cudaGetLastError();
            (void) cudaGetLastError();
            b.q = nullptr;
            b.d = nullptr;
            b.cap = 0;
            b.failed_need = need;
            b.retries = 0;
            static bool warned[64] = {};
            const int dslot = (dev >= 0 && dev < 64) ? dev : 0;
            if (!warned[dslot]) {
                warned[dslot] = true;
                std::fprintf(stderr, "ds4 iq: the light sets' scratch (%zu MB) failed on CUDA%d; the GEMM tiles take them\n",
                             need >> 20, dev);
            }
            return nullptr;
        }
        b.cap = need;
        b.owned = true;
        b.failed_need = 0;
        b.retries = 0;
    }
    return &b;
}
bool light_on() {   // STRATA_DS4_NO_LIGHT=1: every set through the GEMM tiles
    static const int env = [] {
        const char* v = std::getenv("STRATA_DS4_NO_LIGHT");
        if (v == nullptr || v[0] == '\0') return -1;
        return v[0] == '1' ? 0 : 1;
    }();
    if (env >= 0) return env != 0;
#if defined(STRATA_USE_HIP)
    // RDNA2 (gfx103x, e.g. RX 6700 XT): light_kernel_rows<kQ1_0, 16, true> hits an AMDGPU
    // memory aperture fault during chunked prefill; set_kernel runs at identical throughput
    // (~79 tok/s pp4K, ~108 tok/s pp8K) with zero faults.
    if (hipk::device_arch() == hipk::HipArch::Rdna2) return false;
#endif
    return true;
}
int light_max_rows_env() {
    static const int env = [] {
        const char* v = std::getenv("DS4_IQ_LIGHT_MAX");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::clamp(std::atoi(v), 0, kLightRows);
    }();
    return env;
}
int light_max_rows_cap() {
    if (!light_on()) return 0;
    const int env = light_max_rows_env();
    if (env >= 0) return env;
    return std::clamp(iq_arch_tune().light_max_rows, 0, kLightRows);
}
int light_ne_for_cap(int max_rows, int lmax) {
    if (lmax <= 0) return 0;
    const int cap = max_rows > 0 ? std::min(max_rows, lmax) : lmax;
    if (cap <= 4) return 4;
    if (cap <= 8) return 8;
    return kLightRows;
}
int light_ne_for(int max_rows) {
    return light_ne_for_cap(max_rows, light_max_rows_cap());
}
template <int T, bool GU>
void launch_light(const SetArgs& a, const LightBuf& b, int ne, cudaStream_t s) {
    const int tiles = ((GU ? a.n_ff : a.n_embd) + kWarps - 1) / kWarps;
    if (ne <= 4) {   // few rows: work items round a persistent grid (the codebook per block is then the cost)
        if constexpr (kPersist<T>)
            strata_ds4_launch(light_kernel<T, 4, GU>, items_grid<T>(a.n_exp * tiles, resident_ctas<light_kernel<T, 4, GU>>()), kThreads, 0, s, a, b.q, b.d);
        else   // (a small codebook: the release's kernel, which is the faster there)
            strata_ds4_launch(light_kernel_rows<T, 4, GU>, dim3((unsigned) tiles, (unsigned) a.n_exp), kThreads, 0, s, a, b.q, b.d);
    } else {   // more rows: compute bound, the release's kernel and grid
        const dim3 grid((unsigned) tiles, (unsigned) a.n_exp);
        if (ne <= 8) strata_ds4_launch(light_kernel_rows<T, 8, GU>, grid, kThreads, 0, s, a, b.q, b.d);
        else strata_ds4_launch(light_kernel_rows<T, kLightRows, GU>, grid, kThreads, 0, s, a, b.q, b.d);
    }
}
bool light_set_ne(const SetArgs& a, bool gu, int ne, cudaStream_t s) {
    if (ne <= 0) return false;
    const int K = gu ? a.n_embd : a.n_ff;
    LightBuf* b = light_buf(s, K);
    if (b == nullptr) return false;
    const dim3 gq((unsigned) ((K / 32 + kWarps - 1) / kWarps), (unsigned) (a.n_exp * kLightRows));
    strata_ds4_launch(light_q8_kernel, gq, kThreads, 0, s, gu ? a.xf : nullptr, gu ? nullptr : a.xh, a.idx, a.ldx, K, a.bounds,
                                            a.row0, ne, b->q, b->d);
    if (gu) {
        if (a.tg == kMXFP4) {
            launch_light<kMXFP4, true>(a, *b, ne, s);
            return true;
        }
#define LG_(T) launch_light<T, true>(a, *b, ne, s)
        DS4_IQ_SWITCH(a.tg, LG_)
#undef LG_
    } else {
        if (a.td == kMXFP4) {
            launch_light<kMXFP4, false>(a, *b, ne, s);
            return true;
        }
#define LD_(T) launch_light<T, false>(a, *b, ne, s)
        DS4_IQ_SWITCH(a.td, LD_)
#undef LD_
    }
    return true;
}
bool light_set(const SetArgs& a, bool gu, cudaStream_t s) {
    return light_set_ne(a, gu, light_ne_for(a.max_rows), s);
}

static bool dq_q5k_old() {
    static const bool old = [] {
        const char* v = std::getenv("DS4_Q5K_OLD");
        return v != nullptr && v[0] == '1';
    }();
    return old;
}

template <int T>
void mv_nc(const Jobs& J, int nj, int max_n, int max_c, cudaStream_t s) {
    if constexpr (T == kQ5_K) {
        if (!dq_q5k_old()) {
            bool aligned16 = true;
            for (int j = 0; j < nj; ++j) {
                if (((uintptr_t) J.j[j].w & 15u) != 0 || (J.j[j].ld & 15u) != 0) {
                    aligned16 = false;
                    break;
                }
            }
            if (aligned16) {
                bool all_nblk2 = true, all_nblk5 = true;
                for (int j = 0; j < nj; ++j) {
                    const int nb = J.j[j].k / 256;
                    if ((nb & 3) != 2) all_nblk2 = false;
                    if (nb != 5) all_nblk5 = false;
                }
                static const bool q5k_nblk5_on = [] {
                    const char* v = std::getenv("DS4_Q5K_NBLK5");
                    return v == nullptr || std::atoi(v) != 0;
                }();
                if (all_nblk2) {
                    if (max_c <= 1) {
                        const dim3 qgrid4((unsigned) ((max_n + 4 * 2 - 1) / (4 * 2)), (unsigned) nj);
                        strata_ds4_launch(mv_q5k_nblk2_kernel<1, 4>, qgrid4, 4 * 32, 0, s, J);
                        return;
                    }
                    const dim3 qgrid((unsigned) ((max_n + kWarps * 2 - 1) / (kWarps * 2)), (unsigned) nj);
                    if (max_c <= 4) strata_ds4_launch(mv_q5k_nblk2_kernel<4>, qgrid, kThreads, 0, s, J);
                    else if (max_c <= 8) strata_ds4_launch(mv_q5k_nblk2_kernel<8>, qgrid, kThreads, 0, s, J);
                    else strata_ds4_launch(mv_q5k_nblk2_kernel<16>, qgrid, kThreads, 0, s, J);
                    return;
                }
                if (all_nblk5 && q5k_nblk5_on) {
                    if (max_c <= 1) {
                        const dim3 qgrid4((unsigned) ((max_n + 4 * 4 - 1) / (4 * 4)), (unsigned) nj);
                        strata_ds4_launch(mv_q5k_nblk5_kernel<1, 4>, qgrid4, 4 * 32, 0, s, J);
                        return;
                    }
                    const dim3 qgrid((unsigned) ((max_n + kWarps * 4 - 1) / (kWarps * 4)), (unsigned) nj);
                    if (max_c <= 4) strata_ds4_launch(mv_q5k_nblk5_kernel<4>, qgrid, kThreads, 0, s, J);
                    else if (max_c <= 8) strata_ds4_launch(mv_q5k_nblk5_kernel<8>, qgrid, kThreads, 0, s, J);
                    else strata_ds4_launch(mv_q5k_nblk5_kernel<16>, qgrid, kThreads, 0, s, J);
                    return;
                }
                const dim3 qgrid((unsigned) ((max_n + kWarps - 1) / kWarps), (unsigned) nj);
                if (max_c <= 1) strata_ds4_launch(mv_q5k_kernel<1>, qgrid, kThreads, 0, s, J);
                else if (max_c <= 4) strata_ds4_launch(mv_q5k_kernel<4>, qgrid, kThreads, 0, s, J);
                else if (max_c <= 8) strata_ds4_launch(mv_q5k_kernel<8>, qgrid, kThreads, 0, s, J);
                else strata_ds4_launch(mv_q5k_kernel<16>, qgrid, kThreads, 0, s, J);
                return;
            }
        }
    }
    const dim3 grid((unsigned) ((max_n + kWarps - 1) / kWarps), (unsigned) nj);
#if defined(STRATA_USE_HIP)
    // gfx12 (HIP), Q2_K: the 1-column and the 4/16-column instantiations of this GEMV round a column one ulp apart on some outputs
    // (ds4_gguf_test --rows on p620 and r9700: about 0.4% of the outputs on random data; it depends on the call's column count class
    // only - not on the neighbours, the column's place, nor the int8 rounding of the activations; cause not found).  Every Q2_K call
    // therefore runs the 4-column kernel, in slices of 4 columns beyond that, so a column's result is the same whatever the rows
    // beside it (--parallel's multi step against a decode token).  No pack we ship or test has a Q2_K tensor.
    if constexpr (T == kQ2_K) {
        for (int c0 = 0; c0 < std::max(1, max_c); c0 += 4) {
            Jobs K = J;
            for (int j = 0; j < nj; ++j) {
                MvJob& b = K.j[j];
                const int nsb = b.k / 32;
                b.ncol = std::max(0, std::min(4, J.j[j].ncol - c0));
                b.xq += (size_t) c0 * b.k;
                b.xd += (size_t) c0 * nsb;
                b.y += (size_t) c0 * b.ycs;
            }
            strata_ds4_launch(mv_kernel<T, 4>, grid, kThreads, 0, s, K);
        }
        return;
    }
#endif
    if (max_c <= 1) strata_ds4_launch(mv_kernel<T, 1>, grid, kThreads, 0, s, J);
    else if (max_c <= 4) strata_ds4_launch(mv_kernel<T, 4>, grid, kThreads, 0, s, J);
    else if (max_c <= 8) strata_ds4_launch(mv_kernel<T, 8>, grid, kThreads, 0, s, J);
    else strata_ds4_launch(mv_kernel<T, 16>, grid, kThreads, 0, s, J);
}

// Coalesced Q5_K dense weight dequantizer (works for ANY k % 256 == 0, including wq_b k=1280 and s2 k=2304):
// 8 lanes per 176-byte Q5_K block (4 blocks/warp, 32 blocks/CTA).
// Coalesced 11x uint4 loads into shared stage + warp-local shared transpose -> 100% coalesced 512-byte uint4 stores.
__global__ void __launch_bounds__(kThreads) dq_rows_q5k_kernel(const uint8_t* __restrict__ raw, size_t ld, int k, int n,
                                                               uint16_t* __restrict__ dst, bool bf16) {
    __shared__ __align__(16) uint4 stage[kWarps][4][11];
    __shared__ __align__(16) uint4 out_sm[kWarps][128];
    const int warp = threadIdx.x >> 5;
    const int lane32 = threadIdx.x & 31;
    const int rw = lane32 >> 3;
    const int ib = lane32 & 7;
    const int nblk = k / 256;
    const size_t total_blks = (size_t) n * (size_t) nblk;
    const size_t total_u4 = total_blks * 32;
    uint4* st = stage[warp][rw];
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    for (size_t blk_base = ((size_t) blockIdx.x * kWarps + (size_t) warp) * 4;
         blk_base < total_blks;
         blk_base += (size_t) gridDim.x * kWarps * 4) {
        const size_t blk_idx = blk_base + (size_t) rw;
        const bool live = (blk_idx < total_blks);
        if (live) {
            const size_t r = blk_idx / (size_t) nblk;
            const size_t blk = blk_idx - r * (size_t) nblk;
            const uint4* src = reinterpret_cast<const uint4*>(raw + r * ld + blk * 176);
            st[ib] = ld_cs_u4(src + ib);
            if (ib < 3) st[8 + ib] = ld_cs_u4(src + 8 + ib);
        }
        __syncwarp();
        if (live) {
            const uint8_t* bp = reinterpret_cast<const uint8_t*>(st);
            int sc, m;
            q4k_scale(bp + 4, ib, sc, m);
            const float d_sc = __fmul_rn(h2f(bp), (float) sc);
            const float m_val = __fmul_rn(h2f(bp + 2), (float) m);
            const uint8_t* qs = bp + 48 + 32 * (ib >> 1);
            const uint8_t* qh = bp + 16;
            const int sh = 4 * (ib & 1);
            uint32_t hw[16];
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const uint32_t qw = ((ld4(qs + 4 * t) >> sh) & 0x0f0f0f0fu) |
                                    (((ld4(qh + 4 * t) >> ib) & 0x01010101u) << 4);
                const float v0 = __fsub_rn(__fmul_rn(d_sc, (float) (qw & 255u)), m_val);
                const float v1 = __fsub_rn(__fmul_rn(d_sc, (float) ((qw >> 8) & 255u)), m_val);
                const float v2 = __fsub_rn(__fmul_rn(d_sc, (float) ((qw >> 16) & 255u)), m_val);
                const float v3 = __fsub_rn(__fmul_rn(d_sc, (float) (qw >> 24)), m_val);
                const uint32_t h0 = bf16 ? strata::ds4::bf16_rn(v0) : __half_as_ushort(__float2half_rn(v0));
                const uint32_t h1 = bf16 ? strata::ds4::bf16_rn(v1) : __half_as_ushort(__float2half_rn(v1));
                const uint32_t h2 = bf16 ? strata::ds4::bf16_rn(v2) : __half_as_ushort(__float2half_rn(v2));
                const uint32_t h3 = bf16 ? strata::ds4::bf16_rn(v3) : __half_as_ushort(__float2half_rn(v3));
                hw[2 * t] = h0 | (h1 << 16);
                hw[2 * t + 1] = h2 | (h3 << 16);
            }
            uint4* om = &out_sm[warp][rw * 32 + ib * 4];
            om[0] = make_uint4(hw[0], hw[1], hw[2], hw[3]);
            om[1] = make_uint4(hw[4], hw[5], hw[6], hw[7]);
            om[2] = make_uint4(hw[8], hw[9], hw[10], hw[11]);
            om[3] = make_uint4(hw[12], hw[13], hw[14], hw[15]);
        }
        __syncwarp();
        const size_t base_u4 = blk_base * 32;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const size_t idx_u4 = base_u4 + (size_t) t * 32 + (size_t) lane32;
            if (idx_u4 < total_u4) dst4[idx_u4] = out_sm[warp][t * 32 + lane32];
        }
        __syncwarp();
    }
}

#if !defined(STRATA_USE_HIP)
// Cleanroom FP16->FP32 WMMA Tensor Core GEMM (64x128x32 tile, double-buffered SMEM + reg-staged LDG/MMA overlap).
// Computes y[r][c] = sum_k x16[r][k] * w16[c][k] (+ beta * y[r][c]) for r < rows, c < nc.
// Used on GB10 (sm_121) under CUDA 12.x where libcublas lacks native sm_121 TC SASS (~9.8 TFLOPS fallback vs 36-50+ TFLOPS here).
__global__ void __launch_bounds__(kThreads) wmma_gemm_f16_f32_kernel(
    const uint16_t* __restrict__ w16, int ldw,
    const uint16_t* __restrict__ x16, int ldx,
    float* __restrict__ y, int ldy,
    int rows, int nc, int K, float beta) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    constexpr int kBM = 64;
    constexpr int kBN = 128;
    constexpr int kBK = 32;
    constexpr int kLd = 40;  // 32 + 8 halves padding to eliminate SMEM bank conflicts
    struct Tiles {
        __half a[2][kBM][kLd];
        __half b[2][kBN][kLd];
    };
    struct Out {
        float c[kBM][kBN + 4];
    };
    __shared__ __align__(32) unsigned char smem[sizeof(Tiles) > sizeof(Out) ? sizeof(Tiles) : sizeof(Out)];
    Tiles& tl = *reinterpret_cast<Tiles*>(smem);
    Out& out = *reinterpret_cast<Out*>(smem);

    const int r0 = (int) blockIdx.x * kBM;
    const int c0 = (int) blockIdx.y * kBN;
    if (r0 >= rows || c0 >= nc) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int wm_ = warp >> 2;
    const int wn_ = warp & 3;

    const int ar = tid >> 2;
    const int ac = (tid & 3) << 3;
    const int br0 = ar;
    const int br1 = ar + 64;
    const bool a_ok = (r0 + ar) < rows;
    const bool b0_ok = (c0 + br0) < nc;
    const bool b1_ok = (c0 + br1) < nc;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) wm::fill_fragment(acc[mi][ni], 0.0f);

    *reinterpret_cast<uint4*>(&tl.a[0][ar][ac]) =
        a_ok ? *reinterpret_cast<const uint4*>(x16 + (size_t) (r0 + ar) * ldx + ac) : zero4;
    *reinterpret_cast<uint4*>(&tl.b[0][br0][ac]) =
        b0_ok ? *reinterpret_cast<const uint4*>(w16 + (size_t) (c0 + br0) * ldw + ac) : zero4;
    *reinterpret_cast<uint4*>(&tl.b[0][br1][ac]) =
        b1_ok ? *reinterpret_cast<const uint4*>(w16 + (size_t) (c0 + br1) * ldw + ac) : zero4;
    __syncthreads();

    for (int kk = 0; kk < K; kk += kBK) {
        const int cur = (kk >> 5) & 1;
        const int nxt = cur ^ 1;
        const int nk = kk + kBK;
        uint4 ra = zero4, rb0 = zero4, rb1 = zero4;
        if (nk < K) {
            if (a_ok) ra = *reinterpret_cast<const uint4*>(x16 + (size_t) (r0 + ar) * ldx + nk + ac);
            if (b0_ok) rb0 = *reinterpret_cast<const uint4*>(w16 + (size_t) (c0 + br0) * ldw + nk + ac);
            if (b1_ok) rb1 = *reinterpret_cast<const uint4*>(w16 + (size_t) (c0 + br1) * ldw + nk + ac);
        }
#pragma unroll
        for (int s = 0; s < kBK; s += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa[2];
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                wm::load_matrix_sync(fa[mi], &tl.a[cur][wm_ * 32 + mi * 16][s], kLd);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                wm::load_matrix_sync(fb[ni], &tl.b[cur][wn_ * 32 + ni * 16][s], kLd);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    wm::mma_sync(acc[mi][ni], fa[mi], fb[ni], acc[mi][ni]);
        }
        if (nk < K) {
            *reinterpret_cast<uint4*>(&tl.a[nxt][ar][ac]) = ra;
            *reinterpret_cast<uint4*>(&tl.b[nxt][br0][ac]) = rb0;
            *reinterpret_cast<uint4*>(&tl.b[nxt][br1][ac]) = rb1;
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            wm::store_matrix_sync(&out.c[wm_ * 32 + mi * 16][wn_ * 32 + ni * 16], acc[mi][ni], kBN + 4, wm::mem_row_major);
    __syncthreads();

    const int mr = min(kBM, rows - r0);
    const int mc = min(kBN, nc - c0);
    for (int i = tid; i < kBM * kBN; i += kThreads) {
        const int r = i >> 7;
        const int c = i & 127;
        if (r < mr && c < mc) {
            float* dst = y + (size_t) (r0 + r) * ldy + (c0 + c);
            const float v = out.c[r][c];
            *dst = (beta == 0.0f) ? v : fmaf(beta, *dst, v);
        }
    }
#else
    (void) w16; (void) ldw; (void) x16; (void) ldx; (void) y; (void) ldy;
    (void) rows; (void) nc; (void) K; (void) beta;
#endif
}
#endif

__global__ void __launch_bounds__(kThreads) f16_to_f32_kernel(
    const uint16_t* __restrict__ src, int lds, float* __restrict__ dst, int ldd, int rows, int cols) {
    const size_t total = (size_t) rows * (size_t) cols;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t) gridDim.x * blockDim.x) {
        const int r = (int) (i / (size_t) cols);
        const int c = (int) (i - (size_t) r * (size_t) cols);
        dst[(size_t) r * ldd + c] = __half2float(__ushort_as_half(src[(size_t) r * lds + c]));
    }
}


// ---------------------------------------------------------------- whole matrices as 16-bit rows (the chunked prompt's GEMMs)
// n rows of k values from `raw` (ld bytes a row): one thread a 32-value sub-block, the sub-block's codes and scales from decode<>
// (value = d s q - m of its half, ggml's dequantize_row_*), rounded to BF16 (bf16) or F16.
// The 32 values go through shared memory and are written coalesced (a warp's 32 threads cover 1024 contiguous values): a
// thread writing its own 32 values straight to dst wrote 2 bytes every 64 (a warp's store touches 32 cache lines), which
// measured 0.5 G weights/s on the R9700 - the 8K prompt's q_b stage 4 s.  DS4_DQ_OLD=1 keeps the old kernel for A/B.
template <int T>
__global__ void __launch_bounds__(kThreads) dq_rows_kernel2(const uint8_t* __restrict__ raw, size_t ld, int k, int n,
                                                            uint16_t* __restrict__ dst, bool bf16) {
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    __shared__ uint16_t sm[kThreads * 32];
    load_tab<T>(tab);
    __syncthreads();
    const int nsb = k / 32;
    const size_t total = (size_t) n * (size_t) nsb;   // 32-value sub-blocks
    const size_t vals = (size_t) n * (size_t) k;
    for (size_t base = (size_t) blockIdx.x * kThreads; base < total; base += (size_t) gridDim.x * kThreads) {
        const size_t i = base + threadIdx.x;
        uint16_t* o = sm + threadIdx.x * 32;
        if (i < total) {
            const size_t r = i / (size_t) nsb;
            const int kb = (int) (i - r * (size_t) nsb);
            Sub sb;
            sb.m0 = sb.m1 = 0.0f;
            decode<T, true>(raw + r * ld, kb, tab, sb);
            const float d0 = __fmul_rn(sb.d, (float) sb.s0), d1 = __fmul_rn(sb.d, (float) sb.s1);
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int q = (int) (int8_t) ((uint32_t) sb.q[j >> 2] >> (8 * (j & 3)));
                const float v = j < 16 ? __fsub_rn(__fmul_rn(d0, (float) q), sb.m0) : __fsub_rn(__fmul_rn(d1, (float) q), sb.m1);
                o[j] = bf16 ? strata::ds4::bf16_rn(v) : __half_as_ushort(__float2half_rn(v));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 32; ++j) o[j] = 0;
        }
        __syncthreads();
        // sm[m] is the block's value m (the sub-blocks are contiguous in the row-major output, rows included): write it
        // a thread's 32 values apart, so a warp's stores are 512 contiguous bytes each
        const size_t go = base * 32;
        uint16_t* d = dst + go;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const size_t m = (size_t) j * kThreads + threadIdx.x;
            if (go + m < vals) d[m] = sm[m];
        }
        __syncthreads();
    }
}

// The row-per-lane dq_rows_kernel is only for a type its staging serves: a codebook-free type whose 32 sub-blocks (4 blocks of 256 values) are
// at most the 44-uint4 (704 byte) shared buffer a warp has and a multiple of 16 bytes (Q4_K 576, Q5_K 704, Q2_K 336).  Q6_K (840) overflowed the
// buffer into the next warp's and gave wrong, run-to-run varying rows on a gfx11 device (UD-IQ1_S: garbage on every chunked prompt); every
// other type reads through dq_rows_kernel2, whatever the device or DS4_DQ_OLD says.
template <int T>
__host__ __device__ constexpr bool dq_old_ok() {
    return Ty<T>::TAB == 0 && (32 / kSB<T>) * Ty<T>::B <= 44 * 16 && ((32 / kSB<T>) * Ty<T>::B) % 16 == 0;
}

template <int T>
__global__ void __launch_bounds__(kThreads) dq_rows_kernel(const uint8_t* __restrict__ raw, size_t ld, int k, int n,
                                                           uint16_t* __restrict__ dst, bool bf16) {
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    load_tab<T>(tab);
    __syncthreads();
    const int nsb = k / 32;
    const size_t total = (size_t) n * (size_t) nsb;
    // A warp stages its 32 sub-blocks in shared through contiguous uint4 loads and decodes from there: a lane reading its own
    // 176-byte block at that stride touched 32 scattered sectors per instruction - the dequant's remaining cost once the stores
    // were vectorised (15.4 s of a 4K prompt, 23 GB of quantised input at ~1.5 GB/s).  Each lane decodes with the index relative
    // to the staged buffer (kb - kb0), which is exactly equivalent because kb0 is a multiple of the sub-blocks in a block.
    constexpr int kSpan = (32 / kSB<T>) * Ty<T>::B;      // bytes of a warp's 32 sub-blocks
    // (a codebook table already fills shared for the i-quants.  The staging buffer is 44 uint4 a warp (704 bytes) and is read as uint4:
    // Q6_K's 4 blocks are 840 bytes, which overflowed it into the next warp's and gave NaN rows on a gfx11 device (UD-IQ1_S, whose dense
    // attention is Q6_K: garbage on every chunked prompt) - a type whose span does not fit or is not 16-byte sized reads its own blocks)
    constexpr bool kCanStage = dq_old_ok<T>();
    const bool staged = (nsb % 32 == 0) && kCanStage;
    __shared__ uint4 sin4[kCanStage ? (kThreads / 32) * 44 : 1];
    const int lane32 = threadIdx.x & 31, wq = threadIdx.x >> 5;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const size_t r = i / (size_t) nsb;
        const int kb = (int) (i - r * (size_t) nsb);
        Sub sb;
        sb.m0 = sb.m1 = 0.0f;
        if (staged) {
            const size_t wbase = i - (size_t) lane32;   // (uniform in the warp: blockDim and the stride are multiples of 32)
            const size_t r0 = wbase / (size_t) nsb;
            const int kb0 = (int) (wbase - r0 * (size_t) nsb);
            const uint8_t* srcp = raw + r0 * ld + (size_t) (kb0 / kSB<T>) * Ty<T>::B;
            uint4* st = sin4 + wq * 44;
            for (int c = lane32; c < kSpan / 16; c += 32) st[c] = ld_cs_u4(((const uint4*) srcp) + c);
            __threadfence_block();
            __syncwarp();
            decode<T, false>((const uint8_t*) st, kb - kb0, tab, sb);
        } else
            decode<T, true>(raw + r * ld, kb, tab, sb);
        const float d0 = __fmul_rn(sb.d, (float) sb.s0), d1 = __fmul_rn(sb.d, (float) sb.s1);
        uint16_t* o = dst + r * (size_t) k + (size_t) kb * 32;
        // (the 32 halves packed into four 16-byte stores: 32 two-byte stores a lane, each lane 64 bytes from the next, write
        // ~16x the bytes they carry in DRAM sectors - measured as the dense dequant's whole cost: 6.6 GB to FP16 in 20.0 s)
        uint32_t hw[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int q0 = (int) (int8_t) ((uint32_t) sb.q[j >> 1] >> (8 * ((2 * j) & 3)));
            const int q1 = (int) (int8_t) ((uint32_t) sb.q[j >> 1] >> (8 * ((2 * j + 1) & 3)));
            const bool lo = (2 * j) < 16;
            const float v0 = lo ? __fsub_rn(__fmul_rn(d0, (float) q0), sb.m0) : __fsub_rn(__fmul_rn(d1, (float) q0), sb.m1);
            const bool lo1 = (2 * j + 1) < 16;
            const float v1 = lo1 ? __fsub_rn(__fmul_rn(d0, (float) q1), sb.m0) : __fsub_rn(__fmul_rn(d1, (float) q1), sb.m1);
            const uint32_t h0 = bf16 ? strata::ds4::bf16_rn(v0) : __half_as_ushort(__float2half_rn(v0));
            const uint32_t h1 = bf16 ? strata::ds4::bf16_rn(v1) : __half_as_ushort(__float2half_rn(v1));
            hw[j] = h0 | (h1 << 16);
        }
        uint4* o4 = (uint4*) o;
        o4[0] = make_uint4(hw[0], hw[1], hw[2], hw[3]);
        o4[1] = make_uint4(hw[4], hw[5], hw[6], hw[7]);
        o4[2] = make_uint4(hw[8], hw[9], hw[10], hw[11]);
        o4[3] = make_uint4(hw[12], hw[13], hw[14], hw[15]);
    }
}

}  // namespace

// Which dense dequantizer: dq_rows_kernel2 (the coalesced transpose, 0.2.7 DS Support: 566 -> 592 ppts on the R9700, ids identical) or the
// row-per-lane dq_rows_kernel, which main's fd33cb6ee gave 16-byte stores and a staged input.  That kernel gave different dense weights on
// every run on a gfx11 device (Strix Halo: layer 0 of a 200-token prompt differed by 27% between two runs of the same engine on the 2.25
// pack, 26% on UD-IQ1_S, where its Q6_K matrices also overflowed the staging buffer), so a gfx11 device no longer defaults to it - it
// was picked there for speed (4K prompt 79.5 -> 88.5 tok/s) - and DS4_DEFAULTS=026 does not reach it there either.  DS4_DQ_OLD=1 still
// forces it, and only for the types its staging serves (dq_old_ok); anywhere else DS4_DQ_OLD=0 forces kernel2 and DS4_DEFAULTS=026 /
// DS4_DQ_OLD=1 keep 0.2.6's kernel.  The detection is the device's gcnArchName (HIP only; a CUDA build has no gfx11).
static bool dq_device_is_gfx11() {
#if defined(STRATA_USE_HIP)
    static std::atomic<int> cache[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    int c = cache[dev].load();
    if (c == 0) {
        cudaDeviceProp prop{};
        const bool yes = cudaGetDeviceProperties(&prop, dev) == cudaSuccess && std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
        c = yes ? 2 : 1;
        cache[dev].store(c);
    }
    return c == 2;
#else
    return false;
#endif
}
static bool dq_use_old_kernel() {
    const char* dq_env = std::getenv("DS4_DQ_OLD");
    const int env = dq_env != nullptr && *dq_env != '\0' ? (std::atoi(dq_env) != 0 ? 1 : 0) : -1;
    if (dq_device_is_gfx11()) return env == 1;
    const bool v026 = strata::ds4::defaults_026();   // DS4_DEFAULTS=026: 0.2.6's row-per-lane dequantizer (the same values, bit for bit)
    return strata::ds4::dq_old_default(env, false, v026);
}

bool dequant_rows(int type, const void* raw, size_t ld, int k, int n, uint16_t* dst, bool bf16, cudaStream_t s) {
    if (raw == nullptr || k % 256 != 0 || n <= 0) return false;
    if (type == kQ5_K && !dq_q5k_old() &&
        ((uintptr_t) raw & 15u) == 0 && (ld & 15u) == 0 && ((uintptr_t) dst & 15u) == 0) {
        const size_t total_blks = (size_t) n * (size_t) (k / 256);
        const unsigned qblocks = (unsigned) std::min<size_t>((total_blks + kWarps * 4 - 1) / (kWarps * 4), 65535);
        strata_ds4_launch(dq_rows_q5k_kernel, qblocks, kThreads, 0, s, (const uint8_t*) raw, ld, k, n, dst, bf16);
        return cudaGetLastError() == cudaSuccess;
    }
    const unsigned blocks = (unsigned) std::min<size_t>(((size_t) n * (size_t) (k / 32) + kThreads - 1) / kThreads, 65535);
    const bool old = dq_use_old_kernel();
#define DS4_DQ(T) do {                                                                                    \
        if (old && dq_old_ok<T>())                                                                        \
            strata_ds4_launch(dq_rows_kernel<T>, blocks, kThreads, 0, s, (const uint8_t*) raw, ld, k, n, dst, bf16);      \
        else                                                                                              \
            strata_ds4_launch(dq_rows_kernel2<T>, blocks, kThreads, 0, s, (const uint8_t*) raw, ld, k, n, dst, bf16);     \
    } while (0)
    switch (type) {
        case kQ1_0: DS4_DQ(kQ1_0); break;
        case kIQ2_XXS: DS4_DQ(kIQ2_XXS); break;
        case kIQ2_XS: DS4_DQ(kIQ2_XS); break;
        case kIQ2_S: DS4_DQ(kIQ2_S); break;
        case kIQ3_XXS: DS4_DQ(kIQ3_XXS); break;
        case kIQ3_S: DS4_DQ(kIQ3_S); break;
        case kIQ4_XS: DS4_DQ(kIQ4_XS); break;
        case kIQ1_S: DS4_DQ(kIQ1_S); break;
        case kIQ1_M: DS4_DQ(kIQ1_M); break;
        case kIQ4_NL: DS4_DQ(kIQ4_NL); break;
        case kQ4_K: DS4_DQ(kQ4_K); break;
        case kQ5_K: DS4_DQ(kQ5_K); break;
        case kQ6_K: DS4_DQ(kQ6_K); break;
        case kQ2_K: DS4_DQ(kQ2_K); break;
        case kQ3_K: DS4_DQ(kQ3_K); break;
        default: return false;
    }
#undef DS4_DQ
    return cudaGetLastError() == cudaSuccess;
}

bool supported(int t) {
#if defined(STRATA_METAL)
    // Native Q1_0 (qt=41) and IQ1_S/IQ1_M/IQ2_*/IQ3_XXS/Q4_K/Q5_K/Q6_K are supported in Metal MSL.
    if (t == kIQ4_NL) return false;
#endif
    // the types the kernels below are instantiated for (DS4_IQ_SWITCH + the dense K-quants)
    switch (t) {
        case kQ1_0:
        case kIQ2_XXS: case kIQ2_XS: case kIQ2_S: case kIQ3_XXS: case kIQ3_S: case kIQ4_XS:
        case kIQ1_S: case kIQ1_M: case kIQ4_NL:
        case kQ4_K: case kQ5_K: case kQ6_K: case kQ2_K: case kQ3_K:
            return true;
        default:
            return false;
    }
}

bool known(int t) { return block_bytes(t) > 0; }

int block_values(int t) {
    if (t == kIQ4_NL) return 32;
    if (t == kQ1_0) return 128;
    return is_tq(t) ? 128 : block_bytes(t) > 0 ? 256 : 0;
}

int block_bytes(int t) {
    if (is_tq(t)) return 2 + 4 * tq_kbits(t);
    switch (t) {
        case kQ1_0: return Ty<kQ1_0>::B;
        case kIQ2_XXS: return Ty<kIQ2_XXS>::B;
        case kIQ2_XS: return Ty<kIQ2_XS>::B;
        case kIQ2_S: return Ty<kIQ2_S>::B;
        case kIQ3_XXS: return Ty<kIQ3_XXS>::B;
        case kIQ3_S: return Ty<kIQ3_S>::B;
        case kIQ4_XS: return Ty<kIQ4_XS>::B;
        case kQ4_K: return Ty<kQ4_K>::B;
        case kQ5_K: return Ty<kQ5_K>::B;
        case kQ6_K: return Ty<kQ6_K>::B;
        case kQ2_K: return Ty<kQ2_K>::B;
        case kQ3_K: return Ty<kQ3_K>::B;
        case kIQ1_S: return Ty<kIQ1_S>::B;
        case kIQ1_M: return Ty<kIQ1_M>::B;
        case kIQ4_NL: return Ty<kIQ4_NL>::B;
        default: return 0;
    }
}

const char* name(int t) {
    switch (t) {
        case kQ1_0: return "Q1_0";
        case kTQK6: return "TQK6";
        case kTQK7: return "TQK7";
        case kTQK5X: return "TQK5X";
        case kTQK4X: return "TQK4X";
        case kTQK5T: return "TQK5T";
        case kTQK4T: return "TQK4T";
        case kIQ2_XXS: return "IQ2_XXS";
        case kIQ2_XS: return "IQ2_XS";
        case kIQ2_S: return "IQ2_S";
        case kIQ3_XXS: return "IQ3_XXS";
        case kIQ3_S: return "IQ3_S";
        case kIQ4_XS: return "IQ4_XS";
        case kQ4_K: return "Q4_K";
        case kQ5_K: return "Q5_K";
        case kQ6_K: return "Q6_K";
        case kQ2_K: return "Q2_K";
        case kQ3_K: return "Q3_K";
        case kIQ1_S: return "IQ1_S";
        case kIQ1_M: return "IQ1_M";
        case kIQ4_NL: return "IQ4_NL";
        default: return "?";
    }
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
namespace v100_moe {
template <bool GU>
bool try_launch_bsoa_decode(const Args& a, int groups, int ne_max, cudaStream_t s);
}
#endif

bool gate_up(const Args& a, int groups, int ne_max, cudaStream_t s) {
#if defined(STRATA_METAL)
    // gate_up_kernel on the Metal dispatch (the prompt / window path's expert GEMM); the launch below is the fallback
    if (::strata::dsv41::metal_host::iq_gu(a.plan_ptr, a.grp_ptr, a.grp_start, a.grp_ent, a.n_groups, a.tr, a.n_embd,
                                           a.n_ff, a.limit, a.xq, a.xd, a.h, a.tg, groups))
        return true;
#endif
    if (is_tq(a.tg)) return tq::gate_up(a, groups, ne_max, s);
    const bool bsoa_req = (a.bsoa & 3) != 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (v100_moe::try_launch_bsoa_decode<true>(a, groups, ne_max, s)) return true;
#endif
    if (bsoa_req) return false;
    if (a.n_embd % 256 != 0 || a.n_ff % (kWarps * kGuRW) != 0) return false;
#define GU_(T) gu_ne<T>(a, groups, ne_max, s)
    DS4_IQ_SWITCH(a.tg, GU_)
#undef GU_
    return true;
}

bool down(const Args& a, int groups, int ne_max, cudaStream_t s) {
#if defined(STRATA_METAL)
    // down_kernel on the Metal dispatch; the launch below is the fallback
    if (::strata::dsv41::metal_host::iq_dn(a.plan_ptr, a.grp_ptr, a.grp_start, a.grp_ent, a.n_groups, a.tr, a.n_embd,
                                           a.n_ff, a.hq, a.hd, a.part, a.td, groups))
        return true;
#endif
    if (is_tq(a.td)) return tq::down(a, groups, ne_max, s);
    const bool bsoa_req = (a.bsoa & 4) != 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (v100_moe::try_launch_bsoa_decode<false>(a, groups, ne_max, s)) return true;
#endif
    if (bsoa_req) return false;
    if (a.n_ff % 256 != 0 || a.n_embd % (kWarps * kDnRW) != 0) return false;
#define DN_(T) dn_ne<T>(a, groups, ne_max, s)
    DS4_IQ_SWITCH(a.td, DN_)
#undef DN_
    return true;
}

int light_rows_taken(int max_rows) {
    return light_ne_for(max_rows);
}
bool light_gate_up(const SetArgs& a, cudaStream_t s) {
    if (is_tq(a.tg)) return false;   // (the trellis sets take the tiles for every expert)
    if (a.n_exp > kLightMaxExp || light_max_rows_cap() <= 0 || a.n_embd % 256 != 0 || a.n_ff % 256 != 0) return false;
    return light_set(a, true, s);
}
bool light_down(const SetArgs& a, cudaStream_t s) {
    if (is_tq(a.td)) return false;
    if (a.n_exp > kLightMaxExp || light_max_rows_cap() <= 0 || a.n_embd % 256 != 0 || a.n_ff % 256 != 0) return false;
    return light_set(a, false, s);
}

bool hipk_force(int mode) {
#if defined(STRATA_USE_HIP)
    hipk::force_mode().store(mode, std::memory_order_relaxed);
    return mode < 0 || hipk::ok_device() || mode == 0;
#else
    (void) mode;
    return false;
#endif
}
long long hipk_launches() {
#if defined(STRATA_USE_HIP)
    return hipk::launches().load(std::memory_order_relaxed);
#else
    return -1;
#endif
}


// ============================================================================
// Volta sm_70 FP16-LUT Grouped MoE Prefill Engine (DS4_V100_MOE=1)
// Supports IQ1_S (19), IQ1_M (29), IQ2_XXS (16), IQ2_S (22) -- 99.9% of GSQ-RCO IQ1_M experts!
//   - IQ1_S / IQ1_M: 2048-entry FP16 LUT (32 KiB L1/L2) + 4x HFMA2 (zero __vsub4!)
//   - IQ2_XXS / IQ2_S: FP16 LUT + HMUL2 ^ XOR sign flip
//   - Fused gate+up+SwiGLU -> FP16 h16 (BN=64 gate + 64 up = 128) & direct down -> FP32 y (BN=128)
//   - Exact 4-bucket tile compaction (<=16: BM16, 17..32: BM32, 33..64: BM64, >64: BM64xMT4)
//   - Per-device ring-buffered pinned tile descriptors (zero host sync, multi-GPU thread-safe)
// ============================================================================
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
namespace v100_moe {

constexpr int kThreads = 256;
constexpr int kBN = 128;
constexpr int kMaxTiles = 2048;
constexpr int kRingSlots = 64;

__device__ uint4 g_iq1s_h2[2048];
__device__ uint16_t g_iq1s_u16[2048];
__device__ uint4 g_iq2xxs_h2[256];
__device__ uint2 g_iq2xxs_u64[256];
__device__ uint4 g_iq2s_h2[1024];
__device__ uint2 g_iq2s_u64[1024];
__device__ uint4 g_sgn128_xor[128];
__device__ uint4 g_sgn256_xor[256];

__device__ __forceinline__ uint4 sgn8_to_xor(uint32_t s) {
    return make_uint4(((s & 1u) << 15) | ((s & 2u) << 30),
                      ((s & 4u) << 13) | ((s & 8u) << 28),
                      ((s & 16u) << 11) | ((s & 32u) << 26),
                      ((s & 64u) << 9) | ((s & 128u) << 24));
}

__device__ __forceinline__ uint32_t h2mul_u(uint32_t g, __half2 d) {
    __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&g), d);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return (a & b) | c;
#endif
}

__device__ __forceinline__ uint32_t lop3_78(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0x78;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return a ^ (b & c);
#endif
}

__device__ __forceinline__ float swiglu_fast(float gv, float uv, float limit) {
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    return __fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, __expf(-gv))), uv);
}

// Exact 0x5800 fused-delta 2-bit unpacker from 4 KiB SMEM g_iq1s_u16 (0-ULP vs g_iq1s_h2, half the SMEM of u32 LUT).
__device__ __forceinline__ uint4 iq1_u16_to_u4(uint16_t g16, bool neg, __half2 dh2) {
    const uint32_t q = __byte_perm((uint32_t) g16, 0u, 0x4140);
    const uint32_t del_u = neg ? 0xD809D809u : 0xD807D807u;   // -129.125 / -128.875 in FP16x2
    const __half2 del_h2 = *reinterpret_cast<const __half2*>(&del_u);
    const uint32_t u0 = lop3_ea(q << 3, 0x00180018u, 0x58005800u);
    const uint32_t u1 = lop3_ea(q << 1, 0x00180018u, 0x58005800u);
    const uint32_t u2 = lop3_ea(q >> 1, 0x00180018u, 0x58005800u);
    const uint32_t u3 = lop3_ea(q >> 3, 0x00180018u, 0x58005800u);
    const __half2 h0 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&u0), del_h2), dh2);
    const __half2 h1 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&u1), del_h2), dh2);
    const __half2 h2 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&u2), del_h2), dh2);
    const __half2 h3 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&u3), del_h2), dh2);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

__global__ void init_luts_kernel() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    const int tid = (int) threadIdx.x;
    for (int i = tid; i < 2048; i += blockDim.x) {
        const uint32_t g = iq1s_grid_gpu[i];
        const uint32_t c0 = (g >> 0) & 0xFu, c1 = (g >> 8) & 0xFu, c2 = (g >> 16) & 0xFu, c3 = (g >> 24) & 0xFu;
        const uint32_t c4 = (g >> 4) & 0xFu, c5 = (g >> 12) & 0xFu, c6 = (g >> 20) & 0xFu, c7 = (g >> 28) & 0xFu;
        __half2 h[4];
        // Low nibbles -> values 0..3; High nibbles -> values 4..7 (code 0->-1, 1->0, 2->+1)
        h[0] = __floats2half2_rn((float) ((int) c0 - 1), (float) ((int) c1 - 1));
        h[1] = __floats2half2_rn((float) ((int) c2 - 1), (float) ((int) c3 - 1));
        h[2] = __floats2half2_rn((float) ((int) c4 - 1), (float) ((int) c5 - 1));
        h[3] = __floats2half2_rn((float) ((int) c6 - 1), (float) ((int) c7 - 1));
        g_iq1s_h2[i] = *reinterpret_cast<const uint4*>(h);
        const uint32_t lo = (c0 & 3u) | ((c2 & 3u) << 2) | ((c4 & 3u) << 4) | ((c6 & 3u) << 6);
        const uint32_t hi = (c1 & 3u) | ((c3 & 3u) << 2) | ((c5 & 3u) << 4) | ((c7 & 3u) << 6);
        g_iq1s_u16[i] = (uint16_t) (lo | (hi << 8));
    }
    if (tid < 256) {
        const uint64_t g64 = iq2xxs_grid[tid];
        __half2 h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            h[j] = __floats2half2_rn((float) ((g64 >> (16 * j)) & 0xffu) * 0.25f,
                                     (float) ((g64 >> (16 * j + 8)) & 0xffu) * 0.25f);
        g_iq2xxs_h2[tid] = *reinterpret_cast<const uint4*>(h);
        g_iq2xxs_u64[tid] = make_uint2((uint32_t) (g64 & 0xffffffffull), (uint32_t) (g64 >> 32));
        g_sgn256_xor[tid] = sgn8_to_xor((uint32_t) tid);
    }
    if (tid < 128) {
        const uint32_t v = (uint32_t) tid;
        g_sgn128_xor[tid] = sgn8_to_xor(v | ((__popc(v) & 1u) << 7));
    }
    for (int i = tid; i < 1024; i += blockDim.x) {
        const uint64_t g64 = iq2s_grid[i];
        __half2 h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            h[j] = __floats2half2_rn((float) ((g64 >> (16 * j)) & 0xffu) * 0.25f,
                                     (float) ((g64 >> (16 * j + 8)) & 0xffu) * 0.25f);
        g_iq2s_h2[i] = *reinterpret_cast<const uint4*>(h);
        g_iq2s_u64[i] = make_uint2((uint32_t) (g64 & 0xffffffffull), (uint32_t) (g64 >> 32));
    }
#endif
}

// Pure VRAM tile builder on compute stream: reads a.bounds already in VRAM and emits compacted int2(e, row_off)
// buckets directly into VRAM d_ring -- zero H2D Copy-Engine traffic (eliminates PCIe HOL stall behind expert streaming),
// zero host pinned ring, zero cudaEventSynchronize, 100% CUDA-Graph safe.
__global__ void build_v100_tiles_kernel(const int* __restrict__ bounds, int n_exp, int skip_le, int skip_ge,
                                        int2* __restrict__ out, int o16, int o32, int o64, int o256) {
    if (threadIdx.x != 0) return;
    for (int e = 0; e < n_exp; ++e) {
        const int r = bounds[e + 1] - bounds[e];
        if (r <= skip_le || (skip_ge > 0 && r >= skip_ge)) continue;
        if (r <= 16) {
            out[o16++] = make_int2(e, 0);
        } else if (r <= 32) {
            out[o32++] = make_int2(e, 0);
        } else if (r <= 128) {
            for (int off = 0; off < r; off += 64) out[o64++] = make_int2(e, off);
        } else {
            for (int off = 0; off < r; off += 256) out[o256++] = make_int2(e, off);
        }
    }
}

template <int TY>
__device__ __forceinline__ void dq_sub_h2(const uint8_t* __restrict__ wr, int ibs, int ib, int il, __half* dst,
                                          const uint4* sm_g16, const uint4* sm_sgn, const uint16_t* sm_iq1,
                                          const uint2* sm_iq2s) {
    if constexpr (TY == kIQ1_S) {
        const uint8_t* b = wr + (size_t) ibs * 50;
        const uint16_t qh = ld_cs_u16(b + 34 + 2 * ib);
        const uint32_t idx = (uint32_t) ld_cs_u8(b + 2 + 4 * ib + il) | (((uint32_t) (qh >> (3 * il)) & 7u) << 8);
        const float d = h2f_cs(b) * (float) (2 * (int) ((qh >> 12) & 7u) + 1);
        const __half2 dh2 = __float2half2_rn(d);
        *reinterpret_cast<uint4*>(dst) = iq1_u16_to_u4(sm_iq1[idx], (qh & 0x8000u) != 0, dh2);
    } else if constexpr (TY == kIQ1_M) {
        // 56-byte IQ1_M block in 256B-aligned rows -> b + 48 is strictly 8-byte aligned: 1x ld_cs_u2 (replaces 4x U16)!
        const uint8_t* b = wr + (size_t) ibs * 56;
        const uint8_t qh = ld_cs_u8(b + 32 + 2 * ib + (il >> 1));
        const uint2 sw = ld_cs_u2(reinterpret_cast<const uint2*>(b + 48));
        const uint32_t wsc = (ib < 4) ? sw.x : sw.y;
        const uint32_t sc = (ib & 2) ? (wsc >> 16) : wsc;
        const uint32_t d16_lo = ((sw.x >> 12) & 0x000fu) | ((sw.x >> 24) & 0x00f0u);
        const uint32_t d16_hi = ((sw.y >> 4)  & 0x0f00u) | ((sw.y >> 16) & 0xf000u);
        const uint16_t d16 = (uint16_t) (d16_lo | d16_hi);
        const uint32_t idx = (uint32_t) ld_cs_u8(b + 4 * ib + il) | ((uint32_t) (qh << ((il & 1) ? 4 : 8)) & 0x700u);
        const bool neg = ((il & 1) ? (qh & 0x80u) : (qh & 0x08u)) != 0;
        const int sh = (int) ((sc >> (6 * (ib & 1) + (il < 2 ? 0 : 3))) & 7u);
        const float d = __half2float(__ushort_as_half(d16)) * (float) (2 * sh + 1);
        const __half2 dh2 = __float2half2_rn(d);
        *reinterpret_cast<uint4*>(dst) = iq1_u16_to_u4(sm_iq1[idx], neg, dh2);
    } else if constexpr (TY == kIQ2_XXS) {
        const uint8_t* b = wr + (size_t) ibs * 66;
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t aux32 = ld2_cs(q + 4);
        const float sc = __uint_as_float(0x4b000000u | (aux32 >> 28)) - 8388607.5f;
        const __half2 dh2 = __float2half2_rn(h2f_cs(b) * sc);
        const uint4 g = sm_g16[ld_cs_u8(q + il)];
        const uint4 s = sm_sgn[(aux32 >> (7 * il)) & 127u];
        uint4 o;
        o.x = h2mul_u(g.x ^ s.x, dh2);
        o.y = h2mul_u(g.y ^ s.y, dh2);
        o.z = h2mul_u(g.z ^ s.z, dh2);
        o.w = h2mul_u(g.w ^ s.w, dh2);
        *reinterpret_cast<uint4*>(dst) = o;
    } else {   // kIQ2_S: 8 KiB SMEM uint64 LUT + 0x6400 PRMT/HSUB2 + in-reg sign mask + ld_cs weight loads
        const uint8_t* b = wr + (size_t) ibs * 82;
        const uint8_t* qs = b + 2;
        const uint32_t idx = (uint32_t) ld_cs_u8(qs + 4 * ib + il) |
                             ((((uint32_t) ld_cs_u8(b + 66 + ib)) << (8 - 2 * il)) & 0x300u);
        const uint32_t sc_u = (ld_cs_u8(b + 74 + ib) >> (4 * (il >> 1))) & 15u;
        const float sc = __uint_as_float(0x4b000000u | sc_u) - 8388607.5f;
        const __half2 dh2 = __float2half2_rn(h2f_cs(b) * (0.25f * sc));
        const uint2 g64 = sm_iq2s[idx];
        const uint32_t c64 = 0x64006400u;
        const __half2 h64 = *reinterpret_cast<const __half2*>(&c64);
        const uint32_t u0 = __byte_perm(g64.x, c64, 0x5150u);
        const uint32_t u1 = __byte_perm(g64.x, c64, 0x5352u);
        const uint32_t u2 = __byte_perm(g64.y, c64, 0x5150u);
        const uint32_t u3 = __byte_perm(g64.y, c64, 0x5352u);
        const __half2 g0 = __hsub2(*reinterpret_cast<const __half2*>(&u0), h64);
        const __half2 g1 = __hsub2(*reinterpret_cast<const __half2*>(&u1), h64);
        const __half2 g2 = __hsub2(*reinterpret_cast<const __half2*>(&u2), h64);
        const __half2 g3 = __hsub2(*reinterpret_cast<const __half2*>(&u3), h64);
        const uint32_t s8 = ld_cs_u8(qs + 32 + 4 * ib + il);
        const uint32_t m0 = (s8 & 3u) * 0x40008000u;
        const uint32_t m1 = ((s8 >> 2) & 3u) * 0x40008000u;
        const uint32_t m2 = ((s8 >> 4) & 3u) * 0x40008000u;
        const uint32_t m3 = ((s8 >> 6) & 3u) * 0x40008000u;
        uint4 o;
        o.x = h2mul_u(lop3_78(*reinterpret_cast<const uint32_t*>(&g0), m0, 0x80008000u), dh2);
        o.y = h2mul_u(lop3_78(*reinterpret_cast<const uint32_t*>(&g1), m1, 0x80008000u), dh2);
        o.z = h2mul_u(lop3_78(*reinterpret_cast<const uint32_t*>(&g2), m2, 0x80008000u), dh2);
        o.w = h2mul_u(lop3_78(*reinterpret_cast<const uint32_t*>(&g3), m3, 0x80008000u), dh2);
        *reinterpret_cast<uint4*>(dst) = o;
    }
}

template <int TY>
__host__ __device__ constexpr size_t smem_bytes_t(int bm, int wk, int xk) {
    constexpr size_t lut = (TY == kIQ1_S || TY == kIQ1_M) ? 4096u : (TY == kIQ2_S ? 8192u : 0u);
    const size_t tile = lut + (size_t) kBN * (wk + 8) * sizeof(__half) + (size_t) bm * (xk + 8) * sizeof(__half);
    const size_t out = (size_t) bm * (kBN + 4) * sizeof(float);
    return tile > out ? tile : out;
}

template <int TY, bool GU, int BM, int WK, int XK, int MT, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) set_v100_kernel(const SetArgs a, const int2* __restrict__ tiles,
                                                                 int ch_per_e) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    static_assert(BM == 16 || BM == 32 || BM == 64);
    static_assert(WK == 64 || WK == 128 || WK == 256);
    constexpr int LDW = WK + 8, LDX = XK + 8;
    constexpr int M_FRAGS = (BM == 64) ? 2 : 1;
    constexpr int N_FRAGS = (BM == 16) ? 1 : 2;
    constexpr int XQ = BM * (XK / 8) / kThreads;
    static_assert(XQ >= 1 && BM * (XK / 8) == XQ * kThreads);

    extern __shared__ __align__(16) unsigned char sm_raw[];
    constexpr bool kHasIq1Lut = (TY == kIQ1_S || TY == kIQ1_M);
    constexpr bool kHasIq2sLut = (TY == kIQ2_S);
    constexpr size_t kLutBytes = kHasIq1Lut ? 4096u : (kHasIq2sLut ? 8192u : 0u);
    uint16_t* sm_iq1 = kHasIq1Lut ? reinterpret_cast<uint16_t*>(sm_raw) : nullptr;
    uint2* sm_iq2s = kHasIq2sLut ? reinterpret_cast<uint2*>(sm_raw) : nullptr;
    __half* sw = reinterpret_cast<__half*>(sm_raw + kLutBytes);
    __half* sx = sw + kBN * LDW;

    int e, row_off;
    if (tiles != nullptr) {
        const int2 tl = tiles[blockIdx.y];
        e = tl.x;
        row_off = tl.y;
    } else {
        e = (int) blockIdx.y / ch_per_e;
        row_off = ((int) blockIdx.y % ch_per_e) * (MT * BM);
    }
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int tot_r = hi - lo;
    if (tot_r <= a.skip_le || (a.skip_ge > 0 && tot_r >= a.skip_ge)) return;
    const int c0 = lo + row_off;
    if (c0 >= hi) return;
    const int crow = min(MT * BM, hi - c0);
    const int nmt = (crow + BM - 1) / BM;

    const int K = GU ? a.n_embd : a.n_ff;
    const size_t rb = row_bytes_t<TY>(K);
    const uint8_t* we = a.wbase + (size_t) e * a.stride;
    const uint8_t* w0 = we + a.tr[GU ? 0 : 2];
    const uint8_t* w1 = GU ? (we + a.tr[1]) : nullptr;
    const int n0 = (int) blockIdx.x * (GU ? 64 : kBN);
    const __half* X = reinterpret_cast<const __half*>(GU ? a.xf16 : a.xh);
    const int ldx = a.ldx;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm_id = (BM == 16) ? 0 : (warp >> 2);
    const int wn_id = (BM == 16) ? warp : (warp & 3);
    const int wm_row = wm_id * (M_FRAGS * 16);
    const int wn_col = wn_id * (N_FRAGS * 16);

    __shared__ __align__(16) uint4 sm_g16[TY == kIQ2_XXS ? 256 : 1];
    __shared__ __align__(16) uint4 sm_sgn[(TY == kIQ2_XXS) ? 128 : 1];
    __shared__ int s_idx[GU ? (MT * BM) : 1];

    if constexpr (kHasIq1Lut) {
        reinterpret_cast<uint4*>(sm_iq1)[tid] = reinterpret_cast<const uint4*>(g_iq1s_u16)[tid];
    } else if constexpr (kHasIq2sLut) {
        reinterpret_cast<uint4*>(sm_iq2s)[tid] = reinterpret_cast<const uint4*>(g_iq2s_u64)[tid];
        reinterpret_cast<uint4*>(sm_iq2s)[tid + kThreads] = reinterpret_cast<const uint4*>(g_iq2s_u64)[tid + kThreads];
    } else if constexpr (TY == kIQ2_XXS) {
        sm_g16[tid] = g_iq2xxs_h2[tid];
        if (tid < 128) sm_sgn[tid] = g_sgn128_xor[tid];
    }
    if constexpr (GU) {
        for (int i = tid; i < MT * BM; i += kThreads)
            s_idx[i] = (i < crow) ? a.idx[c0 + i] : -1;
    }
    __syncthreads();

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[MT][M_FRAGS][N_FRAGS];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int fa = 0; fa < M_FRAGS; ++fa)
#pragma unroll
            for (int fb = 0; fb < N_FRAGS; ++fb) wm::fill_fragment(acc[t][fa][fb], 0.0f);

    auto wrow_ptr = [&](int r) -> const uint8_t* {
        if constexpr (GU)
            return (r < 64) ? (w0 + (size_t) (n0 + r) * rb) : (w1 + (size_t) (n0 + (r - 64)) * rb);
        else
            return w0 + (size_t) (n0 + r) * rb;
    };

    auto load_x_vec = [&](int t, int r, int rows, int k_off) -> uint4 {
        if (r >= rows) return make_uint4(0u, 0u, 0u, 0u);
        const int sr = GU ? s_idx[t * BM + r] : (c0 + t * BM + r);
        return *reinterpret_cast<const uint4*>(X + (size_t) sr * ldx + k_off);
    };

    if constexpr (WK == XK) {
        for (int k0 = 0; k0 < K; k0 += WK) {
            const int ibs = k0 >> 8;
            if constexpr (WK == 64) {
                const int qh = (k0 >> 6) & 3;
                const int sub = lane & 7, rr = lane >> 3;
                const int ib = 2 * qh + (sub & 1), il = sub >> 1;
                const int col_off = 32 * (sub & 1) + 8 * il;
                for (int r = 4 * warp + rr; r < kBN; r += 32)
                    dq_sub_h2<TY>(wrow_ptr(r), ibs, ib, il, sw + r * LDW + col_off, sm_g16, sm_sgn, sm_iq1, sm_iq2s);
            } else {
                const int kh = (k0 >> 7) & 1;
                const int sub = lane & 15, rr = lane >> 4;
                const int ib = 4 * kh + (sub & 3), il = sub >> 2;
                const int col_off = 32 * (sub & 3) + 8 * il;
                for (int r = 2 * warp + rr; r < kBN; r += 16)
                    dq_sub_h2<TY>(wrow_ptr(r), ibs, ib, il, sw + r * LDW + col_off, sm_g16, sm_sgn, sm_iq1, sm_iq2s);
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t >= nmt) break;
                const int rows = min(BM, crow - t * BM);
                if (t > 0) __syncthreads();
#pragma unroll
                for (int q = 0; q < XQ; ++q) {
                    const int i = tid + q * kThreads;
                    const int r = i / (XK / 8), c = (i % (XK / 8)) * 8;
                    *reinterpret_cast<uint4*>(sx + r * LDX + c) = load_x_vec(t, r, rows, k0 + c);
                }
                __syncthreads();
#pragma unroll
                for (int kk = 0; kk < WK; kk += 16) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa_m[M_FRAGS];
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb_m[N_FRAGS];
#pragma unroll
                    for (int fa = 0; fa < M_FRAGS; ++fa)
                        wm::load_matrix_sync(fa_m[fa], sx + (wm_row + fa * 16) * LDX + kk, LDX);
#pragma unroll
                    for (int fb = 0; fb < N_FRAGS; ++fb)
                        wm::load_matrix_sync(fb_m[fb], sw + (wn_col + fb * 16) * LDW + kk, LDW);
#pragma unroll
                    for (int fa = 0; fa < M_FRAGS; ++fa)
#pragma unroll
                        for (int fb = 0; fb < N_FRAGS; ++fb)
                            wm::mma_sync(acc[t][fa][fb], fa_m[fa], fb_m[fb], acc[t][fa][fb]);
                }
            }
            __syncthreads();
        }
    } else {
        const int nx = WK / XK, per_k = nmt * nx, total = (K / WK) * per_k;
        uint4 xr[XQ];
        auto load_x = [&](int it) {
            const int kb = it / per_k, rem = it % per_k, t = rem / nx, xh = rem % nx;
            const int rows = min(BM, crow - t * BM);
#pragma unroll
            for (int q = 0; q < XQ; ++q) {
                const int i = tid + q * kThreads;
                const int r = i / (XK / 8), c = (i % (XK / 8)) * 8;
                xr[q] = load_x_vec(t, r, rows, kb * WK + xh * XK + c);
            }
        };
        load_x(0);
        int it = 0;
        for (int k0 = 0; k0 < K; k0 += WK) {
            const int ibs = k0 >> 8;
            if constexpr (WK == 128) {
                const int kh = (k0 >> 7) & 1;
                const int sub = lane & 15, rr = lane >> 4;
                const int ib = 4 * kh + (sub & 3), il = sub >> 2;
                const int col_off = 32 * (sub & 3) + 8 * il;
                for (int r = 2 * warp + rr; r < kBN; r += 16)
                    dq_sub_h2<TY>(wrow_ptr(r), ibs, ib, il, sw + r * LDW + col_off, sm_g16, sm_sgn, sm_iq1, sm_iq2s);
            } else {
                const int ib = lane & 7, il = lane >> 3;
                const int col_off = 32 * ib + 8 * il;
#pragma unroll 1
                for (int r = warp; r < kBN; r += 8)
                    dq_sub_h2<TY>(wrow_ptr(r), ibs, ib, il, sw + r * LDW + col_off, sm_g16, sm_sgn, sm_iq1, sm_iq2s);
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t >= nmt) break;
#pragma unroll 1
                for (int xh = 0; xh < WK / XK; ++xh, ++it) {
                    __syncthreads();
#pragma unroll
                    for (int q = 0; q < XQ; ++q) {
                        const int i = tid + q * kThreads;
                        const int r = i / (XK / 8), c = (i % (XK / 8)) * 8;
                        *reinterpret_cast<uint4*>(sx + r * LDX + c) = xr[q];
                    }
                    __syncthreads();
                    if (it + 1 < total) load_x(it + 1);
#pragma unroll
                    for (int kk = 0; kk < XK; kk += 16) {
                        wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa_m[M_FRAGS];
                        wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb_m[N_FRAGS];
#pragma unroll
                        for (int fa = 0; fa < M_FRAGS; ++fa)
                            wm::load_matrix_sync(fa_m[fa], sx + (wm_row + fa * 16) * LDX + kk, LDX);
#pragma unroll
                        for (int fb = 0; fb < N_FRAGS; ++fb)
                            wm::load_matrix_sync(fb_m[fb], sw + (wn_col + fb * 16) * LDW + xh * XK + kk, LDW);
#pragma unroll
                        for (int fa = 0; fa < M_FRAGS; ++fa)
#pragma unroll
                            for (int fb = 0; fb < N_FRAGS; ++fb)
                                wm::mma_sync(acc[t][fa][fb], fa_m[fa], fb_m[fb], acc[t][fa][fb]);
                    }
                }
            }
            __syncthreads();
        }
    }

    float* so = reinterpret_cast<float*>(sm_raw);
    constexpr int LDO = kBN + 4;
    const float lim = a.limit;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t >= nmt) break;
        const int rows = min(BM, crow - t * BM);
#pragma unroll
        for (int fa = 0; fa < M_FRAGS; ++fa)
#pragma unroll
            for (int fb = 0; fb < N_FRAGS; ++fb)
                wm::store_matrix_sync(so + (wm_row + fa * 16) * LDO + wn_col + fb * 16,
                                      acc[t][fa][fb], LDO, wm::mem_row_major);
        __syncthreads();
        if constexpr (GU) {
            for (int i = tid; i < rows * 16; i += kThreads) {
                const int r = i >> 4, c = (i & 15) * 4;
                const float4 gv = *reinterpret_cast<const float4*>(so + r * LDO + c);
                const float4 uv = *reinterpret_cast<const float4*>(so + r * LDO + 64 + c);
                const __half2 h01 = __floats2half2_rn(swiglu_fast(gv.x, uv.x, lim), swiglu_fast(gv.y, uv.y, lim));
                const __half2 h23 = __floats2half2_rn(swiglu_fast(gv.z, uv.z, lim), swiglu_fast(gv.w, uv.w, lim));
                *reinterpret_cast<uint2*>(a.h + (size_t) (c0 + t * BM + r) * a.ldo + n0 + c) =
                    make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
        } else {
            for (int i = tid; i < rows * (kBN / 4); i += kThreads) {
                const int r = i / (kBN / 4), c = (i % (kBN / 4)) * 4;
                *reinterpret_cast<float4*>(a.y + (size_t) (c0 + t * BM + r) * a.ldo + n0 + c) =
                    *reinterpret_cast<const float4*>(so + r * LDO + c);
            }
        }
        __syncthreads();
    }
#else
    (void) a; (void) tiles; (void) ch_per_e;
#endif
}

// Split-warp register-direct mma.sync.aligned.m8n8k4 IQ1_S prefill kernel for low-row buckets (BM=16 GU+DN, BM=32 DN):
//   - Zero sw weight SMEM buffer (decodes 16 weights straight into mma.m8n8k4 registers via 4x bank-dup 4 KiB LUT)
//   - Double-buffered As[2][BM][72] SMEM shared across 8 warps (64 weight rows) -> 1-read activations, 0 spills, OCC=3..4!
struct SwAcc8 {
    float v0, v1, v2, v3, v4, v5, v6, v7;
    __device__ __forceinline__ void zero() { v0 = v1 = v2 = v3 = v4 = v5 = v6 = v7 = 0.0f; }
    __device__ __forceinline__ void mma(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                     : "+f"(v0), "+f"(v1), "+f"(v2), "+f"(v3), "+f"(v4), "+f"(v5), "+f"(v6), "+f"(v7)
                     : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
        (void) a0; (void) a1; (void) b0; (void) b1;
#endif
    }
};
__device__ __forceinline__ float sw_sum_qp(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    return v + __shfl_xor_sync(0xffffffffu, v, 8);
}
__device__ __forceinline__ void sw_reduce_qp(SwAcc8& a) {
    a.v0 = sw_sum_qp(a.v0); a.v1 = sw_sum_qp(a.v1); a.v2 = sw_sum_qp(a.v2); a.v3 = sw_sum_qp(a.v3);
    a.v4 = sw_sum_qp(a.v4); a.v5 = sw_sum_qp(a.v5); a.v6 = sw_sum_qp(a.v6); a.v7 = sw_sum_qp(a.v7);
}
__host__ __device__ constexpr size_t sw_smem_bytes(int tg, int lut_dup = 4) {
    const int bm = tg * 8;
    const size_t t = (size_t) lut_dup * 4096u + (size_t) (2 * bm * 72) * sizeof(__half) + (size_t) bm * sizeof(int) + 64u;
    const size_t o = (size_t) bm * 68u * sizeof(float);
    return t > o ? t : o;
}

template <bool GU, int TG, int LUT_DUP, int OCC>
__global__ void __launch_bounds__(kThreads, OCC)
iq1s_splitwarp_mma884_kernel(const SetArgs a, const int2* __restrict__ tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    constexpr int BM = TG * 8;
    constexpr int BK = 64;
    constexpr int LDX = BK + 8;
    constexpr int BN_OUT = GU ? 32 : 64;
    constexpr size_t kLutBytes = (size_t) LUT_DUP * 4096u;

    int e, row_off;
    if (tiles != nullptr) {
        const int2 tl = tiles[blockIdx.y];
        e = tl.x;
        row_off = tl.y;
    } else {
        e = (int) blockIdx.y;
        row_off = 0;
    }
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int tot_r = hi - lo;
    if (tot_r <= a.skip_le || (a.skip_ge > 0 && tot_r >= a.skip_ge)) return;
    const int c0 = lo + row_off;
    if (c0 >= hi) return;
    const int nr = min(BM, hi - c0);

    extern __shared__ __align__(16) unsigned char sm_raw[];
    uint16_t* sm_lut = reinterpret_cast<uint16_t*>(sm_raw);
    __half* sx_buf = reinterpret_cast<__half*>(sm_raw + kLutBytes);
    int* s_idx = reinterpret_cast<int*>(sx_buf + 2 * BM * LDX);

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    {
        const uint4 v = reinterpret_cast<const uint4*>(g_iq1s_u16)[tid];
        uint4* dst = reinterpret_cast<uint4*>(sm_lut);
#pragma unroll
        for (int d = 0; d < LUT_DUP; ++d) dst[d * 256 + tid] = v;
    }
    if constexpr (GU) {
        if (tid < BM) s_idx[tid] = (tid < nr) ? a.idx[c0 + tid] : -1;
    }
    __syncthreads();

    const int K = GU ? a.n_embd : a.n_ff;
    const int nblk = K >> 8;
    const size_t rb = (size_t) nblk * 50;
    const uint8_t* we = a.wbase + (size_t) e * a.stride;
    const int n0 = (int) blockIdx.x * BN_OUT;
    const __half* X = reinterpret_cast<const __half*>(GU ? a.xf16 : a.xh);

    const int qp = (lane >> 2) & 3;
    const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int sb_off = qp >> 1;
    const int il0 = (qp & 1) * 2;
    const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1);
    const uint16_t* my_lut = sm_lut + (lane & (LUT_DUP - 1)) * 2048;

    const bool is_up = GU && (warp >= 4);
    const int w_local = GU ? (warp & 3) : warp;
    const int own_row = n0 + w_local * 8 + j;
    const uint8_t* wptr = we + a.tr[GU ? (is_up ? 1 : 0) : 2] + (size_t) own_row * rb;

    SwAcc8 acc[TG];
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) acc[tg].zero();

    constexpr int X_U4 = BM * (BK / 8);
    auto load_as = [&](int k0, int buf) {
        __half* dst = sx_buf + buf * BM * LDX;
#pragma unroll
        for (int i = tid; i < X_U4; i += kThreads) {
            const int r = i >> 3, c = (i & 7) << 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < nr) {
                const int sr = GU ? s_idx[r] : (c0 + r);
                v = *reinterpret_cast<const uint4*>(X + (size_t) sr * a.ldx + k0 + c);
            }
            *reinterpret_cast<uint4*>(dst + r * LDX + c) = v;
        }
    };

    const int nsteps = K / BK;
    load_as(0, 0);
    __syncthreads();

    for (int st = 0; st < nsteps; ++st) {
        const int cur = st & 1, nxt = cur ^ 1;
        const int blk = st >> 2;
        const int ib = (st & 3) * 2 + sb_off;
        const __half* sx = sx_buf + cur * BM * LDX;

        if (st + 1 < nsteps) load_as((st + 1) * BK, nxt);

        const uint8_t* b = wptr + (size_t) blk * 50;
        const uint16_t qh = ld_cs_u16(b + 34 + 2 * ib);
        const uint16_t qs2 = ld_cs_u16(b + 2 + 4 * ib + il0);
        const float d = h2f_cs(b) * (float) (2 * (int) ((qh >> 12) & 7u) + 1);
        const __half2 dh2 = __float2half2_rn(d);
        const bool neg = (qh & 0x8000u) != 0;
        const uint32_t idx0 = (uint32_t) (qs2 & 0xffu) | (((uint32_t) (qh >> (3 * il0)) & 7u) << 8);
        const uint32_t idx1 = (uint32_t) (qs2 >> 8) | (((uint32_t) (qh >> (3 * (il0 + 1))) & 7u) << 8);
        const uint4 w0 = iq1_u16_to_u4(my_lut[idx0], neg, dh2);
        const uint4 w1 = iq1_u16_to_u4(my_lut[idx1], neg, dh2);

#pragma unroll
        for (int tg = 0; tg < TG; ++tg) {
            const uint4* xp = reinterpret_cast<const uint4*>(sx + (tg * 8 + j) * LDX) + 2 * qp;
            const uint4 xa = xp[0], xb = xp[1];
            acc[tg].mma(w0.x, w0.y, xa.x, xa.y);
            acc[tg].mma(w0.z, w0.w, xa.z, xa.w);
            acc[tg].mma(w1.x, w1.y, xb.x, xb.y);
            acc[tg].mma(w1.z, w1.w, xb.z, xb.w);
        }
        __syncthreads();
    }

    float* so = reinterpret_cast<float*>(sm_raw);
    constexpr int LDO = 68;
    const int col = (GU ? ((is_up ? 32 : 0) + w_local * 8) : (w_local * 8)) + c_row;
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) {
        sw_reduce_qp(acc[tg]);
        if (qp == 0) {
            const int ct = tg * 8 + 2 * ((lane >> 1) & 1);
            so[(ct + 0) * LDO + col]     = acc[tg].v0;
            so[(ct + 1) * LDO + col]     = acc[tg].v1;
            so[(ct + 0) * LDO + col + 2] = acc[tg].v2;
            so[(ct + 1) * LDO + col + 2] = acc[tg].v3;
            so[(ct + 4) * LDO + col]     = acc[tg].v4;
            so[(ct + 5) * LDO + col]     = acc[tg].v5;
            so[(ct + 4) * LDO + col + 2] = acc[tg].v6;
            so[(ct + 5) * LDO + col + 2] = acc[tg].v7;
        }
    }
    __syncthreads();
    const float lim = a.limit;
    if constexpr (GU) {
        for (int i = tid; i < nr * 8; i += kThreads) {
            const int r = i >> 3, c = (i & 7) * 4;
            const float4 gv = *reinterpret_cast<const float4*>(so + r * LDO + c);
            const float4 uv = *reinterpret_cast<const float4*>(so + r * LDO + 32 + c);
            const __half2 h01 = __floats2half2_rn(swiglu_fast(gv.x, uv.x, lim), swiglu_fast(gv.y, uv.y, lim));
            const __half2 h23 = __floats2half2_rn(swiglu_fast(gv.z, uv.z, lim), swiglu_fast(gv.w, uv.w, lim));
            *reinterpret_cast<uint2*>(a.h + (size_t) (c0 + r) * a.ldo + n0 + c) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
    } else {
        for (int i = tid; i < nr * 16; i += kThreads) {
            const int r = i >> 4, c = (i & 15) * 4;
            *reinterpret_cast<float4*>(a.y + (size_t) (c0 + r) * a.ldo + n0 + c) =
                *reinterpret_cast<const float4*>(so + r * LDO + c);
        }
    }
#else
    (void) a; (void) tiles;
#endif
}

static int mode() {
    static const int m = [] {
        const char* e = std::getenv("DS4_V100_MOE");
        if (e != nullptr && *e) return std::atoi(e);
        return (iq_arch_tune().sm == 70) ? 2 : 0;
    }();
    return m;
}
static bool enabled() { return mode() > 0; }
static bool splitwarp_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_IQ1S_SW");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();
    return on;
}

struct DevState {
    std::mutex mu;
    std::atomic<int> state{0};   // 0 unknown, 1 unsupported, 2 ready
    int2* d_ring = nullptr;
    std::atomic<unsigned> slot{0};
};
static DevState g_dev[64];

template <int TY, bool GU>
static bool cfg_one() {
    auto cfg = [](auto k, int bytes) -> bool {
        if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess)
            return false;
        cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        return true;
    };
    constexpr bool kWk128Bm64 = (TY == kIQ1_S || TY == kIQ1_M);
    const bool ok_base =
        cfg(set_v100_kernel<TY, GU, 16, 128, 128, 1, 2>, (int) smem_bytes_t<TY>(16, 128, 128)) &&
        cfg(set_v100_kernel<TY, GU, 32, 128, 64, 1, 2>, (int) smem_bytes_t<TY>(32, 128, 64)) &&
        cfg(set_v100_kernel<TY, GU, 64, kWk128Bm64 ? 128 : 64, 64, 1, 2>,
            (int) smem_bytes_t<TY>(64, kWk128Bm64 ? 128 : 64, 64)) &&
        cfg(set_v100_kernel<TY, GU, 64, 256, 128, 4, 1>, (int) smem_bytes_t<TY>(64, 256, 128));
    if (!ok_base) return false;
    if constexpr (TY == kIQ1_S) {
        if (!cfg(iq1s_splitwarp_mma884_kernel<GU, 2, 4, 4>, (int) sw_smem_bytes(2, 4))) return false;
        if constexpr (!GU) {
            if (!cfg(iq1s_splitwarp_mma884_kernel<false, 4, 4, 3>, (int) sw_smem_bytes(4, 4))) return false;
        }
    }
    return true;
}

static void cfg_bsoa_all();

static bool dev_ready(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= 64) return false;
    DevState& ds = g_dev[dev];
    const int cur = ds.state.load(std::memory_order_acquire);
    if (cur != 0) return cur == 2;
    std::lock_guard<std::mutex> lk(ds.mu);
    const int cur2 = ds.state.load(std::memory_order_relaxed);
    if (cur2 != 0) return cur2 == 2;
    cudaDeviceProp p{};
    bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.major == 7 && p.minor == 0 &&
              cfg_one<kIQ1_S, true>() && cfg_one<kIQ1_S, false>() &&
              cfg_one<kIQ1_M, true>() && cfg_one<kIQ1_M, false>() &&
              cfg_one<kIQ2_XXS, true>() && cfg_one<kIQ2_XXS, false>() &&
              cfg_one<kIQ2_S, true>() && cfg_one<kIQ2_S, false>();
    if (ok) {
        cfg_bsoa_all();
        init_luts_kernel<<<1, 256, 0, s>>>();
        ok = cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess;
        if (ok) {
            if (cudaMalloc(&ds.d_ring, (size_t) kRingSlots * kMaxTiles * sizeof(int2)) != cudaSuccess) {
                ds.d_ring = nullptr;
                ok = false;
            }
        }
    }
    cudaGetLastError();
    ds.state.store(ok ? 2 : 1, std::memory_order_release);
    if (ok && mode() > 0) {
        static std::once_flag log_once;
        std::call_once(log_once, [] {
            if (mode() == 1)
                std::fprintf(stderr, "ds4: Volta sm_70 FP16-LUT grouped MoE prefill active (IQ1_S/IQ1_M down, DS4_V100_MOE=1)\n");
            else
                std::fprintf(stderr, "ds4: Volta sm_70 grouped MoE prefill active (4KiB-LUT + split-warp mma884 + VRAM tiles, DS4_V100_MOE=%d)\n", mode());
        });
    }
    return ok;
}

template <int TY, bool GU>
static bool dispatch_t(const SetArgs& a, cudaStream_t s, int dev, const int* h_bounds) {
    constexpr bool kWk128Bm64 = (TY == kIQ1_S || TY == kIQ1_M);
    constexpr int kBm64Wk = kWk128Bm64 ? 128 : 64;
    const int n_out = GU ? a.n_ff : a.n_embd;
    const int gx = n_out / (GU ? 64 : kBN);
    const int gx_sw = n_out / (GU ? 32 : 64);
    const bool use_sw = (TY == kIQ1_S) && splitwarp_enabled();

    if (h_bounds != nullptr) {
        int n16 = 0, n32 = 0, n64 = 0, n256 = 0;
        for (int e = 0; e < a.n_exp; ++e) {
            const int r = h_bounds[e + 1] - h_bounds[e];
            if (r <= a.skip_le || (a.skip_ge > 0 && r >= a.skip_ge)) continue;
            if (r <= 16) ++n16;
            else if (r <= 32) ++n32;
            else if (r <= 128) n64 += (r + 63) >> 6;
            else n256 += (r + 255) >> 8;
        }
        const int total = n16 + n32 + n64 + n256;
        if (total == 0) return true;
        if (total <= kMaxTiles) {
            DevState& ds = g_dev[dev];
            const unsigned sl = ds.slot.fetch_add(1u, std::memory_order_relaxed) % (unsigned) kRingSlots;
            int2* dt = ds.d_ring + (size_t) sl * kMaxTiles;
            strata_ds4_launch(build_v100_tiles_kernel, dim3(1u), 32u, 0, s,
                              a.bounds, a.n_exp, a.skip_le, a.skip_ge, dt,
                              0, n16, n16 + n32, n16 + n32 + n64);
            if (n16 > 0) {
                if constexpr (TY == kIQ1_S) {
                    if (use_sw)
                        strata_ds4_launch(iq1s_splitwarp_mma884_kernel<GU, 2, 4, 4>, dim3((unsigned) gx_sw, (unsigned) n16),
                                          kThreads, sw_smem_bytes(2, 4), s, a, dt);
                    else
                        strata_ds4_launch(set_v100_kernel<TY, GU, 16, 128, 128, 1, 2>, dim3((unsigned) gx, (unsigned) n16),
                                          kThreads, smem_bytes_t<TY>(16, 128, 128), s, a, dt, 1);
                } else {
                    strata_ds4_launch(set_v100_kernel<TY, GU, 16, 128, 128, 1, 2>, dim3((unsigned) gx, (unsigned) n16),
                                      kThreads, smem_bytes_t<TY>(16, 128, 128), s, a, dt, 1);
                }
            }
            if (n32 > 0) {
                if constexpr (TY == kIQ1_S && !GU) {
                    if (use_sw)
                        strata_ds4_launch(iq1s_splitwarp_mma884_kernel<false, 4, 4, 3>, dim3((unsigned) gx_sw, (unsigned) n32),
                                          kThreads, sw_smem_bytes(4, 4), s, a, dt + n16);
                    else
                        strata_ds4_launch(set_v100_kernel<TY, GU, 32, 128, 64, 1, 2>, dim3((unsigned) gx, (unsigned) n32),
                                          kThreads, smem_bytes_t<TY>(32, 128, 64), s, a, dt + n16, 1);
                } else {
                    strata_ds4_launch(set_v100_kernel<TY, GU, 32, 128, 64, 1, 2>, dim3((unsigned) gx, (unsigned) n32),
                                      kThreads, smem_bytes_t<TY>(32, 128, 64), s, a, dt + n16, 1);
                }
            }
            if (n64 > 0)
                strata_ds4_launch(set_v100_kernel<TY, GU, 64, kBm64Wk, 64, 1, 2>, dim3((unsigned) gx, (unsigned) n64),
                                  kThreads, smem_bytes_t<TY>(64, kBm64Wk, 64), s, a, dt + n16 + n32, 1);
            if (n256 > 0)
                strata_ds4_launch(set_v100_kernel<TY, GU, 64, 256, 128, 4, 1>, dim3((unsigned) gx, (unsigned) n256),
                                  kThreads, smem_bytes_t<TY>(64, 256, 128), s, a, dt + n16 + n32 + n64, 1);
            return true;
        }
    }
    if (a.max_rows <= 16) {
        if constexpr (TY == kIQ1_S) {
            if (use_sw) {
                strata_ds4_launch(iq1s_splitwarp_mma884_kernel<GU, 2, 4, 4>, dim3((unsigned) gx_sw, (unsigned) a.n_exp),
                                  kThreads, sw_smem_bytes(2, 4), s, a, (const int2*) nullptr);
                return true;
            }
        }
        strata_ds4_launch(set_v100_kernel<TY, GU, 16, 128, 128, 1, 2>, dim3((unsigned) gx, (unsigned) a.n_exp), kThreads,
                          smem_bytes_t<TY>(16, 128, 128), s, a, (const int2*) nullptr, 1);
    } else if (a.max_rows <= 32) {
        if constexpr (TY == kIQ1_S && !GU) {
            if (use_sw) {
                strata_ds4_launch(iq1s_splitwarp_mma884_kernel<false, 4, 4, 3>, dim3((unsigned) gx_sw, (unsigned) a.n_exp),
                                  kThreads, sw_smem_bytes(4, 4), s, a, (const int2*) nullptr);
                return true;
            }
        }
        strata_ds4_launch(set_v100_kernel<TY, GU, 32, 128, 64, 1, 2>, dim3((unsigned) gx, (unsigned) a.n_exp), kThreads,
                          smem_bytes_t<TY>(32, 128, 64), s, a, (const int2*) nullptr, 1);
    } else if (a.max_rows <= 128) {
        const int ch = (a.max_rows + 63) / 64;
        strata_ds4_launch(set_v100_kernel<TY, GU, 64, kBm64Wk, 64, 1, 2>, dim3((unsigned) gx, (unsigned) (a.n_exp * ch)),
                          kThreads, smem_bytes_t<TY>(64, kBm64Wk, 64), s, a, (const int2*) nullptr, ch);
    } else {
        const int ch = (a.max_rows + 255) / 256;
        strata_ds4_launch(set_v100_kernel<TY, GU, 64, 256, 128, 4, 1>, dim3((unsigned) gx, (unsigned) (a.n_exp * ch)), kThreads,
                          smem_bytes_t<TY>(64, 256, 128), s, a, (const int2*) nullptr, ch);
    }
    return true;
}

template <bool GU>
static bool can_handle(const SetArgs& a) {
    const int vm = mode();
    if (vm <= 0) return false;
    if constexpr (GU) {
        if (vm < 2) return false;
    }
    const int ty = GU ? a.tg : a.td;
    if (vm == 1) {
        if (ty != kIQ1_S && ty != kIQ1_M) return false;
    } else {
        if (ty != kIQ1_S && ty != kIQ1_M && ty != kIQ2_XXS && ty != kIQ2_S) return false;
    }
    const uint16_t* xptr = GU ? a.xf16 : a.xh;
    if (xptr == nullptr || ((uintptr_t) xptr & 15u) != 0 || (a.ldx & 7) != 0) return false;
    if constexpr (GU) {
        if (a.h == nullptr || ((uintptr_t) a.h & 7u) != 0 || (a.ldo & 3) != 0) return false;
        if (a.n_ff % 64 != 0 || a.n_embd % 256 != 0) return false;
    } else {
        if (a.y == nullptr || ((uintptr_t) a.y & 15u) != 0 || (a.ldo & 3) != 0) return false;
        if (a.n_embd % kBN != 0 || a.n_ff % 256 != 0) return false;
    }
    return a.n_exp > 0 && a.max_rows > 0;
}

template <bool GU>
static bool try_launch(const SetArgs& a, cudaStream_t s, const int* h_bounds) {
    if (!can_handle<GU>(a)) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !dev_ready(dev, s)) return false;
    const int ty = GU ? a.tg : a.td;
    switch (ty) {
        case kIQ1_S:   return dispatch_t<kIQ1_S, GU>(a, s, dev, h_bounds);
        case kIQ1_M:   return dispatch_t<kIQ1_M, GU>(a, s, dev, h_bounds);
        case kIQ2_XXS: return dispatch_t<kIQ2_XXS, GU>(a, s, dev, h_bounds);
        case kIQ2_S:   return dispatch_t<kIQ2_S, GU>(a, s, dev, h_bounds);
        default: return false;
    }
}


// ---------------------------------------------------------------- Wave S15B: 0-VRAM Block-Major [nb][N] SoA Kernels
// Register-Direct HMMA.884 (0 B sw SMEM, 100% coalesced LDG.E.EF.128, 0 spills, 0-ULP parity):
//   - IQ1_S:   0x5800 fused-delta + FLUTE4 (16 KiB) + 2x sx -> BM=16/32/64 prefill + BM=8 skinny decode
//   - IQ2_XXS: FLUTE8 2 KiB x 8 uint64 (16 KiB) + 0x6400 PRMT+HSUB2 + hardware POPC sign -> BM=16/32/64 + BM=8 decode
__device__ __forceinline__ uint4 bsoa_ld_cs_v4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}
__device__ __forceinline__ uint4 bsoa_ld_v4(const void* p, bool cache_w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (cache_w) return __ldg(reinterpret_cast<const uint4*>(p));
    return bsoa_ld_cs_v4(p);
#else
    (void) cache_w;
    return *reinterpret_cast<const uint4*>(p);
#endif
}
__device__ __forceinline__ uint16_t bsoa_ld_u16(const uint16_t* p, bool cache_w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (cache_w) return __ldg(p);
    return ld_cs_u16(reinterpret_cast<const uint8_t*>(p));
#else
    (void) cache_w;
    return *p;
#endif
}
__device__ __forceinline__ uint2 bsoa_ld_u2(const uint2* p, bool cache_w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (cache_w) return __ldg(p);
    return ld_cs_u2(p);
#else
    (void) cache_w;
    return *p;
#endif
}
__device__ __forceinline__ float bsoa_iq1m_d(uint2 sw) {
    const uint32_t d16_lo = ((sw.x >> 12) & 0x000fu) | ((sw.x >> 24) & 0x00f0u);
    const uint32_t d16_hi = ((sw.y >> 4)  & 0x0f00u) | ((sw.y >> 16) & 0xf000u);
    return __half2float(__ushort_as_half((uint16_t) (d16_lo | d16_hi)));
}
__device__ __forceinline__ void bsoa_st_cs_f2(void* p, float2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v2.f32 [%0], {%1,%2};" :: "l"(p), "f"(v.x), "f"(v.y));
#else
    *reinterpret_cast<float2*>(p) = v;
#endif
}

__device__ __forceinline__ bool bsoa_group_of(const Args& a, int grp, const uint8_t*& blob, int& m0, int& m1) {
    if (a.grp_ptr == nullptr) {
        const unsigned long long p = a.plan_ptr[grp];
        if (p == 0ull) return false;
        blob = reinterpret_cast<const uint8_t*>(p);
        m0 = grp;
        m1 = grp + 1;
        return true;
    }
    if (grp >= *a.n_groups) return false;
    blob = reinterpret_cast<const uint8_t*>(a.grp_ptr[grp]);
    m0 = a.grp_start[grp];
    m1 = a.grp_start[grp + 1];
    return true;
}

__device__ __forceinline__ uint32_t bsoa_lop3_78(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0x78;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return a ^ (b & c);
#endif
}

__device__ __forceinline__ void bsoa_mma_m8n8k4(float d[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ uint32_t bsoa_u4_word(const uint4& v, int i) {
    return (i == 0) ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

__device__ __forceinline__ uint4 bsoa_unpack_iq2_0x6400(uint2 g64) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t c64 = 0x64006400u;
    const __half2 h64 = *reinterpret_cast<const __half2*>(&c64);
    const uint32_t u0 = __byte_perm(g64.x, c64, 0x5150u);
    const uint32_t u1 = __byte_perm(g64.x, c64, 0x5352u);
    const uint32_t u2 = __byte_perm(g64.y, c64, 0x5150u);
    const uint32_t u3 = __byte_perm(g64.y, c64, 0x5352u);
    const __half2 h0 = __hsub2(*reinterpret_cast<const __half2*>(&u0), h64);
    const __half2 h1 = __hsub2(*reinterpret_cast<const __half2*>(&u1), h64);
    const __half2 h2 = __hsub2(*reinterpret_cast<const __half2*>(&u2), h64);
    const __half2 h3 = __hsub2(*reinterpret_cast<const __half2*>(&u3), h64);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
#else
    (void) g64;
    return make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ uint4 bsoa_apply_iq2_s8_scale(uint4 g, uint32_t s8, __half2 dh2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t m0 = (s8 & 3u) * 0x40008000u;
    const uint32_t m1 = ((s8 >> 2) & 3u) * 0x40008000u;
    const uint32_t m2 = ((s8 >> 4) & 3u) * 0x40008000u;
    const uint32_t m3 = ((s8 >> 6) & 3u) * 0x40008000u;
    const uint32_t x0 = bsoa_lop3_78(g.x, m0, 0x80008000u);
    const uint32_t x1 = bsoa_lop3_78(g.y, m1, 0x80008000u);
    const uint32_t x2 = bsoa_lop3_78(g.z, m2, 0x80008000u);
    const uint32_t x3 = bsoa_lop3_78(g.w, m3, 0x80008000u);
    const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&x0), dh2);
    const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&x1), dh2);
    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&x2), dh2);
    const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&x3), dh2);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
#else
    (void) g; (void) s8; (void) dh2;
    return make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ uint4 bsoa_apply_iq2_popc_scale(uint4 g, uint32_t idx7, __half2 dh2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t s8 = idx7 | ((__popc(idx7) & 1u) << 7);
    return bsoa_apply_iq2_s8_scale(g, s8, dh2);
#else
    (void) g; (void) idx7; (void) dh2;
    return make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ uint4 bsoa_f32x8_to_h2x4(const float* p) {
    const float4 v0 = *reinterpret_cast<const float4*>(p);
    const float4 v1 = *reinterpret_cast<const float4*>(p + 4);
    const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
    const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
    const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
    const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

__device__ __forceinline__ float bsoa_swiglu_f(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = fminf(g, lim);
        u = fminf(fmaxf(u, -lim), lim);
    }
    return __fdividef(g, 1.0f + __expf(-g)) * u;
}

__device__ __forceinline__ int bsoa_dp4a_u32_s32(uint32_t a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    (void) a; (void) b;
    return c;
#endif
}

struct FastDiv {
    uint32_t mul;
    uint32_t sh1;
    uint32_t sh2;
    int d;
};

static inline FastDiv make_fast_div(int d) {
    FastDiv f{};
    f.d = d;
    if (d <= 1) {
        f.mul = 0u; f.sh1 = 0u; f.sh2 = 0u;
        return f;
    }
    uint32_t l = 0u;
    while ((1u << l) < (uint32_t) d) ++l;
    const uint64_t m = ((1ull << 32) * ((1ull << l) - (uint64_t) (uint32_t) d)) / (uint64_t) (uint32_t) d + 1ull;
    f.mul = (uint32_t) m;
    f.sh1 = 1u;
    f.sh2 = l - 1u;
    return f;
}

__device__ __forceinline__ int fast_div_u32(int n_in, const FastDiv& f) {
    const uint32_t n = (uint32_t) n_in;
    const uint32_t t = __umulhi(f.mul, n);
    return (int) ((t + ((n - t) >> f.sh1)) >> f.sh2);
}

// Pure-VRAM tile builder for Block-SoA prefill: 4-bucket routing (BM=64 OCC=3 for r>32 when o64>=0, else BM=32 OCC=4;
// remainder <=8 -> skinny_m8, 9..16 -> BM=16, 17..32 -> BM=32, 33..64 -> BM=64).
__global__ void build_v100_bsoa_tiles_kernel(const int* __restrict__ bounds, int n_exp, int skip_le, int skip_ge,
                                             int2* __restrict__ out, int o8, int o16, int o32, int o64, int bm64_min) {
    if (threadIdx.x != 0) return;
    for (int e = 0; e < n_exp; ++e) {
        const int r = bounds[e + 1] - bounds[e];
        if (r <= skip_le || (skip_ge > 0 && r >= skip_ge)) continue;
        int off = 0;
        if (o64 >= 0) {
            for (; off + 64 <= r; off += 64) out[o64++] = make_int2(e, off);
            const int rem = r - off;
            if (rem > 0) {
                if (rem <= 8) out[o8++] = make_int2(e, off);
                else if (rem <= 16) out[o16++] = make_int2(e, off);
                else if (rem <= 32) out[o32++] = make_int2(e, off);
                else if (rem <= bm64_min) {
                    out[o32++] = make_int2(e, off);
                    const int r2 = rem - 32;
                    if (r2 <= 8) out[o8++] = make_int2(e, off + 32);
                    else if (r2 <= 16) out[o16++] = make_int2(e, off + 32);
                    else out[o32++] = make_int2(e, off + 32);
                } else out[o64++] = make_int2(e, off);
            }
        } else {
            for (; off + 32 <= r; off += 32) out[o32++] = make_int2(e, off);
            const int rem = r - off;
            if (rem > 0) {
                if (rem <= 8) out[o8++] = make_int2(e, off);
                else if (rem <= 16) out[o16++] = make_int2(e, off);
                else out[o32++] = make_int2(e, off);
            }
        }
    }
}

// Register-Direct HMMA.884 Block-SoA Prefill Kernel (BM=16/32/64) for IQ1_S and IQ2_XXS.
// 4 warps/CTA (1 M-warp x 4 N-warps, M_TILES=BM/16): 1x weight load/LUT/unpack/SHFL amortized across all BM rows,
// 1x LDS.U.128 activation loads, register-pipelined sx prefetch, 2-pass 32-row GU epilogue for BM=64, 0 spills!
template <int TY, bool GU, int BM, int OCC>
__global__ void __launch_bounds__(128, OCC)
iq_bsoa_regdirect_kernel(const SetArgs a, const int2* __restrict__ tiles, int ch_per_e) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    constexpr int kT = 128;
    constexpr int kTileBN = 128;
    constexpr int kBK = 64;
    constexpr int LDX = kBK + 8;   // 72 halfs (16B aligned)
    constexpr int M_TILES = BM / 16;   // 1 (BM=16), 2 (BM=32), 4 (BM=64)
    constexpr bool DOUBLE_BUF = (BM <= 64);
    constexpr int EPI_M = (BM > 32) ? 32 : BM;
    constexpr int EPI_MT = EPI_M / 16;
    constexpr int EPI_PASSES = M_TILES / EPI_MT;
    constexpr bool kIsIq1 = (TY == kIQ1_S || TY == kIQ1_M);
    constexpr size_t LUT_BYTES = kIsIq1 ? 4096u : ((TY == kIQ2_XXS) ? 2048u : 8192u);
    constexpr size_t SX_BYTES = (size_t) (DOUBLE_BUF ? 2 : 1) * BM * LDX * sizeof(__half);
    constexpr size_t SMEM_MAIN = LUT_BYTES + SX_BYTES;
    constexpr size_t SMEM_OUT = GU ? ((size_t) EPI_M * (kTileBN + 4) * sizeof(float)) : 0u;
    constexpr size_t SMEM_TOT = SMEM_MAIN > SMEM_OUT ? SMEM_MAIN : SMEM_OUT;

    __shared__ __align__(16) unsigned char sm_raw[SMEM_TOT];
    uint16_t* sm_2b  = kIsIq1  ? reinterpret_cast<uint16_t*>(sm_raw) : nullptr;
    uint2*    sm_u64 = !kIsIq1 ? reinterpret_cast<uint2*>(sm_raw)    : nullptr;
    __half*   sx_all = reinterpret_cast<__half*>(sm_raw + LUT_BYTES);
    __shared__ int s_idx[GU ? BM : 1];

    int e, row_off;
    if (tiles != nullptr) {
        const int2 t = tiles[blockIdx.y];
        e = t.x;
        row_off = t.y;
    } else {
        e = (int) blockIdx.y / ch_per_e;
        row_off = ((int) blockIdx.y % ch_per_e) * BM;
    }
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int total_r = hi - lo;
    if (total_r <= a.skip_le || (a.skip_ge > 0 && total_r >= a.skip_ge)) return;
    const int c0 = lo + row_off;
    if (c0 >= hi) return;
    const int rows = min(BM, hi - c0);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wn = warp * 32;

    if constexpr (kIsIq1) {
        const uint4* src = reinterpret_cast<const uint4*>(g_iq1s_u16);
        for (int i = tid; i < 256; i += kT)
            reinterpret_cast<uint4*>(sm_2b)[i] = src[i];
    } else if constexpr (TY == kIQ2_XXS) {
        const uint4* src = reinterpret_cast<const uint4*>(g_iq2xxs_u64);
        for (int i = tid; i < 128; i += kT)
            reinterpret_cast<uint4*>(sm_u64)[i] = src[i];
    } else {
        const uint4* src = reinterpret_cast<const uint4*>(g_iq2s_u64);
        for (int i = tid; i < 512; i += kT)
            reinterpret_cast<uint4*>(sm_u64)[i] = src[i];
    }
    if constexpr (GU) {
        if (tid < BM) s_idx[tid] = (tid < rows) ? a.idx[c0 + tid] : -1;
    }
    __syncthreads();

    const int K = GU ? a.n_embd : a.n_ff;
    const int nb = K >> 8;
    const int N_mat = GU ? a.n_ff : a.n_embd;
    const int n0 = (int) blockIdx.x * (GU ? 64 : kTileBN);

    const int q_m = ((lane >> 2) & 1) * 8 + (lane & 3) + ((lane >> 4) * 4);
    const int q_n = ((lane >> 3) & 1) * 8 + (lane & 3) + ((lane >> 4) * 4);
    const int is_hi = (lane >> 2) & 1;
    const int r_loc = wn + is_hi * 16 + q_n;
    const int role = GU ? (r_loc < 64 ? 0 : 1) : 2;
    const int nr = min(n0 + (GU ? (r_loc & 63) : r_loc), N_mat - 1);

    const uint8_t* mat_base = a.wbase + (size_t) e * a.stride + a.tr[role];
    const size_t nblk_tot = (size_t) nb * (size_t) N_mat;
    const uint32_t row_step16 = (uint32_t) N_mat * 16u;
    const uint8_t*  p_qs = mat_base + (size_t) nr * 16u;
    const uint8_t*  p_qh = kIsIq1 ? (mat_base + nblk_tot * 32u + (size_t) nr * 16u)
                                  : ((TY == kIQ2_S) ? (mat_base + nblk_tot * 64u + (size_t) nr * 16u) : nullptr);
    const uint16_t* p_d  = (TY == kIQ1_M)
                               ? nullptr
                               : (reinterpret_cast<const uint16_t*>(
                                      mat_base + nblk_tot * (TY == kIQ1_S ? 48u : (TY == kIQ2_XXS ? 64u : 80u))) +
                                  (size_t) nr);
    const uint2*    p_sc = (TY == kIQ1_M) ? (reinterpret_cast<const uint2*>(mat_base + nblk_tot * 48u) + (size_t) nr) : nullptr;

    const uint16_t* my_2b  = sm_2b;
    const uint2*    my_u64 = sm_u64;

    float acc[M_TILES][2][8];
#pragma unroll
    for (int im = 0; im < M_TILES; ++im)
#pragma unroll
        for (int in = 0; in < 2; ++in)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[im][in][j] = 0.0f;

    constexpr int XQ = (BM * (kBK / 8)) / kT;
    auto issue_sx = [&](int k0, uint4 pf[XQ]) {
#pragma unroll
        for (int q = 0; q < XQ; ++q) {
            const int i = tid + q * kT;
            const int r = i >> 3;
            const int c8 = i & 7;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < rows) {
                if constexpr (GU) {
                    const int sr = s_idx[r];
                    if (a.xf16 != nullptr)
                        v = __ldg(reinterpret_cast<const uint4*>(a.xf16 + (size_t) sr * (size_t) a.ldx + k0 + c8 * 8));
                    else
                        v = bsoa_f32x8_to_h2x4(a.xf + (size_t) sr * (size_t) a.ldx + k0 + c8 * 8);
                } else {
                    const int sr = c0 + r;
                    v = __ldg(reinterpret_cast<const uint4*>(a.xh + (size_t) sr * (size_t) a.ldx + k0 + c8 * 8));
                }
            }
            pf[q] = v;
        }
    };
    auto commit_sx = [&](__half* sx_dst, const uint4 pf[XQ]) {
#pragma unroll
        for (int q = 0; q < XQ; ++q) {
            const int i = tid + q * kT;
            const int r = i >> 3;
            const int c8 = i & 7;
            *reinterpret_cast<uint4*>(sx_dst + r * LDX + c8 * 8) = pf[q];
        }
    };

    const bool has_m3 = (M_TILES == 4) && (rows > 48);
    int buf = 0;
    uint4 sx_pf[XQ];
    issue_sx(0, sx_pf);
    commit_sx(sx_all, sx_pf);
    __syncthreads();

    // Zero-SEL own/peer HMMA.884 scheduling: quadpairs in mma.m8n8k4 are independent, so acc[im][0] holds
    // own weights (n_tile = is_hi) and acc[im][1] holds partner weights (n_tile = 1 ^ is_hi), remapped once in epilogue.
    // Eliminates all 64 SEL/ch and overlaps SHFL.BFLY latency behind own-weight HMMA instructions (0-ULP exact).
    auto step_mma_w4 = [&](const uint4& w, const __half* sx_cur, int kk) {
        const uint4 a0 = *reinterpret_cast<const uint4*>(sx_cur + q_m * LDX + kk);
        const uint32_t px0 = __shfl_xor_sync(0xffffffffu, w.x, 4);
        const uint32_t py0 = __shfl_xor_sync(0xffffffffu, w.y, 4);
        const uint32_t px1 = __shfl_xor_sync(0xffffffffu, w.z, 4);
        const uint32_t py1 = __shfl_xor_sync(0xffffffffu, w.w, 4);
        bsoa_mma_m8n8k4(acc[0][0], a0.x, a0.y, w.x, w.y);
        bsoa_mma_m8n8k4(acc[0][0], a0.z, a0.w, w.z, w.w);
        bsoa_mma_m8n8k4(acc[0][1], a0.x, a0.y, px0, py0);
        bsoa_mma_m8n8k4(acc[0][1], a0.z, a0.w, px1, py1);
        if constexpr (M_TILES >= 2) {
            const uint4 a1 = *reinterpret_cast<const uint4*>(sx_cur + (16 + q_m) * LDX + kk);
            bsoa_mma_m8n8k4(acc[1][0], a1.x, a1.y, w.x, w.y);
            bsoa_mma_m8n8k4(acc[1][0], a1.z, a1.w, w.z, w.w);
            bsoa_mma_m8n8k4(acc[1][1], a1.x, a1.y, px0, py0);
            bsoa_mma_m8n8k4(acc[1][1], a1.z, a1.w, px1, py1);
        }
        if constexpr (M_TILES == 4) {
            const uint4 a2 = *reinterpret_cast<const uint4*>(sx_cur + (32 + q_m) * LDX + kk);
            bsoa_mma_m8n8k4(acc[2][0], a2.x, a2.y, w.x, w.y);
            bsoa_mma_m8n8k4(acc[2][0], a2.z, a2.w, w.z, w.w);
            bsoa_mma_m8n8k4(acc[2][1], a2.x, a2.y, px0, py0);
            bsoa_mma_m8n8k4(acc[2][1], a2.z, a2.w, px1, py1);
            if (has_m3) {
                const uint4 a3 = *reinterpret_cast<const uint4*>(sx_cur + (48 + q_m) * LDX + kk);
                bsoa_mma_m8n8k4(acc[3][0], a3.x, a3.y, w.x, w.y);
                bsoa_mma_m8n8k4(acc[3][0], a3.z, a3.w, w.z, w.w);
                bsoa_mma_m8n8k4(acc[3][1], a3.x, a3.y, px0, py0);
                bsoa_mma_m8n8k4(acc[3][1], a3.z, a3.w, px1, py1);
            }
        }
    };

    const bool cache_w = (total_r > BM);
    if (nb > 0) {
        if constexpr (TY == kIQ1_S) {
            constexpr bool EARLY_COMMIT = DOUBLE_BUF && (BM == 64) && (OCC >= 4);
            uint16_t d_u16 = bsoa_ld_u16(p_d, cache_w); p_d += N_mat;
            uint4 qs_cur = bsoa_ld_v4(p_qs, cache_w); p_qs += row_step16;
            uint4 qs1 = EARLY_COMMIT ? make_uint4(0u, 0u, 0u, 0u) : bsoa_ld_v4(p_qs, cache_w);
            if constexpr (!EARLY_COMMIT) p_qs += row_step16;
            uint4 qh4 = bsoa_ld_v4(p_qh, cache_w); p_qh += row_step16;
#pragma unroll 1
            for (int ibs = 0; ibs < nb; ++ibs) {
                const float d_f = __half2float(__ushort_as_half(d_u16));
                const bool has_nxt = (ibs + 1 < nb);
#pragma unroll 1
                for (int ch = 0; ch < 4; ++ch) {
                    const int k_base = ibs * 256 + ch * 64;
                    const int next_k = k_base + 64;
                    __half* sx_cur = DOUBLE_BUF ? (sx_all + buf * (BM * LDX)) : sx_all;
                    if (next_k < K) {
                        issue_sx(next_k, sx_pf);
                        if constexpr (EARLY_COMMIT) commit_sx(sx_all + (buf ^ 1) * (BM * LDX), sx_pf);
                    }
                    const uint32_t qh_pair = bsoa_u4_word(qh4, ch);
                    if constexpr (EARLY_COMMIT) {
                        if (ch == 2) { qs_cur = bsoa_ld_v4(p_qs, cache_w); p_qs += row_step16; }
                    }
                    const uint4 qs_half = EARLY_COMMIT ? qs_cur : ((ch < 2) ? qs_cur : qs1);
                    if constexpr (EARLY_COMMIT) {
                        if (ch == 3 && has_nxt) {
                            d_u16  = bsoa_ld_u16(p_d, cache_w); p_d += N_mat;
                            qs_cur = bsoa_ld_v4(p_qs, cache_w); p_qs += row_step16;
                            qh4    = bsoa_ld_v4(p_qh, cache_w); p_qh += row_step16;
                        }
                    } else {
                        // In-place 1-step weight lookahead into dead registers (0 extra regs)
                        if (ch == 2 && has_nxt) {
                            d_u16  = bsoa_ld_u16(p_d, cache_w); p_d += N_mat;
                            qs_cur = bsoa_ld_v4(p_qs, cache_w); p_qs += row_step16;
                        } else if (ch == 3 && has_nxt) {
                            qs1    = bsoa_ld_v4(p_qs, cache_w); p_qs += row_step16;
                            qh4    = bsoa_ld_v4(p_qh, cache_w); p_qh += row_step16;
                        }
                    }
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const uint32_t qh = (sub == 0) ? (qh_pair & 0xFFFFu) : (qh_pair >> 16);
                        const uint32_t qs_w = bsoa_u4_word(qs_half, (ch & 1) * 2 + sub);
                        const float d_sub = d_f * (float) (2 * (int) ((qh >> 12) & 7u) + 1);
                        const bool neg = (qh & 0x8000u) != 0;
                        const __half2 dh2 = __float2half2_rn(d_sub);
                        uint16_t code_cur = my_2b[(qs_w & 0xFFu) | ((qh & 7u) << 8)];
#pragma unroll
                        for (int il = 0; il < 4; ++il) {
                            const uint4 w = iq1_u16_to_u4(code_cur, neg, dh2);
                            if (il + 1 < 4) {
                                const uint32_t idx_n = ((qs_w >> (8 * (il + 1))) & 0xFFu) | (((qh >> (3 * (il + 1))) & 7u) << 8);
                                code_cur = my_2b[idx_n];
                            }
                            step_mma_w4(w, sx_cur, sub * 32 + il * 8);
                        }
                    }
                    if (next_k < K) {
                        if constexpr (DOUBLE_BUF) {
                            buf ^= 1;
                            if constexpr (!EARLY_COMMIT) commit_sx(sx_all + buf * (BM * LDX), sx_pf);
                            __syncthreads();
                        } else {
                            __syncthreads();
                            commit_sx(sx_all, sx_pf);
                            __syncthreads();
                        }
                    }
                }
            }
        } else if constexpr (TY == kIQ1_M) {   // kIQ1_M: single-copy 4 KiB u16 LUT + 1x u2 sc/d + 1-step weight lookahead
            constexpr bool EARLY_COMMIT = DOUBLE_BUF && (BM == 64) && (OCC >= 4);
            uint2 sw  = bsoa_ld_u2(p_sc, cache_w); p_sc += N_mat;
            uint4 qs_cur = bsoa_ld_v4(p_qs, cache_w); p_qs += row_step16;
            uint4 qs1 = EARLY_COMMIT ? make_uint4(0u, 0u, 0u, 0u) : bsoa_ld_v4(p_qs, cache_w);
            if constexpr (!EARLY_COMMIT) p_qs += row_step16;
            uint4 qh4 = bsoa_ld_v4(p_qh, cache_w); p_qh += row_step16;
#pragma unroll 1
            for (int ibs = 0; ibs < nb; ++ibs) {
                const float d_f = bsoa_iq1m_d(sw);
                const bool has_nxt = (ibs + 1 < nb);
#pragma unroll 1
                for (int ch = 0; ch < 4; ++ch) {
                    const int k_base = ibs * 256 + ch * 64;
                    const int next_k = k_base + 64;
                    __half* sx_cur = DOUBLE_BUF ? (sx_all + buf * (BM * LDX)) : sx_all;
                    if (next_k < K) {
                        issue_sx(next_k, sx_pf);
                        if constexpr (EARLY_COMMIT) commit_sx(sx_all + (buf ^ 1) * (BM * LDX), sx_pf);
                    }
                    const uint32_t qh_pair = bsoa_u4_word(qh4, ch);
                    if constexpr (EARLY_COMMIT) {
                        if (ch == 2) { qs_cur = bsoa_ld_v4(p_qs, cache_w); p_qs += row_step16; }
                    }
                    const uint4 qs_half = EARLY_COMMIT ? qs_cur : ((ch < 2) ? qs_cur : qs1);
                    const uint32_t sc_w = (ch < 2) ? sw.x : sw.y;
                    const uint32_t sc_ch = (ch & 1) ? (sc_w >> 16) : sc_w;
                    if constexpr (EARLY_COMMIT) {
                        if (ch == 3 && has_nxt) {
                            sw     = bsoa_ld_u2(p_sc, cache_w); p_sc += N_mat;
                            qs_cur = bsoa_ld_v4(p_qs, cache_w); p_qs += row_step16;
                            qh4    = bsoa_ld_v4(p_qh, cache_w); p_qh += row_step16;
                        }
                    } else {
                        if (ch == 2 && has_nxt) {
                            qs_cur = bsoa_ld_v4(p_qs, cache_w); p_qs += row_step16;
                        } else if (ch == 3 && has_nxt) {
                            sw  = bsoa_ld_u2(p_sc, cache_w); p_sc += N_mat;
                            qs1 = bsoa_ld_v4(p_qs, cache_w); p_qs += row_step16;
                            qh4 = bsoa_ld_v4(p_qh, cache_w); p_qh += row_step16;
                        }
                    }
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const uint32_t qh = (sub == 0) ? (qh_pair & 0xFFFFu) : (qh_pair >> 16);
                        const uint32_t qs_w = bsoa_u4_word(qs_half, (ch & 1) * 2 + sub);
                        const uint32_t sc_sub = sc_ch >> (6 * sub);
                        const __half2 dh2_lo = __float2half2_rn(d_f * (float) (2 * (int) (sc_sub & 7u) + 1));
                        const __half2 dh2_hi = __float2half2_rn(d_f * (float) (2 * (int) ((sc_sub >> 3) & 7u) + 1));
                        uint16_t code_cur = my_2b[(qs_w & 0xFFu) | ((qh & 7u) << 8)];
#pragma unroll
                        for (int il = 0; il < 4; ++il) {
                            const bool neg = ((qh >> (4 * il + 3)) & 1u) != 0;
                            const __half2 dh2 = (il < 2) ? dh2_lo : dh2_hi;
                            const uint4 w = iq1_u16_to_u4(code_cur, neg, dh2);
                            if (il + 1 < 4) {
                                const uint32_t idx_n = ((qs_w >> (8 * (il + 1))) & 0xFFu) | (((qh >> (4 * (il + 1))) & 7u) << 8);
                                code_cur = my_2b[idx_n];
                            }
                            step_mma_w4(w, sx_cur, sub * 32 + il * 8);
                        }
                    }
                    if (next_k < K) {
                        if constexpr (DOUBLE_BUF) {
                            buf ^= 1;
                            if constexpr (!EARLY_COMMIT) commit_sx(sx_all + buf * (BM * LDX), sx_pf);
                            __syncthreads();
                        } else {
                            __syncthreads();
                            commit_sx(sx_all, sx_pf);
                            __syncthreads();
                        }
                    }
                }
            }
        } else if constexpr (TY == kIQ2_XXS) {   // kIQ2_XXS: single-copy 2 KiB uint64 LUT + 0x6400 PRMT+HSUB2 + 1-step q16/d lookahead
            uint16_t d_u16 = bsoa_ld_u16(p_d, cache_w); p_d += N_mat;
            uint4 q16 = bsoa_ld_v4(p_qs, cache_w); p_qs += row_step16;
#pragma unroll 1
            for (int ibs = 0; ibs < nb; ++ibs) {
                const float d_sc = __half2float(__ushort_as_half(d_u16)) * 0.25f;
                const bool has_nxt = (ibs + 1 < nb);
                if (has_nxt) { d_u16 = bsoa_ld_u16(p_d, cache_w); p_d += N_mat; }
#pragma unroll 1
                for (int ch = 0; ch < 4; ++ch) {
                    const int k_base = ibs * 256 + ch * 64;
                    const int next_k = k_base + 64;
                    __half* sx_cur = DOUBLE_BUF ? (sx_all + buf * (BM * LDX)) : sx_all;
                    if (next_k < K) issue_sx(next_k, sx_pf);
                    const uint4 q_cur = q16;
                    if (ch < 3 || has_nxt) { q16 = bsoa_ld_v4(p_qs, cache_w); p_qs += row_step16; }
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const uint32_t q4 = (sub == 0) ? q_cur.x : q_cur.z;
                        const uint32_t aux32 = (sub == 0) ? q_cur.y : q_cur.w;
                        const float sc = __uint_as_float(0x4b000000u | (aux32 >> 28)) - 8388607.5f;
                        const __half2 dh2 = __float2half2_rn(d_sc * sc);
                        uint2 g_cur = my_u64[q4 & 0xFFu];
#pragma unroll
                        for (int il = 0; il < 4; ++il) {
                            const uint32_t idx7 = (aux32 >> (7 * il)) & 127u;
                            const uint4 w = bsoa_apply_iq2_popc_scale(bsoa_unpack_iq2_0x6400(g_cur), idx7, dh2);
                            if (il + 1 < 4) g_cur = my_u64[(q4 >> (8 * (il + 1))) & 0xFFu];
                            step_mma_w4(w, sx_cur, sub * 32 + il * 8);
                        }
                    }
                    if (next_k < K) {
                        if constexpr (DOUBLE_BUF) {
                            buf ^= 1;
                            commit_sx(sx_all + buf * (BM * LDX), sx_pf);
                            __syncthreads();
                        } else {
                            __syncthreads();
                            commit_sx(sx_all, sx_pf);
                            __syncthreads();
                        }
                    }
                }
            }
        } else {   // kIQ2_S: single-copy 8 KiB uint64 LUT + 0x6400 PRMT+HSUB2 + 1-step q16/qhsc/d lookahead
            uint16_t d_u16 = bsoa_ld_u16(p_d, cache_w); p_d += N_mat;
            uint4 qhsc = bsoa_ld_v4(p_qh, cache_w); p_qh += row_step16;
            uint4 q16  = bsoa_ld_v4(p_qs, cache_w); p_qs += row_step16;
#pragma unroll 1
            for (int ibs = 0; ibs < nb; ++ibs) {
                const float d_sc = __half2float(__ushort_as_half(d_u16)) * 0.25f;
                const bool has_nxt = (ibs + 1 < nb);
                if (has_nxt) { d_u16 = bsoa_ld_u16(p_d, cache_w); p_d += N_mat; }
#pragma unroll 1
                for (int ch = 0; ch < 4; ++ch) {
                    const int k_base = ibs * 256 + ch * 64;
                    const int next_k = k_base + 64;
                    __half* sx_cur = DOUBLE_BUF ? (sx_all + buf * (BM * LDX)) : sx_all;
                    if (next_k < K) issue_sx(next_k, sx_pf);
                    const uint32_t hs_pair = bsoa_u4_word(qhsc, ch);
                    if (ch == 3 && has_nxt) { qhsc = bsoa_ld_v4(p_qh, cache_w); p_qh += row_step16; }
                    const uint4 q_cur = q16;
                    if (ch < 3 || has_nxt) { q16 = bsoa_ld_v4(p_qs, cache_w); p_qs += row_step16; }
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const uint32_t q4  = (sub == 0) ? q_cur.x : q_cur.z;
                        const uint32_t sg4 = (sub == 0) ? q_cur.y : q_cur.w;
                        const uint32_t hs  = (sub == 0) ? hs_pair : (hs_pair >> 16);
                        const uint32_t qh_sub = hs & 0xFFu;
                        const uint32_t sc_sub = (hs >> 8) & 0xFFu;
                        const float sc_lo = __uint_as_float(0x4b000000u | (sc_sub & 15u)) - 8388607.5f;
                        const float sc_hi = __uint_as_float(0x4b000000u | (sc_sub >> 4))  - 8388607.5f;
                        const __half2 dh2_lo = __float2half2_rn(d_sc * sc_lo);
                        const __half2 dh2_hi = __float2half2_rn(d_sc * sc_hi);
                        uint2 g_cur = my_u64[(q4 & 0xFFu) | ((qh_sub << 8) & 0x300u)];
#pragma unroll
                        for (int il = 0; il < 4; ++il) {
                            const uint32_t s8 = (sg4 >> (8 * il)) & 0xFFu;
                            const __half2 dh2 = (il < 2) ? dh2_lo : dh2_hi;
                            const uint4 w = bsoa_apply_iq2_s8_scale(bsoa_unpack_iq2_0x6400(g_cur), s8, dh2);
                            if (il + 1 < 4) {
                                const uint32_t idx_n = ((q4 >> (8 * (il + 1))) & 0xFFu) |
                                                       ((qh_sub << (8 - 2 * (il + 1))) & 0x300u);
                                g_cur = my_u64[idx_n];
                            }
                            step_mma_w4(w, sx_cur, sub * 32 + il * 8);
                        }
                    }
                    if (next_k < K) {
                        if constexpr (DOUBLE_BUF) {
                            buf ^= 1;
                            commit_sx(sx_all + buf * (BM * LDX), sx_pf);
                            __syncthreads();
                        } else {
                            __syncthreads();
                            commit_sx(sx_all, sx_pf);
                            __syncthreads();
                        }
                    }
                }
            }
        }
    }

    const int qp_m = ((lane >> 2) & 1) * 8;
    const int qp_n = ((lane >> 3) & 1) * 8;
    const int r0_off = (lane & 1) + ((lane & 16) >> 2);
    const int r1_off = r0_off + 2;
    const int col0 = (lane & 2);
    if constexpr (GU) {
        float* so = reinterpret_cast<float*>(sm_raw);
        constexpr int LDO = kTileBN + 4;
        const float lim = a.limit;
#pragma unroll
        for (int ep = 0; ep < EPI_PASSES; ++ep) {
            const int m_base = ep * EPI_M;
            if (m_base >= rows) break;
            __syncthreads();
#pragma unroll
            for (int im_l = 0; im_l < EPI_MT; ++im_l) {
                const int im = ep * EPI_MT + im_l;
                const int rm0 = im_l * 16 + qp_m + r0_off;
                const int rm1 = im_l * 16 + qp_m + r1_off;
#pragma unroll
                for (int in = 0; in < 2; ++in) {
                    const int cn0 = wn + (in ^ is_hi) * 16 + qp_n + col0;
                    const float* d = acc[im][in];
                    so[rm0 * LDO + cn0 + 0] = d[0]; so[rm0 * LDO + cn0 + 1] = d[1];
                    so[rm0 * LDO + cn0 + 4] = d[4]; so[rm0 * LDO + cn0 + 5] = d[5];
                    so[rm1 * LDO + cn0 + 0] = d[2]; so[rm1 * LDO + cn0 + 1] = d[3];
                    so[rm1 * LDO + cn0 + 4] = d[6]; so[rm1 * LDO + cn0 + 5] = d[7];
                }
            }
            __syncthreads();
            const int r_cnt = min(EPI_M, rows - m_base);
#pragma unroll 1
            for (int i = tid; i < r_cnt * 16; i += kT) {
                const int r = i >> 4, c = (i & 15) * 4;
                const float4 gv = *reinterpret_cast<const float4*>(so + r * LDO + c);
                const float4 uv = *reinterpret_cast<const float4*>(so + r * LDO + 64 + c);
                const uint16_t h0 = __half_as_ushort(__float2half_rn(bsoa_swiglu_f(gv.x, uv.x, lim)));
                const uint16_t h1 = __half_as_ushort(__float2half_rn(bsoa_swiglu_f(gv.y, uv.y, lim)));
                const uint16_t h2 = __half_as_ushort(__float2half_rn(bsoa_swiglu_f(gv.z, uv.z, lim)));
                const uint16_t h3 = __half_as_ushort(__float2half_rn(bsoa_swiglu_f(gv.w, uv.w, lim)));
                *reinterpret_cast<uint2*>(a.h + (size_t) (c0 + m_base + r) * (size_t) a.ldo + n0 + c) =
                    make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
            }
        }
    } else {
#pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
            const int rm0 = im * 16 + qp_m + r0_off;
            const int rm1 = im * 16 + qp_m + r1_off;
#pragma unroll
            for (int in = 0; in < 2; ++in) {
                const int cn0 = n0 + wn + (in ^ is_hi) * 16 + qp_n + col0;
                if (cn0 + 5 >= N_mat) continue;
                const float* d = acc[im][in];
                if (rm0 < rows) {
                    bsoa_st_cs_f2(a.y + (size_t) (c0 + rm0) * (size_t) a.ldo + cn0 + 0, make_float2(d[0], d[1]));
                    bsoa_st_cs_f2(a.y + (size_t) (c0 + rm0) * (size_t) a.ldo + cn0 + 4, make_float2(d[4], d[5]));
                }
                if (rm1 < rows) {
                    bsoa_st_cs_f2(a.y + (size_t) (c0 + rm1) * (size_t) a.ldo + cn0 + 0, make_float2(d[2], d[3]));
                    bsoa_st_cs_f2(a.y + (size_t) (c0 + rm1) * (size_t) a.ldo + cn0 + 4, make_float2(d[6], d[7]));
                }
            }
        }
    }
#else
    (void) a; (void) tiles; (void) ch_per_e;
#endif
}

// Skinny M=8 Register-Direct HMMA.884 Block-SoA Kernel (ALL 4 QuadPairs on rows 0..7 -> ZERO shuffles, OCC=4!)
// Set variant (R <= 8 prefill, B*=1).
template <int TY, bool GU>
__global__ void __launch_bounds__(128, 4)
iq_bsoa_skinny_m8_set_kernel(const SetArgs a, const int2* __restrict__ tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    constexpr int kT = 128;
    constexpr int BM = 8, kTileBN = 128, kBK = 64, LDX = kBK + 8;
    constexpr size_t LUT_BYTES = 16384u;
    constexpr size_t SX_BYTES = (size_t) 2 * BM * LDX * sizeof(__half);   // 2,304 B
    constexpr size_t SO_BYTES = GU ? ((size_t) BM * (kTileBN + 4) * sizeof(float)) : 0u;   // 4,224 B
    constexpr size_t TAIL_BYTES = SX_BYTES > SO_BYTES ? SX_BYTES : SO_BYTES;

    constexpr bool kIsIq1 = (TY == kIQ1_S || TY == kIQ1_M);
    __shared__ __align__(16) unsigned char sm_raw[LUT_BYTES + TAIL_BYTES];
    uint16_t* sm_2b  = kIsIq1  ? reinterpret_cast<uint16_t*>(sm_raw) : nullptr;
    uint2*    sm_u64 = !kIsIq1 ? reinterpret_cast<uint2*>(sm_raw)    : nullptr;
    __half*   sx_all = reinterpret_cast<__half*>(sm_raw + LUT_BYTES);
    __shared__ int s_idx[GU ? BM : 1];

    const int e = (tiles != nullptr) ? tiles[blockIdx.y].x : (int) blockIdx.y;
    const int row_off = (tiles != nullptr) ? tiles[blockIdx.y].y : 0;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int total_r = hi - lo;
    if (total_r <= 0 || total_r <= a.skip_le || (a.skip_ge > 0 && total_r >= a.skip_ge)) return;
    const int c0 = lo + row_off;
    if (c0 >= hi) return;
    const int rows = min(BM, hi - c0);

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int q_local = (lane & 3) + ((lane >> 4) * 4);

    if constexpr (kIsIq1) {
        const uint4* src = reinterpret_cast<const uint4*>(g_iq1s_u16);
        for (int i = tid; i < 256; i += kT) {
            const uint4 v = src[i];
#pragma unroll
            for (int d = 0; d < 4; ++d) reinterpret_cast<uint4*>(sm_2b + d * 2048)[i] = v;
        }
    } else if constexpr (TY == kIQ2_XXS) {
        const uint4* src = reinterpret_cast<const uint4*>(g_iq2xxs_u64);
        for (int i = tid; i < 128; i += kT) {
            const uint4 v = src[i];
#pragma unroll
            for (int d = 0; d < 8; ++d) reinterpret_cast<uint4*>(sm_u64 + d * 256)[i] = v;
        }
    } else {
        const uint4* src = reinterpret_cast<const uint4*>(g_iq2s_u64);
        for (int i = tid; i < 512; i += kT) {
            const uint4 v = src[i];
            reinterpret_cast<uint4*>(sm_u64)[i] = v;
            reinterpret_cast<uint4*>(sm_u64 + 1024)[i] = v;
        }
    }
    if constexpr (GU) {
        if (tid < BM) s_idx[tid] = (tid < rows) ? a.idx[c0 + tid] : -1;
    }
    __syncthreads();

    const int K = GU ? a.n_embd : a.n_ff;
    const int nb = K >> 8;
    const int N_mat = GU ? a.n_ff : a.n_embd;
    const int n0 = (int) blockIdx.x * (GU ? 64 : kTileBN);
    const int r_loc = warp * 32 + qp * 8 + q_local;
    const int role = GU ? (r_loc < 64 ? 0 : 1) : 2;
    const int nr = min(n0 + (GU ? (r_loc & 63) : r_loc), N_mat - 1);

    const uint8_t* mat_base = a.wbase + (size_t) e * a.stride + a.tr[role];
    const size_t nblk_tot = (size_t) nb * (size_t) N_mat;
    const size_t row_step16 = (size_t) N_mat * 16u;
    const uint8_t*  p_qs = mat_base + (size_t) nr * 16u;
    const uint8_t*  p_qh = kIsIq1 ? (mat_base + nblk_tot * 32u + (size_t) nr * 16u)
                                  : ((TY == kIQ2_S) ? (mat_base + nblk_tot * 64u + (size_t) nr * 16u) : nullptr);
    const uint16_t* p_d  = (TY == kIQ1_M)
                               ? nullptr
                               : (reinterpret_cast<const uint16_t*>(
                                      mat_base + nblk_tot * (TY == kIQ1_S ? 48u : (TY == kIQ2_XXS ? 64u : 80u))) +
                                  (size_t) nr);
    const uint2*    p_sc = (TY == kIQ1_M) ? (reinterpret_cast<const uint2*>(mat_base + nblk_tot * 48u) + (size_t) nr) : nullptr;

    const uint16_t* my_2b  = kIsIq1 ? (sm_2b + (lane & 3) * 2048) : nullptr;
    const uint2*    my_u64 = (TY == kIQ2_XXS) ? (sm_u64 + (lane & 7) * 256)
                                              : ((TY == kIQ2_S) ? (sm_u64 + (lane & 1) * 1024) : nullptr);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    auto load_sx = [&](int k0, __half* sx_dst) {
        if (tid < BM * 8) {
            const int r = tid >> 3, c8 = tid & 7;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < rows) {
                if constexpr (GU) {
                    const int sr = s_idx[r];
                    if (a.xf16 != nullptr)
                        v = __ldg(reinterpret_cast<const uint4*>(a.xf16 + (size_t) sr * (size_t) a.ldx + k0 + c8 * 8));
                    else
                        v = bsoa_f32x8_to_h2x4(a.xf + (size_t) sr * (size_t) a.ldx + k0 + c8 * 8);
                } else {
                    v = __ldg(reinterpret_cast<const uint4*>(a.xh + (size_t) (c0 + r) * (size_t) a.ldx + k0 + c8 * 8));
                }
            }
            *reinterpret_cast<uint4*>(sx_dst + r * LDX + c8 * 8) = v;
        }
    };

    int buf = 0;
    load_sx(0, sx_all);
    __syncthreads();

#pragma unroll 1
    for (int ibs = 0; ibs < nb; ++ibs) {
        if constexpr (TY == kIQ1_S) {
            const float d_f = __half2float(__ushort_as_half(ld_cs_u16(reinterpret_cast<const uint8_t*>(p_d))));
            p_d += N_mat;
            const uint4 qs0 = bsoa_ld_cs_v4(p_qs); p_qs += row_step16;
            const uint4 qs1 = bsoa_ld_cs_v4(p_qs); p_qs += row_step16;
            const uint4 qh4 = bsoa_ld_cs_v4(p_qh); p_qh += row_step16;
#pragma unroll 1
            for (int ch = 0; ch < 4; ++ch) {
                const int k_base = ibs * 256 + ch * 64;
                __half* sx_cur = sx_all + buf * (BM * LDX);
                const uint32_t qh_pair = bsoa_u4_word(qh4, ch);
                const uint4 qs_half = (ch < 2) ? qs0 : qs1;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const uint32_t qh = (sub == 0) ? (qh_pair & 0xFFFFu) : (qh_pair >> 16);
                    const uint32_t qs_w = bsoa_u4_word(qs_half, (ch & 1) * 2 + sub);
                    const float d_sub = d_f * (float) (2 * (int) ((qh >> 12) & 7u) + 1);
                    const bool neg = (qh & 0x8000u) != 0;
                    const __half2 dh2 = __float2half2_rn(d_sub);
#pragma unroll
                    for (int il = 0; il < 4; ++il) {
                        const uint32_t idx = ((qs_w >> (8 * il)) & 0xFFu) | (((qh >> (3 * il)) & 7u) << 8);
                        const uint4 w = iq1_u16_to_u4(my_2b[idx], neg, dh2);
                        const uint4 af4 = *reinterpret_cast<const uint4*>(sx_cur + q_local * LDX + sub * 32 + il * 8);
                        bsoa_mma_m8n8k4(acc, af4.x, af4.y, w.x, w.y);
                        bsoa_mma_m8n8k4(acc, af4.z, af4.w, w.z, w.w);
                    }
                }
                const int next_k = k_base + 64;
                if (next_k < K) {
                    buf ^= 1;
                    load_sx(next_k, sx_all + buf * (BM * LDX));
                    __syncthreads();
                }
            }
        } else if constexpr (TY == kIQ1_M) {
            const uint2 sw  = ld_cs_u2(p_sc); p_sc += N_mat;
            const float d_f = bsoa_iq1m_d(sw);
            const uint4 qs0 = bsoa_ld_cs_v4(p_qs); p_qs += row_step16;
            const uint4 qs1 = bsoa_ld_cs_v4(p_qs); p_qs += row_step16;
            const uint4 qh4 = bsoa_ld_cs_v4(p_qh); p_qh += row_step16;
#pragma unroll 1
            for (int ch = 0; ch < 4; ++ch) {
                const int k_base = ibs * 256 + ch * 64;
                __half* sx_cur = sx_all + buf * (BM * LDX);
                const uint32_t qh_pair = bsoa_u4_word(qh4, ch);
                const uint4 qs_half = (ch < 2) ? qs0 : qs1;
                const uint32_t sc_w = (ch < 2) ? sw.x : sw.y;
                const uint32_t sc_ch = (ch & 1) ? (sc_w >> 16) : sc_w;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const uint32_t qh = (sub == 0) ? (qh_pair & 0xFFFFu) : (qh_pair >> 16);
                    const uint32_t qs_w = bsoa_u4_word(qs_half, (ch & 1) * 2 + sub);
                    const uint32_t sc_sub = sc_ch >> (6 * sub);
                    const __half2 dh2_lo = __float2half2_rn(d_f * (float) (2 * (int) (sc_sub & 7u) + 1));
                    const __half2 dh2_hi = __float2half2_rn(d_f * (float) (2 * (int) ((sc_sub >> 3) & 7u) + 1));
#pragma unroll
                    for (int il = 0; il < 4; ++il) {
                        const uint32_t idx = ((qs_w >> (8 * il)) & 0xFFu) | (((qh >> (4 * il)) & 7u) << 8);
                        const bool neg = ((qh >> (4 * il + 3)) & 1u) != 0;
                        const uint4 w = iq1_u16_to_u4(my_2b[idx], neg, (il < 2) ? dh2_lo : dh2_hi);
                        const uint4 af4 = *reinterpret_cast<const uint4*>(sx_cur + q_local * LDX + sub * 32 + il * 8);
                        bsoa_mma_m8n8k4(acc, af4.x, af4.y, w.x, w.y);
                        bsoa_mma_m8n8k4(acc, af4.z, af4.w, w.z, w.w);
                    }
                }
                const int next_k = k_base + 64;
                if (next_k < K) {
                    buf ^= 1;
                    load_sx(next_k, sx_all + buf * (BM * LDX));
                    __syncthreads();
                }
            }
        } else if constexpr (TY == kIQ2_XXS) {
            const float d_f = __half2float(__ushort_as_half(ld_cs_u16(reinterpret_cast<const uint8_t*>(p_d))));
            p_d += N_mat;
            const float d_sc = d_f * 0.25f;
#pragma unroll 1
            for (int ch = 0; ch < 4; ++ch) {
                const int k_base = ibs * 256 + ch * 64;
                __half* sx_cur = sx_all + buf * (BM * LDX);
                const uint4 q16 = bsoa_ld_cs_v4(p_qs);
                p_qs += row_step16;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const uint32_t q4 = (sub == 0) ? q16.x : q16.z;
                    const uint32_t aux32 = (sub == 0) ? q16.y : q16.w;
                    const float sc = __uint_as_float(0x4b000000u | (aux32 >> 28)) - 8388607.5f;
                    const __half2 dh2 = __float2half2_rn(d_sc * sc);
#pragma unroll
                    for (int il = 0; il < 4; ++il) {
                        const uint32_t gidx = (q4 >> (8 * il)) & 0xFFu;
                        const uint32_t idx7 = (aux32 >> (7 * il)) & 127u;
                        const uint4 w = bsoa_apply_iq2_popc_scale(bsoa_unpack_iq2_0x6400(my_u64[gidx]), idx7, dh2);
                        const uint4 af4 = *reinterpret_cast<const uint4*>(sx_cur + q_local * LDX + sub * 32 + il * 8);
                        bsoa_mma_m8n8k4(acc, af4.x, af4.y, w.x, w.y);
                        bsoa_mma_m8n8k4(acc, af4.z, af4.w, w.z, w.w);
                    }
                }
                const int next_k = k_base + 64;
                if (next_k < K) {
                    buf ^= 1;
                    load_sx(next_k, sx_all + buf * (BM * LDX));
                    __syncthreads();
                }
            }
        } else {
            const float d_f = __half2float(__ushort_as_half(ld_cs_u16(reinterpret_cast<const uint8_t*>(p_d))));
            p_d += N_mat;
            const float d_sc = d_f * 0.25f;
            const uint4 qhsc = bsoa_ld_cs_v4(p_qh); p_qh += row_step16;
#pragma unroll 1
            for (int ch = 0; ch < 4; ++ch) {
                const int k_base = ibs * 256 + ch * 64;
                __half* sx_cur = sx_all + buf * (BM * LDX);
                const uint4 q16 = bsoa_ld_cs_v4(p_qs);
                p_qs += row_step16;
                const uint32_t hs_pair = bsoa_u4_word(qhsc, ch);
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const uint32_t q4  = (sub == 0) ? q16.x : q16.z;
                    const uint32_t sg4 = (sub == 0) ? q16.y : q16.w;
                    const uint32_t hs  = (sub == 0) ? hs_pair : (hs_pair >> 16);
                    const uint32_t qh_sub = hs & 0xFFu;
                    const uint32_t sc_sub = (hs >> 8) & 0xFFu;
                    const float sc_lo = __uint_as_float(0x4b000000u | (sc_sub & 15u)) - 8388607.5f;
                    const float sc_hi = __uint_as_float(0x4b000000u | (sc_sub >> 4))  - 8388607.5f;
                    const __half2 dh2_lo = __float2half2_rn(d_sc * sc_lo);
                    const __half2 dh2_hi = __float2half2_rn(d_sc * sc_hi);
#pragma unroll
                    for (int il = 0; il < 4; ++il) {
                        const uint32_t gidx = ((q4 >> (8 * il)) & 0xFFu) | ((qh_sub << (8 - 2 * il)) & 0x300u);
                        const uint32_t s8   = (sg4 >> (8 * il)) & 0xFFu;
                        const uint4 w = bsoa_apply_iq2_s8_scale(bsoa_unpack_iq2_0x6400(my_u64[gidx]), s8,
                                                                (il < 2) ? dh2_lo : dh2_hi);
                        const uint4 af4 = *reinterpret_cast<const uint4*>(sx_cur + q_local * LDX + sub * 32 + il * 8);
                        bsoa_mma_m8n8k4(acc, af4.x, af4.y, w.x, w.y);
                        bsoa_mma_m8n8k4(acc, af4.z, af4.w, w.z, w.w);
                    }
                }
                const int next_k = k_base + 64;
                if (next_k < K) {
                    buf ^= 1;
                    load_sx(next_k, sx_all + buf * (BM * LDX));
                    __syncthreads();
                }
            }
        }
    }

    const int r0_off = (lane & 1) + ((lane & 16) >> 2);
    const int r1_off = r0_off + 2;
    const int cn_loc = warp * 32 + qp * 8 + (lane & 2);
    if constexpr (GU) {
        __syncthreads();
        float* so = reinterpret_cast<float*>(sm_raw + LUT_BYTES);
        constexpr int LDO = kTileBN + 4;
        so[r0_off * LDO + cn_loc + 0] = acc[0]; so[r0_off * LDO + cn_loc + 1] = acc[1];
        so[r0_off * LDO + cn_loc + 4] = acc[4]; so[r0_off * LDO + cn_loc + 5] = acc[5];
        so[r1_off * LDO + cn_loc + 0] = acc[2]; so[r1_off * LDO + cn_loc + 1] = acc[3];
        so[r1_off * LDO + cn_loc + 4] = acc[6]; so[r1_off * LDO + cn_loc + 5] = acc[7];
        __syncthreads();
        const float lim = a.limit;
        for (int i = tid; i < rows * 16; i += kT) {
            const int r = i >> 4, c = (i & 15) * 4;
            const float4 gv = *reinterpret_cast<const float4*>(so + r * LDO + c);
            const float4 uv = *reinterpret_cast<const float4*>(so + r * LDO + 64 + c);
            const uint16_t h0 = __half_as_ushort(__float2half_rn(bsoa_swiglu_f(gv.x, uv.x, lim)));
            const uint16_t h1 = __half_as_ushort(__float2half_rn(bsoa_swiglu_f(gv.y, uv.y, lim)));
            const uint16_t h2 = __half_as_ushort(__float2half_rn(bsoa_swiglu_f(gv.z, uv.z, lim)));
            const uint16_t h3 = __half_as_ushort(__float2half_rn(bsoa_swiglu_f(gv.w, uv.w, lim)));
            *reinterpret_cast<uint2*>(a.h + (size_t) (c0 + r) * (size_t) a.ldo + n0 + c) =
                make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
        }
    } else {
        const int cn0 = n0 + cn_loc;
        if (cn0 + 5 < N_mat) {
            if (r0_off < rows) {
                *reinterpret_cast<float2*>(a.y + (size_t) (c0 + r0_off) * (size_t) a.ldo + cn0 + 0) = make_float2(acc[0], acc[1]);
                *reinterpret_cast<float2*>(a.y + (size_t) (c0 + r0_off) * (size_t) a.ldo + cn0 + 4) = make_float2(acc[4], acc[5]);
            }
            if (r1_off < rows) {
                *reinterpret_cast<float2*>(a.y + (size_t) (c0 + r1_off) * (size_t) a.ldo + cn0 + 0) = make_float2(acc[2], acc[3]);
                *reinterpret_cast<float2*>(a.y + (size_t) (c0 + r1_off) * (size_t) a.ldo + cn0 + 4) = make_float2(acc[6], acc[7]);
            }
        }
    }
#else
    (void) a; (void) tiles;
#endif
}

// Persistent Skinny M=8 Register-Direct HMMA.884 Block-SoA Decode Kernel for win_experts (bucket 4..8, or fallback).
// LUT loaded ONCE per CTA (eliminates 37x LUT reloads at par128), early exit when bucket empty, Recipe A5 ptr-step, 0 spills!
template <int TY, bool GU, bool H16_IO>
__global__ void __launch_bounds__(128, GU ? 4 : 5)
iq_bsoa_skinny_m8_win_kernel(const Args a, const int* __restrict__ bkt_list,
                             const int* __restrict__ bkt_cnt, const int* __restrict__ bkt_off, int groups, FastDiv gx_div) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    const int n_grp = (bkt_cnt != nullptr)
                          ? *bkt_cnt
                          : ((a.grp_ptr != nullptr && a.n_groups != nullptr) ? min(groups, *a.n_groups) : groups);
    if (n_grp <= 0) return;
    const int g_off = (bkt_off != nullptr) ? *bkt_off : 0;

    constexpr int kT = 128;
    constexpr int BM = 8, kTileBN = 128, kBK = 64, LDX = kBK + 8;
    constexpr size_t LUT_BYTES = 16384u;
    constexpr size_t SX_BYTES = (size_t) 2 * BM * LDX * sizeof(__half);   // 2,304 B
    constexpr size_t SO_BYTES = GU ? ((size_t) BM * (kTileBN + 4) * sizeof(float)) : 0u;   // 4,224 B
    constexpr size_t TAIL_BYTES = SX_BYTES > SO_BYTES ? SX_BYTES : SO_BYTES;

    constexpr bool kIsIq1 = (TY == kIQ1_S || TY == kIQ1_M);
    __shared__ __align__(16) unsigned char sm_raw[LUT_BYTES + TAIL_BYTES];
    uint16_t* sm_2b  = kIsIq1  ? reinterpret_cast<uint16_t*>(sm_raw) : nullptr;
    uint2*    sm_u64 = !kIsIq1 ? reinterpret_cast<uint2*>(sm_raw)    : nullptr;
    __half*   sx_all = reinterpret_cast<__half*>(sm_raw + LUT_BYTES);
    __shared__ int s_ent[BM];
    __shared__ int s_xr[BM];

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int q_local = (lane & 3) + ((lane >> 4) * 4);

    if constexpr (kIsIq1) {
        const uint4* src = reinterpret_cast<const uint4*>(g_iq1s_u16);
        for (int i = tid; i < 256; i += kT) {
            const uint4 v = src[i];
#pragma unroll
            for (int d = 0; d < 4; ++d) reinterpret_cast<uint4*>(sm_2b + d * 2048)[i] = v;
        }
    } else if constexpr (TY == kIQ2_XXS) {
        const uint4* src = reinterpret_cast<const uint4*>(g_iq2xxs_u64);
        for (int i = tid; i < 128; i += kT) {
            const uint4 v = src[i];
#pragma unroll
            for (int d = 0; d < 8; ++d) reinterpret_cast<uint4*>(sm_u64 + d * 256)[i] = v;
        }
    } else {
        const uint4* src = reinterpret_cast<const uint4*>(g_iq2s_u64);
        for (int i = tid; i < 512; i += kT) {
            const uint4 v = src[i];
            reinterpret_cast<uint4*>(sm_u64)[i] = v;
            reinterpret_cast<uint4*>(sm_u64 + 1024)[i] = v;
        }
    }
    __syncthreads();

    const int K = GU ? a.n_embd : a.n_ff;
    const int nb = K >> 8;
    const int N_mat = GU ? a.n_ff : a.n_embd;
    const int gx = gx_div.d;
    const int total_tasks = n_grp * gx;
    const size_t nblk_tot = (size_t) nb * (size_t) N_mat;
    const size_t row_step16 = (size_t) N_mat * 16u;

    const int r_loc = warp * 32 + qp * 8 + q_local;
    const int role = GU ? (r_loc < 64 ? 0 : 1) : 2;
    const uint16_t* my_2b  = kIsIq1 ? (sm_2b + (lane & 3) * 2048) : nullptr;
    const uint2*    my_u64 = (TY == kIQ2_XXS) ? (sm_u64 + (lane & 7) * 256)
                                              : ((TY == kIQ2_S) ? (sm_u64 + (lane & 1) * 1024) : nullptr);

    const int r0_off = (lane & 1) + ((lane & 16) >> 2);
    const int r1_off = r0_off + 2;
    const int cn_loc = warp * 32 + qp * 8 + (lane & 2);

    for (int task = (int) blockIdx.x; task < total_tasks; task += (int) gridDim.x) {
        const int gi = fast_div_u32(task, gx_div);
        const int tile_x = task - gi * gx;
        const int grp = (bkt_list != nullptr) ? bkt_list[g_off + gi] : gi;

        const uint8_t* blob;
        int m0_g, m1_g;
        if (!bsoa_group_of(a, grp, blob, m0_g, m1_g)) continue;
        const int n_rows = m1_g - m0_g;
        if (n_rows <= 0) continue;

        const int n0 = tile_x * (GU ? 64 : kTileBN);
        const int nr = min(n0 + (GU ? (r_loc & 63) : r_loc), N_mat - 1);
        const uint8_t* mat_base = blob + a.tr[role];
        const uint8_t*  soa_qs0 = mat_base + (size_t) nr * 16u;
        const uint8_t*  soa_qh0 = kIsIq1 ? (mat_base + nblk_tot * 32u + (size_t) nr * 16u)
                                         : ((TY == kIQ2_S) ? (mat_base + nblk_tot * 64u + (size_t) nr * 16u) : nullptr);
        const uint16_t* soa_d0  = (TY == kIQ1_M)
                                      ? nullptr
                                      : (reinterpret_cast<const uint16_t*>(
                                             mat_base + nblk_tot * (TY == kIQ1_S ? 48u : (TY == kIQ2_XXS ? 64u : 80u))) +
                                         (size_t) nr);
        const uint2*    soa_sc0 = (TY == kIQ1_M) ? (reinterpret_cast<const uint2*>(mat_base + nblk_tot * 48u) + (size_t) nr) : nullptr;

        for (int mo = 0; mo < n_rows; mo += BM) {
            const int rows = min(BM, n_rows - mo);
            if (tid < BM) {
                if (tid < rows) {
                    const int e = (a.grp_ptr != nullptr) ? a.grp_ent[m0_g + mo + tid] : (m0_g + mo + tid);
                    s_ent[tid] = e;
                    s_xr[tid] = GU ? ((a.grp_ptr != nullptr) ? (e >> 3) : 0) : e;
                } else {
                    s_ent[tid] = -1;
                    s_xr[tid] = -1;
                }
            }
            __syncthreads();

            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

            auto load_sx = [&](int k0, __half* sx_dst) {
                if (tid < BM * 8) {
                    const int r = tid >> 3, c8 = tid & 7;
                    const int sr = s_xr[r];
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (sr >= 0) {
                        if constexpr (GU) {
                            v = bsoa_f32x8_to_h2x4(a.x + (size_t) sr * a.x_stride + k0 + c8 * 8);
                        } else if constexpr (H16_IO) {
                            const __half* hp = reinterpret_cast<const __half*>(a.h) + (size_t) sr * (size_t) a.n_ff + k0 + c8 * 8;
                            v = __ldg(reinterpret_cast<const uint4*>(hp));
                        } else {
                            v = bsoa_f32x8_to_h2x4(a.h + (size_t) sr * (size_t) a.n_ff + k0 + c8 * 8);
                        }
                    }
                    *reinterpret_cast<uint4*>(sx_dst + r * LDX + c8 * 8) = v;
                }
            };

            int buf = 0;
            load_sx(0, sx_all);
            __syncthreads();

            const uint8_t*  p_qs = soa_qs0;
            const uint8_t*  p_qh = soa_qh0;
            const uint16_t* p_d  = soa_d0;
            const uint2*    p_sc = soa_sc0;

#pragma unroll 1
            for (int ibs = 0; ibs < nb; ++ibs) {
                if constexpr (TY == kIQ1_S) {
                    const float d_f = __half2float(__ushort_as_half(ld_cs_u16(reinterpret_cast<const uint8_t*>(p_d))));
                    p_d += N_mat;
                    const uint4 qs0 = bsoa_ld_cs_v4(p_qs); p_qs += row_step16;
                    const uint4 qs1 = bsoa_ld_cs_v4(p_qs); p_qs += row_step16;
                    const uint4 qh4 = bsoa_ld_cs_v4(p_qh); p_qh += row_step16;
#pragma unroll 1
                    for (int ch = 0; ch < 4; ++ch) {
                        const int k_base = ibs * 256 + ch * 64;
                        __half* sx_cur = sx_all + buf * (BM * LDX);
                        const uint32_t qh_pair = bsoa_u4_word(qh4, ch);
                        const uint4 qs_half = (ch < 2) ? qs0 : qs1;
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const uint32_t qh = (sub == 0) ? (qh_pair & 0xFFFFu) : (qh_pair >> 16);
                            const uint32_t qs_w = bsoa_u4_word(qs_half, (ch & 1) * 2 + sub);
                            const float d_sub = d_f * (float) (2 * (int) ((qh >> 12) & 7u) + 1);
                            const bool neg = (qh & 0x8000u) != 0;
                            const __half2 dh2 = __float2half2_rn(d_sub);
#pragma unroll
                            for (int il = 0; il < 4; ++il) {
                                const uint32_t idx = ((qs_w >> (8 * il)) & 0xFFu) | (((qh >> (3 * il)) & 7u) << 8);
                                const uint4 w = iq1_u16_to_u4(my_2b[idx], neg, dh2);
                                const uint4 af4 = *reinterpret_cast<const uint4*>(sx_cur + q_local * LDX + sub * 32 + il * 8);
                                bsoa_mma_m8n8k4(acc, af4.x, af4.y, w.x, w.y);
                                bsoa_mma_m8n8k4(acc, af4.z, af4.w, w.z, w.w);
                            }
                        }
                        const int next_k = k_base + 64;
                        if (next_k < K) {
                            buf ^= 1;
                            load_sx(next_k, sx_all + buf * (BM * LDX));
                            __syncthreads();
                        }
                    }
                } else if constexpr (TY == kIQ1_M) {
                    const uint2 sw  = ld_cs_u2(p_sc); p_sc += N_mat;
                    const float d_f = bsoa_iq1m_d(sw);
                    const uint4 qs0 = bsoa_ld_cs_v4(p_qs); p_qs += row_step16;
                    const uint4 qs1 = bsoa_ld_cs_v4(p_qs); p_qs += row_step16;
                    const uint4 qh4 = bsoa_ld_cs_v4(p_qh); p_qh += row_step16;
#pragma unroll 1
                    for (int ch = 0; ch < 4; ++ch) {
                        const int k_base = ibs * 256 + ch * 64;
                        __half* sx_cur = sx_all + buf * (BM * LDX);
                        const uint32_t qh_pair = bsoa_u4_word(qh4, ch);
                        const uint4 qs_half = (ch < 2) ? qs0 : qs1;
                        const uint32_t sc_w = (ch < 2) ? sw.x : sw.y;
                        const uint32_t sc_ch = (ch & 1) ? (sc_w >> 16) : sc_w;
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const uint32_t qh = (sub == 0) ? (qh_pair & 0xFFFFu) : (qh_pair >> 16);
                            const uint32_t qs_w = bsoa_u4_word(qs_half, (ch & 1) * 2 + sub);
                            const uint32_t sc_sub = sc_ch >> (6 * sub);
                            const __half2 dh2_lo = __float2half2_rn(d_f * (float) (2 * (int) (sc_sub & 7u) + 1));
                            const __half2 dh2_hi = __float2half2_rn(d_f * (float) (2 * (int) ((sc_sub >> 3) & 7u) + 1));
#pragma unroll
                            for (int il = 0; il < 4; ++il) {
                                const uint32_t idx = ((qs_w >> (8 * il)) & 0xFFu) | (((qh >> (4 * il)) & 7u) << 8);
                                const bool neg = ((qh >> (4 * il + 3)) & 1u) != 0;
                                const uint4 w = iq1_u16_to_u4(my_2b[idx], neg, (il < 2) ? dh2_lo : dh2_hi);
                                const uint4 af4 = *reinterpret_cast<const uint4*>(sx_cur + q_local * LDX + sub * 32 + il * 8);
                                bsoa_mma_m8n8k4(acc, af4.x, af4.y, w.x, w.y);
                                bsoa_mma_m8n8k4(acc, af4.z, af4.w, w.z, w.w);
                            }
                        }
                        const int next_k = k_base + 64;
                        if (next_k < K) {
                            buf ^= 1;
                            load_sx(next_k, sx_all + buf * (BM * LDX));
                            __syncthreads();
                        }
                    }
                } else if constexpr (TY == kIQ2_XXS) {
                    const float d_f = __half2float(__ushort_as_half(ld_cs_u16(reinterpret_cast<const uint8_t*>(p_d))));
                    p_d += N_mat;
                    const float d_sc = d_f * 0.25f;
#pragma unroll 1
                    for (int ch = 0; ch < 4; ++ch) {
                        const int k_base = ibs * 256 + ch * 64;
                        __half* sx_cur = sx_all + buf * (BM * LDX);
                        const uint4 q16 = bsoa_ld_cs_v4(p_qs);
                        p_qs += row_step16;
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const uint32_t q4 = (sub == 0) ? q16.x : q16.z;
                            const uint32_t aux32 = (sub == 0) ? q16.y : q16.w;
                            const float sc = __uint_as_float(0x4b000000u | (aux32 >> 28)) - 8388607.5f;
                            const __half2 dh2 = __float2half2_rn(d_sc * sc);
#pragma unroll
                            for (int il = 0; il < 4; ++il) {
                                const uint32_t gidx = (q4 >> (8 * il)) & 0xFFu;
                                const uint32_t idx7 = (aux32 >> (7 * il)) & 127u;
                                const uint4 w = bsoa_apply_iq2_popc_scale(bsoa_unpack_iq2_0x6400(my_u64[gidx]), idx7, dh2);
                                const uint4 af4 = *reinterpret_cast<const uint4*>(sx_cur + q_local * LDX + sub * 32 + il * 8);
                                bsoa_mma_m8n8k4(acc, af4.x, af4.y, w.x, w.y);
                                bsoa_mma_m8n8k4(acc, af4.z, af4.w, w.z, w.w);
                            }
                        }
                        const int next_k = k_base + 64;
                        if (next_k < K) {
                            buf ^= 1;
                            load_sx(next_k, sx_all + buf * (BM * LDX));
                            __syncthreads();
                        }
                    }
                } else {
                    const float d_f = __half2float(__ushort_as_half(ld_cs_u16(reinterpret_cast<const uint8_t*>(p_d))));
                    p_d += N_mat;
                    const float d_sc = d_f * 0.25f;
                    const uint4 qhsc = bsoa_ld_cs_v4(p_qh); p_qh += row_step16;
#pragma unroll 1
                    for (int ch = 0; ch < 4; ++ch) {
                        const int k_base = ibs * 256 + ch * 64;
                        __half* sx_cur = sx_all + buf * (BM * LDX);
                        const uint4 q16 = bsoa_ld_cs_v4(p_qs);
                        p_qs += row_step16;
                        const uint32_t hs_pair = bsoa_u4_word(qhsc, ch);
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const uint32_t q4  = (sub == 0) ? q16.x : q16.z;
                            const uint32_t sg4 = (sub == 0) ? q16.y : q16.w;
                            const uint32_t hs  = (sub == 0) ? hs_pair : (hs_pair >> 16);
                            const uint32_t qh_sub = hs & 0xFFu;
                            const uint32_t sc_sub = (hs >> 8) & 0xFFu;
                            const float sc_lo = __uint_as_float(0x4b000000u | (sc_sub & 15u)) - 8388607.5f;
                            const float sc_hi = __uint_as_float(0x4b000000u | (sc_sub >> 4))  - 8388607.5f;
                            const __half2 dh2_lo = __float2half2_rn(d_sc * sc_lo);
                            const __half2 dh2_hi = __float2half2_rn(d_sc * sc_hi);
#pragma unroll
                            for (int il = 0; il < 4; ++il) {
                                const uint32_t gidx = ((q4 >> (8 * il)) & 0xFFu) | ((qh_sub << (8 - 2 * il)) & 0x300u);
                                const uint32_t s8   = (sg4 >> (8 * il)) & 0xFFu;
                                const uint4 w = bsoa_apply_iq2_s8_scale(bsoa_unpack_iq2_0x6400(my_u64[gidx]), s8,
                                                                        (il < 2) ? dh2_lo : dh2_hi);
                                const uint4 af4 = *reinterpret_cast<const uint4*>(sx_cur + q_local * LDX + sub * 32 + il * 8);
                                bsoa_mma_m8n8k4(acc, af4.x, af4.y, w.x, w.y);
                                bsoa_mma_m8n8k4(acc, af4.z, af4.w, w.z, w.w);
                            }
                        }
                        const int next_k = k_base + 64;
                        if (next_k < K) {
                            buf ^= 1;
                            load_sx(next_k, sx_all + buf * (BM * LDX));
                            __syncthreads();
                        }
                    }
                }
            }

            if constexpr (GU) {
                __syncthreads();
                float* so = reinterpret_cast<float*>(sm_raw + LUT_BYTES);
                constexpr int LDO = kTileBN + 4;
                so[r0_off * LDO + cn_loc + 0] = acc[0]; so[r0_off * LDO + cn_loc + 1] = acc[1];
                so[r0_off * LDO + cn_loc + 4] = acc[4]; so[r0_off * LDO + cn_loc + 5] = acc[5];
                so[r1_off * LDO + cn_loc + 0] = acc[2]; so[r1_off * LDO + cn_loc + 1] = acc[3];
                so[r1_off * LDO + cn_loc + 4] = acc[6]; so[r1_off * LDO + cn_loc + 5] = acc[7];
                __syncthreads();
                const float lim = a.limit;
                for (int i = tid; i < rows * 16; i += kT) {
                    const int r = i >> 4, c = (i & 15) * 4;
                    const int ent = s_ent[r];
                    const float4 gv = *reinterpret_cast<const float4*>(so + r * LDO + c);
                    const float4 uv = *reinterpret_cast<const float4*>(so + r * LDO + 64 + c);
                    const float v0 = bsoa_swiglu_f(gv.x, uv.x, lim);
                    const float v1 = bsoa_swiglu_f(gv.y, uv.y, lim);
                    const float v2 = bsoa_swiglu_f(gv.z, uv.z, lim);
                    const float v3 = bsoa_swiglu_f(gv.w, uv.w, lim);
                    if constexpr (H16_IO) {
                        const uint16_t h0 = __half_as_ushort(__float2half_rn(v0));
                        const uint16_t h1 = __half_as_ushort(__float2half_rn(v1));
                        const uint16_t h2 = __half_as_ushort(__float2half_rn(v2));
                        const uint16_t h3 = __half_as_ushort(__float2half_rn(v3));
                        __half* dst = reinterpret_cast<__half*>(a.h) + (size_t) ent * (size_t) a.n_ff + n0 + c;
                        *reinterpret_cast<uint2*>(dst) =
                            make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
                    } else {
                        *reinterpret_cast<float4*>(a.h + (size_t) ent * (size_t) a.n_ff + n0 + c) = make_float4(v0, v1, v2, v3);
                    }
                }
            } else {
                const int cn0 = n0 + cn_loc;
                if (cn0 + 5 < N_mat) {
                    if (r0_off < rows) {
                        const int e0 = s_ent[r0_off];
                        *reinterpret_cast<float2*>(a.part + (size_t) e0 * (size_t) a.n_embd + cn0 + 0) = make_float2(acc[0], acc[1]);
                        *reinterpret_cast<float2*>(a.part + (size_t) e0 * (size_t) a.n_embd + cn0 + 4) = make_float2(acc[4], acc[5]);
                    }
                    if (r1_off < rows) {
                        const int e1 = s_ent[r1_off];
                        *reinterpret_cast<float2*>(a.part + (size_t) e1 * (size_t) a.n_embd + cn0 + 0) = make_float2(acc[2], acc[3]);
                        *reinterpret_cast<float2*>(a.part + (size_t) e1 * (size_t) a.n_embd + cn0 + 4) = make_float2(acc[6], acc[7]);
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    (void) a; (void) bkt_list; (void) bkt_cnt; (void) bkt_off; (void) groups;
#endif
}

// Persistent BM=16 Register-Direct HMMA.884 Block-SoA Kernel for win_experts hot groups (n_rows >= 9).
// Cuts weight re-reads in half vs skinny_m8 for B=64..128 & Batched Spec T=48..640; LUT permanently resident!
template <int TY, bool GU, bool H16_IO>
__global__ void __launch_bounds__(128, GU ? 3 : 4)
iq_bsoa_regdirect_win_kernel(const Args a, const int* __restrict__ bkt_list,
                             const int* __restrict__ bkt_cnt, const int* __restrict__ bkt_off, int groups, FastDiv gx_div) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    const int n_grp = (bkt_cnt != nullptr)
                          ? *bkt_cnt
                          : ((a.grp_ptr != nullptr && a.n_groups != nullptr) ? min(groups, *a.n_groups) : groups);
    if (n_grp <= 0) return;
    const int g_off = (bkt_off != nullptr) ? *bkt_off : 0;

    constexpr int kT = 128;
    constexpr int BM = 16, kTileBN = 128, kBK = 64, LDX = kBK + 8;
    constexpr size_t LUT_BYTES = 16384u;
    constexpr size_t SX_BYTES = (size_t) 2 * BM * LDX * sizeof(__half);          // 4,608 B
    constexpr size_t SO_BYTES = GU ? ((size_t) BM * (kTileBN + 4) * sizeof(float)) : 0u;   // 8,448 B
    constexpr size_t TAIL_BYTES = SX_BYTES > SO_BYTES ? SX_BYTES : SO_BYTES;

    constexpr bool kIsIq1 = (TY == kIQ1_S || TY == kIQ1_M);
    __shared__ __align__(16) unsigned char sm_raw[LUT_BYTES + TAIL_BYTES];
    uint16_t* sm_2b  = kIsIq1  ? reinterpret_cast<uint16_t*>(sm_raw) : nullptr;
    uint2*    sm_u64 = !kIsIq1 ? reinterpret_cast<uint2*>(sm_raw)    : nullptr;
    __half*   sx_all = reinterpret_cast<__half*>(sm_raw + LUT_BYTES);
    __shared__ int s_ent[BM];
    __shared__ int s_xr[BM];

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wn = warp * 32;

    if constexpr (kIsIq1) {
        const uint4* src = reinterpret_cast<const uint4*>(g_iq1s_u16);
        for (int i = tid; i < 256; i += kT) {
            const uint4 v = src[i];
#pragma unroll
            for (int d = 0; d < 4; ++d) reinterpret_cast<uint4*>(sm_2b + d * 2048)[i] = v;
        }
    } else if constexpr (TY == kIQ2_XXS) {
        const uint4* src = reinterpret_cast<const uint4*>(g_iq2xxs_u64);
        for (int i = tid; i < 128; i += kT) {
            const uint4 v = src[i];
#pragma unroll
            for (int d = 0; d < 8; ++d) reinterpret_cast<uint4*>(sm_u64 + d * 256)[i] = v;
        }
    } else {
        const uint4* src = reinterpret_cast<const uint4*>(g_iq2s_u64);
        for (int i = tid; i < 512; i += kT) {
            const uint4 v = src[i];
            reinterpret_cast<uint4*>(sm_u64)[i] = v;
            reinterpret_cast<uint4*>(sm_u64 + 1024)[i] = v;
        }
    }
    __syncthreads();

    const int K = GU ? a.n_embd : a.n_ff;
    const int nb = K >> 8;
    const int N_mat = GU ? a.n_ff : a.n_embd;
    const int gx = gx_div.d;
    const int total_tasks = n_grp * gx;
    const size_t nblk_tot = (size_t) nb * (size_t) N_mat;
    const size_t row_step16 = (size_t) N_mat * 16u;

    const int q_m = ((lane >> 2) & 1) * 8 + (lane & 3) + ((lane >> 4) * 4);
    const int q_n = ((lane >> 3) & 1) * 8 + (lane & 3) + ((lane >> 4) * 4);
    const int is_hi = (lane >> 2) & 1;
    const int r_loc = wn + is_hi * 16 + q_n;
    const int role = GU ? (r_loc < 64 ? 0 : 1) : 2;

    const uint16_t* my_2b  = kIsIq1 ? (sm_2b + (lane & 3) * 2048) : nullptr;
    const uint2*    my_u64 = (TY == kIQ2_XXS) ? (sm_u64 + (lane & 7) * 256)
                                              : ((TY == kIQ2_S) ? (sm_u64 + (lane & 1) * 1024) : nullptr);

    const int qp_m = ((lane >> 2) & 1) * 8;
    const int qp_n = ((lane >> 3) & 1) * 8;
    const int r0_off = (lane & 1) + ((lane & 16) >> 2);
    const int r1_off = r0_off + 2;
    const int col0 = (lane & 2);
    const int rm0 = qp_m + r0_off;
    const int rm1 = qp_m + r1_off;

    for (int task = (int) blockIdx.x; task < total_tasks; task += (int) gridDim.x) {
        const int gi = fast_div_u32(task, gx_div);
        const int tile_x = task - gi * gx;
        const int grp = (bkt_list != nullptr) ? bkt_list[g_off + gi] : gi;

        const uint8_t* blob;
        int m0_g, m1_g;
        if (!bsoa_group_of(a, grp, blob, m0_g, m1_g)) continue;
        const int n_rows = m1_g - m0_g;
        if (n_rows <= 0) continue;

        const int n0 = tile_x * (GU ? 64 : kTileBN);
        const int nr = min(n0 + (GU ? (r_loc & 63) : r_loc), N_mat - 1);
        const uint8_t* mat_base = blob + a.tr[role];
        const uint8_t*  soa_qs0 = mat_base + (size_t) nr * 16u;
        const uint8_t*  soa_qh0 = kIsIq1 ? (mat_base + nblk_tot * 32u + (size_t) nr * 16u)
                                         : ((TY == kIQ2_S) ? (mat_base + nblk_tot * 64u + (size_t) nr * 16u) : nullptr);
        const uint16_t* soa_d0  = (TY == kIQ1_M)
                                      ? nullptr
                                      : (reinterpret_cast<const uint16_t*>(
                                             mat_base + nblk_tot * (TY == kIQ1_S ? 48u : (TY == kIQ2_XXS ? 64u : 80u))) +
                                         (size_t) nr);
        const uint2*    soa_sc0 = (TY == kIQ1_M) ? (reinterpret_cast<const uint2*>(mat_base + nblk_tot * 48u) + (size_t) nr) : nullptr;

        for (int mo = 0; mo < n_rows; mo += BM) {
            const int rows = min(BM, n_rows - mo);
            if (tid < BM) {
                if (tid < rows) {
                    const int e = (a.grp_ptr != nullptr) ? a.grp_ent[m0_g + mo + tid] : (m0_g + mo + tid);
                    s_ent[tid] = e;
                    s_xr[tid] = GU ? ((a.grp_ptr != nullptr) ? (e >> 3) : 0) : e;
                } else {
                    s_ent[tid] = -1;
                    s_xr[tid] = -1;
                }
            }
            __syncthreads();

            float acc[2][8];
#pragma unroll
            for (int in = 0; in < 2; ++in)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[in][j] = 0.0f;

            auto load_sx = [&](int k0, __half* sx_dst) {
                const int r = tid >> 3, c8 = tid & 7;
                const int sr = s_xr[r];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (sr >= 0) {
                    if constexpr (GU) {
                        v = bsoa_f32x8_to_h2x4(a.x + (size_t) sr * a.x_stride + k0 + c8 * 8);
                    } else if constexpr (H16_IO) {
                        const __half* hp = reinterpret_cast<const __half*>(a.h) + (size_t) sr * (size_t) a.n_ff + k0 + c8 * 8;
                        v = __ldg(reinterpret_cast<const uint4*>(hp));
                    } else {
                        v = bsoa_f32x8_to_h2x4(a.h + (size_t) sr * (size_t) a.n_ff + k0 + c8 * 8);
                    }
                }
                *reinterpret_cast<uint4*>(sx_dst + r * LDX + c8 * 8) = v;
            };

            int buf = 0;
            load_sx(0, sx_all);
            __syncthreads();

            const uint8_t*  p_qs = soa_qs0;
            const uint8_t*  p_qh = soa_qh0;
            const uint16_t* p_d  = soa_d0;
            const uint2*    p_sc = soa_sc0;

#pragma unroll 1
            for (int ibs = 0; ibs < nb; ++ibs) {
                if constexpr (TY == kIQ1_S) {
                    const float d_f = __half2float(__ushort_as_half(ld_cs_u16(reinterpret_cast<const uint8_t*>(p_d))));
                    p_d += N_mat;
                    const uint4 qs0 = bsoa_ld_cs_v4(p_qs); p_qs += row_step16;
                    const uint4 qs1 = bsoa_ld_cs_v4(p_qs); p_qs += row_step16;
                    const uint4 qh4 = bsoa_ld_cs_v4(p_qh); p_qh += row_step16;
#pragma unroll 1
                    for (int ch = 0; ch < 4; ++ch) {
                        const int k_base = ibs * 256 + ch * 64;
                        __half* sx_cur = sx_all + buf * (BM * LDX);
                        const uint32_t qh_pair = bsoa_u4_word(qh4, ch);
                        const uint4 qs_half = (ch < 2) ? qs0 : qs1;
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const uint32_t qh = (sub == 0) ? (qh_pair & 0xFFFFu) : (qh_pair >> 16);
                            const uint32_t qs_w = bsoa_u4_word(qs_half, (ch & 1) * 2 + sub);
                            const float d_sub = d_f * (float) (2 * (int) ((qh >> 12) & 7u) + 1);
                            const bool neg = (qh & 0x8000u) != 0;
                            const __half2 dh2 = __float2half2_rn(d_sub);
#pragma unroll
                            for (int il = 0; il < 4; ++il) {
                                const uint32_t idx = ((qs_w >> (8 * il)) & 0xFFu) | (((qh >> (3 * il)) & 7u) << 8);
                                const uint4 w = iq1_u16_to_u4(my_2b[idx], neg, dh2);
                                const uint4 af4 = *reinterpret_cast<const uint4*>(sx_cur + q_m * LDX + sub * 32 + il * 8);
                                const uint32_t px0 = __shfl_xor_sync(0xffffffffu, w.x, 4);
                                const uint32_t py0 = __shfl_xor_sync(0xffffffffu, w.y, 4);
                                const uint32_t px1 = __shfl_xor_sync(0xffffffffu, w.z, 4);
                                const uint32_t py1 = __shfl_xor_sync(0xffffffffu, w.w, 4);
                                bsoa_mma_m8n8k4(acc[0], af4.x, af4.y, w.x, w.y);
                                bsoa_mma_m8n8k4(acc[0], af4.z, af4.w, w.z, w.w);
                                bsoa_mma_m8n8k4(acc[1], af4.x, af4.y, px0, py0);
                                bsoa_mma_m8n8k4(acc[1], af4.z, af4.w, px1, py1);
                            }
                        }
                        const int next_k = k_base + 64;
                        if (next_k < K) {
                            buf ^= 1;
                            load_sx(next_k, sx_all + buf * (BM * LDX));
                            __syncthreads();
                        }
                    }
                } else if constexpr (TY == kIQ1_M) {
                    const uint2 sw  = ld_cs_u2(p_sc); p_sc += N_mat;
                    const float d_f = bsoa_iq1m_d(sw);
                    const uint4 qs0 = bsoa_ld_cs_v4(p_qs); p_qs += row_step16;
                    const uint4 qs1 = bsoa_ld_cs_v4(p_qs); p_qs += row_step16;
                    const uint4 qh4 = bsoa_ld_cs_v4(p_qh); p_qh += row_step16;
#pragma unroll 1
                    for (int ch = 0; ch < 4; ++ch) {
                        const int k_base = ibs * 256 + ch * 64;
                        __half* sx_cur = sx_all + buf * (BM * LDX);
                        const uint32_t qh_pair = bsoa_u4_word(qh4, ch);
                        const uint4 qs_half = (ch < 2) ? qs0 : qs1;
                        const uint32_t sc_w = (ch < 2) ? sw.x : sw.y;
                        const uint32_t sc_ch = (ch & 1) ? (sc_w >> 16) : sc_w;
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const uint32_t qh = (sub == 0) ? (qh_pair & 0xFFFFu) : (qh_pair >> 16);
                            const uint32_t qs_w = bsoa_u4_word(qs_half, (ch & 1) * 2 + sub);
                            const uint32_t sc_sub = sc_ch >> (6 * sub);
                            const __half2 dh2_lo = __float2half2_rn(d_f * (float) (2 * (int) (sc_sub & 7u) + 1));
                            const __half2 dh2_hi = __float2half2_rn(d_f * (float) (2 * (int) ((sc_sub >> 3) & 7u) + 1));
#pragma unroll
                            for (int il = 0; il < 4; ++il) {
                                const uint32_t idx = ((qs_w >> (8 * il)) & 0xFFu) | (((qh >> (4 * il)) & 7u) << 8);
                                const bool neg = ((qh >> (4 * il + 3)) & 1u) != 0;
                                const uint4 w = iq1_u16_to_u4(my_2b[idx], neg, (il < 2) ? dh2_lo : dh2_hi);
                                const uint4 af4 = *reinterpret_cast<const uint4*>(sx_cur + q_m * LDX + sub * 32 + il * 8);
                                const uint32_t px0 = __shfl_xor_sync(0xffffffffu, w.x, 4);
                                const uint32_t py0 = __shfl_xor_sync(0xffffffffu, w.y, 4);
                                const uint32_t px1 = __shfl_xor_sync(0xffffffffu, w.z, 4);
                                const uint32_t py1 = __shfl_xor_sync(0xffffffffu, w.w, 4);
                                bsoa_mma_m8n8k4(acc[0], af4.x, af4.y, w.x, w.y);
                                bsoa_mma_m8n8k4(acc[0], af4.z, af4.w, w.z, w.w);
                                bsoa_mma_m8n8k4(acc[1], af4.x, af4.y, px0, py0);
                                bsoa_mma_m8n8k4(acc[1], af4.z, af4.w, px1, py1);
                            }
                        }
                        const int next_k = k_base + 64;
                        if (next_k < K) {
                            buf ^= 1;
                            load_sx(next_k, sx_all + buf * (BM * LDX));
                            __syncthreads();
                        }
                    }
                } else if constexpr (TY == kIQ2_XXS) {
                    const float d_f = __half2float(__ushort_as_half(ld_cs_u16(reinterpret_cast<const uint8_t*>(p_d))));
                    p_d += N_mat;
                    const float d_sc = d_f * 0.25f;
#pragma unroll 1
                    for (int ch = 0; ch < 4; ++ch) {
                        const int k_base = ibs * 256 + ch * 64;
                        __half* sx_cur = sx_all + buf * (BM * LDX);
                        const uint4 q16 = bsoa_ld_cs_v4(p_qs);
                        p_qs += row_step16;
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const uint32_t q4 = (sub == 0) ? q16.x : q16.z;
                            const uint32_t aux32 = (sub == 0) ? q16.y : q16.w;
                            const float sc = __uint_as_float(0x4b000000u | (aux32 >> 28)) - 8388607.5f;
                            const __half2 dh2 = __float2half2_rn(d_sc * sc);
#pragma unroll
                            for (int il = 0; il < 4; ++il) {
                                const uint32_t gidx = (q4 >> (8 * il)) & 0xFFu;
                                const uint32_t idx7 = (aux32 >> (7 * il)) & 127u;
                                const uint4 w = bsoa_apply_iq2_popc_scale(bsoa_unpack_iq2_0x6400(my_u64[gidx]), idx7, dh2);
                                const uint4 af4 = *reinterpret_cast<const uint4*>(sx_cur + q_m * LDX + sub * 32 + il * 8);
                                const uint32_t px0 = __shfl_xor_sync(0xffffffffu, w.x, 4);
                                const uint32_t py0 = __shfl_xor_sync(0xffffffffu, w.y, 4);
                                const uint32_t px1 = __shfl_xor_sync(0xffffffffu, w.z, 4);
                                const uint32_t py1 = __shfl_xor_sync(0xffffffffu, w.w, 4);
                                bsoa_mma_m8n8k4(acc[0], af4.x, af4.y, w.x, w.y);
                                bsoa_mma_m8n8k4(acc[0], af4.z, af4.w, w.z, w.w);
                                bsoa_mma_m8n8k4(acc[1], af4.x, af4.y, px0, py0);
                                bsoa_mma_m8n8k4(acc[1], af4.z, af4.w, px1, py1);
                            }
                        }
                        const int next_k = k_base + 64;
                        if (next_k < K) {
                            buf ^= 1;
                            load_sx(next_k, sx_all + buf * (BM * LDX));
                            __syncthreads();
                        }
                    }
                } else {
                    const float d_f = __half2float(__ushort_as_half(ld_cs_u16(reinterpret_cast<const uint8_t*>(p_d))));
                    p_d += N_mat;
                    const float d_sc = d_f * 0.25f;
                    const uint4 qhsc = bsoa_ld_cs_v4(p_qh); p_qh += row_step16;
#pragma unroll 1
                    for (int ch = 0; ch < 4; ++ch) {
                        const int k_base = ibs * 256 + ch * 64;
                        __half* sx_cur = sx_all + buf * (BM * LDX);
                        const uint4 q16 = bsoa_ld_cs_v4(p_qs);
                        p_qs += row_step16;
                        const uint32_t hs_pair = bsoa_u4_word(qhsc, ch);
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const uint32_t q4  = (sub == 0) ? q16.x : q16.z;
                            const uint32_t sg4 = (sub == 0) ? q16.y : q16.w;
                            const uint32_t hs  = (sub == 0) ? hs_pair : (hs_pair >> 16);
                            const uint32_t qh_sub = hs & 0xFFu;
                            const uint32_t sc_sub = (hs >> 8) & 0xFFu;
                            const float sc_lo = __uint_as_float(0x4b000000u | (sc_sub & 15u)) - 8388607.5f;
                            const float sc_hi = __uint_as_float(0x4b000000u | (sc_sub >> 4))  - 8388607.5f;
                            const __half2 dh2_lo = __float2half2_rn(d_sc * sc_lo);
                            const __half2 dh2_hi = __float2half2_rn(d_sc * sc_hi);
#pragma unroll
                            for (int il = 0; il < 4; ++il) {
                                const uint32_t gidx = ((q4 >> (8 * il)) & 0xFFu) | ((qh_sub << (8 - 2 * il)) & 0x300u);
                                const uint32_t s8   = (sg4 >> (8 * il)) & 0xFFu;
                                const uint4 w = bsoa_apply_iq2_s8_scale(bsoa_unpack_iq2_0x6400(my_u64[gidx]), s8,
                                                                        (il < 2) ? dh2_lo : dh2_hi);
                                const uint4 af4 = *reinterpret_cast<const uint4*>(sx_cur + q_m * LDX + sub * 32 + il * 8);
                                const uint32_t px0 = __shfl_xor_sync(0xffffffffu, w.x, 4);
                                const uint32_t py0 = __shfl_xor_sync(0xffffffffu, w.y, 4);
                                const uint32_t px1 = __shfl_xor_sync(0xffffffffu, w.z, 4);
                                const uint32_t py1 = __shfl_xor_sync(0xffffffffu, w.w, 4);
                                bsoa_mma_m8n8k4(acc[0], af4.x, af4.y, w.x, w.y);
                                bsoa_mma_m8n8k4(acc[0], af4.z, af4.w, w.z, w.w);
                                bsoa_mma_m8n8k4(acc[1], af4.x, af4.y, px0, py0);
                                bsoa_mma_m8n8k4(acc[1], af4.z, af4.w, px1, py1);
                            }
                        }
                        const int next_k = k_base + 64;
                        if (next_k < K) {
                            buf ^= 1;
                            load_sx(next_k, sx_all + buf * (BM * LDX));
                            __syncthreads();
                        }
                    }
                }
            }

            if constexpr (GU) {
                __syncthreads();
                float* so = reinterpret_cast<float*>(sm_raw + LUT_BYTES);
                constexpr int LDO = kTileBN + 4;
#pragma unroll
                for (int in = 0; in < 2; ++in) {
                    const int cn0 = wn + (in ^ is_hi) * 16 + qp_n + col0;
                    const float* d = acc[in];
                    so[rm0 * LDO + cn0 + 0] = d[0]; so[rm0 * LDO + cn0 + 1] = d[1];
                    so[rm0 * LDO + cn0 + 4] = d[4]; so[rm0 * LDO + cn0 + 5] = d[5];
                    so[rm1 * LDO + cn0 + 0] = d[2]; so[rm1 * LDO + cn0 + 1] = d[3];
                    so[rm1 * LDO + cn0 + 4] = d[6]; so[rm1 * LDO + cn0 + 5] = d[7];
                }
                __syncthreads();
                const float lim = a.limit;
                for (int i = tid; i < rows * 16; i += kT) {
                    const int r = i >> 4, c = (i & 15) * 4;
                    const int ent = s_ent[r];
                    const float4 gv = *reinterpret_cast<const float4*>(so + r * LDO + c);
                    const float4 uv = *reinterpret_cast<const float4*>(so + r * LDO + 64 + c);
                    const float v0 = bsoa_swiglu_f(gv.x, uv.x, lim);
                    const float v1 = bsoa_swiglu_f(gv.y, uv.y, lim);
                    const float v2 = bsoa_swiglu_f(gv.z, uv.z, lim);
                    const float v3 = bsoa_swiglu_f(gv.w, uv.w, lim);
                    if constexpr (H16_IO) {
                        const uint16_t h0 = __half_as_ushort(__float2half_rn(v0));
                        const uint16_t h1 = __half_as_ushort(__float2half_rn(v1));
                        const uint16_t h2 = __half_as_ushort(__float2half_rn(v2));
                        const uint16_t h3 = __half_as_ushort(__float2half_rn(v3));
                        __half* dst = reinterpret_cast<__half*>(a.h) + (size_t) ent * (size_t) a.n_ff + n0 + c;
                        *reinterpret_cast<uint2*>(dst) =
                            make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
                    } else {
                        *reinterpret_cast<float4*>(a.h + (size_t) ent * (size_t) a.n_ff + n0 + c) = make_float4(v0, v1, v2, v3);
                    }
                }
            } else {
#pragma unroll
                for (int in = 0; in < 2; ++in) {
                    const int cn0 = n0 + wn + (in ^ is_hi) * 16 + qp_n + col0;
                    if (cn0 + 5 >= N_mat) continue;
                    const float* d = acc[in];
                    if (rm0 < rows) {
                        const int e0 = s_ent[rm0];
                        *reinterpret_cast<float2*>(a.part + (size_t) e0 * (size_t) a.n_embd + cn0 + 0) = make_float2(d[0], d[1]);
                        *reinterpret_cast<float2*>(a.part + (size_t) e0 * (size_t) a.n_embd + cn0 + 4) = make_float2(d[4], d[5]);
                    }
                    if (rm1 < rows) {
                        const int e1 = s_ent[rm1];
                        *reinterpret_cast<float2*>(a.part + (size_t) e1 * (size_t) a.n_embd + cn0 + 0) = make_float2(d[2], d[3]);
                        *reinterpret_cast<float2*>(a.part + (size_t) e1 * (size_t) a.n_embd + cn0 + 4) = make_float2(d[6], d[7]);
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    (void) a; (void) bkt_list; (void) bkt_cnt; (void) bkt_off; (void) groups;
#endif
}

static bool bsoa_bm64_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_BSOA_BM64");
        return (e == nullptr || e[0] == '\0') ? true : (std::atoi(e) != 0);
    }();
    return on;
}

template <int TY, bool GU>
static bool dispatch_bsoa_set(const SetArgs& a, cudaStream_t s, int dev, const int* h_bounds) {
    const int n_out = GU ? a.n_ff : a.n_embd;
    const int gx = (n_out + (GU ? 63 : 127)) / (GU ? 64 : 128);
    const bool use_bm64 = bsoa_bm64_enabled();
    const int bm64_min = strata::ds4::s47::bsoa_bm64_min();
    if (h_bounds != nullptr) {
        int n8 = 0, n16 = 0, n32 = 0, n64 = 0;
        for (int e = 0; e < a.n_exp; ++e) {
            const int r = h_bounds[e + 1] - h_bounds[e];
            if (r <= a.skip_le || (a.skip_ge > 0 && r >= a.skip_ge)) continue;
            if (use_bm64) {
                n64 += (r >> 6);
                const int rem = r & 63;
                if (rem > 0) {
                    if (rem <= 8) ++n8;
                    else if (rem <= 16) ++n16;
                    else if (rem <= 32) ++n32;
                    else if (rem <= bm64_min) {
                        ++n32;
                        const int r2 = rem - 32;
                        if (r2 <= 8) ++n8;
                        else if (r2 <= 16) ++n16;
                        else ++n32;
                    } else ++n64;
                }
            } else {
                n32 += (r >> 5);
                const int rem = r & 31;
                if (rem > 0) {
                    if (rem <= 8) ++n8;
                    else if (rem <= 16) ++n16;
                    else ++n32;
                }
            }
        }
        const int total = n8 + n16 + n32 + n64;
        if (total == 0) return true;
        if (total <= kMaxTiles) {
            DevState& ds = g_dev[dev];
            const unsigned sl = ds.slot.fetch_add(1u, std::memory_order_relaxed) % (unsigned) kRingSlots;
            int2* dt = ds.d_ring + (size_t) sl * kMaxTiles;
            strata_ds4_launch(build_v100_bsoa_tiles_kernel, dim3(1u), 32u, 0, s,
                              a.bounds, a.n_exp, a.skip_le, a.skip_ge, dt,
                              0, n8, n8 + n16, use_bm64 ? (n8 + n16 + n32) : -1, bm64_min);
            if (n8 > 0)
                strata_ds4_launch(iq_bsoa_skinny_m8_set_kernel<TY, GU>, dim3((unsigned) gx, (unsigned) n8), 128, 0, s, a, dt);
            if (n16 > 0)
                strata_ds4_launch(iq_bsoa_regdirect_kernel<TY, GU, 16, 4>, dim3((unsigned) gx, (unsigned) n16), 128, 0, s, a, dt + n8, 1);
            if (n32 > 0)
                strata_ds4_launch(iq_bsoa_regdirect_kernel<TY, GU, 32, 4>, dim3((unsigned) gx, (unsigned) n32), 128, 0, s, a, dt + n8 + n16, 1);
            if (n64 > 0) {
                if constexpr (TY == kIQ1_S || TY == kIQ1_M) {
                    if (strata::ds4::s63::bsoa_bm64_4cta_enabled())
                        strata_ds4_launch(iq_bsoa_regdirect_kernel<TY, GU, 64, 4>, dim3((unsigned) gx, (unsigned) n64), 128, 0, s, a, dt + n8 + n16 + n32, 1);
                    else
                        strata_ds4_launch(iq_bsoa_regdirect_kernel<TY, GU, 64, 3>, dim3((unsigned) gx, (unsigned) n64), 128, 0, s, a, dt + n8 + n16 + n32, 1);
                } else {
                    strata_ds4_launch(iq_bsoa_regdirect_kernel<TY, GU, 64, 3>, dim3((unsigned) gx, (unsigned) n64), 128, 0, s, a, dt + n8 + n16 + n32, 1);
                }
            }
            return true;
        }
    }
    if (a.max_rows <= 8) {
        strata_ds4_launch(iq_bsoa_skinny_m8_set_kernel<TY, GU>, dim3((unsigned) gx, (unsigned) a.n_exp), 128, 0, s, a, nullptr);
    } else if (a.max_rows <= 16) {
        strata_ds4_launch(iq_bsoa_regdirect_kernel<TY, GU, 16, 4>, dim3((unsigned) gx, (unsigned) a.n_exp), 128, 0, s, a, nullptr, 1);
    } else if (!use_bm64 || a.max_rows <= 32) {
        const int ch = (a.max_rows + 31) >> 5;
        strata_ds4_launch(iq_bsoa_regdirect_kernel<TY, GU, 32, 4>, dim3((unsigned) gx, (unsigned) (a.n_exp * ch)), 128, 0, s, a, nullptr, ch);
    } else {
        const int ch = (a.max_rows + 63) >> 6;
        if constexpr (TY == kIQ1_S || TY == kIQ1_M) {
            if (strata::ds4::s63::bsoa_bm64_4cta_enabled())
                strata_ds4_launch(iq_bsoa_regdirect_kernel<TY, GU, 64, 4>, dim3((unsigned) gx, (unsigned) (a.n_exp * ch)), 128, 0, s, a, nullptr, ch);
            else
                strata_ds4_launch(iq_bsoa_regdirect_kernel<TY, GU, 64, 3>, dim3((unsigned) gx, (unsigned) (a.n_exp * ch)), 128, 0, s, a, nullptr, ch);
        } else {
            strata_ds4_launch(iq_bsoa_regdirect_kernel<TY, GU, 64, 3>, dim3((unsigned) gx, (unsigned) (a.n_exp * ch)), 128, 0, s, a, nullptr, ch);
        }
    }
    return true;
}

template <bool GU>
static bool try_launch_bsoa_set(const SetArgs& a, cudaStream_t s, const int* h_bounds) {
    const bool is_bsoa = GU ? ((a.bsoa & 3) == 3) : ((a.bsoa & 4) != 0);
    if (!is_bsoa) return false;
    const int ty = GU ? a.tg : a.td;
    if (ty != kIQ1_S && ty != kIQ1_M && ty != kIQ2_XXS && ty != kIQ2_S) return false;
    const int K = GU ? a.n_embd : a.n_ff;
    const int N = GU ? a.n_ff : a.n_embd;
    if (K % 256 != 0 || N % 64 != 0 || a.n_exp <= 0 || a.max_rows <= 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !dev_ready(dev, s)) return false;
    if (ty == kIQ1_S)   return dispatch_bsoa_set<kIQ1_S, GU>(a, s, dev, h_bounds);
    if (ty == kIQ1_M)   return dispatch_bsoa_set<kIQ1_M, GU>(a, s, dev, h_bounds);
    if (ty == kIQ2_XXS) return dispatch_bsoa_set<kIQ2_XXS, GU>(a, s, dev, h_bounds);
    return dispatch_bsoa_set<kIQ2_S, GU>(a, s, dev, h_bounds);
}




// 1-warp pure-VRAM 2-pass bucket builder for win_experts (0 B extra VRAM via DevState::d_ring, CUDA-Graph safe).
// Supports up to 4,080 distinct groups (16 + ng ints <= 4096 ints = kMaxTiles * sizeof(int2) / sizeof(int)):
//   4 buckets (zero serial tail starvation!):
//     0: r == 1      -> FLUTE M=1 (Split-K SUB_W=5/4/1)
//     1: 2 <= r <= 3 -> FLUTE M=3 (Split-K SUB_W=5/4/1 -- full 80-SM parallelism even on 1 hot group!)
//     2: 4 <= r <= 8 -> skinny_m8_win (persistent OCC=4)
//     3: r >= 9      -> regdirect_win<BM=16> (persistent OCC=3/4)
//   buf[0..3] = bucket counts, buf[4..7] = bucket exclusive offsets into buf[16..]
//   flags bit 0 (no_flute): route 1 <= r <= 3 to bucket 2 (skinny_m8).
//   flags bit 1 (use_m16):  enable bucket 3 (regdirect_win<BM=16>) for r >= 9; when 0, r >= 9 routes to bucket 2.
__global__ void build_win_buckets_kernel(const int* __restrict__ grp_start, const int* __restrict__ n_groups_ptr,
                                         int max_g, int flags, int* __restrict__ buf) {
    const int lane = (int) threadIdx.x;
    if (lane >= 32) return;
    const bool no_flute = (flags & 1) != 0;
    const bool use_m16 = (flags & 2) != 0;
    int ng = (n_groups_ptr != nullptr) ? *n_groups_ptr : max_g;
    if (ng > max_g) ng = max_g;
    if (ng > 4080) ng = 4080;

    int c[4] = {0, 0, 0, 0};
    for (int base = 0; base < ng; base += 32) {
        const int g = base + lane;
        int b = -1;
        if (g < ng) {
            const int r = grp_start[g + 1] - grp_start[g];
            if (use_m16 && r >= 9) b = 3;
            else if (r >= 4 || (no_flute && r >= 1)) b = 2;
            else if (r >= 2) b = 1;
            else if (r == 1) b = 0;
        }
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            c[bi] += __popc(__ballot_sync(0xFFFFFFFFu, b == bi));
        }
    }
    int off[4];
    off[0] = 0;
    off[1] = c[0];
    off[2] = off[1] + c[1];
    off[3] = off[2] + c[2];
    if (lane == 0) {
        buf[0] = c[0]; buf[1] = c[1]; buf[2] = c[2]; buf[3] = c[3];
        buf[4] = off[0]; buf[5] = off[1]; buf[6] = off[2]; buf[7] = off[3];
    }

    int cur[4] = {off[0], off[1], off[2], off[3]};
    const uint32_t lt_mask = (1u << lane) - 1u;
    for (int base = 0; base < ng; base += 32) {
        const int g = base + lane;
        int b = -1;
        if (g < ng) {
            const int r = grp_start[g + 1] - grp_start[g];
            if (use_m16 && r >= 9) b = 3;
            else if (r >= 4 || (no_flute && r >= 1)) b = 2;
            else if (r >= 2) b = 1;
            else if (r == 1) b = 0;
        }
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t m = __ballot_sync(0xFFFFFFFFu, b == bi);
            if (b == bi) buf[16 + cur[bi] + __popc(m & lt_mask)] = g;
            cur[bi] += __popc(m);
        }
    }
}

template <int TY, bool GU, int MAX_M, int KW, int SUB_W, int REP>
constexpr size_t flute_smem_bytes() {
    constexpr bool kIsIq1 = (TY == kIQ1_S || TY == kIQ1_M);
    constexpr size_t kGrid2 = (TY == kIQ2_XXS) ? 256u : 1024u;
    constexpr size_t TAB_BYTES = kIsIq1 ? ((size_t) 2048u * (size_t) REP * 4u)
                                        : (kGrid2 * (size_t) REP * 8u);
    constexpr size_t SXS_ELEMS = (TY == kIQ1_S) ? 8u : ((TY == kIQ1_M) ? 32u : 0u);
    constexpr size_t WARP_BYTES = (size_t) MAX_M * (64u * 4u + 8u * 4u + SXS_ELEMS * 4u);
    constexpr size_t SUB_ACT = (size_t) SUB_W * WARP_BYTES;
    constexpr size_t SUB_RED = (SUB_W > 1) ? ((size_t) SUB_W * (GU ? 2u : 1u) * (size_t) MAX_M * 32u * 4u) : 0u;
    constexpr size_t SUB_SLAB = SUB_ACT > SUB_RED ? SUB_ACT : SUB_RED;
    return TAB_BYTES + (size_t) (KW / SUB_W) * SUB_SLAB;
}

// Bare-Metal Persistent Volta FLUTE Bank-Duplicated LUT + PTX dp4a.u32.s32 Decode Kernel (IQ1_S, IQ1_M, IQ2_XXS, IQ2_S).
// ZERO grid barriers (1CatRT#2195 safe), per-sub-CTA overlapped ACT/RED SMEM with race-free sub-CTA bar.sync,
// SM-first task striping, Recipe A5 ptr-step, 0-ULP bit-exact IQ1 PTX dp4a.u32.s32, 0 spills!
template <int TY, bool GU, int MAX_M, int KW, int SUB_W, int REP, int OCC>
__global__ void __launch_bounds__(KW * 32, OCC)
flute_bsoa_dp4a_kernel(const Args a, const int* __restrict__ bkt_list,
                       const int* __restrict__ bkt_cnt, const int* __restrict__ bkt_off, int groups, FastDiv nt_div) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    const int n_grp = (bkt_cnt != nullptr)
                          ? *bkt_cnt
                          : ((a.grp_ptr != nullptr && a.n_groups != nullptr) ? min(groups, *a.n_groups) : groups);
    if (n_grp <= 0) return;
    const int g_off = (bkt_off != nullptr) ? *bkt_off : 0;

    constexpr bool kIsIq1 = (TY == kIQ1_S || TY == kIQ1_M);
    constexpr size_t kGrid2 = (TY == kIQ2_XXS) ? 256u : 1024u;
    constexpr int kT = KW * 32;
    constexpr int kSub = KW / SUB_W;
    constexpr size_t TAB_BYTES = kIsIq1 ? ((size_t) 2048u * (size_t) REP * 4u)
                                        : (kGrid2 * (size_t) REP * 8u);
    constexpr size_t SXQ_OFF = 0u;
    constexpr size_t SXD_OFF = (size_t) MAX_M * 64u * sizeof(int);
    constexpr size_t SXS_OFF = SXD_OFF + (size_t) MAX_M * 8u * sizeof(float);
    constexpr size_t SXS_ELEMS = (TY == kIQ1_S) ? 8u : ((TY == kIQ1_M) ? 32u : 0u);
    constexpr size_t WARP_BYTES = SXS_OFF + (size_t) MAX_M * SXS_ELEMS * sizeof(int);
    constexpr size_t SUB_ACT = (size_t) SUB_W * WARP_BYTES;
    constexpr size_t SUB_RED = (SUB_W > 1) ? ((size_t) SUB_W * (GU ? 2u : 1u) * (size_t) MAX_M * 32u * 4u) : 0u;
    constexpr size_t SUB_SLAB = SUB_ACT > SUB_RED ? SUB_ACT : SUB_RED;
    constexpr int REP_SH = (REP == 4) ? 2 : ((REP == 8) ? 3 : ((REP == 16) ? 4 : 5));

    extern __shared__ __align__(16) unsigned char sm_raw[];
    uint32_t* sm_tab1    = kIsIq1  ? reinterpret_cast<uint32_t*>(sm_raw) : nullptr;
    uint32_t* sm_tab2_lo = !kIsIq1 ? reinterpret_cast<uint32_t*>(sm_raw) : nullptr;
    uint32_t* sm_tab2_hi = !kIsIq1 ? reinterpret_cast<uint32_t*>(sm_raw + kGrid2 * (size_t) REP * 4u) : nullptr;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int sub_id = (SUB_W == 1) ? warp : (warp / SUB_W);
    const int swarp  = (SUB_W == 1) ? 0    : (warp - sub_id * SUB_W);
    const uint32_t bslot = (uint32_t) (lane & (REP - 1));

    // Fast 128-bit vectorized bank-duplicated LUT preload ONCE per CTA
    if constexpr (kIsIq1) {
        for (int i = tid; i < 2048; i += kT) {
            const uint32_t v = __ldg(iq1s_grid_gpu + i);
            const uint4 v4 = make_uint4(v, v, v, v);
            uint4* dst = reinterpret_cast<uint4*>(sm_tab1 + (i << REP_SH));
            dst[0] = v4;
            if constexpr (REP == 8) dst[1] = v4;
        }
    } else {
        constexpr int V4_PER_ROW = REP / 4;
        constexpr int V4_SH = (V4_PER_ROW == 1) ? 0 : ((V4_PER_ROW == 2) ? 1 : ((V4_PER_ROW == 4) ? 2 : 3));
        const uint2* src2 = reinterpret_cast<const uint2*>((TY == kIQ2_XXS) ? iq2xxs_grid : iq2s_grid);
        for (int i = tid; i < (int) kGrid2 * V4_PER_ROW; i += kT) {
            const int row = i >> V4_SH;
            const int col = i & (V4_PER_ROW - 1);
            const uint2 v = __ldg(src2 + row);
            reinterpret_cast<uint4*>(sm_tab2_lo + (row << REP_SH))[col] = make_uint4(v.x, v.x, v.x, v.x);
            reinterpret_cast<uint4*>(sm_tab2_hi + (row << REP_SH))[col] = make_uint4(v.y, v.y, v.y, v.y);
        }
    }
    __syncthreads();

    const int N_out = GU ? a.n_ff : a.n_embd;
    const int K = GU ? a.n_embd : a.n_ff;
    const int nb = K >> 8;
    const int nsb = K >> 5;
    const int n_tiles = nt_div.d;
    const int total_tasks = n_grp * n_tiles;
    const size_t total_blk = (size_t) nb * (size_t) N_out;
    const size_t row_step16 = (size_t) N_out * 16u;

    unsigned char* sub_slab = sm_raw + TAB_BYTES + (size_t) sub_id * SUB_SLAB;
    unsigned char* sm_w = sub_slab + (size_t) swarp * WARP_BYTES;
    const int8_t* xq_in = GU ? a.xq : a.hq;
    const float*  xd_in = GU ? a.xd : a.hd;

    auto run_iq_sb = [&](const uint8_t* wbase, int ibs, int nc, int nr, float acc[MAX_M]) {
        int*   sxq_w = reinterpret_cast<int*>(sm_w + SXQ_OFF);
        float* sxd_w = reinterpret_cast<float*>(sm_w + SXD_OFF);
        if constexpr (TY == kIQ1_S) {
            int* sxs_w = reinterpret_cast<int*>(sm_w + SXS_OFF);
            const size_t idx_blk = (size_t) ibs * (size_t) N_out + (size_t) nc;
            const uint16_t d16 = ld_cs_u16(wbase + total_blk * 48u + idx_blk * 2u);
            const float d_f = __half2float(__ushort_as_half(d16)) * 0.125f;
            const uint4 qh4 = bsoa_ld_cs_v4(wbase + total_blk * 32u + idx_blk * 16u);
            const uint8_t* p_qs = wbase + ((size_t) (ibs * 2) * (size_t) N_out + (size_t) nc) * 16u;
            float sb_acc[MAX_M];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) sb_acc[m] = 0.0f;
#pragma unroll 1
            for (int ch = 0; ch < 2; ++ch) {
                const uint4 qs4 = bsoa_ld_cs_v4(p_qs);
                p_qs += row_step16;
                const uint32_t qh_a = (ch == 0) ? qh4.x : qh4.z;
                const uint32_t qh_b = (ch == 0) ? qh4.y : qh4.w;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const uint32_t q4 = bsoa_u4_word(qs4, sub);
                    const uint32_t qh_w = (sub < 2) ? qh_a : qh_b;
                    const uint32_t qh = (qh_w >> ((sub & 1) * 16)) & 0xFFFFu;
                    const int bias_m = (qh & 0x8000u) ? -9 : -7;
                    const float sc_f = (float) (2 * ((int) ((qh >> 12) & 7u)) + 1);
                    const int sb_idx = ch * 4 + sub;
                    int isum[MAX_M];
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) isum[m] = 0;
#pragma unroll
                    for (int pr = 0; pr < 2; ++pr) {
                        const int il0 = pr * 2, il1 = pr * 2 + 1;
                        const uint32_t gi0 = ((q4 >> (8 * il0)) & 0xFFu) | (((qh >> (3 * il0)) & 7u) << 8);
                        const uint32_t gi1 = ((q4 >> (8 * il1)) & 0xFFu) | (((qh >> (3 * il1)) & 7u) << 8);
                        const uint32_t g32_0 = sm_tab1[(gi0 << REP_SH) | bslot];
                        const uint32_t g32_1 = sm_tab1[(gi1 << REP_SH) | bslot];
                        const uint32_t c0a = g32_0 & 0x03030303u;
                        const uint32_t c1a = (g32_0 >> 4) & 0x03030303u;
                        const uint32_t c0b = g32_1 & 0x03030303u;
                        const uint32_t c1b = (g32_1 >> 4) & 0x03030303u;
                        const int xoff = sb_idx * 8 + pr * 4;
#pragma unroll
                        for (int m = 0; m < MAX_M; ++m) {
                            if (MAX_M == 1 || m < nr) {
                                const int4 xv = *reinterpret_cast<const int4*>(sxq_w + m * 64 + xoff);
                                isum[m] = bsoa_dp4a_u32_s32(c0a, xv.x, isum[m]);
                                isum[m] = bsoa_dp4a_u32_s32(c1a, xv.y, isum[m]);
                                isum[m] = bsoa_dp4a_u32_s32(c0b, xv.z, isum[m]);
                                isum[m] = bsoa_dp4a_u32_s32(c1b, xv.w, isum[m]);
                            }
                        }
                    }
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (MAX_M == 1 || m < nr) {
                            const int exact_dot = (isum[m] << 3) + bias_m * sxs_w[m * 8 + sb_idx];
                            sb_acc[m] = fmaf(sxd_w[m * 8 + sb_idx] * sc_f, (float) exact_dot, sb_acc[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || m < nr) acc[m] = fmaf(d_f, sb_acc[m], acc[m]);
            }
        } else if constexpr (TY == kIQ1_M) {
            int* sxs_w = reinterpret_cast<int*>(sm_w + SXS_OFF);
            const size_t idx_blk = (size_t) ibs * (size_t) N_out + (size_t) nc;
            const uint2 sw = ld_cs_u2(reinterpret_cast<const uint2*>(wbase + total_blk * 48u + idx_blk * 8u));
            const float d_f = bsoa_iq1m_d(sw) * 0.125f;
            const uint4 qh4 = bsoa_ld_cs_v4(wbase + total_blk * 32u + idx_blk * 16u);
            const uint8_t* p_qs = wbase + ((size_t) (ibs * 2) * (size_t) N_out + (size_t) nc) * 16u;
            float sb_acc[MAX_M];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) sb_acc[m] = 0.0f;
#pragma unroll 1
            for (int ch = 0; ch < 2; ++ch) {
                const uint4 qs4 = bsoa_ld_cs_v4(p_qs);
                p_qs += row_step16;
                const uint32_t qh_a = (ch == 0) ? qh4.x : qh4.z;
                const uint32_t qh_b = (ch == 0) ? qh4.y : qh4.w;
                const uint32_t sc_w = (ch == 0) ? sw.x : sw.y;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const uint32_t q4 = bsoa_u4_word(qs4, sub);
                    const uint32_t qh_w = (sub < 2) ? qh_a : qh_b;
                    const uint32_t qh = (qh_w >> ((sub & 1) * 16)) & 0xFFFFu;
                    const uint32_t sc16 = (sub < 2) ? sc_w : (sc_w >> 16);
                    const uint32_t sc_sub = sc16 >> (6 * (sub & 1));
                    const int sb_idx = ch * 4 + sub;
                    int sub_tot[MAX_M];
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) sub_tot[m] = 0;
#pragma unroll
                    for (int pr = 0; pr < 2; ++pr) {
                        const int il0 = pr * 2, il1 = pr * 2 + 1;
                        const uint32_t gi0 = ((q4 >> (8 * il0)) & 0xFFu) | (((qh >> (4 * il0)) & 7u) << 8);
                        const uint32_t gi1 = ((q4 >> (8 * il1)) & 0xFFu) | (((qh >> (4 * il1)) & 7u) << 8);
                        const int bias0 = ((qh >> (4 * il0 + 3)) & 1u) ? -9 : -7;
                        const int bias1 = ((qh >> (4 * il1 + 3)) & 1u) ? -9 : -7;
                        const int sc_i = 2 * (int) ((sc_sub >> (3 * pr)) & 7u) + 1;
                        const uint32_t g32_0 = sm_tab1[(gi0 << REP_SH) | bslot];
                        const uint32_t g32_1 = sm_tab1[(gi1 << REP_SH) | bslot];
                        const uint32_t c0a = g32_0 & 0x03030303u;
                        const uint32_t c1a = (g32_0 >> 4) & 0x03030303u;
                        const uint32_t c0b = g32_1 & 0x03030303u;
                        const uint32_t c1b = (g32_1 >> 4) & 0x03030303u;
                        const int xoff = sb_idx * 8 + pr * 4;
#pragma unroll
                        for (int m = 0; m < MAX_M; ++m) {
                            if (MAX_M == 1 || m < nr) {
                                const int4 xv = *reinterpret_cast<const int4*>(sxq_w + m * 64 + xoff);
                                int isum = bsoa_dp4a_u32_s32(c0a, xv.x, 0);
                                isum = bsoa_dp4a_u32_s32(c1a, xv.y, isum);
                                isum = bsoa_dp4a_u32_s32(c0b, xv.z, isum);
                                isum = bsoa_dp4a_u32_s32(c1b, xv.w, isum);
                                const int2 s8 = *reinterpret_cast<const int2*>(sxs_w + m * 32 + sb_idx * 4 + pr * 2);
                                const int exact_half = (isum << 3) + bias0 * s8.x + bias1 * s8.y;
                                sub_tot[m] += sc_i * exact_half;
                            }
                        }
                    }
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (MAX_M == 1 || m < nr) sb_acc[m] = fmaf(sxd_w[m * 8 + sb_idx], (float) sub_tot[m], sb_acc[m]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || m < nr) acc[m] = fmaf(d_f, sb_acc[m], acc[m]);
            }
        } else if constexpr (TY == kIQ2_XXS) {
            const size_t idx_blk = (size_t) ibs * (size_t) N_out + (size_t) nc;
            const uint16_t d16 = ld_cs_u16(wbase + total_blk * 64u + idx_blk * 2u);
            const float d_f = __half2float(__ushort_as_half(d16)) * 0.125f;
            const uint8_t* p_qs = wbase + ((size_t) (ibs * 4) * (size_t) N_out + (size_t) nc) * 16u;
            float sb_acc[MAX_M];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) sb_acc[m] = 0.0f;
#pragma unroll 1
            for (int ch = 0; ch < 4; ++ch) {
                const uint4 q16 = bsoa_ld_cs_v4(p_qs);
                p_qs += row_step16;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const uint32_t q4 = (sub == 0) ? q16.x : q16.z;
                    const uint32_t aux32 = (sub == 0) ? q16.y : q16.w;
                    const float sc_f = (float) (2 * ((int) (aux32 >> 28)) + 1);
                    const int sb_idx = ch * 2 + sub;
                    int isum[MAX_M];
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) isum[m] = 0;
#pragma unroll
                    for (int pr = 0; pr < 2; ++pr) {
                        const int il0 = pr * 2, il1 = pr * 2 + 1;
                        const uint32_t tslot0 = (((q4 >> (8 * il0)) & 0xFFu) << REP_SH) | bslot;
                        const uint32_t sg0 = ksigns8(aux32 >> (7 * il0));
                        const uint32_t m0_lo = ((sg0 & 15u) * 0x00204081u) & 0x01010101u;
                        const uint32_t m0_hi = (((sg0 >> 4) & 15u) * 0x00204081u) & 0x01010101u;
                        const int w0_lo = (int) ((sm_tab2_lo[tslot0] ^ (m0_lo * 0xFFu)) + m0_lo);
                        const int w0_hi = (int) ((sm_tab2_hi[tslot0] ^ (m0_hi * 0xFFu)) + m0_hi);
                        const uint32_t tslot1 = (((q4 >> (8 * il1)) & 0xFFu) << REP_SH) | bslot;
                        const uint32_t sg1 = ksigns8(aux32 >> (7 * il1));
                        const uint32_t m1_lo = ((sg1 & 15u) * 0x00204081u) & 0x01010101u;
                        const uint32_t m1_hi = (((sg1 >> 4) & 15u) * 0x00204081u) & 0x01010101u;
                        const int w1_lo = (int) ((sm_tab2_lo[tslot1] ^ (m1_lo * 0xFFu)) + m1_lo);
                        const int w1_hi = (int) ((sm_tab2_hi[tslot1] ^ (m1_hi * 0xFFu)) + m1_hi);
                        const int xoff = sb_idx * 8 + pr * 4;
#pragma unroll
                        for (int m = 0; m < MAX_M; ++m) {
                            if (MAX_M == 1 || m < nr) {
                                const int4 xv = *reinterpret_cast<const int4*>(sxq_w + m * 64 + xoff);
                                isum[m] = __dp4a(w0_lo, xv.x, isum[m]);
                                isum[m] = __dp4a(w0_hi, xv.y, isum[m]);
                                isum[m] = __dp4a(w1_lo, xv.z, isum[m]);
                                isum[m] = __dp4a(w1_hi, xv.w, isum[m]);
                            }
                        }
                    }
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (MAX_M == 1 || m < nr) sb_acc[m] = fmaf(sxd_w[m * 8 + sb_idx] * sc_f, (float) isum[m], sb_acc[m]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || m < nr) acc[m] = fmaf(d_f, sb_acc[m], acc[m]);
            }
        } else {   // kIQ2_S: 1024-entry split lo/hi LUT + explicit 8-bit signs + 2x 4-bit half-subblock scales
            const size_t idx_blk = (size_t) ibs * (size_t) N_out + (size_t) nc;
            const uint16_t d16 = ld_cs_u16(wbase + total_blk * 80u + idx_blk * 2u);
            const float d_f = __half2float(__ushort_as_half(d16)) * 0.125f;
            const uint4 qhsc = bsoa_ld_cs_v4(wbase + total_blk * 64u + idx_blk * 16u);
            const uint8_t* p_qs = wbase + ((size_t) (ibs * 4) * (size_t) N_out + (size_t) nc) * 16u;
            float sb_acc[MAX_M];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) sb_acc[m] = 0.0f;
#pragma unroll 1
            for (int ch = 0; ch < 4; ++ch) {
                const uint4 q16 = bsoa_ld_cs_v4(p_qs);
                p_qs += row_step16;
                const uint32_t hs_pair = bsoa_u4_word(qhsc, ch);
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const uint32_t q4  = (sub == 0) ? q16.x : q16.z;
                    const uint32_t sg4 = (sub == 0) ? q16.y : q16.w;
                    const uint32_t hs  = (sub == 0) ? hs_pair : (hs_pair >> 16);
                    const uint32_t qh_sub = hs & 0xFFu;
                    const uint32_t sc_sub = (hs >> 8) & 0xFFu;
                    const int sb_idx = ch * 2 + sub;
                    int sub_tot[MAX_M];
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) sub_tot[m] = 0;
#pragma unroll
                    for (int pr = 0; pr < 2; ++pr) {
                        const int il0 = pr * 2, il1 = pr * 2 + 1;
                        const int sc_i = 2 * (int) ((pr == 0) ? (sc_sub & 15u) : (sc_sub >> 4)) + 1;
                        const uint32_t gi0 = ((q4 >> (8 * il0)) & 0xFFu) | ((qh_sub << (8 - 2 * il0)) & 0x300u);
                        const uint32_t tslot0 = (gi0 << REP_SH) | bslot;
                        const uint32_t sg0 = (sg4 >> (8 * il0)) & 0xFFu;
                        const uint32_t m0_lo = ((sg0 & 15u) * 0x00204081u) & 0x01010101u;
                        const uint32_t m0_hi = (((sg0 >> 4) & 15u) * 0x00204081u) & 0x01010101u;
                        const int w0_lo = (int) ((sm_tab2_lo[tslot0] ^ (m0_lo * 0xFFu)) + m0_lo);
                        const int w0_hi = (int) ((sm_tab2_hi[tslot0] ^ (m0_hi * 0xFFu)) + m0_hi);
                        const uint32_t gi1 = ((q4 >> (8 * il1)) & 0xFFu) | ((qh_sub << (8 - 2 * il1)) & 0x300u);
                        const uint32_t tslot1 = (gi1 << REP_SH) | bslot;
                        const uint32_t sg1 = (sg4 >> (8 * il1)) & 0xFFu;
                        const uint32_t m1_lo = ((sg1 & 15u) * 0x00204081u) & 0x01010101u;
                        const uint32_t m1_hi = (((sg1 >> 4) & 15u) * 0x00204081u) & 0x01010101u;
                        const int w1_lo = (int) ((sm_tab2_lo[tslot1] ^ (m1_lo * 0xFFu)) + m1_lo);
                        const int w1_hi = (int) ((sm_tab2_hi[tslot1] ^ (m1_hi * 0xFFu)) + m1_hi);
                        const int xoff = sb_idx * 8 + pr * 4;
#pragma unroll
                        for (int m = 0; m < MAX_M; ++m) {
                            if (MAX_M == 1 || m < nr) {
                                const int4 xv = *reinterpret_cast<const int4*>(sxq_w + m * 64 + xoff);
                                int isum = __dp4a(w0_lo, xv.x, 0);
                                isum = __dp4a(w0_hi, xv.y, isum);
                                isum = __dp4a(w1_lo, xv.z, isum);
                                isum = __dp4a(w1_hi, xv.w, isum);
                                sub_tot[m] += sc_i * isum;
                            }
                        }
                    }
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (MAX_M == 1 || m < nr) sb_acc[m] = fmaf(sxd_w[m * 8 + sb_idx], (float) sub_tot[m], sb_acc[m]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || m < nr) acc[m] = fmaf(d_f, sb_acc[m], acc[m]);
            }
        }
    };

    const int my_worker = sub_id * (int) gridDim.x + (int) blockIdx.x;
    const int n_workers = (int) gridDim.x * kSub;
    constexpr int kMats = GU ? 2 : 1;

    for (int task = my_worker; task < total_tasks; task += n_workers) {
        const int gi = fast_div_u32(task, nt_div);
        const int tile_x = task - gi * n_tiles;
        const int grp = (bkt_list != nullptr) ? bkt_list[g_off + gi] : gi;

        const uint8_t* blob;
        int m0_g, m1_g;
        if (!bsoa_group_of(a, grp, blob, m0_g, m1_g)) continue;
        const int n_rows = m1_g - m0_g;
        if (n_rows <= 0) continue;

        const int n_own = tile_x * 32 + lane;
        const int nc = min(n_own, N_out - 1);
        const uint8_t* w0 = blob + a.tr[GU ? 0 : 2];
        const uint8_t* w1 = GU ? (blob + a.tr[1]) : nullptr;

        for (int mo = 0; mo < n_rows; mo += MAX_M) {
            const int nr = min(MAX_M, n_rows - mo);
            int s_xr[MAX_M];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || m < nr) {
                    const int e = (a.grp_ptr != nullptr) ? a.grp_ent[m0_g + mo + m] : (m0_g + mo + m);
                    s_xr[m] = GU ? ((a.grp_ptr != nullptr) ? (e >> 3) : 0) : e;
                } else {
                    s_xr[m] = -1;
                }
            }
            float acc_g[MAX_M];
            float acc_u[GU ? MAX_M : 1];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                acc_g[m] = 0.0f;
                if constexpr (GU) acc_u[m] = 0.0f;
            }

            int*   sxq_w = reinterpret_cast<int*>(sm_w + SXQ_OFF);
            float* sxd_w = reinterpret_cast<float*>(sm_w + SXD_OFF);
            int*   sxs_w = kIsIq1 ? reinterpret_cast<int*>(sm_w + SXS_OFF) : nullptr;

#pragma unroll 1
            for (int ibs = swarp; ibs < nb; ibs += SUB_W) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (MAX_M == 1 || m < nr) {
                        const int xr = s_xr[m];
                        const int2 qv = __ldg(reinterpret_cast<const int2*>(xq_in + (size_t) xr * (size_t) K + ibs * 256 + lane * 8));
                        *reinterpret_cast<int2*>(sxq_w + m * 64 + lane * 2) = qv;
                        if (lane < 8) sxd_w[m * 8 + lane] = __ldg(xd_in + (size_t) xr * (size_t) nsb + ibs * 8 + lane);
                        if constexpr (TY == kIQ1_S) {
                            int s8 = __dp4a(0x01010101, qv.x, 0);
                            s8 = __dp4a(0x01010101, qv.y, s8);
                            s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 1);
                            s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 2);
                            if ((lane & 3) == 0) sxs_w[m * 8 + (lane >> 2)] = s8;
                        } else if constexpr (TY == kIQ1_M) {
                            int s8 = __dp4a(0x01010101, qv.x, 0);
                            s8 = __dp4a(0x01010101, qv.y, s8);
                            sxs_w[m * 32 + lane] = s8;
                        }
                    }
                }
                __syncwarp();
                run_iq_sb(w0, ibs, nc, nr, acc_g);
                if constexpr (GU) run_iq_sb(w1, ibs, nc, nr, acc_u);
                __syncwarp();
            }

            if constexpr (SUB_W == 1) {
                if (n_own < N_out) {
                    const float lim = a.limit;
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (MAX_M == 1 || m < nr) {
                            const int ent = (a.grp_ptr != nullptr) ? a.grp_ent[m0_g + mo + m] : (m0_g + mo + m);
                            if constexpr (GU) a.h[(size_t) ent * (size_t) a.n_ff + n_own] = bsoa_swiglu_f(acc_g[m], acc_u[m], lim);
                            else              a.part[(size_t) ent * (size_t) a.n_embd + n_own] = acc_g[m];
                        }
                    }
                }
            } else {
                // Barrier 1: ensure all SUB_W warps finished reading sm_w before rbase reuses sub_slab
                asm volatile("bar.sync %0, %1;" :: "r"(sub_id + 1), "n"(SUB_W * 32));
                float* rbase = reinterpret_cast<float*>(sub_slab);
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (MAX_M == 1 || m < nr) {
                        rbase[((swarp * kMats + 0) * MAX_M + m) * 32 + lane] = acc_g[m];
                        if constexpr (GU) rbase[((swarp * kMats + 1) * MAX_M + m) * 32 + lane] = acc_u[m];
                    }
                }
                // Barrier 2: ensure all SUB_W warps wrote partials to rbase
                asm volatile("bar.sync %0, %1;" :: "r"(sub_id + 1), "n"(SUB_W * 32));
                if (swarp == 0 && n_own < N_out) {
                    const float lim = a.limit;
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (MAX_M == 1 || m < nr) {
                            const int ent = (a.grp_ptr != nullptr) ? a.grp_ent[m0_g + mo + m] : (m0_g + mo + m);
                            float gv = 0.0f;
#pragma unroll
                            for (int w = 0; w < SUB_W; ++w) gv += rbase[((w * kMats + 0) * MAX_M + m) * 32 + lane];
                            if constexpr (GU) {
                                float uv = 0.0f;
#pragma unroll
                                for (int w = 0; w < SUB_W; ++w) uv += rbase[((w * kMats + 1) * MAX_M + m) * 32 + lane];
                                a.h[(size_t) ent * (size_t) a.n_ff + n_own] = bsoa_swiglu_f(gv, uv, lim);
                            } else {
                                a.part[(size_t) ent * (size_t) a.n_embd + n_own] = gv;
                            }
                        }
                    }
                }
                // Barrier 3: ensure swarp 0 finished reading rbase before next mo or next persistent task reuses sub_slab
                asm volatile("bar.sync %0, %1;" :: "r"(sub_id + 1), "n"(SUB_W * 32));
            }
        }
    }
#else
    (void) a; (void) bkt_list; (void) bkt_cnt; (void) bkt_off; (void) groups;
#endif
}

template <int TY, bool GU>
static void cfg_bsoa_one() {
    static const int carve_reg = [] {
        const char* e = std::getenv("DS4_IQ_SMEM_64K");
        return (e != nullptr && std::atoi(e) != 0) ? 50 : cudaSharedmemCarveoutMaxShared;
    }();
    auto carve = [](auto k, int pct = cudaSharedmemCarveoutMaxShared) {
        (void) cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
    };
    auto cfg_dyn = [](auto k, size_t sm) {
        (void) cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
        (void) cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    };
    carve(iq_bsoa_regdirect_kernel<TY, GU, 16, 4>, carve_reg);
    carve(iq_bsoa_regdirect_kernel<TY, GU, 32, 4>, carve_reg);
    carve(iq_bsoa_regdirect_kernel<TY, GU, 64, 3>, carve_reg);
    carve(iq_bsoa_skinny_m8_set_kernel<TY, GU>);
    carve(iq_bsoa_skinny_m8_win_kernel<TY, GU, false>);
    carve(iq_bsoa_skinny_m8_win_kernel<TY, GU, true>);
    carve(iq_bsoa_regdirect_win_kernel<TY, GU, false>);
    carve(iq_bsoa_regdirect_win_kernel<TY, GU, true>);

    constexpr int R64 = (TY == kIQ2_XXS) ? 32 : 8;
    constexpr int R32 = (TY == kIQ2_XXS) ? 16 : 4;
    // MAX_M=1 (64 KiB LUT 1CTA for nb>=5; for IQ2_XXS nb<=4 use 32 KiB 2CTA 32w/SM!)
    cfg_dyn(flute_bsoa_dp4a_kernel<TY, GU, 1, 20, 5, R64, 1>, flute_smem_bytes<TY, GU, 1, 20, 5, R64>());
    if constexpr (TY == kIQ2_XXS) {
        cfg_dyn(flute_bsoa_dp4a_kernel<TY, GU, 1, 16, 4, R32, 2>, flute_smem_bytes<TY, GU, 1, 16, 4, R32>());
        cfg_dyn(flute_bsoa_dp4a_kernel<TY, GU, 1, 16, 1, R32, 2>, flute_smem_bytes<TY, GU, 1, 16, 1, R32>());
    } else {
        cfg_dyn(flute_bsoa_dp4a_kernel<TY, GU, 1, 16, 4, R64, 1>, flute_smem_bytes<TY, GU, 1, 16, 4, R64>());
        cfg_dyn(flute_bsoa_dp4a_kernel<TY, GU, 1, 16, 1, R64, 1>, flute_smem_bytes<TY, GU, 1, 16, 1, R64>());
    }
    // MAX_M=3 (Bucket 1: r in 2..3): Split-K SUB_W=5/4/1 for small/medium T<=32 + 2CTA 12w 32K (24w/SM) for large T>32!
    cfg_dyn(flute_bsoa_dp4a_kernel<TY, GU, 3, 20, 5, R64, 1>, flute_smem_bytes<TY, GU, 3, 20, 5, R64>());
    cfg_dyn(flute_bsoa_dp4a_kernel<TY, GU, 3, 16, 4, R64, 1>, flute_smem_bytes<TY, GU, 3, 16, 4, R64>());
    cfg_dyn(flute_bsoa_dp4a_kernel<TY, GU, 3, 16, 1, R64, 1>, flute_smem_bytes<TY, GU, 3, 16, 1, R64>());
    cfg_dyn(flute_bsoa_dp4a_kernel<TY, GU, 3, 12, 1, R32, 2>, flute_smem_bytes<TY, GU, 3, 12, 1, R32>());
}

static void cfg_bsoa_all() {
    cfg_bsoa_one<kIQ1_S, true>();
    cfg_bsoa_one<kIQ1_S, false>();
    cfg_bsoa_one<kIQ1_M, true>();
    cfg_bsoa_one<kIQ1_M, false>();
    cfg_bsoa_one<kIQ2_XXS, true>();
    cfg_bsoa_one<kIQ2_XXS, false>();
    cfg_bsoa_one<kIQ2_S, true>();
    cfg_bsoa_one<kIQ2_S, false>();
    (void) cudaGetLastError();
}

template <int TY, bool GU, int MAX_M>
static void launch_flute_splitk(const Args& a, const int* bkt_list, const int* bkt_cnt, const int* bkt_off,
                                int groups, int nb, int N, cudaStream_t s) {
    constexpr int R64 = (TY == kIQ2_XXS) ? 32 : 8;
    constexpr int R32 = (TY == kIQ2_XXS) ? 16 : 4;
    const int n_tiles = (N + 31) >> 5;
    const FastDiv nt_div = make_fast_div(n_tiles);
    if constexpr (MAX_M == 1 && TY == kIQ2_XXS) {
        if (nb % 4 == 0 && (groups >= 16 || nb == 4)) {
            constexpr size_t sm = flute_smem_bytes<TY, GU, 1, 16, 4, R32>();
            const int gr = std::min(160, std::max(1, groups * n_tiles));
            strata_ds4_launch(flute_bsoa_dp4a_kernel<TY, GU, 1, 16, 4, R32, 2>, (unsigned) gr, 16 * 32, sm, s,
                              a, bkt_list, bkt_cnt, bkt_off, groups, nt_div);
            return;
        }
    }
    if (nb >= 5 && (nb % 5 == 0 || nb >= 9)) {
        constexpr size_t sm = flute_smem_bytes<TY, GU, MAX_M, 20, 5, R64>();
        const int gr = std::min(80, std::max(1, groups * n_tiles));
        strata_ds4_launch(flute_bsoa_dp4a_kernel<TY, GU, MAX_M, 20, 5, R64, 1>, (unsigned) gr, 20 * 32, sm, s,
                          a, bkt_list, bkt_cnt, bkt_off, groups, nt_div);
    } else if (nb % 4 == 0) {
        if constexpr (MAX_M == 1 && TY == kIQ2_XXS) {
            constexpr size_t sm = flute_smem_bytes<TY, GU, 1, 16, 4, R32>();
            const int gr = std::min(160, std::max(1, groups * n_tiles));
            strata_ds4_launch(flute_bsoa_dp4a_kernel<TY, GU, 1, 16, 4, R32, 2>, (unsigned) gr, 16 * 32, sm, s,
                              a, bkt_list, bkt_cnt, bkt_off, groups, nt_div);
        } else {
            constexpr size_t sm = flute_smem_bytes<TY, GU, MAX_M, 16, 4, R64>();
            const int gr = std::min(80, std::max(1, groups * n_tiles));
            strata_ds4_launch(flute_bsoa_dp4a_kernel<TY, GU, MAX_M, 16, 4, R64, 1>, (unsigned) gr, 16 * 32, sm, s,
                              a, bkt_list, bkt_cnt, bkt_off, groups, nt_div);
        }
    } else {
        if constexpr (MAX_M == 1 && TY == kIQ2_XXS) {
            constexpr size_t sm = flute_smem_bytes<TY, GU, 1, 16, 1, R32>();
            const int gr = std::min(160, std::max(1, groups * n_tiles));
            strata_ds4_launch(flute_bsoa_dp4a_kernel<TY, GU, 1, 16, 1, R32, 2>, (unsigned) gr, 16 * 32, sm, s,
                              a, bkt_list, bkt_cnt, bkt_off, groups, nt_div);
        } else {
            constexpr size_t sm = flute_smem_bytes<TY, GU, MAX_M, 16, 1, R64>();
            const int gr = std::min(80, std::max(1, groups * n_tiles));
            strata_ds4_launch(flute_bsoa_dp4a_kernel<TY, GU, MAX_M, 16, 1, R64, 1>, (unsigned) gr, 16 * 32, sm, s,
                              a, bkt_list, bkt_cnt, bkt_off, groups, nt_div);
        }
    }
}

template <int TY, bool GU>
static void dispatch_bsoa_decode_t(const Args& a, int groups, int ne_max, int dev, cudaStream_t s) {
    const int K = GU ? a.n_embd : a.n_ff;
    const int N = GU ? a.n_ff : a.n_embd;
    const int nb = K >> 8;
    const bool has_q8 = GU ? (a.xq != nullptr && a.xd != nullptr) : (a.hq != nullptr && a.hd != nullptr);
    const int gx = (N + (GU ? 63 : 127)) / (GU ? 64 : 128);

    // Fast path: B=1 (moe_gate_up / moe_down or win_experts T=1) -> direct FLUTE M=1 with ZERO bucketing overhead!
    if (has_q8 && (ne_max <= 1 || a.grp_ptr == nullptr)) {
        launch_flute_splitk<TY, GU, 1>(a, nullptr, nullptr, nullptr, groups, nb, N, s);
        return;
    }

    // Dynamic 4-bucket per-group routing for win_experts (ne_max >= 2):
    //   Bucket 0 (r==1)   -> FLUTE M=1 Split-K (SUB_W=5/4/1)
    //   Bucket 1 (r==2..3)-> FLUTE M=3 Split-K (SUB_W=5/4/1 -- saturates all 80 SMs even on 1 hot group!)
    //   Bucket 2 (r==4..8)-> skinny_m8_win (persistent OCC=4)
    //   Bucket 3 (r>=9)   -> regdirect_win<BM=16> (persistent OCC=3/4)
    if (a.grp_ptr != nullptr) {
        DevState& ds = g_dev[dev];
        const unsigned sl = ds.slot.fetch_add(1u, std::memory_order_relaxed) % (unsigned) kRingSlots;
        int* buf = reinterpret_cast<int*>(ds.d_ring + (size_t) sl * kMaxTiles);
        const int max_g = std::min(groups, 4080);
        // Wave S43-A: Activate BM=16 HMMA.884 Tensor Cores at DS4_BSOA_M16_MIN (default 16 vs old 48),
        // honor a.h16_io on regdirect_win, and retain 20-warp Split-K on Bucket 1 (r=2..3) at ne_max>32!
        const bool use_m16 = strata::ds4::s43::should_use_bsoa_m16(ne_max, strata::ds4::s43::bsoa_m16_min());
        const int bflags = (has_q8 ? 0 : 1) | (use_m16 ? 2 : 0);
        strata_ds4_launch(build_win_buckets_kernel, dim3(1u), 32u, 0, s,
                          a.grp_start, a.n_groups, max_g, bflags, buf);
        const int* bkt_list = buf + 16;

        if (has_q8) {
            launch_flute_splitk<TY, GU, 1>(a, bkt_list, buf + 0, buf + 4, max_g, nb, N, s);
            if (ne_max >= 2) {
                if (!strata::ds4::s43::should_use_bkt1_splitk(ne_max, strata::ds4::s43::bsoa_bkt1_splitk_always())) {
                    constexpr int R32 = (TY == kIQ2_XXS) ? 16 : 4;
                    constexpr size_t sm3 = flute_smem_bytes<TY, GU, 3, 12, 1, R32>();
                    const int n_tiles = (N + 31) >> 5;
                    const int gr3 = std::min(160, std::max(1, max_g * n_tiles));
                    strata_ds4_launch(flute_bsoa_dp4a_kernel<TY, GU, 3, 12, 1, R32, 2>, (unsigned) gr3, 12 * 32, sm3, s,
                                      a, bkt_list, buf + 1, buf + 5, max_g, make_fast_div(n_tiles));
                } else {
                    launch_flute_splitk<TY, GU, 3>(a, bkt_list, buf + 1, buf + 5, max_g, nb, N, s);
                }
            }
        }
        const FastDiv gx_div = make_fast_div(gx);
        if (!has_q8 || ne_max >= 4) {
            // Wave S57-B: Pigeonhole upper bound on active groups with r>=4 (eliminates empty CTA dispatches at T=4..8!)
            const int max_b2 = strata::ds4::s57::max_groups_with_min_rows(max_g, ne_max, 4, has_q8);
            const int gr_m8 = std::min(GU ? 320 : 400, std::max(1, max_b2 * gx));
            if (a.h16_io)
                strata_ds4_launch(iq_bsoa_skinny_m8_win_kernel<TY, GU, true>, (unsigned) gr_m8, 128, 0, s,
                                  a, bkt_list, buf + 2, buf + 6, max_g, gx_div);
            else
                strata_ds4_launch(iq_bsoa_skinny_m8_win_kernel<TY, GU, false>, (unsigned) gr_m8, 128, 0, s,
                                  a, bkt_list, buf + 2, buf + 6, max_g, gx_div);
        }
        if (use_m16) {
            const int max_b3 = strata::ds4::s57::max_groups_with_min_rows(max_g, ne_max, 9, has_q8);
            const int gr_m16 = std::min(GU ? 240 : 320, std::max(1, max_b3 * gx));
            if (a.h16_io)
                strata_ds4_launch(iq_bsoa_regdirect_win_kernel<TY, GU, true>, (unsigned) gr_m16, 128, 0, s,
                                  a, bkt_list, buf + 3, buf + 7, max_g, gx_div);
            else
                strata_ds4_launch(iq_bsoa_regdirect_win_kernel<TY, GU, false>, (unsigned) gr_m16, 128, 0, s,
                                  a, bkt_list, buf + 3, buf + 7, max_g, gx_div);
        }
        return;
    }

    const FastDiv gx_div = make_fast_div(gx);
    const int gr_m8 = std::min(GU ? 320 : 400, std::max(1, groups * gx));
    if (a.h16_io)
        strata_ds4_launch(iq_bsoa_skinny_m8_win_kernel<TY, GU, true>, (unsigned) gr_m8, 128, 0, s,
                          a, nullptr, nullptr, nullptr, groups, gx_div);
    else
        strata_ds4_launch(iq_bsoa_skinny_m8_win_kernel<TY, GU, false>, (unsigned) gr_m8, 128, 0, s,
                          a, nullptr, nullptr, nullptr, groups, gx_div);
}

template <bool GU>
bool try_launch_bsoa_decode(const Args& a, int groups, int ne_max, cudaStream_t s) {
    const bool is_bsoa = GU ? ((a.bsoa & 3) == 3) : ((a.bsoa & 4) != 0);
    if (!is_bsoa) return false;
    const int ty = GU ? a.tg : a.td;
    if (ty != kIQ1_S && ty != kIQ1_M && ty != kIQ2_XXS && ty != kIQ2_S) return false;
    const int K = GU ? a.n_embd : a.n_ff;
    const int N = GU ? a.n_ff : a.n_embd;
    if (K % 256 != 0 || N % 64 != 0 || groups <= 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !dev_ready(dev, s)) return false;
    if (ty == kIQ1_S)        dispatch_bsoa_decode_t<kIQ1_S, GU>(a, groups, ne_max, dev, s);
    else if (ty == kIQ1_M)   dispatch_bsoa_decode_t<kIQ1_M, GU>(a, groups, ne_max, dev, s);
    else if (ty == kIQ2_XXS) dispatch_bsoa_decode_t<kIQ2_XXS, GU>(a, groups, ne_max, dev, s);
    else                     dispatch_bsoa_decode_t<kIQ2_S, GU>(a, groups, ne_max, dev, s);
    return true;
}

// Block-SoA f16_rows kernel for fat_gu / fat_dn (0-ULP bit-exact match to AoS f16_rows_kernel!)
template <int TY>
__global__ void __launch_bounds__(256)
f16_rows_bsoa_kernel(const uint8_t* __restrict__ w, int k, int n, uint16_t* __restrict__ dst, int ldd) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    constexpr bool kIsIq1 = (TY == kIQ1_S || TY == kIQ1_M);
    const int nb = k >> 8;
    const size_t nblk_tot = (size_t) nb * (size_t) n;
    const uint8_t*  soa_qs = w;
    const uint8_t*  soa_qh = kIsIq1 ? (w + nblk_tot * 32u)
                                    : ((TY == kIQ2_S) ? (w + nblk_tot * 64u) : nullptr);
    const uint16_t* soa_d  = (TY == kIQ1_M)
                                 ? nullptr
                                 : reinterpret_cast<const uint16_t*>(
                                       w + nblk_tot * (TY == kIQ1_S ? 48u : (TY == kIQ2_XXS ? 64u : 80u)));
    const uint2*    soa_sc = (TY == kIQ1_M) ? reinterpret_cast<const uint2*>(w + nblk_tot * 48u) : nullptr;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < nblk_tot; idx += (size_t) gridDim.x * blockDim.x) {
        const size_t ibs = idx / (size_t) n;
        const size_t nr  = idx - ibs * (size_t) n;
        uint16_t* out_row = dst + nr * (size_t) ldd + ibs * 256u;
        if constexpr (TY == kIQ1_S) {
            const float d_f = __half2float(__ushort_as_half(ld_cs_u16(reinterpret_cast<const uint8_t*>(soa_d + idx))));
            const uint4 qs0 = bsoa_ld_cs_v4(soa_qs + ((ibs * 2u + 0u) * (size_t) n + nr) * 16u);
            const uint4 qs1 = bsoa_ld_cs_v4(soa_qs + ((ibs * 2u + 1u) * (size_t) n + nr) * 16u);
            const uint4 qh4 = bsoa_ld_cs_v4(soa_qh + idx * 16u);
#pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                const uint32_t qh_pair = bsoa_u4_word(qh4, ch);
                const uint4 qs_half = (ch < 2) ? qs0 : qs1;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const uint32_t qh = (sub == 0) ? (qh_pair & 0xFFFFu) : (qh_pair >> 16);
                    const uint32_t qs_w = bsoa_u4_word(qs_half, (ch & 1) * 2 + sub);
                    const float d_sub = d_f * (float) (2 * (int) ((qh >> 12) & 7u) + 1);
                    const bool neg = (qh & 0x8000u) != 0;
                    const __half2 dh2 = __float2half2_rn(d_sub);
#pragma unroll
                    for (int il = 0; il < 4; ++il) {
                        const uint32_t gi = ((qs_w >> (8 * il)) & 0xFFu) | (((qh >> (3 * il)) & 7u) << 8);
                        const uint4 h4 = iq1_u16_to_u4(__ldg(&g_iq1s_u16[gi]), neg, dh2);
                        *reinterpret_cast<uint4*>(out_row + ch * 64 + sub * 32 + il * 8) = h4;
                    }
                }
            }
        } else if constexpr (TY == kIQ1_M) {
            const uint2 sw  = ld_cs_u2(soa_sc + idx);
            const float d_f = bsoa_iq1m_d(sw);
            const uint4 qs0 = bsoa_ld_cs_v4(soa_qs + ((ibs * 2u + 0u) * (size_t) n + nr) * 16u);
            const uint4 qs1 = bsoa_ld_cs_v4(soa_qs + ((ibs * 2u + 1u) * (size_t) n + nr) * 16u);
            const uint4 qh4 = bsoa_ld_cs_v4(soa_qh + idx * 16u);
#pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                const uint32_t qh_pair = bsoa_u4_word(qh4, ch);
                const uint4 qs_half = (ch < 2) ? qs0 : qs1;
                const uint32_t sc_w = (ch < 2) ? sw.x : sw.y;
                const uint32_t sc_ch = (ch & 1) ? (sc_w >> 16) : sc_w;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const uint32_t qh = (sub == 0) ? (qh_pair & 0xFFFFu) : (qh_pair >> 16);
                    const uint32_t qs_w = bsoa_u4_word(qs_half, (ch & 1) * 2 + sub);
                    const uint32_t sc_sub = sc_ch >> (6 * sub);
                    const __half2 dh2_lo = __float2half2_rn(d_f * (float) (2 * (int) (sc_sub & 7u) + 1));
                    const __half2 dh2_hi = __float2half2_rn(d_f * (float) (2 * (int) ((sc_sub >> 3) & 7u) + 1));
#pragma unroll
                    for (int il = 0; il < 4; ++il) {
                        const uint32_t gi = ((qs_w >> (8 * il)) & 0xFFu) | (((qh >> (4 * il)) & 7u) << 8);
                        const bool neg = ((qh >> (4 * il + 3)) & 1u) != 0;
                        const uint4 h4 = iq1_u16_to_u4(__ldg(&g_iq1s_u16[gi]), neg, (il < 2) ? dh2_lo : dh2_hi);
                        *reinterpret_cast<uint4*>(out_row + ch * 64 + sub * 32 + il * 8) = h4;
                    }
                }
            }
        } else if constexpr (TY == kIQ2_XXS) {
            const float d_f = __half2float(__ushort_as_half(ld_cs_u16(reinterpret_cast<const uint8_t*>(soa_d + idx))));
            const float d_sc = d_f * 0.25f;
#pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                const uint4 q16 = bsoa_ld_cs_v4(soa_qs + ((ibs * 4u + (size_t) ch) * (size_t) n + nr) * 16u);
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const uint32_t q4 = (sub == 0) ? q16.x : q16.z;
                    const uint32_t aux32 = (sub == 0) ? q16.y : q16.w;
                    const float sc = __uint_as_float(0x4b000000u | (aux32 >> 28)) - 8388607.5f;
                    const __half2 dh2 = __float2half2_rn(d_sc * sc);
#pragma unroll
                    for (int il = 0; il < 4; ++il) {
                        const uint32_t gidx = (q4 >> (8 * il)) & 0xFFu;
                        const uint32_t idx7 = (aux32 >> (7 * il)) & 127u;
                        const uint4 h4 = bsoa_apply_iq2_popc_scale(bsoa_unpack_iq2_0x6400(__ldg(&g_iq2xxs_u64[gidx])), idx7, dh2);
                        *reinterpret_cast<uint4*>(out_row + ch * 64 + sub * 32 + il * 8) = h4;
                    }
                }
            }
        } else {
            const float d_f = __half2float(__ushort_as_half(ld_cs_u16(reinterpret_cast<const uint8_t*>(soa_d + idx))));
            const float d_sc = d_f * 0.25f;
            const uint4 qhsc = bsoa_ld_cs_v4(soa_qh + idx * 16u);
#pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                const uint4 q16 = bsoa_ld_cs_v4(soa_qs + ((ibs * 4u + (size_t) ch) * (size_t) n + nr) * 16u);
                const uint32_t hs_pair = bsoa_u4_word(qhsc, ch);
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const uint32_t q4  = (sub == 0) ? q16.x : q16.z;
                    const uint32_t sg4 = (sub == 0) ? q16.y : q16.w;
                    const uint32_t hs  = (sub == 0) ? hs_pair : (hs_pair >> 16);
                    const uint32_t qh_sub = hs & 0xFFu;
                    const uint32_t sc_sub = (hs >> 8) & 0xFFu;
                    const float sc_lo = __uint_as_float(0x4b000000u | (sc_sub & 15u)) - 8388607.5f;
                    const float sc_hi = __uint_as_float(0x4b000000u | (sc_sub >> 4))  - 8388607.5f;
                    const __half2 dh2_lo = __float2half2_rn(d_sc * sc_lo);
                    const __half2 dh2_hi = __float2half2_rn(d_sc * sc_hi);
#pragma unroll
                    for (int il = 0; il < 4; ++il) {
                        const uint32_t gidx = ((q4 >> (8 * il)) & 0xFFu) | ((qh_sub << (8 - 2 * il)) & 0x300u);
                        const uint32_t s8   = (sg4 >> (8 * il)) & 0xFFu;
                        const uint4 h4 = bsoa_apply_iq2_s8_scale(bsoa_unpack_iq2_0x6400(__ldg(&g_iq2s_u64[gidx])), s8,
                                                                 (il < 2) ? dh2_lo : dh2_hi);
                        *reinterpret_cast<uint4*>(out_row + ch * 64 + sub * 32 + il * 8) = h4;
                    }
                }
            }
        }
    }
#else
    (void) w; (void) k; (void) n; (void) dst; (void) ldd;
#endif
}

static bool try_launch_bsoa_f16_rows(int type, const uint8_t* w, int k, int n, uint16_t* dst, int ldd, cudaStream_t s) {
    if (type != kIQ1_S && type != kIQ1_M && type != kIQ2_XXS && type != kIQ2_S) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !dev_ready(dev, s)) return false;
    const size_t total = (size_t) (k >> 8) * (size_t) n;
    const unsigned blocks = (unsigned) std::max<size_t>(1u, std::min<size_t>(4096u, (total + 255u) / 256u));
    if (type == kIQ1_S)        strata_ds4_launch(f16_rows_bsoa_kernel<kIQ1_S>, blocks, 256, 0, s, w, k, n, dst, ldd);
    else if (type == kIQ1_M)   strata_ds4_launch(f16_rows_bsoa_kernel<kIQ1_M>, blocks, 256, 0, s, w, k, n, dst, ldd);
    else if (type == kIQ2_XXS) strata_ds4_launch(f16_rows_bsoa_kernel<kIQ2_XXS>, blocks, 256, 0, s, w, k, n, dst, ldd);
    else                       strata_ds4_launch(f16_rows_bsoa_kernel<kIQ2_S>, blocks, 256, 0, s, w, k, n, dst, ldd);
    return cudaGetLastError() == cudaSuccess;
}

}   // namespace v100_moe
#endif


// ---------------------------------------------------------------- Volta sm_70+ BK=128 SMEM-LUT IQ1_S / IQ1_M WMMA (DS4_IQ1S_WMMA=1)
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
namespace iq1_wmma {

static int mode() {
    static const int m = [] {
        const char* e = std::getenv("DS4_IQ1S_WMMA");
        return (e != nullptr && *e) ? std::atoi(e) : 0;
    }();
    return m;
}
static bool enabled() { return mode() > 0; }

// Exact zero-cancellation 0x4400 + HSUB2(5.0) + HFMA2(dl, +-0.125*dl) FP16x2 decode (0-ULP weight parity!)
__device__ __forceinline__ uint4 iq1_8_to_u4(uint32_t g, __half2 dl_h2, __half2 delta_h2) {
    const __half2 c5 = __float2half2_rn(5.0f);
    const uint32_t t01 = __byte_perm(g, 0, 0x1404);
    const uint32_t t23 = __byte_perm(g, 0, 0x3424);
    const uint32_t u0 = (t01 & 0x03000300u) | 0x44004400u;
    const uint32_t u1 = (t23 & 0x03000300u) | 0x44004400u;
    const uint32_t u2 = ((t01 >> 4) & 0x03000300u) | 0x44004400u;
    const uint32_t u3 = ((t23 >> 4) & 0x03000300u) | 0x44004400u;
    const __half2 h0 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u0), c5), dl_h2, delta_h2);
    const __half2 h1 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u1), c5), dl_h2, delta_h2);
    const __half2 h2 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u2), c5), dl_h2, delta_h2);
    const __half2 h3 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u3), c5), dl_h2, delta_h2);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

static constexpr size_t smem_bytes(int bm) {
    return 8192u + (size_t) ((bm + 64) * 136 * 2) + (size_t) bm * sizeof(int);
}

// Unified 0-spill Volta sm_70+ BK=128 BN=64 8-KiB-SMEM-LUT IQ1_S / IQ1_M WMMA kernel (2 CTAs/SM in 96 KiB SMEM).
// Supports both compacted h_bounds tile list (tiles != nullptr, zero empty CTAs) and dense grid fallback.
template <bool IS_M, bool GU, int BM>
__global__ void __launch_bounds__(kThreads, 2) iq1_bk128_kernel(
    const SetArgs a, const int2* __restrict__ tiles, int n_m_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    constexpr int BN = 64, BK = 128, LD = 136;
    constexpr int WM = (BM == 32) ? 2 : 4;
    constexpr int WN = 8 / WM;
    constexpr int N_FRAGS = (BN / 16) / WN;
    constexpr size_t kBlkBytes = IS_M ? 56 : 50;

    extern __shared__ __align__(16) unsigned char sm_raw[];
    uint32_t* tab = reinterpret_cast<uint32_t*>(sm_raw);
    __half* sx = reinterpret_cast<__half*>(tab + 2048);
    __half* sw = sx + BM * LD;
    int* src = reinterpret_cast<int*>(sw + BN * LD);

    int e, row_off;
    if (tiles != nullptr) {
        const int2 tl = tiles[blockIdx.y];
        e = tl.x;
        row_off = tl.y;
    } else {
        e = (int) blockIdx.y / n_m_tiles;
        row_off = ((int) blockIdx.y % n_m_tiles) * BM;
    }
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int tot_r = hi - lo;
    if (tot_r <= a.skip_le || (a.skip_ge > 0 && tot_r >= a.skip_ge)) return;
    const int r0 = lo + row_off;
    if (r0 >= hi) return;

    const int tid = (int) threadIdx.x, warp = tid >> 5;
    const int nr = min(BM, hi - r0);
    const int c0 = (int) blockIdx.x * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const uint8_t* w0_base = blob + a.tr[GU ? 0 : 2];
    const uint8_t* w1_base = GU ? (blob + a.tr[1]) : nullptr;
    const int K = GU ? a.n_embd : a.n_ff;
    const size_t rb = (size_t) (K / 256) * kBlkBytes;
    const uint16_t* x16 = GU ? a.xf16 : a.xh;

    // Load 8 KiB iq1s_grid_gpu into SMEM (512 uint4 -> 2 per thread)
    {
        const uint4* src_t = reinterpret_cast<const uint4*>(iq1s_grid_gpu);
        uint4* dst_t = reinterpret_cast<uint4*>(tab);
        dst_t[tid] = src_t[tid];
        dst_t[tid + 256] = src_t[tid + 256];
    }
    if constexpr (GU) {
        if (tid < BM) src[tid] = tid < nr ? a.idx[r0 + tid] : -1;
    }
    __syncthreads();

    const int wm_id = warp / WN, wn_id = warp % WN;
    wm::fragment<wm::accumulator, 16, 16, 16, float> fg[N_FRAGS], fu[GU ? N_FRAGS : 1];
#pragma unroll
    for (int f = 0; f < N_FRAGS; ++f) {
        wm::fill_fragment(fg[f], 0.0f);
        if constexpr (GU) wm::fill_fragment(fu[f], 0.0f);
    }

    // 256 threads = 64 rows x 4 sub-blocks -> exact 1 sub-block (32 weights) per thread
    const int wr = tid >> 2, sb4 = tid & 3;
    const uint8_t* w0_row = w0_base + (size_t) (c0 + wr) * rb;
    const uint8_t* w1_row = GU ? (w1_base + (size_t) (c0 + wr) * rb) : nullptr;
    const int xr_base = tid >> 4, xc8 = tid & 15;
    constexpr int X_PASSES = BM / 16;

    // Wave S27.2: Hoist IQ1_M/IQ1_S block scale loads once per 256-elem blk (3x fewer global scale loads),
    // precompute FP16 dl/delta outside the 4-way loop using bit-exact IEEE-754 sign-bit XOR, and __ldg(x16).
    auto flip_h2_sign = [](__half2 h) -> __half2 {
        const uint32_t u = (*reinterpret_cast<const uint32_t*>(&h)) ^ 0x80008000u;
        return *reinterpret_cast<const __half2*>(&u);
    };
    auto unpack_one = [&](const uint8_t* b, int ib, float d_blk, uint32_t sc_w0, uint32_t sc_w1) {
        __half* dst = sw + wr * LD + sb4 * 32;
        if constexpr (!IS_M) {
            const uint32_t qs4 = ld2_cs(b + 2 + 4 * ib);
            const uint16_t qh = ld_cs_u16(b + 34 + 2 * ib);
            const float dl = d_blk * (float) (2 * (int) ((qh >> 12) & 7u) + 1);
            const bool neg = (qh & 0x8000u) != 0;
            const __half2 dl_h2 = __float2half2_rn(dl);
            const __half2 delta_pos = __float2half2_rn(dl * 0.125f);
            const __half2 delta_h2 = neg ? flip_h2_sign(delta_pos) : delta_pos;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t g = tab[((qs4 >> (8 * l)) & 255u) | (((qh >> (3 * l)) & 7u) << 8)];
                *reinterpret_cast<uint4*>(dst + l * 8) = iq1_8_to_u4(g, dl_h2, delta_h2);
            }
        } else {
            const uint32_t qs4 = ld2_cs(b + 4 * ib);
            const uint16_t qh = ld_cs_u16(b + 32 + 2 * ib);
            const uint32_t sc_pair = (ib >= 4) ? sc_w1 : sc_w0;
            const uint16_t sc16 = (uint16_t) (((ib >> 1) & 1) ? (sc_pair >> 16) : (sc_pair & 0xffffu));
            const int sc0 = (ib & 1) ? ((sc16 >> 6) & 7) : (sc16 & 7);
            const int sc1 = (ib & 1) ? ((sc16 >> 9) & 7) : ((sc16 >> 3) & 7);
            const float dl0 = d_blk * (float) (2 * sc0 + 1);
            const float dl1 = d_blk * (float) (2 * sc1 + 1);
            const __half2 dl0_h2 = __float2half2_rn(dl0);
            const __half2 dl1_h2 = __float2half2_rn(dl1);
            const __half2 dp0_h2 = __float2half2_rn(dl0 * 0.125f);
            const __half2 dp1_h2 = __float2half2_rn(dl1 * 0.125f);
            const __half2 dn0_h2 = flip_h2_sign(dp0_h2);
            const __half2 dn1_h2 = flip_h2_sign(dp1_h2);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const bool neg = ((qh >> (4 * l + 3)) & 1u) != 0;
                const __half2 dl_h2 = (l < 2) ? dl0_h2 : dl1_h2;
                const __half2 delta_h2 = (l < 2) ? (neg ? dn0_h2 : dp0_h2) : (neg ? dn1_h2 : dp1_h2);
                const uint32_t g = tab[((qs4 >> (8 * l)) & 255u) | (((qh >> (4 * l)) & 7u) << 8)];
                *reinterpret_cast<uint4*>(dst + l * 8) = iq1_8_to_u4(g, dl_h2, delta_h2);
            }
        }
    };

    const int nblk = K / 256;
    for (int blk = 0; blk < nblk; ++blk) {
        const uint8_t* b0 = w0_row + (size_t) blk * kBlkBytes;
        const uint8_t* b1 = GU ? (w1_row + (size_t) blk * kBlkBytes) : nullptr;
        uint32_t sc0_w0 = 0u, sc0_w1 = 0u, sc1_w0 = 0u, sc1_w1 = 0u;
        float d0_blk = 0.0f, d1_blk = 0.0f;
        if constexpr (!IS_M) {
            d0_blk = h2f_cs(b0);
            if constexpr (GU) d1_blk = h2f_cs(b1);
        } else {
            sc0_w0 = ld2_cs(b0 + 48);
            sc0_w1 = ld2_cs(b0 + 52);
            const uint16_t d0_u16 = (uint16_t) (((sc0_w0 >> 12) & 0x000fu) | ((sc0_w0 >> 24) & 0x00f0u) |
                                                ((sc0_w1 >> 4) & 0x0f00u) | ((sc0_w1 >> 16) & 0xf000u));
            d0_blk = __half2float(__ushort_as_half(d0_u16));
            if constexpr (GU) {
                sc1_w0 = ld2_cs(b1 + 48);
                sc1_w1 = ld2_cs(b1 + 52);
                const uint16_t d1_u16 = (uint16_t) (((sc1_w0 >> 12) & 0x000fu) | ((sc1_w0 >> 24) & 0x00f0u) |
                                                    ((sc1_w1 >> 4) & 0x0f00u) | ((sc1_w1 >> 16) & 0xf000u));
                d1_blk = __half2float(__ushort_as_half(d1_u16));
            }
        }
#pragma unroll 1
        for (int hb = 0; hb < 2; ++hb) {
            const int k0 = blk * 256 + hb * 128;
            const int ib = hb * 4 + sb4;
#pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                const int rr = xr_base + p * 16;
                const int sr = GU ? src[rr] : (rr < nr ? (r0 + rr) : -1);
                *reinterpret_cast<uint4*>(sx + rr * LD + xc8 * 8) =
                    (sr >= 0) ? __ldg(reinterpret_cast<const uint4*>(x16 + (size_t) sr * a.ldx + k0 + xc8 * 8))
                              : make_uint4(0u, 0u, 0u, 0u);
            }
            unpack_one(b0, ib, d0_blk, sc0_w0, sc0_w1);
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
                wm::load_matrix_sync(fa, sx + wm_id * 16 * LD + kk, LD);
#pragma unroll
                for (int f = 0; f < N_FRAGS; ++f) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
                    wm::load_matrix_sync(fb, sw + (wn_id * N_FRAGS + f) * 16 * LD + kk, LD);
                    wm::mma_sync(fg[f], fa, fb, fg[f]);
                }
            }
            __syncthreads();
            if constexpr (GU) {
                unpack_one(b1, ib, d1_blk, sc1_w0, sc1_w1);
                __syncthreads();
#pragma unroll
                for (int kk = 0; kk < BK; kk += 16) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
                    wm::load_matrix_sync(fa, sx + wm_id * 16 * LD + kk, LD);
#pragma unroll
                    for (int f = 0; f < N_FRAGS; ++f) {
                        wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
                        wm::load_matrix_sync(fb, sw + (wn_id * N_FRAGS + f) * 16 * LD + kk, LD);
                        wm::mma_sync(fu[f], fa, fb, fu[f]);
                    }
                }
                __syncthreads();
            }
        }
    }

    float* wbuf_g = reinterpret_cast<float*>(sm_raw) + warp * (GU ? 512 : 256);
    float* wbuf_u = GU ? (wbuf_g + 256) : nullptr;
    const int lane = tid & 31;
#pragma unroll
    for (int f = 0; f < N_FRAGS; ++f) {
        wm::store_matrix_sync(wbuf_g, fg[f], 16, wm::mem_row_major);
        if constexpr (GU) wm::store_matrix_sync(wbuf_u, fu[f], 16, wm::mem_row_major);
        __syncwarp();
        const int r0_w = wm_id * 16, c0_w = c0 + (wn_id * N_FRAGS + f) * 16;
#pragma unroll
        for (int i = lane; i < 256; i += 32) {
            const int r = r0_w + (i >> 4), c = c0_w + (i & 15);
            if (r < nr) {
                const size_t lr = (size_t) (r0 + r);
                if constexpr (GU)
                    a.h[lr * a.ldo + c] = __half_as_ushort(__float2half_rn(swiglu(wbuf_g[i], wbuf_u[i], a.limit)));
                else
                    a.y[lr * a.ldo + c] = wbuf_g[i];
            }
        }
        __syncwarp();
    }
#else
    (void) a; (void) tiles; (void) n_m_tiles;
#endif
}

static std::atomic<uint64_t> g_checked{0}, g_ready{0};

static bool dev_ready(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= 64) return false;
    const uint64_t bit = 1ull << dev;
    if ((g_checked.load(std::memory_order_acquire) & bit) != 0)
        return (g_ready.load(std::memory_order_acquire) & bit) != 0;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
        auto cfg = [&](auto kfn, int bm) -> bool {
            if (cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_bytes(bm)) != cudaSuccess)
                return false;
            (void) cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            return true;
        };
        bool ok = (p.major >= 7) &&
                  cfg(iq1_bk128_kernel<false, true, 32>, 32) && cfg(iq1_bk128_kernel<false, true, 64>, 64) &&
                  cfg(iq1_bk128_kernel<false, false, 32>, 32) && cfg(iq1_bk128_kernel<false, false, 64>, 64) &&
                  cfg(iq1_bk128_kernel<true, true, 32>, 32) && cfg(iq1_bk128_kernel<true, true, 64>, 64) &&
                  cfg(iq1_bk128_kernel<true, false, 32>, 32) && cfg(iq1_bk128_kernel<true, false, 64>, 64);
        // Share v100_moe's pre-allocated 128-slot tile ring when available (for zero-empty-CTA h_bounds dispatch)
        if (ok) {
            (void) v100_moe::dev_ready(dev, s);
            static std::once_flag log_iq1;
            std::call_once(log_iq1, [] {
                std::fprintf(stderr, "ds4: Volta sm_70 SMEM-LUT BK=128 IQ1_S/IQ1_M WMMA prefill active (rows > 16, DS4_IQ1S_WMMA=%d)\n", mode());
            });
        }
        if (ok) g_ready.fetch_or(bit, std::memory_order_relaxed);
        g_checked.fetch_or(bit, std::memory_order_release);
        return ok;
    }
    return false;
}

__global__ void build_iq1_wmma_tiles_kernel(const int* __restrict__ bounds, int n_exp, int skip_le, int skip_ge,
                                            int2* __restrict__ out, int o32, int o64) {
    if (threadIdx.x != 0) return;
    for (int e = 0; e < n_exp; ++e) {
        const int r = bounds[e + 1] - bounds[e];
        if (r <= skip_le || (skip_ge > 0 && r >= skip_ge)) continue;
        if (r <= 32) out[o32++] = make_int2(e, 0);
        else {
            for (int off = 0; off < r; off += 64) out[o64++] = make_int2(e, off);
        }
    }
}

template <bool IS_M, bool GU>
static bool dispatch_t(const SetArgs& a, cudaStream_t s, int dev, const int* h_bounds) {
    const int n_out = GU ? a.n_ff : a.n_embd;
    const int gx = n_out / 64;
    if (h_bounds != nullptr && v100_moe::g_dev[dev].state.load(std::memory_order_acquire) == 2) {
        int n32 = 0, n64 = 0;
        for (int e = 0; e < a.n_exp; ++e) {
            const int r = h_bounds[e + 1] - h_bounds[e];
            if (r <= a.skip_le || (a.skip_ge > 0 && r >= a.skip_ge)) continue;
            if (r <= 32) ++n32;
            else n64 += (r + 63) >> 6;
        }
        const int total = n32 + n64;
        if (total == 0) return true;
        if (total <= v100_moe::kMaxTiles) {
            v100_moe::DevState& ds = v100_moe::g_dev[dev];
            const unsigned sl = ds.slot.fetch_add(1u, std::memory_order_relaxed) % (unsigned) v100_moe::kRingSlots;
            int2* dt = ds.d_ring + (size_t) sl * v100_moe::kMaxTiles;
            strata_ds4_launch(build_iq1_wmma_tiles_kernel, dim3(1u), 32u, 0, s,
                              a.bounds, a.n_exp, a.skip_le, a.skip_ge, dt, 0, n32);
            if (n32 > 0)
                strata_ds4_launch(iq1_bk128_kernel<IS_M, GU, 32>, dim3((unsigned) gx, (unsigned) n32), kThreads,
                                  smem_bytes(32), s, a, dt, 1);
            if (n64 > 0)
                strata_ds4_launch(iq1_bk128_kernel<IS_M, GU, 64>, dim3((unsigned) gx, (unsigned) n64), kThreads,
                                  smem_bytes(64), s, a, dt + n32, 1);
            return true;
        }
    }
    if (a.max_rows <= 32) {
        strata_ds4_launch(iq1_bk128_kernel<IS_M, GU, 32>, dim3((unsigned) gx, (unsigned) a.n_exp), kThreads,
                          smem_bytes(32), s, a, (const int2*) nullptr, 1);
    } else {
        const int nmt = (a.max_rows + 63) / 64;
        strata_ds4_launch(iq1_bk128_kernel<IS_M, GU, 64>, dim3((unsigned) gx, (unsigned) (a.n_exp * nmt)), kThreads,
                          smem_bytes(64), s, a, (const int2*) nullptr, nmt);
    }
    return true;
}

template <bool GU>
static bool try_launch(const SetArgs& a, cudaStream_t s, const int* h_bounds) {
    const int vm = mode();
    if (vm <= 0) return false;
    if constexpr (GU) {
        if (vm == 3) return false;   // DS4_IQ1S_WMMA=3: down only (keep cuBLAS fat_gate_up at FAT=32)
    } else {
        if (vm == 2) return false;   // DS4_IQ1S_WMMA=2: gate+up only diagnostic
    }
    const int ty = GU ? a.tg : a.td;
    if (ty != kIQ1_S && ty != kIQ1_M) return false;
    const uint16_t* xptr = GU ? a.xf16 : a.xh;
    if (xptr == nullptr || ((uintptr_t) xptr & 15u) != 0 || (a.ldx & 7) != 0) return false;
    const int K = GU ? a.n_embd : a.n_ff;
    const int N_out = GU ? a.n_ff : a.n_embd;
    if (K % 256 != 0 || N_out % 64 != 0 || a.n_exp <= 0 || a.max_rows <= 0) return false;
    if constexpr (GU) {
        if (a.h == nullptr) return false;
    } else {
        if (a.y == nullptr) return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !dev_ready(dev, s)) return false;
    if (ty == kIQ1_S) return dispatch_t<false, GU>(a, s, dev, h_bounds);
    return dispatch_t<true, GU>(a, s, dev, h_bounds);
}

}  // namespace iq1_wmma
#endif

static bool light_has_work(const SetArgs& a, int lrows, const int* h_bounds) {
    static const bool skip_empty = [] {
        const char* e = std::getenv("DS4_LIGHT_SKIP");
        if (e != nullptr && e[0] != '\0') return std::atoi(e) != 0;
        return true;   // default ON: skip empty light_q8 + light_set launches during prefill
    }();
    if (!skip_empty || h_bounds == nullptr || a.n_exp <= 0) return true;
    for (int e = 0; e < a.n_exp; ++e) {
        const int ne = h_bounds[e + 1] - h_bounds[e];
        if (ne > 0 && ne <= lrows) return true;
    }
    return false;
}

bool set_gate_up(const SetArgs& a, cudaStream_t s, const int* h_bounds) {
#if defined(STRATA_METAL)
    if (a.hbounds != nullptr && ::strata::dsv41::metal_host::iq_set_gu(a.wbase, a.stride, a.tr, a.hbounds, a.n_exp, a.total_rows, a.n_embd, a.n_ff, a.limit, a.xf, a.ldx, a.idx, a.h, a.ldo, a.tg, a.td))
        return true;
#endif
    if (is_tq(a.tg)) return tq::set_gate_up(a, s);
    const bool bsoa_req = (a.bsoa & 3) != 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (v100_moe::try_launch_bsoa_set<true>(a, s, h_bounds)) return true;
#endif
    if (bsoa_req) return false;
    if (a.n_embd % 256 != 0 || a.n_ff % BN != 0) return false;
    SetArgs t = a;
    int lcap = light_max_rows_cap();
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (light_max_rows_env() < 0 && v100_moe::can_handle<true>(a)) lcap = std::min(lcap, 8);
#endif
    const int lrows = light_ne_for_cap(a.max_rows, lcap);
    if (lrows > 0 && a.n_exp <= kLightMaxExp) {
        if (!light_has_work(a, lrows, h_bounds)) {
            if (a.max_rows <= lrows) return true;
            t.skip_le = lrows;
        } else if (light_set_ne(a, true, lrows, s)) {   // the experts of <= lrows rows; the tiles take > lrows
            if (a.max_rows <= lrows) return true;
            t.skip_le = lrows;
        }
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (iq1_wmma::try_launch<true>(t, s, h_bounds)) return true;
    if (v100_moe::try_launch<true>(t, s, h_bounds)) return true;
#endif
    const dim3 grid((unsigned) ((a.max_rows + BM - 1) / BM), (unsigned) (a.n_ff / BN), (unsigned) a.n_exp);
#define SG_(T) launch_set<T, true>(t, grid, s)
    DS4_IQ_SWITCH(a.tg, SG_)
#undef SG_
    return true;
}

bool set_down(const SetArgs& a, cudaStream_t s, const int* h_bounds) {
#if defined(STRATA_METAL)
    if (a.hbounds != nullptr && ::strata::dsv41::metal_host::iq_set_dn(a.wbase, a.stride, a.tr, a.hbounds, a.n_exp, a.total_rows, a.n_embd, a.n_ff, a.limit, a.xh, a.ldx, a.y, a.ldo, a.tg, a.td))
        return true;
#endif
    if (is_tq(a.td)) return tq::set_down(a, s);
    const bool bsoa_req = (a.bsoa & 4) != 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (v100_moe::try_launch_bsoa_set<false>(a, s, h_bounds)) return true;
#endif
    if (bsoa_req) return false;
    if (a.n_ff % 256 != 0 || a.n_embd % BN != 0) return false;
    SetArgs t = a;
    int lcap = light_max_rows_cap();
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (light_max_rows_env() < 0 && v100_moe::can_handle<false>(a))
        lcap = (a.td == kIQ1_S && v100_moe::splitwarp_enabled()) ? 0 : std::min(lcap, 4);
#endif
    const int lrows = light_ne_for_cap(a.max_rows, lcap);
    if (lrows > 0 && a.n_exp <= kLightMaxExp) {
        if (!light_has_work(a, lrows, h_bounds)) {
            if (a.max_rows <= lrows) return true;
            t.skip_le = lrows;
        } else if (light_set_ne(a, false, lrows, s)) {
            if (a.max_rows <= lrows) return true;
            t.skip_le = lrows;
        }
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (iq1_wmma::try_launch<false>(t, s, h_bounds)) return true;
    if (v100_moe::try_launch<false>(t, s, h_bounds)) return true;
#endif
    const dim3 grid((unsigned) ((a.max_rows + BM - 1) / BM), (unsigned) (a.n_embd / BN), (unsigned) a.n_exp);
#define SD_(T) launch_set<T, false>(t, grid, s)
    DS4_IQ_SWITCH(a.td, SD_)
#undef SD_
    return true;
}

// ---------------------------------------------------------------- the busy experts' FP16 weights (f16_rows)
// 8 values a thread: row r's sub-block kb, piece p - deq8's values rounded as the tensor-core tiles round them
template <int T>
__global__ void __launch_bounds__(kThreads) f16_rows_kernel(const uint8_t* __restrict__ w, int k, int n,
                                                             uint16_t* __restrict__ dst, int ldd) {
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    load_tab<T>(tab);
    __syncthreads();
    const int nq = k / 8;
    const size_t rb = row_bytes_t<T>(k);
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < (long long) n * nq;
         i += (long long) gridDim.x * blockDim.x) {
        const int r = (int) (i / nq), q = (int) (i % nq);
        float w8[8];
        deq8<T>(w + (size_t) r * rb, q >> 2, q & 3, tab, w8);
        union {
            uint4 v;
            uint16_t h[8];
        } u;
#pragma unroll
        for (int j = 0; j < 8; ++j) u.h[j] = __half_as_ushort(__float2half_rn(w8[j]));
        *reinterpret_cast<uint4*>(dst + (size_t) r * ldd + (size_t) q * 8) = u.v;
    }
}
__global__ void __launch_bounds__(kThreads) gather_f16_kernel(const uint16_t* __restrict__ x, int ldx,
                                                               const int* __restrict__ idx, int n, int k,
                                                               uint16_t* __restrict__ dst) {
    const int nq = k / 8;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < (long long) n * nq;
         i += (long long) gridDim.x * blockDim.x) {
        const int r = (int) (i / nq), q = (int) (i % nq);
        *reinterpret_cast<uint4*>(dst + (size_t) r * k + (size_t) q * 8) =
            *reinterpret_cast<const uint4*>(x + (size_t) idx[r] * ldx + (size_t) q * 8);
    }
}
__global__ void __launch_bounds__(kThreads) swiglu_f16_kernel(const float* __restrict__ gu, int ld, int n, int ff,
                                                               float limit, uint16_t* __restrict__ h, int ldh) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < (long long) n * ff;
         i += (long long) gridDim.x * blockDim.x) {
        const int r = (int) (i / ff), c = (int) (i % ff);
        const float* g = gu + (size_t) r * ld;
        h[(size_t) r * ldh + c] = __half_as_ushort(__float2half_rn(swiglu(g[c], g[ff + c], limit)));
    }
}
static unsigned grid_for(long long items) {
    return (unsigned) std::max<long long>(1, std::min<long long>(4096, (items + kThreads - 1) / kThreads));
}
bool f16_rows_ok(int type) {   // (the DS4_IQ_SWITCH list)
    switch (type) {
        case kQ1_0:
        case kIQ2_XXS: case kIQ2_XS: case kIQ2_S: case kIQ3_XXS: case kIQ3_S: case kIQ4_XS: case kIQ1_S: case kIQ1_M:
        case kIQ4_NL: case kQ4_K: case kQ2_K: case kQ3_K:
            return true;
        default:
            return false;
    }
}
bool f16_rows(int type, const uint8_t* w, int k, int n, uint16_t* dst, int ldd, cudaStream_t s, bool bsoa) {
    if (k % 256 != 0 || n < 1 || ldd % 8 != 0 || ((uintptr_t) dst & 15) != 0) return false;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (bsoa) return v100_moe::try_launch_bsoa_f16_rows(type, w, k, n, dst, ldd, s);
#else
    if (bsoa) return false;
#endif
    const unsigned blocks = grid_for((long long) n * (k / 8));
#define FR_(T) strata_ds4_launch(f16_rows_kernel<T>, blocks, kThreads, 0, s, w, k, n, dst, ldd)
    DS4_IQ_SWITCH(type, FR_)
#undef FR_
    return cudaGetLastError() == cudaSuccess;
}
void gather_f16(const uint16_t* x, int ldx, const int* idx, int n, int k, uint16_t* dst, cudaStream_t s) {
    strata_ds4_launch(gather_f16_kernel, grid_for((long long) n * (k / 8)), kThreads, 0, s, x, ldx, idx, n, k, dst);
}
void swiglu_f16(const float* gu, int ld, int n, int ff, float limit, uint16_t* h, int ldh, cudaStream_t s) {
    strata_ds4_launch(swiglu_f16_kernel, grid_for((long long) n * ff), kThreads, 0, s, gu, ld, n, ff, limit, h, ldh);
}

bool mv(const MvJob* jobs, int n, cudaStream_t s) {
#if defined(STRATA_METAL)
    if (n > 0 && n <= 64 && ::strata::dsv41::metal_host::iq_mv((const void*) jobs, n)) return true;
#endif
    {   // the trellis jobs go to their kernels, the others on
        MvJob tqj[64], oth[64];
        int nt = 0, no = 0;
        if (n > 64) return false;
        for (int i = 0; i < n; ++i) (is_tq(jobs[i].type) ? tqj[nt++] : oth[no++]) = jobs[i];
        if (nt > 0) {
            if (!tq::mv(tqj, nt, s)) return false;
            if (no == 0) return true;
            return mv(oth, no, s);
        }
    }
    // the jobs by type, up to kMaxJobs a launch; slice ncol > 16 into 16-col passes (kWin=64 safe)
    bool done[64] = {};
    if (n > 64) return false;
    for (int i = 0; i < n; ++i)
        while (!done[i]) {
            const int t = jobs[i].type;
            Jobs J{};
            int nj = 0, max_n = 0, max_c = 1;
            for (int k = i; k < n && nj < kMaxJobs; ++k) {
                if (done[k] || jobs[k].type != t) continue;
                if (jobs[k].k % 256 != 0 || jobs[k].ncol < 1) return false;
                J.j[nj++] = jobs[k];
                max_n = std::max(max_n, jobs[k].n);
                max_c = std::max(max_c, jobs[k].ncol);
                done[k] = true;
            }
            for (int c0 = 0; c0 < max_c; c0 += 16) {
                Jobs JS{};
                int snj = 0, smax_n = 0, smax_c = 1;
                for (int j = 0; j < nj; ++j) {
                    if (J.j[j].ncol <= c0) continue;
                    MvJob b = J.j[j];
                    const int nc = std::min(16, b.ncol - c0);
                    b.xq += (size_t) c0 * (size_t) b.k;
                    b.xd += (size_t) c0 * (size_t) (b.k / 32);
                    if (b.xds != nullptr) b.xds += (size_t) c0 * (size_t) (b.k / 32);
                    b.y += (size_t) c0 * b.ycs;
                    b.ncol = nc;
                    JS.j[snj++] = b;
                    smax_n = std::max(smax_n, b.n);
                    smax_c = std::max(smax_c, nc);
                }
                if (snj == 0) continue;
#define MV_(T) mv_nc<T>(JS, snj, smax_n, smax_c, s)
                switch (t) {   // the experts' types and the dense matrices' 5- and 6-bit ones
                    case kQ5_K: MV_(kQ5_K); break;
                    case kQ6_K: MV_(kQ6_K); break;
                    default: DS4_IQ_SWITCH(t, MV_)
                }
#undef MV_
            }
        }
    return true;
}

bool mv_q5k_swiglu(const uint8_t* w1, size_t ld1, const uint8_t* w3, size_t ld3,
                   int k, int n, int ncol, float limit,
                   const int8_t* xq, const float* xd, const float2* xds,
                   float* out, size_t ocs, cudaStream_t s) {
    static const bool fuse_on = [] {
        const char* v = std::getenv("DS4_Q5K_FUSE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (!fuse_on || dq_q5k_old()) return false;
    if (w1 == nullptr || w3 == nullptr || xq == nullptr || xd == nullptr || out == nullptr) return false;
    if (k <= 0 || n <= 0 || ncol < 1 || k % 256 != 0) return false;
    if (((uintptr_t) w1 & 15u) != 0 || ((uintptr_t) w3 & 15u) != 0 || (ld1 & 15u) != 0 || (ld3 & 15u) != 0)
        return false;
    constexpr int kFuseWarps = 4;
    const unsigned grid = (unsigned) ((n + kFuseWarps - 1) / kFuseWarps);
    const int nsb = k / 32;
    // Slice ncol > 8 in chunks of 8 to keep register pressure <= 96 regs (0 spills on sm_70)
    for (int c0 = 0; c0 < ncol; c0 += 8) {
        const int nc = std::min(8, ncol - c0);
        const int8_t* xqc = xq + (size_t) c0 * k;
        const float* xdc = xd + (size_t) c0 * nsb;
        const float2* xdsc = xds != nullptr ? (xds + (size_t) c0 * nsb) : nullptr;
        float* outc = out + (size_t) c0 * ocs;
        if (nc <= 1)
            strata_ds4_launch(mv_q5k_swiglu_kernel<1, kFuseWarps>, grid, kFuseWarps * 32, 0, s,
                              w1, ld1, w3, ld3, k, n, nc, limit, xqc, xdc, xdsc, outc, ocs);
        else if (nc <= 4)
            strata_ds4_launch(mv_q5k_swiglu_kernel<4, kFuseWarps>, grid, kFuseWarps * 32, 0, s,
                              w1, ld1, w3, ld3, k, n, nc, limit, xqc, xdc, xdsc, outc, ocs);
        else
            strata_ds4_launch(mv_q5k_swiglu_kernel<8, kFuseWarps>, grid, kFuseWarps * 32, 0, s,
                              w1, ld1, w3, ld3, k, n, nc, limit, xqc, xdc, xdsc, outc, ocs);
    }
    return true;
}


// ---------------------------------------------------------------- Single-Read Volta sm_70+ FP16 WMMA Q5_K GEMM (DS4_Q5K_WMMA=1)
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
namespace q5k_wmma {

__global__ void __launch_bounds__(kThreads) f32_strided_to_f16_kernel(
    const float* __restrict__ xf, size_t xf_cs, int ncol, int k, __half* __restrict__ xh) {
    const size_t total = (size_t) ncol * (size_t) k;
    const bool vec4_ok = ((k & 3) == 0) && ((xf_cs & 3) == 0) && (((uintptr_t) xf & 15u) == 0);
    if (vec4_ok) {
        const size_t n4 = total >> 2;
        const size_t k4 = (size_t) k >> 2;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
            const size_t c = i / k4;
            const size_t o = (i - c * k4) << 2;
            const float4 f = *reinterpret_cast<const float4*>(xf + c * xf_cs + o);
            const __half2 a = __floats2half2_rn(f.x, f.y);
            const __half2 b = __floats2half2_rn(f.z, f.w);
            *reinterpret_cast<uint2*>(xh + (i << 2)) =
                make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&b));
        }
    } else {
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
            const size_t c = i / (size_t) k;
            const size_t o = i - c * (size_t) k;
            xh[i] = __float2half_rn(xf[c * xf_cs + o]);
        }
    }
}

__global__ void __launch_bounds__(kThreads) zero_strided_kernel(float* __restrict__ y, size_t ycs, int n, int ncol) {
    const size_t total = (size_t) ncol * (size_t) n;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const size_t c = i / (size_t) n;
        const size_t r = i - c * (size_t) n;
        y[c * ycs + r] = 0.0f;
    }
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

// Decode 1 full 32-weight Q5_K sub-block ib -> 4x uint4 (32 FP16) using 5x LDS.U.128 + exact 0x6400 (1024.0 + q) zero-shift PRMT trick.
__device__ __forceinline__ void deq32_q5k_to_h2(const uint4* __restrict__ st, int ib, __half* __restrict__ dst) {
    float d_sc_f, m_val_f;
    q5k_hdr_u4(st[0], ib, d_sc_f, m_val_f);
    const __half2 d_sc = __float2half2_rn(d_sc_f);
    const __half2 neg_m = __float2half2_rn(-m_val_f);
    const uint32_t c64 = 0x64006400u;
    const __half2 h64 = *reinterpret_cast<const __half2*>(&c64);
    const uint4 qh0 = st[1], qh1 = st[2];
    const int qs_idx = 3 + 2 * (ib >> 1);
    const uint4 qs0 = st[qs_idx], qs1 = st[qs_idx + 1];
    const int sh = 4 * (ib & 1);
    const uint32_t qsa[4] = {qs0.x, qs0.y, qs0.z, qs0.w};
    const uint32_t qsb[4] = {qs1.x, qs1.y, qs1.z, qs1.w};
    const uint32_t qha[4] = {qh0.x, qh0.y, qh0.z, qh0.w};
    const uint32_t qhb[4] = {qh1.x, qh1.y, qh1.z, qh1.w};
    auto emit2 = [&](uint32_t qw0, uint32_t hw0, uint32_t qw1, uint32_t hw1, int g) {
        const uint32_t q4_0 = ((qw0 >> sh) & 0x0f0f0f0fu) | (((hw0 >> ib) & 0x01010101u) << 4);
        const uint32_t q4_1 = ((qw1 >> sh) & 0x0f0f0f0fu) | (((hw1 >> ib) & 0x01010101u) << 4);
        const uint32_t u0 = __byte_perm(q4_0, c64, 0x5150u);
        const uint32_t u1 = __byte_perm(q4_0, c64, 0x5352u);
        const uint32_t u2 = __byte_perm(q4_1, c64, 0x5150u);
        const uint32_t u3 = __byte_perm(q4_1, c64, 0x5352u);
        const __half2 h0 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u0), h64), d_sc, neg_m);
        const __half2 h1 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u1), h64), d_sc, neg_m);
        const __half2 h2 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u2), h64), d_sc, neg_m);
        const __half2 h3 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u3), h64), d_sc, neg_m);
        *reinterpret_cast<uint4*>(dst + g * 8) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
    };
    emit2(qsa[0], qha[0], qsa[1], qha[1], 0);
    emit2(qsa[2], qha[2], qsa[3], qha[3], 1);
    emit2(qsb[0], qhb[0], qsb[1], qhb[1], 2);
    emit2(qsb[2], qhb[2], qsb[3], qhb[3], 3);
}

// Decode 1 full 32-weight Q8_0 block from 4B-aligned SMEM row (9x 32-bit LDS.U + __funnelshift_r, zero 16-bit LDS.U16).
__device__ __forceinline__ void deq32_q8_0_to_h2(const uint32_t* __restrict__ q8_row, int sb4, __half* __restrict__ dst) {
    const int w0 = (sb4 * 34) >> 2;
    uint32_t a[9];
#pragma unroll
    for (int j = 0; j < 9; ++j) a[j] = q8_row[w0 + j];
    const bool odd = (sb4 & 1) != 0;
    const uint16_t d16 = odd ? (uint16_t) (a[0] >> 16) : (uint16_t) (a[0] & 0xFFFFu);
    const __half2 hd = __half2half2(__ushort_as_half(d16));
    const uint32_t c64 = 0x64006400u;
    const uint32_t c1152_u = 0x64806480u;
    const __half2 c1152 = *reinterpret_cast<const __half2*>(&c1152_u);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t q0 = (odd ? a[2 * g + 1] : __funnelshift_r(a[2 * g + 0], a[2 * g + 1], 16)) ^ 0x80808080u;
        const uint32_t q1 = (odd ? a[2 * g + 2] : __funnelshift_r(a[2 * g + 1], a[2 * g + 2], 16)) ^ 0x80808080u;
        const uint32_t u0 = __byte_perm(q0, c64, 0x5150u);
        const uint32_t u1 = __byte_perm(q0, c64, 0x5352u);
        const uint32_t u2 = __byte_perm(q1, c64, 0x5150u);
        const uint32_t u3 = __byte_perm(q1, c64, 0x5352u);
        const __half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u0), c1152), hd);
        const __half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u1), c1152), hd);
        const __half2 h2 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u2), c1152), hd);
        const __half2 h3 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u3), c1152), hd);
        *reinterpret_cast<uint4*>(dst + g * 8) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
    }
}

// Vectorized LDG.E.EF.128 (+ 0.25x LDG.E.EF.64) loader for 64 rows x 136 B Q8_0 BK=128 tile into 16B-padded SMEM (36 u32/row).
__device__ __forceinline__ void load_q8_bk128_tile(const uint8_t* __restrict__ w, size_t ld, int n0, int n, int blk,
                                                   int tid, uint32_t* __restrict__ q8_0) {
    constexpr int BN = 64, NT = 256, Q8_LD = 36;
    const bool vec16 = (((uintptr_t) w & 15u) == 0u) && ((ld & 15u) == 0u);
    if (vec16) {
        if ((blk & 1) == 0) {
            // Even blk: blk * 136 is 16B-aligned -> 8 uint4 (0..127) + 1 uint2 (128..135) per row
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * NT;   // 0..511 = 64 rows x 8 uint4
                const int r = idx >> 3;
                const int u = idx & 7;
                const int nr = n0 + r;
                const uint4 v = (nr < n)
                                    ? ld_cs_u4(reinterpret_cast<const uint4*>(w + (size_t) nr * ld + (size_t) blk * 136u) + u)
                                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(q8_0 + r * Q8_LD + u * 4) = v;
            }
            if (tid < BN) {
                const int nr = n0 + tid;
                const uint2 tail = (nr < n)
                                       ? ld_cs_u2(reinterpret_cast<const uint2*>(w + (size_t) nr * ld + (size_t) blk * 136u + 128u))
                                       : make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(q8_0 + tid * Q8_LD + 32) = tail;
            }
        } else {
            // Odd blk: blk * 136 is 8 mod 16 -> 1 uint2 (0..7) + 8 uint4 (8..135, 16B-aligned in GMEM!)
            if (tid < BN) {
                const int nr = n0 + tid;
                const uint2 head = (nr < n)
                                       ? ld_cs_u2(reinterpret_cast<const uint2*>(w + (size_t) nr * ld + (size_t) blk * 136u))
                                       : make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(q8_0 + tid * Q8_LD) = head;
            }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * NT;
                const int r = idx >> 3;
                const int u = idx & 7;
                const int nr = n0 + r;
                const uint4 v = (nr < n)
                                    ? ld_cs_u4(reinterpret_cast<const uint4*>(w + (size_t) nr * ld + (size_t) blk * 136u + 8u) + u)
                                    : make_uint4(0u, 0u, 0u, 0u);
                uint2* dst2 = reinterpret_cast<uint2*>(q8_0 + r * Q8_LD + 2 + u * 4);
                dst2[0] = make_uint2(v.x, v.y);
                dst2[1] = make_uint2(v.z, v.w);
            }
        }
    } else {
        constexpr int TOT_U32 = BN * 34;
        for (int idx = tid; idx < TOT_U32; idx += NT) {
            const int r = idx / 34;
            const int u = idx - r * 34;
            const int nr = n0 + r;
            q8_0[r * Q8_LD + u] = (nr < n) ? ld_cs_u32(reinterpret_cast<const uint32_t*>(w + (size_t) nr * ld + (size_t) blk * 136u) + u)
                                           : 0u;
        }
    }
}

static constexpr size_t smem_bytes(int bm) {
    return (size_t) ((bm + 64) * 136 * 2 + 64 * 176);
}
static constexpr size_t smem_bytes_swiglu() {
    return (size_t) ((32 + 32 + 32) * 136 * 2 + 2 * 32 * 11 * 16); // 37,376 B -> 2 CTAs/SM in 96 KiB (dual sw_g/sw_u, BAR 8->4!)
}
static constexpr size_t smem_bytes_q8() {
    return (size_t) ((64 + 64) * 136 * 2 + 64 * 144); // 44,032 B -> 2 CTAs/SM in 96 KiB (16B-padded Q8_0 rows)
}
static constexpr size_t smem_bytes_bf16() {
    return (size_t) ((64 + 64) * 136 * 2); // 34,816 B -> 2 CTAs/SM in 96 KiB
}

// BK=128, BN=64, 1 sub-block/thread (at NW=8), single q5_0 + register prefetch pf[PF_N], 0 spills, 2 CTAs/SM.
template <int BM, int NW, bool SPLIT_K>
__global__ void __launch_bounds__(NW * 32, 2) gemm_q5k_bk128_kernel(
    const uint8_t* __restrict__ w, size_t ld, int k, int n, int T, int sk,
    const __half* __restrict__ xh, float* __restrict__ y, size_t ycs,
    const float* __restrict__ bias, float alpha) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    constexpr int BN = 64, BK = 128, LD = 136;
    constexpr int NT = NW * 32;
    constexpr int WM = (BM == 16) ? 1 : (BM == 32 ? 2 : 4);
    constexpr int WN = NW / WM;
    constexpr int N_FRAGS = (BN / 16) / WN;
    static_assert(WM * 16 == BM && WN * N_FRAGS * 16 == BN);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* sx = reinterpret_cast<__half*>(smem_raw);
    __half* sw = sx + BM * LD;
    uint4* q5_0 = reinterpret_cast<uint4*>(sw + BN * LD);

    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5;
    const int wm_id = wp / WN, wn_id = wp % WN;
    const int n0 = (int) blockIdx.x * BN;
    const int m0 = (int) blockIdx.y * BM;
    if (n0 >= n || m0 >= T) return;

    const int nblk = k / 256;
    const int b_start = SPLIT_K ? ((nblk * (int) blockIdx.z) / sk) : 0;
    const int b_end = SPLIT_K ? ((nblk * ((int) blockIdx.z + 1)) / sk) : nblk;
    if (b_start >= b_end) return;

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[N_FRAGS];
#pragma unroll
    for (int f = 0; f < N_FRAGS; ++f) wm::fill_fragment(acc[f], 0.0f);

    constexpr int TOT_U4 = BN * 11;
    constexpr int PF_N = (TOT_U4 + NT - 1) / NT;

    auto issue_q5 = [&](int blk, uint4 pf[PF_N]) {
#pragma unroll
        for (int p = 0; p < PF_N; ++p) {
            const int idx = tid + p * NT;
            if (idx < TOT_U4) {
                const int r = idx / 11;
                const int u = idx - r * 11;
                const int nr = n0 + r;
                pf[p] = (nr < n) ? ld_cs_u4((const uint4*) (w + (size_t) nr * ld + (size_t) blk * 176) + u)
                                 : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto commit_q5 = [&](const uint4 pf[PF_N]) {
#pragma unroll
        for (int p = 0; p < PF_N; ++p) {
            const int idx = tid + p * NT;
            if (idx < TOT_U4) q5_0[idx] = pf[p];
        }
    };

    uint4 pf[PF_N];
    issue_q5(b_start, pf);
    commit_q5(pf);
    __syncthreads();

    for (int blk = b_start; blk < b_end; ++blk) {
        if (blk + 1 < b_end) issue_q5(blk + 1, pf);
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const int k0 = blk * 256 + hb * 128;
            constexpr int X_U4 = BM * 16;
            for (int idx = tid; idx < X_U4; idx += NT) {
                const int r = idx >> 4, c8 = idx & 15, mr = m0 + r;
                *reinterpret_cast<uint4*>(sx + r * LD + c8 * 8) =
                    (mr < T) ? *reinterpret_cast<const uint4*>(xh + (size_t) mr * k + k0 + c8 * 8)
                             : make_uint4(0u, 0u, 0u, 0u);
            }
            for (int idx = tid; idx < 256; idx += NT) {
                const int r = idx >> 2, sb4 = idx & 3, nr = n0 + r;
                if (nr < n) {
                    deq32_q5k_to_h2(q5_0 + r * 11, hb * 4 + sb4, sw + r * LD + sb4 * 32);
                } else {
#pragma unroll
                    for (int g = 0; g < 4; ++g)
                        *reinterpret_cast<uint4*>(sw + r * LD + sb4 * 32 + g * 8) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            if (hb == 1 && blk + 1 < b_end) commit_q5(pf);

#pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
                wm::load_matrix_sync(fa, sx + wm_id * 16 * LD + kk, LD);
#pragma unroll
                for (int f = 0; f < N_FRAGS; ++f) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
                    wm::load_matrix_sync(fb, sw + (wn_id * N_FRAGS + f) * 16 * LD + kk, LD);
                    wm::mma_sync(acc[f], fa, fb, acc[f]);
                }
            }
            __syncthreads();
        }
    }

    float* wbuf = reinterpret_cast<float*>(smem_raw) + wp * 256;
    const int lane = tid & 31;
    const bool add_bias = (!SPLIT_K || blockIdx.z == 0) && (bias != nullptr);
#pragma unroll
    for (int f = 0; f < N_FRAGS; ++f) {
        wm::store_matrix_sync(wbuf, acc[f], 16, wm::mem_row_major);
        __syncwarp();
        const int r0_w = m0 + wm_id * 16;
        const int c0_w = n0 + (wn_id * N_FRAGS + f) * 16;
#pragma unroll
        for (int i = lane; i < 256; i += 32) {
            const int mr = r0_w + (i >> 4);
            const int nc = c0_w + (i & 15);
            if (mr < T && nc < n) {
                float val = alpha * wbuf[i];
                if (add_bias) val += bias[nc];
                if constexpr (SPLIT_K) atomicAdd(&y[(size_t) mr * ycs + nc], val);
                else y[(size_t) mr * ycs + nc] = val;
            }
        }
        __syncwarp();
    }
#else
    (void) w; (void) ld; (void) k; (void) n; (void) T; (void) sk;
    (void) xh; (void) y; (void) ycs; (void) bias; (void) alpha;
#endif
}

// Batched multi-job Q5_K BK=128 WMMA for T > 32 (e.g. wo_a 4x(512->1024) in 1 launch instead of 32!)
struct MultiQ5kWmmaArgs {
    const uint8_t* w[8];
    size_t ld[8];
    const __half* xh[8];
    float* y[8];
    size_t ycs[8];
    const float* bias[8];
    float alpha[8];
    int n[8];
    int nj;
    int k;
    int T;
};

__global__ void __launch_bounds__(256, 2) gemm_q5k_multi_bk128_kernel(const MultiQ5kWmmaArgs A) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    const int job = (int) blockIdx.z;
    if (job >= A.nj) return;
    const int n = A.n[job], k = A.k, T = A.T;
    constexpr int BM = 64, BN = 64, BK = 128, LD = 136, NT = 256;
    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5;
    const int wm_id = wp >> 1, wn_id = wp & 1;
    const int n0 = (int) blockIdx.x * BN;
    const int m0 = (int) blockIdx.y * BM;
    if (n0 >= n || m0 >= T) return;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* sx = reinterpret_cast<__half*>(smem_raw);
    __half* sw = sx + BM * LD;
    uint4* q5_0 = reinterpret_cast<uint4*>(sw + BN * LD);

    const uint8_t* w = A.w[job];
    const size_t ld = A.ld[job];
    const __half* xh = A.xh[job];
    const int nblk = k / 256;

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2];
    wm::fill_fragment(acc[0], 0.0f);
    wm::fill_fragment(acc[1], 0.0f);

    constexpr int TOT_U4 = BN * 11;
    constexpr int PF_N = (TOT_U4 + NT - 1) / NT;
    auto issue_q5 = [&](int blk, uint4 pf[PF_N]) {
#pragma unroll
        for (int p = 0; p < PF_N; ++p) {
            const int idx = tid + p * NT;
            if (idx < TOT_U4) {
                const int r = idx / 11;
                const int u = idx - r * 11;
                const int nr = n0 + r;
                pf[p] = (nr < n) ? ld_cs_u4((const uint4*) (w + (size_t) nr * ld + (size_t) blk * 176) + u)
                                 : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto commit_q5 = [&](const uint4 pf[PF_N]) {
#pragma unroll
        for (int p = 0; p < PF_N; ++p) {
            const int idx = tid + p * NT;
            if (idx < TOT_U4) q5_0[idx] = pf[p];
        }
    };

    uint4 pf[PF_N];
    issue_q5(0, pf);
    commit_q5(pf);
    __syncthreads();

    for (int blk = 0; blk < nblk; ++blk) {
        if (blk + 1 < nblk) issue_q5(blk + 1, pf);
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const int k0 = blk * 256 + hb * 128;
            for (int idx = tid; idx < BM * 16; idx += NT) {
                const int r = idx >> 4, c8 = idx & 15, mr = m0 + r;
                *reinterpret_cast<uint4*>(sx + r * LD + c8 * 8) =
                    (mr < T) ? *reinterpret_cast<const uint4*>(xh + (size_t) mr * k + k0 + c8 * 8)
                             : make_uint4(0u, 0u, 0u, 0u);
            }
            {
                const int r = tid >> 2, sb4 = tid & 3, nr = n0 + r;
                if (nr < n) {
                    deq32_q5k_to_h2(q5_0 + r * 11, hb * 4 + sb4, sw + r * LD + sb4 * 32);
                } else {
#pragma unroll
                    for (int g = 0; g < 4; ++g)
                        *reinterpret_cast<uint4*>(sw + r * LD + sb4 * 32 + g * 8) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            if (hb == 1 && blk + 1 < nblk) commit_q5(pf);
#pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
                wm::load_matrix_sync(fa, sx + wm_id * 16 * LD + kk, LD);
#pragma unroll
                for (int f = 0; f < 2; ++f) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
                    wm::load_matrix_sync(fb, sw + (wn_id * 2 + f) * 16 * LD + kk, LD);
                    wm::mma_sync(acc[f], fa, fb, acc[f]);
                }
            }
            __syncthreads();
        }
    }

    float* wbuf = reinterpret_cast<float*>(smem_raw) + wp * 256;
    const int lane = tid & 31;
    const float alpha = A.alpha[job];
    const float* bias = A.bias[job];
    float* y = A.y[job];
    const size_t ycs = A.ycs[job];
#pragma unroll
    for (int f = 0; f < 2; ++f) {
        wm::store_matrix_sync(wbuf, acc[f], 16, wm::mem_row_major);
        __syncwarp();
        const int r0_w = m0 + wm_id * 16;
        const int c0_w = n0 + (wn_id * 2 + f) * 16;
#pragma unroll
        for (int i = lane; i < 256; i += 32) {
            const int mr = r0_w + (i >> 4);
            const int nc = c0_w + (i & 15);
            if (mr < T && nc < n) {
                float val = alpha * wbuf[i];
                if (bias != nullptr) val += bias[nc];
                y[(size_t) mr * ycs + nc] = val;
            }
        }
        __syncwarp();
    }
#else
    (void) A;
#endif
}

// Fused Q5_K s1 + s3 + SwiGLU BK=128 WMMA for T > 32 (BM=32, BN=32, NW=4=128t, shared sx loaded once per hb,
// dual sw_g/sw_u + q5_g/q5_u SMEM = 37,376 B -> 2 CTAs/SM, BAR 8->4 per blk, shared fa regs (-32x LDS.U.128), 0 spills!
__global__ void __launch_bounds__(128, 2) gemm_q5k_swiglu_bk128_kernel(
    const uint8_t* __restrict__ w1, size_t ld1,
    const uint8_t* __restrict__ w3, size_t ld3,
    int k, int n, int T, float limit,
    const __half* __restrict__ xh, float* __restrict__ out, size_t ocs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    constexpr int BM = 32, BN = 32, BK = 128, LD = 136, NT = 128;
    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5;
    const int wm_id = wp >> 1, wn_id = wp & 1;
    const int n0 = (int) blockIdx.x * BN;
    const int m0 = (int) blockIdx.y * BM;
    if (n0 >= n || m0 >= T) return;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* sx   = reinterpret_cast<__half*>(smem_raw);
    __half* sw_g = sx + BM * LD;
    __half* sw_u = sw_g + BN * LD;
    uint4* q5_g  = reinterpret_cast<uint4*>(sw_u + BN * LD);
    uint4* q5_u  = q5_g + BN * 11;

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc_g, acc_u;
    wm::fill_fragment(acc_g, 0.0f);
    wm::fill_fragment(acc_u, 0.0f);

    const int nblk = k / 256;
    constexpr int TOT_U4 = BN * 11; // 352 uint4
    constexpr int PF_N = (TOT_U4 + NT - 1) / NT; // 3

    auto issue_q5 = [&](const uint8_t* w, size_t ld, int blk, uint4 pf[PF_N]) {
#pragma unroll
        for (int p = 0; p < PF_N; ++p) {
            const int idx = tid + p * NT;
            if (idx < TOT_U4) {
                const int r = idx / 11;
                const int u = idx - r * 11;
                const int nr = n0 + r;
                pf[p] = (nr < n) ? ld_cs_u4((const uint4*) (w + (size_t) nr * ld + (size_t) blk * 176) + u)
                                 : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto commit_q5 = [&](uint4* dst, const uint4 pf[PF_N]) {
#pragma unroll
        for (int p = 0; p < PF_N; ++p) {
            const int idx = tid + p * NT;
            if (idx < TOT_U4) dst[idx] = pf[p];
        }
    };
    auto deq_tile = [&](const uint4* src_q5, __half* sw_dst, int sb_base) {
        const int r = tid >> 2, sb4 = tid & 3, nr = n0 + r;
        if (nr < n) {
            deq32_q5k_to_h2(src_q5 + r * 11, sb_base + sb4, sw_dst + r * LD + sb4 * 32);
        } else {
#pragma unroll
            for (int g = 0; g < 4; ++g)
                *reinterpret_cast<uint4*>(sw_dst + r * LD + sb4 * 32 + g * 8) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    uint4 pf_g[PF_N], pf_u[PF_N];
    issue_q5(w1, ld1, 0, pf_g);
    issue_q5(w3, ld3, 0, pf_u);
    commit_q5(q5_g, pf_g);
    commit_q5(q5_u, pf_u);
    __syncthreads();

    for (int blk = 0; blk < nblk; ++blk) {
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const int k0 = blk * 256 + hb * 128;
            if (hb == 1 && blk + 1 < nblk) {
                issue_q5(w1, ld1, blk + 1, pf_g);
                issue_q5(w3, ld3, blk + 1, pf_u);
            }
            for (int idx = tid; idx < BM * 16; idx += NT) {
                const int r = idx >> 4, c8 = idx & 15, mr = m0 + r;
                *reinterpret_cast<uint4*>(sx + r * LD + c8 * 8) =
                    (mr < T) ? *reinterpret_cast<const uint4*>(xh + (size_t) mr * k + k0 + c8 * 8)
                             : make_uint4(0u, 0u, 0u, 0u);
            }
            deq_tile(q5_g, sw_g, hb * 4);
            deq_tile(q5_u, sw_u, hb * 4);
            __syncthreads();
            if (hb == 1 && blk + 1 < nblk) {
                commit_q5(q5_g, pf_g);
                commit_q5(q5_u, pf_u);
            }
#pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
                wm::load_matrix_sync(fa, sx + wm_id * 16 * LD + kk, LD);
                wm::load_matrix_sync(fb, sw_g + wn_id * 16 * LD + kk, LD);
                wm::mma_sync(acc_g, fa, fb, acc_g);
                wm::load_matrix_sync(fb, sw_u + wn_id * 16 * LD + kk, LD);
                wm::mma_sync(acc_u, fa, fb, acc_u);
            }
            __syncthreads();
        }
    }

    // Per-warp private epilogue buffers (4 * 512 * 4 = 8 KiB <= 28,672 B, ZERO __syncthreads()!)
    float* wg = reinterpret_cast<float*>(smem_raw) + wp * 512;
    float* wu = wg + 256;
    wm::store_matrix_sync(wg, acc_g, 16, wm::mem_row_major);
    wm::store_matrix_sync(wu, acc_u, 16, wm::mem_row_major);
    __syncwarp();
    const int lane = tid & 31;
    const int r0_w = m0 + wm_id * 16;
    const int c0_w = n0 + wn_id * 16;
#pragma unroll
    for (int i = lane; i < 256; i += 32) {
        const int mr = r0_w + (i >> 4);
        const int nc = c0_w + (i & 15);
        if (mr < T && nc < n) out[(size_t) mr * ocs + nc] = q5k_swiglu_fast(wg[i], wu[i], limit);
    }
#else
    (void) w1; (void) ld1; (void) w3; (void) ld3; (void) k; (void) n; (void) T;
    (void) limit; (void) xh; (void) out; (void) ocs;
#endif
}

// Q8_0 BK=128 BN=64 BM=64 WMMA for T > 32 (wq_a & wkv: eliminates 4x c0+=32 weight re-reads at T=128, 2 CTAs/SM, 0 spills!)
template <bool SPLIT_K>
__global__ void __launch_bounds__(256, 2) gemm_q8_0_bk128_kernel(
    const uint8_t* __restrict__ w, size_t ld, int k, int n, int T, int sk,
    const __half* __restrict__ xh, float* __restrict__ y, size_t ycs,
    const float* __restrict__ bias, float alpha) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    constexpr int BM = 64, BN = 64, BK = 128, LD = 136, NT = 256;
    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5;
    const int wm_id = wp >> 1, wn_id = wp & 1;
    const int n0 = (int) blockIdx.x * BN;
    const int m0 = (int) blockIdx.y * BM;
    if (n0 >= n || m0 >= T) return;

    const int nblk128 = k / 128;
    const int b_start = SPLIT_K ? ((nblk128 * (int) blockIdx.z) / sk) : 0;
    const int b_end = SPLIT_K ? ((nblk128 * ((int) blockIdx.z + 1)) / sk) : nblk128;
    if (b_start >= b_end) return;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* sx = reinterpret_cast<__half*>(smem_raw);
    __half* sw = sx + BM * LD;
    uint32_t* q8_0 = reinterpret_cast<uint32_t*>(sw + BN * LD); // 64 * 36 uint32 = 9,216 B (16B-padded rows)

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2];
    wm::fill_fragment(acc[0], 0.0f);
    wm::fill_fragment(acc[1], 0.0f);

    for (int blk = b_start; blk < b_end; ++blk) {
        const int k0 = blk * 128;
        load_q8_bk128_tile(w, ld, n0, n, blk, tid, q8_0);
        for (int idx = tid; idx < BM * 16; idx += NT) {
            const int r = idx >> 4, c8 = idx & 15, mr = m0 + r;
            *reinterpret_cast<uint4*>(sx + r * LD + c8 * 8) =
                (mr < T) ? *reinterpret_cast<const uint4*>(xh + (size_t) mr * k + k0 + c8 * 8)
                         : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        {
            const int r = tid >> 2, sb4 = tid & 3, nr = n0 + r;
            if (nr < n) {
                deq32_q8_0_to_h2(q8_0 + r * 36, sb4, sw + r * LD + sb4 * 32);
            } else {
#pragma unroll
                for (int g = 0; g < 4; ++g)
                    *reinterpret_cast<uint4*>(sw + r * LD + sb4 * 32 + g * 8) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
            wm::load_matrix_sync(fa, sx + wm_id * 16 * LD + kk, LD);
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
                wm::load_matrix_sync(fb, sw + (wn_id * 2 + f) * 16 * LD + kk, LD);
                wm::mma_sync(acc[f], fa, fb, acc[f]);
            }
        }
        __syncthreads();
    }

    float* wbuf = reinterpret_cast<float*>(smem_raw) + wp * 256;
    const int lane = tid & 31;
    const bool add_bias = (!SPLIT_K || blockIdx.z == 0) && (bias != nullptr);
#pragma unroll
    for (int f = 0; f < 2; ++f) {
        wm::store_matrix_sync(wbuf, acc[f], 16, wm::mem_row_major);
        __syncwarp();
        const int r0_w = m0 + wm_id * 16;
        const int c0_w = n0 + (wn_id * 2 + f) * 16;
#pragma unroll
        for (int i = lane; i < 256; i += 32) {
            const int mr = r0_w + (i >> 4);
            const int nc = c0_w + (i & 15);
            if (mr < T && nc < n) {
                float val = alpha * wbuf[i];
                if (add_bias) val += bias[nc];
                if constexpr (SPLIT_K) atomicAdd(&y[(size_t) mr * ycs + nc], val);
                else y[(size_t) mr * ycs + nc] = val;
            }
        }
        __syncwarp();
    }
#else
    (void) w; (void) ld; (void) k; (void) n; (void) T; (void) sk;
    (void) xh; (void) y; (void) ycs; (void) bias; (void) alpha;
#endif
}

struct MultiQ8WmmaArgs {
    const uint8_t* w[8];
    size_t ld[8];
    const __half* xh[8];
    float* y[8];
    size_t ycs[8];
    const float* bias[8];
    float alpha[8];
    int n[8];
    int tile_off[9];
    int nj;
    int k;
    int T;
    int sk;
};

__global__ void __launch_bounds__(kThreads) zero_multi_strided_kernel(const MultiQ8WmmaArgs A) {
    const int job = (int) blockIdx.y;
    if (job >= A.nj) return;
    const int n = A.n[job], T = A.T;
    float* y = A.y[job];
    const size_t ycs = A.ycs[job];
    const size_t tot = (size_t) T * (size_t) n;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < tot; idx += (size_t) gridDim.x * blockDim.x) {
        const size_t t = idx / (size_t) n;
        const size_t r = idx - t * (size_t) n;
        y[t * ycs + r] = 0.0f;
    }
}

// Flattened 1D-N-tile Grouped Q8_0 BK=128 WMMA for T > 32 (zero dead tail CTAs on heterogeneous {1280,512,512,512}!)
template <bool SPLIT_K>
__global__ void __launch_bounds__(256, 2) gemm_q8_0_multi_bk128_kernel(const MultiQ8WmmaArgs A) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    constexpr int BM = 64, BN = 64, BK = 128, LD = 136, NT = 256;
    const int flat_tx = (int) blockIdx.x;
    int job = 0;
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        if (i < A.nj && flat_tx >= A.tile_off[i]) job = i;
    }
    const int n = A.n[job], k = A.k, T = A.T;
    const int n0 = (flat_tx - A.tile_off[job]) * BN;
    const int m0 = (int) blockIdx.y * BM;
    if (n0 >= n || m0 >= T) return;

    const int nblk128 = k / 128;
    const int b_start = SPLIT_K ? ((nblk128 * (int) blockIdx.z) / A.sk) : 0;
    const int b_end = SPLIT_K ? ((nblk128 * ((int) blockIdx.z + 1)) / A.sk) : nblk128;
    if (b_start >= b_end) return;

    const uint8_t* w = A.w[job];
    const size_t ld = A.ld[job];
    const __half* xh = A.xh[job];
    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5;
    const int wm_id = wp >> 1, wn_id = wp & 1;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* sx = reinterpret_cast<__half*>(smem_raw);
    __half* sw = sx + BM * LD;
    uint32_t* q8_0 = reinterpret_cast<uint32_t*>(sw + BN * LD);

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2];
    wm::fill_fragment(acc[0], 0.0f);
    wm::fill_fragment(acc[1], 0.0f);

    for (int blk = b_start; blk < b_end; ++blk) {
        const int k0 = blk * 128;
        load_q8_bk128_tile(w, ld, n0, n, blk, tid, q8_0);
        for (int idx = tid; idx < BM * 16; idx += NT) {
            const int r = idx >> 4, c8 = idx & 15, mr = m0 + r;
            *reinterpret_cast<uint4*>(sx + r * LD + c8 * 8) =
                (mr < T) ? *reinterpret_cast<const uint4*>(xh + (size_t) mr * k + k0 + c8 * 8)
                         : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        {
            const int r = tid >> 2, sb4 = tid & 3, nr = n0 + r;
            if (nr < n) {
                deq32_q8_0_to_h2(q8_0 + r * 36, sb4, sw + r * LD + sb4 * 32);
            } else {
#pragma unroll
                for (int g = 0; g < 4; ++g)
                    *reinterpret_cast<uint4*>(sw + r * LD + sb4 * 32 + g * 8) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
            wm::load_matrix_sync(fa, sx + wm_id * 16 * LD + kk, LD);
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
                wm::load_matrix_sync(fb, sw + (wn_id * 2 + f) * 16 * LD + kk, LD);
                wm::mma_sync(acc[f], fa, fb, acc[f]);
            }
        }
        __syncthreads();
    }

    float* y = A.y[job];
    const size_t ycs = A.ycs[job];
    const float* bias = A.bias[job];
    const float alpha = A.alpha[job];
    float* wbuf = reinterpret_cast<float*>(smem_raw) + wp * 256;
    const int lane = tid & 31;
    const bool add_bias = (!SPLIT_K || blockIdx.z == 0) && (bias != nullptr);
#pragma unroll
    for (int f = 0; f < 2; ++f) {
        wm::store_matrix_sync(wbuf, acc[f], 16, wm::mem_row_major);
        __syncwarp();
        const int r0_w = m0 + wm_id * 16;
        const int c0_w = n0 + (wn_id * 2 + f) * 16;
#pragma unroll
        for (int i = lane; i < 256; i += 32) {
            const int mr = r0_w + (i >> 4);
            const int nc = c0_w + (i & 15);
            if (mr < T && nc < n) {
                float val = alpha * wbuf[i];
                if (add_bias) val += bias[nc];
                if constexpr (SPLIT_K) atomicAdd(&y[(size_t) mr * ycs + nc], val);
                else y[(size_t) mr * ycs + nc] = val;
            }
        }
        __syncwarp();
    }
#else
    (void) A;
#endif
}

// BF16 BK=128 BN=64 BM=64 WMMA for T > 32 (zero weight staging SMEM, 34,816 B -> 2 CTAs/SM, 0 spills!)
template <bool SPLIT_K>
__global__ void __launch_bounds__(256, 2) gemm_bf16_bk128_kernel(
    const uint16_t* __restrict__ w, size_t ld, int k, int n, int T, int sk,
    const __half* __restrict__ xh, float* __restrict__ y, size_t ycs,
    const float* __restrict__ bias, float alpha) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    constexpr int BM = 64, BN = 64, BK = 128, LD = 136, NT = 256;
    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5;
    const int wm_id = wp >> 1, wn_id = wp & 1;
    const int n0 = (int) blockIdx.x * BN;
    const int m0 = (int) blockIdx.y * BM;
    if (n0 >= n || m0 >= T) return;

    const int nblk128 = k / 128;
    const int b_start = SPLIT_K ? ((nblk128 * (int) blockIdx.z) / sk) : 0;
    const int b_end = SPLIT_K ? ((nblk128 * ((int) blockIdx.z + 1)) / sk) : nblk128;
    if (b_start >= b_end) return;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* sx = reinterpret_cast<__half*>(smem_raw);
    __half* sw = sx + BM * LD;

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2];
    wm::fill_fragment(acc[0], 0.0f);
    wm::fill_fragment(acc[1], 0.0f);

    auto bf2_to_h2 = [](uint32_t b) -> uint32_t {
        const __half2 h = __floats2half2_rn(__uint_as_float(b << 16), __uint_as_float(b & 0xffff0000u));
        return *reinterpret_cast<const uint32_t*>(&h);
    };

    for (int blk = b_start; blk < b_end; ++blk) {
        const int k0 = blk * 128;
        for (int idx = tid; idx < BM * 16; idx += NT) {
            const int r = idx >> 4, c8 = idx & 15, mr = m0 + r;
            *reinterpret_cast<uint4*>(sx + r * LD + c8 * 8) =
                (mr < T) ? *reinterpret_cast<const uint4*>(xh + (size_t) mr * k + k0 + c8 * 8)
                         : make_uint4(0u, 0u, 0u, 0u);
        }
        for (int idx = tid; idx < BN * 16; idx += NT) {
            const int r = idx >> 4, c8 = idx & 15, nr = n0 + r;
            uint4 hv = make_uint4(0u, 0u, 0u, 0u);
            if (nr < n) {
                const uint4 bv = ld_cs_u4(reinterpret_cast<const uint4*>(w + (size_t) nr * ld + k0 + c8 * 8));
                hv = make_uint4(bf2_to_h2(bv.x), bf2_to_h2(bv.y), bf2_to_h2(bv.z), bf2_to_h2(bv.w));
            }
            *reinterpret_cast<uint4*>(sw + r * LD + c8 * 8) = hv;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
            wm::load_matrix_sync(fa, sx + wm_id * 16 * LD + kk, LD);
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
                wm::load_matrix_sync(fb, sw + (wn_id * 2 + f) * 16 * LD + kk, LD);
                wm::mma_sync(acc[f], fa, fb, acc[f]);
            }
        }
        __syncthreads();
    }

    float* wbuf = reinterpret_cast<float*>(smem_raw) + wp * 256;
    const int lane = tid & 31;
    const bool add_bias = (!SPLIT_K || blockIdx.z == 0) && (bias != nullptr);
#pragma unroll
    for (int f = 0; f < 2; ++f) {
        wm::store_matrix_sync(wbuf, acc[f], 16, wm::mem_row_major);
        __syncwarp();
        const int r0_w = m0 + wm_id * 16;
        const int c0_w = n0 + (wn_id * 2 + f) * 16;
#pragma unroll
        for (int i = lane; i < 256; i += 32) {
            const int mr = r0_w + (i >> 4);
            const int nc = c0_w + (i & 15);
            if (mr < T && nc < n) {
                float val = alpha * wbuf[i];
                if (add_bias) val += bias[nc];
                if constexpr (SPLIT_K) atomicAdd(&y[(size_t) mr * ycs + nc], val);
                else y[(size_t) mr * ycs + nc] = val;
            }
        }
        __syncwarp();
    }
#else
    (void) w; (void) ld; (void) k; (void) n; (void) T; (void) sk;
    (void) xh; (void) y; (void) ycs; (void) bias; (void) alpha;
#endif
}

static std::atomic<uint64_t> g_checked{0}, g_ready{0};

static bool dev_ready(int dev) {
    if (dev < 0 || dev >= 64) return false;
    const uint64_t bit = 1ull << dev;
    if ((g_checked.load(std::memory_order_acquire) & bit) != 0)
        return (g_ready.load(std::memory_order_acquire) & bit) != 0;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
        bool ok = (p.major >= 7);
        auto cfg = [&](auto kfn, size_t sm) -> bool {
            if (cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess)
                return false;
            (void) cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            return true;
        };
        if (ok) {
            ok = cfg(gemm_q5k_bk128_kernel<16, 4, false>, smem_bytes(16)) &&
                 cfg(gemm_q5k_bk128_kernel<16, 4, true>,  smem_bytes(16)) &&
                 cfg(gemm_q5k_bk128_kernel<32, 8, false>, smem_bytes(32)) &&
                 cfg(gemm_q5k_bk128_kernel<32, 8, true>,  smem_bytes(32)) &&
                 cfg(gemm_q5k_bk128_kernel<64, 8, false>, smem_bytes(64)) &&
                 cfg(gemm_q5k_bk128_kernel<64, 8, true>,  smem_bytes(64)) &&
                 cfg(gemm_q5k_multi_bk128_kernel,         smem_bytes(64)) &&
                 cfg(gemm_q5k_swiglu_bk128_kernel,        smem_bytes_swiglu()) &&
                 cfg(gemm_q8_0_bk128_kernel<false>,       smem_bytes_q8()) &&
                 cfg(gemm_q8_0_bk128_kernel<true>,        smem_bytes_q8()) &&
                 cfg(gemm_q8_0_multi_bk128_kernel<false>, smem_bytes_q8()) &&
                 cfg(gemm_q8_0_multi_bk128_kernel<true>,  smem_bytes_q8()) &&
                 cfg(gemm_bf16_bk128_kernel<false>,       smem_bytes_bf16()) &&
                 cfg(gemm_bf16_bk128_kernel<true>,        smem_bytes_bf16());
        }
        if (ok) g_ready.fetch_or(bit, std::memory_order_relaxed);
        g_checked.fetch_or(bit, std::memory_order_release);
        return ok;
    }
    return false;
}

}  // namespace q5k_wmma
#endif

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
// ---------------------------------------------------------------- Volta sm_70+ Multi-Group mma.m8n8k4 Dense GEMM
// 1x uint4 hdr LDG.128, hoisted qh LDG.128, fast __fdividef SwiGLU, reduced SwiGLU reg pressure, batched multi-job Q5_K.
namespace mma884 {

struct Acc8 {
    float v0, v1, v2, v3, v4, v5, v6, v7;
    __device__ __forceinline__ void zero() { v0 = v1 = v2 = v3 = v4 = v5 = v6 = v7 = 0.0f; }
    __device__ __forceinline__ void mma(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile(
            "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
            : "+f"(v0), "+f"(v1), "+f"(v2), "+f"(v3), "+f"(v4), "+f"(v5), "+f"(v6), "+f"(v7)
            : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
        (void) a0; (void) a1; (void) b0; (void) b1;
#endif
    }
};

__device__ __forceinline__ float sum_qp(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    return v + __shfl_xor_sync(0xffffffffu, v, 8);
}
__device__ __forceinline__ void reduce_qp(Acc8& a) {
    a.v0 = sum_qp(a.v0); a.v1 = sum_qp(a.v1); a.v2 = sum_qp(a.v2); a.v3 = sum_qp(a.v3);
    a.v4 = sum_qp(a.v4); a.v5 = sum_qp(a.v5); a.v6 = sum_qp(a.v6); a.v7 = sum_qp(a.v7);
}
__device__ __forceinline__ void q5k_hdr_sc_min(const uint4& hdr, int sb, int& s, int& m) {
    if (sb < 4) {
        const uint32_t sh = (uint32_t) (sb * 8);
        s = (int) ((hdr.y >> sh) & 63u);
        m = (int) ((hdr.z >> sh) & 63u);
    } else {
        const uint32_t j = (uint32_t) (sb - 4);
        const uint32_t sh = j * 8u;
        const uint32_t qj4 = (hdr.w >> sh) & 0xFFu;
        s = (int) ((qj4 & 0xFu) | (((hdr.y >> (sh + 6u)) & 3u) << 4));
        m = (int) ((qj4 >> 4)   | (((hdr.z >> (sh + 6u)) & 3u) << 4));
    }
}

template <int Warps, int TG, bool kPostScale = false>
__global__ void __launch_bounds__(Warps * 32, (Warps == 4 && TG == 1) ? 5 : ((Warps == 2 && TG == 1) ? 11 : (16 / Warps)))
q5k_mma884_kernel(const uint8_t* __restrict__ w, size_t ld, const __half* __restrict__ x,
                  float* __restrict__ y, size_t ycs, const float* __restrict__ bias, float alpha,
                  int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    constexpr int kRows = 8;
    __shared__ float partials[Warps][TG * 8][kRows + 1];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int row0 = (int) blockIdx.x * kRows;
    const int own_row = min(row0 + j, N - 1);
    const int nblk = K >> 8;
    const uint8_t* wrow = w + (size_t) own_row * ld;
    const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1);
    const int sb_off = qp >> 1;
    const int half16 = (qp & 1) * 16;
    const int qsh = sb_off * 4;
    const uint32_t c64 = 0x64006400u;
    const __half2 h64 = *reinterpret_cast<const __half2*>(&c64);

    Acc8 acc[TG];
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) acc[tg].zero();
    const uint4* x_ptr[TG];
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) {
        const int tok = min(tg * 8 + j, M - 1);
        x_ptr[tg] = reinterpret_cast<const uint4*>(x + (size_t) tok * K) + 2 * qp;
    }

    for (int blk = warp; blk < nblk; blk += Warps) {
        const uint8_t* bp = wrow + (size_t) blk * 176;
        // 1x uint4 header LDG.128 + hoisted qh LDG.128 outside pair=0..3
        const uint4 hdr = ld_cs_u4(reinterpret_cast<const uint4*>(bp));
        const uint4 hv  = ld_cs_u4(reinterpret_cast<const uint4*>(bp + 16 + half16));
        const float d = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
        const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
        const uint8_t* qs = bp + 48 + half16;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int win = blk * 4 + pair;
            const int sb = pair * 2 + sb_off;
            int isc, imn;
            q5k_hdr_sc_min(hdr, sb, isc, imn);
            const uint4 qv = ld_cs_u4(reinterpret_cast<const uint4*>(qs + pair * 32));
            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            uint32_t wreg[8];
            if constexpr (kPostScale && TG == 1) {
                // Opt-in DS4_Q5K_POSTSCALE=1 (fast 4x __hadd2 xsum + block-local c=0 FP32 RNE post-scaling)
                const float sc_own = __fmul_rn(d, (float) isc);
                const float mn_own = -__fmul_rn(dmin, (float) imn);
                const float sc0 = __shfl_sync(0xffffffffu, sc_own, strata::ds4::s46::mma884_scale_lane0(lane));
                const float sc2 = __shfl_sync(0xffffffffu, sc_own, strata::ds4::s46::mma884_scale_lane2(lane));
                const float mn0 = __shfl_sync(0xffffffffu, mn_own, strata::ds4::s46::mma884_scale_lane0(lane));
                const float mn2 = __shfl_sync(0xffffffffu, mn_own, strata::ds4::s46::mma884_scale_lane2(lane));
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t q4 = ((qw[g] >> qsh) & 0x0f0f0f0fu) | (((hw[g] >> sb) & 0x01010101u) << 4);
                    const uint32_t u0 = __byte_perm(q4, c64, 0x5150u);
                    const uint32_t u1 = __byte_perm(q4, c64, 0x5352u);
                    const __half2 p0 = __hsub2(*reinterpret_cast<const __half2*>(&u0), h64);
                    const __half2 p1 = __hsub2(*reinterpret_cast<const __half2*>(&u1), h64);
                    wreg[2 * g + 0] = *reinterpret_cast<const uint32_t*>(&p0);
                    wreg[2 * g + 1] = *reinterpret_cast<const uint32_t*>(&p1);
                }
                const uint4 xa = __ldg(x_ptr[0] + 8 * win);
                const uint4 xb = __ldg(x_ptr[0] + 8 * win + 1);
                const __half2 s01 = __hadd2(*reinterpret_cast<const __half2*>(&xa.x), *reinterpret_cast<const __half2*>(&xa.y));
                const __half2 s23 = __hadd2(*reinterpret_cast<const __half2*>(&xa.z), *reinterpret_cast<const __half2*>(&xa.w));
                const __half2 s45 = __hadd2(*reinterpret_cast<const __half2*>(&xb.x), *reinterpret_cast<const __half2*>(&xb.y));
                const __half2 s67 = __hadd2(*reinterpret_cast<const __half2*>(&xb.z), *reinterpret_cast<const __half2*>(&xb.w));
                const float2 sf = __half22float2(__hadd2(__hadd2(s01, s23), __hadd2(s45, s67)));
                const float xsum_own = sf.x + sf.y;
                const float xs0 = __shfl_sync(0xffffffffu, xsum_own, strata::ds4::s47::mma884_tok_lane0(lane));
                const float xs1 = __shfl_sync(0xffffffffu, xsum_own, strata::ds4::s47::mma884_tok_lane1(lane));
                const float xs4 = __shfl_sync(0xffffffffu, xsum_own, strata::ds4::s47::mma884_tok_lane4(lane));
                const float xs5 = __shfl_sync(0xffffffffu, xsum_own, strata::ds4::s47::mma884_tok_lane5(lane));
                Acc8 bacc;
                bacc.zero();
                bacc.mma(wreg[0], wreg[1], xa.x, xa.y);
                bacc.mma(wreg[2], wreg[3], xa.z, xa.w);
                bacc.mma(wreg[4], wreg[5], xb.x, xb.y);
                bacc.mma(wreg[6], wreg[7], xb.z, xb.w);
                acc[0].v0 = __fmaf_rn(sc0, bacc.v0, __fmaf_rn(mn0, xs0, acc[0].v0));
                acc[0].v1 = __fmaf_rn(sc0, bacc.v1, __fmaf_rn(mn0, xs1, acc[0].v1));
                acc[0].v2 = __fmaf_rn(sc2, bacc.v2, __fmaf_rn(mn2, xs0, acc[0].v2));
                acc[0].v3 = __fmaf_rn(sc2, bacc.v3, __fmaf_rn(mn2, xs1, acc[0].v3));
                acc[0].v4 = __fmaf_rn(sc0, bacc.v4, __fmaf_rn(mn0, xs4, acc[0].v4));
                acc[0].v5 = __fmaf_rn(sc0, bacc.v5, __fmaf_rn(mn0, xs5, acc[0].v5));
                acc[0].v6 = __fmaf_rn(sc2, bacc.v6, __fmaf_rn(mn2, xs4, acc[0].v6));
                acc[0].v7 = __fmaf_rn(sc2, bacc.v7, __fmaf_rn(mn2, xs5, acc[0].v7));
            } else {
                const __half2 hsf = __float2half2_rn(__fmul_rn(d, (float) isc));
                const __half2 hmf = __float2half2_rn(-__fmul_rn(dmin, (float) imn));
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t q4 = ((qw[g] >> qsh) & 0x0f0f0f0fu) | (((hw[g] >> sb) & 0x01010101u) << 4);
                    const uint32_t u0 = __byte_perm(q4, c64, 0x5150u);
                    const uint32_t u1 = __byte_perm(q4, c64, 0x5352u);
                    const __half2 p0 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u0), h64), hsf, hmf);
                    const __half2 p1 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u1), h64), hsf, hmf);
                    wreg[2 * g + 0] = *reinterpret_cast<const uint32_t*>(&p0);
                    wreg[2 * g + 1] = *reinterpret_cast<const uint32_t*>(&p1);
                }
#pragma unroll
                for (int tg = 0; tg < TG; ++tg) {
                    const uint4 xa = __ldg(x_ptr[tg] + 8 * win);
                    const uint4 xb = __ldg(x_ptr[tg] + 8 * win + 1);
                    acc[tg].mma(wreg[0], wreg[1], xa.x, xa.y);
                    acc[tg].mma(wreg[2], wreg[3], xa.z, xa.w);
                    acc[tg].mma(wreg[4], wreg[5], xb.x, xb.y);
                    acc[tg].mma(wreg[6], wreg[7], xb.z, xb.w);
                }
            }
        }
    }
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) {
        reduce_qp(acc[tg]);
        if (qp == 0) {
            const int ct = tg * 8 + 2 * ((lane >> 1) & 1);
            partials[warp][ct + 0][c_row] = acc[tg].v0;
            partials[warp][ct + 1][c_row] = acc[tg].v1;
            partials[warp][ct + 0][c_row + 2] = acc[tg].v2;
            partials[warp][ct + 1][c_row + 2] = acc[tg].v3;
            partials[warp][ct + 4][c_row] = acc[tg].v4;
            partials[warp][ct + 5][c_row] = acc[tg].v5;
            partials[warp][ct + 4][c_row + 2] = acc[tg].v6;
            partials[warp][ct + 5][c_row + 2] = acc[tg].v7;
        }
    }
    __syncthreads();
    for (int e = tid; e < TG * 64; e += Warps * 32) {
        const int ot = e >> 3, r = e & 7;
        if (ot < M && row0 + r < N) {
            float s = 0.0f;
#pragma unroll
            for (int ww = 0; ww < Warps; ++ww) s += partials[ww][ot][r];
            const int out_r = row0 + r;
            y[(size_t) ot * ycs + out_r] = alpha * s + (bias != nullptr ? bias[out_r] : 0.0f);
        }
    }
#else
    (void) w; (void) ld; (void) x; (void) y; (void) ycs; (void) bias; (void) alpha; (void) M; (void) N; (void) K;
#endif
}

// Multi-job batched Q5_K MMA884 (wo_a 4x(512->1024) in 1 convert + 1 GEMM launch instead of 8 launches!)
struct MultiXConvArgs {
    const float* xf[8];
    size_t xf_cs[8];
    __half* xh[8];
    int nu;
    int ncol;
    int k;
};

__global__ void __launch_bounds__(kThreads) convert_x_multi_kernel(const MultiXConvArgs A) {
    const int u = (int) blockIdx.y;
    if (u >= A.nu) return;
    const float* xf = A.xf[u];
    const size_t xf_cs = A.xf_cs[u];
    __half* xh = A.xh[u];
    const int k = A.k, ncol = A.ncol;
    const size_t total = (size_t) ncol * (size_t) k;
    const bool vec4_ok = ((k & 3) == 0) && ((xf_cs & 3) == 0) && (((uintptr_t) xf & 15u) == 0);
    if (vec4_ok) {
        const size_t n4 = total >> 2;
        const size_t k4 = (size_t) k >> 2;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
            const size_t c = i / k4;
            const size_t o = (i - c * k4) << 2;
            const float4 f = *reinterpret_cast<const float4*>(xf + c * xf_cs + o);
            const __half2 a = __floats2half2_rn(f.x, f.y);
            const __half2 b = __floats2half2_rn(f.z, f.w);
            *reinterpret_cast<uint2*>(xh + (i << 2)) =
                make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&b));
        }
    } else {
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
            const size_t c = i / (size_t) k;
            const size_t o = i - c * (size_t) k;
            xh[i] = __float2half_rn(xf[c * xf_cs + o]);
        }
    }
}

template <int Warps, int TG>
__global__ void __launch_bounds__(Warps * 32, (Warps == 4 && TG == 1) ? 5 : (16 / Warps))
q5k_mma884_multi_kernel(const q5k_wmma::MultiQ5kWmmaArgs A) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int job = (int) blockIdx.y;
    if (job >= A.nj) return;
    const int M = A.T, N = A.n[job], K = A.k;
    constexpr int kRows = 8;
    const int row0 = (int) blockIdx.x * kRows;
    if (row0 >= N) return;

    __shared__ float partials[Warps][TG * 8][kRows + 1];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int own_row = min(row0 + j, N - 1);
    const int nblk = K >> 8;
    const uint8_t* wrow = A.w[job] + (size_t) own_row * A.ld[job];
    const __half* x = A.xh[job];
    const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1);
    const int sb_off = qp >> 1;
    const int half16 = (qp & 1) * 16;
    const int qsh = sb_off * 4;
    const uint32_t c64 = 0x64006400u;
    const __half2 h64 = *reinterpret_cast<const __half2*>(&c64);

    Acc8 acc[TG];
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) acc[tg].zero();
    const uint4* x_ptr[TG];
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) {
        const int tok = min(tg * 8 + j, M - 1);
        x_ptr[tg] = reinterpret_cast<const uint4*>(x + (size_t) tok * K) + 2 * qp;
    }

    for (int blk = warp; blk < nblk; blk += Warps) {
        const uint8_t* bp = wrow + (size_t) blk * 176;
        const uint4 hdr = ld_cs_u4(reinterpret_cast<const uint4*>(bp));
        const uint4 hv  = ld_cs_u4(reinterpret_cast<const uint4*>(bp + 16 + half16));
        const float d = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
        const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
        const uint8_t* qs = bp + 48 + half16;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int win = blk * 4 + pair;
            const int sb = pair * 2 + sb_off;
            int isc, imn;
            q5k_hdr_sc_min(hdr, sb, isc, imn);
            const __half2 hsf = __float2half2_rn(__fmul_rn(d, (float) isc));
            const __half2 hmf = __float2half2_rn(-__fmul_rn(dmin, (float) imn));
            const uint4 qv = ld_cs_u4(reinterpret_cast<const uint4*>(qs + pair * 32));
            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            uint32_t wreg[8];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t q4 = ((qw[g] >> qsh) & 0x0f0f0f0fu) | (((hw[g] >> sb) & 0x01010101u) << 4);
                const uint32_t u0 = __byte_perm(q4, c64, 0x5150u);
                const uint32_t u1 = __byte_perm(q4, c64, 0x5352u);
                const __half2 p0 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u0), h64), hsf, hmf);
                const __half2 p1 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u1), h64), hsf, hmf);
                wreg[2 * g + 0] = *reinterpret_cast<const uint32_t*>(&p0);
                wreg[2 * g + 1] = *reinterpret_cast<const uint32_t*>(&p1);
            }
#pragma unroll
            for (int tg = 0; tg < TG; ++tg) {
                const uint4 xa = __ldg(x_ptr[tg] + 8 * win);
                const uint4 xb = __ldg(x_ptr[tg] + 8 * win + 1);
                acc[tg].mma(wreg[0], wreg[1], xa.x, xa.y);
                acc[tg].mma(wreg[2], wreg[3], xa.z, xa.w);
                acc[tg].mma(wreg[4], wreg[5], xb.x, xb.y);
                acc[tg].mma(wreg[6], wreg[7], xb.z, xb.w);
            }
        }
    }
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) {
        reduce_qp(acc[tg]);
        if (qp == 0) {
            const int ct = tg * 8 + 2 * ((lane >> 1) & 1);
            partials[warp][ct + 0][c_row] = acc[tg].v0;
            partials[warp][ct + 1][c_row] = acc[tg].v1;
            partials[warp][ct + 0][c_row + 2] = acc[tg].v2;
            partials[warp][ct + 1][c_row + 2] = acc[tg].v3;
            partials[warp][ct + 4][c_row] = acc[tg].v4;
            partials[warp][ct + 5][c_row] = acc[tg].v5;
            partials[warp][ct + 4][c_row + 2] = acc[tg].v6;
            partials[warp][ct + 5][c_row + 2] = acc[tg].v7;
        }
    }
    __syncthreads();
    const float alpha = A.alpha[job];
    const float* bias = A.bias[job];
    float* y = A.y[job];
    const size_t ycs = A.ycs[job];
    for (int e = tid; e < TG * 64; e += Warps * 32) {
        const int ot = e >> 3, r = e & 7;
        if (ot < M && row0 + r < N) {
            float s = 0.0f;
#pragma unroll
            for (int ww = 0; ww < Warps; ++ww) s += partials[ww][ot][r];
            const int out_r = row0 + r;
            y[(size_t) ot * ycs + out_r] = alpha * s + (bias != nullptr ? bias[out_r] : 0.0f);
        }
    }
#else
    (void) A;
#endif
}

// Fused Q5_K s1 + s3 + SwiGLU (2D grid(m_chunks, n_tiles) for 4-CTA/SM + L2 weight sharing at T=64,
// inline sequential w1/w3 kills 128 CALLs and cuts live regs <= 120, 0 spills!)
template <int Warps, int TG, int MinBlk = (16 / Warps)>
__global__ void __launch_bounds__(Warps * 32, MinBlk)
q5k_mma884_swiglu_kernel(const uint8_t* __restrict__ w1, size_t ld1,
                         const uint8_t* __restrict__ w3, size_t ld3,
                         const __half* __restrict__ x, float* __restrict__ out, size_t ocs,
                         float limit, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    constexpr int kRows = 8;
    if ((int) blockIdx.x * (TG * 8) >= M || (int) blockIdx.y * kRows >= N) return;

    // Alias per-thread hdr3/hv3 staging onto pg+pu SMEM (unused until epilogue): 0 extra SMEM, 0 barriers, 0 spills!
    __shared__ union {
        struct {
            float pg[Warps][TG * 8][kRows + 1];
            float pu[Warps][TG * 8][kRows + 1];
        } p;
        uint4 stage3[(TG == 4) ? (Warps * 32) : 1][2];
    } sm;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int own_row = min((int) blockIdx.y * kRows + j, N - 1);
    const int nblk = K >> 8;
    const uint8_t* wr1 = w1 + (size_t) own_row * ld1;
    const uint8_t* wr3 = w3 + (size_t) own_row * ld3;
    const uint32_t c64 = 0x64006400u;
    const __half2 h64 = *reinterpret_cast<const __half2*>(&c64);

    const int sb_off = qp >> 1, half16 = (qp & 1) * 16, qsh = sb_off * 4;

    Acc8 ag[TG], au[TG];
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) { ag[tg].zero(); au[tg].zero(); }

    if constexpr (TG == 1) {
        const int tok0 = min((int) blockIdx.x * 8 + j, M - 1);
        const uint4* xp0 = reinterpret_cast<const uint4*>(x + (size_t) tok0 * K) + 2 * qp;
        for (int blk = warp; blk < nblk; blk += Warps) {
#pragma unroll
            for (int mat = 0; mat < 2; ++mat) {
                const uint8_t* bp = (mat == 0 ? wr1 : wr3) + (size_t) blk * 176;
                const uint4 hdr = ld_cs_u4(reinterpret_cast<const uint4*>(bp));
                const uint4 hv  = ld_cs_u4(reinterpret_cast<const uint4*>(bp + 16 + half16));
                const float d = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
                const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
                const uint8_t* qs = bp + 48 + half16;
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const int win = blk * 4 + pair;
                    const int sb = pair * 2 + sb_off;
                    int isc, imn;
                    q5k_hdr_sc_min(hdr, sb, isc, imn);
                    const __half2 hsf = __float2half2_rn(__fmul_rn(d, (float) isc));
                    const __half2 hmf = __float2half2_rn(-__fmul_rn(dmin, (float) imn));
                    const uint4 qv = ld_cs_u4(reinterpret_cast<const uint4*>(qs + pair * 32));
                    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
                    uint32_t wreg[8];
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const uint32_t q4 = ((qw[g] >> qsh) & 0x0f0f0f0fu) | (((hw[g] >> sb) & 0x01010101u) << 4);
                        const uint32_t u0 = __byte_perm(q4, c64, 0x5150u);
                        const uint32_t u1 = __byte_perm(q4, c64, 0x5352u);
                        const __half2 p0 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u0), h64), hsf, hmf);
                        const __half2 p1 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u1), h64), hsf, hmf);
                        wreg[2 * g + 0] = *reinterpret_cast<const uint32_t*>(&p0);
                        wreg[2 * g + 1] = *reinterpret_cast<const uint32_t*>(&p1);
                    }
                    const uint4 xa = __ldg(xp0 + 8 * win);
                    const uint4 xb = __ldg(xp0 + 8 * win + 1);
                    if (mat == 0) {
                        ag[0].mma(wreg[0], wreg[1], xa.x, xa.y);
                        ag[0].mma(wreg[2], wreg[3], xa.z, xa.w);
                        ag[0].mma(wreg[4], wreg[5], xb.x, xb.y);
                        ag[0].mma(wreg[6], wreg[7], xb.z, xb.w);
                    } else {
                        au[0].mma(wreg[0], wreg[1], xa.x, xa.y);
                        au[0].mma(wreg[2], wreg[3], xa.z, xa.w);
                        au[0].mma(wreg[4], wreg[5], xb.x, xb.y);
                        au[0].mma(wreg[6], wreg[7], xb.z, xb.w);
                    }
                }
            }
        }
    } else {
        for (int blk = warp; blk < nblk; blk += Warps) {
            const uint4 hdr1 = ld_cs_u4(reinterpret_cast<const uint4*>(wr1 + (size_t) blk * 176));
            const uint4 hv1  = ld_cs_u4(reinterpret_cast<const uint4*>(wr1 + (size_t) blk * 176 + 16 + half16));
            const float d1 = __half2float(__ushort_as_half((uint16_t) (hdr1.x & 0xFFFFu)));
            const float dm1 = __half2float(__ushort_as_half((uint16_t) (hdr1.x >> 16)));
            const uint32_t hw1[4] = {hv1.x, hv1.y, hv1.z, hv1.w};
            const uint8_t* qs1 = wr1 + (size_t) blk * 176 + 48 + half16;

            if constexpr (TG == 4) {
                sm.stage3[tid][0] = ld_cs_u4(reinterpret_cast<const uint4*>(wr3 + (size_t) blk * 176));
                sm.stage3[tid][1] = ld_cs_u4(reinterpret_cast<const uint4*>(wr3 + (size_t) blk * 176 + 16 + half16));
            }
            const uint4 hdr3_r = (TG == 4) ? make_uint4(0u, 0u, 0u, 0u) : ld_cs_u4(reinterpret_cast<const uint4*>(wr3 + (size_t) blk * 176));
            const uint4 hv3_r  = (TG == 4) ? make_uint4(0u, 0u, 0u, 0u) : ld_cs_u4(reinterpret_cast<const uint4*>(wr3 + (size_t) blk * 176 + 16 + half16));
            const uint8_t* qs3 = wr3 + (size_t) blk * 176 + 48 + half16;

#pragma unroll 1
            for (int pair = 0; pair < 4; ++pair) {
                const int win = blk * 4 + pair;
                const int sb = pair * 2 + sb_off;
                int isc1, imn1;
                q5k_hdr_sc_min(hdr1, sb, isc1, imn1);
                const __half2 hsf1 = __float2half2_rn(__fmul_rn(d1, (float) isc1));
                const __half2 hmf1 = __float2half2_rn(-__fmul_rn(dm1, (float) imn1));
                const uint4 qv1 = ld_cs_u4(reinterpret_cast<const uint4*>(qs1 + pair * 32));
                const uint32_t qw1[4] = {qv1.x, qv1.y, qv1.z, qv1.w};
                uint32_t w1r[8];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t q4a = ((qw1[g] >> qsh) & 0x0f0f0f0fu) | (((hw1[g] >> sb) & 0x01010101u) << 4);
                    const uint32_t u0a = __byte_perm(q4a, c64, 0x5150u);
                    const uint32_t u1a = __byte_perm(q4a, c64, 0x5352u);
                    const __half2 p0a = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u0a), h64), hsf1, hmf1);
                    const __half2 p1a = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u1a), h64), hsf1, hmf1);
                    w1r[2 * g + 0] = *reinterpret_cast<const uint32_t*>(&p0a);
                    w1r[2 * g + 1] = *reinterpret_cast<const uint32_t*>(&p1a);
                }

                uint4 hdr3, hv3;
                if constexpr (TG == 4) {
                    hdr3 = sm.stage3[tid][0];
                    hv3  = sm.stage3[tid][1];
                } else {
                    hdr3 = hdr3_r;
                    hv3  = hv3_r;
                }
                int isc3, imn3;
                q5k_hdr_sc_min(hdr3, sb, isc3, imn3);
                const float d3 = __half2float(__ushort_as_half((uint16_t) (hdr3.x & 0xFFFFu)));
                const float dm3 = __half2float(__ushort_as_half((uint16_t) (hdr3.x >> 16)));
                const __half2 hsf3 = __float2half2_rn(__fmul_rn(d3, (float) isc3));
                const __half2 hmf3 = __float2half2_rn(-__fmul_rn(dm3, (float) imn3));
                const uint4 qv3 = ld_cs_u4(reinterpret_cast<const uint4*>(qs3 + pair * 32));
                const uint32_t qw3[4] = {qv3.x, qv3.y, qv3.z, qv3.w};
                const uint32_t hw3[4] = {hv3.x, hv3.y, hv3.z, hv3.w};
                uint32_t w3r[8];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t q4b = ((qw3[g] >> qsh) & 0x0f0f0f0fu) | (((hw3[g] >> sb) & 0x01010101u) << 4);
                    const uint32_t u0b = __byte_perm(q4b, c64, 0x5150u);
                    const uint32_t u1b = __byte_perm(q4b, c64, 0x5352u);
                    const __half2 p0b = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u0b), h64), hsf3, hmf3);
                    const __half2 p1b = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u1b), h64), hsf3, hmf3);
                    w3r[2 * g + 0] = *reinterpret_cast<const uint32_t*>(&p0b);
                    w3r[2 * g + 1] = *reinterpret_cast<const uint32_t*>(&p1b);
                }

#pragma unroll
                for (int tg = 0; tg < TG; ++tg) {
                    const int tok = min((int) blockIdx.x * (TG * 8) + tg * 8 + j, M - 1);
                    const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t) tok * K) + 2 * qp + 8 * win;
                    const uint4 xa = __ldg(xp);
                    const uint4 xb = __ldg(xp + 1);
                    ag[tg].mma(w1r[0], w1r[1], xa.x, xa.y);
                    ag[tg].mma(w1r[2], w1r[3], xa.z, xa.w);
                    ag[tg].mma(w1r[4], w1r[5], xb.x, xb.y);
                    ag[tg].mma(w1r[6], w1r[7], xb.z, xb.w);
                    au[tg].mma(w3r[0], w3r[1], xa.x, xa.y);
                    au[tg].mma(w3r[2], w3r[3], xa.z, xa.w);
                    au[tg].mma(w3r[4], w3r[5], xb.x, xb.y);
                    au[tg].mma(w3r[6], w3r[7], xb.z, xb.w);
                }
            }
        }
    }
    if constexpr (TG == 4) __syncthreads();
    const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1);
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) {
        reduce_qp(ag[tg]);
        reduce_qp(au[tg]);
        if (qp == 0) {
            const int ct = tg * 8 + 2 * ((lane >> 1) & 1);
            sm.p.pg[warp][ct + 0][c_row] = ag[tg].v0; sm.p.pg[warp][ct + 1][c_row] = ag[tg].v1;
            sm.p.pg[warp][ct + 0][c_row + 2] = ag[tg].v2; sm.p.pg[warp][ct + 1][c_row + 2] = ag[tg].v3;
            sm.p.pg[warp][ct + 4][c_row] = ag[tg].v4; sm.p.pg[warp][ct + 5][c_row] = ag[tg].v5;
            sm.p.pg[warp][ct + 4][c_row + 2] = ag[tg].v6; sm.p.pg[warp][ct + 5][c_row + 2] = ag[tg].v7;
            sm.p.pu[warp][ct + 0][c_row] = au[tg].v0; sm.p.pu[warp][ct + 1][c_row] = au[tg].v1;
            sm.p.pu[warp][ct + 0][c_row + 2] = au[tg].v2; sm.p.pu[warp][ct + 1][c_row + 2] = au[tg].v3;
            sm.p.pu[warp][ct + 4][c_row] = au[tg].v4; sm.p.pu[warp][ct + 5][c_row] = au[tg].v5;
            sm.p.pu[warp][ct + 4][c_row + 2] = au[tg].v6; sm.p.pu[warp][ct + 5][c_row + 2] = au[tg].v7;
        }
    }
    __syncthreads();
    const int m0 = (int) blockIdx.x * (TG * 8);
    const int row0 = (int) blockIdx.y * kRows;
    const int mc = min(TG * 8, M - m0);
    float* om = out + (size_t) m0 * ocs;
    for (int e = tid; e < TG * 64; e += Warps * 32) {
        const int ot = e >> 3, r = e & 7;
        if (ot < mc && row0 + r < N) {
            float sg = 0.0f, su = 0.0f;
#pragma unroll
            for (int ww = 0; ww < Warps; ++ww) { sg += sm.p.pg[ww][ot][r]; su += sm.p.pu[ww][ot][r]; }
            om[(size_t) ot * ocs + (row0 + r)] = q5k_swiglu_fast(sg, su, limit);
        }
    }
#else
    (void) w1; (void) ld1; (void) w3; (void) ld3; (void) x; (void) out; (void) ocs; (void) limit; (void) M; (void) N; (void) K;
#endif
}

// Q8_0 Multi-Group MMA884: exact 0x5C00 ((q ^ 0x80) - 384.0) bit-trick, 0 SMEM LUT, 0 spills!
template <int Warps, int TG>
__global__ void __launch_bounds__(Warps * 32, 16 / Warps)
q8_0_mma884_kernel(const uint8_t* __restrict__ w, size_t ld, const __half* __restrict__ x,
                   float* __restrict__ y, size_t ycs, const float* __restrict__ bias, float alpha,
                   int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    constexpr int kRows = 8;
    __shared__ float partials[Warps][TG * 8][kRows + 1];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int row0 = (int) blockIdx.x * kRows;
    const int own_row = min(row0 + j, N - 1);
    const int nwin = K >> 6;
    const uint8_t* wrow = w + (size_t) own_row * ld;
    const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1);
    const int b_off = qp >> 1;
    const int h16 = (qp & 1) * 16;
    const uint32_t c64 = 0x64006400u;
    const uint32_t c1152_u = 0x64806480u;
    const __half2 c1152 = *reinterpret_cast<const __half2*>(&c1152_u);

    Acc8 acc[TG];
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) acc[tg].zero();
    const uint4* x_ptr[TG];
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) {
        const int tok = min(tg * 8 + j, M - 1);
        x_ptr[tg] = reinterpret_cast<const uint4*>(x + (size_t) tok * K) + 2 * qp;
    }

    const int sl0 = strata::ds4::s46::mma884_scale_lane0(lane);
    const int sl2 = strata::ds4::s46::mma884_scale_lane2(lane);
#pragma unroll 1
    for (int win = warp; win < nwin; win += Warps) {
        const uint8_t* bp = wrow + (size_t) (win * 2 + b_off) * 34;
        // Wave S46-B (Khattak & Mikaitis 2026 [3830409.pdf]): keep exact int8 [-128,127] weights unscaled in FP16
        // (0 __hmul2 in K-loop, 0 FP16 subnormal underflow), accumulate block-local c=0 in HMMA.884, then apply
        // owning row scales ONCE per block in IEEE-754 FP32 RNE (eliminating V100 n_eab=0 cross-K truncation drift).
        const float d_own = __half2float(__ushort_as_half(ld_cs_u16(bp)));
        const float d0 = __shfl_sync(0xffffffffu, d_own, sl0);
        const float d2 = __shfl_sync(0xffffffffu, d_own, sl2);
        const uint8_t* qs = bp + 2 + h16;
        uint32_t wreg[8];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = ld2_cs(qs + 4 * g) ^ 0x80808080u;
            const uint32_t u0 = __byte_perm(q4, c64, 0x5150u);
            const uint32_t u1 = __byte_perm(q4, c64, 0x5352u);
            const __half2 p0 = __hsub2(*reinterpret_cast<const __half2*>(&u0), c1152);
            const __half2 p1 = __hsub2(*reinterpret_cast<const __half2*>(&u1), c1152);
            wreg[2 * g + 0] = *reinterpret_cast<const uint32_t*>(&p0);
            wreg[2 * g + 1] = *reinterpret_cast<const uint32_t*>(&p1);
        }
#pragma unroll
        for (int tg = 0; tg < TG; ++tg) {
            const uint4 xa = __ldg(x_ptr[tg] + 8 * win);
            const uint4 xb = __ldg(x_ptr[tg] + 8 * win + 1);
            Acc8 bacc;
            bacc.zero();
            bacc.mma(wreg[0], wreg[1], xa.x, xa.y);
            bacc.mma(wreg[2], wreg[3], xa.z, xa.w);
            bacc.mma(wreg[4], wreg[5], xb.x, xb.y);
            bacc.mma(wreg[6], wreg[7], xb.z, xb.w);
            acc[tg].v0 = __fmaf_rn(d0, bacc.v0, acc[tg].v0);
            acc[tg].v1 = __fmaf_rn(d0, bacc.v1, acc[tg].v1);
            acc[tg].v2 = __fmaf_rn(d2, bacc.v2, acc[tg].v2);
            acc[tg].v3 = __fmaf_rn(d2, bacc.v3, acc[tg].v3);
            acc[tg].v4 = __fmaf_rn(d0, bacc.v4, acc[tg].v4);
            acc[tg].v5 = __fmaf_rn(d0, bacc.v5, acc[tg].v5);
            acc[tg].v6 = __fmaf_rn(d2, bacc.v6, acc[tg].v6);
            acc[tg].v7 = __fmaf_rn(d2, bacc.v7, acc[tg].v7);
        }
    }
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) {
        reduce_qp(acc[tg]);
        if (qp == 0) {
            const int ct = tg * 8 + 2 * ((lane >> 1) & 1);
            partials[warp][ct + 0][c_row] = acc[tg].v0;
            partials[warp][ct + 1][c_row] = acc[tg].v1;
            partials[warp][ct + 0][c_row + 2] = acc[tg].v2;
            partials[warp][ct + 1][c_row + 2] = acc[tg].v3;
            partials[warp][ct + 4][c_row] = acc[tg].v4;
            partials[warp][ct + 5][c_row] = acc[tg].v5;
            partials[warp][ct + 4][c_row + 2] = acc[tg].v6;
            partials[warp][ct + 5][c_row + 2] = acc[tg].v7;
        }
    }
    __syncthreads();
    for (int e = tid; e < TG * 64; e += Warps * 32) {
        const int ot = e >> 3, r = e & 7;
        if (ot < M && row0 + r < N) {
            float s = 0.0f;
#pragma unroll
            for (int ww = 0; ww < Warps; ++ww) s += partials[ww][ot][r];
            const int out_r = row0 + r;
            y[(size_t) ot * ycs + out_r] = alpha * s + (bias != nullptr ? bias[out_r] : 0.0f);
        }
    }
#else
    (void) w; (void) ld; (void) x; (void) y; (void) ycs; (void) bias; (void) alpha; (void) M; (void) N; (void) K;
#endif
}

// Flattened 1D-tile Grouped Q8_0 Multi-Group MMA884 (eliminates 3 launches & idle-SM gaps on {1280,512,512,512}!)
template <int Warps, int TG>
__global__ void __launch_bounds__(Warps * 32, (Warps == 4 && TG == 4) ? 5 : (16 / Warps))
q8_0_mma884_multi_kernel(const q5k_wmma::MultiQ8WmmaArgs A) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    constexpr int kRows = 8;
    const int flat_tx = (int) blockIdx.x;
    int job = 0;
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        if (i < A.nj && flat_tx >= A.tile_off[i]) job = i;
    }
    const int M = A.T, N = A.n[job], K = A.k;
    const int row0 = (flat_tx - A.tile_off[job]) * kRows;
    if (row0 >= N) return;

    __shared__ float partials[Warps][TG * 8][kRows + 1];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int own_row = min(row0 + j, N - 1);
    const int nwin = K >> 6;
    const uint8_t* wrow = A.w[job] + (size_t) own_row * A.ld[job];
    const __half* x = A.xh[job];
    const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1);
    const int b_off = qp >> 1;
    const int h16 = (qp & 1) * 16;
    const uint32_t c64 = 0x64006400u;
    const uint32_t c1152_u = 0x64806480u;
    const __half2 c1152 = *reinterpret_cast<const __half2*>(&c1152_u);

    Acc8 acc[TG];
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) acc[tg].zero();
    const uint4* xbase = reinterpret_cast<const uint4*>(x) + 2 * qp;
    int tok_u4[TG];
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) tok_u4[tg] = min(tg * 8 + j, M - 1) * (K >> 3);

    const int sl0 = strata::ds4::s46::mma884_scale_lane0(lane);
    const int sl2 = strata::ds4::s46::mma884_scale_lane2(lane);
#pragma unroll 1
    for (int win = warp; win < nwin; win += Warps) {
        const uint8_t* bp = wrow + (size_t) (win * 2 + b_off) * 34;
        const uint16_t d16 = ld_cs_u16(bp);
        const uint8_t* qs = bp + 2 + h16;
        if constexpr (TG <= 2) {
            const float d_own = __half2float(__ushort_as_half(d16));
            const float d0 = __shfl_sync(0xffffffffu, d_own, sl0);
            const float d2 = __shfl_sync(0xffffffffu, d_own, sl2);
            uint32_t wreg[8];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t q4 = ld2_cs(qs + 4 * g) ^ 0x80808080u;
                const uint32_t u0 = __byte_perm(q4, c64, 0x5150u);
                const uint32_t u1 = __byte_perm(q4, c64, 0x5352u);
                const __half2 p0 = __hsub2(*reinterpret_cast<const __half2*>(&u0), c1152);
                const __half2 p1 = __hsub2(*reinterpret_cast<const __half2*>(&u1), c1152);
                wreg[2 * g + 0] = *reinterpret_cast<const uint32_t*>(&p0);
                wreg[2 * g + 1] = *reinterpret_cast<const uint32_t*>(&p1);
            }
#pragma unroll
            for (int tg = 0; tg < TG; ++tg) {
                const uint4* xp = xbase + tok_u4[tg] + 8 * win;
                const uint4 xa = __ldg(xp);
                const uint4 xb = __ldg(xp + 1);
                Acc8 bacc;
                bacc.zero();
                bacc.mma(wreg[0], wreg[1], xa.x, xa.y);
                bacc.mma(wreg[2], wreg[3], xa.z, xa.w);
                bacc.mma(wreg[4], wreg[5], xb.x, xb.y);
                bacc.mma(wreg[6], wreg[7], xb.z, xb.w);
                acc[tg].v0 = __fmaf_rn(d0, bacc.v0, acc[tg].v0);
                acc[tg].v1 = __fmaf_rn(d0, bacc.v1, acc[tg].v1);
                acc[tg].v2 = __fmaf_rn(d2, bacc.v2, acc[tg].v2);
                acc[tg].v3 = __fmaf_rn(d2, bacc.v3, acc[tg].v3);
                acc[tg].v4 = __fmaf_rn(d0, bacc.v4, acc[tg].v4);
                acc[tg].v5 = __fmaf_rn(d0, bacc.v5, acc[tg].v5);
                acc[tg].v6 = __fmaf_rn(d2, bacc.v6, acc[tg].v6);
                acc[tg].v7 = __fmaf_rn(d2, bacc.v7, acc[tg].v7);
            }
        } else {
            const __half2 hd = __half2half2(__ushort_as_half(d16));
            uint32_t wreg[8];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t q4 = ld2_cs(qs + 4 * g) ^ 0x80808080u;
                const uint32_t u0 = __byte_perm(q4, c64, 0x5150u);
                const uint32_t u1 = __byte_perm(q4, c64, 0x5352u);
                const __half2 p0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u0), c1152), hd);
                const __half2 p1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u1), c1152), hd);
                wreg[2 * g + 0] = *reinterpret_cast<const uint32_t*>(&p0);
                wreg[2 * g + 1] = *reinterpret_cast<const uint32_t*>(&p1);
            }
#pragma unroll
            for (int tg = 0; tg < TG; ++tg) {
                const uint4* xp = xbase + tok_u4[tg] + 8 * win;
                const uint4 xa = __ldg(xp);
                const uint4 xb = __ldg(xp + 1);
                acc[tg].mma(wreg[0], wreg[1], xa.x, xa.y);
                acc[tg].mma(wreg[2], wreg[3], xa.z, xa.w);
                acc[tg].mma(wreg[4], wreg[5], xb.x, xb.y);
                acc[tg].mma(wreg[6], wreg[7], xb.z, xb.w);
            }
        }
    }
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) {
        reduce_qp(acc[tg]);
        if (qp == 0) {
            const int ct = tg * 8 + 2 * ((lane >> 1) & 1);
            partials[warp][ct + 0][c_row] = acc[tg].v0;
            partials[warp][ct + 1][c_row] = acc[tg].v1;
            partials[warp][ct + 0][c_row + 2] = acc[tg].v2;
            partials[warp][ct + 1][c_row + 2] = acc[tg].v3;
            partials[warp][ct + 4][c_row] = acc[tg].v4;
            partials[warp][ct + 5][c_row] = acc[tg].v5;
            partials[warp][ct + 4][c_row + 2] = acc[tg].v6;
            partials[warp][ct + 5][c_row + 2] = acc[tg].v7;
        }
    }
    __syncthreads();
    const float alpha = A.alpha[job];
    const float* bias = A.bias[job];
    float* y = A.y[job];
    const size_t ycs = A.ycs[job];
    for (int e = tid; e < TG * 64; e += Warps * 32) {
        const int ot = e >> 3, r = e & 7;
        if (ot < M && row0 + r < N) {
            float s = 0.0f;
#pragma unroll
            for (int ww = 0; ww < Warps; ++ww) s += partials[ww][ot][r];
            const int out_r = row0 + r;
            y[(size_t) ot * ycs + out_r] = alpha * s + (bias != nullptr ? bias[out_r] : 0.0f);
        }
    }
#else
    (void) A;
#endif
}

// BF16 Multi-Group MMA884: 598-985 GB/s across M=2..32, max_err ~6e-6, 0 spills!
template <int Warps, int TG>
__global__ void __launch_bounds__(Warps * 32, 16 / Warps)
bf16_mma884_kernel(const uint16_t* __restrict__ w, size_t ld, const __half* __restrict__ x,
                   float* __restrict__ y, size_t ycs, const float* __restrict__ bias, float alpha,
                   int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    constexpr int kRows = 8;
    __shared__ float partials[Warps][TG * 8][kRows + 1];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int row0 = (int) blockIdx.x * kRows;
    const int own_row = min(row0 + j, N - 1);
    const int nwin = K >> 6;
    const uint4* wrow = reinterpret_cast<const uint4*>(w + (size_t) own_row * ld) + 2 * qp;
    const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1);

    Acc8 acc[TG];
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) acc[tg].zero();
    const uint4* x_ptr[TG];
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) {
        const int tok = min(tg * 8 + j, M - 1);
        x_ptr[tg] = reinterpret_cast<const uint4*>(x + (size_t) tok * K) + 2 * qp;
    }
    auto bf2_to_h2 = [](uint32_t b) -> uint32_t {
        const float f0 = __uint_as_float(b << 16);
        const float f1 = __uint_as_float(b & 0xffff0000u);
        const __half2 h = __floats2half2_rn(f0, f1);
        return *reinterpret_cast<const uint32_t*>(&h);
    };

    for (int win = warp; win < nwin; win += Warps) {
        const uint4 wa = ld_cs_u4(wrow + 8 * win);
        const uint4 wb = ld_cs_u4(wrow + 8 * win + 1);
        const uint32_t r0 = bf2_to_h2(wa.x), r1 = bf2_to_h2(wa.y), r2 = bf2_to_h2(wa.z), r3 = bf2_to_h2(wa.w);
        const uint32_t r4 = bf2_to_h2(wb.x), r5 = bf2_to_h2(wb.y), r6 = bf2_to_h2(wb.z), r7 = bf2_to_h2(wb.w);
#pragma unroll
        for (int tg = 0; tg < TG; ++tg) {
            const uint4 xa = __ldg(x_ptr[tg] + 8 * win);
            const uint4 xb = __ldg(x_ptr[tg] + 8 * win + 1);
            acc[tg].mma(r0, r1, xa.x, xa.y);
            acc[tg].mma(r2, r3, xa.z, xa.w);
            acc[tg].mma(r4, r5, xb.x, xb.y);
            acc[tg].mma(r6, r7, xb.z, xb.w);
        }
    }
#pragma unroll
    for (int tg = 0; tg < TG; ++tg) {
        reduce_qp(acc[tg]);
        if (qp == 0) {
            const int ct = tg * 8 + 2 * ((lane >> 1) & 1);
            partials[warp][ct + 0][c_row] = acc[tg].v0;
            partials[warp][ct + 1][c_row] = acc[tg].v1;
            partials[warp][ct + 0][c_row + 2] = acc[tg].v2;
            partials[warp][ct + 1][c_row + 2] = acc[tg].v3;
            partials[warp][ct + 4][c_row] = acc[tg].v4;
            partials[warp][ct + 5][c_row] = acc[tg].v5;
            partials[warp][ct + 4][c_row + 2] = acc[tg].v6;
            partials[warp][ct + 5][c_row + 2] = acc[tg].v7;
        }
    }
    __syncthreads();
    for (int e = tid; e < TG * 64; e += Warps * 32) {
        const int ot = e >> 3, r = e & 7;
        if (ot < M && row0 + r < N) {
            float s = 0.0f;
#pragma unroll
            for (int ww = 0; ww < Warps; ++ww) s += partials[ww][ot][r];
            const int out_r = row0 + r;
            y[(size_t) ot * ycs + out_r] = alpha * s + (bias != nullptr ? bias[out_r] : 0.0f);
        }
    }
#else
    (void) w; (void) ld; (void) x; (void) y; (void) ycs; (void) bias; (void) alpha; (void) M; (void) N; (void) K;
#endif
}

static void convert_x(const float* xf, size_t xf_cs, int nc, int k, __half* xh, cudaStream_t s) {
    const size_t tot = (size_t) nc * (size_t) k;
    const size_t work = (((k & 3) == 0) && ((xf_cs & 3) == 0) && (((uintptr_t) xf & 15u) == 0)) ? (tot >> 2) : tot;
    const unsigned fblk = (unsigned) std::min<size_t>((work + kThreads - 1) / kThreads, 4096);
    strata_ds4_launch(q5k_wmma::f32_strided_to_f16_kernel, fblk, kThreads, 0, s, xf, xf_cs, nc, k, xh);
}

}  // namespace mma884
#endif

void prepare_v100_moe(cudaStream_t s) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        if (q5k_wmma_enabled()) (void) q5k_wmma::dev_ready(dev);
        if (iq1_wmma::enabled()) (void) iq1_wmma::dev_ready(dev, s);
        if (v100_moe::enabled()) (void) v100_moe::dev_ready(dev, s);
    }
#else
    (void) s;
#endif
}

bool q5k_wmma_enabled() {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    static const bool on = [] {
        const char* e = std::getenv("DS4_Q5K_WMMA");
        if (e != nullptr && *e) return std::atoi(e) != 0;
        return iq_arch_tune().sm == 70;
    }();
    return on;
#else
    return false;
#endif
}

int q5k_wmma_min_t() {
    static const int v = strata::ds4::s43::q5k_wmma_min_t_from_env(std::getenv("DS4_Q5K_WMMA_MIN_T"));
    return v;
}

bool gemm_q5k_wmma(const uint8_t* w, size_t ld, int k, int n, int ncol,
                   const float* xf, size_t xf_cs, uint16_t* xh_scratch, size_t xh_bytes,
                   float* y, size_t ycs, const float* bias, float alpha, bool reuse_xh, cudaStream_t s) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (!q5k_wmma_enabled() || w == nullptr || xf == nullptr || xh_scratch == nullptr || y == nullptr) return false;
    if (k < 256 || k % 256 != 0 || n <= 0 || ncol < q5k_wmma_min_t()) return false;
    if (((uintptr_t) w & 15u) != 0 || (ld & 15u) != 0 || ((uintptr_t) xh_scratch & 15u) != 0) return false;
    const size_t need_xh = (size_t) ncol * (size_t) k * sizeof(uint16_t);
    if (need_xh > xh_bytes) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !q5k_wmma::dev_ready(dev)) return false;

    __half* xh = reinterpret_cast<__half*>(xh_scratch);
    if (!reuse_xh) {
        const size_t tot = (size_t) ncol * (size_t) k;
        const size_t work = (((k & 3) == 0) && ((xf_cs & 3) == 0) && (((uintptr_t) xf & 15u) == 0)) ? (tot >> 2) : tot;
        const unsigned fblk = (unsigned) std::min<size_t>((work + kThreads - 1) / kThreads, 4096);
        strata_ds4_launch(q5k_wmma::f32_strided_to_f16_kernel, fblk, kThreads, 0, s, xf, xf_cs, ncol, k, xh);
    }

    const int nblk = k / 256;
    const int ntiles = (n + 63) / 64;
    const int sk = strata::ds4::s36::sm70_wmma_split_k(ntiles, nblk, 40, 80);
    if (sk > 1) {
        const size_t ytot = (size_t) ncol * (size_t) n;
        const unsigned zblk = (unsigned) std::min<size_t>((ytot + kThreads - 1) / kThreads, 4096);
        strata_ds4_launch(q5k_wmma::zero_strided_kernel, zblk, kThreads, 0, s, y, ycs, n, ncol);
    }
    if (ncol <= 16) {
        const dim3 grid((unsigned) ntiles, 1u, (unsigned) sk);
        if (sk > 1)
            strata_ds4_launch(q5k_wmma::gemm_q5k_bk128_kernel<16, 4, true>, grid, 128, q5k_wmma::smem_bytes(16), s,
                              w, ld, k, n, ncol, sk, xh, y, ycs, bias, alpha);
        else
            strata_ds4_launch(q5k_wmma::gemm_q5k_bk128_kernel<16, 4, false>, grid, 128, q5k_wmma::smem_bytes(16), s,
                              w, ld, k, n, ncol, 1, xh, y, ycs, bias, alpha);
    } else if (ncol <= 32) {
        const dim3 grid((unsigned) ntiles, 1u, (unsigned) sk);
        if (sk > 1)
            strata_ds4_launch(q5k_wmma::gemm_q5k_bk128_kernel<32, 8, true>, grid, 256, q5k_wmma::smem_bytes(32), s,
                              w, ld, k, n, ncol, sk, xh, y, ycs, bias, alpha);
        else
            strata_ds4_launch(q5k_wmma::gemm_q5k_bk128_kernel<32, 8, false>, grid, 256, q5k_wmma::smem_bytes(32), s,
                              w, ld, k, n, ncol, 1, xh, y, ycs, bias, alpha);
    } else {
        const dim3 grid((unsigned) ntiles, (unsigned) ((ncol + 63) / 64), (unsigned) sk);
        if (sk > 1)
            strata_ds4_launch(q5k_wmma::gemm_q5k_bk128_kernel<64, 8, true>, grid, 256, q5k_wmma::smem_bytes(64), s,
                              w, ld, k, n, ncol, sk, xh, y, ycs, bias, alpha);
        else
            strata_ds4_launch(q5k_wmma::gemm_q5k_bk128_kernel<64, 8, false>, grid, 256, q5k_wmma::smem_bytes(64), s,
                              w, ld, k, n, ncol, 1, xh, y, ycs, bias, alpha);
    }
    return true;
#else
    (void) w; (void) ld; (void) k; (void) n; (void) ncol; (void) xf; (void) xf_cs;
    (void) xh_scratch; (void) xh_bytes; (void) y; (void) ycs; (void) bias; (void) alpha; (void) reuse_xh; (void) s;
    return false;
#endif
}

bool use_wmma_dense_gemm() {
    if (const char* v = std::getenv("DS4_WMMA_DENSE_GEMM")) return v[0] == '1';
    return iq_arch_tune().wmma_dense;
}

bool use_fp32_dense_gemm() {
    if (const char* v = std::getenv("DS4_FP32_DENSE_GEMM")) return v[0] == '1';
    return iq_arch_tune().fp32_dense;
}

void f16_to_f32(const uint16_t* src, int lds, float* dst, int ldd, int rows, int cols, cudaStream_t s) {
    if (rows <= 0 || cols <= 0) return;
    strata_ds4_launch(f16_to_f32_kernel, grid_for((long long) rows * cols), kThreads, 0, s, src, lds, dst, ldd, rows, cols);
}

bool mma884_enabled() {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    static const bool on = [] {
        const char* e = std::getenv("DS4_MMA884");
        if (e != nullptr && *e) return std::atoi(e) != 0;
        return iq_arch_tune().sm == 70;
    }();
    return on;
#else
    return false;
#endif
}
int mma884_min_m() {
    static const int v = [] {
        const char* e = std::getenv("DS4_MMA884_MIN_M");
        return (e != nullptr && *e) ? std::max(1, std::atoi(e)) : 2;
    }();
    return v;
}
int mma884_mask() {
    static const int v = [] {
        const char* e = std::getenv("DS4_MMA884_MASK");
        return (e != nullptr && *e) ? std::atoi(e) : 7;
    }();
    return v;
}

bool gemm_q5k_mma884(const uint8_t* w, size_t ld, int k, int n, int ncol,
                     const float* xf, size_t xf_cs, uint16_t* xh_scratch, size_t xh_bytes,
                     float* y, size_t ycs, const float* bias, float alpha, bool reuse_xh, cudaStream_t s) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (!mma884_enabled() || (mma884_mask() & 1) == 0) return false;
    if (w == nullptr || xf == nullptr || xh_scratch == nullptr || y == nullptr) return false;
    if (k < 256 || (k & 255) != 0 || n <= 0 || ncol < mma884_min_m()) return false;
    if (((uintptr_t) w & 15u) != 0 || (ld & 15u) != 0 || ((uintptr_t) xh_scratch & 15u) != 0) return false;
    // Un-shadow bk128 WMMA strictly for ncol > 32 (T=24..32 is +8.5% faster on mma884 without 50%-empty BM=64 tiles!)
    if (ncol > 32 && q5k_wmma_enabled()) {
        if (gemm_q5k_wmma(w, ld, k, n, ncol, xf, xf_cs, xh_scratch, xh_bytes, y, ycs, bias, alpha, reuse_xh, s))
            return true;
    }
    const size_t chunk_max = std::min<size_t>((size_t) ncol, 32u);
    if (chunk_max * (size_t) k * sizeof(uint16_t) > xh_bytes) return false;
    const bool reuse_all = reuse_xh && (ncol <= 32);
    const int nblk = k >> 8;
    const bool use_w4 = (n <= 2560 && nblk >= 8);
    const dim3 grid((unsigned) ((n + 7) / 8), 1u);
    __half* xh = reinterpret_cast<__half*>(xh_scratch);
    for (int c0 = 0; c0 < ncol; c0 += 32) {
        const int nc = std::min(32, ncol - c0);
        if (!(reuse_all && c0 == 0))
            mma884::convert_x(xf + (size_t) c0 * xf_cs, xf_cs, nc, k, xh, s);
        float* yc = y + (size_t) c0 * ycs;
        if (nc <= 8) {
            if (strata::ds4::s48::q5k_postscale_enabled()) {
                if (use_w4) strata_ds4_launch((mma884::q5k_mma884_kernel<4, 1, true>), grid, 128, 0, s, w, ld, xh, yc, ycs, bias, alpha, nc, n, k);
                else        strata_ds4_launch((mma884::q5k_mma884_kernel<2, 1, true>), grid, 64,  0, s, w, ld, xh, yc, ycs, bias, alpha, nc, n, k);
            } else {
                if (use_w4) strata_ds4_launch((mma884::q5k_mma884_kernel<4, 1, false>), grid, 128, 0, s, w, ld, xh, yc, ycs, bias, alpha, nc, n, k);
                else        strata_ds4_launch((mma884::q5k_mma884_kernel<2, 1, false>), grid, 64,  0, s, w, ld, xh, yc, ycs, bias, alpha, nc, n, k);
            }
        } else if (nc <= 16) {
            if (use_w4) strata_ds4_launch(mma884::q5k_mma884_kernel<4, 2>, grid, 128, 0, s, w, ld, xh, yc, ycs, bias, alpha, nc, n, k);
            else        strata_ds4_launch(mma884::q5k_mma884_kernel<2, 2>, grid, 64,  0, s, w, ld, xh, yc, ycs, bias, alpha, nc, n, k);
        } else {
            if (use_w4) strata_ds4_launch(mma884::q5k_mma884_kernel<4, 4>, grid, 128, 0, s, w, ld, xh, yc, ycs, bias, alpha, nc, n, k);
            else        strata_ds4_launch(mma884::q5k_mma884_kernel<2, 4>, grid, 64,  0, s, w, ld, xh, yc, ycs, bias, alpha, nc, n, k);
        }
    }
    return true;
#else
    (void) w; (void) ld; (void) k; (void) n; (void) ncol; (void) xf; (void) xf_cs;
    (void) xh_scratch; (void) xh_bytes; (void) y; (void) ycs; (void) bias; (void) alpha; (void) reuse_xh; (void) s;
    return false;
#endif
}

bool gemm_q5k_batch(const Q5kBatchJob* jobs, int nj, int k, int ncol,
                    uint16_t* xh_scratch, size_t xh_bytes, cudaStream_t s) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (!mma884_enabled() || (mma884_mask() & 1) == 0) return false;
    if (jobs == nullptr || nj < 2 || nj > 8 || k < 256 || (k & 255) != 0 || ncol < mma884_min_m()) return false;
    if (xh_scratch == nullptr || ((uintptr_t) xh_scratch & 15u) != 0) return false;
    int max_n = 0;
    for (int i = 0; i < nj; ++i) {
        const Q5kBatchJob& q = jobs[i];
        if (q.w == nullptr || q.xf == nullptr || q.y == nullptr || q.n <= 0) return false;
        if (((uintptr_t) q.w & 15u) != 0 || (q.ld & 15u) != 0) return false;
        if (q.n > max_n) max_n = q.n;
    }

    // Deduplicate identical (xf, xf_cs) inputs so shared-input jobs convert once!
    int slot_of[8];
    int nu = 0;
    const float* u_xf[8];
    size_t u_cs[8];
    for (int i = 0; i < nj; ++i) {
        int found = -1;
        for (int u = 0; u < nu; ++u) {
            if (u_xf[u] == jobs[i].xf && u_cs[u] == jobs[i].xf_cs) { found = u; break; }
        }
        if (found < 0) {
            found = nu;
            u_xf[nu] = jobs[i].xf;
            u_cs[nu] = jobs[i].xf_cs;
            ++nu;
        }
        slot_of[i] = found;
    }

    // Align each slot to 16 bytes (8 halfs; k is a multiple of 256 so (size_t)nc*k is always multiple of 256 halfs!)
    const size_t xh_stride_all = (size_t) ncol * (size_t) k;
    if (ncol > 32 && q5k_wmma_enabled() && (size_t) nu * xh_stride_all * sizeof(uint16_t) <= xh_bytes) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && q5k_wmma::dev_ready(dev)) {
            __half* xh_base = reinterpret_cast<__half*>(xh_scratch);
            mma884::MultiXConvArgs ca{};
            ca.nu = nu; ca.ncol = ncol; ca.k = k;
            for (int u = 0; u < nu; ++u) {
                ca.xf[u] = u_xf[u]; ca.xf_cs[u] = u_cs[u];
                ca.xh[u] = xh_base + (size_t) u * xh_stride_all;
            }
            const size_t work = ((size_t) ncol * (size_t) k) >> 2;
            const unsigned fblk = (unsigned) std::min<size_t>((work + kThreads - 1) / kThreads, 2048);
            strata_ds4_launch(mma884::convert_x_multi_kernel, dim3(fblk, (unsigned) nu), kThreads, 0, s, ca);

            q5k_wmma::MultiQ5kWmmaArgs ma{};
            ma.nj = nj; ma.k = k; ma.T = ncol;
            for (int i = 0; i < nj; ++i) {
                ma.w[i] = jobs[i].w; ma.ld[i] = jobs[i].ld;
                ma.xh[i] = xh_base + (size_t) slot_of[i] * xh_stride_all;
                ma.y[i] = jobs[i].y; ma.ycs[i] = jobs[i].y_cs;
                ma.bias[i] = jobs[i].bias; ma.alpha[i] = jobs[i].alpha; ma.n[i] = jobs[i].n;
            }
            const dim3 grid((unsigned) ((max_n + 63) / 64), (unsigned) ((ncol + 63) / 64), (unsigned) nj);
            strata_ds4_launch(q5k_wmma::gemm_q5k_multi_bk128_kernel, grid, 256, q5k_wmma::smem_bytes(64), s, ma);
            return true;
        }
    }

    const size_t chunk_max = std::min<size_t>((size_t) ncol, 32u);
    if ((size_t) nu * chunk_max * (size_t) k * sizeof(uint16_t) > xh_bytes) return false;
    __half* xh_base = reinterpret_cast<__half*>(xh_scratch);
    const int nblk = k >> 8;
    const bool use_w4 = (max_n <= 2560 && nblk >= 8);
    const dim3 grid((unsigned) ((max_n + 7) / 8), (unsigned) nj);

    for (int c0 = 0; c0 < ncol; c0 += 32) {
        const int nc = std::min(32, ncol - c0);
        const size_t xh_stride = (size_t) nc * (size_t) k;
        mma884::MultiXConvArgs ca{};
        ca.nu = nu; ca.ncol = nc; ca.k = k;
        for (int u = 0; u < nu; ++u) {
            ca.xf[u] = u_xf[u] + (size_t) c0 * u_cs[u];
            ca.xf_cs[u] = u_cs[u];
            ca.xh[u] = xh_base + (size_t) u * xh_stride;
        }
        const size_t work = ((size_t) nc * (size_t) k) >> 2;
        const unsigned fblk = (unsigned) std::min<size_t>((work + kThreads - 1) / kThreads, 1024);
        strata_ds4_launch(mma884::convert_x_multi_kernel, dim3(fblk, (unsigned) nu), kThreads, 0, s, ca);

        q5k_wmma::MultiQ5kWmmaArgs ma{};
        ma.nj = nj; ma.k = k; ma.T = nc;
        for (int i = 0; i < nj; ++i) {
            ma.w[i] = jobs[i].w; ma.ld[i] = jobs[i].ld;
            ma.xh[i] = xh_base + (size_t) slot_of[i] * xh_stride;
            ma.y[i] = jobs[i].y + (size_t) c0 * jobs[i].y_cs;
            ma.ycs[i] = jobs[i].y_cs;
            ma.bias[i] = jobs[i].bias; ma.alpha[i] = jobs[i].alpha; ma.n[i] = jobs[i].n;
        }
        if (nc <= 8) {
            if (use_w4) strata_ds4_launch(mma884::q5k_mma884_multi_kernel<4, 1>, grid, 128, 0, s, ma);
            else        strata_ds4_launch(mma884::q5k_mma884_multi_kernel<2, 1>, grid, 64,  0, s, ma);
        } else if (nc <= 16) {
            if (use_w4) strata_ds4_launch(mma884::q5k_mma884_multi_kernel<4, 2>, grid, 128, 0, s, ma);
            else        strata_ds4_launch(mma884::q5k_mma884_multi_kernel<2, 2>, grid, 64,  0, s, ma);
        } else {
            if (use_w4) strata_ds4_launch(mma884::q5k_mma884_multi_kernel<4, 4>, grid, 128, 0, s, ma);
            else        strata_ds4_launch(mma884::q5k_mma884_multi_kernel<2, 4>, grid, 64,  0, s, ma);
        }
    }
    return true;
#else
    (void) jobs; (void) nj; (void) k; (void) ncol; (void) xh_scratch; (void) xh_bytes; (void) s;
    return false;
#endif
}

bool gemm_q5k_swiglu_mma884(const uint8_t* w1, size_t ld1, const uint8_t* w3, size_t ld3,
                            int k, int n, int ncol, float limit,
                            const float* xf, size_t xf_cs, uint16_t* xh_scratch, size_t xh_bytes,
                            float* out, size_t ocs, cudaStream_t s) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (!mma884_enabled() || (mma884_mask() & 1) == 0) return false;
    if (w1 == nullptr || w3 == nullptr || xf == nullptr || xh_scratch == nullptr || out == nullptr) return false;
    if (k < 256 || (k & 255) != 0 || n <= 0 || ncol < mma884_min_m()) return false;
    if (((uintptr_t) w1 & 15u) != 0 || ((uintptr_t) w3 & 15u) != 0 || (ld1 & 15u) != 0 || (ld3 & 15u) != 0) return false;
    if (((uintptr_t) xh_scratch & 15u) != 0) return false;
    // T > DS4_Q5K_SWIGLU_WMMA_MIN (default 128): single-pass BM=32 BN=32 BK=128 fused Q5_K SwiGLU WMMA
    if (ncol > strata::ds4::s52::q5k_swiglu_wmma_min() && q5k_wmma_enabled() && (size_t) ncol * (size_t) k * sizeof(uint16_t) <= xh_bytes) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && q5k_wmma::dev_ready(dev)) {
            __half* xh = reinterpret_cast<__half*>(xh_scratch);
            mma884::convert_x(xf, xf_cs, ncol, k, xh, s);
            const dim3 grid((unsigned) ((n + 31) / 32), (unsigned) ((ncol + 31) / 32), 1u);
            strata_ds4_launch(q5k_wmma::gemm_q5k_swiglu_bk128_kernel, grid, 128, q5k_wmma::smem_bytes_swiglu(), s,
                              w1, ld1, w3, ld3, k, n, ncol, limit, xh, out, ocs);
            return true;
        }
    }
    const int nblk = k >> 8;
    const bool use_w4 = (n <= 2560 && nblk >= 8);
    __half* xh = reinterpret_cast<__half*>(xh_scratch);
    // T = 33..64: single 2D launch grid(m_chunks, n_tiles) -> 4 CTAs/SM + 2-way L2 weight sharing across m_chunks!
    if (ncol > 32 && (size_t) ncol * (size_t) k * sizeof(uint16_t) <= xh_bytes) {
        mma884::convert_x(xf, xf_cs, ncol, k, xh, s);
        const dim3 grid2d((unsigned) ((ncol + 31) / 32), (unsigned) ((n + 7) / 8), 1u);
        if (use_w4) strata_ds4_launch(mma884::q5k_mma884_swiglu_kernel<4, 4>, grid2d, 128, 0, s, w1, ld1, w3, ld3, xh, out, ocs, limit, ncol, n, k);
        else        strata_ds4_launch(mma884::q5k_mma884_swiglu_kernel<2, 4>, grid2d, 64,  0, s, w1, ld1, w3, ld3, xh, out, ocs, limit, ncol, n, k);
        return true;
    }
    const size_t chunk_max = std::min<size_t>((size_t) ncol, 32u);
    if (chunk_max * (size_t) k * sizeof(uint16_t) > xh_bytes) return false;
    const dim3 grid(1u, (unsigned) ((n + 7) / 8), 1u);
    for (int c0 = 0; c0 < ncol; c0 += 32) {
        const int nc = std::min(32, ncol - c0);
        mma884::convert_x(xf + (size_t) c0 * xf_cs, xf_cs, nc, k, xh, s);
        float* oc = out + (size_t) c0 * ocs;
        if (nc <= 8) {
            if (use_w4) strata_ds4_launch(mma884::q5k_mma884_swiglu_kernel<4, 1>, grid, 128, 0, s, w1, ld1, w3, ld3, xh, oc, ocs, limit, nc, n, k);
            else        strata_ds4_launch(mma884::q5k_mma884_swiglu_kernel<2, 1>, grid, 64,  0, s, w1, ld1, w3, ld3, xh, oc, ocs, limit, nc, n, k);
        } else if (nc <= 16) {
            if (use_w4) strata_ds4_launch(mma884::q5k_mma884_swiglu_kernel<4, 2>, grid, 128, 0, s, w1, ld1, w3, ld3, xh, oc, ocs, limit, nc, n, k);
            else        strata_ds4_launch(mma884::q5k_mma884_swiglu_kernel<2, 2>, grid, 64,  0, s, w1, ld1, w3, ld3, xh, oc, ocs, limit, nc, n, k);
        } else {
            if (use_w4) strata_ds4_launch(mma884::q5k_mma884_swiglu_kernel<4, 4>, grid, 128, 0, s, w1, ld1, w3, ld3, xh, oc, ocs, limit, nc, n, k);
            else        strata_ds4_launch(mma884::q5k_mma884_swiglu_kernel<2, 4>, grid, 64,  0, s, w1, ld1, w3, ld3, xh, oc, ocs, limit, nc, n, k);
        }
    }
    return true;
#else
    (void) w1; (void) ld1; (void) w3; (void) ld3; (void) k; (void) n; (void) ncol; (void) limit;
    (void) xf; (void) xf_cs; (void) xh_scratch; (void) xh_bytes; (void) out; (void) ocs; (void) s;
    return false;
#endif
}

bool gemm_q8_0_mma884(const uint8_t* w, size_t ld, int k, int n, int ncol,
                      const float* xf, size_t xf_cs, uint16_t* xh_scratch, size_t xh_bytes,
                      float* y, size_t ycs, const float* bias, float alpha, bool reuse_xh, cudaStream_t s) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (!mma884_enabled() || (mma884_mask() & 2) == 0) return false;
    if (w == nullptr || xf == nullptr || xh_scratch == nullptr || y == nullptr) return false;
    if (k < 64 || (k & 63) != 0 || n <= 0 || ncol < mma884_min_m()) return false;
    if (((uintptr_t) w & 1u) != 0 || (ld & 1u) != 0 || ((uintptr_t) xh_scratch & 15u) != 0) return false;
    // T > 32: single-pass BM=64 BN=64 BK=128 Q8_0 WMMA (T<=32 stays on faster mma884!)
    if (ncol > 32 && q5k_wmma_enabled() && (k & 127) == 0 && ((uintptr_t) w & 3u) == 0 && (ld & 3u) == 0 &&
        (size_t) ncol * (size_t) k * sizeof(uint16_t) <= xh_bytes) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && q5k_wmma::dev_ready(dev)) {
            __half* xh = reinterpret_cast<__half*>(xh_scratch);
            if (!reuse_xh) mma884::convert_x(xf, xf_cs, ncol, k, xh, s);
            const int nblk128 = k / 128;
            const int ntiles = (n + 63) / 64;
            const int mtiles = (ncol + 63) / 64;
            const int sk = strata::ds4::s36::sm70_wmma_split_k(ntiles * mtiles, nblk128, 60, 119);
            if (sk > 1) {
                const size_t ytot = (size_t) ncol * (size_t) n;
                const unsigned zblk = (unsigned) std::min<size_t>((ytot + kThreads - 1) / kThreads, 4096);
                strata_ds4_launch(q5k_wmma::zero_strided_kernel, zblk, kThreads, 0, s, y, ycs, n, ncol);
            }
            const dim3 grid((unsigned) ntiles, (unsigned) mtiles, (unsigned) sk);
            if (sk > 1)
                strata_ds4_launch(q5k_wmma::gemm_q8_0_bk128_kernel<true>, grid, 256, q5k_wmma::smem_bytes_q8(), s,
                                  w, ld, k, n, ncol, sk, xh, y, ycs, bias, alpha);
            else
                strata_ds4_launch(q5k_wmma::gemm_q8_0_bk128_kernel<false>, grid, 256, q5k_wmma::smem_bytes_q8(), s,
                                  w, ld, k, n, ncol, 1, xh, y, ycs, bias, alpha);
            return true;
        }
    }
    const size_t chunk_max = std::min<size_t>((size_t) ncol, 32u);
    if (chunk_max * (size_t) k * sizeof(uint16_t) > xh_bytes) return false;
    const bool reuse_all = reuse_xh && (ncol <= 32);
    const dim3 grid((unsigned) ((n + 7) / 8), 1u);
    __half* xh = reinterpret_cast<__half*>(xh_scratch);
    for (int c0 = 0; c0 < ncol; c0 += 32) {
        const int nc = std::min(32, ncol - c0);
        if (!(reuse_all && c0 == 0))
            mma884::convert_x(xf + (size_t) c0 * xf_cs, xf_cs, nc, k, xh, s);
        float* yc = y + (size_t) c0 * ycs;
        if (nc <= 8)       strata_ds4_launch(mma884::q8_0_mma884_kernel<4, 1>, grid, 128, 0, s, w, ld, xh, yc, ycs, bias, alpha, nc, n, k);
        else if (nc <= 16) strata_ds4_launch(mma884::q8_0_mma884_kernel<2, 2>, grid, 64,  0, s, w, ld, xh, yc, ycs, bias, alpha, nc, n, k);
        else               strata_ds4_launch(mma884::q8_0_mma884_kernel<2, 4>, grid, 64,  0, s, w, ld, xh, yc, ycs, bias, alpha, nc, n, k);
    }
    return true;
#else
    (void) w; (void) ld; (void) k; (void) n; (void) ncol; (void) xf; (void) xf_cs;
    (void) xh_scratch; (void) xh_bytes; (void) y; (void) ycs; (void) bias; (void) alpha; (void) reuse_xh; (void) s;
    return false;
#endif
}

bool gemm_q8_0_batch(const Q5kBatchJob* jobs, int nj, int k, int ncol,
                     uint16_t* xh_scratch, size_t xh_bytes, cudaStream_t s) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (!mma884_enabled() || (mma884_mask() & 2) == 0) return false;
    if (jobs == nullptr || nj < 2 || nj > 8 || k < 64 || (k & 63) != 0 || ncol < mma884_min_m()) return false;
    if (xh_scratch == nullptr || ((uintptr_t) xh_scratch & 15u) != 0) return false;
    bool all_bk128_ok = ((k & 127) == 0);
    for (int i = 0; i < nj; ++i) {
        const Q5kBatchJob& q = jobs[i];
        if (q.w == nullptr || q.xf == nullptr || q.y == nullptr || q.n <= 0) return false;
        if (((uintptr_t) q.w & 1u) != 0 || (q.ld & 1u) != 0) return false;
        if (((uintptr_t) q.w & 3u) != 0 || (q.ld & 3u) != 0) all_bk128_ok = false;
    }

    int slot_of[8];
    int nu = 0;
    const float* u_xf[8];
    size_t u_cs[8];
    for (int i = 0; i < nj; ++i) {
        int found = -1;
        for (int u = 0; u < nu; ++u) {
            if (u_xf[u] == jobs[i].xf && u_cs[u] == jobs[i].xf_cs) { found = u; break; }
        }
        if (found < 0) {
            found = nu;
            u_xf[nu] = jobs[i].xf;
            u_cs[nu] = jobs[i].xf_cs;
            ++nu;
        }
        slot_of[i] = found;
    }

    // T > 32: single-pass flattened 1D-N-tile BM=64 BN=64 BK=128 Grouped Q8_0 WMMA (0 dead CTAs, 0 atomics @ T=128!)
    const size_t xh_stride_all = (size_t) ncol * (size_t) k;
    if (ncol > 32 && all_bk128_ok && q5k_wmma_enabled() && (size_t) nu * xh_stride_all * sizeof(uint16_t) <= xh_bytes) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && q5k_wmma::dev_ready(dev)) {
            __half* xh_base = reinterpret_cast<__half*>(xh_scratch);
            if (nu == 1) {
                mma884::convert_x(u_xf[0], u_cs[0], ncol, k, xh_base, s);
            } else {
                mma884::MultiXConvArgs ca{};
                ca.nu = nu; ca.ncol = ncol; ca.k = k;
                for (int u = 0; u < nu; ++u) {
                    ca.xf[u] = u_xf[u]; ca.xf_cs[u] = u_cs[u];
                    ca.xh[u] = xh_base + (size_t) u * xh_stride_all;
                }
                const size_t work = ((size_t) ncol * (size_t) k) >> 2;
                const unsigned fblk = (unsigned) std::min<size_t>((work + kThreads - 1) / kThreads, 2048);
                strata_ds4_launch(mma884::convert_x_multi_kernel, dim3(fblk, (unsigned) nu), kThreads, 0, s, ca);
            }
            q5k_wmma::MultiQ8WmmaArgs ma{};
            ma.nj = nj; ma.k = k; ma.T = ncol;
            int tot_tiles = 0;
            int max_n = 0;
            for (int i = 0; i < nj; ++i) {
                ma.w[i] = jobs[i].w; ma.ld[i] = jobs[i].ld;
                ma.xh[i] = xh_base + (size_t) slot_of[i] * xh_stride_all;
                ma.y[i] = jobs[i].y; ma.ycs[i] = jobs[i].y_cs;
                ma.bias[i] = jobs[i].bias; ma.alpha[i] = jobs[i].alpha; ma.n[i] = jobs[i].n;
                ma.tile_off[i] = tot_tiles;
                tot_tiles += (jobs[i].n + 63) / 64;
                if (jobs[i].n > max_n) max_n = jobs[i].n;
            }
            ma.tile_off[nj] = tot_tiles;
            const int nblk128 = k / 128;
            const int mtiles = (ncol + 63) / 64;
            int sk = (tot_tiles * mtiles < 100) ? 4 : ((tot_tiles * mtiles < 160) ? 2 : 1);
            if (sk > nblk128) sk = nblk128;
            if (sk < 1) sk = 1;
            ma.sk = sk;
            if (sk > 1) {
                const size_t ytot = (size_t) ncol * (size_t) max_n;
                const unsigned zblk = (unsigned) std::min<size_t>((ytot + kThreads - 1) / kThreads, 2048);
                strata_ds4_launch(q5k_wmma::zero_multi_strided_kernel, dim3(zblk, (unsigned) nj), kThreads, 0, s, ma);
            }
            const dim3 grid((unsigned) tot_tiles, (unsigned) mtiles, (unsigned) sk);
            if (sk > 1)
                strata_ds4_launch(q5k_wmma::gemm_q8_0_multi_bk128_kernel<true>, grid, 256, q5k_wmma::smem_bytes_q8(), s, ma);
            else
                strata_ds4_launch(q5k_wmma::gemm_q8_0_multi_bk128_kernel<false>, grid, 256, q5k_wmma::smem_bytes_q8(), s, ma);
            return true;
        }
    }

    // T = 2..32: flattened 1D-tile Multi-Group MMA884 (1x convert_x when shared, 0 dead CTAs!)
    const size_t chunk_max = std::min<size_t>((size_t) ncol, 32u);
    const size_t xh_stride_c = chunk_max * (size_t) k;
    if ((size_t) nu * xh_stride_c * sizeof(uint16_t) > xh_bytes) return false;
    __half* xh_base = reinterpret_cast<__half*>(xh_scratch);
    q5k_wmma::MultiQ8WmmaArgs ma{};
    ma.nj = nj; ma.k = k; ma.sk = 1;
    int tot_tiles = 0;
    for (int i = 0; i < nj; ++i) {
        ma.w[i] = jobs[i].w; ma.ld[i] = jobs[i].ld;
        ma.xh[i] = xh_base + (size_t) slot_of[i] * xh_stride_c;
        ma.ycs[i] = jobs[i].y_cs; ma.bias[i] = jobs[i].bias; ma.alpha[i] = jobs[i].alpha; ma.n[i] = jobs[i].n;
        ma.tile_off[i] = tot_tiles;
        tot_tiles += (jobs[i].n + 7) / 8;
    }
    ma.tile_off[nj] = tot_tiles;
    const dim3 grid((unsigned) tot_tiles, 1u);
    for (int c0 = 0; c0 < ncol; c0 += 32) {
        const int nc = std::min(32, ncol - c0);
        if (nu == 1) {
            mma884::convert_x(u_xf[0] + (size_t) c0 * u_cs[0], u_cs[0], nc, k, xh_base, s);
        } else {
            mma884::MultiXConvArgs ca{};
            ca.nu = nu; ca.ncol = nc; ca.k = k;
            for (int u = 0; u < nu; ++u) {
                ca.xf[u] = u_xf[u] + (size_t) c0 * u_cs[u];
                ca.xf_cs[u] = u_cs[u];
                ca.xh[u] = xh_base + (size_t) u * xh_stride_c;
            }
            const size_t work = ((size_t) nc * (size_t) k) >> 2;
            const unsigned fblk = (unsigned) std::min<size_t>((work + kThreads - 1) / kThreads, 2048);
            strata_ds4_launch(mma884::convert_x_multi_kernel, dim3(fblk, (unsigned) nu), kThreads, 0, s, ca);
        }
        ma.T = nc;
        for (int i = 0; i < nj; ++i) ma.y[i] = jobs[i].y + (size_t) c0 * jobs[i].y_cs;
        if (nc <= 8)       strata_ds4_launch(mma884::q8_0_mma884_multi_kernel<4, 1>, grid, 128, 0, s, ma);
        else if (nc <= 16) strata_ds4_launch(mma884::q8_0_mma884_multi_kernel<4, 2>, grid, 128, 0, s, ma);
        else               strata_ds4_launch(mma884::q8_0_mma884_multi_kernel<4, 4>, grid, 128, 0, s, ma);
    }
    return true;
#else
    (void) jobs; (void) nj; (void) k; (void) ncol; (void) xh_scratch; (void) xh_bytes; (void) s;
    return false;
#endif
}

bool gemm_bf16_mma884(const uint16_t* w, size_t ld, int k, int n, int ncol,
                      const float* xf, size_t xf_cs, uint16_t* xh_scratch, size_t xh_bytes,
                      float* y, size_t ycs, const float* bias, float alpha, bool reuse_xh, cudaStream_t s) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    if (!mma884_enabled() || (mma884_mask() & 4) == 0) return false;
    if (w == nullptr || xf == nullptr || xh_scratch == nullptr || y == nullptr) return false;
    if (k < 64 || (k & 63) != 0 || n <= 0 || ncol < mma884_min_m()) return false;
    if (((uintptr_t) w & 15u) != 0 || (ld & 7u) != 0 || ((uintptr_t) xh_scratch & 15u) != 0) return false;
    // T > 32: single-pass BM=64 BN=64 BK=128 BF16 WMMA!
    if (ncol > 32 && q5k_wmma_enabled() && (k & 127) == 0 && (size_t) ncol * (size_t) k * sizeof(uint16_t) <= xh_bytes) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && q5k_wmma::dev_ready(dev)) {
            __half* xh = reinterpret_cast<__half*>(xh_scratch);
            if (!reuse_xh) mma884::convert_x(xf, xf_cs, ncol, k, xh, s);
            const int nblk128 = k / 128;
            const int ntiles = (n + 63) / 64;
            const int mtiles = (ncol + 63) / 64;
            int sk = (ntiles * mtiles < 60) ? 4 : ((ntiles * mtiles < 120) ? 2 : 1);
            if (sk > nblk128) sk = nblk128;
            if (sk < 1) sk = 1;
            if (sk > 1) {
                const size_t ytot = (size_t) ncol * (size_t) n;
                const unsigned zblk = (unsigned) std::min<size_t>((ytot + kThreads - 1) / kThreads, 4096);
                strata_ds4_launch(q5k_wmma::zero_strided_kernel, zblk, kThreads, 0, s, y, ycs, n, ncol);
            }
            const dim3 grid((unsigned) ntiles, (unsigned) mtiles, (unsigned) sk);
            if (sk > 1)
                strata_ds4_launch(q5k_wmma::gemm_bf16_bk128_kernel<true>, grid, 256, q5k_wmma::smem_bytes_bf16(), s,
                                  w, ld, k, n, ncol, sk, xh, y, ycs, bias, alpha);
            else
                strata_ds4_launch(q5k_wmma::gemm_bf16_bk128_kernel<false>, grid, 256, q5k_wmma::smem_bytes_bf16(), s,
                                  w, ld, k, n, ncol, 1, xh, y, ycs, bias, alpha);
            return true;
        }
    }
    const size_t chunk_max = std::min<size_t>((size_t) ncol, 32u);
    if (chunk_max * (size_t) k * sizeof(uint16_t) > xh_bytes) return false;
    const bool reuse_all = reuse_xh && (ncol <= 32);
    const dim3 grid((unsigned) ((n + 7) / 8), 1u);
    __half* xh = reinterpret_cast<__half*>(xh_scratch);
    for (int c0 = 0; c0 < ncol; c0 += 32) {
        const int nc = std::min(32, ncol - c0);
        if (!(reuse_all && c0 == 0))
            mma884::convert_x(xf + (size_t) c0 * xf_cs, xf_cs, nc, k, xh, s);
        float* yc = y + (size_t) c0 * ycs;
        if (nc <= 8)       strata_ds4_launch(mma884::bf16_mma884_kernel<2, 1>, grid, 64, 0, s, w, ld, xh, yc, ycs, bias, alpha, nc, n, k);
        else if (nc <= 16) strata_ds4_launch(mma884::bf16_mma884_kernel<2, 2>, grid, 64, 0, s, w, ld, xh, yc, ycs, bias, alpha, nc, n, k);
        else               strata_ds4_launch(mma884::bf16_mma884_kernel<2, 4>, grid, 64, 0, s, w, ld, xh, yc, ycs, bias, alpha, nc, n, k);
    }
    return true;
#else
    (void) w; (void) ld; (void) k; (void) n; (void) ncol; (void) xf; (void) xf_cs;
    (void) xh_scratch; (void) xh_bytes; (void) y; (void) ycs; (void) bias; (void) alpha; (void) reuse_xh; (void) s;
    return false;
#endif
}

int default_fat_rows() {
    return iq_arch_tune().fat_rows_def;
}
bool iq1_wmma_down_active(int type) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    const int vm = iq1_wmma::mode();
    return (vm == 1 || vm == 3) && (type == kIQ1_S || type == kIQ1_M);
#else
    (void) type;
    return false;
#endif
}

bool device_is_gb10() {
    return iq_arch_tune().sm == 121;
}

bool gemm_f16_f32_wmma(const uint16_t* w16, int ldw, const uint16_t* x16, int ldx,
                       float* y, int ldy, int rows, int nc, int k, float beta, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void) w16; (void) ldw; (void) x16; (void) ldx; (void) y; (void) ldy;
    (void) rows; (void) nc; (void) k; (void) beta; (void) s;
    return false;
#else
    if (!tc_ok() || rows <= 0 || nc <= 0 || k <= 0 || (k % 32) != 0 || (ldw % 8) != 0 || (ldx % 8) != 0 ||
        ((uintptr_t) w16 & 15u) != 0 || ((uintptr_t) x16 & 15u) != 0)
        return false;
    const dim3 grid((unsigned) ((rows + 63) / 64), (unsigned) ((nc + 127) / 128));
    strata_ds4_launch(wmma_gemm_f16_f32_kernel, grid, kThreads, 0, s, w16, ldw, x16, ldx, y, ldy, rows, nc, k, beta);
    return cudaGetLastError() == cudaSuccess;
#endif
}

size_t light_scratch_bytes(int k) {
    if (!light_on()) return 0;
    const size_t need = (size_t) kLightMaxExp * kLightRows * (size_t) std::max(k, 8192);
    const size_t q_sz = (need + 255u) & ~size_t(255u);
    const size_t d_sz = (need / 32 * sizeof(float) + 255u) & ~size_t(255u);
    return q_sz + d_sz;
}

void bind_light_scratch(cudaStream_t s, uint8_t* base, size_t bytes, int k) {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_lmu);
    LightBuf& b = g_light[{dev, s}];
    if (base == nullptr) {
        if (!b.owned) b = LightBuf{};
        return;
    }
    const size_t need = (size_t) kLightMaxExp * kLightRows * (size_t) std::max(k, 8192);
    const size_t q_sz = (need + 255u) & ~size_t(255u);
    const size_t d_sz = (need / 32 * sizeof(float) + 255u) & ~size_t(255u);
    if (bytes < q_sz + d_sz) return;
    if (b.owned) {
        if (b.q != nullptr) cudaFree(b.q);
        if (b.d != nullptr) cudaFree(b.d);
    }
    b.q = (int8_t*) base;
    b.d = (float*) (base + q_sz);
    b.cap = need;
    b.owned = false;
}

// Cleanroom trellis stubs (not used by DeepSeek-V4.1-Flash-1214 GGUF quants).
namespace tq {
bool gate_up(const Args&, int, int, cudaStream_t) { return false; }
bool down(const Args&, int, int, cudaStream_t) { return false; }
bool set_gate_up(const SetArgs&, cudaStream_t) { return false; }
bool set_down(const SetArgs&, cudaStream_t) { return false; }
bool mv(const MvJob*, int, cudaStream_t) { return false; }
bool mv_q5k_swiglu(const uint8_t*, size_t, const uint8_t*, size_t, int, int, int, float, const int8_t*, const float*, const float2*, float*, size_t, cudaStream_t) { return false; }
void prepare_v100_moe(cudaStream_t) {}
}  // namespace tq

int apply_uniform_carveout(int mode) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDACC__)
    if (!s69::carveout_applies_glue(mode)) return 0;
    int n = 0;
    auto set_c = [&](auto k) { n += s69::set_max_shared_carveout(k); };
    // Mode 1: glue / bucket / conversion kernels.
    set_c(v100_moe::build_win_buckets_kernel);
    set_c(v100_moe::build_v100_bsoa_tiles_kernel);
    set_c(iq1_wmma::build_iq1_wmma_tiles_kernel);
    set_c(q5k_wmma::f32_strided_to_f16_kernel);
    set_c(f16_to_f32_kernel);
    set_c(gather_f16_kernel);
    set_c(swiglu_f16_kernel);
    // Mode 2: dense Q5_K / Q8_0 GEMV & MMA884 kernels.
    if (s69::carveout_applies_dense(mode)) {
        set_c(mv_q5k_kernel<1>);  set_c(mv_q5k_kernel<4>);  set_c(mv_q5k_kernel<8>);  set_c(mv_q5k_kernel<16>);
        set_c(mv_q5k_nblk2_kernel<1, 4>); set_c(mv_q5k_nblk2_kernel<4>); set_c(mv_q5k_nblk2_kernel<8>); set_c(mv_q5k_nblk2_kernel<16>);
        set_c(mv_q5k_nblk5_kernel<1, 4>); set_c(mv_q5k_nblk5_kernel<4>); set_c(mv_q5k_nblk5_kernel<8>); set_c(mv_q5k_nblk5_kernel<16>);
        set_c(mv_q5k_swiglu_kernel<1, 4>); set_c(mv_q5k_swiglu_kernel<4, 4>); set_c(mv_q5k_swiglu_kernel<8, 4>);
        set_c(mma884::q5k_mma884_kernel<4, 1, true>);  set_c(mma884::q5k_mma884_kernel<2, 1, true>);
        set_c(mma884::q5k_mma884_kernel<4, 1, false>); set_c(mma884::q5k_mma884_kernel<2, 1, false>);
        set_c(mma884::q5k_mma884_kernel<4, 2>);        set_c(mma884::q5k_mma884_kernel<2, 2>);
        set_c(mma884::q5k_mma884_kernel<4, 4>);        set_c(mma884::q5k_mma884_kernel<2, 4>);
        set_c(mma884::q5k_mma884_multi_kernel<4, 1>);  set_c(mma884::q5k_mma884_multi_kernel<2, 1>);
        set_c(mma884::q5k_mma884_multi_kernel<4, 2>);  set_c(mma884::q5k_mma884_multi_kernel<2, 2>);
        set_c(mma884::q5k_mma884_multi_kernel<4, 4>);  set_c(mma884::q5k_mma884_multi_kernel<2, 4>);
        set_c(mma884::q5k_mma884_swiglu_kernel<4, 1>); set_c(mma884::q5k_mma884_swiglu_kernel<2, 1>);
        set_c(mma884::q5k_mma884_swiglu_kernel<4, 2>); set_c(mma884::q5k_mma884_swiglu_kernel<2, 2>);
        set_c(mma884::q5k_mma884_swiglu_kernel<4, 4>); set_c(mma884::q5k_mma884_swiglu_kernel<2, 4>);
        set_c(mma884::q8_0_mma884_kernel<4, 1>);       set_c(mma884::q8_0_mma884_kernel<2, 2>); set_c(mma884::q8_0_mma884_kernel<2, 4>);
        set_c(mma884::q8_0_mma884_multi_kernel<4, 1>); set_c(mma884::q8_0_mma884_multi_kernel<4, 2>); set_c(mma884::q8_0_mma884_multi_kernel<4, 4>);
    }
    return n;
#else
    (void) mode;
    return 0;
#endif
}

}  // namespace strata::ds4::gguf::iq