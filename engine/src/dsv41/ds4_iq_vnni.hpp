// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); adapted to strata-quant-common.h (zero ggml-cpu dep).
// Wave S9c: AVX-512 VNNI + BMI2 multi-token CPU kernels for IQ1_S, IQ1_M, IQ2_XXS, and IQ2_S (Cascade Lake+).
// Included exclusively by ds4_iq_cpu.cpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__) || defined(__AVX512VNNI__))
#define STRATA_DS4_IQ_VNNI_BUILT 1
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#else
#include <intrin.h>
#endif
#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
#define IQ1V_TARGET(s) __attribute__((target(s)))
#define IQ1V_FI __attribute__((always_inline)) inline
#define IQ1V_NOINLINE __attribute__((noinline))
#else
#define IQ1V_TARGET(s)
#define IQ1V_FI __forceinline
#define IQ1V_NOINLINE __declspec(noinline)
#endif
#define IQ1V_VNNI IQ1V_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,bmi2,avx2,fma,f16c")

namespace strata::ds4::gguf::iq_vnni {
namespace {

inline void cpuid_ex(uint32_t leaf, uint32_t sub, uint32_t out[4]) {
#if defined(__GNUC__) || defined(__clang__)
    __cpuid_count(leaf, sub, out[0], out[1], out[2], out[3]);
#else
    int r[4];
    __cpuidex(r, (int) leaf, (int) sub);
    for (int i = 0; i < 4; ++i) out[i] = (uint32_t) r[i];
#endif
}

inline uint64_t xgetbv0() {
#if defined(__GNUC__) || defined(__clang__)
    uint32_t lo = 0, hi = 0;
    asm volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0u));
    return ((uint64_t) hi << 32) | lo;
#else
    return _xgetbv(0);
#endif
}

inline bool avx512f_cpu_ok() {
    static const bool ok = [] {
        uint32_t r[4] = {};
        cpuid_ex(0, 0, r);
        if (r[0] < 7) return false;
        cpuid_ex(1, 0, r);
        const bool osxsave = (r[2] & (1u << 27)) != 0;
        const bool avx     = (r[2] & (1u << 28)) != 0;
        const bool fma     = (r[2] & (1u << 12)) != 0;
        if (!osxsave || !avx || !fma) return false;
        const uint64_t xcr0 = xgetbv0();
        if ((xcr0 & 0xE6ull) != 0xE6ull) return false;
        cpuid_ex(7, 0, r);
        return (r[1] & (1u << 16)) != 0;
    }();
    return ok;
}

IQ1V_TARGET("avx512f,fma") IQ1V_NOINLINE void reduce_weighted_avx512(
    float* dst, const float* const* ys, const float* ws, int n, int dim) {
    int k0 = 0;
    while (k0 < n) {
        const int kc = std::min(8, n - k0);
        __m512 vw[8];
        for (int k = 0; k < kc; ++k) vw[k] = _mm512_set1_ps(ws[k0 + k]);
        int e = 0;
        if (k0 == 0) {
            for (; e + 16 <= dim; e += 16) {
                __m512 acc = _mm512_mul_ps(vw[0], _mm512_loadu_ps(ys[0] + e));
                for (int k = 1; k < kc; ++k) acc = _mm512_fmadd_ps(vw[k], _mm512_loadu_ps(ys[k] + e), acc);
                _mm512_storeu_ps(dst + e, acc);
            }
            for (; e < dim; ++e) {
                float acc = ws[0] * ys[0][e];
                for (int k = 1; k < kc; ++k) acc += ws[k] * ys[k][e];
                dst[e] = acc;
            }
        } else {
            for (; e + 16 <= dim; e += 16) {
                __m512 acc = _mm512_loadu_ps(dst + e);
                for (int k = 0; k < kc; ++k) acc = _mm512_fmadd_ps(vw[k], _mm512_loadu_ps(ys[k0 + k] + e), acc);
                _mm512_storeu_ps(dst + e, acc);
            }
            for (; e < dim; ++e) {
                float acc = dst[e];
                for (int k = 0; k < kc; ++k) acc += ws[k0 + k] * ys[k0 + k][e];
                dst[e] = acc;
            }
        }
        k0 += kc;
    }
}

inline bool vnni_cpu_ok() {
    static const bool ok = [] {
        uint32_t r[4] = {};
        cpuid_ex(0, 0, r);
        if (r[0] < 7) return false;
        cpuid_ex(1, 0, r);
        const bool osxsave = (r[2] & (1u << 27)) != 0;
        const bool avx     = (r[2] & (1u << 28)) != 0;
        const bool f16c    = (r[2] & (1u << 29)) != 0;
        const bool fma     = (r[2] & (1u << 12)) != 0;
        if (!osxsave || !avx || !f16c || !fma) return false;
        const uint64_t xcr0 = xgetbv0();
        // XMM(1), YMM(2), opmask(5), ZMM_Hi256(6), Hi16_ZMM(7)
        if ((xcr0 & 0xE6ull) != 0xE6ull) return false;
        cpuid_ex(7, 0, r);
        const bool avx2   = (r[1] & (1u << 5)) != 0;
        const bool bmi2   = (r[1] & (1u << 8)) != 0;
        const bool avx512f  = (r[1] & (1u << 16)) != 0;
        const bool avx512dq = (r[1] & (1u << 17)) != 0;
        const bool avx512bw = (r[1] & (1u << 30)) != 0;
        const bool avx512vl = (r[1] & (1u << 31)) != 0;
        const bool vnni512  = (r[2] & (1u << 11)) != 0;
        return avx2 && bmi2 && avx512f && avx512dq && avx512bw && avx512vl && vnni512;
    }();
    return ok;
}

// AMD Zen 1/2 (Family 0x17) executes BMI2 PDEP/PEXT in microcode (~18 cycles); Zen 3+ & Intel Haswell+ are 3-cycle HW.
inline bool pdep_slow_cpu() {
    static const bool slow = [] {
        uint32_t r[4] = {};
        cpuid_ex(0, 0, r);
        const bool amd = (r[1] == 0x68747541u && r[3] == 0x69746e65u && r[2] == 0x444d4163u);
        if (!amd) return false;
        cpuid_ex(1, 0, r);
        const uint32_t base_fam = (r[0] >> 8) & 0xFu;
        const uint32_t ext_fam = (r[0] >> 20) & 0xFFu;
        const uint32_t fam = base_fam == 0xFu ? base_fam + ext_fam : base_fam;
        return fam == 0x17u;
    }();
    return slow;
}

IQ1V_VNNI IQ1V_FI float h2f(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}

IQ1V_FI float mul_exact(float a, float b) {
    // Compiler barrier prevents FMA contraction with following add even under -ffp-contract=fast.
    float p = a * b;
#if defined(__GNUC__) || defined(__clang__)
    asm("" : "+x"(p));
#endif
    return p;
}

IQ1V_FI uint32_t u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

IQ1V_VNNI IQ1V_FI float hsum_ggml(__m256 x) {
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

IQ1V_VNNI IQ1V_FI int32_t hsum_i32_8(__m256i v) {
    __m128i r = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4E));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xB1));
    return _mm_cvtsi128_si32(r);
}

IQ1V_VNNI IQ1V_FI __m256i fold_clx(__m512i a) {
    return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
}

struct Iq2sScLut {
    alignas(64) int16_t tbl[256][16]{};
    constexpr Iq2sScLut() {
        for (int s = 0; s < 256; ++s) {
            const int16_t a = (int16_t) (2 * (s & 0xF) + 1);
            const int16_t b = (int16_t) (2 * (s >> 4) + 1);
            for (int k = 0; k < 8; ++k) tbl[s][k] = a;
            for (int k = 8; k < 16; ++k) tbl[s][k] = b;
        }
    }
};
static constexpr Iq2sScLut kSc2sLut{};

alignas(64) static const int16_t kScHalf16[16][16] = {
    { 1, 1, 1, 1, 1, 1, 1, 1,  1, 1, 1, 1, 1, 1, 1, 1},
    { 3, 3, 3, 3, 3, 3, 3, 3,  3, 3, 3, 3, 3, 3, 3, 3},
    { 5, 5, 5, 5, 5, 5, 5, 5,  5, 5, 5, 5, 5, 5, 5, 5},
    { 7, 7, 7, 7, 7, 7, 7, 7,  7, 7, 7, 7, 7, 7, 7, 7},
    { 9, 9, 9, 9, 9, 9, 9, 9,  9, 9, 9, 9, 9, 9, 9, 9},
    {11,11,11,11,11,11,11,11, 11,11,11,11,11,11,11,11},
    {13,13,13,13,13,13,13,13, 13,13,13,13,13,13,13,13},
    {15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15},
    {17,17,17,17,17,17,17,17, 17,17,17,17,17,17,17,17},
    {19,19,19,19,19,19,19,19, 19,19,19,19,19,19,19,19},
    {21,21,21,21,21,21,21,21, 21,21,21,21,21,21,21,21},
    {23,23,23,23,23,23,23,23, 23,23,23,23,23,23,23,23},
    {25,25,25,25,25,25,25,25, 25,25,25,25,25,25,25,25},
    {27,27,27,27,27,27,27,27, 27,27,27,27,27,27,27,27},
    {29,29,29,29,29,29,29,29, 29,29,29,29,29,29,29,29},
    {31,31,31,31,31,31,31,31, 31,31,31,31,31,31,31,31},
};

IQ1V_VNNI IQ1V_FI __m512i clx_sc2(uint32_t lo, uint32_t hi) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_load_si256((const __m256i*) kScHalf16[lo])),
                              _mm256_load_si256((const __m256i*) kScHalf16[hi]), 1);
}

constexpr int kGuTile = 64;

inline int next_nt_chunk(int rem) {
    if (rem >= 10 || rem == 6) return 6;
    if (rem == 9 || rem == 5) return 5;
    if (rem >= 7 || rem == 4) return 4;
    return rem;
}

template <int NT>
inline void swiglu_epilogue(const float (&gbuf)[NT][kGuTile], const float (&ubuf)[NT][kGuTile],
                            float* const* ff, int rb0, int nr, float limit) {
    if (limit > 0.0f) {
        for (int t = 0; t < NT; ++t) {
            float* dst = ff[t] + rb0;
            for (int rr = 0; rr < nr; ++rr) {
                const float g = std::fmin(gbuf[t][rr], limit);
                const float u = std::fmin(std::fmax(ubuf[t][rr], -limit), limit);
                dst[rr] = (g / (1.0f + std::exp(-g))) * u;
            }
        }
    } else {
        for (int t = 0; t < NT; ++t) {
            float* dst = ff[t] + rb0;
            for (int rr = 0; rr < nr; ++rr) {
                const float g = gbuf[t][rr];
                dst[rr] = (g / (1.0f + std::exp(-g))) * ubuf[t][rr];
            }
        }
    }
}

// ============================================================================
// IQ1_S: AVX-512 VNNI bit-exact fused gate/up and 2-row down (vpgatherdq + T1)
// ============================================================================

template <int NT, int J>
IQ1V_VNNI IQ1V_FI void iq1s_step(const uint8_t* qs, const uint8_t* qh_bytes, __m512i ls8, __m512i zero,
                                 __m256i c_sh, __m256i c_7, const __m512i* yvs, __m512i* acc) {
    const uint32_t h01 = u32(qh_bytes + 4 * J);
    const __m256i q8 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (qs + 8 * J)));
    const __m256i hi = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) h01), c_sh), c_7), 8);
    const __m512i g = _mm512_i32gather_epi64(_mm256_or_si256(q8, hi), (const long long*) iq1s_grid, 8);
    const __mmask64 nz = _mm512_test_epi8_mask(g, g);
    const __mmask64 gn = _mm512_movepi8_mask(g);
    const __m512i ag_ls = _mm512_maskz_mov_epi8(nz, ls8);
    for (int t = 0; t < NT; ++t) {
        const __m512i ys = _mm512_mask_sub_epi8(yvs[t], gn, zero, yvs[t]);
        acc[t] = _mm512_dpbusd_epi32(acc[t], ag_ls, ys);
    }
}

template <int NT, bool FA>
IQ1V_VNNI IQ1V_NOINLINE void iq1s_fused_gu_tile(const uint8_t* gate, const uint8_t* up, size_t rb, int nb,
                                                const block_q8_K* const* y, float* const* gout, float* const* uout,
                                                int nr, bool ff_fma) {
    const __m512i zero = _mm512_setzero_si512();
    const __m128i c_mask7 = _mm_set1_epi16(7), c_one16 = _mm_set1_epi16(1);
    const __m256i c_sh = _mm256_setr_epi32(0, 3, 6, 9, 16, 19, 22, 25);
    const __m256i c_7 = _mm256_set1_epi32(7);
    const __m512i c_s0 = _mm512_set_epi64(0x0202020202020202ll,0x0202020202020202ll,0x0202020202020202ll,0x0202020202020202ll,
                                          0x0000000000000000ll,0x0000000000000000ll,0x0000000000000000ll,0x0000000000000000ll);
    const __m512i c_s1 = _mm512_set_epi64(0x0606060606060606ll,0x0606060606060606ll,0x0606060606060606ll,0x0606060606060606ll,
                                          0x0404040404040404ll,0x0404040404040404ll,0x0404040404040404ll,0x0404040404040404ll);
    const __m512i c_s2 = _mm512_set_epi64(0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,
                                          0x0808080808080808ll,0x0808080808080808ll,0x0808080808080808ll,0x0808080808080808ll);
    const __m512i c_s3 = _mm512_set_epi64(0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,
                                          0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll);
    const __m256i c_dup = _mm256_setr_epi16(0,0, 1,1, 2,2, 3,3, 4,4, 5,5, 6,6, 7,7);

    for (int r = 0; r < nr; ++r) {
        const uint8_t* rg = gate + (size_t) r * rb;
        const uint8_t* ru = up + (size_t) r * rb;
        __m256 accfg[NT], accfu[NT];
        float acc1g[NT], acc1u[NT];
        for (int t = 0; t < NT; ++t) {
            accfg[t] = accfu[t] = _mm256_setzero_ps();
            acc1g[t] = acc1u[t] = 0.0f;
        }
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bg = rg + (size_t) i * sizeof(block_iq1_s);
            const uint8_t* bu = ru + (size_t) i * sizeof(block_iq1_s);
            _mm_prefetch((const char*) bg + 512, _MM_HINT_T1);
            _mm_prefetch((const char*) bu + 512, _MM_HINT_T1);
            uint16_t dhg, dhu;
            std::memcpy(&dhg, bg, 2);
            std::memcpy(&dhu, bu, 2);
            const __m128i qhg = _mm_loadu_si128((const __m128i*) (bg + 34));
            const __m128i qhu = _mm_loadu_si128((const __m128i*) (bu + 34));
            const __m128i lsg = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhg, 12), c_mask7), 1), c_one16);
            const __m128i lsu = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhu, 12), c_mask7), 1), c_one16);
            const __m256i slg = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(lsg, _mm_or_si128(qhg, c_one16))));
            const __m256i slu = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(lsu, _mm_or_si128(qhu, c_one16))));
            const __m512i lsg_b = _mm512_broadcast_i32x4(lsg);
            const __m512i lsu_b = _mm512_broadcast_i32x4(lsu);
            __m512i ag[NT], au[NT];
            for (int t = 0; t < NT; ++t) ag[t] = au[t] = _mm512_setzero_si512();
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs));
                iq1s_step<NT, 0>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsg_b, c_s0), zero, c_sh, c_7, yvs, ag);
                iq1s_step<NT, 0>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsu_b, c_s0), zero, c_sh, c_7, yvs, au);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64));
                iq1s_step<NT, 1>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsg_b, c_s1), zero, c_sh, c_7, yvs, ag);
                iq1s_step<NT, 1>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsu_b, c_s1), zero, c_sh, c_7, yvs, au);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                iq1s_step<NT, 2>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsg_b, c_s2), zero, c_sh, c_7, yvs, ag);
                iq1s_step<NT, 2>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsu_b, c_s2), zero, c_sh, c_7, yvs, au);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                iq1s_step<NT, 3>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsg_b, c_s3), zero, c_sh, c_7, yvs, ag);
                iq1s_step<NT, 3>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsu_b, c_s3), zero, c_sh, c_7, yvs, au);
            }
            const float dxg = h2f(dhg), dxu = h2f(dhu);
            for (int t = 0; t < NT; ++t) {
                const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                const float dg = y[t][i].d * dxg, du = y[t][i].d * dxu;
                const __m256i sg = _mm256_add_epi32(_mm512_castsi512_si256(ag[t]), _mm512_extracti64x4_epi64(ag[t], 1));
                accfg[t] = _mm256_fmadd_ps(_mm256_set1_ps(dg), _mm256_cvtepi32_ps(sg), accfg[t]);
                const float s1g = (float) hsum_i32_8(_mm256_madd_epi16(bs, slg));
                if constexpr (FA) acc1g[t] = std::fma(dg, s1g, acc1g[t]);
                else acc1g[t] = acc1g[t] + mul_exact(dg, s1g);

                const __m256i su = _mm256_add_epi32(_mm512_castsi512_si256(au[t]), _mm512_extracti64x4_epi64(au[t], 1));
                accfu[t] = _mm256_fmadd_ps(_mm256_set1_ps(du), _mm256_cvtepi32_ps(su), accfu[t]);
                const float s1u = (float) hsum_i32_8(_mm256_madd_epi16(bs, slu));
                if constexpr (FA) acc1u[t] = std::fma(du, s1u, acc1u[t]);
                else acc1u[t] = acc1u[t] + mul_exact(du, s1u);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float hfg = hsum_ggml(accfg[t]), hfu = hsum_ggml(accfu[t]);
            gout[t][r] = ff_fma ? std::fma(IQ1S_DELTA, acc1g[t], hfg) : hfg + mul_exact(IQ1S_DELTA, acc1g[t]);
            uout[t][r] = ff_fma ? std::fma(IQ1S_DELTA, acc1u[t], hfu) : hfu + mul_exact(IQ1S_DELTA, acc1u[t]);
        }
    }
}

template <int NT, bool FA>
IQ1V_VNNI IQ1V_NOINLINE void iq1s_rows_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y,
                                         float* const* out, int nr, bool ff_fma) {
    const __m512i zero = _mm512_setzero_si512();
    const __m128i c_mask7 = _mm_set1_epi16(7), c_one16 = _mm_set1_epi16(1);
    const __m256i c_sh = _mm256_setr_epi32(0, 3, 6, 9, 16, 19, 22, 25);
    const __m256i c_7 = _mm256_set1_epi32(7);
    const __m512i c_s0 = _mm512_set_epi64(0x0202020202020202ll,0x0202020202020202ll,0x0202020202020202ll,0x0202020202020202ll,
                                          0x0000000000000000ll,0x0000000000000000ll,0x0000000000000000ll,0x0000000000000000ll);
    const __m512i c_s1 = _mm512_set_epi64(0x0606060606060606ll,0x0606060606060606ll,0x0606060606060606ll,0x0606060606060606ll,
                                          0x0404040404040404ll,0x0404040404040404ll,0x0404040404040404ll,0x0404040404040404ll);
    const __m512i c_s2 = _mm512_set_epi64(0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,
                                          0x0808080808080808ll,0x0808080808080808ll,0x0808080808080808ll,0x0808080808080808ll);
    const __m512i c_s3 = _mm512_set_epi64(0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,
                                          0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll);
    const __m256i c_dup = _mm256_setr_epi16(0,0, 1,1, 2,2, 3,3, 4,4, 5,5, 6,6, 7,7);

    int r = 0;
    if constexpr (NT <= 4) {
        for (; r + 1 < nr; r += 2) {
            const uint8_t* row0 = w + (size_t) r * rb;
            const uint8_t* row1 = row0 + rb;
            __m256 accf0[NT], accf1[NT];
            float acc10[NT], acc11[NT];
            for (int t = 0; t < NT; ++t) {
                accf0[t] = accf1[t] = _mm256_setzero_ps();
                acc10[t] = acc11[t] = 0.0f;
            }
            for (int i = 0; i < nb; ++i) {
                const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_s);
                const uint8_t* b1 = row1 + (size_t) i * sizeof(block_iq1_s);
                _mm_prefetch((const char*) b0 + 512, _MM_HINT_T1);
                _mm_prefetch((const char*) b1 + 512, _MM_HINT_T1);
                uint16_t dh0, dh1;
                std::memcpy(&dh0, b0, 2);
                std::memcpy(&dh1, b1, 2);
                const __m128i qh0 = _mm_loadu_si128((const __m128i*) (b0 + 34));
                const __m128i qh1 = _mm_loadu_si128((const __m128i*) (b1 + 34));
                const __m128i ls0 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 12), c_mask7), 1), c_one16);
                const __m128i ls1 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh1, 12), c_mask7), 1), c_one16);
                const __m256i sl0 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls0, _mm_or_si128(qh0, c_one16))));
                const __m256i sl1 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls1, _mm_or_si128(qh1, c_one16))));
                const __m512i ls0_b = _mm512_broadcast_i32x4(ls0);
                const __m512i ls1_b = _mm512_broadcast_i32x4(ls1);
                __m512i a0[NT], a1[NT];
                for (int t = 0; t < NT; ++t) a0[t] = a1[t] = _mm512_setzero_si512();
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs));
                    iq1s_step<NT, 0>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s0), zero, c_sh, c_7, yvs, a0);
                    iq1s_step<NT, 0>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(ls1_b, c_s0), zero, c_sh, c_7, yvs, a1);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64));
                    iq1s_step<NT, 1>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s1), zero, c_sh, c_7, yvs, a0);
                    iq1s_step<NT, 1>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(ls1_b, c_s1), zero, c_sh, c_7, yvs, a1);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                    iq1s_step<NT, 2>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s2), zero, c_sh, c_7, yvs, a0);
                    iq1s_step<NT, 2>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(ls1_b, c_s2), zero, c_sh, c_7, yvs, a1);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                    iq1s_step<NT, 3>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s3), zero, c_sh, c_7, yvs, a0);
                    iq1s_step<NT, 3>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(ls1_b, c_s3), zero, c_sh, c_7, yvs, a1);
                }
                const float dx0 = h2f(dh0), dx1 = h2f(dh1);
                for (int t = 0; t < NT; ++t) {
                    const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                    const float d0 = y[t][i].d * dx0, d1 = y[t][i].d * dx1;
                    const __m256i s0 = _mm256_add_epi32(_mm512_castsi512_si256(a0[t]), _mm512_extracti64x4_epi64(a0[t], 1));
                    accf0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s0), accf0[t]);
                    const float dlt0 = (float) hsum_i32_8(_mm256_madd_epi16(bs, sl0));
                    if constexpr (FA) acc10[t] = std::fma(d0, dlt0, acc10[t]);
                    else acc10[t] = acc10[t] + mul_exact(d0, dlt0);

                    const __m256i s1 = _mm256_add_epi32(_mm512_castsi512_si256(a1[t]), _mm512_extracti64x4_epi64(a1[t], 1));
                    accf1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(s1), accf1[t]);
                    const float dlt1 = (float) hsum_i32_8(_mm256_madd_epi16(bs, sl1));
                    if constexpr (FA) acc11[t] = std::fma(d1, dlt1, acc11[t]);
                    else acc11[t] = acc11[t] + mul_exact(d1, dlt1);
                }
            }
            for (int t = 0; t < NT; ++t) {
                const float hf0 = hsum_ggml(accf0[t]), hf1 = hsum_ggml(accf1[t]);
                out[t][r] = ff_fma ? std::fma(IQ1S_DELTA, acc10[t], hf0) : hf0 + mul_exact(IQ1S_DELTA, acc10[t]);
                out[t][r + 1] = ff_fma ? std::fma(IQ1S_DELTA, acc11[t], hf1) : hf1 + mul_exact(IQ1S_DELTA, acc11[t]);
            }
        }
    }
    for (; r < nr; ++r) {
        const uint8_t* row0 = w + (size_t) r * rb;
        __m256 accf0[NT];
        float acc10[NT];
        for (int t = 0; t < NT; ++t) {
            accf0[t] = _mm256_setzero_ps();
            acc10[t] = 0.0f;
        }
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_s);
            _mm_prefetch((const char*) b0 + 512, _MM_HINT_T1);
            uint16_t dh0;
            std::memcpy(&dh0, b0, 2);
            const __m128i qh0 = _mm_loadu_si128((const __m128i*) (b0 + 34));
            const __m128i ls0 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 12), c_mask7), 1), c_one16);
            const __m256i sl0 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls0, _mm_or_si128(qh0, c_one16))));
            const __m512i ls0_b = _mm512_broadcast_i32x4(ls0);
            __m512i a0[NT];
            for (int t = 0; t < NT; ++t) a0[t] = _mm512_setzero_si512();
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs));
                iq1s_step<NT, 0>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s0), zero, c_sh, c_7, yvs, a0);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64));
                iq1s_step<NT, 1>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s1), zero, c_sh, c_7, yvs, a0);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                iq1s_step<NT, 2>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s2), zero, c_sh, c_7, yvs, a0);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                iq1s_step<NT, 3>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s3), zero, c_sh, c_7, yvs, a0);
            }
            const float dx0 = h2f(dh0);
            for (int t = 0; t < NT; ++t) {
                const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                const float d0 = y[t][i].d * dx0;
                const __m256i s0 = _mm256_add_epi32(_mm512_castsi512_si256(a0[t]), _mm512_extracti64x4_epi64(a0[t], 1));
                accf0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s0), accf0[t]);
                const float dlt0 = (float) hsum_i32_8(_mm256_madd_epi16(bs, sl0));
                if constexpr (FA) acc10[t] = std::fma(d0, dlt0, acc10[t]);
                else acc10[t] = acc10[t] + mul_exact(d0, dlt0);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float hf0 = hsum_ggml(accf0[t]);
            out[t][r] = ff_fma ? std::fma(IQ1S_DELTA, acc10[t], hf0) : hf0 + mul_exact(IQ1S_DELTA, acc10[t]);
        }
    }
}

template <int NT>
void iq1s_gu_n(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const block_q8_K* const* y,
               float* const* ff, int r0, int r1, float limit, int fma_mode) {
    const bool fa = (fma_mode & 1) != 0, ff_fma = (fma_mode & 2) != 0;
    float gbuf[NT][kGuTile], ubuf[NT][kGuTile];
    float* gp[NT];
    float* up_p[NT];
    for (int t = 0; t < NT; ++t) {
        gp[t] = gbuf[t];
        up_p[t] = ubuf[t];
    }
    for (int rb0 = r0; rb0 < r1; rb0 += kGuTile) {
        const int nr = std::min(kGuTile, r1 - rb0);
        const uint8_t* gptr = gate + (size_t) rb0 * rb;
        const uint8_t* uptr = up + (size_t) rb0 * rb;
        if constexpr (NT <= 4) {
            if (fa) iq1s_fused_gu_tile<NT, true>(gptr, uptr, rb, nb, y, gp, up_p, nr, ff_fma);
            else    iq1s_fused_gu_tile<NT, false>(gptr, uptr, rb, nb, y, gp, up_p, nr, ff_fma);
        } else {
            if (fa) {
                iq1s_rows_n<NT, true>(gptr, rb, nb, y, gp, nr, ff_fma);
                iq1s_rows_n<NT, true>(uptr, rb, nb, y, up_p, nr, ff_fma);
            } else {
                iq1s_rows_n<NT, false>(gptr, rb, nb, y, gp, nr, ff_fma);
                iq1s_rows_n<NT, false>(uptr, rb, nb, y, up_p, nr, ff_fma);
            }
        }
        swiglu_epilogue<NT>(gbuf, ubuf, ff, rb0, nr, limit);
    }
}

template <int NT>
void iq1s_down_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1,
                 int fma_mode) {
    const bool fa = (fma_mode & 1) != 0, ff_fma = (fma_mode & 2) != 0;
    float* o[NT];
    for (int t = 0; t < NT; ++t) o[t] = out[t] + r0;
    if (fa) iq1s_rows_n<NT, true>(w + (size_t) r0 * rb, rb, nb, y, o, r1 - r0, ff_fma);
    else    iq1s_rows_n<NT, false>(w + (size_t) r0 * rb, rb, nb, y, o, r1 - r0, ff_fma);
}

// ============================================================================
// IQ1_M: AVX-512 VNNI bit-exact fused gate/up and 2-row down (vpgatherdq + hoisted ypair)
// ============================================================================

constexpr int kIq1mHoistMaxNb = 32;

template <int NT>
IQ1V_VNNI IQ1V_FI void iq1m_step(const uint8_t* blk, int j, __m512i scw512, __m512i idx_j, __m512i zero,
                                 __m256i c_sh_h, __m256i c_7, const __m512i* yvs, const __m512i* ypair,
                                 __m512i* acc, __m512i* acd) {
    const uint32_t h = u32(blk + 32 + 4 * j);
    const __m256i q8 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (blk + 8 * j)));
    const __m256i hi = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) h), c_sh_h), c_7), 8);
    const __m512i g = _mm512_i32gather_epi64(_mm256_or_si256(q8, hi), (const long long*) iq1s_grid, 8);
    const __m512i ag = _mm512_abs_epi8(g);
    const __mmask64 gn = _mm512_movepi8_mask(g);
    const __m512i sc = _mm512_permutexvar_epi16(idx_j, scw512);
    const __mmask32 dn = (__mmask32) (_pdep_u32(_pext_u32(h, 0x88888888u), 0x11111111u) * 15u);
    const __m512i sd = _mm512_mask_sub_epi16(sc, dn, zero, sc);
    for (int t = 0; t < NT; ++t) {
        const __m512i ys = _mm512_mask_sub_epi8(yvs[t], gn, zero, yvs[t]);
        acc[t] = _mm512_dpwssd_epi32(acc[t], _mm512_maddubs_epi16(ag, ys), sc);
        acd[t] = _mm512_dpwssd_epi32(acd[t], ypair[t], sd);
    }
}

template <int NT>
IQ1V_VNNI IQ1V_NOINLINE void iq1m_fused_gu_tile(const uint8_t* gate, const uint8_t* up, size_t rb, int nb,
                                                const block_q8_K* const* y, float* const* gout, float* const* uout,
                                                int nr, bool fma_final) {
    const __m512i zero = _mm512_setzero_si512(), one = _mm512_set1_epi8(1);
    alignas(64) __m512i yp_buf[NT][kIq1mHoistMaxNb][4];
    const bool hoisted = (nb <= kIq1mHoistMaxNb);
    if (hoisted) {
        for (int t = 0; t < NT; ++t)
            for (int i = 0; i < nb; ++i)
                for (int j = 0; j < 4; ++j)
                    yp_buf[t][i][j] = _mm512_maddubs_epi16(one, _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j)));
    }
    const __m256i c_shifts = _mm256_setr_epi64x(0, 3, 6, 9);
    const __m256i c_mask7 = _mm256_set1_epi16(7);
    const __m256i c_one16 = _mm256_set1_epi16(1);
    const __m256i c_sh_h = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i c_7 = _mm256_set1_epi32(7);
    const __m512i c_idx0 = _mm512_set_epi16(
        12,12,12,12,12,12,12,12, 8,8,8,8,8,8,8,8, 4,4,4,4,4,4,4,4, 0,0,0,0,0,0,0,0);
    const __m512i c_idx[4] = {
        c_idx0, _mm512_add_epi16(c_idx0, _mm512_set1_epi16(1)),
        _mm512_add_epi16(c_idx0, _mm512_set1_epi16(2)), _mm512_add_epi16(c_idx0, _mm512_set1_epi16(3))
    };

    for (int r = 0; r < nr; ++r) {
        const uint8_t* rg = gate + (size_t) r * rb;
        const uint8_t* ru = up + (size_t) r * rb;
        __m256 accfg[NT], accdg[NT], accfu[NT], accdu[NT];
        for (int t = 0; t < NT; ++t) accfg[t] = accdg[t] = accfu[t] = accdu[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bg = rg + (size_t) i * sizeof(block_iq1_m);
            const uint8_t* bu = ru + (size_t) i * sizeof(block_iq1_m);
            _mm_prefetch((const char*) bg + 512, _MM_HINT_T1);
            _mm_prefetch((const char*) bu + 512, _MM_HINT_T1);
            uint64_t swg, swu;
            std::memcpy(&swg, bg + 48, 8);
            std::memcpy(&swu, bu + 48, 8);
            const uint16_t dhg = (uint16_t) (((swg >> 12) & 0x000f) | ((swg >> 24) & 0x00f0) | ((swg >> 36) & 0x0f00) | ((swg >> 48) & 0xf000));
            const uint16_t dhu = (uint16_t) (((swu >> 12) & 0x000f) | ((swu >> 24) & 0x00f0) | ((swu >> 36) & 0x0f00) | ((swu >> 48) & 0xf000));
            __m256i scg = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) swg), c_shifts), c_mask7);
            scg = _mm256_add_epi16(_mm256_add_epi16(scg, scg), c_one16);
            __m256i scu = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) swu), c_shifts), c_mask7);
            scu = _mm256_add_epi16(_mm256_add_epi16(scu, scu), c_one16);
            const __m512i scg512 = _mm512_castsi256_si512(scg);
            const __m512i scu512 = _mm512_castsi256_si512(scu);

            __m512i ag[NT], adg[NT], au[NT], adu[NT];
            for (int t = 0; t < NT; ++t) ag[t] = adg[t] = au[t] = adu[t] = _mm512_setzero_si512();
            for (int j = 0; j < 4; ++j) {
                __m512i yvs[NT], ypair[NT];
                for (int t = 0; t < NT; ++t) {
                    yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    ypair[t] = hoisted ? yp_buf[t][i][j] : _mm512_maddubs_epi16(one, yvs[t]);
                }
                iq1m_step<NT>(bg, j, scg512, c_idx[j], zero, c_sh_h, c_7, yvs, ypair, ag, adg);
                iq1m_step<NT>(bu, j, scu512, c_idx[j], zero, c_sh_h, c_7, yvs, ypair, au, adu);
            }
            const float dxg = h2f(dhg), dxu = h2f(dhu);
            for (int t = 0; t < NT; ++t) {
                const __m256 dg = _mm256_set1_ps(y[t][i].d * dxg);
                const __m256i sg = _mm256_add_epi32(_mm512_castsi512_si256(ag[t]), _mm512_extracti64x4_epi64(ag[t], 1));
                const __m256i sdg = _mm256_add_epi32(_mm512_castsi512_si256(adg[t]), _mm512_extracti64x4_epi64(adg[t], 1));
                accfg[t] = _mm256_fmadd_ps(dg, _mm256_cvtepi32_ps(sg), accfg[t]);
                accdg[t] = _mm256_fmadd_ps(dg, _mm256_cvtepi32_ps(sdg), accdg[t]);

                const __m256 du = _mm256_set1_ps(y[t][i].d * dxu);
                const __m256i su = _mm256_add_epi32(_mm512_castsi512_si256(au[t]), _mm512_extracti64x4_epi64(au[t], 1));
                const __m256i sdu = _mm256_add_epi32(_mm512_castsi512_si256(adu[t]), _mm512_extracti64x4_epi64(adu[t], 1));
                accfu[t] = _mm256_fmadd_ps(du, _mm256_cvtepi32_ps(su), accfu[t]);
                accdu[t] = _mm256_fmadd_ps(du, _mm256_cvtepi32_ps(sdu), accdu[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float hfg = hsum_ggml(accfg[t]), hdg = hsum_ggml(accdg[t]);
            const float hfu = hsum_ggml(accfu[t]), hdu = hsum_ggml(accdu[t]);
            gout[t][r] = fma_final ? std::fma(IQ1M_DELTA, hdg, hfg) : hfg + mul_exact(IQ1M_DELTA, hdg);
            uout[t][r] = fma_final ? std::fma(IQ1M_DELTA, hdu, hfu) : hfu + mul_exact(IQ1M_DELTA, hdu);
        }
    }
}

template <int NT>
IQ1V_VNNI IQ1V_NOINLINE void iq1m_rows_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y,
                                         float* const* out, int nr, bool fma_final) {
    const __m512i zero = _mm512_setzero_si512(), one = _mm512_set1_epi8(1);
    alignas(64) __m512i yp_buf[NT][kIq1mHoistMaxNb][4];
    const bool hoisted = (nb <= kIq1mHoistMaxNb);
    if (hoisted) {
        for (int t = 0; t < NT; ++t)
            for (int i = 0; i < nb; ++i)
                for (int j = 0; j < 4; ++j)
                    yp_buf[t][i][j] = _mm512_maddubs_epi16(one, _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j)));
    }
    const __m256i c_shifts = _mm256_setr_epi64x(0, 3, 6, 9);
    const __m256i c_mask7 = _mm256_set1_epi16(7);
    const __m256i c_one16 = _mm256_set1_epi16(1);
    const __m256i c_sh_h = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i c_7 = _mm256_set1_epi32(7);
    const __m512i c_idx0 = _mm512_set_epi16(
        12,12,12,12,12,12,12,12, 8,8,8,8,8,8,8,8, 4,4,4,4,4,4,4,4, 0,0,0,0,0,0,0,0);
    const __m512i c_idx[4] = {
        c_idx0, _mm512_add_epi16(c_idx0, _mm512_set1_epi16(1)),
        _mm512_add_epi16(c_idx0, _mm512_set1_epi16(2)), _mm512_add_epi16(c_idx0, _mm512_set1_epi16(3))
    };

    int r = 0;
    if constexpr (NT <= 3) {
        for (; r + 1 < nr; r += 2) {
            const uint8_t* row0 = w + (size_t) r * rb;
            const uint8_t* row1 = row0 + rb;
            __m256 accf0[NT], accd0[NT], accf1[NT], accd1[NT];
            for (int t = 0; t < NT; ++t) accf0[t] = accd0[t] = accf1[t] = accd1[t] = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_m);
                const uint8_t* b1 = row1 + (size_t) i * sizeof(block_iq1_m);
                _mm_prefetch((const char*) b0 + 512, _MM_HINT_T1);
                _mm_prefetch((const char*) b1 + 512, _MM_HINT_T1);
                uint64_t sw0, sw1;
                std::memcpy(&sw0, b0 + 48, 8);
                std::memcpy(&sw1, b1 + 48, 8);
                const uint16_t dh0 = (uint16_t) (((sw0 >> 12) & 0x000f) | ((sw0 >> 24) & 0x00f0) | ((sw0 >> 36) & 0x0f00) | ((sw0 >> 48) & 0xf000));
                const uint16_t dh1 = (uint16_t) (((sw1 >> 12) & 0x000f) | ((sw1 >> 24) & 0x00f0) | ((sw1 >> 36) & 0x0f00) | ((sw1 >> 48) & 0xf000));
                __m256i sc0 = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) sw0), c_shifts), c_mask7);
                sc0 = _mm256_add_epi16(_mm256_add_epi16(sc0, sc0), c_one16);
                __m256i sc1 = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) sw1), c_shifts), c_mask7);
                sc1 = _mm256_add_epi16(_mm256_add_epi16(sc1, sc1), c_one16);
                const __m512i sc0_512 = _mm512_castsi256_si512(sc0);
                const __m512i sc1_512 = _mm512_castsi256_si512(sc1);

                __m512i a0[NT], ad0[NT], a1[NT], ad1[NT];
                for (int t = 0; t < NT; ++t) a0[t] = ad0[t] = a1[t] = ad1[t] = _mm512_setzero_si512();
                for (int j = 0; j < 4; ++j) {
                    __m512i yvs[NT], ypair[NT];
                    for (int t = 0; t < NT; ++t) {
                        yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                        ypair[t] = hoisted ? yp_buf[t][i][j] : _mm512_maddubs_epi16(one, yvs[t]);
                    }
                    iq1m_step<NT>(b0, j, sc0_512, c_idx[j], zero, c_sh_h, c_7, yvs, ypair, a0, ad0);
                    iq1m_step<NT>(b1, j, sc1_512, c_idx[j], zero, c_sh_h, c_7, yvs, ypair, a1, ad1);
                }
                const float dx0 = h2f(dh0), dx1 = h2f(dh1);
                for (int t = 0; t < NT; ++t) {
                    const __m256 d0 = _mm256_set1_ps(y[t][i].d * dx0);
                    const __m256i s0 = _mm256_add_epi32(_mm512_castsi512_si256(a0[t]), _mm512_extracti64x4_epi64(a0[t], 1));
                    const __m256i sd0 = _mm256_add_epi32(_mm512_castsi512_si256(ad0[t]), _mm512_extracti64x4_epi64(ad0[t], 1));
                    accf0[t] = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(s0), accf0[t]);
                    accd0[t] = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(sd0), accd0[t]);

                    const __m256 d1 = _mm256_set1_ps(y[t][i].d * dx1);
                    const __m256i s1 = _mm256_add_epi32(_mm512_castsi512_si256(a1[t]), _mm512_extracti64x4_epi64(a1[t], 1));
                    const __m256i sd1 = _mm256_add_epi32(_mm512_castsi512_si256(ad1[t]), _mm512_extracti64x4_epi64(ad1[t], 1));
                    accf1[t] = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(s1), accf1[t]);
                    accd1[t] = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(sd1), accd1[t]);
                }
            }
            for (int t = 0; t < NT; ++t) {
                const float hf0 = hsum_ggml(accf0[t]), hd0 = hsum_ggml(accd0[t]);
                const float hf1 = hsum_ggml(accf1[t]), hd1 = hsum_ggml(accd1[t]);
                out[t][r] = fma_final ? std::fma(IQ1M_DELTA, hd0, hf0) : hf0 + mul_exact(IQ1M_DELTA, hd0);
                out[t][r + 1] = fma_final ? std::fma(IQ1M_DELTA, hd1, hf1) : hf1 + mul_exact(IQ1M_DELTA, hd1);
            }
        }
    }
    for (; r < nr; ++r) {
        const uint8_t* row0 = w + (size_t) r * rb;
        __m256 accf0[NT], accd0[NT];
        for (int t = 0; t < NT; ++t) accf0[t] = accd0[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_m);
            _mm_prefetch((const char*) b0 + 512, _MM_HINT_T1);
            uint64_t sw0;
            std::memcpy(&sw0, b0 + 48, 8);
            const uint16_t dh0 = (uint16_t) (((sw0 >> 12) & 0x000f) | ((sw0 >> 24) & 0x00f0) | ((sw0 >> 36) & 0x0f00) | ((sw0 >> 48) & 0xf000));
            __m256i sc0 = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) sw0), c_shifts), c_mask7);
            sc0 = _mm256_add_epi16(_mm256_add_epi16(sc0, sc0), c_one16);
            const __m512i sc0_512 = _mm512_castsi256_si512(sc0);

            __m512i a0[NT], ad0[NT];
            for (int t = 0; t < NT; ++t) a0[t] = ad0[t] = _mm512_setzero_si512();
            for (int j = 0; j < 4; ++j) {
                __m512i yvs[NT], ypair[NT];
                for (int t = 0; t < NT; ++t) {
                    yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    ypair[t] = hoisted ? yp_buf[t][i][j] : _mm512_maddubs_epi16(one, yvs[t]);
                }
                iq1m_step<NT>(b0, j, sc0_512, c_idx[j], zero, c_sh_h, c_7, yvs, ypair, a0, ad0);
            }
            const float dx0 = h2f(dh0);
            for (int t = 0; t < NT; ++t) {
                const __m256 d0 = _mm256_set1_ps(y[t][i].d * dx0);
                const __m256i s0 = _mm256_add_epi32(_mm512_castsi512_si256(a0[t]), _mm512_extracti64x4_epi64(a0[t], 1));
                const __m256i sd0 = _mm256_add_epi32(_mm512_castsi512_si256(ad0[t]), _mm512_extracti64x4_epi64(ad0[t], 1));
                accf0[t] = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(s0), accf0[t]);
                accd0[t] = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(sd0), accd0[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float hf0 = hsum_ggml(accf0[t]), hd0 = hsum_ggml(accd0[t]);
            out[t][r] = fma_final ? std::fma(IQ1M_DELTA, hd0, hf0) : hf0 + mul_exact(IQ1M_DELTA, hd0);
        }
    }
}

template <int NT>
void iq1m_gu_n(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const block_q8_K* const* y,
               float* const* ff, int r0, int r1, float limit, bool fma_final) {
    float gbuf[NT][kGuTile], ubuf[NT][kGuTile];
    float* gp[NT];
    float* up_p[NT];
    for (int t = 0; t < NT; ++t) {
        gp[t] = gbuf[t];
        up_p[t] = ubuf[t];
    }
    for (int rb0 = r0; rb0 < r1; rb0 += kGuTile) {
        const int nr = std::min(kGuTile, r1 - rb0);
        const uint8_t* gptr = gate + (size_t) rb0 * rb;
        const uint8_t* uptr = up + (size_t) rb0 * rb;
        if constexpr (NT <= 3) {
            iq1m_fused_gu_tile<NT>(gptr, uptr, rb, nb, y, gp, up_p, nr, fma_final);
        } else {
            iq1m_rows_n<NT>(gptr, rb, nb, y, gp, nr, fma_final);
            iq1m_rows_n<NT>(uptr, rb, nb, y, up_p, nr, fma_final);
        }
        swiglu_epilogue<NT>(gbuf, ubuf, ff, rb0, nr, limit);
    }
}

template <int NT>
void iq1m_down_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1,
                 bool fma_final) {
    float* o[NT];
    for (int t = 0; t < NT; ++t) o[t] = out[t] + r0;
    iq1m_rows_n<NT>(w + (size_t) r0 * rb, rb, nb, y, o, r1 - r0, fma_final);
}

// ============================================================================
// IQ2_XXS, IQ2_XS & IQ2_S: Cascade Lake AVX-512 VNNI gather rows (no VBMI/BITALG)
// ============================================================================

template <int NT>
IQ1V_VNNI IQ1V_FI void iq2xxs_step(const uint8_t* qs, int p, __m512i zero, const __m512i* yvs, __m512i* acc) {
    const uint8_t* qp = qs + 16 * p;
    const uint32_t i0 = u32(qp);
    const uint32_t w0 = u32(qp + 4);
    const uint32_t i1 = u32(qp + 8);
    const uint32_t w1 = u32(qp + 12);
    const uint64_t i01 = (uint64_t) i0 | ((uint64_t) i1 << 32);
    const __m256i ix = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) i01));
    const __m512i g = _mm512_i32gather_epi64(ix, (const long long*) iq2xxs_grid, 8);
    uint64_t sb = (uint64_t) _pdep_u32(w0, 0x7F7F7F7Fu) | ((uint64_t) _pdep_u32(w1, 0x7F7F7F7Fu) << 32);
    uint64_t pr = sb ^ (sb >> 4);
    pr ^= (pr >> 2);
    pr ^= (pr >> 1);
    sb |= (pr & 0x0101010101010101ull) << 7;
    const __mmask64 m = _cvtu64_mask64(sb);
    const __m512i S = clx_sc2(w0 >> 28, w1 >> 28);
    for (int t = 0; t < NT; ++t) {
        const __m512i d = _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yvs[t], m, zero, yvs[t]));
        acc[t] = _mm512_dpwssd_epi32(acc[t], d, S);
    }
}

template <int NT>
IQ1V_VNNI IQ1V_NOINLINE void iq2xxs_fused_gu_tile(const uint8_t* gate, const uint8_t* up, size_t rb, int nb,
                                                  const block_q8_K* const* y, float* const* gout, float* const* uout, int nr) {
    const __m512i zero = _mm512_setzero_si512();
    for (int r = 0; r < nr; ++r) {
        const uint8_t* rg = gate + (size_t) r * rb;
        const uint8_t* ru = up + (size_t) r * rb;
        __m256 accfg[NT], accfu[NT];
        for (int t = 0; t < NT; ++t) accfg[t] = accfu[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bg = rg + (size_t) i * sizeof(block_iq2_xxs);
            const uint8_t* bu = ru + (size_t) i * sizeof(block_iq2_xxs);
            _mm_prefetch((const char*) bg + 512, _MM_HINT_T1);
            _mm_prefetch((const char*) bu + 512, _MM_HINT_T1);
            __m512i ag[NT], au[NT];
            for (int t = 0; t < NT; ++t) ag[t] = au[t] = _mm512_setzero_si512();
            for (int p = 0; p < 4; ++p) {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512(y[t][i].qs + 64 * p);
                iq2xxs_step<NT>(bg + 2, p, zero, yvs, ag);
                iq2xxs_step<NT>(bu + 2, p, zero, yvs, au);
            }
            const float dxg = h2f((uint16_t) (bg[0] | (bg[1] << 8)));
            const float dxu = h2f((uint16_t) (bu[0] | (bu[1] << 8)));
            for (int t = 0; t < NT; ++t) {
                accfg[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxg * y[t][i].d), _mm256_cvtepi32_ps(fold_clx(ag[t])), accfg[t]);
                accfu[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxu * y[t][i].d), _mm256_cvtepi32_ps(fold_clx(au[t])), accfu[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            gout[t][r] = 0.125f * hsum_ggml(accfg[t]);
            uout[t][r] = 0.125f * hsum_ggml(accfu[t]);
        }
    }
}

template <int NT>
IQ1V_VNNI IQ1V_NOINLINE void rows2xxsg(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    const __m512i zero = _mm512_setzero_si512();
    const int nr = r1 - r0;
    if (nr <= 0 || nb <= 0) return;
    int r = 0;
    if constexpr (NT == 1) {
        for (; r + 1 < nr; r += 2) {
            const uint8_t* row0 = w + (size_t) (r0 + r) * rb;
            const uint8_t* row1 = row0 + rb;
            __m256 accf0 = _mm256_setzero_ps(), accf1 = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq2_xxs);
                const uint8_t* b1 = row1 + (size_t) i * sizeof(block_iq2_xxs);
                _mm_prefetch((const char*) b0 + 512, _MM_HINT_T1);
                _mm_prefetch((const char*) b1 + 512, _MM_HINT_T1);
                __m512i a0[1] = {_mm512_setzero_si512()}, a1[1] = {_mm512_setzero_si512()};
                for (int p = 0; p < 4; ++p) {
                    const __m512i yv[1] = {_mm512_loadu_si512(y[0][i].qs + 64 * p)};
                    iq2xxs_step<1>(b0 + 2, p, zero, yv, a0);
                    iq2xxs_step<1>(b1 + 2, p, zero, yv, a1);
                }
                const float dx0 = h2f((uint16_t) (b0[0] | (b0[1] << 8)));
                const float dx1 = h2f((uint16_t) (b1[0] | (b1[1] << 8)));
                accf0 = _mm256_fmadd_ps(_mm256_set1_ps(dx0 * y[0][i].d), _mm256_cvtepi32_ps(fold_clx(a0[0])), accf0);
                accf1 = _mm256_fmadd_ps(_mm256_set1_ps(dx1 * y[0][i].d), _mm256_cvtepi32_ps(fold_clx(a1[0])), accf1);
            }
            out[0][r] = 0.125f * hsum_ggml(accf0);
            out[0][r + 1] = 0.125f * hsum_ggml(accf1);
        }
    }
    for (; r < nr; ++r) {
        const uint8_t* row0 = w + (size_t) (r0 + r) * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row0 + (size_t) i * sizeof(block_iq2_xxs);
            _mm_prefetch((const char*) blk + 512, _MM_HINT_T1);
            __m512i acc[NT];
            for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
            for (int p = 0; p < 4; ++p) {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512(y[t][i].qs + 64 * p);
                iq2xxs_step<NT>(blk + 2, p, zero, yvs, acc);
            }
            const float dx = h2f((uint16_t) (blk[0] | (blk[1] << 8)));
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold_clx(acc[t])), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r] = 0.125f * hsum_ggml(accf[t]);
    }
}

template <int NT>
IQ1V_VNNI IQ1V_FI void iq2s_step(const uint8_t* blk, int p, __m512i zero, __m256i sh2, __m256i k3,
                                 const __m512i* yvs, __m512i* acc) {
    uint16_t h16;
    std::memcpy(&h16, blk + 66 + 2 * p, 2);
    const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (blk + 2 + 8 * p)));
    const __m256i hi = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) h16), sh2), k3), 8);
    const __m512i g = _mm512_i32gather_epi64(_mm256_or_si256(lo, hi), (const long long*) iq2s_grid, 8);
    uint64_t sm;
    std::memcpy(&sm, blk + 34 + 8 * p, 8);
    const __mmask64 m = _cvtu64_mask64(sm);
    const __m256i s0 = _mm256_load_si256((const __m256i*) kSc2sLut.tbl[blk[74 + 2 * p]]);
    const __m256i s1 = _mm256_load_si256((const __m256i*) kSc2sLut.tbl[blk[74 + 2 * p + 1]]);
    const __m512i S = _mm512_inserti64x4(_mm512_castsi256_si512(s0), s1, 1);
    for (int t = 0; t < NT; ++t) {
        const __m512i d = _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yvs[t], m, zero, yvs[t]));
        acc[t] = _mm512_dpwssd_epi32(acc[t], d, S);
    }
}

template <int NT>
IQ1V_VNNI IQ1V_NOINLINE void iq2s_fused_gu_tile(const uint8_t* gate, const uint8_t* up, size_t rb, int nb,
                                                const block_q8_K* const* y, float* const* gout, float* const* uout, int nr) {
    const __m512i zero = _mm512_setzero_si512();
    const __m256i sh2 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i k3 = _mm256_set1_epi32(3);
    for (int r = 0; r < nr; ++r) {
        const uint8_t* rg = gate + (size_t) r * rb;
        const uint8_t* ru = up + (size_t) r * rb;
        __m256 accfg[NT], accfu[NT];
        for (int t = 0; t < NT; ++t) accfg[t] = accfu[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bg = rg + (size_t) i * sizeof(block_iq2_s);
            const uint8_t* bu = ru + (size_t) i * sizeof(block_iq2_s);
            _mm_prefetch((const char*) bg + 512, _MM_HINT_T1);
            _mm_prefetch((const char*) bu + 512, _MM_HINT_T1);
            __m512i ag[NT], au[NT];
            for (int t = 0; t < NT; ++t) ag[t] = au[t] = _mm512_setzero_si512();
            for (int p = 0; p < 4; ++p) {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512(y[t][i].qs + 64 * p);
                iq2s_step<NT>(bg, p, zero, sh2, k3, yvs, ag);
                iq2s_step<NT>(bu, p, zero, sh2, k3, yvs, au);
            }
            const float dxg = h2f((uint16_t) (bg[0] | (bg[1] << 8)));
            const float dxu = h2f((uint16_t) (bu[0] | (bu[1] << 8)));
            for (int t = 0; t < NT; ++t) {
                accfg[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxg * y[t][i].d), _mm256_cvtepi32_ps(fold_clx(ag[t])), accfg[t]);
                accfu[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxu * y[t][i].d), _mm256_cvtepi32_ps(fold_clx(au[t])), accfu[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            gout[t][r] = 0.125f * hsum_ggml(accfg[t]);
            uout[t][r] = 0.125f * hsum_ggml(accfu[t]);
        }
    }
}

template <int NT>
IQ1V_VNNI IQ1V_NOINLINE void rows2sg(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    const __m512i zero = _mm512_setzero_si512();
    const __m256i sh2 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i k3 = _mm256_set1_epi32(3);
    const int nr = r1 - r0;
    if (nr <= 0 || nb <= 0) return;
    int r = 0;
    if constexpr (NT <= 4) {
        for (; r + 1 < nr; r += 2) {
            const uint8_t* row0 = w + (size_t) (r0 + r) * rb;
            const uint8_t* row1 = row0 + rb;
            __m256 accf0[NT], accf1[NT];
            for (int t = 0; t < NT; ++t) accf0[t] = accf1[t] = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq2_s);
                const uint8_t* b1 = row1 + (size_t) i * sizeof(block_iq2_s);
                _mm_prefetch((const char*) b0 + 512, _MM_HINT_T1);
                _mm_prefetch((const char*) b1 + 512, _MM_HINT_T1);
                __m512i a0[NT], a1[NT];
                for (int t = 0; t < NT; ++t) a0[t] = a1[t] = _mm512_setzero_si512();
                for (int p = 0; p < 4; ++p) {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512(y[t][i].qs + 64 * p);
                    iq2s_step<NT>(b0, p, zero, sh2, k3, yvs, a0);
                    iq2s_step<NT>(b1, p, zero, sh2, k3, yvs, a1);
                }
                const float dx0 = h2f((uint16_t) (b0[0] | (b0[1] << 8)));
                const float dx1 = h2f((uint16_t) (b1[0] | (b1[1] << 8)));
                for (int t = 0; t < NT; ++t) {
                    accf0[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx0 * y[t][i].d), _mm256_cvtepi32_ps(fold_clx(a0[t])), accf0[t]);
                    accf1[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx1 * y[t][i].d), _mm256_cvtepi32_ps(fold_clx(a1[t])), accf1[t]);
                }
            }
            for (int t = 0; t < NT; ++t) {
                out[t][r] = 0.125f * hsum_ggml(accf0[t]);
                out[t][r + 1] = 0.125f * hsum_ggml(accf1[t]);
            }
        }
    }
    for (; r < nr; ++r) {
        const uint8_t* row0 = w + (size_t) (r0 + r) * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row0 + (size_t) i * sizeof(block_iq2_s);
            _mm_prefetch((const char*) blk + 512, _MM_HINT_T1);
            __m512i acc[NT];
            for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
            for (int p = 0; p < 4; ++p) {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512(y[t][i].qs + 64 * p);
                iq2s_step<NT>(blk, p, zero, sh2, k3, yvs, acc);
            }
            const float dx = h2f((uint16_t) (blk[0] | (blk[1] << 8)));
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold_clx(acc[t])), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r] = 0.125f * hsum_ggml(accf[t]);
    }
}

template <int NT>
IQ1V_VNNI IQ1V_FI void iq2xs_step(const uint8_t* blk, int p, __m512i zero, __m256i c_511, __m128i c_par, __m128i c_pack,
                                  const __m512i* yvs, __m512i* acc) {
    const __m128i q16 = _mm_loadu_si128((const __m128i*) (blk + 2 + 16 * p));
    const __m256i ix = _mm256_and_si256(_mm256_cvtepu16_epi32(q16), c_511);
    const __m512i g = _mm512_i32gather_epi64(ix, (const long long*) iq2xs_grid, 8);
    const __m128i s7 = _mm_srli_epi16(q16, 9);
    const __m128i par_in = _mm_xor_si128(s7, _mm_srli_epi16(q16, 13));
    const __m128i s8 = _mm_or_si128(s7, _mm_shuffle_epi8(c_par, par_in));
    const uint64_t sb = (uint64_t) _mm_cvtsi128_si64(_mm_shuffle_epi8(s8, c_pack));
    const __mmask64 m = _cvtu64_mask64(sb);
    const __m256i s0 = _mm256_load_si256((const __m256i*) kSc2sLut.tbl[blk[66 + 2 * p]]);
    const __m256i s1 = _mm256_load_si256((const __m256i*) kSc2sLut.tbl[blk[66 + 2 * p + 1]]);
    const __m512i S = _mm512_inserti64x4(_mm512_castsi256_si512(s0), s1, 1);
    for (int t = 0; t < NT; ++t) {
        const __m512i d = _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yvs[t], m, zero, yvs[t]));
        acc[t] = _mm512_dpwssd_epi32(acc[t], d, S);
    }
}

template <int NT, bool FMA>
IQ1V_VNNI IQ1V_NOINLINE void iq2xs_fused_gu_tile(const uint8_t* gate, const uint8_t* up, size_t rb, int nb,
                                                 const block_q8_K* const* y, float* const* gout, float* const* uout, int nr) {
    const __m512i zero = _mm512_setzero_si512();
    const __m256i c_511 = _mm256_set1_epi32(511);
    const __m128i c_par = _mm_setr_epi8(
        0x00, (char) 0x80, (char) 0x80, 0x00, (char) 0x80, 0x00, 0x00, (char) 0x80,
        (char) 0x80, 0x00, 0x00, (char) 0x80, 0x00, (char) 0x80, (char) 0x80, 0x00);
    const __m128i c_pack = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    for (int r = 0; r < nr; ++r) {
        const uint8_t* rg = gate + (size_t) r * rb;
        const uint8_t* ru = up + (size_t) r * rb;
        __m256 accfg[NT], accfu[NT];
        for (int t = 0; t < NT; ++t) accfg[t] = accfu[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bg = rg + (size_t) i * sizeof(block_iq2_xs);
            const uint8_t* bu = ru + (size_t) i * sizeof(block_iq2_xs);
            _mm_prefetch((const char*) bg + 512, _MM_HINT_T1);
            _mm_prefetch((const char*) bu + 512, _MM_HINT_T1);
            __m512i ag[NT], au[NT];
            for (int t = 0; t < NT; ++t) ag[t] = au[t] = _mm512_setzero_si512();
            for (int p = 0; p < 4; ++p) {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512(y[t][i].qs + 64 * p);
                iq2xs_step<NT>(bg, p, zero, c_511, c_par, c_pack, yvs, ag);
                iq2xs_step<NT>(bu, p, zero, c_511, c_par, c_pack, yvs, au);
            }
            const float dxg = h2f((uint16_t) (bg[0] | (bg[1] << 8)));
            const float dxu = h2f((uint16_t) (bu[0] | (bu[1] << 8)));
            for (int t = 0; t < NT; ++t) {
                const __m256 dg = _mm256_set1_ps(dxg * y[t][i].d);
                const __m256 du = _mm256_set1_ps(dxu * y[t][i].d);
                const __m256 fg = _mm256_cvtepi32_ps(fold_clx(ag[t]));
                const __m256 fu = _mm256_cvtepi32_ps(fold_clx(au[t]));
                if constexpr (FMA) {
                    accfg[t] = _mm256_fmadd_ps(dg, fg, accfg[t]);
                    accfu[t] = _mm256_fmadd_ps(du, fu, accfu[t]);
                } else {
                    __m256 pg = _mm256_mul_ps(dg, fg), pu = _mm256_mul_ps(du, fu);
#if defined(__GNUC__) || defined(__clang__)
                    asm("" : "+x"(pg), "+x"(pu));
#endif
                    accfg[t] = _mm256_add_ps(pg, accfg[t]);
                    accfu[t] = _mm256_add_ps(pu, accfu[t]);
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            gout[t][r] = 0.125f * hsum_ggml(accfg[t]);
            uout[t][r] = 0.125f * hsum_ggml(accfu[t]);
        }
    }
}

template <int NT, bool FMA>
IQ1V_VNNI IQ1V_NOINLINE void rows2xsg(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    const __m512i zero = _mm512_setzero_si512();
    const __m256i c_511 = _mm256_set1_epi32(511);
    const __m128i c_par = _mm_setr_epi8(
        0x00, (char) 0x80, (char) 0x80, 0x00, (char) 0x80, 0x00, 0x00, (char) 0x80,
        (char) 0x80, 0x00, 0x00, (char) 0x80, 0x00, (char) 0x80, (char) 0x80, 0x00);
    const __m128i c_pack = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const int nr = r1 - r0;
    if (nr <= 0 || nb <= 0) return;
    int r = 0;
    if constexpr (NT <= 4) {
        for (; r + 1 < nr; r += 2) {
            const uint8_t* row0 = w + (size_t) (r0 + r) * rb;
            const uint8_t* row1 = row0 + rb;
            __m256 accf0[NT], accf1[NT];
            for (int t = 0; t < NT; ++t) accf0[t] = accf1[t] = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq2_xs);
                const uint8_t* b1 = row1 + (size_t) i * sizeof(block_iq2_xs);
                _mm_prefetch((const char*) b0 + 512, _MM_HINT_T1);
                _mm_prefetch((const char*) b1 + 512, _MM_HINT_T1);
                __m512i a0[NT], a1[NT];
                for (int t = 0; t < NT; ++t) a0[t] = a1[t] = _mm512_setzero_si512();
                for (int p = 0; p < 4; ++p) {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512(y[t][i].qs + 64 * p);
                    iq2xs_step<NT>(b0, p, zero, c_511, c_par, c_pack, yvs, a0);
                    iq2xs_step<NT>(b1, p, zero, c_511, c_par, c_pack, yvs, a1);
                }
                const float dx0 = h2f((uint16_t) (b0[0] | (b0[1] << 8)));
                const float dx1 = h2f((uint16_t) (b1[0] | (b1[1] << 8)));
                for (int t = 0; t < NT; ++t) {
                    const __m256 d0 = _mm256_set1_ps(dx0 * y[t][i].d);
                    const __m256 d1 = _mm256_set1_ps(dx1 * y[t][i].d);
                    const __m256 f0 = _mm256_cvtepi32_ps(fold_clx(a0[t]));
                    const __m256 f1 = _mm256_cvtepi32_ps(fold_clx(a1[t]));
                    if constexpr (FMA) {
                        accf0[t] = _mm256_fmadd_ps(d0, f0, accf0[t]);
                        accf1[t] = _mm256_fmadd_ps(d1, f1, accf1[t]);
                    } else {
                        __m256 p0 = _mm256_mul_ps(d0, f0), p1 = _mm256_mul_ps(d1, f1);
#if defined(__GNUC__) || defined(__clang__)
                        asm("" : "+x"(p0), "+x"(p1));
#endif
                        accf0[t] = _mm256_add_ps(p0, accf0[t]);
                        accf1[t] = _mm256_add_ps(p1, accf1[t]);
                    }
                }
            }
            for (int t = 0; t < NT; ++t) {
                out[t][r] = 0.125f * hsum_ggml(accf0[t]);
                out[t][r + 1] = 0.125f * hsum_ggml(accf1[t]);
            }
        }
    }
    for (; r < nr; ++r) {
        const uint8_t* row0 = w + (size_t) (r0 + r) * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row0 + (size_t) i * sizeof(block_iq2_xs);
            _mm_prefetch((const char*) blk + 512, _MM_HINT_T1);
            __m512i acc[NT];
            for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
            for (int p = 0; p < 4; ++p) {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512(y[t][i].qs + 64 * p);
                iq2xs_step<NT>(blk, p, zero, c_511, c_par, c_pack, yvs, acc);
            }
            const float dx = h2f((uint16_t) (blk[0] | (blk[1] << 8)));
            for (int t = 0; t < NT; ++t) {
                const __m256 d0 = _mm256_set1_ps(dx * y[t][i].d);
                const __m256 f0 = _mm256_cvtepi32_ps(fold_clx(acc[t]));
                if constexpr (FMA) {
                    accf[t] = _mm256_fmadd_ps(d0, f0, accf[t]);
                } else {
                    __m256 p0 = _mm256_mul_ps(d0, f0);
#if defined(__GNUC__) || defined(__clang__)
                    asm("" : "+x"(p0));
#endif
                    accf[t] = _mm256_add_ps(p0, accf[t]);
                }
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = 0.125f * hsum_ggml(accf[t]);
    }
}

template <int NT>
void iq2xxs_gu_n(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const block_q8_K* const* y,
                 float* const* ff, int r0, int r1, float limit) {
    float gbuf[NT][kGuTile], ubuf[NT][kGuTile];
    float* gp[NT];
    float* up_p[NT];
    for (int t = 0; t < NT; ++t) { gp[t] = gbuf[t]; up_p[t] = ubuf[t]; }
    for (int rb0 = r0; rb0 < r1; rb0 += kGuTile) {
        const int nr = std::min(kGuTile, r1 - rb0);
        if constexpr (NT <= 2) {
            iq2xxs_fused_gu_tile<NT>(gate + (size_t) rb0 * rb, up + (size_t) rb0 * rb, rb, nb, y, gp, up_p, nr);
        } else {
            rows2xxsg<NT>(gate, rb, nb, y, gp, rb0, rb0 + nr);
            rows2xxsg<NT>(up, rb, nb, y, up_p, rb0, rb0 + nr);
        }
        swiglu_epilogue<NT>(gbuf, ubuf, ff, rb0, nr, limit);
    }
}

template <int NT>
void iq2xxs_down_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    float* o[NT];
    for (int t = 0; t < NT; ++t) o[t] = out[t] + r0;
    rows2xxsg<NT>(w, rb, nb, y, o, r0, r1);
}

template <int NT>
void iq2s_gu_n(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const block_q8_K* const* y,
               float* const* ff, int r0, int r1, float limit) {
    float gbuf[NT][kGuTile], ubuf[NT][kGuTile];
    float* gp[NT];
    float* up_p[NT];
    for (int t = 0; t < NT; ++t) { gp[t] = gbuf[t]; up_p[t] = ubuf[t]; }
    for (int rb0 = r0; rb0 < r1; rb0 += kGuTile) {
        const int nr = std::min(kGuTile, r1 - rb0);
        if constexpr (NT <= 4) {
            iq2s_fused_gu_tile<NT>(gate + (size_t) rb0 * rb, up + (size_t) rb0 * rb, rb, nb, y, gp, up_p, nr);
        } else {
            rows2sg<NT>(gate, rb, nb, y, gp, rb0, rb0 + nr);
            rows2sg<NT>(up, rb, nb, y, up_p, rb0, rb0 + nr);
        }
        swiglu_epilogue<NT>(gbuf, ubuf, ff, rb0, nr, limit);
    }
}

template <int NT>
void iq2s_down_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    float* o[NT];
    for (int t = 0; t < NT; ++t) o[t] = out[t] + r0;
    rows2sg<NT>(w, rb, nb, y, o, r0, r1);
}

template <int NT>
void iq2xs_gu_n(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const block_q8_K* const* y,
                float* const* ff, int r0, int r1, float limit, bool use_fma) {
    float gbuf[NT][kGuTile], ubuf[NT][kGuTile];
    float* gp[NT];
    float* up_p[NT];
    for (int t = 0; t < NT; ++t) { gp[t] = gbuf[t]; up_p[t] = ubuf[t]; }
    for (int rb0 = r0; rb0 < r1; rb0 += kGuTile) {
        const int nr = std::min(kGuTile, r1 - rb0);
        if constexpr (NT <= 4) {
            if (use_fma) iq2xs_fused_gu_tile<NT, true>(gate + (size_t) rb0 * rb, up + (size_t) rb0 * rb, rb, nb, y, gp, up_p, nr);
            else         iq2xs_fused_gu_tile<NT, false>(gate + (size_t) rb0 * rb, up + (size_t) rb0 * rb, rb, nb, y, gp, up_p, nr);
        } else {
            if (use_fma) {
                rows2xsg<NT, true>(gate, rb, nb, y, gp, rb0, rb0 + nr);
                rows2xsg<NT, true>(up, rb, nb, y, up_p, rb0, rb0 + nr);
            } else {
                rows2xsg<NT, false>(gate, rb, nb, y, gp, rb0, rb0 + nr);
                rows2xsg<NT, false>(up, rb, nb, y, up_p, rb0, rb0 + nr);
            }
        }
        swiglu_epilogue<NT>(gbuf, ubuf, ff, rb0, nr, limit);
    }
}

template <int NT>
void iq2xs_down_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1,
                  bool use_fma) {
    float* o[NT];
    for (int t = 0; t < NT; ++t) o[t] = out[t] + r0;
    if (use_fma) rows2xsg<NT, true>(w, rb, nb, y, o, r0, r1);
    else         rows2xsg<NT, false>(w, rb, nb, y, o, r0, r1);
}

}  // namespace

inline void iq1s_gate_up(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                         float* const* ff, int r0, int r1, float limit, int fma_mode) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq1s_gu_n<6>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
            case 5: iq1s_gu_n<5>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
            case 4: iq1s_gu_n<4>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
            case 3: iq1s_gu_n<3>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
            case 2: iq1s_gu_n<2>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
            default: iq1s_gu_n<1>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
        }
        t0 += c;
    }
}

inline void iq1s_down(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1,
                      int fma_mode) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq1s_down_n<6>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
            case 5: iq1s_down_n<5>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
            case 4: iq1s_down_n<4>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
            case 3: iq1s_down_n<3>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
            case 2: iq1s_down_n<2>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
            default: iq1s_down_n<1>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
        }
        t0 += c;
    }
}

inline void iq1m_gate_up(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                         float* const* ff, int r0, int r1, float limit, bool fma_final) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq1m_gu_n<6>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
            case 5: iq1m_gu_n<5>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
            case 4: iq1m_gu_n<4>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
            case 3: iq1m_gu_n<3>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
            case 2: iq1m_gu_n<2>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
            default: iq1m_gu_n<1>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
        }
        t0 += c;
    }
}

inline void iq1m_down(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1,
                      bool fma_final) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq1m_down_n<6>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
            case 5: iq1m_down_n<5>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
            case 4: iq1m_down_n<4>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
            case 3: iq1m_down_n<3>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
            case 2: iq1m_down_n<2>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
            default: iq1m_down_n<1>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
        }
        t0 += c;
    }
}

inline void iq2xxs_gate_up(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                           float* const* ff, int r0, int r1, float limit) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = std::min(8, nt - t0);
        switch (c) {
            case 8: iq2xxs_gu_n<8>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            case 7: iq2xxs_gu_n<7>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            case 6: iq2xxs_gu_n<6>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            case 5: iq2xxs_gu_n<5>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            case 4: iq2xxs_gu_n<4>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            case 3: iq2xxs_gu_n<3>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            case 2: iq2xxs_gu_n<2>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            default: iq2xxs_gu_n<1>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
        }
        t0 += c;
    }
}

inline void iq2xxs_down(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = std::min(8, nt - t0);
        switch (c) {
            case 8: iq2xxs_down_n<8>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            case 7: iq2xxs_down_n<7>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            case 6: iq2xxs_down_n<6>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            case 5: iq2xxs_down_n<5>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            case 4: iq2xxs_down_n<4>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            case 3: iq2xxs_down_n<3>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            case 2: iq2xxs_down_n<2>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            default: iq2xxs_down_n<1>(w, rb, nb, y + t0, out + t0, r0, r1); break;
        }
        t0 += c;
    }
}

inline void iq2s_gate_up(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                         float* const* ff, int r0, int r1, float limit) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = std::min(8, nt - t0);
        switch (c) {
            case 8: iq2s_gu_n<8>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            case 7: iq2s_gu_n<7>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            case 6: iq2s_gu_n<6>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            case 5: iq2s_gu_n<5>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            case 4: iq2s_gu_n<4>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            case 3: iq2s_gu_n<3>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            case 2: iq2s_gu_n<2>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            default: iq2s_gu_n<1>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
        }
        t0 += c;
    }
}

inline void iq2s_down(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = std::min(8, nt - t0);
        switch (c) {
            case 8: iq2s_down_n<8>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            case 7: iq2s_down_n<7>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            case 6: iq2s_down_n<6>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            case 5: iq2s_down_n<5>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            case 4: iq2s_down_n<4>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            case 3: iq2s_down_n<3>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            case 2: iq2s_down_n<2>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            default: iq2s_down_n<1>(w, rb, nb, y + t0, out + t0, r0, r1); break;
        }
        t0 += c;
    }
}

inline void iq2xs_gate_up(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                          float* const* ff, int r0, int r1, float limit, bool use_fma) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = std::min(8, nt - t0);
        switch (c) {
            case 8: iq2xs_gu_n<8>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, use_fma); break;
            case 7: iq2xs_gu_n<7>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, use_fma); break;
            case 6: iq2xs_gu_n<6>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, use_fma); break;
            case 5: iq2xs_gu_n<5>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, use_fma); break;
            case 4: iq2xs_gu_n<4>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, use_fma); break;
            case 3: iq2xs_gu_n<3>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, use_fma); break;
            case 2: iq2xs_gu_n<2>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, use_fma); break;
            default: iq2xs_gu_n<1>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, use_fma); break;
        }
        t0 += c;
    }
}

inline void iq2xs_down(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1,
                       bool use_fma) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = std::min(8, nt - t0);
        switch (c) {
            case 8: iq2xs_down_n<8>(w, rb, nb, y + t0, out + t0, r0, r1, use_fma); break;
            case 7: iq2xs_down_n<7>(w, rb, nb, y + t0, out + t0, r0, r1, use_fma); break;
            case 6: iq2xs_down_n<6>(w, rb, nb, y + t0, out + t0, r0, r1, use_fma); break;
            case 5: iq2xs_down_n<5>(w, rb, nb, y + t0, out + t0, r0, r1, use_fma); break;
            case 4: iq2xs_down_n<4>(w, rb, nb, y + t0, out + t0, r0, r1, use_fma); break;
            case 3: iq2xs_down_n<3>(w, rb, nb, y + t0, out + t0, r0, r1, use_fma); break;
            case 2: iq2xs_down_n<2>(w, rb, nb, y + t0, out + t0, r0, r1, use_fma); break;
            default: iq2xs_down_n<1>(w, rb, nb, y + t0, out + t0, r0, r1, use_fma); break;
        }
        t0 += c;
    }
}

}  // namespace strata::ds4::gguf::iq_vnni

#undef IQ1V_VNNI
#undef IQ1V_NOINLINE
#undef IQ1V_FI
#undef IQ1V_TARGET
#else
#define STRATA_DS4_IQ_VNNI_BUILT 0
#endif
