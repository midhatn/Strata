// Copyright (c) 2026 Strata contributors (MIT).
// Wave S22-A pure-CPU unit test for IQ1_M (56 B) and IQ2_S (82 B) 0-VRAM BSOA repack,
// bijective round-trip, 0-ULP FP16 dequant parity, and exact DP4A dot-product parity (zero GPU required).
#include "ds4_bsoa_s22.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace strata::ds4::gguf::bsoa_s22;

static int g_fails = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            ++g_fails;                                                                    \
        }                                                                                 \
    } while (0)

// IEEE-754 binary16 <-> binary32 (exact round-to-nearest-even matching CUDA __half2float / __float2half_rn).
static float fp16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            uint32_t mm = m;
            uint32_t ee = 127u - 14u;
            while ((mm & 0x400u) == 0u) {
                mm <<= 1;
                --ee;
            }
            mm &= 0x3FFu;
            bits = s | (ee << 23) | (mm << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static uint16_t f32_to_fp16_rn(float f) {
    uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(x));
    const uint16_t s = (uint16_t) ((x >> 16) & 0x8000u);
    const uint32_t ax = x & 0x7FFFFFFFu;
    if (ax >= 0x7F800000u) {
        if (ax > 0x7F800000u) return (uint16_t) (s | 0x7E00u | ((ax >> 13) & 0x01FFu) | 1u);
        return (uint16_t) (s | 0x7C00u);
    }
    if (ax >= 0x47800000u) return (uint16_t) (s | 0x7C00u);
    if (ax < 0x38800000u) {
        if (ax < 0x33000000u) return s;
        const uint32_t e = ax >> 23;
        const uint32_t shift = 126u - e;
        const uint32_t sig = (ax & 0x007FFFFFu) | 0x00800000u;
        const uint32_t lsb = (sig >> shift) & 1u;
        const uint32_t round_bias = (1u << (shift - 1u)) - 1u + lsb;
        return (uint16_t) (s | (uint16_t) ((sig + round_bias) >> shift));
    }
    const uint32_t mant = ax & 0x007FFFFFu;
    const uint32_t exp = (ax >> 23) - 112u;
    const uint32_t lsb = (mant >> 13) & 1u;
    const uint32_t rounded = ((exp << 10) | (mant >> 13)) + (((mant & 0x1FFFu) + 0x0FFFu + lsb) >> 13);
    if (rounded >= 0x7C00u) return (uint16_t) (s | 0x7C00u);
    return (uint16_t) (s | (uint16_t) rounded);
}

static uint32_t rd_u32(const uint8_t* p) {
    uint32_t v = 0u;
    std::memcpy(&v, p, 4);
    return v;
}
static uint16_t rd_u16(const uint8_t* p) {
    uint16_t v = 0u;
    std::memcpy(&v, p, 2);
    return v;
}

static uint32_t iq1s_grid_to_gpu_word(uint64_t g64) {
    uint32_t out = 0u;
    for (int j = 0; j < 4; ++j) {
        const uint32_t lo = (uint32_t) ((int) (int8_t) ((g64 >> (8 * j)) & 0xFFu) + 1);
        const uint32_t hi = (uint32_t) ((int) (int8_t) ((g64 >> (8 * (j + 4))) & 0xFFu) + 1);
        out |= (lo << (8 * j)) | (hi << (8 * j + 4));
    }
    return out;
}

static uint32_t xorshift32(uint32_t& st) {
    st ^= st << 13;
    st ^= st >> 17;
    st ^= st << 5;
    return st;
}

// Mirror exact GPU g_iq1s_u16 + iq1_u16_to_u4 0x5800 path in FP16 bits.
static uint16_t build_iq1s_u16_entry(uint32_t g) {
    const uint32_t c0 = (g >> 0) & 0xFu, c1 = (g >> 8) & 0xFu, c2 = (g >> 16) & 0xFu, c3 = (g >> 24) & 0xFu;
    const uint32_t c4 = (g >> 4) & 0xFu, c5 = (g >> 12) & 0xFu, c6 = (g >> 20) & 0xFu, c7 = (g >> 28) & 0xFu;
    const uint32_t lo = (c0 & 3u) | ((c2 & 3u) << 2) | ((c4 & 3u) << 4) | ((c6 & 3u) << 6);
    const uint32_t hi = (c1 & 3u) | ((c3 & 3u) << 2) | ((c5 & 3u) << 4) | ((c7 & 3u) << 6);
    return (uint16_t) (lo | (hi << 8));
}

static void iq1_u16_to_f16x8(uint16_t g16, bool neg, uint16_t dh16, uint16_t out[8]) {
    const uint32_t q = ((uint32_t) (g16 & 0xFFu)) | (((uint32_t) (g16 >> 8)) << 16);
    const uint16_t del16 = neg ? 0xD809u : 0xD807u;
    const float del_f = fp16_to_f32(del16);
    const float dh_f = fp16_to_f32(dh16);
    const uint32_t u[4] = {
        ((q << 3) & 0x00180018u) | 0x58005800u,
        ((q << 1) & 0x00180018u) | 0x58005800u,
        ((q >> 1) & 0x00180018u) | 0x58005800u,
        ((q >> 3) & 0x00180018u) | 0x58005800u,
    };
    for (int i = 0; i < 4; ++i) {
        const uint16_t u_lo = (uint16_t) (u[i] & 0xFFFFu);
        const uint16_t u_hi = (uint16_t) (u[i] >> 16);
        const uint16_t a_lo = f32_to_fp16_rn(fp16_to_f32(u_lo) + del_f);
        const uint16_t a_hi = f32_to_fp16_rn(fp16_to_f32(u_hi) + del_f);
        out[2 * i + 0] = f32_to_fp16_rn(fp16_to_f32(a_lo) * dh_f);
        out[2 * i + 1] = f32_to_fp16_rn(fp16_to_f32(a_hi) * dh_f);
    }
}

// Mirror exact GPU bsoa_unpack_iq2_0x6400 + bsoa_apply_iq2_s8_scale in FP16 bits.
static void iq2s_0x6400_to_f16x8(uint64_t g64, uint32_t s8, uint16_t dh16, uint16_t out[8]) {
    const float dh_f = fp16_to_f32(dh16);
    for (int j = 0; j < 8; ++j) {
        const uint32_t byte_v = (uint32_t) ((g64 >> (8 * j)) & 0xFFu);
        const uint16_t u16 = (uint16_t) (0x6400u | byte_v);
        const uint16_t g16 = f32_to_fp16_rn(fp16_to_f32(u16) - fp16_to_f32(0x6400u));
        const uint16_t signed_g16 = (uint16_t) (g16 ^ (((s8 >> j) & 1u) ? 0x8000u : 0x0000u));
        out[j] = f32_to_fp16_rn(fp16_to_f32(signed_g16) * dh_f);
    }
}

static uint32_t iq1_codes_cpu(uint32_t n, bool neg) {
    const uint32_t bias = neg ? 0x09090909u : 0x07070707u;
    return (((n * 8u) | 0x80808080u) - bias) ^ 0x80808080u;
}

static uint32_t sgn4_cpu(uint32_t g, uint32_t b) {
    const uint32_t lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return (g ^ (lo * 255u)) + lo;
}

static int dp4a_s32(uint32_t a, uint32_t b, int c) {
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = (int8_t) ((a >> (8 * i)) & 0xFFu);
        const int8_t sb = (int8_t) ((b >> (8 * i)) & 0xFFu);
        c += (int) sa * (int) sb;
    }
    return c;
}

static int dp4a_u32_s32(uint32_t a, uint32_t b, int c) {
    for (int i = 0; i < 4; ++i) {
        const uint8_t ua = (uint8_t) ((a >> (8 * i)) & 0xFFu);
        const int8_t  sb = (int8_t)  ((b >> (8 * i)) & 0xFFu);
        c += (int) ua * (int) sb;
    }
    return c;
}

static void test_policy_and_alignment() {
    CHECK(iq2s_iq1m_env_enabled("") == true, "empty env defaults ON");
    CHECK(iq2s_iq1m_env_enabled("1") == true, "env=1 ON");
    CHECK(iq2s_iq1m_env_enabled("0") == false, "env=0 OFF");

    CHECK(iq_type_eligible(kIqTypeIQ1S, false) == true, "IQ1_S stays eligible when ext OFF");
    CHECK(iq_type_eligible(kIqTypeIQ2XXS, false) == true, "IQ2_XXS stays eligible when ext OFF");
    CHECK(iq_type_eligible(kIqTypeIQ1M, false) == false, "IQ1_M disabled when ext OFF");
    CHECK(iq_type_eligible(kIqTypeIQ2S, false) == false, "IQ2_S disabled when ext OFF");
    CHECK(iq_type_eligible(kIqTypeIQ1M, true) == true, "IQ1_M enabled when ext ON");
    CHECK(iq_type_eligible(kIqTypeIQ2S, true) == true, "IQ2_S enabled when ext ON");

    // Real model shapes (TP=1 and TP=2: D=5120, FF=2560/1280)
    CHECK(iq_role_eligible(kIqTypeIQ1M, 5120, 1280, 0, true), "IQ1_M TP=2 down eligible");
    CHECK(iq_role_eligible(kIqTypeIQ2S, 5120, 1280, 256, true), "IQ2_S TP=2 down eligible");
    CHECK(iq_role_eligible(kIqTypeIQ1M, 1280, 5120, 512, true), "IQ1_M TP=2 gu eligible");
    CHECK(iq_role_eligible(kIqTypeIQ2S, 5120, 2560, 0, true), "IQ2_S TP=1 down eligible");
    CHECK(!iq_role_eligible(kIqTypeIQ2S, 5120, 1280, 8, true), "unaligned offset rejected");
    CHECK(!iq_role_eligible(kIqTypeIQ1M, 96, 1280, 0, true), "N%64!=0 rejected");
    CHECK(!iq_role_eligible(kIqTypeIQ2S, 128, 128, 0, true), "K%256!=0 rejected");

    // Verify 0-VRAM total size and strict 16B/8B/2B stream alignments
    const size_t N = 5120u, nb = 5u, total = N * nb;
    CHECK(sizeof(block_iq1_m) == kIq1mBlockBytes, "block_iq1_m == 56");
    CHECK(sizeof(block_iq2_s) == kIq2sBlockBytes, "block_iq2_s == 82");
    CHECK((total * 32u) % 16u == 0u && (total * 48u) % 16u == 0u && (total * 56u) % 16u == 0u,
          "IQ1_M stream bases 16B aligned");
    CHECK((total * 64u) % 16u == 0u && (total * 80u) % 16u == 0u && (total * 82u) % 16u == 0u,
          "IQ2_S stream bases 16B aligned");
    CHECK(iq1m_sc_off(total, nb - 1u, N, N - 1u) + 8u == total * kIq1mBlockBytes, "IQ1_M 0-VRAM exact bound");
    CHECK(iq2s_d_off(total, nb - 1u, N, N - 1u) + 2u == total * kIq2sBlockBytes, "IQ2_S 0-VRAM exact bound");
}

static void test_iq2s_grid_and_fp16_scale_invariants() {
    // 1. Exhaustively verify all 1,024 iq2s_grid entries have nonzero bytes <= 62 (zero-carry sgn4 invariant)
    for (int i = 0; i < 1024; ++i) {
        const uint64_t g64 = iq2s_grid[i];
        for (int j = 0; j < 8; ++j) {
            const uint8_t b = (uint8_t) ((g64 >> (8 * j)) & 0xFFu);
            CHECK(b >= 1u && b <= 62u, "iq2s_grid byte in [1, 62]");
        }
        // Verify sgn4 matches exact per-byte negation for representative sign masks
        const uint32_t g_lo = (uint32_t) (g64 & 0xFFFFFFFFull);
        const uint32_t g_hi = (uint32_t) (g64 >> 32);
        for (uint32_t m = 0; m < 16u; ++m) {
            const uint32_t s_lo = sgn4_cpu(g_lo, m);
            const uint32_t s_hi = sgn4_cpu(g_hi, m);
            for (int k = 0; k < 4; ++k) {
                const int8_t exp_lo = ((m >> k) & 1u) ? (int8_t) -(int) ((g_lo >> (8 * k)) & 0xFFu)
                                                      : (int8_t) ((g_lo >> (8 * k)) & 0xFFu);
                const int8_t exp_hi = ((m >> k) & 1u) ? (int8_t) -(int) ((g_hi >> (8 * k)) & 0xFFu)
                                                      : (int8_t) ((g_hi >> (8 * k)) & 0xFFu);
                CHECK((int8_t) ((s_lo >> (8 * k)) & 0xFFu) == exp_lo, "iq2s sgn4 lo exact");
                CHECK((int8_t) ((s_hi >> (8 * k)) & 0xFFu) == exp_hi, "iq2s sgn4 hi exact");
            }
        }
    }

    // 2. Exhaustively prove (d_f * 0.25f) * sc == d_f * (0.25f * sc) bit-exact for ALL 63,488 finite FP16 values!
    for (uint32_t h = 0; h < 65536u; ++h) {
        if (((h >> 10) & 0x1Fu) == 31u) continue;  // skip Inf/NaN
        const float d_f = fp16_to_f32((uint16_t) h);
        const float d_sc = d_f * 0.25f;
        for (uint32_t sc_u = 0; sc_u < 16u; ++sc_u) {
            const uint32_t magic = 0x4b000000u | sc_u;
            float mf = 0.0f;
            std::memcpy(&mf, &magic, 4);
            const float sc = mf - 8388607.5f;
            const uint16_t a = f32_to_fp16_rn(d_sc * sc);
            const uint16_t b = f32_to_fp16_rn(d_f * (0.25f * sc));
            CHECK(a == b, "IQ2_S hoisted d_sc*sc bit-exact to d*(0.25f*sc) across all finite FP16");
        }
    }
}

static void test_iq1m_bsoa_full_parity() {
    constexpr int N = 128;
    constexpr int K = 1280;  // nb = 5 (matches TP=2 down_exps!)
    constexpr int nb = K / 256;
    const size_t total = (size_t) N * (size_t) nb;
    std::vector<uint8_t> aos(total * kIq1mBlockBytes);
    uint32_t rng = 0x22A11C0Du;
    for (size_t i = 0; i < aos.size(); ++i) aos[i] = (uint8_t) (xorshift32(rng) & 0xFFu);
    // Avoid NaN/Inf in packed FP16 d top nibbles (keep exponent bits [14:10] < 31 by clearing bit 14 of d16 -> sw3 bit 14)
    for (size_t blk = 0; blk < total; ++blk) {
        uint8_t* p = aos.data() + blk * kIq1mBlockBytes;
        p[55] &= 0xBFu;  // clear bit 6 of byte 55 == bit 14 of d16 -> always finite FP16!
    }

    // 1. Out-of-place & in-place repack + lossless round-trip
    std::vector<uint8_t> soa(aos.size(), 0xA5u);
    CHECK(repack_iq1m_bsoa_host(aos.data(), soa.data(), N, K), "IQ1_M out-of-place repack");
    std::vector<uint8_t> inplace = aos;
    CHECK(repack_iq1m_bsoa_host(inplace.data(), inplace.data(), N, K), "IQ1_M in-place repack");
    CHECK(soa == inplace, "IQ1_M out-of-place == in-place");
    std::vector<uint8_t> roundtrip(aos.size(), 0u);
    CHECK(unpack_iq1m_bsoa_to_aos_host(soa.data(), roundtrip.data(), N, K), "IQ1_M round-trip unpack");
    CHECK(roundtrip == aos, "IQ1_M AoS -> BSOA -> AoS bit-exact");

    // 2. Host vs device repack byte-for-byte identity
    std::vector<uint8_t> dev_sim(aos.size(), 0u);
    for (size_t idx = 0; idx < total; ++idx) {
        const size_t ibs = idx / (size_t) N;
        const size_t nr = idx - ibs * (size_t) N;
        const uint8_t* p = aos.data() + (nr * (size_t) nb + ibs) * 56u;
        std::memcpy(dev_sim.data() + iq1m_qs_off(ibs, 0, N, nr), p, 16);
        std::memcpy(dev_sim.data() + iq1m_qs_off(ibs, 1, N, nr), p + 16, 16);
        std::memcpy(dev_sim.data() + iq1m_qh_off(total, ibs, N, nr), p + 32, 16);
        std::memcpy(dev_sim.data() + iq1m_sc_off(total, ibs, N, nr), p + 48, 8);
    }
    CHECK(dev_sim == soa, "IQ1_M device repack layout == host repack layout");

    // 3. Build iq1s_grid_gpu_cpu + g_iq1s_u16 lookup tables and verify 0-ULP FP16 dequant + exact DP4A dot parity
    uint32_t iq1s_gpu[2048];
    uint16_t iq1_u16_tab[2048];
    for (int i = 0; i < 2048; ++i) {
        iq1s_gpu[i] = iq1s_grid_to_gpu_word(iq1s_grid[i]);
        iq1_u16_tab[i] = build_iq1s_u16_entry(iq1s_gpu[i]);
    }
    CHECK(iq1s_gpu[25] == 0x00000110u && iq1s_gpu[26] == 0x00000111u, "iq1s_grid -> iq1s_grid_gpu packing exact");

    // Random Q8 activation vector of length K
    std::vector<int8_t> xq(K);
    std::vector<float> xd(K / 32);
    for (int i = 0; i < K; ++i) xq[i] = (int8_t) ((int) (xorshift32(rng) % 255u) - 127);
    for (int i = 0; i < K / 32; ++i) xd[i] = 0.01f * (float) ((int) (xorshift32(rng) % 200u) - 100);

    for (int nr = 0; nr < N; nr += 7) {
        float aos_dot = 0.0f, bsoa_dot = 0.0f;
        for (int ibs = 0; ibs < nb; ++ibs) {
            const uint8_t* b = aos.data() + ((size_t) nr * (size_t) nb + (size_t) ibs) * 56u;
            // BSOA loads (exact mirror of iq_bsoa_regdirect_kernel / flute_bsoa_dp4a_kernel)
            const uint8_t* p_qs0 = soa.data() + iq1m_qs_off((size_t) ibs, 0u, (size_t) N, (size_t) nr);
            const uint8_t* p_qs1 = soa.data() + iq1m_qs_off((size_t) ibs, 1u, (size_t) N, (size_t) nr);
            const uint8_t* p_qh  = soa.data() + iq1m_qh_off(total, (size_t) ibs, (size_t) N, (size_t) nr);
            const uint8_t* p_sc  = soa.data() + iq1m_sc_off(total, (size_t) ibs, (size_t) N, (size_t) nr);
            const uint32_t sw_x = rd_u32(p_sc), sw_y = rd_u32(p_sc + 4);
            const uint16_t d16_bsoa = (uint16_t) (((sw_x >> 12) & 0x000fu) | ((sw_x >> 24) & 0x00f0u) |
                                                  ((sw_y >> 4)  & 0x0f00u) | ((sw_y >> 16) & 0xf000u));
            const float d_f_bsoa = fp16_to_f32(d16_bsoa);

            // AoS d16
            const uint32_t w0 = rd_u32(b + 48), w1 = rd_u32(b + 52);
            const uint16_t d16_aos = (uint16_t) (((w0 >> 12) & 0x000fu) | ((w0 >> 24) & 0x00f0u) |
                                                 ((w1 >> 4)  & 0x0f00u) | ((w1 >> 16) & 0xf000u));
            CHECK(d16_bsoa == d16_aos, "IQ1_M d16 exact match");

            // Precompute 8-element activation sums sxs[32] (exact mirror of flute_bsoa_dp4a_kernel<kIQ1_M>)
            int sxs[32];
            for (int lane = 0; lane < 32; ++lane) {
                const uint32_t qvx = rd_u32(reinterpret_cast<const uint8_t*>(xq.data() + ibs * 256 + lane * 8));
                const uint32_t qvy = rd_u32(reinterpret_cast<const uint8_t*>(xq.data() + ibs * 256 + lane * 8 + 4));
                sxs[lane] = dp4a_s32(0x01010101u, qvx, dp4a_s32(0x01010101u, qvy, 0));
            }

            float sb_aos = 0.0f, sb_bsoa = 0.0f;
            for (int ch = 0; ch < 4; ++ch) {
                const uint32_t qh_pair = rd_u32(p_qh + ch * 4);
                const uint8_t* qs_half = (ch < 2) ? p_qs0 : p_qs1;
                const uint32_t sc_w = (ch < 2) ? sw_x : sw_y;
                const uint32_t sc_ch = (ch & 1) ? (sc_w >> 16) : sc_w;
                for (int sub = 0; sub < 2; ++sub) {
                    const int ib = ch * 2 + sub;
                    const uint32_t qh = (sub == 0) ? (qh_pair & 0xFFFFu) : (qh_pair >> 16);
                    const uint32_t qs_w = rd_u32(qs_half + ((ch & 1) * 2 + sub) * 4);
                    const uint32_t sc_sub = sc_ch >> (6 * sub);
                    const uint16_t dh2_lo = f32_to_fp16_rn(d_f_bsoa * (float) (2 * (int) (sc_sub & 7u) + 1));
                    const uint16_t dh2_hi = f32_to_fp16_rn(d_f_bsoa * (float) (2 * (int) ((sc_sub >> 3) & 7u) + 1));

                    // FP16 weight 0-ULP parity vs AoS dq_sub_h2<kIQ1_M>
                    for (int il = 0; il < 4; ++il) {
                        const uint32_t idx_bsoa = ((qs_w >> (8 * il)) & 0xFFu) | (((qh >> (4 * il)) & 7u) << 8);
                        const bool neg_bsoa = ((qh >> (4 * il + 3)) & 1u) != 0;
                        uint16_t w_bsoa[8];
                        iq1_u16_to_f16x8(iq1_u16_tab[idx_bsoa], neg_bsoa, (il < 2) ? dh2_lo : dh2_hi, w_bsoa);

                        const uint8_t qh_a = b[32 + 2 * ib + (il >> 1)];
                        const uint32_t idx_aos = (uint32_t) b[4 * ib + il] | ((uint32_t) (qh_a << ((il & 1) ? 4 : 8)) & 0x700u);
                        const bool neg_aos = ((il & 1) ? (qh_a & 0x80u) : (qh_a & 0x08u)) != 0;
                        const uint16_t sc_a = rd_u16(b + 48 + 2 * (ib >> 1));
                        const int sh_a = (int) ((sc_a >> (6 * (ib & 1) + (il < 2 ? 0 : 3))) & 7u);
                        const uint16_t dh_aos = f32_to_fp16_rn(fp16_to_f32(d16_aos) * (float) (2 * sh_a + 1));
                        uint16_t w_aos[8];
                        iq1_u16_to_f16x8(iq1_u16_tab[idx_aos], neg_aos, dh_aos, w_aos);
                        for (int j = 0; j < 8; ++j) CHECK(w_bsoa[j] == w_aos[j], "IQ1_M FP16 weight 0-ULP exact");
                    }

                    // DP4A integer dot exact parity vs AoS decode_b<kIQ1_M> + sub_dot
                    int bsoa_sub_int = 0;
                    for (int pr = 0; pr < 2; ++pr) {
                        const int il0 = pr * 2, il1 = pr * 2 + 1;
                        const uint32_t gi0 = ((qs_w >> (8 * il0)) & 0xFFu) | (((qh >> (4 * il0)) & 7u) << 8);
                        const uint32_t gi1 = ((qs_w >> (8 * il1)) & 0xFFu) | (((qh >> (4 * il1)) & 7u) << 8);
                        const int bias0 = ((qh >> (4 * il0 + 3)) & 1u) ? -9 : -7;
                        const int bias1 = ((qh >> (4 * il1 + 3)) & 1u) ? -9 : -7;
                        const int sc_i = 2 * (int) ((sc_sub >> (3 * pr)) & 7u) + 1;
                        const uint32_t g0 = iq1s_gpu[gi0], g1 = iq1s_gpu[gi1];
                        const uint8_t* xp = reinterpret_cast<const uint8_t*>(xq.data() + ibs * 256 + ib * 32 + pr * 16);
                        int isum = dp4a_u32_s32(g0 & 0x03030303u, rd_u32(xp + 0), 0);
                        isum = dp4a_u32_s32((g0 >> 4) & 0x03030303u, rd_u32(xp + 4), isum);
                        isum = dp4a_u32_s32(g1 & 0x03030303u, rd_u32(xp + 8), isum);
                        isum = dp4a_u32_s32((g1 >> 4) & 0x03030303u, rd_u32(xp + 12), isum);
                        const int exact_half = (isum << 3) + bias0 * sxs[ib * 4 + il0] + bias1 * sxs[ib * 4 + il1];
                        bsoa_sub_int += sc_i * exact_half;
                    }

                    // AoS decode_b<kIQ1_M> + sub_dot
                    const uint32_t qsw_a = rd_u32(b + 4 * ib);
                    const uint16_t qh16_a = rd_u16(b + 32 + 2 * ib);
                    const uint8_t qh0_a = (uint8_t) (qh16_a & 0xFFu), qh1_a = (uint8_t) (qh16_a >> 8);
                    const uint16_t sc16_a = rd_u16(b + 48 + 2 * (ib >> 1));
                    const int sh0 = 6 * (ib & 1);
                    const uint32_t ii[4] = {
                        (qsw_a & 0xFFu) | ((uint32_t) (qh0_a << 8) & 0x700u),
                        ((qsw_a >> 8) & 0xFFu) | ((uint32_t) (qh0_a << 4) & 0x700u),
                        ((qsw_a >> 16) & 0xFFu) | ((uint32_t) (qh1_a << 8) & 0x700u),
                        ((qsw_a >> 24) & 0xFFu) | ((uint32_t) (qh1_a << 4) & 0x700u),
                    };
                    const bool negs[4] = {(qh0_a & 0x08u) != 0, (qh0_a & 0x80u) != 0,
                                          (qh1_a & 0x08u) != 0, (qh1_a & 0x80u) != 0};
                    const uint8_t* xp0 = reinterpret_cast<const uint8_t*>(xq.data() + ibs * 256 + ib * 32);
                    int lo = 0, hi = 0;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t g = iq1s_gpu[ii[l]];
                        const uint32_t c0 = iq1_codes_cpu(g & 0x0F0F0F0Fu, negs[l]);
                        const uint32_t c1 = iq1_codes_cpu((g >> 4) & 0x0F0F0F0Fu, negs[l]);
                        if (l < 2) {
                            lo = dp4a_s32(c0, rd_u32(xp0 + 8 * l), lo);
                            lo = dp4a_s32(c1, rd_u32(xp0 + 8 * l + 4), lo);
                        } else {
                            hi = dp4a_s32(c0, rd_u32(xp0 + 8 * l), hi);
                            hi = dp4a_s32(c1, rd_u32(xp0 + 8 * l + 4), hi);
                        }
                    }
                    const int s0 = 2 * (int) ((sc16_a >> sh0) & 7u) + 1;
                    const int s1 = 2 * (int) ((sc16_a >> (sh0 + 3)) & 7u) + 1;
                    const int aos_sub_int = s0 * lo + s1 * hi;
                    CHECK(bsoa_sub_int == aos_sub_int, "IQ1_M DP4A sub_tot exact int32 match");

                    sb_bsoa = std::fma(xd[ibs * 8 + ib], (float) bsoa_sub_int, sb_bsoa);
                    sb_aos  = std::fma(xd[ibs * 8 + ib], (float) aos_sub_int,  sb_aos);
                }
            }
            bsoa_dot = std::fma(d_f_bsoa * 0.125f, sb_bsoa, bsoa_dot);
            aos_dot  = std::fma(fp16_to_f32(d16_aos) * 0.125f, sb_aos, aos_dot);
        }
        CHECK(bsoa_dot == aos_dot, "IQ1_M full row DP4A dot bit-exact");
    }
}

static void test_iq2s_bsoa_full_parity() {
    constexpr int N = 128;
    constexpr int K = 1280;  // nb = 5 (matches TP=2 down_exps!)
    constexpr int nb = K / 256;
    const size_t total = (size_t) N * (size_t) nb;
    std::vector<uint8_t> aos(total * kIq2sBlockBytes);
    uint32_t rng = 0x22A25B0Au;
    for (size_t i = 0; i < aos.size(); ++i) aos[i] = (uint8_t) (xorshift32(rng) & 0xFFu);
    for (size_t blk = 0; blk < total; ++blk) {
        aos[blk * kIq2sBlockBytes + 1] &= 0xBFu;  // ensure finite FP16 d
    }

    // 1. Out-of-place & in-place repack + lossless round-trip
    std::vector<uint8_t> soa(aos.size(), 0x5Au);
    CHECK(repack_iq2s_bsoa_host(aos.data(), soa.data(), N, K), "IQ2_S out-of-place repack");
    std::vector<uint8_t> inplace = aos;
    CHECK(repack_iq2s_bsoa_host(inplace.data(), inplace.data(), N, K), "IQ2_S in-place repack");
    CHECK(soa == inplace, "IQ2_S out-of-place == in-place");
    std::vector<uint8_t> roundtrip(aos.size(), 0u);
    CHECK(unpack_iq2s_bsoa_to_aos_host(soa.data(), roundtrip.data(), N, K), "IQ2_S round-trip unpack");
    CHECK(roundtrip == aos, "IQ2_S AoS -> BSOA -> AoS bit-exact");

    // 2. Host vs device repack byte-for-byte identity
    std::vector<uint8_t> dev_sim(aos.size(), 0u);
    for (size_t idx = 0; idx < total; ++idx) {
        const size_t ibs = idx / (size_t) N;
        const size_t nr = idx - ibs * (size_t) N;
        const uint8_t* p = aos.data() + (nr * (size_t) nb + ibs) * 82u;
        std::memcpy(dev_sim.data() + iq2s_d_off(total, ibs, N, nr), p, 2);
        for (size_t ch = 0; ch < 4u; ++ch) {
            uint8_t* qdst = dev_sim.data() + iq2s_qs_off(ibs, ch, N, nr);
            for (int i = 0; i < 4; ++i) {
                qdst[i]      = p[2  + ch * 8u + i];
                qdst[4 + i]  = p[34 + ch * 8u + i];
                qdst[8 + i]  = p[2  + ch * 8u + 4 + i];
                qdst[12 + i] = p[34 + ch * 8u + 4 + i];
            }
        }
        uint8_t* hdst = dev_sim.data() + iq2s_qhsc_off(total, ibs, N, nr);
        for (size_t ch = 0; ch < 4u; ++ch) {
            hdst[ch * 4u + 0u] = p[66 + ch * 2u + 0u];
            hdst[ch * 4u + 1u] = p[74 + ch * 2u + 0u];
            hdst[ch * 4u + 2u] = p[66 + ch * 2u + 1u];
            hdst[ch * 4u + 3u] = p[74 + ch * 2u + 1u];
        }
    }
    CHECK(dev_sim == soa, "IQ2_S device repack layout == host repack layout");

    // 3. Random Q8 activation vector
    std::vector<int8_t> xq(K);
    std::vector<float> xd(K / 32);
    for (int i = 0; i < K; ++i) xq[i] = (int8_t) ((int) (xorshift32(rng) % 255u) - 127);
    for (int i = 0; i < K / 32; ++i) xd[i] = 0.01f * (float) ((int) (xorshift32(rng) % 200u) - 100);

    for (int nr = 0; nr < N; nr += 7) {
        float aos_dot = 0.0f, bsoa_dot = 0.0f;
        for (int ibs = 0; ibs < nb; ++ibs) {
            const uint8_t* b = aos.data() + ((size_t) nr * (size_t) nb + (size_t) ibs) * 82u;
            const uint16_t d16_bsoa = rd_u16(soa.data() + iq2s_d_off(total, (size_t) ibs, (size_t) N, (size_t) nr));
            const uint16_t d16_aos  = rd_u16(b);
            CHECK(d16_bsoa == d16_aos, "IQ2_S d16 exact match");
            const float d_f = fp16_to_f32(d16_bsoa);
            const float d_sc = d_f * 0.25f;
            const uint8_t* p_qhsc = soa.data() + iq2s_qhsc_off(total, (size_t) ibs, (size_t) N, (size_t) nr);

            float sb_aos = 0.0f, sb_bsoa = 0.0f;
            for (int ch = 0; ch < 4; ++ch) {
                const uint8_t* p_q16 = soa.data() + iq2s_qs_off((size_t) ibs, (size_t) ch, (size_t) N, (size_t) nr);
                const uint32_t hs_pair = rd_u32(p_qhsc + ch * 4);
                for (int sub = 0; sub < 2; ++sub) {
                    const int ib = ch * 2 + sub;
                    const uint32_t q4  = rd_u32(p_q16 + sub * 8);
                    const uint32_t sg4 = rd_u32(p_q16 + sub * 8 + 4);
                    const uint32_t hs  = (sub == 0) ? hs_pair : (hs_pair >> 16);
                    const uint32_t qh_sub = hs & 0xFFu;
                    const uint32_t sc_sub = (hs >> 8) & 0xFFu;

                    auto sc_magic = [](uint32_t u) -> float {
                        const uint32_t m = 0x4b000000u | u;
                        float f = 0.0f;
                        std::memcpy(&f, &m, 4);
                        return f - 8388607.5f;
                    };
                    const uint16_t dh2_lo = f32_to_fp16_rn(d_sc * sc_magic(sc_sub & 15u));
                    const uint16_t dh2_hi = f32_to_fp16_rn(d_sc * sc_magic(sc_sub >> 4));

                    // FP16 weight 0-ULP parity vs AoS dq_sub_h2<kIQ2_S>
                    for (int il = 0; il < 4; ++il) {
                        const uint32_t gidx_bsoa = ((q4 >> (8 * il)) & 0xFFu) | ((qh_sub << (8 - 2 * il)) & 0x300u);
                        const uint32_t s8_bsoa   = (sg4 >> (8 * il)) & 0xFFu;
                        uint16_t w_bsoa[8];
                        iq2s_0x6400_to_f16x8(iq2s_grid[gidx_bsoa], s8_bsoa, (il < 2) ? dh2_lo : dh2_hi, w_bsoa);

                        const uint8_t* qs_a = b + 2;
                        const uint32_t gidx_aos = (uint32_t) qs_a[4 * ib + il] |
                                                  ((((uint32_t) b[66 + ib]) << (8 - 2 * il)) & 0x300u);
                        const uint32_t sc_u_a = (b[74 + ib] >> (4 * (il >> 1))) & 15u;
                        const uint16_t dh_aos = f32_to_fp16_rn(fp16_to_f32(d16_aos) * (0.25f * sc_magic(sc_u_a)));
                        const uint32_t s8_aos = qs_a[32 + 4 * ib + il];
                        uint16_t w_aos[8];
                        iq2s_0x6400_to_f16x8(iq2s_grid[gidx_aos], s8_aos, dh_aos, w_aos);
                        for (int j = 0; j < 8; ++j) CHECK(w_bsoa[j] == w_aos[j], "IQ2_S FP16 weight 0-ULP exact");
                    }

                    // DP4A integer dot exact parity vs AoS decode_b<kIQ2_S> + sub_dot
                    int bsoa_sub_int = 0;
                    for (int pr = 0; pr < 2; ++pr) {
                        const int il0 = pr * 2, il1 = pr * 2 + 1;
                        const int sc_i = 2 * (int) ((pr == 0) ? (sc_sub & 15u) : (sc_sub >> 4)) + 1;
                        const uint32_t gi0 = ((q4 >> (8 * il0)) & 0xFFu) | ((qh_sub << (8 - 2 * il0)) & 0x300u);
                        const uint32_t gi1 = ((q4 >> (8 * il1)) & 0xFFu) | ((qh_sub << (8 - 2 * il1)) & 0x300u);
                        const uint32_t sg0 = (sg4 >> (8 * il0)) & 0xFFu;
                        const uint32_t sg1 = (sg4 >> (8 * il1)) & 0xFFu;
                        const uint64_t g0 = iq2s_grid[gi0], g1 = iq2s_grid[gi1];
                        const uint32_t w0_lo = sgn4_cpu((uint32_t) (g0 & 0xFFFFFFFFull), sg0);
                        const uint32_t w0_hi = sgn4_cpu((uint32_t) (g0 >> 32), sg0 >> 4);
                        const uint32_t w1_lo = sgn4_cpu((uint32_t) (g1 & 0xFFFFFFFFull), sg1);
                        const uint32_t w1_hi = sgn4_cpu((uint32_t) (g1 >> 32), sg1 >> 4);
                        const uint8_t* xp = reinterpret_cast<const uint8_t*>(xq.data() + ibs * 256 + ib * 32 + pr * 16);
                        int isum = dp4a_s32(w0_lo, rd_u32(xp + 0), 0);
                        isum = dp4a_s32(w0_hi, rd_u32(xp + 4), isum);
                        isum = dp4a_s32(w1_lo, rd_u32(xp + 8), isum);
                        isum = dp4a_s32(w1_hi, rd_u32(xp + 12), isum);
                        bsoa_sub_int += sc_i * isum;
                    }

                    // AoS decode_b<kIQ2_S> + sub_dot
                    const uint8_t* qs_a = b + 2;
                    const uint32_t i4_a = rd_u32(qs_a + 4 * ib);
                    const uint32_t sg4_a = rd_u32(qs_a + 32 + 4 * ib);
                    const uint32_t h_a = b[66 + ib], sc_a = b[74 + ib];
                    const uint8_t* xp0 = reinterpret_cast<const uint8_t*>(xq.data() + ibs * 256 + ib * 32);
                    int lo = 0, hi = 0;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t gi = ((i4_a >> (8 * l)) & 255u) | ((h_a << (8 - 2 * l)) & 0x300u);
                        const uint64_t g = iq2s_grid[gi];
                        const uint32_t sg = sg4_a >> (8 * l);
                        const uint32_t q0 = sgn4_cpu((uint32_t) (g & 0xFFFFFFFFull), sg);
                        const uint32_t q1 = sgn4_cpu((uint32_t) (g >> 32), sg >> 4);
                        if (l < 2) {
                            lo = dp4a_s32(q0, rd_u32(xp0 + 8 * l), lo);
                            lo = dp4a_s32(q1, rd_u32(xp0 + 8 * l + 4), lo);
                        } else {
                            hi = dp4a_s32(q0, rd_u32(xp0 + 8 * l), hi);
                            hi = dp4a_s32(q1, rd_u32(xp0 + 8 * l + 4), hi);
                        }
                    }
                    const int s0 = 2 * (int) (sc_a & 15u) + 1;
                    const int s1 = 2 * (int) (sc_a >> 4) + 1;
                    const int aos_sub_int = s0 * lo + s1 * hi;
                    CHECK(bsoa_sub_int == aos_sub_int, "IQ2_S DP4A sub_tot exact int32 match");

                    sb_bsoa = std::fma(xd[ibs * 8 + ib], (float) bsoa_sub_int, sb_bsoa);
                    sb_aos  = std::fma(xd[ibs * 8 + ib], (float) aos_sub_int,  sb_aos);
                }
            }
            bsoa_dot = std::fma(d_f * 0.125f, sb_bsoa, bsoa_dot);
            aos_dot  = std::fma(fp16_to_f32(d16_aos) * 0.125f, sb_aos, aos_dot);
        }
        CHECK(bsoa_dot == aos_dot, "IQ2_S full row DP4A dot bit-exact");
    }
}

static void test_smem_budgets() {
    // Verify FLUTE DP4A dynamic SMEM ceilings for kIQ1_M and kIQ2_S fit inside 96 KiB Volta SMEM (98,304 B).
    auto calc = [](int ty, bool gu, int max_m, int kw, int sub_w, int rep) -> size_t {
        const bool is_iq1 = (ty == kIqTypeIQ1S || ty == kIqTypeIQ1M);
        const size_t grid2 = (ty == kIqTypeIQ2XXS) ? 256u : 1024u;
        const size_t tab = is_iq1 ? (2048u * (size_t) rep * 4u) : (grid2 * (size_t) rep * 8u);
        const size_t sxs = (ty == kIqTypeIQ1S) ? 8u : ((ty == kIqTypeIQ1M) ? 32u : 0u);
        const size_t wb = (size_t) max_m * (64u * 4u + 8u * 4u + sxs * 4u);
        const size_t sub_act = (size_t) sub_w * wb;
        const size_t sub_red = (sub_w > 1) ? ((size_t) sub_w * (gu ? 2u : 1u) * (size_t) max_m * 32u * 4u) : 0u;
        const size_t slab = sub_act > sub_red ? sub_act : sub_red;
        return tab + (size_t) (kw / sub_w) * slab;
    };
    constexpr size_t kVoltaSmem = 98304u;
    for (int ty : {kIqTypeIQ1M, kIqTypeIQ2S}) {
        for (bool gu : {false, true}) {
            CHECK(calc(ty, gu, 1, 20, 5, 8) <= kVoltaSmem, "FLUTE M=1 KW=20 fits 96 KiB");
            CHECK(calc(ty, gu, 1, 16, 4, 8) <= kVoltaSmem, "FLUTE M=1 KW=16 SUB=4 fits 96 KiB");
            CHECK(calc(ty, gu, 1, 16, 1, 8) <= kVoltaSmem, "FLUTE M=1 KW=16 SUB=1 fits 96 KiB");
            CHECK(calc(ty, gu, 3, 20, 5, 8) <= kVoltaSmem, "FLUTE M=3 KW=20 fits 96 KiB");
            CHECK(calc(ty, gu, 3, 16, 4, 8) <= kVoltaSmem, "FLUTE M=3 KW=16 SUB=4 fits 96 KiB");
            CHECK(calc(ty, gu, 3, 16, 1, 8) <= kVoltaSmem, "FLUTE M=3 KW=16 SUB=1 fits 96 KiB");
            CHECK(2u * calc(ty, gu, 3, 12, 1, 4) <= kVoltaSmem, "FLUTE M=3 KW=12 2-CTA fits 96 KiB");
        }
    }
    // Verify regdirect BM=16/32/64 static SMEM occupancy ceilings for kIQ2_S (8 KiB LUT) and kIQ1_M (4 KiB LUT)
    constexpr size_t kLdx = 72u;
    for (size_t lut : {4096u, 8192u}) {
        const size_t sm16 = lut + 2u * 16u * kLdx * 2u + 64u;
        const size_t sm32 = lut + 2u * 32u * kLdx * 2u + 128u;
        const size_t sm64 = lut + 2u * 64u * kLdx * 2u + 256u;
        CHECK(4u * sm16 <= kVoltaSmem, "regdirect BM=16 OCC=4 fits 96 KiB");
        CHECK(4u * sm32 <= kVoltaSmem, "regdirect BM=32 OCC=4 fits 96 KiB");
        CHECK(3u * sm64 <= kVoltaSmem, "regdirect BM=64 OCC=3 fits 96 KiB");
    }
}

}  // namespace

int main() {
    test_policy_and_alignment();
    test_iq2s_grid_and_fp16_scale_invariants();
    test_iq1m_bsoa_full_parity();
    test_iq2s_bsoa_full_parity();
    test_smem_budgets();
    if (g_fails != 0) {
        std::fprintf(stderr, "ds4_s22_bsoa_iq_test: %d FAILED\n", g_fails);
        return 1;
    }
    std::printf("ds4_s22_bsoa_iq_test: ALL PASS\n");
    return 0;
}
