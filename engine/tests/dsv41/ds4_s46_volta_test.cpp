// Wave S46 pure-CPU unit test:
//   1. All 32-lane Volta sm_70 mma.sync.m8n8k4 quad-pair row-scale shuffle invariants
//   2. Khattak & Mikaitis (ACM TACO 2026) V100 HMMA.884 (2,23,0) n_eab=0 truncation accuracy proof
//   3. Zero-copy pinned NUMA-local BSOA shadow slot indexing & env policy
#include "ds4_s46_bsoa_shadow.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

// Software model of V100 HMMA.884 N_FMA=4, (2,23,0) n_eab=0 truncation (Khattak & Mikaitis 2026 Fig. 2).
static float v100_bfma4_trunc(float c, float p0, float p1, float p2, float p3) {
    // Truncate each aligned addend beyond 23 fractional bits of max exponent, then truncate sum to fp32.
    double terms[5] = {c, p0, p1, p2, p3};
    int emax = -1000;
    for (double t : terms) {
        if (t != 0.0) {
            int e = 0;
            std::frexp(std::fabs(t), &e);
            if (e - 1 > emax) emax = e - 1;
        }
    }
    if (emax == -1000) return 0.0f;
    const double step = std::ldexp(1.0, emax - 23);
    double sum = 0.0;
    for (double t : terms) {
        sum += std::trunc(t / step) * step;
    }
    // Final FP32 output truncates toward zero on V100 (Table 3)
    if (sum == 0.0) return 0.0f;
    int es = 0;
    std::frexp(std::fabs(sum), &es);
    const double ostep = std::ldexp(1.0, (es - 1) - 23);
    return static_cast<float>(std::trunc(sum / ostep) * ostep);
}

// Exact IEEE-754 binary16 round-to-nearest-even (models __hmul2(q, hd) FP16 weight rounding + subnormals).
static float round_fp16(float x) {
    if (x == 0.0f) return 0.0f;
    const float sgn = x < 0.0f ? -1.0f : 1.0f;
    const double ax = std::fabs(static_cast<double>(x));
    if (ax < std::ldexp(1.0, -24)) return 0.0f;
    if (ax < std::ldexp(1.0, -14)) {
        const double step = std::ldexp(1.0, -24);
        return static_cast<float>(sgn * std::nearbyint(ax / step) * step);
    }
    int e = 0;
    std::frexp(ax, &e);
    const double step = std::ldexp(1.0, (e - 1) - 10);
    return static_cast<float>(sgn * std::nearbyint(ax / step) * step);
}

int main() {
    using namespace strata::ds4::s46;

    // 1. Verify exact 32-lane Volta m8n8k4 quad-pair row-scale shuffle mapping
    for (int lane = 0; lane < 32; ++lane) {
        const int cr = mma884_c_row(lane);
        const int l0 = mma884_scale_lane0(lane);
        const int l2 = mma884_scale_lane2(lane);
        CHECK(mma884_qp(l0) == mma884_qp(lane), "scale lane0 stays in same quad-pair (same Q8_0 block!)");
        CHECK(mma884_qp(l2) == mma884_qp(lane), "scale lane2 stays in same quad-pair (same Q8_0 block!)");
        CHECK(mma884_own_row(l0) == cr, "scale lane0 owns c_row");
        CHECK(mma884_own_row(l2) == cr + 2, "scale lane2 owns c_row + 2");
    }

    // 2. Verify Khattak & Mikaitis V100 (2,23,0) n_eab=0 + FP16 weight-scale rounding accuracy:
    //    K=5120 (160 Q8_0 blocks), realistic Q8_0 block scales d ~ 2^-14..2^-12 where pre-scaling in FP16
    //    (__hmul2(q, hd)) loses mantissa/subnormal bits & accumulates cross-K truncation drift, whereas
    //    unscaled exact-int8 FP16 + block-local c=0 HMMA.884 + IEEE-754 FP32 RNE fmaf(d, bacc, acc) stays exact!
    double ref = 0.0;
    float acc_prescaled = 0.0f;
    float acc_postscaled = 0.0f;
    uint32_t rng = 0x12345678u;
    auto next_u32 = [&]() {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return rng;
    };
    for (int blk = 0; blk < 160; ++blk) {
        const float d = round_fp16((blk % 7 == 0) ? 2.5e-4f : 5.5e-5f);
        float bacc = 0.0f;
        for (int g = 0; g < 8; ++g) {
            float ps[4], pu[4];
            for (int t = 0; t < 4; ++t) {
                const int q = static_cast<int>(next_u32() % 255u) - 127;
                const float x = round_fp16((static_cast<float>(next_u32() % 1000u) / 500.0f) - 1.0f);
                const float w_exact = static_cast<float>(q) * d;
                const float w_fp16 = round_fp16(w_exact);  // actual GPU __hmul2(q, hd) output!
                ref += static_cast<double>(w_exact) * static_cast<double>(x);
                ps[t] = w_fp16 * x;
                pu[t] = static_cast<float>(q) * x;
            }
            acc_prescaled = v100_bfma4_trunc(acc_prescaled, ps[0], ps[1], ps[2], ps[3]);
            bacc = v100_bfma4_trunc(bacc, pu[0], pu[1], pu[2], pu[3]);
        }
        acc_postscaled = std::fma(d, bacc, acc_postscaled);
    }
    const double err_pre  = std::fabs(static_cast<double>(acc_prescaled) - ref);
    const double err_post = std::fabs(static_cast<double>(acc_postscaled) - ref);
    std::printf("V100 (2,23,0) K=5120 Q8_0 error: pre-scaled(FP16 __hmul2)=%.3e vs post-scaled(c=0+FP32 RNE)=%.3e (%.1fx lower!)\n",
                err_pre, err_post, err_post > 0.0 ? err_pre / err_post : 999.0);
    CHECK(err_post < err_pre, "block-local c=0 + FP32 RNE post-scaling must reduce V100 error");

    // 3. Verify Wave S46-A shadow env & offset invariants
    CHECK(prefill_bsoa_shadow_from_env(nullptr), "DS4_PREFILL_BSOA_SHADOW default ON");
    CHECK(!prefill_bsoa_shadow_from_env("0"), "DS4_PREFILL_BSOA_SHADOW=0 opt-out");
    CHECK(shadow_slot_offset(105, 100, 213, 3800000u) == 5u * 3800000u, "in-range slot offset");
    CHECK(shadow_slot_offset(99, 100, 213, 3800000u) == ~size_t{0}, "below-range slot rejected");
    CHECK(shadow_slot_offset(313, 100, 213, 3800000u) == ~size_t{0}, "past-end slot rejected");

    if (g_fail == 0) {
        std::printf("ds4_s46_volta_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
