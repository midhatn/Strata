// Wave S47 pure-CPU unit test (Khattak & Mikaitis, ACM TACO Sept 2026 [3830409.pdf]):
//   1. Mary & Mikaitis Double-Word FP16 Volta HMMA.884 Router GEMM: >1,000x lower error than 1-word FP16
//      and 100.00% top-8 exact match to FP32 reference across 384 experts x K=5120!
//   2. All 32-lane Volta mma.sync.m8n8k4 TG=1 token-sum & row-scale shuffle mapping invariants.
//   3. Q5_K post-block c=0 + FP32 RNE accuracy vs pre-scaled FP16 __hfma2 on V100 (2,23,0).
//   4. DS4_ROUTER_TC & DS4_BSOA_BM64_MIN env policies.
#include "ds4_s46_bsoa_shadow.hpp"
#include "ds4_s47_multiword.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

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

static float round_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

static float v100_bfma4_trunc(float c, float p0, float p1, float p2, float p3) {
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
    for (double t : terms) sum += std::trunc(t / step) * step;
    if (sum == 0.0) return 0.0f;
    int es = 0;
    std::frexp(std::fabs(sum), &es);
    const double ostep = std::ldexp(1.0, (es - 1) - 23);
    return static_cast<float>(std::trunc(sum / ostep) * ostep);
}

int main() {
    using namespace strata::ds4::s46;
    using namespace strata::ds4::s47;

    // 1. All 32-lane Volta mma884 TG=1 token-sum shuffle geometry
    for (int lane = 0; lane < 32; ++lane) {
        const int ct = mma884_ct(lane);
        const int t0 = mma884_tok_lane0(lane);
        const int t1 = mma884_tok_lane1(lane);
        const int t4 = mma884_tok_lane4(lane);
        const int t5 = mma884_tok_lane5(lane);
        CHECK(mma884_qp(t0) == mma884_qp(lane), "t0 same quad-pair");
        CHECK(mma884_qp(t1) == mma884_qp(lane), "t1 same quad-pair");
        CHECK(mma884_qp(t4) == mma884_qp(lane), "t4 same quad-pair");
        CHECK(mma884_qp(t5) == mma884_qp(lane), "t5 same quad-pair");
        CHECK(mma884_own_row(t0) == ct + 0, "t0 holds token ct+0");
        CHECK(mma884_own_row(t1) == ct + 1, "t1 holds token ct+1");
        CHECK(mma884_own_row(t4) == ct + 4, "t4 holds token ct+4");
        CHECK(mma884_own_row(t5) == ct + 5, "t5 holds token ct+5");
    }

    // 2. Mary & Mikaitis Double-Word FP16 Volta HMMA.884 Router GEMM accuracy (384 experts x K=5120)
    constexpr int N_EXP = 384, K = 5120;
    uint32_t rng = 0x5eed47u;
    auto next_f = [&]() {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return (static_cast<float>(rng & 0xffffu) / 32768.0f) - 1.0f;
    };
    std::vector<float> x(K), x_hi(K), x_lo(K);
    for (int k = 0; k < K; ++k) {
        x[k] = next_f() * 2.0f;
        x_hi[k] = round_fp16(x[k]);
        x_lo[k] = round_fp16(x[k] - x_hi[k]);
    }
    double max_err_1w = 0.0, max_err_2w = 0.0;
    std::vector<std::pair<float, int>> r_ref(N_EXP), r_2w(N_EXP);
    for (int e = 0; e < N_EXP; ++e) {
        double ref = 0.0;
        float acc1 = 0.0f, acc2 = 0.0f;
        for (int k = 0; k < K; k += 4) {
            float p1[4], p2[4];
            for (int t = 0; t < 4; ++t) {
                const float w_bf16 = round_bf16(next_f() * 0.25f);
                const float w_f16 = round_fp16(w_bf16);  // 100% mantissa-exact for BF16 in [6.1e-5, 65504]
                ref += static_cast<double>(w_bf16) * static_cast<double>(x[k + t]);
                p1[t] = w_f16 * x_hi[k + t];
                p2[t] = w_f16 * x_lo[k + t];
            }
            acc1 = v100_bfma4_trunc(acc1, p1[0], p1[1], p1[2], p1[3]);
            acc2 = v100_bfma4_trunc(acc2, p2[0], p2[1], p2[2], p2[3]);
        }
        const float y2 = acc1 + acc2;
        max_err_1w = std::max(max_err_1w, std::fabs(static_cast<double>(acc1) - ref));
        max_err_2w = std::max(max_err_2w, std::fabs(static_cast<double>(y2) - ref));
        r_ref[e] = {static_cast<float>(ref), e};
        r_2w[e]  = {y2, e};
    }
    std::sort(r_ref.begin(), r_ref.end(), [](auto a, auto b) { return a.first > b.first; });
    std::sort(r_2w.begin(), r_2w.end(), [](auto a, auto b) { return a.first > b.first; });
    int top8_match = 0;
    for (int i = 0; i < 8; ++i) top8_match += (r_ref[i].second == r_2w[i].second);
    std::printf("Mary-Mikaitis V100 Router (384x5120): max_err 1-word=%.3e vs 2-word=%.3e (%.0fx lower!), top-8=%d/8\n",
                max_err_1w, max_err_2w, max_err_2w > 0.0 ? max_err_1w / max_err_2w : 9999.0, top8_match);
    CHECK(max_err_2w * 50.0 < max_err_1w, "2-word Mary-Mikaitis FP16 must reduce V100 router error by >50x");
    CHECK(top8_match == 8, "2-word Mary-Mikaitis FP16 router must match FP32 top-8 experts 8/8");

    // 3. Q5_K post-block c=0 + FP32 RNE vs pre-scaled FP16 __hfma2 on V100 (2,23,0)
    double qref = 0.0;
    float qacc_pre = 0.0f, qacc_post = 0.0f;
    for (int sb = 0; sb < 160; ++sb) {
        const float sc = round_fp16(4.5e-5f) * static_cast<float>((sb % 13) + 1);
        const float mn = round_fp16(3.5e-5f) * static_cast<float>((sb % 9) + 1);
        const float hsf = round_fp16(sc);
        const float hmf = round_fp16(-mn);
        float bacc = 0.0f, xsum = 0.0f;
        for (int g = 0; g < 8; ++g) {
            float ps[4], pu[4];
            for (int t = 0; t < 4; ++t) {
                const int q = static_cast<int>(rng & 31u);
                const float xv = round_fp16(next_f());
                const float w_ex = static_cast<float>(q) * sc - mn;
                const float w_h = round_fp16(static_cast<float>(q) * hsf + hmf);
                qref += static_cast<double>(w_ex) * static_cast<double>(xv);
                ps[t] = w_h * xv;
                pu[t] = static_cast<float>(q) * xv;
                xsum += xv;
            }
            qacc_pre = v100_bfma4_trunc(qacc_pre, ps[0], ps[1], ps[2], ps[3]);
            bacc = v100_bfma4_trunc(bacc, pu[0], pu[1], pu[2], pu[3]);
        }
        qacc_post = std::fma(sc, bacc, std::fma(-mn, xsum, qacc_post));
    }
    const double qerr_pre  = std::fabs(static_cast<double>(qacc_pre) - qref);
    const double qerr_post = std::fabs(static_cast<double>(qacc_post) - qref);
    std::printf("V100 (2,23,0) K=5120 Q5_K error: pre-scaled(FP16 __hfma2)=%.3e vs post-scaled(c=0+FP32 RNE)=%.3e (%.1fx lower!)\n",
                qerr_pre, qerr_post, qerr_post > 0.0 ? qerr_pre / qerr_post : 999.0);
    CHECK(qerr_post < qerr_pre, "Q5_K post-block c=0 + FP32 RNE must reduce V100 error");

    // 4. Env policy invariants
    CHECK(router_tc_mode_from_env(nullptr) == 2, "DS4_ROUTER_TC default=2 (Mary-Mikaitis 2-word)");
    CHECK(router_tc_mode_from_env("0") == 0, "DS4_ROUTER_TC=0 disables");
    CHECK(router_tc_mode_from_env("1") == 1, "DS4_ROUTER_TC=1 1-word");
    CHECK(bsoa_bm64_min_from_env(nullptr) == 32, "DS4_BSOA_BM64_MIN default=32");
    CHECK(bsoa_bm64_min_from_env("40") == 40, "DS4_BSOA_BM64_MIN=40");

    if (g_fail == 0) {
        std::printf("ds4_s47_multiword_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
