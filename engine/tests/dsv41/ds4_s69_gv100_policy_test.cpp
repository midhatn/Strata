// Pure-CPU unit test for Wave S69 GV100 policies (S69-J1 stack reclaim, S69-H1 uniform carveout,
// S69-H3 hc_msn_wide widened CTA grid & ar2_p2p_pull_post 80-CTA cap) and 0-ULP hc_msn reduction parity.
#include "ds4_s69_gv100.hpp"
#include "ds4_nvlink_fused.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_fail;                                                                      \
        }                                                                                  \
    } while (0)

// Exact BF16 -> F32 bit unpack matching hc_unpack16<false>.
inline float unpack_bf16(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Simulate the exact 256-thread float4 reduction order of hc_msn_wide_kernel<1, KCOLS>
// (and hc_msn_kernel<1> mix group) for a single token t with hcdim = 4 * 5120 = 20480, n_mix = 24.
std::vector<float> simulate_hc_msn_wide_mix(const std::vector<float>& h,
                                            const std::vector<uint16_t>& fn16,
                                            int n_mix, int hcdim, int kcols, float mix_eps) {
    std::vector<float> mixes((size_t) n_mix, 0.0f);
    const int nmb = (n_mix + kcols - 1) / kcols;
    for (int bx = 0; bx < nmb; ++bx) {
        const int m0 = bx * kcols;
        float red_sq[8] = {};
        std::vector<float> red_acc((size_t) kcols * 8u, 0.0f);

        for (int wg = 0; wg < 8; ++wg) {
            float warp_sq[32] = {};
            std::vector<float> warp_acc((size_t) kcols * 32u, 0.0f);
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = wg * 32 + lane;
                float sq = 0.0f;
                std::vector<float> acc((size_t) kcols, 0.0f);
                for (int k = tid * 4; k < hcdim; k += 256 * 4) {
                    const float hx = h[(size_t) k + 0];
                    const float hy = h[(size_t) k + 1];
                    const float hz = h[(size_t) k + 2];
                    const float hw = h[(size_t) k + 3];
                    sq += hx * hx + hy * hy + hz * hz + hw * hw;
                    for (int c = 0; c < kcols; ++c) {
                        const int m = m0 + c;
                        if (m < n_mix) {
                            const size_t base = (size_t) m * (size_t) hcdim + (size_t) k;
                            acc[(size_t) c] += hx * unpack_bf16(fn16[base + 0]) +
                                               hy * unpack_bf16(fn16[base + 1]) +
                                               hz * unpack_bf16(fn16[base + 2]) +
                                               hw * unpack_bf16(fn16[base + 3]);
                        }
                    }
                }
                warp_sq[lane] = sq;
                for (int c = 0; c < kcols; ++c) warp_acc[(size_t) c * 32u + (size_t) lane] = acc[(size_t) c];
            }
            // Exact butterfly xor warp_sum (16, 8, 4, 2, 1) matching warp_sum().
            auto wsum = [](float v[32]) {
                for (int off = 16; off > 0; off >>= 1) {
                    float nxt[32];
                    for (int l = 0; l < 32; ++l) nxt[l] = v[l] + v[l ^ off];
                    std::memcpy(v, nxt, sizeof(nxt));
                }
                return v[0];
            };
            red_sq[wg] = wsum(warp_sq);
            for (int c = 0; c < kcols; ++c) {
                float tmp[32];
                std::memcpy(tmp, &warp_acc[(size_t) c * 32u], sizeof(tmp));
                red_acc[(size_t) c * 8u + (size_t) wg] = wsum(tmp);
            }
        }
        auto wsum8 = [](const float r[8]) {
            float v[32] = {};
            for (int i = 0; i < 8; ++i) v[i] = r[i];
            for (int off = 16; off > 0; off >>= 1) {
                float nxt[32];
                for (int l = 0; l < 32; ++l) nxt[l] = v[l] + v[l ^ off];
                std::memcpy(v, nxt, sizeof(nxt));
            }
            return v[0];
        };
        const float us = wsum8(red_sq);
        const float inv = 1.0f / std::sqrt((us / (float) hcdim) + mix_eps);
        for (int c = 0; c < kcols; ++c) {
            if (m0 + c < n_mix) {
                const float ua = wsum8(&red_acc[(size_t) c * 8u]);
                mixes[(size_t) (m0 + c)] = ua * inv;
            }
        }
    }
    return mixes;
}

void test_s69_j1_cuda_stack_policy() {
    using namespace strata::ds4::s69;

    unsigned long long b = 999;
    CHECK(parse_cuda_stack_bytes("0", b) && b == 0ull, "parse 0");
    CHECK(parse_cuda_stack_bytes("168", b) && b == 168ull, "parse 168");
    CHECK(parse_cuda_stack_bytes("256", b) && b == 256ull, "parse 256");
    CHECK(parse_cuda_stack_bytes("65537", b) && b == 65537ull, "parse 65537 before clamp");
    CHECK(!parse_cuda_stack_bytes("", b), "reject empty");
    CHECK(!parse_cuda_stack_bytes("-1", b), "reject negative");
    CHECK(!parse_cuda_stack_bytes(" -5", b), "reject leading-space negative");
    CHECK(!parse_cuda_stack_bytes(" 256", b), "reject leading whitespace");
    CHECK(!parse_cuda_stack_bytes("256 ", b), "reject trailing whitespace");
    CHECK(!parse_cuda_stack_bytes("+256", b), "reject plus sign");
    CHECK(!parse_cuda_stack_bytes("256B", b), "reject suffix");
    CHECK(!parse_cuda_stack_bytes("0x100", b), "reject hex");
    CHECK(!parse_cuda_stack_bytes("18446744073709551616", b), "reject uint64 overflow");

    {
        const auto p = parse_cuda_stack_policy(nullptr);
        CHECK(!p.specified && p.valid && !p.apply && p.target_bytes == 0, "unset leaves stack untouched");
    }
    {
        const auto p = parse_cuda_stack_policy("");
        CHECK(!p.specified && p.valid && !p.apply && p.target_bytes == 0, "empty leaves stack untouched");
    }
    {
        const auto p = parse_cuda_stack_policy("0");
        CHECK(p.specified && p.valid && !p.apply && p.requested == 0 && p.target_bytes == 0, "0 leaves stack untouched");
    }
    {
        const auto p = parse_cuda_stack_policy("1");
        CHECK(p.specified && p.valid && p.apply && p.requested == 1 && p.target_bytes == 64, "clamp min 1->64");
    }
    {
        const auto p = parse_cuda_stack_policy("63");
        CHECK(p.apply && p.target_bytes == 64, "clamp min 63->64");
    }
    {
        const auto p = parse_cuda_stack_policy("64");
        CHECK(p.apply && p.target_bytes == 64, "exact min 64");
    }
    {
        const auto p = parse_cuda_stack_policy("168");
        CHECK(p.apply && p.requested == 168 && p.target_bytes == 168, "168 B");
    }
    {
        const auto p = parse_cuda_stack_policy("256");
        CHECK(p.apply && p.requested == 256 && p.target_bytes == 256, "256 B");
    }
    {
        const auto p = parse_cuda_stack_policy("65536");
        CHECK(p.apply && p.target_bytes == 65536, "exact max 65536");
    }
    {
        const auto p = parse_cuda_stack_policy("65537");
        CHECK(p.apply && p.requested == 65537 && p.target_bytes == 65536, "clamp max 65537->65536");
    }
    {
        const auto p = parse_cuda_stack_policy("-1");
        CHECK(p.specified && !p.valid && !p.apply && p.target_bytes == 0, "malformed -1 ignored");
    }
}

void test_s69_h1_uniform_carveout_policy() {
    using namespace strata::ds4::s69;

    CHECK(parse_uniform_carveout_mode(nullptr) == UniformCarveoutMode::kOff, "unset -> off");
    CHECK(parse_uniform_carveout_mode("") == UniformCarveoutMode::kOff, "empty -> off");
    CHECK(parse_uniform_carveout_mode("0") == UniformCarveoutMode::kOff, "0 -> off");
    CHECK(parse_uniform_carveout_mode("-1") == UniformCarveoutMode::kOff, "-1 -> off");
    CHECK(parse_uniform_carveout_mode("abc") == UniformCarveoutMode::kOff, "abc -> off");
    CHECK(parse_uniform_carveout_mode("1x") == UniformCarveoutMode::kOff, "1x -> off");
    CHECK(parse_uniform_carveout_mode("1") == UniformCarveoutMode::kGlue, "1 -> glue");
    CHECK(parse_uniform_carveout_mode("2") == UniformCarveoutMode::kGlueAndDense, "2 -> glue+dense");
    CHECK(parse_uniform_carveout_mode("9") == UniformCarveoutMode::kGlueAndDense, ">=2 -> glue+dense");

    CHECK(!carveout_applies_glue(0) && !carveout_applies_dense(0), "mode 0 applies nothing");
    CHECK(carveout_applies_glue(1) && !carveout_applies_dense(1), "mode 1 applies glue only");
    CHECK(carveout_applies_glue(2) && carveout_applies_dense(2), "mode 2 applies glue+dense");

    CHECK(std::strcmp(uniform_carveout_mode_name(UniformCarveoutMode::kOff), "off") == 0, "name off");
    CHECK(std::strcmp(uniform_carveout_mode_name(UniformCarveoutMode::kGlue), "glue") == 0, "name glue");
    CHECK(std::strcmp(uniform_carveout_mode_name(UniformCarveoutMode::kGlueAndDense), "glue+dense") == 0, "name glue+dense");

    CHECK(!carveout_supported_cc(6), "sm_61 unsupported");
    CHECK(carveout_supported_cc(7), "sm_70 supported");
    CHECK(carveout_supported_cc(8), "sm_80 supported");
    CHECK(carveout_supported_cc(9), "sm_90 supported");
    CHECK(carveout_supported_cc(12), "sm_120 supported");
}

void test_s69_h3_hc_msn_wide_and_ar2() {
    using namespace strata::ds4::s69;
    using strata::ds4::nvl::pull_post_blocks;

    // DS4_HC_MSN_WIDE_MIN_T parsing
    CHECK(parse_hc_msn_wide_min_t(nullptr) == 16, "default min_t=16");
    CHECK(parse_hc_msn_wide_min_t("") == 16, "empty min_t=16");
    CHECK(parse_hc_msn_wide_min_t("0") == 16, "0 falls back to 16");
    CHECK(parse_hc_msn_wide_min_t("-4") == 16, "negative falls back to 16");
    CHECK(parse_hc_msn_wide_min_t("bad") == 16, "invalid falls back to 16");
    CHECK(parse_hc_msn_wide_min_t("1") == 1, "min_t=1");
    CHECK(parse_hc_msn_wide_min_t("8") == 8, "min_t=8");
    CHECK(parse_hc_msn_wide_min_t("16") == 16, "min_t=16");

    // Default min_t=16 preserves exact Wave S11 behavior (wide disabled for T<16, KCOLS=6 for T>=16).
    for (int T = 1; T <= 15; ++T) {
        const auto pl = plan_hc_msn_wide(true, 16, T, 24, 4, 5120);
        CHECK(!pl.use_wide, "default min_t=16 keeps T<16 on legacy hc_msn_kernel");
    }
    for (int T : {16, 24, 32, 64}) {
        const auto pl = plan_hc_msn_wide(true, 16, T, 24, 4, 5120);
        CHECK(pl.use_wide && pl.kcols == 6 && pl.grid_x == 5 && pl.grid_y == T && pl.total_ctas == 5 * T,
              "T>=16 exact Wave S11 KCOLS=6 grid=(5, T)");
    }

    // Widened mode (DS4_HC_MSN_WIDE_MIN_T=1): T=1..16 stay strictly in [25, 80] CTAs with exact KCOLS|24.
    const int expected_kcols[17] = {0, 1, 1, 1, 2, 2, 2, 3, 3, 6, 6, 6, 6, 6, 6, 6, 6};
    const int expected_ctas[17]  = {0, 25, 50, 75, 52, 65, 78, 63, 72, 45, 50, 55, 60, 65, 70, 75, 80};
    for (int T = 1; T <= 16; ++T) {
        const auto pl = plan_hc_msn_wide(true, 1, T, 24, 4, 5120);
        CHECK(pl.use_wide, "min_t=1 enables wide for T=1..16");
        CHECK(pl.kcols == expected_kcols[T], "exact optimal single-wave KCOLS");
        CHECK(pl.total_ctas == expected_ctas[T], "exact CTA count in 25..80");
        CHECK(pl.total_ctas >= 25 && pl.total_ctas <= 80, "CTA count bounded in [25, 80]");
        CHECK(24 % pl.kcols == 0 && pl.nmb * pl.kcols == 24, "KCOLS divides n_mix=24 evenly");
    }

    // Guard rails: wide_on=false or unsupported geometry cleanly fall back.
    CHECK(!plan_hc_msn_wide(false, 1, 1, 24, 4, 5120).use_wide, "DS4_HC_MSN_WIDE=0 disables wide");
    CHECK(!plan_hc_msn_wide(false, 1, 16, 24, 4, 5120).use_wide, "DS4_HC_MSN_WIDE=0 disables wide at T=16");
    CHECK(!plan_hc_msn_wide(true, 1, 8, 16, 4, 5120).use_wide, "n_mix!=24 falls back");
    CHECK(!plan_hc_msn_wide(true, 1, 8, 24, 2, 5120).use_wide, "hc!=4 falls back");
    CHECK(!plan_hc_msn_wide(true, 1, 8, 24, 4, 5122).use_wide, "dim%4!=0 falls back");
    CHECK(!plan_hc_msn_wide(true, 1, 0, 24, 4, 5120).use_wide, "T<=0 falls back");

    // 0-ULP bitwise parity across KCOLS = {1, 2, 3, 6} on real DS4.1 geometry (hcdim=20480, n_mix=24).
    const int n_mix = 24;
    const int hcdim = 4 * 5120;
    std::vector<float> h((size_t) hcdim);
    std::vector<uint16_t> fn16((size_t) n_mix * (size_t) hcdim);
    uint32_t rng = 0x12345678u;
    auto next_u32 = [&]() {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    for (int i = 0; i < hcdim; ++i) {
        h[(size_t) i] = ((float) (int) (next_u32() & 0xffffu) - 32768.0f) * 1e-4f;
    }
    for (size_t i = 0; i < fn16.size(); ++i) {
        const float w = ((float) (int) (next_u32() & 0xffffu) - 32768.0f) * 5e-5f;
        uint32_t bits = 0;
        std::memcpy(&bits, &w, sizeof(bits));
        fn16[i] = (uint16_t) (bits >> 16);
    }
    const std::vector<float> ref6 = simulate_hc_msn_wide_mix(h, fn16, n_mix, hcdim, 6, 1e-6f);
    for (int kc : {1, 2, 3}) {
        const std::vector<float> got = simulate_hc_msn_wide_mix(h, fn16, n_mix, hcdim, kc, 1e-6f);
        CHECK(got.size() == ref6.size(), "mixes size matches");
        CHECK(std::memcmp(got.data(), ref6.data(), ref6.size() * sizeof(float)) == 0,
              "hc_msn_wide KCOLS in {1,2,3} is 0-ULP bit-identical to KCOLS=6");
    }

    // AR2 pull-post max_blocks policy (64 -> 80 default, palindrome A/B toggleable, prefill 160 preserved).
    CHECK(parse_ar2_pull_max_blocks(nullptr) == 80, "default ar2 max_blocks=80");
    CHECK(parse_ar2_pull_max_blocks("") == 80, "empty ar2 max_blocks=80");
    CHECK(parse_ar2_pull_max_blocks("64") == 64, "ablation control ar2 max_blocks=64");
    CHECK(parse_ar2_pull_max_blocks("80") == 80, "explicit ar2 max_blocks=80");
    CHECK(parse_ar2_pull_max_blocks("160") == 160, "ar2 max_blocks=160");
    CHECK(parse_ar2_pull_max_blocks("999") == 256, "clamp max 256");
    CHECK(parse_ar2_pull_max_blocks("0") == 80, "0 falls back to 80");
    CHECK(parse_ar2_pull_max_blocks("-8") == 80, "negative falls back to 80");
    CHECK(parse_ar2_pull_max_blocks("bad") == 80, "invalid falls back to 80");

    CHECK(effective_ar2_pull_max_blocks(0, 80) == 80, "default caller uses 80");
    CHECK(effective_ar2_pull_max_blocks(0, 64) == 64, "ablation caller uses 64");
    CHECK(effective_ar2_pull_max_blocks(160, 80) == 160, "prefill explicit 160 preserved");
    CHECK(effective_ar2_pull_max_blocks(160, 64) == 160, "prefill explicit 160 preserved under ablation");

    // Verify exact GV100 decode CTA counts (D=5120 -> 5*T CTAs).
    CHECK(pull_post_blocks(1 * 5120 / 4, 80) == 5, "T=1 -> 5 CTAs");
    CHECK(pull_post_blocks(8 * 5120 / 4, 80) == 40, "T=8 -> 40 CTAs");
    CHECK(pull_post_blocks(12 * 5120 / 4, 80) == 60, "T=12 -> 60 CTAs");
    CHECK(pull_post_blocks(13 * 5120 / 4, 80) == 65, "T=13 -> 65 CTAs (was 64)");
    CHECK(pull_post_blocks(16 * 5120 / 4, 80) == 80, "T=16 (B=64) -> 80 CTAs (100% GV100 SMs, was 64)");
    CHECK(pull_post_blocks(32 * 5120 / 4, 80) == 80, "T=32 capped at 80 CTAs");
    CHECK(pull_post_blocks(16 * 5120 / 4, 64) == 64, "A/B baseline cap=64 yields 64 CTAs at T=16");
    CHECK(pull_post_blocks(2048 * 5120 / 4, 160) == 160, "prefill cap=160 unchanged");
}

}  // namespace

int main() {
    test_s69_j1_cuda_stack_policy();
    test_s69_h1_uniform_carveout_policy();
    test_s69_h3_hc_msn_wide_and_ar2();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_s69_gv100_policy_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds4_s69_gv100_policy_test: ALL PASS\n");
    return 0;
}
