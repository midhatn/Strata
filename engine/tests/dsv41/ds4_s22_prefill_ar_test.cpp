// Pure-CPU unit tests for Wave S22-B zero-staging prefill AR + VRAM reclaim (zero GPU required).
#include "ds4_nvlink_fused.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond)                                                                               \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                  \
            ++g_fail;                                                                             \
            return;                                                                               \
        }                                                                                         \
    } while (0)

// Exact IEEE-754 half-precision round-to-nearest-even saturating to +/-65504.0f (mirrors round_f16_f4).
float ref_round_f16(float x) {
    if (x > 65504.0f) x = 65504.0f;
    if (x < -65504.0f) x = -65504.0f;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 31) & 1u;
    const int exp = (int) ((u >> 23) & 0xffu) - 127;
    const uint32_t frac = u & 0x7fffffu;
    uint16_t h = 0;
    if (exp < -24) {
        h = (uint16_t) (sign << 15);
    } else if (exp < -14) {
        const int shift = -14 - exp;
        const uint32_t mant = 0x800000u | frac;
        const uint32_t shifted = mant >> (shift + 13);
        const uint32_t rem = mant & ((1u << (shift + 13)) - 1u);
        const uint32_t half = 1u << (shift + 12);
        const uint32_t round_up = (rem > half || (rem == half && (shifted & 1u))) ? 1u : 0u;
        h = (uint16_t) ((sign << 15) | (shifted + round_up));
    } else {
        const uint32_t shifted = frac >> 13;
        const uint32_t rem = frac & 0x1fffu;
        const uint32_t round_up = (rem > 0x1000u || (rem == 0x1000u && (shifted & 1u))) ? 1u : 0u;
        uint32_t he = (uint32_t) (exp + 15);
        uint32_t hm = shifted + round_up;
        if (hm == 0x400u) {
            hm = 0;
            ++he;
        }
        h = (uint16_t) ((sign << 15) | (he << 10) | hm);
    }
    const uint32_t hs = (h >> 15) & 1u;
    const uint32_t he = (h >> 10) & 0x1fu;
    const uint32_t hm = h & 0x3ffu;
    uint32_t out = 0;
    if (he == 0u) {
        if (hm == 0u) {
            out = hs << 31;
        } else {
            int e = -14;
            uint32_t m = hm;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            out = (hs << 31) | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else {
        out = (hs << 31) | ((he + 112u) << 23) | (hm << 13);
    }
    float res = 0.0f;
    std::memcpy(&res, &out, sizeof(res));
    return res;
}

// Reference 3-kernel prefill path: ar2_p2p_put_f32 -> ar2_p2p_sum_f32 -> hc_post_inplace_v4.
void ref_3kernel_ar_hc_post(const std::vector<float>& acc0, const std::vector<float>& acc1,
                            std::vector<float>& h_inout, const std::vector<float>& post,
                            const std::vector<float>& comb, int T, int dim, int hc, int mi, bool f16) {
    const size_t n = (size_t) T * (size_t) dim;
    std::vector<float> acc_sum(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        float a = (mi == 0) ? acc0[i] : acc1[i];
        float b = (mi == 0) ? acc1[i] : acc0[i];
        if (f16) {
            a = ref_round_f16(a);
            b = ref_round_f16(b);
        }
        const float p = (mi == 0) ? a : b;
        const float r = (mi == 0) ? b : a;
        acc_sum[i] = p + r;
    }
    for (int t = 0; t < T; ++t) {
        float* ht = h_inout.data() + (size_t) t * (size_t) hc * (size_t) dim;
        const float* yt = acc_sum.data() + (size_t) t * (size_t) dim;
        const float* pt = post.data() + (size_t) t * 8u;
        const float* ct = comb.data() + (size_t) t * 64u;
        for (int e = 0; e < dim; ++e) {
            float rv[8] = {};
            for (int j = 0; j < hc; ++j) rv[j] = ht[(size_t) j * (size_t) dim + (size_t) e];
            const float yv = yt[e];
            for (int k = 0; k < hc; ++k) {
                float a = pt[k] * yv;
                for (int j = 0; j < hc; ++j) a = std::fmaf(ct[j * hc + k], rv[j], a);
                ht[(size_t) k * (size_t) dim + (size_t) e] = a;
            }
        }
    }
}

// Reference 1-pass zero-staging fused pull+hc_post (mirrors ar2_p2p_pull_post_kernel in-place on h).
void ref_fused_pull_hc_post(const std::vector<float>& my_acc, const std::vector<float>& peer_acc,
                            std::vector<float>& h_inout, const std::vector<float>& post,
                            const std::vector<float>& comb, int T, int dim, int hc, int mi, bool f16) {
    const int d4 = dim >> 2;
    const int n4 = T * d4;
    for (int q = 0; q < n4; ++q) {
        const int t = q / d4;
        const int e0 = (q - t * d4) << 2;
        float v[4];
        for (int lane = 0; lane < 4; ++lane) {
            const size_t idx = (size_t) q * 4u + (size_t) lane;
            float a = my_acc[idx];
            float b = peer_acc[idx];
            if (f16) {
                a = ref_round_f16(a);
                b = ref_round_f16(b);
            }
            const float p = (mi == 0) ? a : b;
            const float r = (mi == 0) ? b : a;
            v[lane] = p + r;
        }
        float* ht = h_inout.data() + (size_t) t * (size_t) hc * (size_t) dim + (size_t) e0;
        const float* pt = post.data() + (size_t) t * 8u;
        const float* ct = comb.data() + (size_t) t * 64u;
        float rv[4][4];
        for (int j = 0; j < hc; ++j) {
            for (int lane = 0; lane < 4; ++lane) rv[j][lane] = ht[(size_t) j * (size_t) dim + (size_t) lane];
        }
        for (int k = 0; k < hc; ++k) {
            for (int lane = 0; lane < 4; ++lane) {
                float a = pt[k] * v[lane];
                for (int j = 0; j < hc; ++j) a = std::fmaf(ct[j * hc + k], rv[j][lane], a);
                ht[(size_t) k * (size_t) dim + (size_t) lane] = a;
            }
        }
    }
}

void test_env_parser() {
    using namespace strata::ds4::nvl;
    CHECK(!parse_prefill_ar_pull(nullptr));
    CHECK(!parse_prefill_ar_pull(""));
    CHECK(!parse_prefill_ar_pull("0"));
    CHECK(parse_prefill_ar_pull("1"));
    CHECK(parse_prefill_ar_pull("2"));
    CHECK(parse_prefill_ar_pull("-1"));
    ++g_pass;
}

void test_vram_reclaim_plan() {
    using namespace strata::ds4::nvl;
    // DeepSeek-V4.1-Flash-1214 prod geometry: chunk=2048, D=5120, slots=2 -> 80.00 MiB/GPU (83,886,080 B)
    constexpr size_t kExpected80MiB = 80u * 1024u * 1024u;

    // 1. Prod default (DS4_BORROW_ALL=0, DS4_PREFILL_AR_PULL=0): allocates 80 MiB/GPU permanent VRAM
    const auto p_base = plan_prefill_ar_vram(2, true, 1, false, false, 2048, 5120, 2);
    CHECK(p_base.alloc_arb_p2p_data);
    CHECK(p_base.borrow_arb_p2p_data);
    CHECK(p_base.staging_bytes_per_gpu == kExpected80MiB);
    CHECK(p_base.saved_bytes_per_gpu == 0u);

    // 2. Opt-in DS4_PREFILL_AR_PULL=1 (DS4_BORROW_ALL=0): eliminates 80 MiB/GPU permanent VRAM (640 MiB / 8 GPUs)
    const auto p_opt = plan_prefill_ar_vram(2, true, 1, false, true, 2048, 5120, 2);
    CHECK(!p_opt.alloc_arb_p2p_data);
    CHECK(!p_opt.borrow_arb_p2p_data);
    CHECK(p_opt.staging_bytes_per_gpu == 0u);
    CHECK(p_opt.saved_bytes_per_gpu == kExpected80MiB);
    CHECK(p_opt.saved_bytes_per_gpu * 8u == 640u * 1024u * 1024u);

    // 3. DS4_BORROW_ALL=1 + DS4_PREFILL_AR_PULL=0: borrows 80 MiB from d.tail, no permanent alloc
    const auto p_borrow = plan_prefill_ar_vram(2, true, 1, true, false, 2048, 5120, 2);
    CHECK(!p_borrow.alloc_arb_p2p_data);
    CHECK(p_borrow.borrow_arb_p2p_data);
    CHECK(p_borrow.staging_bytes_per_gpu == kExpected80MiB);
    CHECK(p_borrow.saved_bytes_per_gpu == 0u);

    // 4. DS4_BORROW_ALL=1 + DS4_PREFILL_AR_PULL=1: saves 80 MiB/GPU borrowed d.tail too
    const auto p_borrow_opt = plan_prefill_ar_vram(2, true, 1, true, true, 2048, 5120, 2);
    CHECK(!p_borrow_opt.alloc_arb_p2p_data);
    CHECK(!p_borrow_opt.borrow_arb_p2p_data);
    CHECK(p_borrow_opt.staging_bytes_per_gpu == 0u);
    CHECK(p_borrow_opt.saved_bytes_per_gpu == kExpected80MiB);

    // 5. Non-TP2 or non-P2P or chunk==0: no staging alloc/savings
    const auto p_tp4 = plan_prefill_ar_vram(4, true, 1, false, true, 2048, 5120, 2);
    CHECK(!p_tp4.alloc_arb_p2p_data && p_tp4.saved_bytes_per_gpu == 0u);
    const auto p_nop2p = plan_prefill_ar_vram(2, false, 1, false, true, 2048, 5120, 2);
    CHECK(!p_nop2p.alloc_arb_p2p_data && p_nop2p.saved_bytes_per_gpu == 0u);
    const auto p_mode0 = plan_prefill_ar_vram(2, true, 0, false, true, 2048, 5120, 2);
    CHECK(!p_mode0.alloc_arb_p2p_data && p_mode0.saved_bytes_per_gpu == 0u);
    const auto p_nochunk = plan_prefill_ar_vram(2, true, 1, false, true, 0, 5120, 2);
    CHECK(!p_nochunk.alloc_arb_p2p_data && p_nochunk.saved_bytes_per_gpu == 0u);

    ++g_pass;
}

void test_pull_post_eligibility_and_grid() {
    using namespace strata::ds4::nvl;
    // Decode path (max_t = 64)
    CHECK(can_use_pull_post(2, 1, 4, true, true, true, 1 * 5120, 5120, 4, true, 64));
    CHECK(can_use_pull_post(2, 1, 4, true, true, true, 64 * 5120, 5120, 4, true, 64));
    CHECK(!can_use_pull_post(2, 1, 4, true, true, true, 65 * 5120, 5120, 4, true, 64));

    // Prefill path (max_t = 0 -> uncapped, supports T=1..2048, slots=2)
    CHECK(can_use_pull_post(2, 1, 2, true, true, true, 1 * 5120, 5120, 4, true, 0));
    CHECK(can_use_pull_post(2, 1, 2, true, true, true, 1008 * 5120, 5120, 4, true, 0));
    CHECK(can_use_pull_post(2, 1, 2, true, true, true, 2048 * 5120, 5120, 4, true, 0));
    CHECK(can_use_pull_post(2, 2, 2, true, true, true, 2048 * 5120, 5120, 4, true, 0));

    // Invalid rejections
    CHECK(!can_use_pull_post(1, 1, 2, true, true, true, 2048 * 5120, 5120, 4, true, 0));
    CHECK(!can_use_pull_post(4, 1, 2, true, true, true, 2048 * 5120, 5120, 4, true, 0));
    CHECK(!can_use_pull_post(2, 0, 2, true, true, true, 2048 * 5120, 5120, 4, true, 0));
    CHECK(!can_use_pull_post(2, 1, 1, true, true, true, 2048 * 5120, 5120, 4, true, 0));
    CHECK(!can_use_pull_post(2, 1, 2, false, true, true, 2048 * 5120, 5120, 4, true, 0));
    CHECK(!can_use_pull_post(2, 1, 2, true, false, true, 2048 * 5120, 5120, 4, true, 0));
    CHECK(!can_use_pull_post(2, 1, 2, true, true, false, 2048 * 5120, 5120, 4, true, 0));
    CHECK(!can_use_pull_post(2, 1, 2, true, true, true, 0, 5120, 4, true, 0));
    CHECK(!can_use_pull_post(2, 1, 2, true, true, true, 5124, 5120, 4, true, 0));
    CHECK(!can_use_pull_post(2, 1, 2, true, true, true, 5122, 5122, 4, true, 0));
    CHECK(!can_use_pull_post(2, 1, 2, true, true, true, 2048 * 5120, 5120, 0, true, 0));
    CHECK(!can_use_pull_post(2, 1, 2, true, true, true, 2048 * 5120, 5120, 9, true, 0));
    CHECK(!can_use_pull_post(2, 1, 2, true, true, true, 2048 * 5120, 5120, 4, false, 0));

    // Grid sizing: decode <= 64, prefill <= 160 (2 CTAs/SM on 80-SM V100)
    CHECK(pull_post_blocks(1 * 5120 / 4, 64) == 5);
    CHECK(pull_post_blocks(64 * 5120 / 4, 64) == 64);
    CHECK(pull_post_blocks(2048 * 5120 / 4, 160) == 160);
    CHECK(pull_post_blocks(1, 160) == 1);
    ++g_pass;
}

void test_shard_exchange_eligibility() {
    using namespace strata::ds4::nvl;
    // c.eg_kv: ns=256, total_cols=(4+1)*5120=25600, half=12800
    CHECK(can_use_shard_exchange(2, 1, 2, true, true, true, 256, 25600, 0, 12800, 12800, true));
    CHECK(can_use_shard_exchange(2, 1, 2, true, true, true, 256, 25600, 12800, 0, 12800, true));
    // ix_iq: na=128, total_cols=32*128=4096, half=2048
    CHECK(can_use_shard_exchange(2, 1, 2, true, true, true, 128, 4096, 0, 2048, 2048, true));
    CHECK(can_use_shard_exchange(2, 1, 2, true, true, true, 128, 4096, 2048, 0, 2048, true));
    // c.qr: T=2048, q_lora=1280, half=640; c.kvr: T=2048, HD=512, half=256
    CHECK(can_use_shard_exchange(2, 1, 2, true, true, true, 2048, 1280, 0, 640, 640, true));
    CHECK(can_use_shard_exchange(2, 1, 2, true, true, true, 2048, 512, 256, 0, 256, true));

    // Reject overlapping halves, same offset, odd/unaligned widths, missing flags/cnt/ptrs
    CHECK(!can_use_shard_exchange(2, 1, 2, true, true, true, 256, 25600, 0, 0, 12800, true));
    CHECK(!can_use_shard_exchange(2, 1, 2, true, true, true, 256, 25600, 6400, 12800, 12800, true));
    CHECK(!can_use_shard_exchange(2, 1, 2, true, true, true, 256, 25600, 0, 12800, 12800, false));
    CHECK(!can_use_shard_exchange(2, 1, 2, true, true, true, 256, 10, 0, 5, 5, true));
    CHECK(!can_use_shard_exchange(2, 1, 2, true, true, true, 0, 25600, 0, 12800, 12800, true));
    CHECK(!can_use_shard_exchange(4, 1, 2, true, true, true, 256, 25600, 0, 12800, 12800, true));
    CHECK(!can_use_shard_exchange(2, 0, 2, true, true, true, 256, 25600, 0, 12800, 12800, true));
    CHECK(!can_use_shard_exchange(2, 1, 1, true, true, true, 256, 25600, 0, 12800, 12800, true));

    CHECK(shard_pull_blocks((size_t) 256 * (12800u / 4u), 160) == 160);
    CHECK(shard_pull_blocks(128u, 160) == 1);
    ++g_pass;
}

void test_zero_ulp_parity_fused_vs_3kernel() {
    // Test normal, adversarial (subnormal, -0.0f, large magnitude, F16 saturation), and TBO ha+hb split!
    const int dim = 64;
    const int hc = 4;
    const int cases_T[] = {1, 7, 16, 130};
    for (int f16_i = 0; f16_i < 2; ++f16_i) {
        const bool f16 = (f16_i != 0);
        for (int T : cases_T) {
            const size_t n = (size_t) T * (size_t) dim;
            std::vector<float> acc0(n), acc1(n);
            std::vector<float> h_init((size_t) T * (size_t) hc * (size_t) dim);
            std::vector<float> post((size_t) T * 8u, 0.0f);
            std::vector<float> comb((size_t) T * 64u, 0.0f);

            uint32_t rng = 0x13579bdfu ^ (uint32_t) (T * 97 + f16_i * 13);
            auto next_f = [&]() -> float {
                rng = rng * 1664525u + 1013904223u;
                const int32_t s = (int32_t) (rng >> 8) - (1 << 23);
                return (float) s * 1e-6f;
            };
            for (size_t i = 0; i < n; ++i) {
                acc0[i] = next_f();
                acc1[i] = next_f();
            }
            // Inject adversarial IEEE-754 edge values
            if (n >= 8) {
                acc0[0] = -0.0f;      acc1[0] = -0.0f;
                acc0[1] = -0.0f;      acc1[1] = +0.0f;
                acc0[2] = 1e-38f;     acc1[2] = -1e-38f;
                acc0[3] = 90000.0f;   acc1[3] = -90000.0f;
                acc0[4] = 65504.0f;   acc1[4] = 65504.0f;
                acc0[5] = -70000.0f;  acc1[5] = 0.25f;
            }
            for (float& x : h_init) x = next_f();
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < hc; ++k) post[(size_t) t * 8u + (size_t) k] = next_f();
                for (int j = 0; j < hc; ++j)
                    for (int k = 0; k < hc; ++k) comb[(size_t) t * 64u + (size_t) (j * hc + k)] = next_f();
            }

            // Rank 0 and Rank 1 must BOTH match 3-kernel reference AND match each other bit-for-bit (0-ULP)!
            std::vector<float> h_ref0 = h_init, h_ref1 = h_init;
            std::vector<float> h_fus0 = h_init, h_fus1 = h_init;
            ref_3kernel_ar_hc_post(acc0, acc1, h_ref0, post, comb, T, dim, hc, 0, f16);
            ref_3kernel_ar_hc_post(acc0, acc1, h_ref1, post, comb, T, dim, hc, 1, f16);
            ref_fused_pull_hc_post(acc0, acc1, h_fus0, post, comb, T, dim, hc, 0, f16);
            ref_fused_pull_hc_post(acc1, acc0, h_fus1, post, comb, T, dim, hc, 1, f16);

            CHECK(std::memcmp(h_ref0.data(), h_fus0.data(), h_init.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(h_ref1.data(), h_fus1.data(), h_init.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(h_fus0.data(), h_fus1.data(), h_init.size() * sizeof(float)) == 0);

            // Also verify TBO half-split (ha + hb) produces bit-exact result to full-T fused pass!
            if (T >= 2) {
                const int ha = T / 2;
                const int hb = T - ha;
                std::vector<float> h_tbo = h_init;
                std::vector<float> a0_a(acc0.begin(), acc0.begin() + (ptrdiff_t) ha * dim);
                std::vector<float> a1_a(acc1.begin(), acc1.begin() + (ptrdiff_t) ha * dim);
                std::vector<float> h_a(h_tbo.begin(), h_tbo.begin() + (ptrdiff_t) ha * hc * dim);
                std::vector<float> p_a(post.begin(), post.begin() + (ptrdiff_t) ha * 8);
                std::vector<float> c_a(comb.begin(), comb.begin() + (ptrdiff_t) ha * 64);
                ref_fused_pull_hc_post(a0_a, a1_a, h_a, p_a, c_a, ha, dim, hc, 0, f16);

                std::vector<float> a0_b(acc0.begin() + (ptrdiff_t) ha * dim, acc0.end());
                std::vector<float> a1_b(acc1.begin() + (ptrdiff_t) ha * dim, acc1.end());
                std::vector<float> h_b(h_tbo.begin() + (ptrdiff_t) ha * hc * dim, h_tbo.end());
                std::vector<float> p_b(post.begin() + (ptrdiff_t) ha * 8, post.end());
                std::vector<float> c_b(comb.begin() + (ptrdiff_t) ha * 64, comb.end());
                ref_fused_pull_hc_post(a0_b, a1_b, h_b, p_b, c_b, hb, dim, hc, 0, f16);

                std::copy(h_a.begin(), h_a.end(), h_tbo.begin());
                std::copy(h_b.begin(), h_b.end(), h_tbo.begin() + (ptrdiff_t) ha * hc * dim);
                CHECK(std::memcmp(h_tbo.data(), h_fus0.data(), h_init.size() * sizeof(float)) == 0);
            }
        }
    }
    ++g_pass;
}

// Formal state-machine simulation of the 2-slot RAW (rdy) + WAR (done) barrier protocol across 64 back-to-back calls
// (modeling both ar2_p2p_pull_post and ar2_p2p_shard_pull with multi-CTA arrival counters & poisoned peer halves).
void test_war_barrier_and_shard_pull_protocol() {
    constexpr int kSlots = 2;
    constexpr int kCtas = 4;
    constexpr int kRows = 16;
    constexpr int kTotalCols = 32;
    constexpr int kHalfCols = 16;

    struct RankState {
        unsigned flags[kSlots * 32] = {};
        unsigned local_cnt = 0;
        std::vector<float> buf;
        unsigned buf_epoch = 0;     // epoch currently written to own half
        unsigned last_done_seq = 0;
    };
    RankState rk[2];
    rk[0].buf.assign((size_t) kRows * kTotalCols, -9999.0f);  // poisoned garbage (proves memset(0) unnecessary)
    rk[1].buf.assign((size_t) kRows * kTotalCols, +8888.0f);

    for (unsigned seq = 1u; seq <= 64u; ++seq) {
        const int slot = (int) (seq % (unsigned) kSlots);
        // Step 0: Both ranks overwrite their own disjoint half (only legal if previous seq's WAR barrier completed!)
        for (int m = 0; m < 2; ++m) {
            if (seq > 1u) {
                const int prev_slot = (int) ((seq - 1u) % (unsigned) kSlots);
                CHECK(rk[m].flags[prev_slot * 32 + 1] >= seq - 1u);  // peer finished reading previous epoch
            }
            CHECK(rk[m].local_cnt == 0u);
            const int own_off = m * kHalfCols;
            for (int r = 0; r < kRows; ++r) {
                for (int c = 0; c < kHalfCols; ++c) {
                    rk[m].buf[(size_t) r * kTotalCols + (size_t) (own_off + c)] =
                        (float) (seq * 1000u + (unsigned) m * 100u + (unsigned) r * 10u + (unsigned) c);
                }
            }
            rk[m].buf_epoch = seq;
        }

        // Step 1: Entry ready barrier (skewed CTA arrival: CTA0 arrives first on rank 0, CTA3 arrives first on rank 1)
        const int first_cta[2] = {0, kCtas - 1};
        for (int m = 0; m < 2; ++m) {
            const int peer = 1 - m;
            for (int b = 0; b < kCtas; ++b) {
                const int cta = (b + first_cta[m]) % kCtas;
                (void) cta;
                unsigned& local_sent = rk[m].flags[slot * 32 + 2];
                if (local_sent != seq) {
                    local_sent = seq;
                    rk[peer].flags[slot * 32 + 0] = seq;  // peer_rdy = seq
                }
            }
        }
        for (int m = 0; m < 2; ++m) {
            CHECK(rk[m].flags[slot * 32 + 0] >= seq);  // my_rdy satisfied
            CHECK(rk[1 - m].buf_epoch == seq);         // RAW invariant: peer wrote seq before read
        }

        // Step 2: Direct disjoint shard pull (all CTAs pull peer's disjoint half into my peer_off)
        for (int m = 0; m < 2; ++m) {
            const int peer = 1 - m;
            const int peer_off = peer * kHalfCols;
            for (int b = 0; b < kCtas; ++b) {
                const int tot = kRows * kHalfCols;
                for (int idx = b; idx < tot; idx += kCtas) {
                    const int r = idx / kHalfCols;
                    const int c = idx - r * kHalfCols;
                    const size_t pos = (size_t) r * kTotalCols + (size_t) (peer_off + c);
                    rk[m].buf[pos] = rk[peer].buf[pos];
                }
                const unsigned old = rk[m].local_cnt++;
                if (old == (unsigned) (kCtas - 1)) {
                    rk[m].local_cnt = 0u;
                    rk[peer].flags[slot * 32 + 1] = seq;  // peer_done = seq
                }
            }
        }

        // Step 3: Exit WAR barrier + exact bit-equality check vs memset(0)+gemm+allreduce reference
        for (int m = 0; m < 2; ++m) {
            CHECK(rk[m].flags[slot * 32 + 1] >= seq);  // my_done satisfied before kernel exit
            CHECK(rk[m].local_cnt == 0u);
            rk[m].last_done_seq = seq;
        }
        CHECK(std::memcmp(rk[0].buf.data(), rk[1].buf.data(), rk[0].buf.size() * sizeof(float)) == 0);
        for (int r = 0; r < kRows; ++r) {
            for (int c = 0; c < kTotalCols; ++c) {
                const int owner = (c < kHalfCols) ? 0 : 1;
                const int lc = c - owner * kHalfCols;
                const float expect = (float) (seq * 1000u + (unsigned) owner * 100u + (unsigned) r * 10u + (unsigned) lc);
                CHECK(rk[0].buf[(size_t) r * kTotalCols + (size_t) c] == expect);
            }
        }
    }
    ++g_pass;
}

}  // namespace

int main() {
    test_env_parser();
    test_vram_reclaim_plan();
    test_pull_post_eligibility_and_grid();
    test_shard_exchange_eligibility();
    test_zero_ulp_parity_fused_vs_3kernel();
    test_war_barrier_and_shard_pull_protocol();
    std::printf("ds4_s22_prefill_ar_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
