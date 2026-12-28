// Wave S29 pure-CPU unit tests:
//   1. fp16_handoff_layout() exact 256-byte alignment & 2.00x bandwidth reduction at T=2048, hc=4, dim=5120
//   2. Producer/consumer symmetry of can_use_fp16_handoff() across 2-pass, 1-pass (missing consumer stage), MemOps=1, and disabled modes
//   3. IEEE-754 FP16 + per-row FP32 absmax scale round-trip accuracy across wide mHC dynamic ranges (1e-5 .. 50000.0 + zero row)
#include "ds4_handoff_s21.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::ds4::handoff_s21;

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

// Software IEEE-754 float32 <-> float16 round-to-nearest-even for pure-CPU test verification
static uint16_t f32_to_f16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7bffu);
    uint32_t h = sign | ((uint32_t) exp << 10) | (mant >> 13);
    if ((mant & 0x1fffu) > 0x1000u || ((mant & 0x1fffu) == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) h;
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) {
        u = sign;
    } else {
        u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

static void test_layout_and_symmetry() {
    const auto lay = fp16_handoff_layout(2048, 4, 5120);
    const size_t fp32_bytes = (size_t) 2048 * 4 * 5120 * 4;
    CHECK(lay.n_rows == 8192u, "n_rows = 2048 * 4");
    CHECK(lay.fp16_bytes == 83886080u, "fp16_bytes = 80 MiB exact");
    CHECK((lay.scale_off & 255u) == 0u, "scale_off 256-byte aligned");
    CHECK((lay.total_bytes & 255u) == 0u, "total_bytes 256-byte aligned");
    CHECK(lay.total_bytes * 2u < fp32_bytes + (1u << 20), "packed handoff cuts traffic by ~2.00x");

    const size_t tail = 4u << 20;
    CHECK(can_use_fp16_handoff(true, false, true, true, true, fp32_bytes + tail, true, fp32_bytes + tail, 2048, 4, 5120, tail),
          "eligible on 2-pass WS2 MemOps=0 with put_stage on both producer and consumer");
    CHECK(!can_use_fp16_handoff(false, false, true, true, true, fp32_bytes + tail, true, fp32_bytes + tail, 2048, 4, 5120, tail),
          "disabled when env_on=false");
    CHECK(!can_use_fp16_handoff(true, true, true, true, true, fp32_bytes + tail, true, fp32_bytes + tail, 2048, 4, 5120, tail),
          "disabled when stream_memops_active=true");
    CHECK(!can_use_fp16_handoff(true, false, true, true, true, fp32_bytes + tail, false, 0u, 2048, 4, 5120, tail),
          "safely falls back to FP32 if 1-pass final stage has no consumer put_stage");
}

static void test_fp16_scaled_precision() {
    const std::vector<float> scales_to_test = {0.0f, 1e-5f, 1.0f, 150.0f, 50000.0f};
    const int dim = 5120;
    for (float peak : scales_to_test) {
        std::vector<float> row((size_t) dim, 0.0f);
        float amax = 0.0f;
        for (int j = 0; j < dim; ++j) {
            float v = peak * std::sin((float) j * 0.013f + 0.25f);
            if (j == 137) v = -peak;
            row[(size_t) j] = v;
            amax = std::max(amax, std::fabs(v));
        }
        const float sc = (amax > 0.0f) ? (amax / 65504.0f) : 1.0f;
        const float inv_s = (amax > 0.0f) ? (65504.0f / amax) : 0.0f;
        double max_rel = 0.0;
        for (int j = 0; j < dim; ++j) {
            const uint16_t h = f32_to_f16(row[(size_t) j] * inv_s);
            const float rec = f16_to_f32(h) * sc;
            CHECK(std::isfinite(rec), "reconstructed value must be finite");
            if (amax > 0.0f) {
                const double rel = std::fabs((double) rec - (double) row[(size_t) j]) / (double) amax;
                if (rel > max_rel) max_rel = rel;
            } else {
                CHECK(rec == 0.0f, "all-zero row must reconstruct to exact 0.0f");
            }
        }
        CHECK(max_rel < 5e-4, "max relative error vs row amax must stay < 5e-4 across 1e-5..50000 range");
    }
}

int main() {
    test_layout_and_symmetry();
    test_fp16_scaled_precision();
    if (g_fail == 0) {
        std::printf("ds4_s29_handoff_fp16_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
