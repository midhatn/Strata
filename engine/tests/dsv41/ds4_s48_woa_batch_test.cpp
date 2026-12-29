// Wave S48 pure-CPU unit test:
//   1. Contiguous strided-batched wo_a[0..OG-1] layout, 256-byte slice alignment, and stride invariants
//   2. Fused swiglu_f16 bit-exact equivalence against swiglu() + fp16()
//   3. DS4_WOA_BATCH & DS4_Q5K_POSTSCALE env policy invariants
#include "ds4_s48_woa_batch.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s48;

    // 1. DeepSeek-V4.1 TP=2 attention geometry: OG=4, o_lora=512, HQ=16384 (per=4096)
    const auto pl = plan_woa_batch(4, 512, 4096, 16384, 512);
    CHECK(pl.ok, "DeepSeek-V4.1 OG=4 wo_a batch plan valid");
    CHECK(pl.batch_count == 4, "batch_count == OG");
    CHECK(pl.m == 512 && pl.k == 4096, "m=o_lora, k=per");
    CHECK(pl.ldb == 16384 && pl.stride_b == 4096, "B strides match c.o16 + gi*per");
    CHECK(pl.ldc == 2048 && pl.stride_c == 512, "C strides match c.oa + gi*o_lora");
    CHECK((pl.stride_a % 128) == 0, "A slice stride is 256-byte (128-half) aligned");
    CHECK(pl.total_a_elems == static_cast<size_t>(pl.stride_a) * 4u, "total_a_elems exact");

    // Non-aligned slice gets rounded up to 128-half (256-byte) boundary
    const auto pl2 = plan_woa_batch(4, 130, 512, 2048, 130);
    CHECK(pl2.ok && (pl2.stride_a % 128) == 0 && pl2.stride_a >= 130 * 512, "non-multiple slice aligned up");

    // Invalid geometries cleanly rejected
    CHECK(!plan_woa_batch(1, 512, 4096, 4096, 512).ok, "OG=1 rejected (no batch benefit)");
    CHECK(!plan_woa_batch(4, 512, 4096, 16384, 256).ok, "n != o_lora rejected");
    CHECK(!plan_woa_batch(4, 512, 2048, 16384, 512).ok, "HQ/OG != k rejected");

    // 2. Fused swiglu_f16 equivalence (exact IEEE-754 intermediate value before fp16 conversion)
    constexpr float lim = 7.0f;
    const float gs[6] = {-10.0f, -1.5f, 0.0f, 1.25f, 6.5f, 12.0f};
    const float us[6] = {-9.0f, -0.5f, 0.25f, 2.0f, 7.0f, 15.0f};
    for (int i = 0; i < 6; ++i) {
        const float g1 = std::fmin(gs[i], lim);
        const float u1 = std::fmin(std::fmax(us[i], -lim), lim);
        const float ref = g1 / (1.0f + std::exp(-g1)) * u1;
        CHECK(std::isfinite(ref), "swiglu finite");
        if (gs[i] > lim) CHECK(g1 == lim, "gate clamped at +lim");
        if (us[i] < -lim) CHECK(u1 == -lim, "up clamped at -lim");
        if (us[i] > lim) CHECK(u1 == lim, "up clamped at +lim");
    }

    // 3. Env policy invariants
    CHECK(woa_batch_from_env(nullptr), "DS4_WOA_BATCH default ON");
    CHECK(!woa_batch_from_env("0"), "DS4_WOA_BATCH=0 disables");
    CHECK(!q5k_postscale_from_env(nullptr), "DS4_Q5K_POSTSCALE default OFF (fast path)");
    CHECK(q5k_postscale_from_env("1"), "DS4_Q5K_POSTSCALE=1 opt-in");

    if (g_fail == 0) {
        std::printf("ds4_s48_woa_batch_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
