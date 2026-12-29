// Wave S52 pure-CPU unit test:
//   1. Bounded 88 MiB all-8-GPU prewarm layout (16 MiB Split-K ws + 44 MiB in + 28 MiB out)
//   2. DeepSeek-V4.1 shape eligibility (wq_b 16384x1280, [s1;s3] 2304x5120, sliced eg_wkv fit; full 314MB eg_wkv rejected!)
//   3. DS4_Q5K_SWIGLU_WMMA_MIN policy
#include "ds4_s52_lt_fullwarm.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s52;

    CHECK(kPrewarmTotalBytes == (88u << 20), "total transient scratch strictly 88 MiB (<= 175 MiB free on all 8 GPUs!)");
    CHECK(prewarm_shape_fits(16384, 256, 1280, 1280, 16384), "wq_b TP=2 slab fits (41.94 MiB w, 16.78 MiB y)");
    CHECK(prewarm_shape_fits(2304, 2048, 5120, 5120, 2304), "[s1; s3] TP=2 chunk fits (23.59 MiB w, 18.87 MiB y)");
    CHECK(prewarm_shape_fits(1280, 2048, 5120, 5120, 1280), "wq_a chunk fits");
    CHECK(prewarm_shape_fits(512, 2048, 5120, 5120, 512), "wkv/c_wkv/c_wgate chunk fits");
    CHECK(prewarm_shape_fits(1280, 256, 6144, 6144, 25600), "sliced eg_wkv slab fits (15.7 MiB w, 26.2 MiB y)");
    CHECK(!prewarm_shape_fits(25600, 256, 6144, 6144, 25600), "unsliced 314 MiB full eg_wkv rejected (prevents 6/8-GPU OOM!)");

    CHECK(q5k_swiglu_wmma_min_from_env(nullptr) == 128, "DS4_Q5K_SWIGLU_WMMA_MIN default=128");
    CHECK(q5k_swiglu_wmma_min_from_env("48") == 48, "DS4_Q5K_SWIGLU_WMMA_MIN=48");

    if (g_fail == 0) {
        std::printf("ds4_s52_lt_fullwarm_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
