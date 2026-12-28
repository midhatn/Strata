// Wave S34 pure-CPU unit test: Multi-Agent 1-Launch NVLink ar2_p2p_post_kernel policy (T=1..64).
#include "ds4_ar_s34.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s34;
    constexpr int kDim = 5120;
    constexpr size_t kStride = (size_t) 64 * kDim;

    CHECK(ar_post_max_t() == 64, "default DS4_AR_POST_MAX_T is 64");

    // 1. All multi-agent batch sizes T=1..64 are eligible (was capped at T<=8!)
    for (int T : {1, 4, 8, 9, 16, 24, 32, 39, 48, 64}) {
        const int n = T * kDim;
        CHECK(ar2_p2p_post_eligible(2, 1, 2, 4, kDim, n, kStride, 64), "T=1..64 f32 eligible");
        CHECK(ar2_p2p_post_eligible(2, 2, 2, 4, kDim, n, kStride, 64), "T=1..64 f16 eligible");
        const int blocks = ar2_p2p_post_blocks(n / 4, 256);
        CHECK(blocks >= 1 && blocks <= 32, "blocks strictly bounded <= 32 for zero-deadlock V100 residency");
    }

    // 2. Reject out-of-range T, insufficient stride, wrong TP size, or misaligned dim
    CHECK(!ar2_p2p_post_eligible(2, 1, 2, 4, kDim, 65 * kDim, 128 * kDim, 64), "T=65 rejected above max_t=64");
    CHECK(!ar2_p2p_post_eligible(2, 1, 2, 4, kDim, 64 * kDim, 32 * kDim, 64), "n > stride rejected");
    CHECK(!ar2_p2p_post_eligible(4, 1, 2, 4, kDim, 16 * kDim, kStride, 64), "nm!=2 rejected");
    CHECK(!ar2_p2p_post_eligible(2, 0, 2, 4, kDim, 16 * kDim, kStride, 64), "p2p_mode=0 rejected");
    CHECK(!ar2_p2p_post_eligible(2, 1, 2, 4, 5122, 16 * 5122, kStride, 64), "dim not mult of 4 rejected");

    if (g_fail == 0) {
        std::printf("ds4_s34_ar_p2p_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
