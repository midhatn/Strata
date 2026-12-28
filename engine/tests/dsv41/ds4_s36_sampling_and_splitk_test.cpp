// Wave S36 pure-CPU unit test: Single-Sync Sampling & 1CatRT #2324 SM70 Split-K=8 policy.
#include "ds4_sample_s36.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s36;

    // 1. 1CatRT #2324 SM70 Split-K=8 for short grids (wkv_a n=576 -> 9 tiles, router n=384 -> 6 tiles)
    CHECK(sm70_wmma_split_k(9, 20, 40, 80) == 8, "wkv_a (9 tiles, k=5120 -> 20 Q5_K blks) uses sk=8 (72/80 V100 SMs!)");
    CHECK(sm70_wmma_split_k(6, 40, 60, 119) == 8, "router (6 tiles, Q8_0 40 blks) uses sk=8 (48/80 V100 SMs!)");
    CHECK(sm70_wmma_split_k(16, 20, 40, 80) == 8, "16 tiles uses sk=8 (128 CTAs)");
    // Clamped to nblk when k is small
    CHECK(sm70_wmma_split_k(4, 4, 40, 80) == 4, "sk clamped to nblk=4");
    // Medium & large grids preserve existing sk=4 / sk=2 / sk=1 schedule
    CHECK(sm70_wmma_split_k(24, 20, 40, 80) == 4, "wq_a (24 tiles) stays sk=4 (96 CTAs)");
    CHECK(sm70_wmma_split_k(64, 20, 40, 80) == 2, "64 tiles stays sk=2 (128 CTAs)");
    CHECK(sm70_wmma_split_k(1010, 20, 40, 80) == 1, "LM head (1010 tiles) stays sk=1 (0 atomic overhead)");

    // 2. Single-sync sampling default ON
    CHECK(single_sync_sample_enabled(), "DS4_SINGLE_SYNC_SAMPLE defaults ON");

    if (g_fail == 0) {
        std::printf("ds4_s36_sampling_and_splitk_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
