// Wave S58 pure-CPU unit test:
//   Verifies Pair-0 Asymmetric TP=2 FFN Modes 1/2/3 (55.6%, 66.7%, 61.1% hybrid) and
//   Asymmetric Attention Heads / wo_a groups (DS4_PAIR0_ASYM_HEADS=0|1|2 -> 4:4, 5:3, 6:2).
#include "ds4_pipe_s17.cuh"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s17;

    // 1. FFN Modes 1, 2, 3 across 8 Pair-0 layers (g.ff = 2304, QK_K = 256)
    for (int mode = 1; mode <= 3; ++mode) {
        int tot0 = 0, tot1 = 0;
        for (int il = 0; il < 8; ++il) {
            int o0 = -1, n0 = -1, o1 = -1, n1 = -1;
            CHECK(pair0_asym_ffn_slice(2304, 2, 0, 0, 256, mode, o0, n0, il), "m=0 slice ok");
            CHECK(pair0_asym_ffn_slice(2304, 2, 0, 1, 256, mode, o1, n1, il), "m=1 slice ok");
            CHECK(o0 == 0 && o1 == n0 && n0 + n1 == 2304, "exact full FFN cover");
            CHECK((n0 % 256) == 0 && (n1 % 256) == 0, "exact QK_K=256 block alignment");
            tot0 += n0;
            tot1 += n1;
        }
        const double pct0 = 100.0 * (double) tot0 / (double) (tot0 + tot1);
        std::printf("Mode %d -> GPU0=%.1f%% / GPU1=%.1f%%\n", mode, pct0, 100.0 - pct0);
        if (mode == 1) CHECK(tot0 == 8 * 1280 && tot1 == 8 * 1024, "Mode 1 = 1280/1024");
        if (mode == 2) CHECK(tot0 == 8 * 1536 && tot1 == 8 * 768,  "Mode 2 = 1536/768");
        if (mode == 3) CHECK(tot0 == 4 * 1536 + 4 * 1280 && tot1 == 4 * 768 + 4 * 1024, "Mode 3 = 61.1%/38.9% hybrid");
    }
    // Non-Pair-0 must stay untouched
    int dummy_o = 0, dummy_n = 0;
    CHECK(!pair0_asym_ffn_slice(2304, 2, 1, 0, 256, 3, dummy_o, dummy_n, 0), "Pair 1 untouched");

    // 2. Asymmetric Attention Heads / wo_a groups
    CHECK(pair0_asym_og0(8, 2, 0, false, 0) == -1, "mode 0 inactive");
    CHECK(pair0_asym_og0(8, 2, 0, false, 1) == 5,  "mode 1 -> 5:3 (40:24 heads, 62.5%:37.5%)");
    CHECK(pair0_asym_og0(8, 2, 0, false, 2) == 6,  "mode 2 -> 6:2 (48:16 heads, 75.0%:25.0%)");
    CHECK(pair0_asym_og0(8, 2, 1, false, 1) == -1, "Pair 1 heads untouched");
    CHECK(pair0_asym_og0(8, 2, 0, true,  1) == -1, "MTP/DSpark untouched");

    if (g_fail == 0) {
        std::printf("ds4_s58_pair0_asym_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
