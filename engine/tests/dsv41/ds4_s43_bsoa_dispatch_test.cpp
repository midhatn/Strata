// Wave S43 pure-CPU unit test: Volta SM70 Block-SoA BM=16 HMMA.884 & Split-K Bucket 1 dispatch predicates.
#include "ds4_bsoa_s43.hpp"
#include "ds4_head_s32.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s43;

    // Default BM=16 threshold is 16 (activates at 64-agent T=16, 128-agent T=32, 192-agent T=48, 256-agent T=64)
    CHECK(bsoa_m16_min_from_env(nullptr) == 16, "default BM=16 min is 16");
    CHECK(bsoa_m16_min_from_env("0") == 1000000, "env 0 disables BM=16");
    CHECK(bsoa_m16_min_from_env("4") == 9, "clamps floor to 9 (Bucket 3 r>=9)");
    CHECK(bsoa_m16_min_from_env("48") == 48, "env override 48 respected");

    CHECK(!should_use_bsoa_m16(8, 16), "T=8 skips BM=16");
    CHECK(should_use_bsoa_m16(16, 16), "T=16 (64 agents) enables BM=16 HMMA.884");
    CHECK(should_use_bsoa_m16(32, 16), "T=32 (128 agents) enables BM=16 HMMA.884");
    CHECK(!should_use_bsoa_m16(32, 48), "old threshold 48 skipped T=32");

    // Bucket 1 Split-K retained at ne_max>32 by default (eliminates 12-warp no-Split-K drop at BS=64)
    CHECK(bsoa_bkt1_splitk_from_env(nullptr), "default Bucket 1 Split-K always on");
    CHECK(!bsoa_bkt1_splitk_from_env("0"), "env 0 disables Split-K at ne_max>32");
    CHECK(should_use_bkt1_splitk(64, true), "Split-K active at T=64 when enabled");
    CHECK(!should_use_bkt1_splitk(64, false), "Split-K off at T=64 when disabled");
    CHECK(should_use_bkt1_splitk(32, false), "Split-K still active at T<=32");

    // Q5_K LM head WMMA floor lowered from 24 -> 16
    CHECK(q5k_wmma_min_t_from_env(nullptr) == 16, "default Q5_K WMMA min_t is 16");
    CHECK(q5k_wmma_min_t_from_env("24") == 24, "env override 24 respected");
    CHECK(strata::ds4::s32::head_single_read_per(4, 13, 16, 64, 8, true, 16, true, 7, 4, 13, 3, 1) == 64,
          "Q5_K LM head routes T=16..64 in single WMMA pass");

    if (g_fail == 0) {
        std::printf("ds4_s43_bsoa_dispatch_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
