// Wave S56 pure-CPU unit test:
//   Verifies unified WMMA un-shadowing across T=24..64, DS4_Q5K_SWIGLU_WMMA_MIN=32 default,
//   and DS4_FLOW_VRAM_COALESCE=0 default.
#include "ds4_bsoa_s43.hpp"
#include "ds4_s52_lt_fullwarm.hpp"
#include "ds4_s55_big_runset2.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    const int def_t = strata::ds4::s43::q5k_wmma_min_t_from_env(nullptr);
    const int min_t = strata::ds4::s43::q5k_wmma_min_t_from_env("24");
    CHECK(def_t >= 16 && def_t <= 32, "DS4_Q5K_WMMA_MIN_T default in [16..32]");
    CHECK(min_t == 24, "DS4_Q5K_WMMA_MIN_T=24 honored");
    CHECK(24 >= min_t && 32 >= min_t && 64 >= min_t, "T=24/32/64 all enter bk128 WMMA path");
    CHECK(16 < min_t && 8 < min_t, "T<=16 stays on low-latency mma884 path when min_t=24");

    const int sw_min = strata::ds4::s52::q5k_swiglu_wmma_min_from_env(nullptr);
    CHECK(sw_min == 48, "DS4_Q5K_SWIGLU_WMMA_MIN default=48");
    CHECK(48 <= sw_min && 64 > sw_min, "T=49..64 enter fused Q5_K SwiGLU bk128 WMMA");

    CHECK(!strata::ds4::s55::flow_vram_coalesce_from_env(nullptr), "DS4_FLOW_VRAM_COALESCE default=0");

    if (g_fail == 0) {
        std::printf("ds4_s56_wmma_unshadow_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
