// Wave S51 pure-CPU unit test:
//   1. Reusable cuBLASLt row-count gating (accepts C=2048, A=256, pow2>=64; rejects one-off tail lengths!)
//   2. DS4_LT_PREWARM & DS4_LT_REUSABLE_ONLY env policies
#include "ds4_s51_lt_prewarm.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s51;

    constexpr int C = 2048, A = 256;
    CHECK(is_reusable_lt_rows(2048, C, A), "full chunk C=2048 reusable");
    CHECK(is_reusable_lt_rows(256, C, A), "slab A=256 reusable");
    CHECK(is_reusable_lt_rows(1024, C, A), "pow2 1024 reusable");
    CHECK(is_reusable_lt_rows(512, C, A), "pow2 512 reusable");
    CHECK(is_reusable_lt_rows(128, C, A), "pow2 128 reusable");
    CHECK(is_reusable_lt_rows(64, C, A), "pow2 64 reusable");
    CHECK(!is_reusable_lt_rows(16, C, A), "<32 rejected");
    CHECK(!is_reusable_lt_rows(543, C, A), "one-off tail 543 skipped (0 ms stall!)");
    CHECK(!is_reusable_lt_rows(1521, C, A), "one-off tail 1521 skipped (0 ms stall!)");
    CHECK(!is_reusable_lt_rows(1987, C, A), "one-off tail 1987 skipped (0 ms stall!)");
    CHECK(!is_reusable_lt_rows(317, C, A), "one-off tail 317 skipped (0 ms stall!)");

    CHECK(lt_prewarm_from_env(nullptr) && !lt_prewarm_from_env("0"), "DS4_LT_PREWARM policy");
    CHECK(lt_reusable_only_from_env(nullptr) && !lt_reusable_only_from_env("0"), "DS4_LT_REUSABLE_ONLY policy");

    if (g_fail == 0) {
        std::printf("ds4_s51_lt_prewarm_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
