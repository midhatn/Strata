// Wave S49 pure-CPU unit test:
//   1. DS4_FINISH_F16_FUSION & DS4_WOA_F16_OUT env policies
//   2. rows_f16_f4 16B/8B alignment & modulo-4 eligibility invariants
#include "ds4_s49_hbm_fusion.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s49;

    CHECK(finish_f16_fusion_from_env(nullptr), "DS4_FINISH_F16_FUSION default ON");
    CHECK(!finish_f16_fusion_from_env("0"), "DS4_FINISH_F16_FUSION=0 disables");
    CHECK(woa_f16_out_from_env(nullptr), "DS4_WOA_F16_OUT default ON");
    CHECK(!woa_f16_out_from_env("0"), "DS4_WOA_F16_OUT=0 disables");

    CHECK(rows_f16_f4_eligible(5120, 5120, 0x10000u, 0x20008u), "5120 aligned eligible");
    CHECK(rows_f16_f4_eligible(1536, 1536, 0x10000u, 0x20000u), "1536 aligned eligible");
    CHECK(!rows_f16_f4_eligible(5122, 5122, 0x10000u, 0x20000u), "non-mod4 rejected");
    CHECK(!rows_f16_f4_eligible(5120, 5120, 0x10004u, 0x20000u), "unaligned x rejected");
    CHECK(!rows_f16_f4_eligible(5120, 5120, 0x10000u, 0x20002u), "unaligned out rejected");

    if (g_fail == 0) {
        std::printf("ds4_s49_hbm_fusion_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
