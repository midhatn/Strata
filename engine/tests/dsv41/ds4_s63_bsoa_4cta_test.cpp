// Wave S63 pure-CPU unit test:
//   Verifies Volta sm_70 4-CTA/SM SMEM & register budget for kIQ1_S/kIQ1_M BM=64 vs kIQ2_S 3-CTA.
#include "ds4_s63_bsoa_4cta.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s63;

    // kIQ1_S / kIQ1_M BM=64: LUT 4096 + 2 * 64 * 72 * 2 (18432) + s_idx 256 = 22784 B
    constexpr size_t IQ1_SMEM = 4096u + 2u * 64u * 72u * 2u + 256u;
    // kIQ2_S BM=64: LUT 8192 + 18432 + 256 = 26880 B
    constexpr size_t IQ2S_SMEM = 8192u + 2u * 64u * 72u * 2u + 256u;

    CHECK(smem_fits_4cta_volta(IQ1_SMEM),   "kIQ1_S/kIQ1_M BM=64 (22,784 B) fits 4 CTAs/SM on 96 KiB Volta!");
    CHECK(!smem_fits_4cta_volta(IQ2S_SMEM), "kIQ2_S BM=64 (26,880 B) exceeds 4 CTAs/SM -> stays 3-CTA");
    CHECK(!bsoa_bm64_4cta_from_env(nullptr) && bsoa_bm64_4cta_from_env("1"), "DS4_BSOA_BM64_4CTA opt-in policy");

    if (g_fail == 0) {
        std::printf("ds4_s63_bsoa_4cta_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
