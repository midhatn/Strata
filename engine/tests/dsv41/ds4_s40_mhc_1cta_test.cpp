// Wave S40 pure-CPU unit test: Single-Read 1-CTA/Token mHC Mix & Mix-Split dispatch policy.
#include "ds4_mhc_s40.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s40;

    // Small T=1..23 stays on 24-CTA kernel for maximum SM occupancy in single-agent decode
    CHECK(!can_use_mhc_1cta(24, 4, 20480, 1, true, 24), "T=1 uses 24-CTA kernel");
    CHECK(!can_use_mhc_1cta(24, 4, 20480, 16, true, 24), "T=16 uses 24-CTA kernel");
    // Multi-agent decode T>=24 & all chunked prefills T=1024..2048 use 1-CTA single-read kernel (24x less h HBM2!)
    CHECK(can_use_mhc_1cta(24, 4, 20480, 24, true, 24), "T=24 enables 1-CTA single-read mHC");
    CHECK(can_use_mhc_1cta(24, 4, 20480, 64, true, 24), "T=64 swarm enables 1-CTA single-read mHC");
    CHECK(can_use_mhc_1cta(24, 4, 20480, 2048, true, 24), "T=2048 prefill enables 1-CTA single-read mHC");
    CHECK(!can_use_mhc_1cta(16, 4, 20480, 64, true, 24), "n_mix != 24 rejected");
    CHECK(!can_use_mhc_1cta(24, 2, 20480, 64, true, 24), "hc != 4 rejected");
    CHECK(!can_use_mhc_1cta(24, 4, 20482, 64, true, 24), "non-4-aligned hcdim rejected");
    CHECK(!can_use_mhc_1cta(24, 4, 20480, 64, false, 24), "DS4_MHC_1CTA=0 disables");

    if (g_fail == 0) {
        std::printf("ds4_s40_mhc_1cta_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
