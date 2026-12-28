// Wave S42 pure-CPU unit test: Zero-deadlock direct 2.00x FP16+Async-DMA prefill handoff predicate & compact sizing.
#include "ds4_handoff_s21.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::handoff_s21;

    const int C = 2048, hc = 4, dim = 5120;
    const size_t tail = 4u * 1024u * 1024u;
    const size_t fp32_full = (size_t) C * (size_t) hc * (size_t) dim * 4u + tail;
    const size_t stage_b = put_stage_need_bytes_fp16_direct(true, true, false, false, C, hc, dim, tail + 65536u);
    CHECK(stage_b > 0u && stage_b < fp32_full / 2u + 5u * 1024u * 1024u,
          "compact FP16 stage saves ~84 MiB vs FP32 stage");

    // Direct FP16 activates when nv6_get_on=false and put_async_on=true
    CHECK(can_use_fp16_handoff_direct(true, false, false, true, true, stage_b, true, stage_b, C, hc, dim, tail),
          "direct FP16 handoff activates with nv6_get=0 and compact ~88 MiB stage");
    // Disabled if nv6_get_on=true (handled by NV6 predicate) or if any consumer rank lacks put_stage
    CHECK(!can_use_fp16_handoff_direct(true, false, true, true, true, stage_b, true, stage_b, C, hc, dim, tail),
          "direct FP16 yields to NV6 predicate when nv6_get=1");
    CHECK(!can_use_fp16_handoff_direct(true, false, false, true, true, stage_b, false, 0u, C, hc, dim, tail),
          "direct FP16 requires every consumer rank to have put_stage");

    // Partial chunk T=512 also fits cleanly
    CHECK(can_use_fp16_handoff_direct(true, false, false, true, true, stage_b, true, stage_b, 512, hc, dim, tail / 4u),
          "direct FP16 handles partial chunks cleanly");

    if (g_fail == 0) {
        std::printf("ds4_s42_fp16_direct_handoff_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
