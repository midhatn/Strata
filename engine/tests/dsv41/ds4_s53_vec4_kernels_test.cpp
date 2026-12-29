// Wave S53 pure-CPU unit test:
//   Verifies 128-bit float4 eligibility & alignment guards for hc_chunk_scale_split_prenorm,
//   hc_msn, engram_gate, and gather_rows.
#include "ds4_s53_vec4_kernels.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s53;

    CHECK(hc_chunk_f4_ok(5120, 0x10000u, 0x20000u, 0x30000u, 0x40008u), "hc_chunk 5120 aligned eligible");
    CHECK(hc_chunk_f4_ok(5120, 0x10000u, 0u, 0x30000u, 0u), "hc_chunk nullptr w/x16 eligible");
    CHECK(!hc_chunk_f4_ok(5122, 0x10000u, 0x20000u, 0x30000u, 0x40000u), "hc_chunk non-mod4 rejected");
    CHECK(!hc_chunk_f4_ok(5120, 0x10004u, 0x20000u, 0x30000u, 0x40000u), "hc_chunk unaligned h rejected");
    CHECK(!hc_chunk_f4_ok(5120, 0x10000u, 0x20000u, 0x30000u, 0x40002u), "hc_chunk unaligned x16 rejected");

    CHECK(hc_msn_f4_ok(4, 5120, 0x10000u, 0x20000u, 0x30000u), "hc_msn hc=4 dim=5120 eligible");
    CHECK(!hc_msn_f4_ok(2, 5120, 0x10000u, 0x20000u, 0x30000u), "hc_msn hc!=4 rejected");
    CHECK(!hc_msn_f4_ok(4, 9000, 0x10000u, 0x20000u, 0x30000u), "hc_msn dim4>2048 rejected");

    CHECK(engram_gate_f4_ok(5120, 0x10000u, 0x20000u, 0x30000u), "engram_gate 5120 aligned eligible");
    CHECK(!engram_gate_f4_ok(5120, 0x10000u, 0x20004u, 0x30000u), "engram_gate unaligned kv rejected");

    CHECK(gather_f4_ok(5120, 0x10000u, 0x20000u), "gather_f4 5120 aligned eligible");
    CHECK(!gather_f4_ok(5121, 0x10000u, 0x20000u), "gather_f4 non-mod4 rejected");

    if (g_fail == 0) {
        std::printf("ds4_s53_vec4_kernels_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
