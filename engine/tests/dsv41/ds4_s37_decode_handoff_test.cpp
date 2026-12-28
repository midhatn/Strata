// Wave S37 pure-CPU unit test: Multi-Agent Decode FP16-Scaled + Direct NV6 NVLink Handoff Policy.
#include "ds4_decode_handoff_s37.hpp"
#include "ds4_handoff_s21.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s37;
    using strata::ds4::handoff_s21::fp16_handoff_layout;

    // 1. Threshold gating: T=1..7 stays raw FP32 (0 kernel overhead); T=8..64 enables FP16 + NV6
    CHECK(!can_use_decode_fp16_handoff(1, 4, 5120, 64, true, 8), "T=1 single-agent stays raw FP32");
    CHECK(!can_use_decode_fp16_handoff(6, 4, 5120, 64, true, 8), "T=6 single-agent spec stays raw FP32");
    CHECK(can_use_decode_fp16_handoff(8, 4, 5120, 64, true, 8), "T=8 enables FP16 handoff");
    CHECK(can_use_decode_fp16_handoff(32, 4, 5120, 64, true, 8), "T=32 swarm enables FP16 handoff");
    CHECK(can_use_decode_fp16_handoff(64, 4, 5120, 64, true, 8), "T=64 swarm enables FP16 handoff");
    CHECK(!can_use_decode_fp16_handoff(65, 4, 5120, 64, true, 8), "T > kWin rejected");
    CHECK(!can_use_decode_fp16_handoff(32, 4, 5120, 64, false, 8), "env off disables FP16");
    CHECK(!can_use_decode_fp16_handoff(32, 4, 5124, 64, true, 8), "non-8-aligned dim rejected for uint4 unpack");

    // 2. Layout strictly fits in <= 50.1% of existing FP32 d.hand[pass] buffer (0 B extra host RAM!)
    for (int T : {8, 16, 32, 64}) {
        const size_t fp32_bytes = (size_t) T * 4u * 5120u * 4u;
        const auto fl = fp16_handoff_layout(T, 4, 5120);
        CHECK(fl.total_bytes < fp32_bytes, "FP16 handoff strictly smaller than FP32 buffer");
        CHECK(fl.total_bytes * 2u <= fp32_bytes + 4096u, "FP16 handoff is ~2.00x smaller than FP32");
    }

    // 3. Direct NV6 NVLink rank-1 eligibility
    int dummy = 0;
    CHECK(can_use_decode_nv6(2, true, &dummy, &dummy, &dummy, true), "TP2 NV6 pair eligible");
    CHECK(!can_use_decode_nv6(1, true, &dummy, &dummy, &dummy, true), "1-GPU stage falls back cleanly");
    CHECK(!can_use_decode_nv6(2, false, &dummy, &dummy, &dummy, true), "p2p_ok=false falls back cleanly");
    CHECK(!can_use_decode_nv6(2, true, nullptr, &dummy, &dummy, true), "null stage ptr falls back cleanly");
    CHECK(!can_use_decode_nv6(2, true, &dummy, &dummy, &dummy, false), "nv6 env off falls back cleanly");

    if (g_fail == 0) {
        std::printf("ds4_s37_decode_handoff_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
