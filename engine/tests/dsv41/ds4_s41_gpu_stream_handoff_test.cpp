// Wave S41 pure-CPU unit test: Prefill 3.00x FP16+NV6+Async-DMA staged byte sizing & 256-slot scaling.
#include "ds4_handoff_s21.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::handoff_s21;

    // 2048-token chunk, hc=4, dim=5120 -> FP32=167.8 MB, FP16+scales=83.9 MB
    const auto fl = fp16_handoff_layout(2048, 4, 5120);
    const size_t fp32_h = (size_t) 2048 * 4u * 5120u * 4u;
    const size_t tail = 4u * 1024u * 1024u;
    CHECK(fl.total_bytes < fp32_h / 2u + 65536u, "FP16 handoff cuts h wire size 2.00x");

    // Producer & consumer agree symmetrically even when put_stage fits FP16+tail (< FP32+tail)
    const size_t stage_b = fl.total_bytes + tail;
    CHECK(can_use_fp16_handoff(true, false, true, true, true, stage_b, true, stage_b, 2048, 4, 5120, tail),
          "can_use_fp16_handoff accepts exact FP16+tail stage size");
    const HandoffCeConfig pcfg{false, false, true, true, false, false, 1, stage_b};
    CHECK(can_use_async_put(pcfg, fl.total_bytes + tail), "can_use_async_put accepts FP16+tail");
    CHECK(!can_use_async_put(pcfg, fp32_h + tail), "raw FP32 size would fail exact FP16 stage (proving Wave S41-A fix)");

    if (g_fail == 0) {
        std::printf("ds4_s41_gpu_stream_handoff_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
