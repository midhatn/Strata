// Wave S39 pure-CPU unit test: 1-Warp MoE Router & 128-bit Vectorized Kernel Dispatch Policies.
#include "ds4_vec_s39.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s39;

    // 1. 1-Warp MoE Router (n=384, k=8 DeepSeek-V4.1)
    CHECK(can_use_route_warp384(384, 8, 64, true), "DeepSeek-V4.1 n=384 k=8 T=64 eligible");
    CHECK(can_use_route_warp384(384, 8, 2048, true), "Prefill T=2048 eligible");
    CHECK(!can_use_route_warp384(385, 8, 64, true), "n > 384 falls back to block route_kernel");
    CHECK(!can_use_route_warp384(384, 17, 64, true), "k > 16 falls back");
    CHECK(!can_use_route_warp384(384, 8, 64, false), "DS4_VEC_S39=0 disables");

    // 2. 128-bit float4 alignment guards (swiglu & combine)
    CHECK(can_use_f4_aligned(1152, 0x1000u, true), "swiglu n=1152 16B aligned eligible");
    CHECK(can_use_f4_aligned(5120, 0x2000u, true), "combine dim=5120 16B aligned eligible");
    CHECK(!can_use_f4_aligned(5122, 0x2000u, true), "non-multiple-of-4 length rejected");
    CHECK(!can_use_f4_aligned(5120, 0x2004u, true), "unaligned pointer rejected");

    // 3. Single-read 4-stream hc_post_f4_hc4_kernel
    CHECK(can_use_hc_post_hc4(5120, 4, 64, 0x4000u, true), "DeepSeek-V4.1 dim=5120 hc=4 eligible");
    CHECK(!can_use_hc_post_hc4(5120, 2, 64, 0x4000u, true), "hc != 4 falls back cleanly");
    CHECK(!can_use_hc_post_hc4(5120, 4, 64, 0x4008u, true), "unaligned ptr falls back cleanly");

    if (g_fail == 0) {
        std::printf("ds4_s39_vec_and_router_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
