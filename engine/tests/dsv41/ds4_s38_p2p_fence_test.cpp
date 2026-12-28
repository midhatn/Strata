// Wave S38 pure-CPU unit test: 1CatRT #2327 Single-Thread Release-Acquire P2P Fence invariants.
#include "ds4_p2p_fence_s38.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s38;
    static_assert(kSingleThreadReleaseEnabled, "Wave S38 single-thread release active");
    static_assert(kWaitPollNanos > 0 && kWaitPollNanos <= 100, "poll sleep bounded");

    CHECK(!seq_reached(0u, 1u), "0 < 1");
    CHECK(seq_reached(1u, 1u), "1 >= 1");
    CHECK(seq_reached(42u, 41u), "42 >= 41");
    // 32-bit wrap-around monotonicity check
    CHECK(seq_reached(0u, 0xffffffffu), "wrap 0 >= 0xffffffff");
    CHECK(!seq_reached(0xffffffffu, 0u), "wrap 0xffffffff < 0");

    if (g_fail == 0) {
        std::printf("ds4_s38_p2p_fence_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
