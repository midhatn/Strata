// Wave S54 pure-CPU unit test:
//   Verifies plan_runset_big_batch() non-overlapping 256B-aligned (y_buf, h16_buf) layout,
//   row_cap expansion on 160-170 MB dead part-1 slabs, fallback when scratch is small, and env policy.
#include "ds4_s54_big_runset.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s54;

    // 1. Typical WS2 8x V100 TP=2 geometry: D=5120, FF=1152, C=2048, dead part-1 slab ~ 170 MiB
    constexpr size_t SLAB = 170u << 20;
    const auto p = plan_runset_big_batch(2048, 5120, 1152, 64, SLAB, 0x100000u);
    CHECK(p.active, "big-batch active on 170 MiB slab");
    CHECK(p.row_cap >= 7168 && (p.row_cap % 256) == 0, "row_cap >= 7168 (3.5x C=2048!) and 256-row aligned");
    CHECK(p.y_off == 0u && (p.h16_off % 256u) == 0u, "256B aligned offsets");
    CHECK(p.h16_off >= p.y_bytes, "y_buf and h16_buf strictly non-overlapping");
    CHECK(p.total_bytes <= SLAB, "total bytes strictly within scratch slab");
    std::printf("BigRunset 170 MiB slab -> row_cap=%d (%.1fx of 2048), used=%.1f MiB\n",
                p.row_cap, (double) p.row_cap / 2048.0, (double) p.total_bytes / (1024.0 * 1024.0));

    // 2. Undersized or unaligned slab safely falls back to base_c=2048
    const auto small = plan_runset_big_batch(2048, 5120, 1152, 64, 40u << 20, 0x100000u);
    CHECK(!small.active && small.row_cap == 2048, "small slab falls back to base_c");
    const auto unal = plan_runset_big_batch(2048, 5120, 1152, 64, SLAB, 0x100010u);
    CHECK(!unal.active && unal.row_cap == 2048, "non-256B-aligned slab safely rejected");

    // 3. Env policy
    CHECK(runset_big_batch_from_env(nullptr) && !runset_big_batch_from_env("0"), "DS4_RUNSET_BIG_BATCH policy");

    if (g_fail == 0) {
        std::printf("ds4_s54_big_runset_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
