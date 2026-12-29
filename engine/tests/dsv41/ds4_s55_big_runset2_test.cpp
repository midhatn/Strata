// Wave S55 pure-CPU unit test:
//   1. Split-buffer plan_split_runset() expands row_cap from 7,680 -> 8,192+ (2 batches for 16,384 rows!)
//   2. Fallback to single-slab when c.y is small or null
//   3. flow_vram_coalesce threshold & env policy
#include "ds4_s55_big_runset2.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s55;

    // 1. WS2 8x V100 TP=2: dead part-1 slab ~ 170 MiB, c.y = 40 MiB (2048 * 5120 * 4)
    constexpr size_t SLAB = 170u << 20;
    constexpr size_t CY   = 2048u * 5120u * 4u;
    const auto sp = plan_split_runset(2048, 5120, 1152, 64, SLAB, 0x100000u, CY, 0x200000u);
    CHECK(sp.active && sp.h16_in_cy, "split-buffer active with h16 in dead c.y");
    CHECK(sp.row_cap >= 8192, "row_cap >= 8192 -> 16,384 rows fit in exactly 2 batches!");
    CHECK((16384 + sp.row_cap - 1) / sp.row_cap == 2, "exactly 2 batches for full 2048x8 chunk");
    std::printf("SplitRunset 170MiB+40MiB -> row_cap=%d (batches for 16384 = %d)\n",
                sp.row_cap, (16384 + sp.row_cap - 1) / sp.row_cap);

    // 2. Fallback to single-slab when c.y == 0
    const auto fb = plan_split_runset(2048, 5120, 1152, 64, SLAB, 0x100000u, 0u, 0u);
    CHECK(fb.active && !fb.h16_in_cy && fb.row_cap == 7680, "clean fallback to S54 single-slab");

    // 3. Coalesce gating
    CHECK(!should_flush_vram_slice(800, 8192), "800-row tiny dribble deferred");
    CHECK(should_flush_vram_slice(4096, 8192), "4096-row half-cap batch flushed");
    CHECK(!flow_vram_coalesce_from_env(nullptr) && flow_vram_coalesce_from_env("1"), "DS4_FLOW_VRAM_COALESCE opt-in policy");

    if (g_fail == 0) {
        std::printf("ds4_s55_big_runset2_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
