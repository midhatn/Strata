#include "ds4_idx_s25.hpp"

#include <cstdio>

using namespace strata::ds4::s25;

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

static void test_regkey_tile_selection() {
    CHECK(choose_regkey_tile(1, 2000, 80, 2) == 0, "T=1 stays on stream kernel");
    CHECK(choose_regkey_tile(2, 2000, 80, 2) == 4, "T=2 picks regkey<4>");
    CHECK(choose_regkey_tile(3, 2000, 80, 2) == 4, "T=3 picks regkey<4>");
    CHECK(choose_regkey_tile(4, 2000, 80, 2) == 4, "T=4 picks regkey<4>");
    CHECK(choose_regkey_tile(5, 2000, 80, 2) == 16, "T=5 picks regkey<16>");
    CHECK(choose_regkey_tile(16, 2000, 80, 2) == 16, "T=16 picks regkey<16>");
    CHECK(choose_regkey_tile(24, 2000, 80, 2) == 32, "T=24 with bx>=sm picks regkey<32>");
    CHECK(choose_regkey_tile(24, 40, 80, 2) == 16, "T=24 with bx<sm falls back to regkey<16>");
    CHECK(choose_regkey_tile(48, 2000, 80, 2) == 64, "T=48 with bx>=sm picks regkey<64>");
    CHECK(choose_regkey_tile(2, 2000, 80, 4) == 0, "honors min_t=4 override");
}

static void test_spill_gather_layout() {
    constexpr size_t kScr32MiB = 32u * 1024u * 1024u;
    constexpr size_t kPart2MiB = 2u * 1024u * 1024u;

    // 0 spilled -> inactive
    {
        auto p = plan_spill_gather(4, 2048, 0u, kScr32MiB, kPart2MiB, true);
        CHECK(!p.active, "no spilled queries -> inactive");
    }
    // Disabled -> inactive
    {
        auto p = plan_spill_gather(4, 2048, 0xFu, kScr32MiB, kPart2MiB, false);
        CHECK(!p.active, "disabled -> inactive");
    }
    // Single spilled query (T=1, 2048 rows = 576 KiB) -> fits cleanly after 2 MiB part_o/part_ml
    {
        auto p = plan_spill_gather(1, 2048, 0x1u, kScr32MiB, kPart2MiB, true);
        CHECK(p.active, "T=1 spilled should activate");
        CHECK(p.n_spilled == 1 && p.slot_of_t[0] == 0, "slot mapping exact");
        CHECK(p.ckv_offset_b >= kPart2MiB && (p.ckv_offset_b & 255u) == 0u, "256B aligned non-overlapping ckv");
        CHECK(p.sel_offset_b >= p.ckv_offset_b + 2048u * 288u && (p.sel_offset_b & 255u) == 0u, "256B aligned sel");
        CHECK(p.total_end_b <= kScr32MiB, "fits in 32 MiB AttnScratch");
    }
    // Mixed batch: T=4, queries 1 and 3 spilled, queries 0 and 2 resident in HBM2
    {
        const uint64_t mask = (1ull << 1) | (1ull << 3);
        auto p = plan_spill_gather(4, 2048, mask, kScr32MiB, kPart2MiB, true);
        CHECK(p.active && p.n_spilled == 2, "mixed batch activates for 2 spilled slots");
        CHECK(p.slot_of_t[0] == -1 && p.slot_of_t[1] == 0 && p.slot_of_t[2] == -1 && p.slot_of_t[3] == 1,
              "compact slot map skips resident queries");
    }
    // Scratch too small -> cleanly refuses without overflow
    {
        auto p = plan_spill_gather(16, 2048, 0xFFFFu, 4u * 1024u * 1024u, kPart2MiB, true);
        CHECK(!p.active, "oversized gather cleanly refuses");
    }
}

int main() {
    test_regkey_tile_selection();
    test_spill_gather_layout();
    if (g_fail == 0) {
        std::printf("ds4_s25_idx_spill_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
