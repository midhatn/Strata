// Wave S32 pure-CPU unit test (1CatRT #2369-inspired single-read LM head for rows=9..64 on Volta SM70).
#include "ds4_head_s32.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using strata::ds4::s32::head_single_read_per;
    constexpr int kFmtBF16 = 1, kFmtQ8_0 = 3, kFmtGG = 4, kQ5_K = 13;
    constexpr int kWin = 64, kDef = 8;

    // 1. Small single-agent window (<= 8 rows) stays on default_per=8
    CHECK(head_single_read_per(kFmtGG, kQ5_K, 6, kWin, kDef, true, 24, true, 7, kFmtGG, kQ5_K, kFmtQ8_0, kFmtBF16) == 8,
          "rows=6 stays default_per=8");

    // 2. 9..23-row gap (2-8 agents & K=8..16 REST/DSpark) now reads Q5_K LM head ONCE via mma884 (per=32 vs old 8!)
    for (int rows : {9, 12, 16, 20, 23}) {
        const int per = head_single_read_per(kFmtGG, kQ5_K, rows, kWin, kDef, true, 24, true, 7, kFmtGG, kQ5_K, kFmtQ8_0, kFmtBF16);
        CHECK(per == 32, "Q5_K rows=9..23 must read LM head once via per=32 mma884");
    }

    // 3. >= 24 rows (up to 64 with DS4_MSCR_MAX_T=64) reads Q5_K LM head ONCE via per=64 WMMA!
    for (int rows : {24, 32, 48, 64}) {
        const int per = head_single_read_per(kFmtGG, kQ5_K, rows, kWin, kDef, true, 24, true, 7, kFmtGG, kQ5_K, kFmtQ8_0, kFmtBF16);
        CHECK(per == 64, "Q5_K rows=24..64 must read LM head once via per=64 WMMA");
    }

    // 4. Q8_0 and BF16 LM heads also read once for rows=9..32 via mma884 when enabled
    CHECK(head_single_read_per(kFmtQ8_0, 0, 18, kWin, kDef, false, 24, true, 7, kFmtGG, kQ5_K, kFmtQ8_0, kFmtBF16) == 32,
          "Q8_0 rows=18 single-read via mma884");
    CHECK(head_single_read_per(kFmtBF16, 0, 20, kWin, kDef, false, 24, true, 7, kFmtGG, kQ5_K, kFmtQ8_0, kFmtBF16) == 32,
          "BF16 rows=20 single-read via mma884");

    // 5. Fallback when mma884 & q5k_wmma disabled
    CHECK(head_single_read_per(kFmtGG, kQ5_K, 18, kWin, kDef, false, 24, false, 0, kFmtGG, kQ5_K, kFmtQ8_0, kFmtBF16) == 8,
          "falls back to default_per=8 when mma884 and q5k_wmma are off");

    if (g_fail == 0) {
        std::printf("ds4_s32_head_single_read_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
