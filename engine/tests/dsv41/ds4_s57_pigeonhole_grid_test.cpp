// Wave S57 pure-CPU unit test:
//   Verifies Pigeonhole CTA grid bounds for BSOA decode buckets 2 (r>=4) & 3 (r>=9).
#include "ds4_s57_pigeonhole_grid.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s57;

    // DSpark verify T=4 (32 total picks): at most 32/4 = 8 groups can have >=4 rows!
    CHECK(max_groups_with_min_rows(384, 4, 4, true) == 8, "T=4 bkt2 bound == 8");
    CHECK(max_groups_with_min_rows(384, 5, 4, true) == 10, "T=5 bkt2 bound == 10");
    // T=16 (128 picks): at most 128/9 = 14 groups can have >=9 rows!
    CHECK(max_groups_with_min_rows(384, 16, 9, true) == 14, "T=16 bkt3 bound == 14");
    // T=64 (512 picks): at most 512/9 = 56 groups can have >=9 rows!
    CHECK(max_groups_with_min_rows(384, 64, 9, true) == 56, "T=64 bkt3 bound == 56");
    // Without Q8 (no_flute): bucket 2 absorbs r>=1 so never shrinks below max_g
    CHECK(max_groups_with_min_rows(384, 4, 4, false) == 384, "no_flute preserves full max_g");

    if (g_fail == 0) {
        std::printf("ds4_s57_pigeonhole_grid_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
