// Wave S44 pure-CPU unit test: 0-ULP short/medium-prompt YocoCone (256..2,668 tokens, a==0).
#include "ds4_pctree.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using strata::ds4::YocoCone;

    // 1. Backward compat: default YocoCone with base_skip==0 & short_prompt==false stays inactive
    YocoCone off{20, 40, 128, 2645, 0};
    CHECK(!off.active(), "default base_skip==0 without short_prompt must remain inactive");

    // 2. Wave S44-B: short_prompt==true activates 0-ULP triangular cone on N=2645 (a==0!)
    YocoCone c2645{20, 40, 128, 2645, 0, true};
    CHECK(c2645.active(), "short_prompt YocoCone active at N=2645");
    CHECK(c2645.cut_pos(20) == 0, "L20 runs all 2645 rows (no skip at L20)");
    CHECK(c2645.cut_pos(21) == 2645 - 2541, "L21 trims leading 104 rows");
    CHECK(c2645.cut_pos(39) == 2645 - 255, "L39 keeps exact 255 trailing rows (128 SWA + 128 DSpark taps)");

    // Verify 3-chunk layout (per=882: [0,882), [882,1764), [1764,2645))
    CHECK(c2645.chunk_runs(0, 882, 20), "chunk 0 runs L20");
    CHECK(c2645.chunk_runs(0, 882, 27), "chunk 0 runs L27");
    CHECK(!c2645.chunk_runs(0, 882, 28), "chunk 0 skips L28..L39 completely!");
    CHECK(!c2645.chunk_runs(882, 882, 35), "chunk 1 skips L35..L39 completely!");
    CHECK(c2645.chunk_runs(1764, 881, 39), "chunk 2 runs L39");
    CHECK(c2645.chunk_r0(1764, 881, 39) == (2645 - 255) - 1764, "chunk 2 L39 trims to last 255 rows");

    long long cone_toks = 0, full_toks = 0;
    for (int il = 21; il < 40; ++il) {
        cone_toks += (2645 - c2645.cut_pos(il));
        full_toks += 2645;
    }
    const double cut_pct = 100.0 * (1.0 - (double) cone_toks / (double) full_toks);
    CHECK(cut_pct > 46.5 && cut_pct < 48.0, "N=2645 cuts L21..L39 layer-tokens by ~47.2%");

    // 3. Medium prompt N=1000: L21..L33 run full 1000 rows, L34..L39 trim cleanly down to 255!
    YocoCone c1000{20, 40, 128, 1000, 0, true};
    CHECK(c1000.cut_pos(33) == 0, "N=1000 L33 keeps all 1000 rows");
    CHECK(c1000.cut_pos(34) == 1000 - 890, "N=1000 L34 trims to 890 rows");
    CHECK(c1000.cut_pos(39) == 1000 - 255, "N=1000 L39 trims to 255 rows");

    if (g_fail == 0) {
        std::printf("ds4_s44_yoco_short_test: ALL PASS (N=2645 L21..L39 cut=-%.1f%%)\n", cut_pct);
        return 0;
    }
    return 1;
}
