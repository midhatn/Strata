// Wave S60 pure-CPU unit test:
//   1. YocoCone with extra_tail=512 keeps exact 0-ULP coverage for BOTH tail mark (30197) & prompt end (30709)
//   2. allow_tail_mark_merge() enables single-pass merge for tail marks <=2048 when idle, blocks when queued.
#include "ds4_pctree.hpp"
#include "ds4_sched_s20.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    // 1. YocoCone with extra_tail=512 on N=30709 (tail mark at rel=30197)
    constexpr int N = 30709, TAIL_REL = 30197, EXTRA = N - TAIL_REL;
    const int base_skip = TAIL_REL - 2668;   // 27,529 skipped at L20
    strata::ds4::YocoCone c{20, 40, 128, N, base_skip, false, EXTRA};
    CHECK(c.active(), "YocoCone active with extra_tail=512");
    CHECK(c.keep_rows(20) == 2668 + 512, "L20 keeps 2668+512 = 3180 rows");
    CHECK(c.keep_rows(39) == 255 + 512,  "L39 keeps 255+512 = 767 rows");
    // Must cover [TAIL_REL - base_keep(il) .. N) for EVERY layer il in [20..39]!
    for (int il = 20; il < 40; ++il) {
        const int base_keep = (40 - il) * 127 + 128;
        const int need_for_mark = TAIL_REL - base_keep;
        CHECK(c.cut_pos(il) <= need_for_mark, "cut_pos(il) covers tail restore mark bit-identically");
    }
    std::printf("YocoCone N=%d tail=%d -> L20 cut=%d L39 cut=%d (skipped %.1f%% of L20..L39)\n",
                N, TAIL_REL, c.cut_pos(20), c.cut_pos(39), 100.0 * (double) c.cut_pos(30) / (double) N);

    // 2. allow_tail_mark_merge() policy
    CHECK(strata::ds4::s20::allow_tail_mark_merge(30224, 30736, false), "512-tok tail mark merges when idle");
    CHECK(!strata::ds4::s20::allow_tail_mark_merge(30224, 30736, true), "defers when another request is queued");
    CHECK(!strata::ds4::s20::allow_tail_mark_merge(10000, 30736, false), "interior non-tail mark stays unmerged");

    if (g_fail == 0) {
        std::printf("ds4_s60_tail_merge_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
