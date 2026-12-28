#include "ds4_pipe_feed_s24.hpp"

#include <cstdio>

using namespace strata::ds4::s24;

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

static void verify_coverage(int64_t pos0, int n, const PipeFeedPlan& p, int kwin, int logits_rows) {
    int cur = p.lead_len;
    for (const auto& w : p.waves) {
        CHECK(w.size() >= 2 && w.size() <= 4, "each wave must have 2..4 windows");
        for (const auto& sp : w) {
            CHECK(sp.offset == cur, "contiguous wave offset");
            CHECK(sp.len == kwin, "full kWin window");
            CHECK(((pos0 + sp.offset) % 4) == 0, "ratio=4 aligned window start");
            cur += sp.len;
        }
    }
    CHECK(p.tail_offset == cur, "tail_offset matches end of waves");
    CHECK(cur + p.tail_len == n, "exact token coverage");
    if (logits_rows > 0) CHECK(p.tail_len >= logits_rows, "tail covers logits_rows");
}

int main() {
    // 1. Short prompt (< 2*kWin) -> serial fallback
    {
        auto p = plan_pipe_feed_windows(1000, 100, 64, 1, 4, 4);
        CHECK(!p.use_pipe, "100 tokens should stay serial");
        CHECK(p.tail_offset == 0 && p.tail_len == 100, "serial covers all 100");
    }
    // 2. Typical DSH turn: pos0=232910 (pos0 % 4 == 2), n=820, logits_rows=1 -> lead=2, 12 windows (4+4+4), tail=50
    {
        auto p = plan_pipe_feed_windows(232910, 820, 64, 1, 4, 4);
        CHECK(p.use_pipe, "820 tokens must use pipeline");
        CHECK(p.lead_len == 2, "lead_len aligns 232910 -> 232912");
        CHECK(p.waves.size() == 3, "12 windows = 3 waves of 4");
        CHECK(p.waves[0].size() == 4 && p.waves[1].size() == 4 && p.waves[2].size() == 4, "3x4 waves");
        CHECK(p.tail_len == 50, "tail=50 carries logits");
        verify_coverage(232910, 820, p, 64, 1);
    }
    // 3. Exact multiple of 64 with logits_rows=1 -> reserves final 64 for logits!
    {
        auto p = plan_pipe_feed_windows(256, 256, 64, 1, 4, 4);
        CHECK(p.use_pipe, "256 tokens -> 3 pipelined + 64 tail");
        CHECK(p.lead_len == 0, "already aligned");
        CHECK(p.waves.size() == 1 && p.waves[0].size() == 3, "1 wave of 3");
        CHECK(p.tail_len == 64, "final 64 reserved for logits");
        verify_coverage(256, 256, p, 64, 1);
    }
    // 4. Leftover single window (e.g. 5 full windows with wave_cap=4 -> 1 wave of 4 + 1 window pushed to tail)
    {
        auto p = plan_pipe_feed_windows(0, 340, 64, 1, 4, 4);
        CHECK(p.use_pipe, "340 tokens -> 4 pipelined + 84 tail");
        CHECK(p.waves.size() == 1 && p.waves[0].size() == 4, "1 wave of 4");
        CHECK(p.tail_len == 84, "leftover 64+20 goes to tail");
        verify_coverage(0, 340, p, 64, 1);
    }
    // 5. logits_rows == 0 & exact 256 -> all 4 windows pipelined, 0 tail
    {
        auto p = plan_pipe_feed_windows(0, 256, 64, 0, 4, 4);
        CHECK(p.use_pipe && p.waves.size() == 1 && p.waves[0].size() == 4 && p.tail_len == 0, "0-logit exact 256");
        verify_coverage(0, 256, p, 64, 0);
    }
    if (g_fail == 0) {
        std::printf("ds4_s24_pipe_feed_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
