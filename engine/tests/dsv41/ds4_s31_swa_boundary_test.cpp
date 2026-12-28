// Wave S31 pure-CPU regression tests (inspired by vllm-project/vllm#77604):
// Verifies Strata's exact SWA sliding-window ring row bounds (g.win=128) and compressor partial-group
// alignment (ratios 1, 2, 4, 16) across boundary positions including vllm#77604's 317/320/321/448 and
// WS2's real live prefix-split / long-context boundaries (20075, 691728, 792852).
#include "ds4_kv_host_pool.hpp"

#include <cstdio>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4;
    const int kWin = 128;
    const std::vector<int> ds41_ratios = {2, 2, 4, 4, 16, 16};

    // 1. Valid SWA ring rows before & across g.win=128 boundary
    CHECK(swa_valid_ring_rows(0, kWin) == 0, "pos 0 -> 0 valid ring rows");
    CHECK(swa_valid_ring_rows(1, kWin) == 1, "pos 1 -> 1 valid ring row");
    CHECK(swa_valid_ring_rows(127, kWin) == 127, "pos 127 -> 127 valid ring rows");
    CHECK(swa_valid_ring_rows(128, kWin) == 128, "pos 128 -> full 128 ring rows");
    CHECK(swa_valid_ring_rows(317, kWin) == 128, "vllm#77604 pos 317 -> full 128 ring rows");
    CHECK(swa_valid_ring_rows(320, kWin) == 128, "vllm#77604 replay_start 320 -> full 128 ring rows");
    CHECK(swa_valid_ring_rows(321, kWin) == 128, "vllm#77604 pos 321 -> full 128 ring rows");
    CHECK(swa_valid_ring_rows(448, kWin) == 128, "vllm#77604 cached prefix 448 -> full 128 ring rows");
    CHECK(swa_valid_ring_rows(792852, kWin) == 128, "WS2 live 792K ctx -> full 128 ring rows");

    // 2. Partial compressor group tail accounting (critical for zero-leak restore & seq_copy_prefix!)
    for (int64_t pos : {int64_t{317}, int64_t{320}, int64_t{321}, int64_t{448}, int64_t{20075}, int64_t{691728}, int64_t{792852}}) {
        for (int R : {2, 4, 16}) {
            const int used = swa_comp_used_rows(pos, R);
            CHECK(used == (int) (pos % R), "swa_comp_used_rows matches exact pos % R");
            CHECK(used >= 0 && used < R, "used rows strictly in [0, R)");
        }
    }

    // 3. Live prefix alignment when cloning without a checkpoint (must align strictly to LCM(ratios)=16!)
    CHECK(swa_live_prefix_align(127, ds41_ratios) == 112, "align(127, lcm=16) == 112 (exact compressor boundary)");
    CHECK(swa_live_prefix_align(128, ds41_ratios) == 128, "align(128, lcm=16) == 128");
    CHECK(swa_live_prefix_align(321, ds41_ratios) == 320, "align(321, lcm=16) == 320 (exact vllm#77604 boundary)");
    CHECK(swa_live_prefix_align(20075, ds41_ratios) == 20064, "align(20075, lcm=16) == 20064");
    CHECK(swa_live_prefix_align(15, ds41_ratios) == 0, "align(<16, lcm=16) == 0 (never corrupts partial group!)");

    if (g_fail == 0) {
        std::printf("ds4_s31_swa_boundary_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
