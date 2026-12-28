#include "ds4_store_s26.hpp"

#include <cstdio>

using namespace strata::ds4::s26;

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

static void test_tail_bak_coverage() {
    // 25 steps of 40 MiB = 1000 MiB, b0 lands mid-step 5 (215 MiB), tail_bak_cap = 1000 MiB
    constexpr size_t step = 40u << 20;
    constexpr size_t total = 25u * step;
    constexpr size_t b0 = 5u * step + (15u << 20);
    auto cov = plan_tail_bak_coverage(b0, total, step, 25, total, true);
    CHECK(cov.restore_b0 == b0 && cov.restore_len == (total - b0), "borrow_end restore bounds stay exact [b0, total)");
    CHECK(cov.st0 == 4, "backs up 1 preceding step for asymmetric TP=2 peer min(pv_n)");
    CHECK(cov.valid_b0 == 4u * step && cov.valid_end == total, "valid coverage includes step 4 and straddling step 5");

    // Straddling slot in step 5 (t_off = 5*step + 12 MiB, unit = 4 MiB -> crosses b0 at 15 MiB)
    CHECK(tail_bak_covers_expert(5u * step + (12u << 20), 4u << 20, cov.valid_b0, cov.valid_end, 0u),
          "straddling slot must hit tail_bak");
    // Asymmetric peer slot in step 4 (t_off = 4*step + 20 MiB)
    CHECK(tail_bak_covers_expert(4u * step + (20u << 20), 4u << 20, cov.valid_b0, cov.valid_end, 0u),
          "asymmetric peer slot in step st0-1 must hit tail_bak");
    // Slot in step 3 (not backed up) -> false
    CHECK(!tail_bak_covers_expert(3u * step, 4u << 20, cov.valid_b0, cov.valid_end, 0u),
          "unbacked step 3 must not claim coverage");

    // Tight cap (only covers from step 5 onward) -> clamps cleanly to st0 = 5 without underflow
    auto tight = plan_tail_bak_coverage(b0, total, step, 25, total - 5u * step, true);
    CHECK(tight.st0 == 5 && tight.valid_b0 == 5u * step, "tight cap clamps cleanly to step 5");
}

static void test_preload_tier_and_source_order() {
    CHECK(preload_tier(-1, 350, 100) == 0, "seen CPU-lane expert is tier 0");
    CHECK(preload_tier(355, 350, 5) == 1, "lent-tail VRAM expert is tier 1 (ahead of permanent VRAM)");
    CHECK(preload_tier(-1, 350, 0) == 2, "unseen CPU-lane expert is tier 2");
    CHECK(preload_tier(100, 350, 5) == 3, "permanent VRAM expert is tier 3 (lowest priority)");

    CHECK(choose_flow_ram_source(true, true, true, 2, true) == FlowRamSource::kStaticRam, "static RAM first");
    CHECK(choose_flow_ram_source(false, true, true, 2, true) == FlowRamSource::kTailBakDirect, "tail_bak direct DMA beats store");
    CHECK(choose_flow_ram_source(false, false, true, 2, true) == FlowRamSource::kExpertStore, "ExpertStore enabled on TP=2");
    CHECK(choose_flow_ram_source(false, false, true, 2, false) == FlowRamSource::kFile, "TP=2 opt-out falls back to file");
    CHECK(choose_flow_ram_source(false, false, true, 1, false) == FlowRamSource::kExpertStore, "TP=1 always uses store");
}

int main() {
    test_tail_bak_coverage();
    test_preload_tier_and_source_order();
    if (g_fail == 0) {
        std::printf("ds4_s26_store_tail_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
