// Wave S45 pure-CPU unit test: BSOA swap RAM preservation + ExpertStore dedup + full-tail pinned coverage.
#include "ds4_store_s45.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s45;

    // 1. Default envs are enabled; "0" opts out cleanly
    CHECK(bsoa_swap_ram_preserve_from_env(nullptr), "S45-A default ON");
    CHECK(!bsoa_swap_ram_preserve_from_env("0"), "S45-A opt-out");
    CHECK(preload_skip_copied_from_env(nullptr), "S45-B default ON");
    CHECK(!preload_skip_copied_from_env("0"), "S45-B opt-out");
    CHECK(tail_bak_full_cover_from_env(nullptr), "S45-C default ON");
    CHECK(!tail_bak_full_cover_from_env("0"), "S45-C opt-out");

    // 2. S45-B preload dedup: skips only copy_mode experts with valid l.ram slot
    CHECK(should_skip_preload_expert(true, 0, true), "copied expert slot 0 skipped");
    CHECK(should_skip_preload_expert(true, 809, true), "copied expert slot 809 skipped");
    CHECK(!should_skip_preload_expert(true, -1, true), "uncopied VRAM expert kept for ExpertStore");
    CHECK(!should_skip_preload_expert(false, 5, true), "non-copy_mode never skips");
    CHECK(!should_skip_preload_expert(true, 5, false), "opt-out disables dedup");

    // 3. S45-C full-tail pinned coverage when tail_bak_cap >= tail_bytes
    constexpr size_t step = 40u << 20;
    constexpr size_t total = 24u * step;
    constexpr size_t b0 = 6u * step + (12u << 20);
    const auto cov = plan_tail_bak_coverage_s45(b0, total, step, 24, total, true, true);
    CHECK(cov.st0 == 0 && cov.valid_b0 == 0u && cov.valid_end == total, "full tail backed up when cap>=total");
    CHECK(cov.restore_b0 == b0 && cov.restore_len == (total - b0), "borrow_end restore bounds stay exact [b0, total)");
    CHECK(strata::ds4::s26::tail_bak_covers_expert(0u, 4u << 20, cov.valid_b0, cov.valid_end, 0u),
          "asymmetric peer slot in step 0 covered with 0 disk reads");

    // Tight cap falls back gracefully to S26 behavior
    const auto tight = plan_tail_bak_coverage_s45(b0, total, step, 24, total - 6u * step, true, true);
    CHECK(tight.st0 == 6 && tight.valid_b0 == 6u * step, "tight cap falls back cleanly to S26");

    if (g_fail == 0) {
        std::printf("ds4_s45_bsoa_swap_ram_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
