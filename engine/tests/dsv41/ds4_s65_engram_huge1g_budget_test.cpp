// Wave S65 pure-CPU unit test — Specifically targets DeepSeek-V4.1's 188.83 GiB
// (190 x 1 GiB HugeTLB) Engram layout on multi-socket hosts (e.g., 376 GiB WS2).
#include "ds4_s65_engram_huge1g_budget.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s65;
    constexpr uint64_t GiB = 1ull << 30;
    constexpr uint64_t kDSv41EngramBytes = 189ull * GiB;   // DeepSeek-V4.1 188.83 GiB across 4 ranges
    constexpr uint64_t kMargin = 32ull * GiB;

    // 1. WS2 376 GiB host with 190 x 1 GiB static HugeTLB reserved for DeepSeek-V4.1:
    //    Linux MemAvailable drops from ~350 GiB -> ~160 GiB.
    CHECK(!engram_ram_budget_ok(160ull * GiB, kDSv41EngramBytes, kMargin, 2, false, 190u),
          "without DS4_ENGRAM_HUGE1G=1, 160 GiB MemAvailable cannot hold 189+32 GiB");
    CHECK(engram_ram_budget_ok(160ull * GiB, kDSv41EngramBytes, kMargin, 2, true, 190u),
          "with DS4_ENGRAM_HUGE1G=1 & 190 free 1G pages, DeepSeek-V4.1 Engram fits cleanly (350-32 >= 189)");

    // 2. Normal non-HugeTLB MemAvailable must STILL satisfy the 32 GiB safety margin (prevents OS/ExpertStore OOM!)
    CHECK(!engram_ram_budget_ok(24ull * GiB, kDSv41EngramBytes, kMargin, 2, true, 190u),
          "normal MemAvailable below 32 GiB margin must still be rejected");

    // 3. File-backed modes (DS4_ENGRAM_RAM=1 or 3) cannot consume anon 1 GiB HugeTLB pages
    CHECK(!engram_ram_budget_ok(160ull * GiB, kDSv41EngramBytes, kMargin, 1, true, 190u),
          "mode 1 ignores HugeTLB pool");
    CHECK(!engram_ram_budget_ok(160ull * GiB, kDSv41EngramBytes, kMargin, 3, true, 190u),
          "mode 3 ignores HugeTLB pool");

    // 4. Before GRUB update (free_1g == 0, MemAvailable == 350 GiB): passes and falls back gracefully to 2 MiB THP
    CHECK(engram_ram_budget_ok(350ull * GiB, kDSv41EngramBytes, kMargin, 2, true, 0u),
          "graceful pre-reboot fallback when 0 x 1G pages reserved");

    // 5. Unknown MemAvailable (~0) stays conservatively rejected
    CHECK(!engram_ram_budget_ok(~uint64_t{0}, kDSv41EngramBytes, kMargin, 2, true, 190u),
          "unknown MemAvailable safely rejected");

    if (g_fail == 0) {
        std::printf("ds4_s65_engram_huge1g_budget_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
