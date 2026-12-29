#pragma once
// Wave S65 — Specifically targets DeepSeek-V4.1's 188.83 GiB Engram tables (4 ranges:
// 91.55 + 2.86 + 91.55 + 2.86 GiB -> 190 x 1 GiB static HugeTLB pages, 95 per NUMA node).
//
// On Linux, pre-reserving `hugepagesz=1G hugepages=190` removes 190 GiB from /proc/meminfo
// `MemAvailable`. Previously `ds4_model.cu` compared `MemAvailable - margin` against
// `total_eg_bytes`, which falsely skipped `DS4_ENGRAM_RAM=2` on 376 GiB hosts (`160 - 32 < 188.83`)
// even though `EngramRamMap::load_anon_range()` allocates directly from the dedicated 1 GiB
// HugeTLB pool when `DS4_ENGRAM_HUGE1G=1`!

#include <cstdint>
#include <limits>

namespace strata::ds4::s65 {

// Effective RAM available for DeepSeek-V4.1 Engram allocation.
// Adds free 1 GiB HugeTLB pages ONLY for anonymous RAM mode (`req_eg_ram == 2`) with
// `DS4_ENGRAM_HUGE1G=1`; file-backed mmap modes (`1`/`3`) cannot draw from HugeTLB.
constexpr uint64_t effective_engram_ram_avail(uint64_t mem_avail,
                                              int req_eg_ram,
                                              bool huge1g_on,
                                              uint64_t free_huge1g_pages) noexcept {
    if (mem_avail == ~uint64_t{0}) return mem_avail;
    if (req_eg_ram != 2 || !huge1g_on || free_huge1g_pages == 0u) return mem_avail;
    const uint64_t max_pages = (std::numeric_limits<uint64_t>::max() - 1u - mem_avail) >> 30;
    const uint64_t add_bytes = (free_huge1g_pages > max_pages) ? (max_pages << 30) : (free_huge1g_pages << 30);
    return mem_avail + add_bytes;
}

// Budget gate for DeepSeek-V4.1 Engram RAM residency:
//   1. Normal non-HugeTLB `mem_avail` must STILL cover `margin_bytes` (protects OS, ExpertStore, KV host).
//   2. `effective_avail - margin_bytes` must cover `total_eg_bytes`.
constexpr bool engram_ram_budget_ok(uint64_t mem_avail,
                                    uint64_t total_eg_bytes,
                                    uint64_t margin_bytes,
                                    int req_eg_ram,
                                    bool huge1g_on,
                                    uint64_t free_huge1g_pages) noexcept {
    if (mem_avail == ~uint64_t{0} || mem_avail <= margin_bytes) return false;
    const uint64_t eff = effective_engram_ram_avail(mem_avail, req_eg_ram, huge1g_on, free_huge1g_pages);
    if (eff <= margin_bytes) return false;
    return (eff - margin_bytes) >= total_eg_bytes;
}

}  // namespace strata::ds4::s65
