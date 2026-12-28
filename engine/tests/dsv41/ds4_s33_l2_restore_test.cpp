// Wave S33 pure-CPU unit test: Zero-Stall Idle-Slot L2 Restore & Parallel HiSparse Spill Memcpy.
#include "ds4_l2_restore_s33.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s33;

    // 1. Policy checks for bypass_pre_sync
    std::vector<int> active = {0, 2, 5, 11};
    CHECK(can_bypass_pre_restore_sync(true, 7, &active, true), "idle slot not in active_seqs bypasses pre-sync");
    CHECK(!can_bypass_pre_restore_sync(true, 5, &active, true), "slot present in active_seqs MUST NOT bypass pre-sync");
    CHECK(!can_bypass_pre_restore_sync(false, 7, &active, true), "no DMA stream MUST NOT bypass pre-sync");
    CHECK(!can_bypass_pre_restore_sync(true, 7, &active, false), "disabled env flag MUST NOT bypass pre-sync");
    CHECK(can_bypass_pre_restore_sync(true, 3, nullptr, true), "null active_seqs (drained WARM/PREFETCH) bypasses pre-sync");

    // 2. Parallel threshold checks
    CHECK(!should_parallel_host_copy(1, 32u << 20), "single job runs inline");
    CHECK(!should_parallel_host_copy(4, 2u << 20), "small total (<4 MiB) runs inline");
    CHECK(should_parallel_host_copy(4, 16u << 20), "4-stage 16 MiB HiSparse restore runs in parallel");

    // 3. Bit-exact parallel copy correctness across 4 stages (16 MiB total)
    constexpr size_t kChunk = 4u << 20;
    std::vector<std::vector<uint8_t>> srcs(4), dsts(4);
    std::vector<HostCopyJob> jobs;
    for (size_t i = 0; i < 4; ++i) {
        srcs[i].resize(kChunk);
        dsts[i].assign(kChunk, 0u);
        for (size_t j = 0; j < kChunk; j += 4093) srcs[i][j] = (uint8_t) ((i * 37 + j) & 0xFF);
        srcs[i].back() = (uint8_t) (0xA0 + i);
        jobs.push_back({dsts[i].data(), srcs[i].data(), kChunk});
    }
    execute_host_copy_jobs(jobs);
    for (size_t i = 0; i < 4; ++i) {
        CHECK(dsts[i] == srcs[i], "parallel HiSparse memcpy must be bit-exact");
    }

    if (g_fail == 0) {
        std::printf("ds4_s33_l2_restore_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
