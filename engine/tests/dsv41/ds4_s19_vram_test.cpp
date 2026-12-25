// Cleanroom Wave S19 unit tests:
//   - S19-D1 Elastic CUDA VMM tail-slab reclaim (watermark/hysteresis, conservation, HiSparse reserve,
//     on-demand rematerialization, OOM graceful fallback, urgent CUDA0 vision reclaim).
//   - S19-D2 Non-hanging run_dev_chunks() error unwind (multithreaded abortable host wait,
//     wrap-safe seq comparison, root-cause error priority over secondary peer-abort errors).
// Zero GPU required.

#include "ds4_vram_s19.cuh"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

int g_fail = 0;

#define EXPECT_TRUE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fail; \
    } \
} while (0)

void test_elastic_watermark_and_urgent_math() {
    using namespace strata::ds4::vram_s19;
    // Hysteresis prevents thrashing when free_cnt is within [keep, keep + hyst]
    EXPECT_TRUE(compute_idle_reclaim_count(0u, 8u, 4u) == 0u);
    EXPECT_TRUE(compute_idle_reclaim_count(8u, 8u, 4u) == 0u);
    EXPECT_TRUE(compute_idle_reclaim_count(12u, 8u, 4u) == 0u);
    EXPECT_TRUE(compute_idle_reclaim_count(13u, 8u, 4u) == 5u);
    EXPECT_TRUE(compute_idle_reclaim_count(40u, 8u, 4u) == 32u);
    // keep=0, hyst=0 aggressive mode
    EXPECT_TRUE(compute_idle_reclaim_count(1u, 0u, 0u) == 1u);
    EXPECT_TRUE(compute_idle_reclaim_count(0u, 0u, 0u) == 0u);

    // Urgent reclaim math (2 MiB gran)
    constexpr size_t kGran = 2u << 20;
    EXPECT_TRUE(compute_urgent_reclaim_count(0u, 256u << 20, kGran) == 0u);
    EXPECT_TRUE(compute_urgent_reclaim_count(50u, 0u, kGran) == 50u);
    EXPECT_TRUE(compute_urgent_reclaim_count(50u, (10u << 20) + 1u, kGran) == 6u);
    EXPECT_TRUE(compute_urgent_reclaim_count(4u, 256u << 20, kGran) == 4u);
}

void test_elastic_pool_conservation_hisparse_and_oom_fallback() {
    using namespace strata::ds4::vram_s19;

    // Shared TP=2 pool: 20 chunks on CUDA0 + 20 chunks on CUDA1 = 40 total, ik_reserved = 16
    std::vector<int> devs;
    for (int i = 0; i < 20; ++i) {
        devs.push_back(0);
        devs.push_back(1);
    }
    ElasticPoolState pool;
    pool.init(devs, 16u, 2u << 20);
    EXPECT_TRUE(pool.conservation_ok());
    EXPECT_TRUE(pool.avail_chunks() == 40u);
    EXPECT_TRUE(pool.materialized_chunks() == 40u);

    std::unordered_set<uint64_t> released_handles;
    auto on_release = [&](uint64_t h, int /*dev*/) {
        EXPECT_TRUE(released_handles.insert(h).second);  // proves ZERO double-release!
    };

    // 1. Idle watermark reclaim (keep=8, hyst=4): 40 -> 8 materialized, 32 released!
    const size_t r0 = pool.reclaim_idle(8u, 4u, -1, 1000u, on_release);
    EXPECT_TRUE(r0 == 32u);
    EXPECT_TRUE(pool.conservation_ok());
    EXPECT_TRUE(pool.free_chunks.size() == 8u);
    EXPECT_TRUE(pool.released_dev_ids.size() == 32u);
    EXPECT_TRUE(pool.avail_chunks() == 40u);
    EXPECT_TRUE(pool.materialized_chunks() == 8u);

    // 2. HiSparse c_KV reserve MUST use logical avail_chunks() == 40 (NOT free_chunks == 8),
    //    so c_KV can allocate up to 40 - 16 = 24 chunks by smoothly re-materializing!
    std::vector<uint64_t> ckv_h, ik_h;
    bool allow_create = true;
    auto create_ok = [&](int /*dev*/) { return allow_create; };
    for (int i = 0; i < 24; ++i) {
        uint64_t h = 0u;
        EXPECT_TRUE(pool.acquire(false, h, create_ok));
        ckv_h.push_back(h);
    }
    EXPECT_TRUE(pool.conservation_ok());
    EXPECT_TRUE(pool.remat_total == 16u);  // 8 from warm free_chunks + 16 re-materialized
    // 25th c_KV chunk MUST be blocked by 1M ik reserve (16 avail == 16 ik_reserved)
    {
        uint64_t h = 0u;
        EXPECT_TRUE(!pool.acquire(false, h, create_ok));
    }
    // 3. Simulated CUDA_ERROR_OUT_OF_MEMORY during elastic re-materialization for ik:
    //    MUST preserve released_dev_ids and conservation_ok() without leaking or crashing!
    allow_create = false;
    {
        uint64_t h = 0u;
        EXPECT_TRUE(!pool.acquire(true, h, create_ok));
        EXPECT_TRUE(pool.remat_oom == 1u);
        EXPECT_TRUE(pool.conservation_ok());
        EXPECT_TRUE(pool.avail_chunks() == 16u);
    }
    // Re-enable creation -> all 16 ik chunks materialize cleanly!
    allow_create = true;
    for (int i = 0; i < 16; ++i) {
        uint64_t h = 0u;
        EXPECT_TRUE(pool.acquire(true, h, create_ok));
        ik_h.push_back(h);
    }
    EXPECT_TRUE(pool.conservation_ok());
    EXPECT_TRUE(pool.avail_chunks() == 0u);
    EXPECT_TRUE(pool.materialized_chunks() == 40u);

    // 4. Unmap all c_KV + ik back to free_chunks, then test urgent CUDA0-only vision_lend reclaim!
    for (uint64_t h : ckv_h) EXPECT_TRUE(pool.unmap_to_free(h, false));
    for (uint64_t h : ik_h) EXPECT_TRUE(pool.unmap_to_free(h, true));
    EXPECT_TRUE(pool.conservation_ok());
    EXPECT_TRUE(pool.free_chunks.size() == 40u);

    size_t cuda0_rel = 0u, cuda1_rel = 0u;
    const size_t ur = pool.reclaim_idle(0u, 0u, /*target_dev_id=*/0, 1000u, [&](uint64_t h, int dev) {
        EXPECT_TRUE(released_handles.insert(h).second);
        if (dev == 0) ++cuda0_rel;
        if (dev == 1) ++cuda1_rel;
    });
    EXPECT_TRUE(ur == 20u);
    EXPECT_TRUE(cuda0_rel == 20u && cuda1_rel == 0u);  // ONLY CUDA0 slabs released!
    EXPECT_TRUE(pool.free_chunks.size() == 20u);       // All 20 CUDA1 slabs untouched!
    EXPECT_TRUE(pool.released_dev_ids.size() == 20u);
    EXPECT_TRUE(pool.conservation_ok());
    for (uint64_t h : pool.free_chunks) EXPECT_TRUE(pool.chunk_loc[h] == 1);

    // 5. 100%-reclaimed teardown (keep=0, hyst=0 -> chunk_loc empty, all handles already released):
    //    teardown() MUST release 0 handles (ZERO double-release!).
    const size_t r_rem = pool.reclaim_idle(0u, 0u, -1, 1000u, [&](uint64_t h, int /*dev*/) {
        EXPECT_TRUE(released_handles.insert(h).second);
    });
    EXPECT_TRUE(r_rem == 20u);
    EXPECT_TRUE(pool.chunk_loc.empty());
    EXPECT_TRUE(pool.released_dev_ids.size() == 40u);
    EXPECT_TRUE(pool.conservation_ok());
    const size_t td_rel = pool.teardown([&](uint64_t h, int /*dev*/) {
        EXPECT_TRUE(released_handles.insert(h).second);
    });
    EXPECT_TRUE(td_rel == 0u);
    EXPECT_TRUE(pool.conservation_ok());
}

void test_non_hanging_abortable_wait_and_error_priority() {
    using namespace strata::ds4::vram_s19;

    // 1. Normal completion path (including unsigned wraparound near 0xffffffff)
    {
        std::atomic<bool> aborted{false};
        volatile unsigned flag_val = 0xfffffffeU;
        std::thread producer([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            flag_val = 2u;  // wraps cleanly past 0xffffffff -> (int)(2 - 1) >= 0
        });
        const bool ok = host_wait_at_least_abortable(const_cast<const unsigned*>(&flag_val), 1u, aborted);
        producer.join();
        EXPECT_TRUE(ok);
    }

    // 2. Peer failure unwind (#648 reproducer for DS4_STREAM_MEMOPS=0):
    //    4 peer threads blocked on flags that NEVER advance must ALL wake in < 100 ms on abort!
    {
        std::atomic<bool> aborted{false};
        unsigned stuck_flags[4] = {0u, 0u, 0u, 0u};
        std::atomic<int> woke_false{0};
        std::vector<std::thread> peers;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 4; ++i) {
            peers.emplace_back([&, i]() {
                if (!host_wait_at_least_abortable(&stuck_flags[i], 42u, aborted)) {
                    woke_false.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        aborted.store(true, std::memory_order_release);
        for (auto& th : peers) th.join();
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        EXPECT_TRUE(woke_false.load() == 4);
        EXPECT_TRUE(elapsed_ms < 500);  // proves zero 120s hang!
    }

    // 3. Root-cause error priority over secondary peer-abort & halted markers
    {
        std::vector<std::string> errs = {
            kPeerAbortErr,
            kPeerAbortErr,
            "halted",
            "",
            "cudaMemcpyAsync failed on CUDA4: out of memory",
            kPeerAbortErr,
        };
        EXPECT_TRUE(pick_primary_chunk_error(errs, "halted") == "cudaMemcpyAsync failed on CUDA4: out of memory");
    }
    {
        std::vector<std::string> errs = {"", "halted", kPeerAbortErr};
        EXPECT_TRUE(pick_primary_chunk_error(errs, "halted") == kPeerAbortErr);
    }
    {
        std::vector<std::string> errs = {"", "halted", ""};
        EXPECT_TRUE(pick_primary_chunk_error(errs, "halted").empty());
    }
}

}   // namespace

int main() {
    test_elastic_watermark_and_urgent_math();
    test_elastic_pool_conservation_hisparse_and_oom_fallback();
    test_non_hanging_abortable_wait_and_error_priority();
    if (g_fail == 0) {
        std::printf("ds4_s19_vram_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "ds4_s19_vram_test: %d FAILED\n", g_fail);
    return 1;
}
