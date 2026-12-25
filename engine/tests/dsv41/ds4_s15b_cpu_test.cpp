// Copyright (c) 2026 Strata contributors (MIT).
// Zero-GPU host unit test for Wave S15B CPU/NUMA L0 isolation, 2 MiB THP buffer allocation,
// multi-NUMA run_all_pools dispatch, IoQueue Dekker wait_any, EgPrefetcher RAII, and
// prefill CPU light-expert SIMD reduction helpers.

#include "ds4_cpu_prefill_kern.cuh"
#include "ds4_engram_io.hpp"
#include "ds4_gguf_cpu.hpp"
#include "ds4_os.hpp"
#include "ds4_pool.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <thread>
#include <vector>

namespace {

using namespace strata::ds4;

int g_fails = 0;
#define CHECK(cond, msg)                                                                                 \
    do {                                                                                                 \
        if (!(cond)) {                                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                       \
            ++g_fails;                                                                                   \
        }                                                                                                \
    } while (0)

void test_l0_isolation() {
    // 1. Dual-socket 48C/96T topology (24 phys cores/socket, 2 HT siblings/core)
    std::vector<std::vector<os::Core>> dual(2);
    for (int i = 0; i < 24; ++i) dual[0].push_back({{i, i + 48}, 0});
    for (int i = 0; i < 24; ++i) dual[1].push_back({{i + 24, i + 72}, 0});

    const os::L0IsolationPlan p = os::plan_l0_isolation(dual, 2, 0);
    CHECK(p.reserved_phys_cores == 4, "dual 48C: expected 4 reserved phys cores");
    CHECK(p.worker_phys_cores == 44, "dual 48C: expected 44 worker phys cores");
    CHECK(p.svc_cpu == 2, "dual 48C: svc_cpu must be core 2 (first non-reserved)");
    CHECK(p.reserved_cpus.size() == 2 && p.reserved_cpus[0].size() == 4 && p.reserved_cpus[1].size() == 4,
          "dual 48C: each socket reserves 2 phys cores = 4 logical CPUs (incl HT)");
    CHECK(p.reserved_cpus[0] == (std::vector<int>{0, 48, 1, 49}), "dual 48C: node 0 L0 CPUs");
    CHECK(p.reserved_cpus[1] == (std::vector<int>{24, 72, 25, 73}), "dual 48C: node 1 L0 CPUs");

    // Verify ZERO overlap between reserved CPUs (incl HTs) and ANY worker CPU (incl HTs)
    std::set<int> res_set;
    for (const auto& nv : p.reserved_cpus)
        for (int c : nv) res_set.insert(c);
    CHECK(res_set.count(p.svc_cpu) == 0, "svc_cpu must not be in reserved_cpus");
    for (const auto& wn : p.worker_nodes)
        for (const os::Core& co : wn)
            for (int c : co.cpus) CHECK(res_set.count(c) == 0, "worker CPU overlaps reserved L0 core/HT");

    // Dispatch CPU selection by PCI NUMA node
    CHECK(os::l0_dispatch_cpus(p, 0) == p.reserved_cpus[0], "pci_node=0 -> node 0 L0 CPUs");
    CHECK(os::l0_dispatch_cpus(p, 1) == p.reserved_cpus[1], "pci_node=1 -> node 1 L0 CPUs");
    CHECK(os::l0_dispatch_cpus(p, -1) == p.reserved_cpus[0], "pci_node=-1 fallback -> node 0 L0 CPUs");
    CHECK(os::l0_dispatch_cpus(p, 99) == p.reserved_cpus[0], "pci_node=99 fallback -> node 0 L0 CPUs");

    // 2. Rollback (free_per_node == 0) and explicit --cpu-threads override
    const os::L0IsolationPlan p0 = os::plan_l0_isolation(dual, 0, 0);
    CHECK(p0.reserved_phys_cores == 0 && p0.worker_phys_cores == 48 && p0.svc_cpu == 0,
          "free=0 rollback must preserve legacy all-48 cores and svc=0");
    CHECK(os::l0_dispatch_cpus(p0, 0).empty(), "free=0 must return empty dispatch CPUs");

    const os::L0IsolationPlan popt = os::plan_l0_isolation(dual, 2, 16);
    CHECK(popt.reserved_phys_cores == 0 && popt.worker_phys_cores == 48 && popt.svc_cpu == 0,
          "explicit --cpu-threads must not silently reserve L0 cores");

    // 3. Small sockets (4-core reserves 0, 5-core reserves 1)
    std::vector<std::vector<os::Core>> tiny4(1);
    for (int i = 0; i < 4; ++i) tiny4[0].push_back({{i}, 0});
    const os::L0IsolationPlan pt4 = os::plan_l0_isolation(tiny4, 2, 0);
    CHECK(pt4.reserved_phys_cores == 0 && pt4.worker_phys_cores == 4 && pt4.svc_cpu == 0,
          "4-core socket must keep all 4 cores as workers");

    std::vector<std::vector<os::Core>> tiny5(1);
    for (int i = 0; i < 5; ++i) tiny5[0].push_back({{i, i + 5}, 0});
    const os::L0IsolationPlan pt5 = os::plan_l0_isolation(tiny5, 2, 0);
    CHECK(pt5.reserved_phys_cores == 1 && pt5.worker_phys_cores == 4 && pt5.svc_cpu == 1,
          "5-core socket reserves 1 core (keeps 4 workers)");
}

void test_thp_alloc() {
    // Sub-2MiB allocations must return empty ThpBuf cleanly (caller falls back to cudaHostAlloc)
    os::ThpBuf small = os::thp_alloc(1024 * 1024, true);
    CHECK(small.ptr == nullptr && small.raw == nullptr && small.pin_bytes == 0,
          "< 2 MiB thp_alloc must return empty ThpBuf");

#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr size_t kHp = (size_t) 2 << 20;
    const size_t req = 4 * kHp + 64;
    os::ThpBuf b = os::thp_alloc(req, true);
    CHECK(b.ptr != nullptr, "Linux >= 2 MiB thp_alloc(force=true) must succeed");
    CHECK(((uintptr_t) b.ptr % kHp) == 0, "thp_alloc ptr must be 2 MiB aligned");
    CHECK(b.pin_bytes >= req && (b.pin_bytes % kHp) == 0, "pin_bytes must be 2 MiB multiple >= req");
    // Write first and last byte of usable pinned region
    auto* bytes = static_cast<uint8_t*>(b.ptr);
    bytes[0] = 0x5A;
    bytes[req - 1] = 0xA5;
    bytes[b.pin_bytes - 1] = 0x3C;
    CHECK(bytes[0] == 0x5A && bytes[req - 1] == 0xA5 && bytes[b.pin_bytes - 1] == 0x3C,
          "thp_alloc memory read/write check");
    os::thp_free(b);
    CHECK(b.ptr == nullptr && b.raw == nullptr && b.raw_bytes == 0 && b.pin_bytes == 0,
          "thp_free must reset ThpBuf");
#endif
}

void test_run_all_pools() {
    auto verify_case = [](std::vector<std::unique_ptr<Pool>>& pools, const char* label) {
        const int sizes[] = {0, 1, 3, 15, 64, 513, 2048};
        for (int n : sizes) {
            std::vector<std::atomic<int>> hits((size_t) n);
            for (int i = 0; i < n; ++i) hits[(size_t) i].store(0, std::memory_order_relaxed);
            run_all_pools(pools, n, [&](int idx) {
                if (idx >= 0 && idx < n) hits[(size_t) idx].fetch_add(1, std::memory_order_relaxed);
            });
            for (int i = 0; i < n; ++i) {
                if (hits[(size_t) i].load(std::memory_order_relaxed) != 1) {
                    std::fprintf(stderr, "FAIL run_all_pools(%s, n=%d): idx %d hit %d times\n",
                                 label, n, i, hits[(size_t) i].load());
                    ++g_fails;
                    break;
                }
            }
        }
    };

    {
        std::vector<std::unique_ptr<Pool>> p1;
        p1.push_back(std::make_unique<Pool>(3));
        verify_case(p1, "1-pool");
    }
    {
        std::vector<std::unique_ptr<Pool>> p2;
        p2.push_back(std::make_unique<Pool>(3));
        p2.push_back(std::make_unique<Pool>(4));
        verify_case(p2, "2-pool-balanced");
    }
    {
        // Regression test: secondary pool with 0 worker threads (size()==1) must NOT deadlock
        std::vector<std::unique_ptr<Pool>> p0w;
        p0w.push_back(std::make_unique<Pool>(2));
        p0w.push_back(std::make_unique<Pool>(0));
        verify_case(p0w, "2-pool-zero-secondary");
    }
}

void test_io_queue_dekker() {
    IoQueue io(2);
    std::vector<uint8_t> src(4096), dst(4096);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t) (i * 31u + 7u);
    for (int iter = 0; iter < 150; ++iter) {
        std::atomic<int> left{1};
        std::atomic<bool> bad{false};
        IoQueue::Job j{};
        j.mem = src.data();
        j.dst = dst.data();
        j.len = src.size();
        j.left = &left;
        j.bad = &bad;
        dst[0] = 0;
        dst[4095] = 0;
        io.push(&j, 1, false);
        while (left.load(std::memory_order_acquire) > 0) io.wait_any(2000);
        CHECK(!bad.load(std::memory_order_acquire) && left.load(std::memory_order_acquire) == 0 &&
                  dst[0] == src[0] && dst[4095] == src[4095],
              "IoQueue Dekker wait_any missed completion or corrupted data");
    }
}

void test_eg_prefetcher() {
    {
        EgPrefetcher pf;
        std::atomic<int> sum{0};
        for (int k = 0; k < 100; ++k) {
            pf.submit([&sum, k] { sum.fetch_add(k + 1, std::memory_order_relaxed); });
            pf.wait();
        }
        CHECK(sum.load() == 5050, "EgPrefetcher 100-chunk sum");
    }
    // Early RAII teardown while a job is actively in flight must join cleanly
    std::atomic<bool> finished{false};
    {
        EgPrefetcher pf;
        pf.submit([&finished] {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            finished.store(true, std::memory_order_release);
        });
    }
    CHECK(finished.load(std::memory_order_acquire), "EgPrefetcher destructor must finish in-flight job");
}

void test_prefill_cpu_helpers() {
    CHECK(parse_prefill_cpu_max_env("4", "8") == 4, "DS4_PREFILL_CPU_MAX beats alias");
    CHECK(parse_prefill_cpu_max_env(nullptr, "4") == 4, "DS4_PROMPT_CPU_LIGHT alias works");
    CHECK(parse_prefill_cpu_max_env("", "6") == 6, "empty primary falls through to alias");
    CHECK(parse_prefill_cpu_max_env(nullptr, nullptr) == 0, "default 0 (opt-in)");
    CHECK(parse_prefill_cpu_max_env("-3", "4") == 0, "negative clamped to 0");

    // Parity test for prefill_cpu_reduce_row with gg::iq_cpu_reduce_weighted across stack (n<=32) & heap (n>32)
    constexpr int D = 515;   // deliberately non-multiple of 16 to cover AVX-512 tail loop
    const int counts[] = {1, 2, 4, 8, 33};
    std::vector<float> yd((size_t) 40 * D);
    for (size_t i = 0; i < yd.size(); ++i) yd[i] = std::sin((float) i * 0.017f) * 1.3f;
    for (int n : counts) {
        std::vector<int> slots((size_t) n);
        std::vector<float> wts((size_t) n);
        for (int k = 0; k < n; ++k) {
            slots[(size_t) k] = (k * 7 + 3) % 40;
            wts[(size_t) k] = 0.05f + 0.03f * (float) (k % 9);
        }
        std::vector<float> got(D, -1.0f), ref(D, 0.0f);
        prefill_cpu_reduce_row(got.data(), yd.data(), D, slots.data(), wts.data(), 0, n, gguf::iq_cpu_reduce_weighted);
        for (int d = 0; d < D; ++d) {
            float acc = yd[(size_t) slots[0] * D + d] * wts[0];
            for (int k = 1; k < n; ++k) acc = std::fma(yd[(size_t) slots[(size_t) k] * D + d], wts[(size_t) k], acc);
            ref[(size_t) d] = acc;
        }
        float max_diff = 0.0f;
        for (int d = 0; d < D; ++d) max_diff = std::max(max_diff, std::fabs(got[(size_t) d] - ref[(size_t) d]));
        CHECK(n == 1 ? (max_diff == 0.0f) : (max_diff <= 1e-5f),
              "prefill_cpu_reduce_row + iq_cpu_reduce_weighted parity");
    }
}

}  // namespace

int main() {
    test_l0_isolation();
    test_thp_alloc();
    test_run_all_pools();
    test_io_queue_dekker();
    test_eg_prefetcher();
    test_prefill_cpu_helpers();
    if (g_fails != 0) {
        std::fprintf(stderr, "ds4_s15b_cpu_test: %d FAILURE(s)\n", g_fails);
        return 1;
    }
    std::printf("ds4_s15b_cpu_test: ALL PASS\n");
    return 0;
}
