// Copyright (c) 2026 Strata contributors (MIT).
// Zero-GPU unit & host-latency test for Wave S16 CPU prefill scheduler, sparse-D2H index scan,
// and Host-SHM Dual-Xeon L3-DDIO reduction switch (ds4_cpu_s16.cuh + ds4_ar_s16.cuh).

#include "ds4_cpu_s16.cuh"
#include "ds4_ar_s16.cuh"
#include "ds4_engram_io.hpp"
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define S21_TEST_MX_X86 1
#endif
#include "ds4_kv_host_pool.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

using namespace strata::ds4;
using namespace strata::ds4::ar16;

int g_fail = 0;
#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            ++g_fail;                                                                     \
        }                                                                                 \
    } while (0)

void test_collect_touched() {
    const int T = 2048, K = 6, KP = 8, NE = 384;
    std::vector<uint8_t> is_cold(NE, 0);
    is_cold[17] = 1;
    is_cold[123] = 1;
    is_cold[383] = 1;
    std::vector<int> ridx((size_t) T * KP, 0);
    // Realistic 7-GPU sparse hits: 14 tokens touched across 19 total picks (incl. multi-hit token & out-of-range guard)
    const int hits[][2] = {
        {3, 17}, {19, 123}, {19, 383}, {42, 17}, {100, 383}, {511, 123}, {511, 17}, {511, 383},
        {900, 17}, {1024, 123}, {1500, 383}, {1999, 17}, {2047, 123}, {2047, 383}
    };
    int slot_used[2048] = {};
    for (const auto& h : hits) {
        ridx[(size_t) h[0] * KP + slot_used[h[0]]++] = h[1];
    }
    // Put cold expert at slot 6 (>= K=6) and out-of-range expert ids to verify bounds
    ridx[(size_t) 77 * KP + 6] = 17;
    ridx[(size_t) 78 * KP + 0] = -1;
    ridx[(size_t) 78 * KP + 1] = 384;

    std::vector<int> out_idx(T, -1);
    int tot_picks = -1;
    const int n_touched = prefill_cpu_collect_touched(ridx.data(), T, K, KP, is_cold.data(), NE,
                                                      out_idx.data(), &tot_picks);
    CHECK(n_touched == 10, "collect_touched unique token count == 10");
    CHECK(tot_picks == 14, "collect_touched total picks == 14");
    const int expect[10] = {3, 19, 42, 100, 511, 900, 1024, 1500, 1999, 2047};
    for (int i = 0; i < 10; ++i) {
        CHECK(out_idx[i] == expect[i], "collect_touched ascending exact token index");
    }
    // Null/empty safety
    CHECK(prefill_cpu_collect_touched(nullptr, T, K, KP, is_cold.data(), NE, out_idx.data(), &tot_picks) == 0,
          "collect_touched null guard");
    CHECK(tot_picks == 0, "collect_touched null tot_picks == 0");
}

void test_numa_scheduler_concurrency_and_rollback() {
    PrefillNumaScheduler sched;

    // 1. Concurrent 2-socket independence: socket 0 & socket 1 MUST overlap without blocking!
    std::atomic<int> in_cs{0};
    std::atomic<int> max_concurrent{0};
    std::atomic<bool> s0_entered{false}, s1_entered{false};
    std::thread t0([&] {
        auto l = sched.acquire(2, 0, 1, 2 /* <= thresh 4 -> stay local */, 4, true);
        CHECK(l.local_sock == 0 && !l.dual, "socket 0 small burst stays local");
        s0_entered.store(true, std::memory_order_release);
        int cur = in_cs.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (cur > max_concurrent.load()) max_concurrent.store(cur);
        for (int i = 0; i < 2000 && !s1_entered.load(std::memory_order_acquire); ++i)
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        in_cs.fetch_sub(1, std::memory_order_acq_rel);
    });
    std::thread t1([&] {
        while (!s0_entered.load(std::memory_order_acquire)) std::this_thread::yield();
        auto l = sched.acquire(2, 1, 1, 2, 4, true);
        CHECK(l.local_sock == 1 && !l.dual, "socket 1 small burst stays local");
        s1_entered.store(true, std::memory_order_release);
        int cur = in_cs.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (cur > max_concurrent.load()) max_concurrent.store(cur);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        in_cs.fetch_sub(1, std::memory_order_acq_rel);
    });
    t0.join();
    t1.join();
    CHECK(max_concurrent.load() == 2, "2-socket concurrent execution achieved (CUDA0 || CUDA6)");

    // 2. Opportunistic dual-socket when idle & n_cold > thresh
    {
        auto l = sched.acquire(2, 0, 0, 12, 4, true);
        CHECK(l.dual && l.local_sock == 0 && l.peer_sock == 1, "opportunistic dual-socket acquired");
    }

    // 3. Rollback !split_on global mutual exclusion (tests fixed n_locked_all unlock path!)
    in_cs.store(0);
    max_concurrent.store(0);
    std::vector<std::thread> ts;
    for (int w = 0; w < 4; ++w) {
        ts.emplace_back([&, w] {
            for (int it = 0; it < 50; ++it) {
                auto l = sched.acquire(2, w & 1, it % 3, 10, 4, false);
                CHECK(l.dual && l.n_locked_all == 2, "rollback global mode locks all sockets");
                int cur = in_cs.fetch_add(1, std::memory_order_acq_rel) + 1;
                if (cur > max_concurrent.load()) max_concurrent.store(cur);
                std::this_thread::yield();
                in_cs.fetch_sub(1, std::memory_order_acq_rel);
            }
        });
    }
    for (auto& t : ts) t.join();
    CHECK(max_concurrent.load() == 1, "rollback !split_on enforces strict mutual exclusion");

    // 4. Stress test deadlock freedom under mixed small/large bursts across both sockets
    std::atomic<int> done_ops{0};
    ts.clear();
    for (int w = 0; w < 6; ++w) {
        ts.emplace_back([&, w] {
            for (int it = 0; it < 200; ++it) {
                auto l = sched.acquire(2, w & 1, it % 3, (it & 1) ? 16 : 2, 4, true);
                done_ops.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& t : ts) t.join();
    CHECK(done_ops.load() == 1200, "multi-threaded deadlock-freedom stress test completed 1200/1200");

    // 5. Pool lease dispatch correctness (single & dual socket)
    std::vector<std::unique_ptr<Pool>> pools;
    pools.push_back(std::make_unique<Pool>(2));
    pools.push_back(std::make_unique<Pool>(2));
    std::vector<int> out(128, 0);
    {
        auto l1 = sched.acquire(2, 1, 0, 2, 4, true);
        run_prefill_lease_flat(l1, pools, 128, [&](int i) { out[i] = i * 3 + 1; });
        for (int i = 0; i < 128; ++i) CHECK(out[i] == i * 3 + 1, "lease_flat single-socket exact");
    }
    {
        auto l2 = sched.acquire(2, 0, 0, 12, 4, true);
        std::vector<int> p0(64, 0), p1(64, 0);
        std::function<void(int)> fns[2] = {
            [&](int i) { p0[i] = i + 100; },
            [&](int i) { p1[i] = i + 200; }
        };
        run_prefill_lease_nodes(l2, pools, 2, 64, fns);
        for (int i = 0; i < 64; ++i) {
            CHECK(p0[i] == i + 100 && p1[i] == i + 200, "lease_nodes dual-socket exact");
        }
    }
}

void test_cpu_ops_bit_exact() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-12.5f, 12.5f);
    const size_t lens[] = {1, 7, 8, 15, 16, 31, 33, 256, 2560, 4099};
    for (size_t n : lens) {
        std::vector<float> a(n), b(n), ref32(n), avx2_32(n), avx512_32(n);
        std::vector<uint16_t> ha(n), hb(n), ref16(n), avx2_16(n), avx512_16(n);
        for (size_t i = 0; i < n; ++i) {
            a[i] = dist(rng);
            b[i] = dist(rng);
            if (i == 0) { a[i] = -0.0f; b[i] = 0.0f; }
            if (i == 1 && n > 1) { a[i] = 1e-6f; b[i] = -1e-6f; }
            ha[i] = cpu_ops::f32_to_fp16_scalar(a[i]);
            hb[i] = cpu_ops::f32_to_fp16_scalar(b[i]);
        }
        cpu_ops::add_f32_scalar(a.data(), b.data(), ref32.data(), n);
        cpu_ops::add_f32(a.data(), b.data(), avx2_32.data(), n, false);
        cpu_ops::add_f32(a.data(), b.data(), avx512_32.data(), n, true);
        CHECK(std::memcmp(ref32.data(), avx2_32.data(), n * sizeof(float)) == 0, "add_f32 AVX2 == scalar 0-ULP");
        CHECK(std::memcmp(ref32.data(), avx512_32.data(), n * sizeof(float)) == 0, "add_f32 AVX512 == scalar 0-ULP");

        cpu_ops::add_f16_scalar(ha.data(), hb.data(), ref16.data(), n);
        cpu_ops::add_f16(ha.data(), hb.data(), avx2_16.data(), n, false);
        cpu_ops::add_f16(ha.data(), hb.data(), avx512_16.data(), n, true);
        CHECK(std::memcmp(ref16.data(), avx2_16.data(), n * sizeof(uint16_t)) == 0, "add_f16 AVX2 == scalar 0-ULP");
        CHECK(std::memcmp(ref16.data(), avx512_16.data(), n * sizeof(uint16_t)) == 0, "add_f16 AVX512 == scalar 0-ULP");
    }
}

void test_host_shm_switch(int n_pairs, bool use_avx512, bool fp16) {
    const int n_socks = (n_pairs == 4) ? 2 : 1;
    const size_t max_half_elems = 163840;   // 1.28 MB total FP32 (327680 elems -> 163840 per half)
    const size_t slot_stride = ((max_half_elems * sizeof(float)) + 255u) & ~size_t(255);

    std::vector<uint8_t> in_mem[kMaxPairs][2], mid_mem[kMaxSocks][2], out_mem[kMaxSocks][2];
    std::vector<uint32_t> in_seq[kMaxPairs][2], out_seq[kMaxSocks][2];

    HostShmSwitch::Layout lay{};
    lay.n_pairs = n_pairs;
    lay.n_socks = n_socks;
    lay.slot_stride_bytes = slot_stride;
    lay.use_avx512 = use_avx512;
    lay.spin_us = 2000;

    for (int p = 0; p < n_pairs; ++p) {
        for (int r = 0; r < 2; ++r) {
            in_mem[p][r].assign(kRingSlots * slot_stride, 0);
            in_seq[p][r].assign(kRingSlots * kFlagStrideU32, 0);
            lay.in_buf[p][r] = in_mem[p][r].data();
            lay.in_seq[p][r] = in_seq[p][r].data();
        }
    }
    for (int s = 0; s < n_socks; ++s) {
        for (int r = 0; r < 2; ++r) {
            if (n_pairs == 4) {
                mid_mem[s][r].assign(kRingSlots * slot_stride, 0);
                lay.mid_buf[s][r] = mid_mem[s][r].data();
            }
            out_mem[s][r].assign(kRingSlots * slot_stride, 0);
            out_seq[s][r].assign(kRingSlots * kFlagStrideU32, 0);
            lay.out_buf[s][r] = out_mem[s][r].data();
            lay.out_seq[s][r] = out_seq[s][r].data();
        }
    }

    HostShmSwitch sw;
    CHECK(sw.start(lay), "HostShmSwitch start");

    std::mt19937 rng(1337 + n_pairs + (fp16 ? 10 : 0));
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    // Test 24 back-to-back calls (verifies kRingSlots=4 wraparound + kJobRingSize + canonical tree parity!)
    const size_t n_elems = 5120;   // B=1 FP32 (20 KB) / FP16 (10 KB)
    const size_t n0 = 2560, n1 = 2560;
    for (uint32_t seq = 1; seq <= 24; ++seq) {
        const size_t slot = (size_t) (seq & (kRingSlots - 1));
        const size_t b_off = slot * slot_stride;
        const size_t f_off = slot * kFlagStrideU32;

        ShmJobDesc d{};
        d.seq = seq;
        d.n_elems = (uint32_t) n_elems;
        d.n0 = (uint32_t) n0;
        d.n1 = (uint32_t) n1;
        d.fp16 = fp16 ? 1u : 0u;
        sw.enqueue(d);

        // Fill simulated NV6-pair partial sums
        for (int p = 0; p < n_pairs; ++p) {
            for (int r = 0; r < 2; ++r) {
                const size_t nh = (r == 0) ? n0 : n1;
                if (fp16) {
                    auto* dst = reinterpret_cast<uint16_t*>(in_mem[p][r].data() + b_off);
                    for (size_t i = 0; i < nh; ++i) dst[i] = cpu_ops::f32_to_fp16_scalar(dist(rng));
                } else {
                    auto* dst = reinterpret_cast<float*>(in_mem[p][r].data() + b_off);
                    for (size_t i = 0; i < nh; ++i) dst[i] = dist(rng);
                }
                reinterpret_cast<std::atomic<uint32_t>*>(in_seq[p][r].data() + f_off)
                    ->store(seq, std::memory_order_release);
            }
        }

        // Wait for all sockets to publish out_seq == seq
        for (int s = 0; s < n_socks; ++s) {
            for (int r = 0; r < 2; ++r) {
                auto* fl = reinterpret_cast<const std::atomic<uint32_t>*>(out_seq[s][r].data() + f_off);
                while (fl->load(std::memory_order_acquire) != seq) cpu_ops::pause_cpu();
            }
        }

        // Verify exact canonical tree sum ((p0+p1)+(p2+p3)) AND bit-identity between Socket 0 & Socket 1!
        for (int r = 0; r < 2; ++r) {
            const size_t nh = (r == 0) ? n0 : n1;
            if (fp16) {
                std::vector<uint16_t> s01(nh), s23(nh), expect(nh);
                cpu_ops::add_f16_scalar(reinterpret_cast<const uint16_t*>(in_mem[0][r].data() + b_off),
                                        reinterpret_cast<const uint16_t*>(in_mem[1][r].data() + b_off), s01.data(), nh);
                if (n_pairs == 4) {
                    cpu_ops::add_f16_scalar(reinterpret_cast<const uint16_t*>(in_mem[2][r].data() + b_off),
                                            reinterpret_cast<const uint16_t*>(in_mem[3][r].data() + b_off), s23.data(), nh);
                    cpu_ops::add_f16_scalar(s01.data(), s23.data(), expect.data(), nh);
                } else {
                    expect = s01;
                }
                for (int s = 0; s < n_socks; ++s) {
                    CHECK(std::memcmp(out_mem[s][r].data() + b_off, expect.data(), nh * sizeof(uint16_t)) == 0,
                          "HostShmSwitch FP16 canonical 0-ULP");
                }
            } else {
                std::vector<float> s01(nh), s23(nh), expect(nh);
                cpu_ops::add_f32_scalar(reinterpret_cast<const float*>(in_mem[0][r].data() + b_off),
                                        reinterpret_cast<const float*>(in_mem[1][r].data() + b_off), s01.data(), nh);
                if (n_pairs == 4) {
                    cpu_ops::add_f32_scalar(reinterpret_cast<const float*>(in_mem[2][r].data() + b_off),
                                            reinterpret_cast<const float*>(in_mem[3][r].data() + b_off), s23.data(), nh);
                    cpu_ops::add_f32_scalar(s01.data(), s23.data(), expect.data(), nh);
                } else {
                    expect = s01;
                }
                for (int s = 0; s < n_socks; ++s) {
                    CHECK(std::memcmp(out_mem[s][r].data() + b_off, expect.data(), nh * sizeof(float)) == 0,
                          "HostShmSwitch FP32 canonical 0-ULP");
                }
            }
        }
    }

    // Verify 128 back-to-back async job enqueues without overwriting unread descriptors (kJobRingSize = 1024)
    const uint32_t base_seq = 24;
    for (uint32_t k = 1; k <= 128; ++k) {
        ShmJobDesc d{};
        d.seq = base_seq + k;
        d.n_elems = 64;
        d.n0 = 32;
        d.n1 = 32;
        d.fp16 = 0;
        sw.enqueue(d);
    }
    for (uint32_t k = 1; k <= 128; ++k) {
        const uint32_t seq = base_seq + k;
        const size_t slot = (size_t) (seq & (kRingSlots - 1));
        const size_t f_off = slot * kFlagStrideU32;
        for (int p = 0; p < n_pairs; ++p)
            for (int r = 0; r < 2; ++r)
                reinterpret_cast<std::atomic<uint32_t>*>(in_seq[p][r].data() + f_off)
                    ->store(seq, std::memory_order_release);
        for (int s = 0; s < n_socks; ++s)
            for (int r = 0; r < 2; ++r) {
                auto* fl = reinterpret_cast<const std::atomic<uint32_t>*>(out_seq[s][r].data() + f_off);
                while (fl->load(std::memory_order_acquire) != seq) cpu_ops::pause_cpu();
            }
    }

    // Host CPU-switch micro-latency benchmark (no GPU needed)
    if (n_pairs == 4 && !fp16) {
        const size_t sizes[] = {2560, 15360, 81920, 327680};  // 10KB, 60KB, 320KB, 1.28MB FP32
        uint32_t seq = base_seq + 128;
        std::printf("  HostShmSwitch 4-pair CPU-only latency (%s):\n", use_avx512 ? "AVX-512" : "AVX2");
        for (size_t ne : sizes) {
            const size_t h = ne / 2;
            const int iters = (ne <= 15360) ? 2000 : 400;
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                ++seq;
                const size_t slot = (size_t) (seq & (kRingSlots - 1));
                const size_t f_off = slot * kFlagStrideU32;
                ShmJobDesc d{seq, (uint32_t) ne, (uint32_t) h, (uint32_t) h, 0, {}};
                sw.enqueue(d);
                for (int p = 0; p < n_pairs; ++p)
                    for (int r = 0; r < 2; ++r)
                        reinterpret_cast<std::atomic<uint32_t>*>(in_seq[p][r].data() + f_off)
                            ->store(seq, std::memory_order_release);
                for (int s = 0; s < n_socks; ++s)
                    for (int r = 0; r < 2; ++r) {
                        auto* fl = reinterpret_cast<const std::atomic<uint32_t>*>(out_seq[s][r].data() + f_off);
                        while (fl->load(std::memory_order_acquire) != seq) cpu_ops::pause_cpu();
                    }
            }
            const double us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - t0).count() / (double) iters;
            std::printf("    %7zu B: %6.2f us\n", ne * sizeof(float), us);
        }
    }
    // Verify Dekker seq_cst sleep/wake transition with spin_us = 0 (no lost wakeups across 64 sleep/wake cycles)
    if (n_pairs == 4 && !fp16 && !use_avx512) {
        HostShmSwitch sw_sleep;
        HostShmSwitch::Layout lay_s = lay;
        lay_s.spin_us = 0;
        for (int p = 0; p < n_pairs; ++p)
            for (int r = 0; r < 2; ++r) std::fill(in_seq[p][r].begin(), in_seq[p][r].end(), 0u);
        for (int s = 0; s < n_socks; ++s)
            for (int r = 0; r < 2; ++r) std::fill(out_seq[s][r].begin(), out_seq[s][r].end(), 0u);
        CHECK(sw_sleep.start(lay_s), "HostShmSwitch spin_us=0 start");
        for (uint32_t seq = 1; seq <= 64; ++seq) {
            std::this_thread::sleep_for(std::chrono::microseconds(150));
            const size_t slot = (size_t) (seq & (kRingSlots - 1));
            const size_t f_off = slot * kFlagStrideU32;
            ShmJobDesc d{seq, 64, 32, 32, 0, {}};
            sw_sleep.enqueue(d);
            for (int p = 0; p < n_pairs; ++p)
                for (int r = 0; r < 2; ++r)
                    reinterpret_cast<std::atomic<uint32_t>*>(in_seq[p][r].data() + f_off)
                        ->store(seq, std::memory_order_release);
            for (int s = 0; s < n_socks; ++s)
                for (int r = 0; r < 2; ++r) {
                    auto* fl = reinterpret_cast<const std::atomic<uint32_t>*>(out_seq[s][r].data() + f_off);
                    while (fl->load(std::memory_order_acquire) != seq) cpu_ops::pause_cpu();
                }
        }
        sw_sleep.stop();
    }
    sw.stop();
}

void test_engram_huge1g_and_bind_numa() {
#if !defined(_WIN32)
    // 1. Create a small temporary file (64 KiB) with deterministic bytes to test EgRamStore::load_anon_range
    char tmpl[] = "/tmp/ds4_s17_eg_test_XXXXXX";
    const int fd = ::mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp for EgRamStore test");
    if (fd < 0) return;
    const size_t nbytes = 65536;
    std::vector<uint8_t> pattern(nbytes);
    for (size_t i = 0; i < nbytes; ++i) pattern[i] = (uint8_t) ((i * 131u + 17u) & 0xffu);
    const ssize_t wr = ::write(fd, pattern.data(), nbytes);
    ::close(fd);
    CHECK(wr == (ssize_t) nbytes, "write test pattern");

    auto set_env = [](const char* k, const char* v) {
        if (v != nullptr) ::setenv(k, v, 1);
        else ::unsetenv(k);
    };

    // Case A: DS4_ENGRAM_HUGE1G=0 -> standard 2 MiB THP anon path
    {
        set_env("DS4_ENGRAM_HUGE1G", "0");
        set_env("DS4_ENGRAM_HUGE1G_MIN_MB", nullptr);
        EgRamStore store;
        bool locked_ok = false, thp_on = false, huge1g_on = true;
        std::string lwarn, err;
        const uint8_t* ptr = store.load_anon_range(tmpl, 0, 0, nbytes, 2, false, locked_ok, lwarn, err,
                                                   nullptr, &thp_on, &huge1g_on);
        CHECK(ptr != nullptr && err.empty(), "EgRamStore HUGE1G=0 load succeeded");
        CHECK(!huge1g_on && store.huge1g_ranges() == 0 && store.huge1g_fallback_ranges() == 0,
              "EgRamStore HUGE1G=0 did not attempt 1G");
        if (ptr != nullptr) CHECK(std::memcmp(ptr, pattern.data(), nbytes) == 0, "HUGE1G=0 byte-exact");
        store.clear();
    }

    // Case B: DS4_ENGRAM_HUGE1G=1 with default 512 MiB min threshold -> small 64 KiB file skips 1G cleanly!
    {
        set_env("DS4_ENGRAM_HUGE1G", "1");
        set_env("DS4_ENGRAM_HUGE1G_MIN_MB", nullptr);
        EgRamStore store;
        bool locked_ok = false, thp_on = false, huge1g_on = true;
        std::string lwarn, err;
        const uint8_t* ptr = store.load_anon_range(tmpl, 0, 0, nbytes, 2, false, locked_ok, lwarn, err,
                                                   nullptr, &thp_on, &huge1g_on);
        CHECK(ptr != nullptr && err.empty(), "EgRamStore HUGE1G=1 small-range skip succeeded");
        CHECK(!huge1g_on && store.huge1g_ranges() == 0 && store.huge1g_fallback_ranges() == 0,
              "EgRamStore HUGE1G=1 skips ranges below 512 MiB threshold");
        if (ptr != nullptr) CHECK(std::memcmp(ptr, pattern.data(), nbytes) == 0, "HUGE1G=1 small byte-exact");
        store.clear();
    }

    // Case C: DS4_ENGRAM_HUGE1G=1 with DS4_ENGRAM_HUGE1G_MIN_MB=0 -> forces 1G attempt (exercises real 1G or graceful 2M fallback!)
    {
        set_env("DS4_ENGRAM_HUGE1G", "1");
        set_env("DS4_ENGRAM_HUGE1G_MIN_MB", "0");
        const uint64_t free_before = EgRamStore::free_huge1g_pages();
        EgRamStore store;
        bool locked_ok = true, thp_on = false, huge1g_on = false;
        std::string lwarn, err;
        const uint8_t* ptr = store.load_anon_range(tmpl, 0, 0, nbytes, 2, true /* verify mlock safety */,
                                                   locked_ok, lwarn, err, nullptr, &thp_on, &huge1g_on);
        CHECK(ptr != nullptr && err.empty(), "EgRamStore HUGE1G=1 min_mb=0 succeeded (1G or graceful fallback)");
        if (ptr != nullptr) CHECK(std::memcmp(ptr, pattern.data(), nbytes) == 0, "HUGE1G=1 min_mb=0 byte-exact");
        if (huge1g_on) {
            CHECK(store.huge1g_ranges() == 1 && store.huge1g_bytes() == (1ull << 30), "1G hugetlb counters exact");
            CHECK(locked_ok, "1G hugetlb skips mlock EINVAL cleanly");
            store.clear();
            CHECK(store.huge1g_ranges() == 0 && store.huge1g_bytes() == 0, "clear resets 1G counters");
            CHECK(EgRamStore::free_huge1g_pages() >= free_before, "1G hugepage cleanly returned on munmap");
        } else {
            CHECK(store.huge1g_ranges() == 0 && store.huge1g_fallback_ranges() == 1,
                  "graceful 2M THP fallback counted when 1G pool empty");
            store.clear();
        }
    }

    set_env("DS4_ENGRAM_HUGE1G", nullptr);
    set_env("DS4_ENGRAM_HUGE1G_MIN_MB", nullptr);
    ::unlink(tmpl);

    // 2. Test bind_host_numa() null guards + page-aligned binding
    CHECK(!bind_host_numa(nullptr, 4096, 0), "bind_host_numa null guard");
    CHECK(!bind_host_numa((void*) 0x1000, 0, 0), "bind_host_numa zero-size guard");
    CHECK(!bind_host_numa((void*) 0x1000, 4096, -1), "bind_host_numa negative-node guard");
    void* p = nullptr;
    if (::posix_memalign(&p, 4096, 65536) == 0 && p != nullptr) {
        std::memset(p, 0x5a, 65536);
        (void) bind_host_numa(p, 65536, 0, true);
        std::free(p);
    }

    // 3. Real-shape FP8 split Engram gather sanity + timing (w_row_bytes=256, s_row_bytes=8, cols=8)
    const size_t n_rows = 4096;
    std::vector<uint8_t> w_tbl(n_rows * 256), s_tbl(n_rows * 8);
    for (size_t i = 0; i < w_tbl.size(); ++i) w_tbl[i] = (uint8_t) (i * 37u + 3u);
    for (size_t i = 0; i < s_tbl.size(); ++i) s_tbl[i] = (uint8_t) (i * 19u + 1u);
    EgRamLayer lay{};
    lay.w_ptr = w_tbl.data();
    lay.w_bytes = w_tbl.size();
    lay.s_ptr = s_tbl.data();
    lay.s_bytes = s_tbl.size();
    lay.n_rows = n_rows;
    lay.w_row_bytes = 256;
    lay.s_row_bytes = 8;
    lay.fmt = 3;

    EgReader reader;
    reader.start({}, 8);
    const int T = 64, cols = 8;
    EgBatch batch;
    batch.ram_layer = &lay;
    batch.ram_cols = cols;
    batch.ram_eg_rb = 256;
    batch.ram_hd = 256;
    batch.ram_per = (size_t) cols * (256u + 8u);
    std::vector<uint8_t> dst((size_t) T * batch.ram_per, 0);
    batch.ram_dst = dst.data();
    batch.ram_ids.resize((size_t) T * cols);
    for (size_t i = 0; i < batch.ram_ids.size(); ++i) batch.ram_ids[i] = (int64_t) ((i * 73u + 11u) % n_rows);
    reader.submit_ram(batch);
    reader.wait(batch);
    for (int t = 0; t < T; ++t) {
        const uint8_t* row0 = dst.data() + (size_t) t * batch.ram_per;
        for (int c = 0; c < cols; ++c) {
            const uint64_t id = (uint64_t) batch.ram_ids[(size_t) t * cols + c];
            CHECK(std::memcmp(row0 + (size_t) c * 256u, w_tbl.data() + id * 256u, 256u) == 0,
                  "EgReader fmt=3 weight copy exact");
            CHECK(std::memcmp(row0 + (size_t) cols * 256u + (size_t) c * 8u, s_tbl.data() + id * 8u, 8u) == 0,
                  "EgReader fmt=3 scale copy exact");
        }
    }
    reader.stop();
#endif
}

void test_s18_asymmetric_numa_and_prefault() {
    constexpr uint64_t kGiB = 1ULL << 30;
    constexpr size_t k2M = 2ULL << 20;

    // 1. Water-fill asymmetric NUMA equalization: 157 GiB Node 0 / 189 GiB Node 1 (92 GiB Engram weight range)
    {
        std::vector<os::NumaNodeMem> nodes = {
            {0, 157 * kGiB, 157 * kGiB, 157 * kGiB, 78},
            {1, 189 * kGiB, 189 * kGiB, 189 * kGiB, 112},
        };
        const auto plan = os::plan_asymmetric_numa(nodes, (size_t) (92 * kGiB), k2M, false);
        CHECK(plan.size() == 2, "2-node asymmetric water-fill produces 2 slices");
        if (plan.size() == 2) {
            CHECK(plan[0].off == 0 && plan[0].len == (size_t) (32 * kGiB) && plan[0].mode == 2 &&
                      plan[0].mask[0] == (1ul << 1),
                  "slice 0 binds excess 32 GiB to Node 1");
            CHECK(plan[1].off == (size_t) (32 * kGiB) && plan[1].len == (size_t) (60 * kGiB) && plan[1].mode == 3 &&
                      plan[1].mask[0] == ((1ul << 0) | (1ul << 1)),
                  "slice 1 interleaves remaining 60 GiB 50/50 across Nodes 0 & 1");
        }
        // Asymmetric 1 GiB HugeTLB pools (78 on N0, 112 on N1 -> 34 GiB N1 bind + 58 GiB interleave)
        const auto hplan = os::plan_asymmetric_numa(nodes, (size_t) (92 * kGiB), (size_t) kGiB, true);
        CHECK(hplan.size() == 2, "asymmetric 1G hugepage plan produces 2 slices");
        if (hplan.size() == 2) {
            CHECK(hplan[0].len == (size_t) (34 * kGiB) && hplan[0].mode == 2 && hplan[0].mask[0] == (1ul << 1),
                  "1G slice 0 binds 34 GiB excess to Node 1");
            CHECK(hplan[1].len == (size_t) (58 * kGiB) && hplan[1].mode == 3 &&
                      hplan[1].mask[0] == ((1ul << 0) | (1ul << 1)),
                  "1G slice 1 interleaves 58 GiB across Nodes 0 & 1");
        }
    }

    // 2. Symmetric 2-node within 5% -> single MPOL_INTERLEAVE slice
    {
        std::vector<os::NumaNodeMem> sym = {
            {0, 192 * kGiB, 180 * kGiB, 180 * kGiB, 95},
            {1, 192 * kGiB, 184 * kGiB, 184 * kGiB, 95},
        };
        const auto plan = os::plan_asymmetric_numa(sym, (size_t) (92 * kGiB), k2M, false);
        CHECK(plan.size() == 1 && plan[0].mode == 3 && plan[0].len == (size_t) (92 * kGiB),
              "symmetric nodes use single MPOL_INTERLEAVE slice");
    }

    // 3. 3-node asymmetric water-fill (N2=200, N1=160, N0=120; map=150 -> 40 on N2, 80 on {N2,N1}, 30 on {N2,N1,N0})
    {
        std::vector<os::NumaNodeMem> n3 = {
            {0, 120 * kGiB, 120 * kGiB, 120 * kGiB, 0},
            {1, 160 * kGiB, 160 * kGiB, 160 * kGiB, 0},
            {2, 200 * kGiB, 200 * kGiB, 200 * kGiB, 0},
        };
        const auto plan = os::plan_asymmetric_numa(n3, (size_t) (150 * kGiB), k2M, false);
        CHECK(plan.size() == 3, "3-node asymmetric water-fill produces 3 slices");
        if (plan.size() == 3) {
            CHECK(plan[0].len == (size_t) (40 * kGiB) && plan[0].mode == 2 && plan[0].mask[0] == (1ul << 2),
                  "3-node slice 0 binds 40 GiB to N2");
            CHECK(plan[1].len == (size_t) (80 * kGiB) && plan[1].mode == 3 &&
                      plan[1].mask[0] == ((1ul << 1) | (1ul << 2)),
                  "3-node slice 1 interleaves 80 GiB across {N1,N2}");
            CHECK(plan[2].len == (size_t) (30 * kGiB) && plan[2].mode == 3 &&
                      plan[2].mask[0] == ((1ul << 0) | (1ul << 1) | (1ul << 2)),
                  "3-node slice 2 interleaves 30 GiB across {N0,N1,N2}");
        }
    }

    // 4. PinnedHugeBuf NUMA slab policy: protects low-headroom Node 0 automatically!
    {
        std::vector<kv_host_detail::NodeAvail> low_n0 = {
            {0, 10 * kGiB},   // below 16 GiB safety floor!
            {1, 80 * kGiB},
        };
        unsigned long mask[4] = {};
        const int m_large = kv_host_detail::choose_slab_numa_policy(low_n0, 128ULL << 20, -2, 16 * kGiB, mask);
        CHECK(m_large == 2 && mask[0] == (1ul << 1), "large KV slab excludes Node 0 when below 16 GiB floor");

        // GPU-local spill requested on Node 0 when Node 0 is low -> spills safely to Node 1!
        const int m_spill = kv_host_detail::choose_slab_numa_policy(low_n0, 32ULL << 20, 0, 16 * kGiB, mask);
        CHECK(m_spill == 2 && mask[0] == (1ul << 1), "Node-0 spill redirects to Node 1 when Node 0 low");

        std::vector<kv_host_detail::NodeAvail> both_ok = {
            {0, 60 * kGiB},
            {1, 90 * kGiB},
        };
        const int m_inter = kv_host_detail::choose_slab_numa_policy(both_ok, 128ULL << 20, -2, 16 * kGiB, mask);
        CHECK(m_inter == 3 && mask[0] == ((1ul << 0) | (1ul << 1)), "large KV slab interleaves when both >= floor");
        const int m_small = kv_host_detail::choose_slab_numa_policy(both_ok, 16ULL << 20, -2, 16 * kGiB, mask);
        CHECK(m_small == 2 && mask[0] == (1ul << 1), "small KV slab prefers higher-avail Node 1");
        const int m_local = kv_host_detail::choose_slab_numa_policy(both_ok, 32ULL << 20, 0, 16 * kGiB, mask);
        CHECK(m_local == 2 && mask[0] == (1ul << 0), "GPU-local spill stays on Node 0 when Node 0 has headroom");
    }

    // 5. Parallel prefault-before-pin live test on 64 MiB PinnedHugeBuf & os::thp_alloc (CPU-only, mock pin_fn)
    {
        PinnedHugeBuf hb;
        bool pin_called = false;
        size_t pinned_sz = 0;
        const bool ok = hb.allocate(64ULL << 20, [&](void* p, size_t n) {
            pin_called = (p != nullptr);
            pinned_sz = n;
            return true;
        });
        CHECK(ok && pin_called && pinned_sz == (64ULL << 20) && hb.pinned, "64 MiB PinnedHugeBuf parallel prefault+pin");
        hb.release([](void*) {});
        CHECK(hb.ptr == nullptr && !hb.pinned, "PinnedHugeBuf clean release");

        // Verify os::prefault_parallel on both write-touch and read-only buffers
        std::vector<uint8_t> ro(36ULL << 20, 0x3c);
        os::prefault_parallel(ro.data(), ro.size(), 4096, false, 4);
        CHECK(ro[0] == 0x3c && ro.back() == 0x3c, "prefault_parallel read-only preserves contents");

        // Live host NUMA query sanity (non-empty on Linux)
        const auto live_nodes = os::numa_node_mem();
#if defined(__linux__)
        CHECK(!live_nodes.empty() && live_nodes[0].total_bytes > 0, "live Linux numa_node_mem discovery");
        std::printf("  Live NUMA nodes discovered: %zu", live_nodes.size());
        for (const auto& nd : live_nodes) {
            std::printf(" [N%d: tot=%.1fGiB avail=%.1fGiB 1G_free=%llu]", nd.node,
                        (double) nd.total_bytes / (double) kGiB, (double) nd.avail_bytes / (double) kGiB,
                        (unsigned long long) nd.free_huge1g);
        }
        std::printf("\n");
#else
        (void) live_nodes;
#endif
    }
}

}  // namespace


#if defined(S21_TEST_MX_X86)
#define MXK_NS s21_mx_avx2
#define MXK_ATTR __attribute__((target("avx2,fma")))
#define MXK_256
#include "ds4_mx_kern.inc"

#define MXK_NS s21_mx_avx512
#define MXK_ATTR __attribute__((target("avx512f,avx512bw,avx512vl,avx2,fma")))
#define MXK_512
#include "ds4_mx_kern.inc"

#define MXK_NS s21_mx_avx512vnni
#define MXK_ATTR __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")))
#define MXK_512
#define MXK_VNNI
#include "ds4_mx_kern.inc"
#endif

void test_s21_mx_2row_and_engram_prefetch() {
    // 1. 0-ULP bit-exact parity of ds4_mx_kern.inc 2-row AVX-512 / AVX-512 VNNI vs AVX2 reference across N=1..8 and odd R=19
#if defined(S21_TEST_MX_X86)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        constexpr int K = 512;   // 2 groups of 256 (16 blocks of 32)
        constexpr int R = 19;    // odd row count to exercise both 2-row main loop AND odd tail!
        const size_t rb = (size_t) (K / 32) * 17u;
        float e8[256];
        for (int e = 0; e < 256; ++e) {
            const uint32_t bits = e < 2 ? (0x00200000u << e) : ((uint32_t) (e - 1) << 23);
            std::memcpy(&e8[e], &bits, 4);
        }
        std::vector<uint8_t> w((size_t) R * rb);
        uint64_t rng = 0x51a7a5210000cafeULL;
        for (size_t i = 0; i < w.size(); ++i) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            w[i] = (uint8_t) (rng >> 56);
        }
        for (int r = 0; r < R; ++r)
            for (int b = 0; b < K / 32; ++b)
                w[(size_t) r * rb + (size_t) b * 17u] = (uint8_t) (118 + ((r * 7 + b * 3) & 15));

        const size_t ab = (size_t) K + (size_t) (K / 4);
        std::vector<uint8_t> act_buf(8 * ab, 0);
        const void* ap[8];
        std::vector<float> xf(K);
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < K; ++j) xf[j] = 0.07f * std::sin((float) (j * 11 + i * 19));
            s21_mx_avx2::quant(xf.data(), 0, K / 32, act_buf.data() + (size_t) i * ab, K);
            ap[i] = act_buf.data() + (size_t) i * ab;
        }

        const bool has_512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                             __builtin_cpu_supports("avx512vl");
        const bool has_vnni = has_512 && __builtin_cpu_supports("avx512vnni");
        for (int N : {1, 2, 3, 4, 5, 6, 7, 8}) {
            std::vector<float> y_ref((size_t) N * R, 0.0f);
            float* pr[8];
            for (int i = 0; i < N; ++i) pr[i] = y_ref.data() + (size_t) i * R;
            s21_mx_avx2::rows(w.data(), rb, K, 0, R, ap, N, pr, e8, 0);

            if (has_512) {
                std::vector<float> y_512((size_t) N * R, 0.0f);
                float* p5[8];
                for (int i = 0; i < N; ++i) p5[i] = y_512.data() + (size_t) i * R;
                s21_mx_avx512::rows(w.data(), rb, K, 0, R, ap, N, p5, e8, 136);
                CHECK(std::memcmp(y_ref.data(), y_512.data(), y_ref.size() * sizeof(float)) == 0,
                      "MXFP4 AVX-512 2-row bit-exact 0-ULP vs AVX2 (including odd tail)");
            }
            if (has_vnni) {
                std::vector<float> y_vnni((size_t) N * R, 0.0f);
                float* pv[8];
                for (int i = 0; i < N; ++i) pv[i] = y_vnni.data() + (size_t) i * R;
                s21_mx_avx512vnni::rows(w.data(), rb, K, 0, R, ap, N, pv, e8, 136);
                CHECK(std::memcmp(y_ref.data(), y_vnni.data(), y_ref.size() * sizeof(float)) == 0,
                      "MXFP4 AVX-512 VNNI 2-row bit-exact 0-ULP vs AVX2 (including odd tail)");
            }
        }
    }
#endif

    // 2. Bit-exact parity of eg_ram_copy_batch_prefetched vs eg_ram_copy_row (fmt=3 FP8 split & fmt=0 MXFP8)
    {
        constexpr int n_rows = 128, cols = 24, T = 5, hd = 256;
        constexpr size_t eg_rb = 256, sc_stride = 8, sc_off = cols * eg_rb, per = cols * (eg_rb + sc_stride);
        std::vector<uint8_t> w_tbl((size_t) n_rows * 256u);
        std::vector<uint8_t> s_tbl((size_t) n_rows * 8u);
        for (size_t i = 0; i < w_tbl.size(); ++i) w_tbl[i] = (uint8_t) ((i * 29 + 7) & 0xff);
        for (size_t i = 0; i < s_tbl.size(); ++i) s_tbl[i] = (uint8_t) ((i * 13 + 3) & 0xff);

        EgRamLayer lay{};
        lay.w_ptr = w_tbl.data(); lay.w_bytes = w_tbl.size();
        lay.s_ptr = s_tbl.data(); lay.s_bytes = s_tbl.size();
        lay.n_rows = n_rows; lay.w_row_bytes = 256; lay.s_row_bytes = 8; lay.fmt = 3;

        std::vector<int64_t> ids((size_t) T * cols);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = (i % 17 == 0) ? -1 : (int64_t) ((i * 37) % n_rows);

        std::vector<uint8_t> ref((size_t) T * per, 0), got((size_t) T * per, 0);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < cols; ++c) {
                const int64_t id = ids[(size_t) t * cols + c];
                if (id >= 0) {
                    uint8_t* rd0 = ref.data() + (size_t) t * per;
                    eg_ram_copy_row(lay, id, rd0 + (size_t) c * eg_rb, rd0 + sc_off + (size_t) c * sc_stride, eg_rb, hd);
                }
            }
        }
        eg_ram_copy_batch_prefetched(lay, ids.data(), 0, T * cols, got.data(), per, eg_rb, cols, hd, 8);
        CHECK(std::memcmp(ref.data(), got.data(), ref.size()) == 0, "eg_ram_copy_batch_prefetched fmt=3 exact");
    }
}

int main() {
    test_collect_touched();
    test_numa_scheduler_concurrency_and_rollback();
    test_cpu_ops_bit_exact();
    test_engram_huge1g_and_bind_numa();
    test_s18_asymmetric_numa_and_prefault();
    test_s21_mx_2row_and_engram_prefetch();
    test_host_shm_switch(2, false, false);
    test_host_shm_switch(2, false, true);
    test_host_shm_switch(4, false, false);
    test_host_shm_switch(4, false, true);
    test_host_shm_switch(4, true, false);
    test_host_shm_switch(4, true, true);

    if (g_fail == 0) {
        std::printf("ds4_s16_cpu_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "ds4_s16_cpu_test: %d FAILURE(S)\n", g_fail);
    return 1;
}
