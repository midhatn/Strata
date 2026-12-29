// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_pool.hpp - the DeepSeek engine's CPU workers: run(n, fn) runs fn(0..n-1) on the workers and the caller and
// returns when every job is done.  The design is glmfast::Workers' (src/core/glm_fast_state.hpp): one 64-bit ticket
// (generation << 32 | next index) claimed by CAS, so a worker that wakes late for an older batch can never take a job
// of the current one; idle workers spin for a while, then sleep on a condition variable.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "ds4_os.hpp"
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace strata::ds4 {

inline void cpu_relax() {
#if defined(_MSC_VER)
    _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}

class Pool {
public:
    explicit Pool(int n, const std::vector<int>& cpus = {}, int spin_us = 200) : spin_us_(spin_us) {
        for (int i = 0; i < n; ++i) {
            th_.emplace_back([this] { loop(); });
            if (!cpus.empty()) os::pin_thread(th_.back(), cpus[(size_t) i % cpus.size()]);
        }
    }
    ~Pool() {
        quit_.store(true);
        {
            std::lock_guard<std::mutex> lk(mu_);
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    int size() const { return (int) th_.size() + 1; }
    int spin_us() const { return spin_us_; }

    void run(int n, const std::function<void(int)>& fn) {
        start(n, fn);
        help();
        wait();
    }
    /// The batch goes to the workers; the caller may help() and must wait() before fn goes out of scope.  (Two pools
    /// - one a NUMA node - run at once this way: start both, help one, wait for both.)
    void start(int n, const std::function<void(int)>& fn) {
        call_mu_.lock();
        n_ = n;
        if (n <= 0) return;
        uint64_t g = (gen_.load(std::memory_order_relaxed) + 1) & 0xffffffffu;
        if (g == 0) g = 1;
        ticket_.store((g << 32) | 0x7fffffffu, std::memory_order_seq_cst);
        fn_.store(&fn, std::memory_order_release);
        total_.store(n, std::memory_order_release);
        done_.store(0, std::memory_order_relaxed);
        ticket_.store(g << 32, std::memory_order_release);
        gen_.store(g, std::memory_order_release);
        // (store -> load: without the fence x86 may read sleeping_ before gen_ is visible, and a worker going to sleep
        // at that instant - its fetch_add, then gen_ - misses both the generation and the notify)
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
    }
    void help() {
        if (n_ > 0) work(gen_.load(std::memory_order_acquire));
    }
    void wait() {
        if (n_ > 0) {
            for (int sp = 0; done_.load(std::memory_order_acquire) < n_; ++sp) {
                if (sp < 16384) cpu_relax();
                else std::this_thread::yield();
            }
            fn_.store(nullptr, std::memory_order_release);
            n_ = 0;
        }
        call_mu_.unlock();
    }

private:
    void work(uint64_t g) {
        int local_done = 0;
        for (;;) {
            uint64_t t = ticket_.load(std::memory_order_acquire);
            if ((t >> 32) != g) break;
            const int n = total_.load(std::memory_order_acquire);
            if ((int) (t & 0xffffffffu) >= n) break;
            if (!ticket_.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel)) continue;
            const auto* fn = fn_.load(std::memory_order_acquire);
            if (fn != nullptr) (*fn)((int) (t & 0xffffffffu));
            ++local_done;
        }
        if (local_done > 0) done_.fetch_add(local_done, std::memory_order_release);
    }
    void loop() {
        uint64_t seen = 0;   // (gen_ at construction: a batch start()ed before this thread first ran is still new)
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t g;
            uint32_t spins = 0;
            for (;;) {
                g = gen_.load(std::memory_order_acquire);
                if (g != seen || quit_.load(std::memory_order_relaxed)) break;
                cpu_relax();
                if (spin_us_ <= 0 || ((++spins & 0xffu) == 0u &&
                    std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us_))) {
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.fetch_add(1);
                    cv_.wait(lk, [&] { return gen_.load() != seen || quit_.load(); });
                    sleeping_.fetch_sub(1);
                    spins = 0;
                }
            }
            if (quit_.load()) return;
            seen = g;
            work(g);
        }
    }

    std::vector<std::thread> th_;
    int spin_us_;
    int n_ = 0;   // the current batch's size (the caller's side)
    std::atomic<const std::function<void(int)>*> fn_{nullptr};
    std::mutex call_mu_;
    alignas(64) std::atomic<uint64_t> ticket_{0};
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int> total_{0};
    alignas(64) std::atomic<int> done_{0};
    std::atomic<int> sleeping_{0};
    std::atomic<bool> quit_{false};
    std::mutex mu_;
    std::condition_variable cv_;
};

/// Execute fn(0..n-1) across all NUMA pools proportionally by active worker count (calling thread helps pools[0]).
/// Falls back to pools[0]->run() when single-pool, when secondary pools have 0 workers, or when n is small enough
/// that one socket finishes faster than cross-socket wakeup overhead.
template <class Fn>
inline void run_all_pools(const std::vector<std::unique_ptr<Pool>>& pools, int n, const Fn& fn) {
    if (n <= 0 || pools.empty()) return;
    const size_t np = pools.size();
    if (np == 1 || n < pools[0]->size() * 2) {
        pools[0]->run(n, fn);
        return;
    }
    int total_w = 0;
    std::vector<int> w(np, 0);
    for (size_t i = 0; i < np; ++i) {
        w[i] = (i == 0) ? std::max(1, pools[i]->size()) : std::max(0, pools[i]->size() - 1);
        total_w += w[i];
    }
    if (total_w <= w[0]) {
        pools[0]->run(n, fn);
        return;
    }
    std::vector<int> off(np + 1, 0);
    int acc_w = 0;
    for (size_t i = 0; i < np; ++i) {
        acc_w += w[i];
        off[i + 1] = (i + 1 == np) ? n : (int) (((int64_t) n * acc_w) / total_w);
    }
    std::vector<std::function<void(int)>> funcs(np);
    for (size_t i = 0; i < np; ++i) {
        const int base = off[i];
        const int cnt = off[i + 1] - base;
        if (cnt > 0) {
            funcs[i] = [&fn, base](int j) { fn(base + j); };
            pools[i]->start(cnt, funcs[i]);
        }
    }
    if (off[1] > off[0]) pools[0]->help();
    for (size_t i = 0; i < np; ++i)
        if (off[i + 1] > off[i]) pools[i]->wait();
}

/// (DS4_FLOW_DOWN_PART) rows [0, rows) of a matrix `pitch` bytes a row: each row's bytes [off, off + len) moved to the
/// front of the same buffer, side by side (row r to r * len). Safe in place because len <= pitch.
inline void compact_rows(uint8_t* base, size_t rows, size_t pitch, size_t off, size_t len) {
    for (size_t r = 0; r < rows; ++r) std::memmove(base + r * len, base + r * pitch + off, len);
}

/// File reads on threads of their own, in the order they were pushed, the pusher never waiting: the prompt path's
/// streamed experts (each part of an expert a job), unbuffered where the job has a direct descriptor and its range is
/// not all in the page cache already (the disk straight into dst, the cache neither used nor disturbed), buffered
/// otherwise or when the unbuffered read fails - the bytes land at dst + off % os::kDirectAlign either way.  A job's `left` is
/// counted down when it is done (`bad` set if it failed); wait_any() sleeps until some job finished or the timeout.
class IoQueue {
public:
    struct Job {
        os::fd_t fd = os::kBadFd, dfd = os::kBadFd;
        uint64_t off = 0, len = 0;
        uint8_t* dst = nullptr;
        std::atomic<int>* left = nullptr;
        std::atomic<bool>* bad = nullptr;
        const uint8_t* mem = nullptr;   // non-null: a copy of len bytes from memory to dst instead of a read
        const void* map = nullptr;      // the range in the file's mapping: all in the page cache, it is read buffered
        uint8_t* keep = nullptr;        // non-null (a read): the len bytes read copied here as well
        // nonzero (DS4_FLOW_DOWN_PART): once read/copied, compact crows rows cpitch apart -> [coff, coff+clen) contiguous
        size_t crows = 0, cpitch = 0, coff = 0, clen = 0;
        bool exact = false;             // the len bytes land exactly at dst (a ring slot: no staging slack around them)
        std::atomic<bool>* cancel = nullptr;   // set before the job starts: it is dropped unread (bad is set, left counted down)
        std::chrono::steady_clock::time_point pushed{};   // (DS4_IO_STATS: when it was queued)
    };
    explicit IoQueue(int n) {
        for (int i = 0; i < n; ++i) th_.emplace_back([this] { loop(); });
    }
    ~IoQueue() {
        if (st_n_.load() > 0 && std::getenv("DS4_IO_STATS") != nullptr)
            std::fprintf(stderr, "io stats: %llu jobs, mean queue wait %.2f ms, read %.2f ms, copy %.2f ms, %.2f MB a job\n",
                         (unsigned long long) st_n_.load(), st_q_.load() / 1000.0 / (double) st_n_.load(),
                         st_r_.load() / 1000.0 / (double) st_n_.load(), st_m_.load() / 1000.0 / (double) st_n_.load(),
                         st_b_.load() / 1e6 / (double) st_n_.load());
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    /// low: a read that can wait (a guess) - the jobs of the first queue are all taken before any of this one's
    void push(const Job* jobs, int n, bool low = false) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int i = 0; i < n; ++i) {
                (low ? ql_ : q_).push_back(jobs[i]);
                (low ? ql_ : q_).back().pushed = std::chrono::steady_clock::now();
            }
        }
        if (n == 1) cv_.notify_one();
        else cv_.notify_all();
    }
    void wait_any(int us) {
        std::unique_lock<std::mutex> lk(done_mu_);
        const uint64_t seen = done_.load(std::memory_order_acquire);
        waiters_.fetch_add(1, std::memory_order_seq_cst);
        done_cv_.wait_for(lk, std::chrono::microseconds(us), [&] {
            return done_.load(std::memory_order_seq_cst) != seen;
        });
        waiters_.fetch_sub(1, std::memory_order_relaxed);
    }
    double busy_ms() const { return busy_us_.load(std::memory_order_relaxed) / 1000.0; }
    uint64_t direct_bytes() const { return direct_.load(std::memory_order_relaxed); }
    uint64_t buffered_bytes() const { return buffered_.load(std::memory_order_relaxed); }

private:
    void notify_done() {
        done_.fetch_add(1, std::memory_order_seq_cst);
        if (waiters_.load(std::memory_order_seq_cst) > 0) {
            {
                std::lock_guard<std::mutex> lk(done_mu_);
            }
            done_cv_.notify_all();
        }
    }
    void loop() {
#if defined(_WIN32)
        if (std::getenv("DS4_IO_PRIO") != nullptr) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);   // (a read in flight is the lane's critical path)
#endif
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !q_.empty() || !ql_.empty(); });
                if (quit_ && q_.empty() && ql_.empty()) return;
                std::deque<Job>& qq = q_.empty() ? ql_ : q_;
                j = qq.front();
                qq.pop_front();
            }
            if (j.cancel != nullptr && j.cancel->load(std::memory_order_acquire)) {   // (dropped unread)
                if (j.bad != nullptr) j.bad->store(true, std::memory_order_release);
                if (j.left != nullptr) j.left->fetch_sub(1, std::memory_order_acq_rel);
                notify_done();
                continue;
            }
            const auto t0 = std::chrono::steady_clock::now();
            const uint64_t lead = j.off % os::kDirectAlign;
            bool ok = false;
            bool compacted_in_copy = false;
            if (j.mem != nullptr) {
                if (j.crows > 0 && j.mem != j.dst) {
                    // Single-pass strided row compaction directly from RAM into staging (avoids full copy + in-place memmove).
                    for (size_t r = 0; r < j.crows; ++r)
                        std::memcpy(j.dst + r * j.clen, j.mem + r * j.cpitch + j.coff, j.clen);
                    compacted_in_copy = true;
                } else {
                    std::memcpy(j.dst, j.mem, (size_t) j.len);
                }
                ok = true;
            } else if (j.exact) {
                // unbuffered through a bounce buffer (the disk reads aligned spans), then the bytes to where they belong
                thread_local std::vector<uint8_t> bounce;
                const uint64_t span = os::direct_span(j.off, j.len);
                if (bounce.size() < span + os::kDirectAlign) bounce.resize((size_t) span + 2 * os::kDirectAlign);
                uint8_t* bp = (uint8_t*) (((uintptr_t) bounce.data() + os::kDirectAlign - 1) & ~(uintptr_t) (os::kDirectAlign - 1));
                if (j.dfd != os::kBadFd && !(j.map != nullptr && os::resident(j.map, (size_t) j.len)) &&
                    os::pread_direct(j.dfd, bp, j.len, j.off)) {
                    std::memcpy(j.dst, bp + lead, (size_t) j.len);
                    ok = true;
                    direct_.fetch_add(j.len, std::memory_order_relaxed);
                } else if (os::pread_par(j.fd, j.dst, j.len, j.off)) {
                    ok = true;
                    buffered_.fetch_add(j.len, std::memory_order_relaxed);
                }
            } else if (j.dfd != os::kBadFd && !(j.map != nullptr && os::resident(j.map, (size_t) j.len)) &&
                       os::pread_direct(j.dfd, j.dst, j.len, j.off)) {   // (the page cache's ones: buffered, below)
                ok = true;
                direct_.fetch_add(j.len, std::memory_order_relaxed);
            } else if (os::pread_par(j.fd, j.dst + lead, j.len, j.off)) {
                ok = true;
                buffered_.fetch_add(j.len, std::memory_order_relaxed);
            }
            const auto t_rd = std::chrono::steady_clock::now();
            if (ok && j.keep != nullptr && j.mem == nullptr) std::memmove(j.keep, j.exact ? j.dst : j.dst + lead, (size_t) j.len);   // (keep may overlap dst: the store reads in place and moves up)
            if (ok && j.crows > 0 && !compacted_in_copy) compact_rows((j.mem != nullptr || j.exact) ? j.dst : j.dst + lead, j.crows, j.cpitch, j.coff, j.clen);
            {
                static const bool stats = std::getenv("DS4_IO_STATS") != nullptr;
                if (stats && j.mem == nullptr && j.cancel == nullptr) {   // (demand reads only)
                    const auto t_end = std::chrono::steady_clock::now();
                    using us = std::chrono::microseconds;
                    st_n_.fetch_add(1);
                    st_q_.fetch_add((uint64_t) std::chrono::duration_cast<us>(t0 - j.pushed).count());
                    st_r_.fetch_add((uint64_t) std::chrono::duration_cast<us>(t_rd - t0).count());
                    st_m_.fetch_add((uint64_t) std::chrono::duration_cast<us>(t_end - t_rd).count());
                    st_b_.fetch_add(j.len);
                }
            }
            busy_us_.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now() - t0).count(),
                               std::memory_order_relaxed);
            if (!ok && j.bad != nullptr) j.bad->store(true, std::memory_order_release);
            if (j.left != nullptr) j.left->fetch_sub(1, std::memory_order_acq_rel);
            notify_done();
        }
    }
    std::vector<std::thread> th_;
    std::mutex mu_, done_mu_;
    std::condition_variable cv_, done_cv_;
    std::deque<Job> q_, ql_;
    std::atomic<uint64_t> done_{0};
    std::atomic<int> waiters_{0};
    bool quit_ = false;
    std::atomic<uint64_t> busy_us_{0}, direct_{0}, buffered_{0};
    std::atomic<uint64_t> st_n_{0}, st_q_{0}, st_r_{0}, st_m_{0}, st_b_{0};   // DS4_IO_STATS: jobs, queue wait / read / copy us, bytes
};

}  // namespace strata::ds4
