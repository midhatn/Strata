// engine/src/dsv41/ds4_host_s16.cuh - Wave S16 host-side launch, spin-first worker pool,
// batched multi-temp sampler, indirect MTP ring-to-ext, and static unrolled DSpark Head+Markov graph helpers.
// Cleanroom implementation.
#pragma once

#include "ds4_launch.h"
#include "ds4_numerics.cuh"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <type_traits>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#if !defined(STRATA_METAL)
#include <cuda_runtime.h>
#endif

namespace strata::ds4::host_s16 {

// ---------------------------------------------------------------------------
// 1. CPU relax, monotonic time, env policy, CUDA spin flags & per-worker TLS device cache
// ---------------------------------------------------------------------------

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline int64_t now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline bool cuda_spin_enabled() {
#if defined(__linux__) && !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    static const bool on = [] {
        const char* e = std::getenv("DS4_CUDA_SPIN");
        return e == nullptr || std::atoi(e) != 0;   // default ON on Linux CUDA (safe with L0 core isolation)
    }();
    return on;
#else
    return false;
#endif
}

inline int worker_spin_us() {
    static const int us = [] {
        const char* e = std::getenv("DS4_WORKER_SPIN_US");
        if (e == nullptr || *e == '\0') return 250;
        const int v = std::atoi(e);
        if (v < 0) return 0;
        return v > 100000 ? 100000 : v;
    }();
    return us;
}

inline bool pin_dispatch_spread_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_PIN_DISPATCH_SPREAD");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

inline bool mtp_win_ind_enabled() {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    static const bool on = [] {
        const char* e = std::getenv("DS4_MTP_WIN_IND");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
#else
    return false;
#endif
}

inline bool mtp_head_graph_enabled() {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    static const bool on = [] {
        const char* e = std::getenv("DS4_MTP_HEAD_GRAPH");
        if (e != nullptr && *e != '\0') return std::atoi(e) != 0;
        const char* mg = std::getenv("DS4_MTP_GRAPH");
        return mg != nullptr && std::atoi(mg) != 0;   // tracks DS4_MTP_GRAPH=1 by default
    }();
    return on;
#else
    return false;
#endif
}

inline bool& tls_is_worker() noexcept {
    thread_local bool v = false;
    return v;
}

inline int& tls_bound_dev() noexcept {
    thread_local int v = -1;
    return v;
}

// Fast device bind: skips redundant cudaSetDevice() TLS calls on dedicated single-GPU worker threads.
inline cudaError_t set_dev_fast(int dev_id) noexcept {
#if defined(STRATA_METAL)
    return cudaSetDevice(dev_id);
#else
    if (tls_is_worker() && tls_bound_dev() == dev_id) return cudaSuccess;
    const cudaError_t e = cudaSetDevice(dev_id);
    if (e == cudaSuccess && tls_is_worker()) tls_bound_dev() = dev_id;
    return e;
#endif
}

// Configure cudaDeviceScheduleSpin | cudaDeviceMapHost before primary context activation (DS4_CUDA_SPIN=1).
inline cudaError_t init_device_spin_flags(int dev_id) noexcept {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
    const cudaError_t se = cudaSetDevice(dev_id);
    if (se != cudaSuccess) return se;
    if (cuda_spin_enabled()) {
        const cudaError_t fe = cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost);
        if (fe != cudaSuccess) {
            // If primary context was already initialized by an earlier call/test, clear sticky error cleanly.
            (void) cudaGetLastError();
        }
    }
    return cudaSuccess;
#else
    return cudaSetDevice(dev_id);
#endif
}

// ---------------------------------------------------------------------------
// 2. Lock-Free Spin-First FastWorker (atomic gen + 250 us _mm_pause + fixed inline task slot)
// ---------------------------------------------------------------------------

struct FastWorker {
    static constexpr size_t kInlineBytes = 192;

    std::thread th;

    // Task storage written exclusively by main thread while done_gen_ == submitted_gen_,
    // read and destroyed exclusively by worker thread while req_gen_ > done_gen_.
    alignas(64) unsigned char inline_buf_[kInlineBytes] = {};
    void* heap_ptr_ = nullptr;
    void (*invoke_)(void*) = nullptr;
    void (*destroy_)(void*) = nullptr;
    uint64_t submitted_gen_ = 0;

    alignas(64) std::atomic<uint64_t> req_gen_{0};
    alignas(64) std::atomic<uint64_t> done_gen_{0};
    alignas(64) std::atomic<bool> sleeping_{false};
    alignas(64) std::atomic<bool> wait_sleeping_{false};
    alignas(64) std::atomic<bool> quit_{false};

    std::mutex mu_;
    std::condition_variable cv_;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    int bind_dev_ = -1;
    int spin_us_override_ = -1;

    FastWorker() = default;
    FastWorker(const FastWorker&) = delete;
    FastWorker& operator=(const FastWorker&) = delete;
    ~FastWorker() { stop(); }

    int effective_spin_us() const noexcept {
        return spin_us_override_ >= 0 ? spin_us_override_ : worker_spin_us();
    }

    void start(int bind_dev = -1, int spin_us_override = -1) {
        if (th.joinable()) return;
        bind_dev_ = bind_dev;
        spin_us_override_ = spin_us_override;
        quit_.store(false, std::memory_order_relaxed);
        sleeping_.store(false, std::memory_order_relaxed);
        wait_sleeping_.store(false, std::memory_order_relaxed);
        th = std::thread([this] { worker_loop(); });
    }

    template <class F>
    void submit(F&& f) {
        using Decayed = std::decay_t<F>;
        if constexpr (sizeof(Decayed) <= kInlineBytes && alignof(Decayed) <= 64) {
            ::new (static_cast<void*>(inline_buf_)) Decayed(std::forward<F>(f));
            heap_ptr_ = nullptr;
            invoke_ = [](void* p) { (*static_cast<Decayed*>(p))(); };
            destroy_ = [](void* p) { static_cast<Decayed*>(p)->~Decayed(); };
        } else {
            heap_ptr_ = new Decayed(std::forward<F>(f));
            invoke_ = [](void* p) { (*static_cast<Decayed*>(p))(); };
            destroy_ = [](void* p) { delete static_cast<Decayed*>(p); };
        }
        const uint64_t next = ++submitted_gen_;
        // Dekker pair with worker's sleeping_.store(true, seq_cst): zero lost wakeups, zero mutex on hot path.
        req_gen_.store(next, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_one();
        }
    }

    void wait() {
        const uint64_t target = submitted_gen_;
        if (done_gen_.load(std::memory_order_acquire) == target) return;
        const int spin_us = effective_spin_us();
        if (spin_us > 0) {
            const int64_t deadline = now_ns() + (int64_t) spin_us * 1000;
            for (;;) {
                for (int k = 0; k < 32; ++k) {
                    if (done_gen_.load(std::memory_order_acquire) == target) return;
                    cpu_relax();
                }
                if (now_ns() >= deadline) break;
            }
        }
        std::unique_lock<std::mutex> lk(done_mu_);
        wait_sleeping_.store(true, std::memory_order_seq_cst);
        done_cv_.wait(lk, [&] { return done_gen_.load(std::memory_order_seq_cst) == target; });
        wait_sleeping_.store(false, std::memory_order_relaxed);
    }

    bool idle() const noexcept {
        return done_gen_.load(std::memory_order_acquire) == submitted_gen_;
    }

    void stop() {
        if (!th.joinable()) return;
        wait();
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_.store(true, std::memory_order_seq_cst);
        }
        cv_.notify_one();
        th.join();
    }

private:
    void worker_loop() {
        tls_is_worker() = true;
        tls_bound_dev() = -1;
#if !defined(STRATA_METAL)
        if (bind_dev_ >= 0) {
            if (cudaSetDevice(bind_dev_) == cudaSuccess) {
                tls_bound_dev() = bind_dev_;
            } else {
                (void) cudaGetLastError();
            }
        }
#endif
        uint64_t my_gen = 0;
        const int spin_us = effective_spin_us();
        for (;;) {
            if (req_gen_.load(std::memory_order_acquire) == my_gen) {
                bool got = false;
                if (spin_us > 0) {
                    const int64_t deadline = now_ns() + (int64_t) spin_us * 1000;
                    for (;;) {
                        for (int k = 0; k < 32; ++k) {
                            if (req_gen_.load(std::memory_order_acquire) != my_gen ||
                                quit_.load(std::memory_order_acquire)) {
                                got = true;
                                break;
                            }
                            cpu_relax();
                        }
                        if (got || now_ns() >= deadline) break;
                    }
                }
                if (!got) {
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.store(true, std::memory_order_seq_cst);
                    cv_.wait(lk, [&] {
                        return quit_.load(std::memory_order_seq_cst) ||
                               req_gen_.load(std::memory_order_seq_cst) != my_gen;
                    });
                    sleeping_.store(false, std::memory_order_relaxed);
                }
            }
            if (quit_.load(std::memory_order_acquire) &&
                req_gen_.load(std::memory_order_acquire) == my_gen) {
                break;
            }
            const uint64_t target = req_gen_.load(std::memory_order_acquire);
            void* obj = heap_ptr_ != nullptr ? heap_ptr_ : static_cast<void*>(inline_buf_);
            auto inv = invoke_;
            auto dtr = destroy_;
            invoke_ = nullptr;
            destroy_ = nullptr;
            heap_ptr_ = nullptr;
            if (inv) inv(obj);
            if (dtr) dtr(obj);
            my_gen = target;
            done_gen_.store(my_gen, std::memory_order_seq_cst);
            if (wait_sleeping_.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(done_mu_);
                done_cv_.notify_one();
            }
        }
        tls_is_worker() = false;
        tls_bound_dev() = -1;
    }
};

// ---------------------------------------------------------------------------
// 3. Bit-Exact Batched Multi-Temp Sampler (1 launch for up to 128 heterogeneous rows)
// ---------------------------------------------------------------------------

struct alignas(16) BatchedSampleRow {
    int logit_row;
    int top_k;
    float temperature;
    float top_p;
    float min_p;
    int min_keep;
    uint64_t seed;
    uint64_t counter;
};

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDACC__)

namespace detail {

__device__ __forceinline__ uint32_t philox4x32_round_s16(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
                                                         uint32_t k0, uint32_t k1) {
    const uint32_t hi0 = __umulhi(0x9E3779B9u, c0);
    const uint32_t hi1 = __umulhi(0xBB67AE85u, c2);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t lo1 = 0xBB67AE85u * c2;
    const uint32_t n0 = hi1 ^ c1 ^ k0;
    const uint32_t n1 = lo1;
    const uint32_t n2 = hi0 ^ c3 ^ k1;
    const uint32_t n3 = lo0;
    c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    return 0;
}

__device__ __forceinline__ float philox_uniform_s16(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        philox4x32_round_s16(c0, c1, c2, c3, (uint32_t) i, 0u);
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ unsigned int ordered_float_s16(float x) {
    unsigned int b = __float_as_uint(x);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0u;
    if (b == 0x80000000u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ uint4 ld_cs_u4_s16(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ld_cs_u8_s16(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float ue8m0_val_s16(uint32_t b) { return __uint_as_float(b << 23); }

__device__ __forceinline__ uint16_t f2bf16_s16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t) (u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

__device__ __forceinline__ void ring_row_to_ext_512_s16(const uint8_t* __restrict__ ring,
                                                        uint16_t* __restrict__ dst_row,
                                                        int r, int n, int lane,
                                                        const float* __restrict__ sm_e4m3) {
    uint4* dst = reinterpret_cast<uint4*>(dst_row + lane * 16);
    const uint8_t* row = ring + (size_t) (r % n) * 528;
    const uint4 raw = ld_cs_u4_s16(row + lane * 16);
    const float sc = ue8m0_val_s16(ld_cs_u8_s16(row + 512 + (lane >> 1)));
    const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = ws[i];
        const uint16_t b0 = f2bf16_s16(sm_e4m3[(w >> 0) & 0xffu] * sc);
        const uint16_t b1 = f2bf16_s16(sm_e4m3[(w >> 8) & 0xffu] * sc);
        const uint16_t b2 = f2bf16_s16(sm_e4m3[(w >> 16) & 0xffu] * sc);
        const uint16_t b3 = f2bf16_s16(sm_e4m3[(w >> 24) & 0xffu] * sc);
        o[2 * i + 0] = (uint32_t) b0 | ((uint32_t) b1 << 16);
        o[2 * i + 1] = (uint32_t) b2 | ((uint32_t) b3 << 16);
    }
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

}   // namespace detail

// Bit-exact batched heterogeneous sampler: 1 CTA of 1024 threads per output row.
// Supports arbitrary mixed greedy (temperature <= 0) and sampled (temperature > 0) rows in 1 launch,
// matching strata::dsv41k::sample_tokens (vendor/sampler.cu) instruction-for-instruction (0-ULP).
__global__ void __launch_bounds__(1024, 1) sample_tokens_batched_kernel(
    const float* __restrict__ logits, int n_vocab,
    const BatchedSampleRow* __restrict__ rows, int n_rows,
    int* __restrict__ out) {
    const int t = (int) blockIdx.x;
    if (t >= n_rows || n_vocab <= 0 || logits == nullptr || rows == nullptr || out == nullptr) return;
    const BatchedSampleRow row = rows[t];
    if (row.logit_row < 0) return;
    const float* l = logits + (size_t) row.logit_row * (size_t) n_vocab;

    constexpr int KMAX = 64;
    constexpr int kBins = 2048;
    constexpr int kCap = 1024;
    __shared__ int sel_ids[KMAX];
    __shared__ float sel_logit[KMAX];
    __shared__ unsigned int sh_prefix, sh_remaining, sh_ncand, sh_tie_base;
    __shared__ unsigned int pool[kBins + 1024];
    __shared__ int sh_bin;
    __shared__ unsigned int sh_ncoarse;

    // Fast greedy branch (matches sampler_greedy_kernel exactly, including -inf tie -> 0).
    if (!(row.temperature > 0.0f)) {
        float* sv = reinterpret_cast<float*>(pool);
        int* si = reinterpret_cast<int*>(pool + 32);
        float bv = __int_as_float(0xff800000);
        int best = n_vocab;
        for (int v = (int) threadIdx.x; v < n_vocab; v += (int) blockDim.x) {
            const float s = l[v];
            if (s > bv) { bv = s; best = v; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_down_sync(0xFFFFFFFFu, best, off);
            if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
        }
        const int lane = (int) (threadIdx.x & 31u);
        const int warp = (int) (threadIdx.x >> 5);
        if (lane == 0) { sv[warp] = bv; si[warp] = best; }
        __syncthreads();
        if (warp == 0) {
            const int nw = (int) ((blockDim.x + 31u) >> 5);
            float wv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
            int wi = lane < nw ? si[lane] : n_vocab;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                const int oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) out[t] = (wi < n_vocab) ? wi : 0;
        }
        return;
    }

    // Sampled branch (matches sampler_kernel<0> in vendor/sampler.cu exactly).
    const float inv_t = 1.0f / row.temperature;
    int k = (row.top_k > 0 && row.top_k < KMAX) ? row.top_k : KMAX;
    if (k > n_vocab) k = n_vocab;

    unsigned int* coarse = pool;
    unsigned int* ccand_u = pool;
    int* ccand_i = reinterpret_cast<int*>(pool) + kCap;
    unsigned int* hist = pool;
    unsigned int* cand_u = pool + 256;
    int* cand_i = reinterpret_cast<int*>(pool) + 256 + KMAX;
    unsigned int* scan = pool + kBins;

    for (int b = (int) threadIdx.x; b < kBins; b += (int) blockDim.x) coarse[b] = 0u;
    if (threadIdx.x == 0) sh_ncoarse = 0u;
    __syncthreads();
    for (int v = (int) threadIdx.x; v < n_vocab; v += (int) blockDim.x)
        atomicAdd(&coarse[detail::ordered_float_s16(l[v]) >> 21], 1u);
    __syncthreads();
    {
        const int nt = (int) blockDim.x, per = (kBins + nt - 1) / nt;
        const int b_hi = kBins - 1 - (int) threadIdx.x * per;
        unsigned int mine = 0u;
        for (int j = 0; j < per && b_hi - j >= 0; ++j) mine += coarse[b_hi - j];
        scan[threadIdx.x] = mine;
        __syncthreads();
        for (int off = 1; off < nt; off <<= 1) {
            const unsigned int add = (int) threadIdx.x >= off ? scan[threadIdx.x - off] : 0u;
            __syncthreads();
            scan[threadIdx.x] += add;
            __syncthreads();
        }
        unsigned int above = scan[threadIdx.x] - mine;
        if (above < (unsigned int) k && above + mine >= (unsigned int) k) {
            for (int j = 0; j < per && b_hi - j >= 0; ++j) {
                above += coarse[b_hi - j];
                if (above >= (unsigned int) k) { sh_bin = b_hi - j; sh_tie_base = above; break; }
            }
        }
        __syncthreads();
    }
    const int bin = sh_bin;
    const bool coarse_ok = sh_tie_base <= (unsigned int) kCap;
    if (coarse_ok) {
        for (int v = (int) threadIdx.x; v < n_vocab; v += (int) blockDim.x) {
            const unsigned int u = detail::ordered_float_s16(l[v]);
            if ((int) (u >> 21) >= bin) {
                const unsigned int at = atomicAdd(&sh_ncoarse, 1u);
                if (at < (unsigned int) kCap) { ccand_u[at] = u; ccand_i[at] = v; }
            }
        }
        __syncthreads();
        const int nc = (int) min(sh_ncoarse, (unsigned int) kCap);
        for (int i = (int) threadIdx.x; i < nc; i += (int) blockDim.x) {
            const unsigned int ui = ccand_u[i];
            const int ii = ccand_i[i];
            int r = 0;
            for (int j = 0; j < nc && r < k; ++j) {
                const unsigned int uj = ccand_u[j];
                r += uj > ui || (uj == ui && ccand_i[j] < ii);
            }
            if (r < k) {
                sel_ids[r] = ii;
                sel_logit[r] = l[ii];
            }
        }
        __syncthreads();
    } else {
        if (threadIdx.x == 0) {
            sh_prefix = 0u;
            sh_remaining = (unsigned int) k;
            sh_ncand = 0u;
        }
        unsigned int mask = 0u;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            for (int b = (int) threadIdx.x; b < 256; b += (int) blockDim.x) hist[b] = 0u;
            __syncthreads();
            const unsigned int prefix = sh_prefix;
            for (int v = (int) threadIdx.x; v < n_vocab; v += (int) blockDim.x) {
                const unsigned int u = detail::ordered_float_s16(l[v]);
                if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                unsigned int cum = 0u, rem = sh_remaining;
                int d = 255;
                for (; d > 0; --d) {
                    if (cum + hist[d] >= rem) break;
                    cum += hist[d];
                }
                sh_remaining = rem - cum;
                sh_prefix = prefix | ((unsigned int) d << shift);
            }
            mask |= 255u << shift;
            __syncthreads();
        }
        const unsigned int T = sh_prefix;
        const unsigned int need = sh_remaining;
        for (int v = (int) threadIdx.x; v < n_vocab; v += (int) blockDim.x) {
            const unsigned int u = detail::ordered_float_s16(l[v]);
            if (u > T) {
                const unsigned int at = atomicAdd(&sh_ncand, 1u);
                if (at < (unsigned int) KMAX) { cand_u[at] = u; cand_i[at] = v; }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) sh_tie_base = sh_ncand;
        {
            const int nt = (int) blockDim.x;
            const int chunk = (n_vocab + nt - 1) / nt;
            const int lo = (int) threadIdx.x * chunk, hi = min(n_vocab, lo + chunk);
            unsigned int mine = 0u;
            for (int v = lo; v < hi; ++v) mine += detail::ordered_float_s16(l[v]) == T;
            scan[threadIdx.x] = mine;
            __syncthreads();
            for (int off = 1; off < nt; off <<= 1) {
                const unsigned int add = (int) threadIdx.x >= off ? scan[threadIdx.x - off] : 0u;
                __syncthreads();
                scan[threadIdx.x] += add;
                __syncthreads();
            }
            unsigned int rank = scan[threadIdx.x] - mine;
            for (int v = lo; v < hi && rank < need; ++v) {
                if (detail::ordered_float_s16(l[v]) == T) {
                    const unsigned int at = sh_tie_base + rank;
                    if (at < (unsigned int) KMAX) { cand_u[at] = T; cand_i[at] = v; }
                    ++rank;
                }
            }
        }
        __syncthreads();
        if ((int) threadIdx.x < k) {
            const unsigned int ui = cand_u[threadIdx.x];
            const int ii = cand_i[threadIdx.x];
            int r = 0;
            for (int j = 0; j < k; ++j) {
                const unsigned int uj = cand_u[j];
                r += uj > ui || (uj == ui && cand_i[j] < ii);
            }
            sel_ids[r] = ii;
            sel_logit[r] = l[ii];
        }
        __syncthreads();
    }

    if (threadIdx.x != 0) return;
    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) mx = fmaxf(mx, sel_logit[i]);
    if (row.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += exp((double) sel_logit[i] - (double) mx);
        double cum = 0.0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += exp((double) sel_logit[i] - (double) mx) / sum;
            if (cum >= (double) row.top_p) { cut = i + 1; break; }
        }
        const int mk = row.min_keep > 0 ? row.min_keep : 1;
        if (cut < mk) cut = mk < k ? mk : k;
        n_keep = cut;
    }
    if (row.min_p > 0.0f) {
        const float thresh = sel_logit[0] + logf(row.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel_logit[i] < thresh) { n_keep = i; break; }
        if (n_keep < 1) n_keep = 1;
    }
    float smx = sel_logit[0] * inv_t;
    for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, sel_logit[i] * inv_t);
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) sum += exp((double) (sel_logit[i] * inv_t) - (double) smx);
    const float u = detail::philox_uniform_s16(row.seed, row.counter);
    double cum = 0.0;
    int pick = sel_ids[n_keep - 1];
    for (int i = 0; i < n_keep; ++i) {
        cum += exp((double) (sel_logit[i] * inv_t) - (double) smx) / sum;
        if ((double) u < cum) { pick = sel_ids[i]; break; }
    }
    out[t] = pick;
}

struct BatchedSamplerState {
    static constexpr int kMaxRows = 128;
    static constexpr int kRingSlots = 16;

    BatchedSampleRow* d_rows = nullptr;
    BatchedSampleRow* h_rows = nullptr;
    int slot = 0;
    int dev_id = -1;
    bool failed = false;

    bool ensure(int target_dev_id) {
        if (d_rows != nullptr && h_rows != nullptr && dev_id == target_dev_id) return true;
        if (failed) return false;
        destroy();
        if (cudaSetDevice(target_dev_id) != cudaSuccess) { (void) cudaGetLastError(); failed = true; return false; }
        const size_t db = (size_t) kMaxRows * sizeof(BatchedSampleRow);
        const size_t hb = (size_t) kRingSlots * (size_t) kMaxRows * sizeof(BatchedSampleRow);
        if (cudaMalloc(&d_rows, db) != cudaSuccess ||
            cudaHostAlloc(&h_rows, hb, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            destroy();
            failed = true;
            return false;
        }
        dev_id = target_dev_id;
        slot = 0;
        return true;
    }

    bool launch(int target_dev_id, const float* logits, int n_vocab,
                const BatchedSampleRow* host_rows, int n_rows, int* d_out, cudaStream_t s) {
        if (n_rows <= 0 || n_rows > kMaxRows || n_vocab <= 0 ||
            logits == nullptr || host_rows == nullptr || d_out == nullptr)
            return false;
        if (!ensure(target_dev_id)) return false;
        BatchedSampleRow* dst_h = h_rows + (size_t) (slot++ & (kRingSlots - 1)) * (size_t) kMaxRows;
        std::memcpy(dst_h, host_rows, (size_t) n_rows * sizeof(BatchedSampleRow));
        if (cudaMemcpyAsync(d_rows, dst_h, (size_t) n_rows * sizeof(BatchedSampleRow),
                            cudaMemcpyHostToDevice, s) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        strata_ds4_launch(sample_tokens_batched_kernel, (unsigned) n_rows, 1024u, 0, s,
                          logits, n_vocab, d_rows, n_rows, d_out);
        return true;
    }

    void destroy() {
        if (d_rows != nullptr) {
            if (dev_id >= 0) (void) cudaSetDevice(dev_id);
            (void) cudaFree(d_rows);
            d_rows = nullptr;
        }
        if (h_rows != nullptr) {
            (void) cudaFreeHost(h_rows);
            h_rows = nullptr;
        }
        dev_id = -1;
        slot = 0;
    }
};

// ---------------------------------------------------------------------------
// 4. Indirect d_win_ptrs[] ring_to_ext kernels for DS4_MTP_GRAPH=1 (0-ULP, 0 spills)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128) ring_to_ext_ind_512_kernel(
    const uint8_t* const* __restrict__ ring_slot, uint16_t* __restrict__ ext, int n) {
    __shared__ float sm_e4m3[256];
    const int tid = (int) threadIdx.x;
    sm_e4m3[tid] = e4m3_value((uint8_t) tid);
    sm_e4m3[tid + 128] = e4m3_value((uint8_t) (tid + 128));
    __syncthreads();
    const int r = (int) blockIdx.x * 4 + (tid >> 5);
    if (r >= n) return;
    const uint8_t* ring = *ring_slot;
    detail::ring_row_to_ext_512_s16(ring, ext + (size_t) r * 512, r, n, tid & 31, sm_e4m3);
}

__global__ void __launch_bounds__(128) ring_to_ext_runs_ind_512_kernel(
    const uint8_t* const* __restrict__ ring_ptrs, int run_stride, uint16_t* __restrict__ ext, int n) {
    __shared__ float sm_e4m3[256];
    const int tid = (int) threadIdx.x;
    sm_e4m3[tid] = e4m3_value((uint8_t) tid);
    sm_e4m3[tid + 128] = e4m3_value((uint8_t) (tid + 128));
    __syncthreads();
    const int r = (int) blockIdx.x * 4 + (tid >> 5);
    const int k = (int) blockIdx.y;
    if (r >= n) return;
    const uint8_t* ring = ring_ptrs[k];
    detail::ring_row_to_ext_512_s16(ring, ext + ((size_t) k * (size_t) run_stride + (size_t) r) * 512,
                                    r, n, tid & 31, sm_e4m3);
}

inline void ring_to_ext_ind_512(const uint8_t* const* ring_slot, uint16_t* ext, int n, cudaStream_t s) {
    if (n <= 0 || ring_slot == nullptr || ext == nullptr) return;
    const int blocks = (n + 3) / 4;
    strata_ds4_launch(ring_to_ext_ind_512_kernel, (unsigned) blocks, 128u, 0, s, ring_slot, ext, n);
}

inline void ring_to_ext_runs_ind_512(const uint8_t* const* ring_ptrs, int runs, int run_stride,
                                     uint16_t* ext, int n, cudaStream_t s) {
    if (runs <= 0 || n <= 0) return;
    const int blocks = (n + 3) / 4;
    strata_ds4_launch(ring_to_ext_runs_ind_512_kernel, dim3((unsigned) blocks, (unsigned) runs), 128u, 0, s,
                      ring_ptrs, run_stride, ext, n);
}

// ---------------------------------------------------------------------------
// 5. Graphable Indirect-Seq DSpark Markov Argmax/Pick Kernels + HeadMkGraphCache
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(1024) argmax_share_ptr_kernel(
    const float* __restrict__ row, int vn, int v0, unsigned* slot, const unsigned* __restrict__ seq_ptr) {
    __shared__ float sv[32];
    __shared__ int si[32];
    float bv = __int_as_float(0xff800000);
    int bi = 0x7fffffff;
    for (int i = (int) threadIdx.x; i < vn; i += (int) blockDim.x) {
        const float x = row[i];
        if (x > bv) bv = x, bi = i;
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if ((threadIdx.x & 31u) == 0u) sv[threadIdx.x >> 5] = bv, si[threadIdx.x >> 5] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) (blockDim.x >> 5); ++w)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) bv = sv[w], bi = si[w];
        const unsigned seq = *seq_ptr;
        slot[0] = __float_as_uint(bv);
        slot[1] = (unsigned) (v0 + (bi == 0x7fffffff ? 0 : bi));
        __threadfence_system();
        *(volatile unsigned*) (slot + 2) = seq;
    }
}

__global__ void __launch_bounds__(256) markov_pick_ptr_kernel(
    const unsigned* slots, int nm, const unsigned* __restrict__ seq_ptr,
    int* tok, const uint16_t* E, uint16_t* erow, int R) {
    __shared__ int pick;
    const unsigned seq = *seq_ptr;
    if ((int) threadIdx.x < nm) {
        while ((int) (*(volatile const unsigned*) (slots + (size_t) threadIdx.x * 4 + 2) - seq) < 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = __int_as_float(0xff800000);
        int bi = 0x7fffffff;
        for (int m = 0; m < nm; ++m) {
            const float v = __uint_as_float(*(volatile const unsigned*) (slots + (size_t) m * 4));
            const int i = (int) *(volatile const unsigned*) (slots + (size_t) m * 4 + 1);
            if (v > bv || (v == bv && i < bi)) bv = v, bi = i;
        }
        if (bi < 0 || bi == 0x7fffffff) bi = 0;
        pick = bi;
        *tok = bi;
    }
    __syncthreads();
    for (int i = (int) threadIdx.x; i < R; i += (int) blockDim.x) erow[i] = __ldcv(E + (size_t) pick * (size_t) R + i);
}

__global__ void __launch_bounds__(1024) argmax_share_batch_ptr_kernel(
    const float* __restrict__ logits_base, size_t row_stride, int n, int T, int step,
    int vn, int v0, unsigned* slots_base, int nm, int m, const unsigned* __restrict__ seq_ptr) {
    __shared__ float sv[32];
    __shared__ int si[32];
    const int c = (int) blockIdx.x;
    if (c >= n) return;
    const int r = c * T + step;
    const float* row = logits_base + (size_t) r * row_stride;
    unsigned* slot = slots_base + ((size_t) r * (size_t) nm + (size_t) m) * 4;

    float bv = __int_as_float(0xff800000);
    int bi = 0x7fffffff;
    if ((((uintptr_t) row & 15u) == 0u) && (vn >= 4)) {
        const int vn4 = vn >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(row);
        for (int q = (int) threadIdx.x; q < vn4; q += (int) blockDim.x) {
            const float4 f = r4[q];
            const int b = q << 2;
            if (f.x > bv) bv = f.x, bi = b;
            if (f.y > bv) bv = f.y, bi = b + 1;
            if (f.z > bv) bv = f.z, bi = b + 2;
            if (f.w > bv) bv = f.w, bi = b + 3;
        }
        for (int i = (vn4 << 2) + (int) threadIdx.x; i < vn; i += (int) blockDim.x) {
            const float x = row[i];
            if (x > bv) bv = x, bi = i;
        }
    } else {
        for (int i = (int) threadIdx.x; i < vn; i += (int) blockDim.x) {
            const float x = row[i];
            if (x > bv) bv = x, bi = i;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if ((threadIdx.x & 31u) == 0u) sv[threadIdx.x >> 5] = bv, si[threadIdx.x >> 5] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) (blockDim.x >> 5); ++w)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) bv = sv[w], bi = si[w];
        const unsigned seq = *seq_ptr;
        slot[0] = __float_as_uint(bv);
        slot[1] = (unsigned) (v0 + (bi == 0x7fffffff ? 0 : bi));
        __threadfence_system();
        *(volatile unsigned*) (slot + 2) = seq;
    }
}

__global__ void __launch_bounds__(256) markov_pick_batch_ptr_kernel(
    const unsigned* slots_base, int n, int T, int step, int W, int nm,
    const unsigned* __restrict__ seq_ptr, int* toks_base, const uint16_t* E, uint16_t* erows_base, int R) {
    __shared__ int pick;
    const int c = (int) blockIdx.x;
    if (c >= n) return;
    const int r = c * T + step;
    const unsigned* slots = slots_base + (size_t) r * (size_t) nm * 4;
    const unsigned seq = *seq_ptr;
    if ((int) threadIdx.x < nm) {
        while ((int) (*(volatile const unsigned*) (slots + (size_t) threadIdx.x * 4 + 2) - seq) < 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = __int_as_float(0xff800000);
        int bi = 0x7fffffff;
        for (int m = 0; m < nm; ++m) {
            const float v = __uint_as_float(*(volatile const unsigned*) (slots + (size_t) m * 4));
            const int i = (int) *(volatile const unsigned*) (slots + (size_t) m * 4 + 1);
            if (v > bv || (v == bv && i < bi)) bv = v, bi = i;
        }
        if (bi < 0 || bi == 0x7fffffff) bi = 0;
        pick = bi;
        toks_base[(size_t) c * (size_t) W + (size_t) step + 1] = bi;
    }
    __syncthreads();
    uint16_t* erow = erows_base + (size_t) c * (size_t) R;
    for (int i = (int) threadIdx.x; i < R; i += (int) blockDim.x) erow[i] = __ldcv(E + (size_t) pick * (size_t) R + i);
}

inline void argmax_share_ptr(const float* row, int vn, int v0, unsigned* slot,
                             const unsigned* seq_ptr, cudaStream_t s) {
    strata_ds4_launch(argmax_share_ptr_kernel, 1u, 1024u, 0, s, row, vn, v0, slot, seq_ptr);
}

inline void markov_pick_ptr(const unsigned* slots, int nm, const unsigned* seq_ptr,
                            int* tok, const uint16_t* E, uint16_t* erow, int R, cudaStream_t s) {
    strata_ds4_launch(markov_pick_ptr_kernel, 1u, 256u, 0, s, slots, nm, seq_ptr, tok, E, erow, R);
}

inline void argmax_share_batch_ptr(const float* logits_base, size_t row_stride, int n, int T, int step,
                                   int vn, int v0, unsigned* slots_base, int nm, int m,
                                   const unsigned* seq_ptr, cudaStream_t s) {
    if (n <= 0) return;
    strata_ds4_launch(argmax_share_batch_ptr_kernel, (unsigned) n, 1024u, 0, s,
                      logits_base, row_stride, n, T, step, vn, v0, slots_base, nm, m, seq_ptr);
}

inline void markov_pick_batch_ptr(const unsigned* slots_base, int n, int T, int step, int W, int nm,
                                  const unsigned* seq_ptr, int* toks_base, const uint16_t* E,
                                  uint16_t* erows_base, int R, cudaStream_t s) {
    if (n <= 0) return;
    strata_ds4_launch(markov_pick_batch_ptr_kernel, (unsigned) n, 256u, 0, s,
                      slots_base, n, T, step, W, nm, seq_ptr, toks_base, E, erows_base, R);
}

#endif   // !STRATA_USE_HIP && !STRATA_METAL && __CUDACC__

// Per-head-GPU static unrolled Head+Markov+Confidence+D2H CUDA Graph LRU cache.
struct HeadMkGraphKey {
    int mode = 0;          // 0 = draft_ single, 1 = draft_multi_, 2 = spipe_draft_multi_
    int n = 0;             // batch conversations (1 for single)
    int T = 0;             // T_out or d_block
    int nm = 0;            // head group size
    int m = 0;             // head member index
    int copy_x_d2d = 0;    // 1 if graph performs ao<-x D2D (or draft_x<-draft_ao D2D)
    const void* x_ptr = nullptr;
    const void* ao_ptr = nullptr;
    const void* logits_ptr = nullptr;
    const void* ints_ptr = nullptr;
    const void* erow_ptr = nullptr;
    const void* confv_ptr = nullptr;

    bool operator==(const HeadMkGraphKey& o) const noexcept {
        return mode == o.mode && n == o.n && T == o.T && nm == o.nm && m == o.m &&
               copy_x_d2d == o.copy_x_d2d && x_ptr == o.x_ptr && ao_ptr == o.ao_ptr &&
               logits_ptr == o.logits_ptr && ints_ptr == o.ints_ptr && erow_ptr == o.erow_ptr &&
               confv_ptr == o.confv_ptr;
    }
};

template <class GraphExec>
class HeadMkGraphCache {
public:
    static constexpr size_t kMaxEntries = 16;

    struct Entry {
        HeadMkGraphKey key{};
        GraphExec exec = nullptr;
        uint64_t stamp = 0;
        bool valid = false;
    };

    GraphExec lookup(const HeadMkGraphKey& key) {
        for (Entry& e : entries_) {
            if (e.valid && e.exec != nullptr && e.key == key) {
                e.stamp = ++tick_;
                return e.exec;
            }
        }
        return nullptr;
    }

    template <class DestroyFn>
    void store(const HeadMkGraphKey& key, GraphExec exec, DestroyFn&& destroy) {
        if (exec == nullptr) return;
        size_t slot = kMaxEntries;
        uint64_t oldest = ~uint64_t{0};
        size_t victim = 0;
        for (size_t i = 0; i < kMaxEntries; ++i) {
            if (entries_[i].valid && entries_[i].key == key) { slot = i; break; }
            if (!entries_[i].valid && slot == kMaxEntries) slot = i;
            if (entries_[i].stamp < oldest) { oldest = entries_[i].stamp; victim = i; }
        }
        if (slot == kMaxEntries) slot = victim;
        Entry& e = entries_[slot];
        if (e.exec != nullptr && e.exec != exec) destroy(e.exec);
        e.key = key;
        e.exec = exec;
        e.stamp = ++tick_;
        e.valid = true;
    }

    template <class DestroyFn>
    void clear(DestroyFn&& destroy) {
        for (Entry& e : entries_) {
            if (e.exec != nullptr) {
                destroy(e.exec);
                e.exec = nullptr;
            }
            e.valid = false;
        }
    }

private:
    std::array<Entry, kMaxEntries> entries_{};
    uint64_t tick_ = 0;
};

}   // namespace strata::ds4::host_s16
