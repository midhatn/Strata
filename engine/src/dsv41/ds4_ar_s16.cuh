// Copyright (c) 2026 Strata contributors (MIT).
// Wave S16: Cleanroom 2-Level Hierarchical NV6 + Dual-Xeon L3-DDIO Host-SHM Collective Engine
// for 4-GPU Socket-Local (PP=2 x TP=4 / PP=2 x (EP=2 x TP=2), 0 UPI hops) and Full 8-GPU (TP=8 / EP=4xTP=2 / EP=8).
//
// Design invariants:
//   1. STRICT SPLIT-BUFFER PAT RULE:
//      - GPU -> CPU/Peer `in_buf` + all sequence flags are STRICTLY Write-Back (WB) pinned mapped memory
//        NUMA-bound (`MPOL_BIND`) to each NV6 pair's local socket so GPU posted writes land in local Xeon L3 DDIO.
//      - CPU -> GPU `out_buf` is a strictly separate allocation/page supporting runtime WB vs Write-Combined
//        (`DS4_AR_SHM_WC=0|1`) with `_mm_sfence()` before release flag store.
//   2. 100% GRID-BARRIER-FREE (Volta sm_70 Xid-43 safe):
//      - Zero cross-CTA spin waits inside any kernel. Only the last CTA (`atom.acq_rel.gpu`) publishes the
//        system-scope release flag (`st.release.sys`) and advances `*d_seq` (when graph-mode is enabled).
//   3. 100% CUDA-GRAPH CAPTUREABLE PURE-GPU PATH (Mode kGpuSplit / kGpuFull + HostShmAllToAllGroup):
//      - All kernels compute `slot = seq & (kRingSlots - 1)` from base pointers + device-side `*d_seq` counter,
//        enabling infinite zero-host-sync CUDA Graph replays with zero CPU switch threads and zero host updates.
//   4. ZERO AVX-512 L0 DOWNCLOCKING BY DEFAULT:
//      - CPU switch mode defaults to 256-bit AVX2 + F16C (`YMM`, preserves Cascade Lake L0 turbo), with opt-in
//        runtime-gated AVX-512F (`DS4_AR_SHM_AVX512=1`) and portable scalar fallback.
//   5. CANONICAL ASSOCIATIVITY:
//      - Deterministic tree order `((pair0 + pair1) + (pair2 + pair3))` so all 4/8 GPUs observe bit-exact output.
#pragma once

#include "ds4_os.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if !defined(STRATA_METAL) && !defined(STRATA_USE_HIP) && defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "ds4_kernels.cuh"
#endif

namespace strata::ds4::ar16 {

static constexpr int kMaxPairs = 4;
static constexpr int kMaxRanks = 8;
static constexpr int kMaxSocks = 2;
static constexpr int kRingSlots = 4;       // power of 2; race-free via in-order stream causal chain
static constexpr size_t kJobRingSize = 1024;  // host->CPU switch async job ring (holds 12+ full 80-AR passes)
static constexpr size_t kFlagStrideU32 = 32;  // 128 B cacheline-pair padding (zero Xeon adjacent-line false sharing)

enum class ArShmMode : int {
    kGpuSplit = 0,   // Pure-GPU Split-8 NV6 + Host-SHM pull (0 CPU, 100% CUDA-Graph captureable)
    kGpuFull  = 1,   // Pure-GPU 2-kernel full pull (0 CPU, 100% CUDA-Graph captureable, optional fused HcPost)
    kCpuSwitch = 2,  // Dual-Xeon L3-DDIO AVX2/AVX-512 CPU switch (separate WB in_buf + WB/WC out_buf)
};

/// Runtime mode toggles.
inline ArShmMode shm_default_mode() {
    static const ArShmMode m = [] {
        const char* e = std::getenv("DS4_AR_SHM_MODE");
        if (e == nullptr || !*e) return ArShmMode::kGpuSplit;
        if (std::strcmp(e, "cpu") == 0) return ArShmMode::kCpuSwitch;
        if (std::strcmp(e, "gpu_full") == 0) return ArShmMode::kGpuFull;
        return ArShmMode::kGpuSplit;
    }();
    return m;
}

inline bool shm_use_wc_out() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_AR_SHM_WC");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

inline bool shm_use_avx512() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_AR_SHM_AVX512");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

inline int shm_spin_us() {
    static const int us = [] {
        const char* e = std::getenv("DS4_AR_SHM_SPIN_US");
        return e != nullptr ? std::max(0, std::atoi(e)) : 20000;
    }();
    return us;
}

inline size_t shm_split_gather_bytes() {
    static const size_t b = [] {
        const char* e = std::getenv("DS4_AR_SHM_SPLIT_BYTES");
        return e != nullptr ? (size_t) std::max(0, std::atoi(e)) : (size_t) 65536;
    }();
    return b;
}

namespace cpu_ops {

inline void pause_cpu() {
#if defined(_MSC_VER)
    _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}

inline void store_fence() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_sfence();
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
}

inline float fp16_to_f32_scalar(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x03ffu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            uint32_t mm = m;
            int exp = -14;
            while ((mm & 0x0400u) == 0) { mm <<= 1; --exp; }
            mm &= 0x03ffu;
            bits = s | ((uint32_t) (exp + 127) << 23) | (mm << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline uint16_t f32_to_fp16_scalar(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_b = bits & 0x7fffffffu;
    if (abs_b >= 0x7f800000u) {
        const uint32_t mant = (bits & 0x007fffffu) ? (0x0200u | ((bits & 0x007fffffu) >> 13)) : 0u;
        return (uint16_t) (sign | 0x7c00u | mant);
    }
    if (abs_b > 0x477fe000u) return (uint16_t) (sign | 0x7c00u);
    if (abs_b < 0x38800000u) {
        if (abs_b < 0x33000000u) return (uint16_t) sign;
        const uint32_t shift = 113u - (abs_b >> 23);
        const uint32_t mant = (0x00800000u | (abs_b & 0x007fffffu));
        const uint32_t half_bit = 1u << (shift + 12u);
        const uint32_t rem_mask = (half_bit << 1) - 1u;
        const uint32_t q = mant >> (shift + 13u);
        const uint32_t rem = mant & rem_mask;
        const uint32_t round_up = (rem > half_bit) || (rem == half_bit && (q & 1u));
        return (uint16_t) (sign | (q + round_up));
    }
    const uint32_t rounded = abs_b + 0x00000fffu + ((abs_b >> 13) & 1u);
    return (uint16_t) (sign | (((rounded >> 23) - 112u) << 10) | ((rounded >> 13) & 0x3ffu));
}

inline void add_f32_scalar(const float* a, const float* b, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = a[i] + b[i];
}

inline void add_f16_scalar(const uint16_t* a, const uint16_t* b, uint16_t* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = f32_to_fp16_scalar(fp16_to_f32_scalar(a[i]) + fp16_to_f32_scalar(b[i]));
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
inline bool has_avx2_f16c() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
    return ok;
}
inline bool has_avx512f_f16c() {
    static const bool ok = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("f16c");
    return ok;
}

__attribute__((target("avx2,f16c")))
inline void add_f32_avx2(const float* a, const float* b, float* dst, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        __m256 v1 = _mm256_add_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        _mm256_storeu_ps(dst + i, v0);
        _mm256_storeu_ps(dst + i + 8, v1);
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    for (; i < n; ++i) dst[i] = a[i] + b[i];
}

__attribute__((target("avx2,f16c")))
inline void add_f16_avx2(const uint16_t* a, const uint16_t* b, uint16_t* dst, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 a0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (a + i)));
        __m256 b0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (b + i)));
        __m256 a1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (a + i + 8)));
        __m256 b1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (b + i + 8)));
        _mm_storeu_si128((__m128i*) (dst + i), _mm256_cvtps_ph(_mm256_add_ps(a0, b0), _MM_FROUND_TO_NEAREST_INT));
        _mm_storeu_si128((__m128i*) (dst + i + 8), _mm256_cvtps_ph(_mm256_add_ps(a1, b1), _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i + 8 <= n; i += 8) {
        __m256 a0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (a + i)));
        __m256 b0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (b + i)));
        _mm_storeu_si128((__m128i*) (dst + i), _mm256_cvtps_ph(_mm256_add_ps(a0, b0), _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < n; ++i) dst[i] = f32_to_fp16_scalar(fp16_to_f32_scalar(a[i]) + fp16_to_f32_scalar(b[i]));
}

__attribute__((target("avx512f,f16c")))
inline void add_f32_avx512(const float* a, const float* b, float* dst, size_t n) {
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512 v0 = _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        __m512 v1 = _mm512_add_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        _mm512_storeu_ps(dst + i, v0);
        _mm512_storeu_ps(dst + i + 16, v1);
    }
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
    }
    for (; i < n; ++i) dst[i] = a[i] + b[i];
}

__attribute__((target("avx512f,f16c")))
inline void add_f16_avx512(const uint16_t* a, const uint16_t* b, uint16_t* dst, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 a0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (a + i)));
        __m512 b0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (b + i)));
        _mm256_storeu_si256((__m256i*) (dst + i), _mm512_cvtps_ph(_mm512_add_ps(a0, b0), _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < n; ++i) dst[i] = f32_to_fp16_scalar(fp16_to_f32_scalar(a[i]) + fp16_to_f32_scalar(b[i]));
}
#endif

/// Dispatch 2-way addition preserving L0 turbo via AVX2 by default (AVX-512 opt-in via use_avx512).
inline void add_f32(const float* a, const float* b, float* dst, size_t n, bool use_avx512 = false) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (use_avx512 && has_avx512f_f16c()) { add_f32_avx512(a, b, dst, n); return; }
    if (has_avx2_f16c()) { add_f32_avx2(a, b, dst, n); return; }
#else
    (void) use_avx512;
#endif
    add_f32_scalar(a, b, dst, n);
}

inline void add_f16(const uint16_t* a, const uint16_t* b, uint16_t* dst, size_t n, bool use_avx512 = false) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (use_avx512 && has_avx512f_f16c()) { add_f16_avx512(a, b, dst, n); return; }
    if (has_avx2_f16c()) { add_f16_avx2(a, b, dst, n); return; }
#else
    (void) use_avx512;
#endif
    add_f16_scalar(a, b, dst, n);
}

}  // namespace cpu_ops

/// Shared descriptor for a single Host-SHM CPU-switch job.
struct ShmJobDesc {
    uint32_t seq = 0;        // monotonic 1-based sequence number
    uint32_t n_elems = 0;    // total elements across BOTH halves
    uint32_t n0 = 0;         // elements in rank-0 half (multiple of 4)
    uint32_t n1 = 0;         // elements in rank-1 half (multiple of 4)
    uint8_t fp16 = 0;        // 0 = FP32 exact, 1 = FP16 transport
    uint8_t pad[3] = {};
};

/// Pure host-side 2-socket L3-DDIO reduction engine (testable with 0 GPUs, wired directly to CUDA mapped memory).
/// Supports n_pairs == 2 (1 socket, 0 UPI hops) and n_pairs == 4 (2 sockets, 1 parallel UPI exchange).
class HostShmSwitch {
public:
    struct Layout {
        int n_pairs = 0;                // 2 (4-GPU local) or 4 (8-GPU full rig)
        int n_socks = 0;                // 1 (for n_pairs==2) or 2 (for n_pairs==4)
        size_t slot_stride_bytes = 0;   // bytes per (slot, pair, rank) buffer (256 B aligned)
        uint8_t* in_buf[kMaxPairs][2] = {};    // GPU -> CPU (STRICTLY WB!)
        uint8_t* mid_buf[kMaxSocks][2] = {};   // Socket-local intermediate sum (WB, n_pairs == 4)
        uint8_t* out_buf[kMaxSocks][2] = {};   // CPU -> GPU (separate WB or WC allocation!)
        bool out_is_wc = false;
        uint32_t* in_seq[kMaxPairs][2] = {};   // STRICTLY WB, 128 B stride per slot
        uint32_t* out_seq[kMaxSocks][2] = {};  // STRICTLY WB, 128 B stride per slot
        int sock_cpu[kMaxSocks] = {-1, -1};
        bool use_avx512 = false;
        int spin_us = 20000;
    };

    HostShmSwitch() = default;
    HostShmSwitch(const HostShmSwitch&) = delete;
    HostShmSwitch& operator=(const HostShmSwitch&) = delete;
    ~HostShmSwitch() { stop(); }

    bool start(const Layout& lay) {
        stop();
        if ((lay.n_pairs != 2 && lay.n_pairs != 4) || lay.slot_stride_bytes == 0) return false;
        lay_ = lay;
        lay_.n_socks = (lay.n_pairs == 4) ? 2 : 1;
        stop_.store(false, std::memory_order_relaxed);
        head_seq_.store(0, std::memory_order_relaxed);
        for (int s = 0; s < kMaxSocks; ++s) {
            tail_seq_[s].store(0, std::memory_order_relaxed);
            for (int r = 0; r < 2; ++r) mid_seq_[s][r].store(0, std::memory_order_relaxed);
        }
        for (int s = 0; s < lay_.n_socks; ++s) {
            ths_[s] = std::thread([this, s] { worker_loop(s); });
            if (lay_.sock_cpu[s] >= 0) os::pin_thread(ths_[s], lay_.sock_cpu[s]);
        }
        running_ = true;
        return true;
    }

    void stop() {
        if (!running_) return;
        stop_.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
        }
        wake_cv_.notify_all();
        for (int s = 0; s < kMaxSocks; ++s) {
            if (ths_[s].joinable()) ths_[s].join();
        }
        running_ = false;
    }

    /// Enqueue descriptor for sequence `desc.seq` (backpressure-safe for unlimited async GPU queues).
    void enqueue(const ShmJobDesc& desc) {
        for (;;) {
            uint32_t min_tail = tail_seq_[0].load(std::memory_order_acquire);
            if (lay_.n_socks > 1) {
                const uint32_t t1 = tail_seq_[1].load(std::memory_order_acquire);
                if ((int32_t) (t1 - min_tail) < 0) min_tail = t1;
            }
            if ((uint32_t) (desc.seq - min_tail) < (uint32_t) kJobRingSize) break;
            if (stop_.load(std::memory_order_acquire)) return;
            cpu_ops::pause_cpu();
        }
        jobs_[(size_t) (desc.seq & (kJobRingSize - 1))] = desc;
        // Dekker seq_cst store-load pair with worker_loop() sleeping_++ -> head_seq_ load (x86 TSO safe).
        head_seq_.store(desc.seq, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(wake_mu_);
            wake_cv_.notify_all();
        }
    }

private:
    static inline uint32_t load_acq(const uint32_t* p) {
        return reinterpret_cast<const std::atomic<uint32_t>*>(p)->load(std::memory_order_acquire);
    }
    static inline void store_rel(uint32_t* p, uint32_t v) {
        reinterpret_cast<std::atomic<uint32_t>*>(p)->store(v, std::memory_order_release);
    }
    static inline bool seq_ge(uint32_t cur, uint32_t target) { return (int32_t) (cur - target) >= 0; }

    void worker_loop(int sock) {
        const int p0 = sock * 2;
        const int p1 = sock * 2 + 1;
        const int peer_sock = 1 - sock;
        uint32_t cur_seq = 0;

        for (;;) {
            const uint32_t next_seq = cur_seq + 1u;
            const auto t0 = std::chrono::steady_clock::now();
            uint32_t spins = 0;
            while (!seq_ge(head_seq_.load(std::memory_order_acquire), next_seq)) {
                if (stop_.load(std::memory_order_acquire)) return;
                cpu_ops::pause_cpu();
                if ((++spins & 255u) == 0u) {
                    const auto el = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count();
                    if (el >= lay_.spin_us) {
                        std::unique_lock<std::mutex> lk(wake_mu_);
                        sleeping_.fetch_add(1, std::memory_order_seq_cst);
                        wake_cv_.wait(lk, [&] {
                            return stop_.load(std::memory_order_seq_cst) ||
                                   seq_ge(head_seq_.load(std::memory_order_seq_cst), next_seq);
                        });
                        sleeping_.fetch_sub(1, std::memory_order_relaxed);
                        if (stop_.load(std::memory_order_acquire)) return;
                        break;
                    }
                }
            }

            const ShmJobDesc job = jobs_[(size_t) (next_seq & (kJobRingSize - 1))];
            tail_seq_[sock].store(next_seq, std::memory_order_release);

            const size_t slot = (size_t) (next_seq & (kRingSlots - 1));
            const size_t f_off = slot * kFlagStrideU32;
            const size_t b_off = slot * lay_.slot_stride_bytes;
            const size_t ns[2] = {(size_t) job.n0, (size_t) job.n1};

            if (lay_.n_pairs == 2) {
                for (int r = 0; r < 2; ++r) {
                    if (ns[r] == 0) {
                        store_rel(lay_.out_seq[sock][r] + f_off, next_seq);
                        continue;
                    }
                    while (!seq_ge(load_acq(lay_.in_seq[p0][r] + f_off), next_seq) ||
                           !seq_ge(load_acq(lay_.in_seq[p1][r] + f_off), next_seq)) {
                        if (stop_.load(std::memory_order_acquire)) return;
                        cpu_ops::pause_cpu();
                    }
                    const uint8_t* a = lay_.in_buf[p0][r] + b_off;
                    const uint8_t* b = lay_.in_buf[p1][r] + b_off;
                    uint8_t* dst = lay_.out_buf[sock][r] + b_off;
                    if (job.fp16)
                        cpu_ops::add_f16((const uint16_t*) a, (const uint16_t*) b, (uint16_t*) dst, ns[r], lay_.use_avx512);
                    else
                        cpu_ops::add_f32((const float*) a, (const float*) b, (float*) dst, ns[r], lay_.use_avx512);
                    if (lay_.out_is_wc) cpu_ops::store_fence();
                    store_rel(lay_.out_seq[sock][r] + f_off, next_seq);
                }
            } else {
                for (int r = 0; r < 2; ++r) {
                    if (ns[r] == 0) {
                        mid_seq_[sock][r].store(next_seq, std::memory_order_release);
                        continue;
                    }
                    while (!seq_ge(load_acq(lay_.in_seq[p0][r] + f_off), next_seq) ||
                           !seq_ge(load_acq(lay_.in_seq[p1][r] + f_off), next_seq)) {
                        if (stop_.load(std::memory_order_acquire)) return;
                        cpu_ops::pause_cpu();
                    }
                    const uint8_t* a = lay_.in_buf[p0][r] + b_off;
                    const uint8_t* b = lay_.in_buf[p1][r] + b_off;
                    uint8_t* mid = lay_.mid_buf[sock][r] + b_off;
                    if (job.fp16)
                        cpu_ops::add_f16((const uint16_t*) a, (const uint16_t*) b, (uint16_t*) mid, ns[r], lay_.use_avx512);
                    else
                        cpu_ops::add_f32((const float*) a, (const float*) b, (float*) mid, ns[r], lay_.use_avx512);
                    mid_seq_[sock][r].store(next_seq, std::memory_order_release);
                }
                for (int r = 0; r < 2; ++r) {
                    if (ns[r] == 0) {
                        store_rel(lay_.out_seq[sock][r] + f_off, next_seq);
                        continue;
                    }
                    while (!seq_ge(mid_seq_[peer_sock][r].load(std::memory_order_acquire), next_seq)) {
                        if (stop_.load(std::memory_order_acquire)) return;
                        cpu_ops::pause_cpu();
                    }
                    const uint8_t* m0 = lay_.mid_buf[0][r] + b_off;
                    const uint8_t* m1 = lay_.mid_buf[1][r] + b_off;
                    uint8_t* dst = lay_.out_buf[sock][r] + b_off;
                    if (job.fp16)
                        cpu_ops::add_f16((const uint16_t*) m0, (const uint16_t*) m1, (uint16_t*) dst, ns[r], lay_.use_avx512);
                    else
                        cpu_ops::add_f32((const float*) m0, (const float*) m1, (float*) dst, ns[r], lay_.use_avx512);
                    if (lay_.out_is_wc) cpu_ops::store_fence();
                    store_rel(lay_.out_seq[sock][r] + f_off, next_seq);
                }
            }
            cur_seq = next_seq;
        }
    }

    Layout lay_{};
    bool running_ = false;
    std::thread ths_[kMaxSocks];
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) std::atomic<uint32_t> head_seq_{0};
    alignas(64) std::atomic<int> sleeping_{0};
    alignas(64) std::atomic<uint32_t> tail_seq_[kMaxSocks];
    alignas(64) std::atomic<uint32_t> mid_seq_[kMaxSocks][2];
    ShmJobDesc jobs_[kJobRingSize]{};
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;
};

#if !defined(STRATA_METAL) && !defined(STRATA_USE_HIP) && defined(__CUDACC__)

/// RAII NUMA-bound WB or WC GPU-mapped host buffer (zero leaks, enforces MPOL_BIND even for < 2 MiB flags).
struct MappedHostBuf {
    uint8_t* h_ptr = nullptr;
    uint8_t* d_ptr = nullptr;
    os::ThpBuf thp{};
    void* aligned_raw = nullptr;
    bool cuda_host_alloc = false;

    static void bind_numa(void* ptr, size_t len, int numa_node) {
#if defined(__linux__) && defined(SYS_mbind)
        if (numa_node >= 0 && numa_node < 256) {
            unsigned long mask[4] = {0, 0, 0, 0};
            mask[numa_node / 64] = 1ul << (numa_node % 64);
            (void) syscall(SYS_mbind, ptr, len, 2 /* MPOL_BIND */, mask, 256, 0);
        }
#else
        (void) ptr; (void) len; (void) numa_node;
#endif
    }

    bool alloc_wb(size_t bytes, int numa_node) {
        free();
        if (bytes == 0) return false;
        void* dp = nullptr;
        if (bytes >= (2ull << 20)) {
            thp = os::thp_alloc(bytes);
            if (thp.ptr != nullptr) {
                bind_numa(thp.ptr, thp.pin_bytes, numa_node);
                std::memset(thp.ptr, 0, bytes);
                if (cudaHostRegister(thp.ptr, thp.pin_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) == cudaSuccess) {
                    if (cudaHostGetDevicePointer(&dp, thp.ptr, 0) == cudaSuccess) {
                        h_ptr = static_cast<uint8_t*>(thp.ptr);
                        d_ptr = static_cast<uint8_t*>(dp);
                        return true;
                    }
                    (void) cudaHostUnregister(thp.ptr);
                }
                (void) cudaGetLastError();
                os::thp_free(thp);
            }
        }
#if defined(__linux__)
        {
            const size_t page_len = (bytes + 4095u) & ~size_t(4095);
            void* raw = nullptr;
            if (posix_memalign(&raw, 4096, page_len) == 0 && raw != nullptr) {
                bind_numa(raw, page_len, numa_node);
                std::memset(raw, 0, page_len);
                if (cudaHostRegister(raw, page_len, cudaHostRegisterMapped | cudaHostRegisterPortable) == cudaSuccess) {
                    if (cudaHostGetDevicePointer(&dp, raw, 0) == cudaSuccess) {
                        aligned_raw = raw;
                        h_ptr = static_cast<uint8_t*>(raw);
                        d_ptr = static_cast<uint8_t*>(dp);
                        return true;
                    }
                    (void) cudaHostUnregister(raw);
                }
                (void) cudaGetLastError();
                std::free(raw);
            }
        }
#endif
        void* raw = nullptr;
        if (cudaHostAlloc(&raw, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        std::memset(raw, 0, bytes);
        if (cudaHostGetDevicePointer(&dp, raw, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaFreeHost(raw);
            return false;
        }
        cuda_host_alloc = true;
        h_ptr = static_cast<uint8_t*>(raw);
        d_ptr = static_cast<uint8_t*>(dp);
        return true;
    }

    bool alloc_wc(size_t bytes) {
        free();
        if (bytes == 0) return false;
        void* raw = nullptr;
        if (cudaHostAlloc(&raw, bytes,
                          cudaHostAllocWriteCombined | cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, raw, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaFreeHost(raw);
            return false;
        }
        cuda_host_alloc = true;
        h_ptr = static_cast<uint8_t*>(raw);
        d_ptr = static_cast<uint8_t*>(dp);
        return true;
    }

    void free() {
        if (thp.ptr != nullptr) {
            (void) cudaHostUnregister(thp.ptr);
            os::thp_free(thp);
        } else if (aligned_raw != nullptr) {
            (void) cudaHostUnregister(aligned_raw);
            std::free(aligned_raw);
            aligned_raw = nullptr;
        } else if (cuda_host_alloc && h_ptr != nullptr) {
            (void) cudaFreeHost(h_ptr);
        }
        cuda_host_alloc = false;
        h_ptr = nullptr;
        d_ptr = nullptr;
    }
};

namespace gpu_detail {

__device__ __forceinline__ void st_rel_sys_u32(unsigned* p, unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    __threadfence_system();
    *(volatile unsigned*) p = v;
#endif
}

__device__ __forceinline__ unsigned ld_acq_sys_u32(const unsigned* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    unsigned v = *(const volatile unsigned*) p;
    __threadfence_system();
    return v;
#endif
}

__device__ __forceinline__ unsigned atom_acq_rel_gpu_add_u32(unsigned* p, unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(p, v);
#endif
}

__device__ __forceinline__ float4 ld_cs_f4(const float4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ void wait_sys_ge(const unsigned* flag, unsigned seq) {
    while ((int) (ld_acq_sys_u32(flag) - seq) < 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(32);
#endif
    }
}

__device__ __forceinline__ float sat_f16(float x) {
    return fminf(65504.0f, fmaxf(-65504.0f, x));
}

__device__ __forceinline__ uint2 pack_f4_to_h4(const float4 v) {
    const __half2 h0 = __floats2half2_rn(sat_f16(v.x), sat_f16(v.y));
    const __half2 h1 = __floats2half2_rn(sat_f16(v.z), sat_f16(v.w));
    uint2 u;
    u.x = *reinterpret_cast<const unsigned*>(&h0);
    u.y = *reinterpret_cast<const unsigned*>(&h1);
    return u;
}

__device__ __forceinline__ float4 unpack_h4_to_f4(const uint2 u) {
    const __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float4 add_f4(const float4 a, const float4 b) {
    return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}

__device__ __forceinline__ float4 load_shm_f4(const uint8_t* base, int i4, bool fp16) {
    if (fp16) return unpack_h4_to_f4(reinterpret_cast<const uint2*>(base)[i4]);
    return reinterpret_cast<const float4*>(base)[i4];
}

__device__ __forceinline__ void store_shm_f4(uint8_t* base, int i4, const float4 v, bool fp16) {
    if (fp16) reinterpret_cast<uint2*>(base)[i4] = pack_f4_to_h4(v);
    else reinterpret_cast<float4*>(base)[i4] = v;
}

__device__ __forceinline__ void hc_post4_exact(const float4 v, int t, int e0, const strata::ds4::HcPost& hp) {
    const float* rr = hp.res + (size_t) t * hp.hc * hp.dim + e0;
    float* oo = hp.out + (size_t) t * hp.hc * hp.dim + e0;
    const float* pp = hp.post + (size_t) t * 8;
    const float* cc = hp.comb + (size_t) t * 64;
    if (hp.hc == 4) {
        float4 r[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) r[j] = *reinterpret_cast<const float4*>(rr + (size_t) j * hp.dim);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float pk = pp[kk];
            float4 a = make_float4(__fmul_rn(pk, v.x), __fmul_rn(pk, v.y), __fmul_rn(pk, v.z), __fmul_rn(pk, v.w));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float c = cc[j * 4 + kk];
                a.x = __fmaf_rn(c, r[j].x, a.x);
                a.y = __fmaf_rn(c, r[j].y, a.y);
                a.z = __fmaf_rn(c, r[j].z, a.z);
                a.w = __fmaf_rn(c, r[j].w, a.w);
            }
            *reinterpret_cast<float4*>(oo + (size_t) kk * hp.dim) = a;
        }
        return;
    }
    const float vv[4] = {v.x, v.y, v.z, v.w};
    for (int u = 0; u < 4; ++u) {
        for (int kk = 0; kk < hp.hc; ++kk) {
            float a = __fmul_rn(pp[kk], vv[u]);
            for (int j = 0; j < hp.hc; ++j) a = __fmaf_rn(cc[j * hp.hc + kk], rr[(size_t) j * hp.dim + u], a);
            oo[(size_t) kk * hp.dim + u] = a;
        }
    }
}

}  // namespace gpu_detail

/// Phase 1 (Grid-Barrier-Free & 100% CUDA-Graph Captureable):
/// Intra-pair NV6 ReduceScatter -> Coalesced Posted Write to local-NUMA WB `in_buf`.
/// When `d_seq != nullptr` (graph mode), every CTA reads `seq = *d_seq + 1u` at entry, and ONLY the last CTA
/// (`done_ctas == gridDim.x`, guaranteed AFTER all CTAs finished reading `*d_seq` and `__syncthreads()`) writes
/// `*d_seq = seq` and publishes `shm_in_seq` + `peer_done`.
template <bool F16_XPORT>
__global__ void __launch_bounds__(256) ar_s16_scatter_kernel(
    const float* __restrict__ my_x, const float* __restrict__ peer_x,
    int half_off4, int half_n4,
    unsigned* __restrict__ nv_peer_flags, unsigned* __restrict__ nv_local_flags,
    unsigned* __restrict__ local_cnt,
    uint8_t* __restrict__ shm_in_base, size_t slot_stride,
    unsigned* __restrict__ shm_in_seq_base,
    unsigned* __restrict__ d_seq, unsigned seq_imm) {
    __shared__ unsigned s_seq;
    if (threadIdx.x == 0) s_seq = (d_seq != nullptr) ? (*d_seq + 1u) : seq_imm;
    __syncthreads();
    const unsigned seq = s_seq;
    const size_t slot = (size_t) (seq & (unsigned) (kRingSlots - 1));

    unsigned* peer_rdy   = nv_peer_flags  + slot * 32u + 0u;
    unsigned* peer_done  = nv_peer_flags  + slot * 32u + 1u;
    unsigned* my_rdy     = nv_local_flags + slot * 32u + 0u;
    unsigned* my_done    = nv_local_flags + slot * 32u + 1u;
    unsigned* local_sent = nv_local_flags + slot * 32u + 2u;

    if (threadIdx.x == 0) {
        if (atomicExch(local_sent, seq) != seq) {
            __threadfence_system();
            gpu_detail::st_rel_sys_u32(peer_rdy, seq);
        }
        gpu_detail::wait_sys_ge(my_rdy, seq);
    }
    __syncthreads();

    uint8_t* shm_in_dst = shm_in_base + slot * slot_stride;
    const float4* a4 = reinterpret_cast<const float4*>(my_x) + half_off4;
    const float4* b4 = reinterpret_cast<const float4*>(peer_x) + half_off4;
    const int tid = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = (int) (gridDim.x * blockDim.x);
    for (int i = tid; i < half_n4; i += stride) {
        const float4 s = gpu_detail::add_f4(gpu_detail::ld_cs_f4(a4 + i), gpu_detail::ld_cs_f4(b4 + i));
        gpu_detail::store_shm_f4(shm_in_dst, i, s, F16_XPORT);
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const unsigned done_ctas = gpu_detail::atom_acq_rel_gpu_add_u32(local_cnt, 1u) + 1u;
        if (done_ctas == gridDim.x) {
            *local_cnt = 0u;
            if (d_seq != nullptr) *d_seq = seq;
            gpu_detail::st_rel_sys_u32(shm_in_seq_base + slot * kFlagStrideU32, seq);
            gpu_detail::st_rel_sys_u32(peer_done, seq);
            gpu_detail::wait_sys_ge(my_done, seq);
        }
    }
}

/// Phase 2 (Mode kGpuSplit — 100% Graphable Pure-GPU Split-8, ZERO CPU Thread, Grid-Barrier-Free):
/// Each GPU reads ONLY its own half (`half_n4` float4s = N/2 elements across `N_PAIRS` WB host buffers ->
/// 52 GB/s aggregate across 8x Gen3 x8!), reduces in canonical tree order `((p0+p1)+(p2+p3))`, writes BOTH
/// `my_dst` AND NV6 `peer_dst`, and the last CTA signals `peer_ag_flags`. Follow with `ar_s16_wait_flag_kernel`.
template <bool F16_XPORT, int N_PAIRS>
__global__ void __launch_bounds__(256) ar_s16_gather_split_gpu_kernel(
    const uint8_t* p0_base, const uint8_t* p1_base, const uint8_t* p2_base, const uint8_t* p3_base,
    size_t slot_stride,
    const unsigned* f0_base, const unsigned* f1_base, const unsigned* f2_base, const unsigned* f3_base,
    float* __restrict__ my_dst, float* __restrict__ peer_dst,
    int half_off4, int half_n4,
    unsigned* __restrict__ peer_ag_flags, unsigned* __restrict__ local_cnt,
    const unsigned* __restrict__ d_seq, unsigned seq_imm) {
    __shared__ unsigned s_seq;
    if (threadIdx.x == 0) s_seq = (d_seq != nullptr) ? *d_seq : seq_imm;
    __syncthreads();
    const unsigned seq = s_seq;
    const size_t slot = (size_t) (seq & (unsigned) (kRingSlots - 1));
    const size_t f_off = slot * kFlagStrideU32;
    const size_t b_off = slot * slot_stride;

    if (threadIdx.x == 0 && half_n4 > 0) {
        gpu_detail::wait_sys_ge(f0_base + f_off, seq);
        gpu_detail::wait_sys_ge(f1_base + f_off, seq);
        if constexpr (N_PAIRS == 4) {
            gpu_detail::wait_sys_ge(f2_base + f_off, seq);
            gpu_detail::wait_sys_ge(f3_base + f_off, seq);
        }
    }
    __syncthreads();

    const uint8_t* p0 = p0_base + b_off;
    const uint8_t* p1 = p1_base + b_off;
    const uint8_t* p2 = (N_PAIRS == 4) ? (p2_base + b_off) : nullptr;
    const uint8_t* p3 = (N_PAIRS == 4) ? (p3_base + b_off) : nullptr;
    float4* d_my = reinterpret_cast<float4*>(my_dst) + half_off4;
    float4* d_pr = reinterpret_cast<float4*>(peer_dst) + half_off4;
    const int tid = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = (int) (gridDim.x * blockDim.x);
    for (int i = tid; i < half_n4; i += stride) {
        float4 s0 = gpu_detail::add_f4(gpu_detail::load_shm_f4(p0, i, F16_XPORT),
                                       gpu_detail::load_shm_f4(p1, i, F16_XPORT));
        if constexpr (N_PAIRS == 4) {
            if constexpr (F16_XPORT) s0 = gpu_detail::unpack_h4_to_f4(gpu_detail::pack_f4_to_h4(s0));
            float4 s1 = gpu_detail::add_f4(gpu_detail::load_shm_f4(p2, i, F16_XPORT),
                                           gpu_detail::load_shm_f4(p3, i, F16_XPORT));
            if constexpr (F16_XPORT) s1 = gpu_detail::unpack_h4_to_f4(gpu_detail::pack_f4_to_h4(s1));
            s0 = gpu_detail::add_f4(s0, s1);
        }
        if constexpr (F16_XPORT) s0 = gpu_detail::unpack_h4_to_f4(gpu_detail::pack_f4_to_h4(s0));
        d_my[i] = s0;
        d_pr[i] = s0;
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const unsigned done_ctas = gpu_detail::atom_acq_rel_gpu_add_u32(local_cnt, 1u) + 1u;
        if (done_ctas == gridDim.x) {
            *local_cnt = 0u;
            gpu_detail::st_rel_sys_u32(peer_ag_flags + slot * 32u, seq);
        }
    }
}

/// Phase 2 (Mode kGpuFull — 100% Graphable 2-Kernel Pure-GPU Full Pull, Optional Fused HcPost):
/// Eliminates the 3rd wait kernel & NV6 AllGather hop for small B=1..6 payloads; optionally fuses `hc_post4_exact`.
template <bool F16_XPORT, int N_PAIRS, bool FUSE_POST>
__global__ void __launch_bounds__(256) ar_s16_gather_full_gpu_kernel(
    const uint8_t* p0_0, const uint8_t* p1_0, const uint8_t* p2_0, const uint8_t* p3_0,
    const uint8_t* p0_1, const uint8_t* p1_1, const uint8_t* p2_1, const uint8_t* p3_1,
    size_t slot_stride,
    const unsigned* f0_0, const unsigned* f1_0, const unsigned* f2_0, const unsigned* f3_0,
    const unsigned* f0_1, const unsigned* f1_1, const unsigned* f2_1, const unsigned* f3_1,
    float* __restrict__ dst, int n0_4, int n1_4,
    const unsigned* __restrict__ d_seq, unsigned seq_imm, strata::ds4::HcPost hp) {
    __shared__ unsigned s_seq;
    if (threadIdx.x == 0) s_seq = (d_seq != nullptr) ? *d_seq : seq_imm;
    __syncthreads();
    const unsigned seq = s_seq;
    const size_t slot = (size_t) (seq & (unsigned) (kRingSlots - 1));
    const size_t f_off = slot * kFlagStrideU32;
    const size_t b_off = slot * slot_stride;

    if (threadIdx.x == 0) {
        if (n0_4 > 0) {
            gpu_detail::wait_sys_ge(f0_0 + f_off, seq);
            gpu_detail::wait_sys_ge(f1_0 + f_off, seq);
            if constexpr (N_PAIRS == 4) {
                gpu_detail::wait_sys_ge(f2_0 + f_off, seq);
                gpu_detail::wait_sys_ge(f3_0 + f_off, seq);
            }
        }
        if (n1_4 > 0) {
            gpu_detail::wait_sys_ge(f0_1 + f_off, seq);
            gpu_detail::wait_sys_ge(f1_1 + f_off, seq);
            if constexpr (N_PAIRS == 4) {
                gpu_detail::wait_sys_ge(f2_1 + f_off, seq);
                gpu_detail::wait_sys_ge(f3_1 + f_off, seq);
            }
        }
    }
    __syncthreads();

    float4* d4 = reinterpret_cast<float4*>(dst);
    const int tot4 = n0_4 + n1_4;
    const int d4_stride = FUSE_POST ? (hp.dim >> 2) : 1;
    const bool single_tok = FUSE_POST && (tot4 <= d4_stride);
    const int tid = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = (int) (gridDim.x * blockDim.x);
    for (int i = tid; i < tot4; i += stride) {
        float4 s0;
        if (i < n0_4) {
            s0 = gpu_detail::add_f4(gpu_detail::load_shm_f4(p0_0 + b_off, i, F16_XPORT),
                                    gpu_detail::load_shm_f4(p1_0 + b_off, i, F16_XPORT));
            if constexpr (N_PAIRS == 4) {
                if constexpr (F16_XPORT) s0 = gpu_detail::unpack_h4_to_f4(gpu_detail::pack_f4_to_h4(s0));
                float4 s1 = gpu_detail::add_f4(gpu_detail::load_shm_f4(p2_0 + b_off, i, F16_XPORT),
                                               gpu_detail::load_shm_f4(p3_0 + b_off, i, F16_XPORT));
                if constexpr (F16_XPORT) s1 = gpu_detail::unpack_h4_to_f4(gpu_detail::pack_f4_to_h4(s1));
                s0 = gpu_detail::add_f4(s0, s1);
            }
        } else {
            const int j = i - n0_4;
            s0 = gpu_detail::add_f4(gpu_detail::load_shm_f4(p0_1 + b_off, j, F16_XPORT),
                                    gpu_detail::load_shm_f4(p1_1 + b_off, j, F16_XPORT));
            if constexpr (N_PAIRS == 4) {
                if constexpr (F16_XPORT) s0 = gpu_detail::unpack_h4_to_f4(gpu_detail::pack_f4_to_h4(s0));
                float4 s1 = gpu_detail::add_f4(gpu_detail::load_shm_f4(p2_1 + b_off, j, F16_XPORT),
                                               gpu_detail::load_shm_f4(p3_1 + b_off, j, F16_XPORT));
                if constexpr (F16_XPORT) s1 = gpu_detail::unpack_h4_to_f4(gpu_detail::pack_f4_to_h4(s1));
                s0 = gpu_detail::add_f4(s0, s1);
            }
        }
        if constexpr (F16_XPORT) s0 = gpu_detail::unpack_h4_to_f4(gpu_detail::pack_f4_to_h4(s0));
        if constexpr (FUSE_POST) {
            const int t = single_tok ? 0 : (i / d4_stride);
            gpu_detail::hc_post4_exact(s0, t, (i - t * d4_stride) << 2, hp);
        } else {
            d4[i] = s0;
        }
    }
}

/// Phase 2A (Mode kCpuSwitch Latency-Opt `<= 64 KB`, Optional Fused HcPost):
/// Reads BOTH reduced halves from local-NUMA CPU-switch `out_buf[sock][0..1]` in 1 kernel (2 kernels total!).
template <bool F16_XPORT, bool FUSE_POST>
__global__ void __launch_bounds__(256) ar_s16_gather_full_cpu_kernel(
    const uint8_t* __restrict__ shm_out0_base, const uint8_t* __restrict__ shm_out1_base,
    size_t slot_stride,
    const unsigned* __restrict__ out_seq0_base, const unsigned* __restrict__ out_seq1_base,
    float* __restrict__ dst, int n0_4, int n1_4, unsigned seq, strata::ds4::HcPost hp) {
    const size_t slot = (size_t) (seq & (unsigned) (kRingSlots - 1));
    const size_t f_off = slot * kFlagStrideU32;
    const size_t b_off = slot * slot_stride;
    if (threadIdx.x == 0) {
        if (n0_4 > 0) gpu_detail::wait_sys_ge(out_seq0_base + f_off, seq);
        if (n1_4 > 0) gpu_detail::wait_sys_ge(out_seq1_base + f_off, seq);
    }
    __syncthreads();

    const uint8_t* shm_out0 = shm_out0_base + b_off;
    const uint8_t* shm_out1 = shm_out1_base + b_off;
    float4* d4 = reinterpret_cast<float4*>(dst);
    const int tot4 = n0_4 + n1_4;
    const int d4_stride = FUSE_POST ? (hp.dim >> 2) : 1;
    const bool single_tok = FUSE_POST && (tot4 <= d4_stride);
    const int tid = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = (int) (gridDim.x * blockDim.x);
    for (int i = tid; i < tot4; i += stride) {
        const float4 v = (i < n0_4) ? gpu_detail::load_shm_f4(shm_out0, i, F16_XPORT)
                                    : gpu_detail::load_shm_f4(shm_out1, i - n0_4, F16_XPORT);
        if constexpr (FUSE_POST) {
            const int t = single_tok ? 0 : (i / d4_stride);
            gpu_detail::hc_post4_exact(v, t, (i - t * d4_stride) << 2, hp);
        } else {
            d4[i] = v;
        }
    }
}

/// Phase 2B (Mode kCpuSwitch Bandwidth-Opt Split-8 `> 64 KB`, WB or WC `out_buf` + Direct NV6 Push):
template <bool F16_XPORT>
__global__ void __launch_bounds__(256) ar_s16_gather_split_cpu_kernel(
    const uint8_t* __restrict__ shm_out_base, size_t slot_stride,
    const unsigned* __restrict__ out_seq_base,
    float* __restrict__ my_dst, float* __restrict__ peer_dst,
    int half_off4, int half_n4,
    unsigned* __restrict__ peer_ag_flags, unsigned* __restrict__ local_cnt, unsigned seq) {
    const size_t slot = (size_t) (seq & (unsigned) (kRingSlots - 1));
    const size_t f_off = slot * kFlagStrideU32;
    const size_t b_off = slot * slot_stride;
    if (threadIdx.x == 0 && half_n4 > 0) {
        gpu_detail::wait_sys_ge(out_seq_base + f_off, seq);
    }
    __syncthreads();

    const uint8_t* shm_out_my = shm_out_base + b_off;
    float4* d_my = reinterpret_cast<float4*>(my_dst) + half_off4;
    float4* d_pr = reinterpret_cast<float4*>(peer_dst) + half_off4;
    const int tid = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = (int) (gridDim.x * blockDim.x);
    for (int i = tid; i < half_n4; i += stride) {
        const float4 v = gpu_detail::load_shm_f4(shm_out_my, i, F16_XPORT);
        d_my[i] = v;
        d_pr[i] = v;
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const unsigned done_ctas = gpu_detail::atom_acq_rel_gpu_add_u32(local_cnt, 1u) + 1u;
        if (done_ctas == gridDim.x) {
            *local_cnt = 0u;
            gpu_detail::st_rel_sys_u32(peer_ag_flags + slot * 32u, seq);
        }
    }
}

/// Lightweight 1-warp stream barrier waiting for NV6 peer AllGather push completion (graph-safe & grid-barrier-free).
__global__ void __launch_bounds__(32) ar_s16_wait_flag_kernel(
    const unsigned* __restrict__ ag_flags_base, const unsigned* __restrict__ d_seq, unsigned seq_imm) {
    if (threadIdx.x == 0) {
        const unsigned seq = (d_seq != nullptr) ? *d_seq : seq_imm;
        const size_t slot = (size_t) (seq & (unsigned) (kRingSlots - 1));
        gpu_detail::wait_sys_ge(ag_flags_base + slot * 32u, seq);
    }
}

/// Complete host+device manager for a 4-GPU (2-pair, 0-UPI) or 8-GPU (4-pair) NV6 + Host-SHM AllReduce group.
/// Supports BOTH 100%-CUDA-Graph-Captureable Pure-GPU (`kGpuSplit` / `kGpuFull`) AND Dual-Xeon L3-DDIO (`kCpuSwitch`).
class HostShmAllReduceGroup {
public:
    HostShmAllReduceGroup() = default;
    HostShmAllReduceGroup(const HostShmAllReduceGroup&) = delete;
    HostShmAllReduceGroup& operator=(const HostShmAllReduceGroup&) = delete;
    ~HostShmAllReduceGroup() { destroy(); }

    bool init(int n_pairs, const int* dev_ids, size_t max_elems,
              ArShmMode mode = ArShmMode::kGpuSplit,
              const int* sock_cpus = nullptr,
              bool force_wc_out = false, bool force_avx512 = false) {
        destroy();
        if ((n_pairs != 2 && n_pairs != 4) || dev_ids == nullptr || max_elems == 0) return false;
        n_pairs_ = n_pairs;
        n_socks_ = (n_pairs == 4) ? 2 : 1;
        n_devs_ = n_pairs * 2;
        max_elems_ = (max_elems + 7u) & ~size_t(7);
        mode_ = mode;
        out_is_wc_ = force_wc_out;
        slot_stride_ = (((max_elems_ / 2u + 4u) * sizeof(float)) + 255u) & ~size_t(255);
        const size_t ring_bytes = (size_t) kRingSlots * slot_stride_;

        for (int i = 0; i < n_devs_; ++i) devs_[i] = dev_ids[i];

        // Enable intra-pair NV6 P2P access cleanly
        for (int p = 0; p < n_pairs_; ++p) {
            const int d0 = devs_[2 * p], d1 = devs_[2 * p + 1];
            int can01 = 0, can10 = 0;
            (void) cudaDeviceCanAccessPeer(&can01, d0, d1);
            (void) cudaDeviceCanAccessPeer(&can10, d1, d0);
            if (!can01 || !can10) { destroy(); return false; }
            cudaSetDevice(d0);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(d1, 0);
            if (e0 != cudaSuccess && e0 != cudaErrorPeerAccessAlreadyEnabled) {
                (void) cudaGetLastError();
                destroy();
                return false;
            }
            (void) cudaGetLastError();
            cudaSetDevice(d1);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(d0, 0);
            if (e1 != cudaSuccess && e1 != cudaErrorPeerAccessAlreadyEnabled) {
                (void) cudaGetLastError();
                destroy();
                return false;
            }
            (void) cudaGetLastError();
        }

        // Resolve PCIe NUMA node for each pair so WB buffers bind directly to each pair's local Xeon socket!
        int pair_numa[kMaxPairs] = {0, 0, 1, 1};
        for (int p = 0; p < n_pairs_; ++p) {
            char bus[64] = {};
            if (cudaDeviceGetPCIBusId(bus, sizeof(bus), devs_[2 * p]) == cudaSuccess) {
                const int nn = os::pci_numa_node(bus);
                pair_numa[p] = (nn >= 0) ? nn : ((n_socks_ == 2) ? (p / 2) : 0);
            } else {
                (void) cudaGetLastError();
                pair_numa[p] = (n_socks_ == 2) ? (p / 2) : 0;
            }
        }

        // Allocate tiny per-device NV6 flags + CTA counters + graph sequence counter (~4 KB/GPU)
        for (int i = 0; i < n_devs_; ++i) {
            cudaSetDevice(devs_[i]);
            if (cudaMalloc(&d_nv_flags_[i], (size_t) kRingSlots * 32 * sizeof(unsigned)) != cudaSuccess ||
                cudaMalloc(&d_ag_flags_[i], (size_t) kRingSlots * 32 * sizeof(unsigned)) != cudaSuccess ||
                cudaMalloc(&d_cnt_s_[i], sizeof(unsigned)) != cudaSuccess ||
                cudaMalloc(&d_cnt_g_[i], sizeof(unsigned)) != cudaSuccess ||
                cudaMalloc(&d_seq_[i], sizeof(unsigned)) != cudaSuccess) {
                (void) cudaGetLastError();
                destroy();
                return false;
            }
            cudaMemset(d_nv_flags_[i], 0, (size_t) kRingSlots * 32 * sizeof(unsigned));
            cudaMemset(d_ag_flags_[i], 0, (size_t) kRingSlots * 32 * sizeof(unsigned));
            cudaMemset(d_cnt_s_[i], 0, sizeof(unsigned));
            cudaMemset(d_cnt_g_[i], 0, sizeof(unsigned));
            cudaMemset(d_seq_[i], 0, sizeof(unsigned));
        }

        const size_t flag_bytes = (size_t) kRingSlots * kFlagStrideU32 * sizeof(uint32_t);
        HostShmSwitch::Layout sw{};
        sw.n_pairs = n_pairs_;
        sw.n_socks = n_socks_;
        sw.slot_stride_bytes = slot_stride_;
        sw.out_is_wc = out_is_wc_;
        sw.use_avx512 = force_avx512;
        sw.spin_us = shm_spin_us();
        if (sock_cpus != nullptr) {
            for (int s = 0; s < n_socks_; ++s) sw.sock_cpu[s] = sock_cpus[s];
        }

        for (int p = 0; p < n_pairs_; ++p) {
            for (int r = 0; r < 2; ++r) {
                if (!in_buf_[p][r].alloc_wb(ring_bytes, pair_numa[p]) ||
                    !in_seq_buf_[p][r].alloc_wb(flag_bytes, pair_numa[p])) {
                    destroy();
                    return false;
                }
                sw.in_buf[p][r] = in_buf_[p][r].h_ptr;
                sw.in_seq[p][r] = reinterpret_cast<uint32_t*>(in_seq_buf_[p][r].h_ptr);
            }
        }
        if (mode_ == ArShmMode::kCpuSwitch) {
            for (int s = 0; s < n_socks_; ++s) {
                const int s_numa = pair_numa[s * 2];
                for (int r = 0; r < 2; ++r) {
                    if (n_pairs_ == 4) {
                        if (!mid_buf_[s][r].alloc_wb(ring_bytes, s_numa)) { destroy(); return false; }
                        sw.mid_buf[s][r] = mid_buf_[s][r].h_ptr;
                    }
                    const bool ok_out = out_is_wc_ ? out_buf_[s][r].alloc_wc(ring_bytes)
                                                   : out_buf_[s][r].alloc_wb(ring_bytes, s_numa);
                    if (!ok_out || !out_seq_buf_[s][r].alloc_wb(flag_bytes, s_numa)) {
                        destroy();
                        return false;
                    }
                    sw.out_buf[s][r] = out_buf_[s][r].h_ptr;
                    sw.out_seq[s][r] = reinterpret_cast<uint32_t*>(out_seq_buf_[s][r].h_ptr);
                }
            }
            if (!sw_.start(sw)) {
                destroy();
                return false;
            }
        }
        seq_ = 0;
        ready_ = true;
        return true;
    }

    void destroy() {
        sw_.stop();
        ready_ = false;
        for (int i = 0; i < n_devs_; ++i) {
            if (devs_[i] >= 0) cudaSetDevice(devs_[i]);
            if (d_nv_flags_[i]) { cudaFree(d_nv_flags_[i]); d_nv_flags_[i] = nullptr; }
            if (d_ag_flags_[i]) { cudaFree(d_ag_flags_[i]); d_ag_flags_[i] = nullptr; }
            if (d_cnt_s_[i]) { cudaFree(d_cnt_s_[i]); d_cnt_s_[i] = nullptr; }
            if (d_cnt_g_[i]) { cudaFree(d_cnt_g_[i]); d_cnt_g_[i] = nullptr; }
            if (d_seq_[i]) { cudaFree(d_seq_[i]); d_seq_[i] = nullptr; }
        }
        for (int p = 0; p < kMaxPairs; ++p) {
            for (int r = 0; r < 2; ++r) {
                in_buf_[p][r].free();
                in_seq_buf_[p][r].free();
            }
        }
        for (int s = 0; s < kMaxSocks; ++s) {
            for (int r = 0; r < 2; ++r) {
                mid_buf_[s][r].free();
                out_buf_[s][r].free();
                out_seq_buf_[s][r].free();
            }
        }
        n_pairs_ = n_socks_ = n_devs_ = 0;
    }

    /// Sync host eager sequence counter with device graph counters (call only when switching between eager & graph).
    void sync_seq_to_device(uint32_t seq) {
        seq_ = seq;
        for (int i = 0; i < n_devs_; ++i) {
            cudaSetDevice(devs_[i]);
            (void) cudaMemcpy(d_seq_[i], &seq, sizeof(unsigned), cudaMemcpyHostToDevice);
        }
    }

    ArShmMode mode() const { return mode_; }
    int n_devs() const { return n_devs_; }

    /// Execute one collective AllReduce across all `n_devs_` devices (`src_ptrs[i]` -> `dst_ptrs[i]` on `streams[i]`).
    /// When `graph_mode == true` (supported for `kGpuSplit` and `kGpuFull`), uses device-side `*d_seq` counters so the
    /// captured CUDA Graph can be replayed infinitely with ZERO host intervention.
    template <bool F16_XPORT, bool FUSE_POST = false>
    bool allreduce_impl(float* const* src_ptrs, float* const* dst_ptrs, cudaStream_t const* streams,
                        size_t n_elems, const strata::ds4::HcPost* hps,
                        bool graph_mode = false, size_t split_thresh_bytes = 65536) {
        if (!ready_ || src_ptrs == nullptr || dst_ptrs == nullptr || streams == nullptr ||
            n_elems == 0 || (n_elems & 3u) != 0u || n_elems > max_elems_)
            return false;
        if (graph_mode && mode_ == ArShmMode::kCpuSwitch) return false;   // CPU switch requires host enqueue
        for (int i = 0; i < n_devs_; ++i) {
            if (src_ptrs[i] == nullptr || dst_ptrs[i] == nullptr) return false;
        }
        if constexpr (FUSE_POST) {
            if (hps == nullptr) return false;
            for (int i = 0; i < n_devs_; ++i) {
                const strata::ds4::HcPost& hp = hps[i];
                if (hp.res == nullptr || hp.out == nullptr || hp.post == nullptr || hp.comb == nullptr ||
                    hp.dim <= 0 || (hp.dim & 3) != 0 || (n_elems % (size_t) hp.dim) != 0u ||
                    hp.hc < 1 || hp.hc > 8)
                    return false;
            }
        }

        const uint32_t seq = graph_mode ? 0u : ++seq_;
        const int tot4 = (int) (n_elems >> 2);
        const int n0_4 = (tot4 + 1) / 2;
        const int n1_4 = tot4 - n0_4;

        if (mode_ == ArShmMode::kCpuSwitch) {
            ShmJobDesc desc{};
            desc.seq = seq;
            desc.n_elems = (uint32_t) n_elems;
            desc.n0 = (uint32_t) (n0_4 << 2);
            desc.n1 = (uint32_t) (n1_4 << 2);
            desc.fp16 = F16_XPORT ? 1u : 0u;
            sw_.enqueue(desc);
        }

        const size_t payload_bytes = n_elems * (F16_XPORT ? sizeof(uint16_t) : sizeof(float));
        const bool cpu_split = (mode_ == ArShmMode::kCpuSwitch) && !FUSE_POST &&
                               (payload_bytes > split_thresh_bytes) && (n1_4 > 0);
        const bool gpu_split = (mode_ == ArShmMode::kGpuSplit) && !FUSE_POST && (n1_4 > 0);

        for (int p = 0; p < n_pairs_; ++p) {
            const int sock = (n_socks_ == 2) ? (p / 2) : 0;
            for (int r = 0; r < 2; ++r) {
                const int di = 2 * p + r;
                const int peer_i = 2 * p + (1 - r);
                const int h_off4 = (r == 0) ? 0 : n0_4;
                const int h_n4 = (r == 0) ? n0_4 : n1_4;
                unsigned* dseq = graph_mode ? d_seq_[di] : nullptr;
                cudaSetDevice(devs_[di]);
                cudaStream_t st = streams[di];

                const unsigned grid_s = (unsigned) std::max(1, std::min(32, (h_n4 + 255) / 256));
                ar_s16_scatter_kernel<F16_XPORT><<<grid_s, 256u, 0, st>>>(
                    src_ptrs[di], src_ptrs[peer_i], h_off4, h_n4,
                    d_nv_flags_[peer_i], d_nv_flags_[di], d_cnt_s_[di],
                    in_buf_[p][r].d_ptr, slot_stride_,
                    reinterpret_cast<unsigned*>(in_seq_buf_[p][r].d_ptr),
                    dseq, seq);

                const strata::ds4::HcPost hp = FUSE_POST ? hps[di] : strata::ds4::HcPost{};

                if (mode_ == ArShmMode::kCpuSwitch) {
                    if (!cpu_split) {
                        const unsigned grid_g = (unsigned) std::max(1, std::min(32, (tot4 + 255) / 256));
                        ar_s16_gather_full_cpu_kernel<F16_XPORT, FUSE_POST><<<grid_g, 256u, 0, st>>>(
                            out_buf_[sock][0].d_ptr, out_buf_[sock][1].d_ptr, slot_stride_,
                            reinterpret_cast<const unsigned*>(out_seq_buf_[sock][0].d_ptr),
                            reinterpret_cast<const unsigned*>(out_seq_buf_[sock][1].d_ptr),
                            dst_ptrs[di], n0_4, n1_4, seq, hp);
                    } else {
                        const unsigned grid_g = (unsigned) std::max(1, std::min(32, (h_n4 + 255) / 256));
                        ar_s16_gather_split_cpu_kernel<F16_XPORT><<<grid_g, 256u, 0, st>>>(
                            out_buf_[sock][r].d_ptr, slot_stride_,
                            reinterpret_cast<const unsigned*>(out_seq_buf_[sock][r].d_ptr),
                            dst_ptrs[di], dst_ptrs[peer_i], h_off4, h_n4,
                            d_ag_flags_[peer_i], d_cnt_g_[di], seq);
                        ar_s16_wait_flag_kernel<<<1u, 32u, 0, st>>>(d_ag_flags_[di], nullptr, seq);
                    }
                } else if (gpu_split) {
                    const unsigned grid_g = (unsigned) std::max(1, std::min(32, (h_n4 + 255) / 256));
                    if (n_pairs_ == 2) {
                        ar_s16_gather_split_gpu_kernel<F16_XPORT, 2><<<grid_g, 256u, 0, st>>>(
                            in_buf_[0][r].d_ptr, in_buf_[1][r].d_ptr, nullptr, nullptr, slot_stride_,
                            reinterpret_cast<const unsigned*>(in_seq_buf_[0][r].d_ptr),
                            reinterpret_cast<const unsigned*>(in_seq_buf_[1][r].d_ptr),
                            nullptr, nullptr,
                            dst_ptrs[di], dst_ptrs[peer_i], h_off4, h_n4,
                            d_ag_flags_[peer_i], d_cnt_g_[di], dseq, seq);
                    } else {
                        ar_s16_gather_split_gpu_kernel<F16_XPORT, 4><<<grid_g, 256u, 0, st>>>(
                            in_buf_[0][r].d_ptr, in_buf_[1][r].d_ptr, in_buf_[2][r].d_ptr, in_buf_[3][r].d_ptr, slot_stride_,
                            reinterpret_cast<const unsigned*>(in_seq_buf_[0][r].d_ptr),
                            reinterpret_cast<const unsigned*>(in_seq_buf_[1][r].d_ptr),
                            reinterpret_cast<const unsigned*>(in_seq_buf_[2][r].d_ptr),
                            reinterpret_cast<const unsigned*>(in_seq_buf_[3][r].d_ptr),
                            dst_ptrs[di], dst_ptrs[peer_i], h_off4, h_n4,
                            d_ag_flags_[peer_i], d_cnt_g_[di], dseq, seq);
                    }
                    ar_s16_wait_flag_kernel<<<1u, 32u, 0, st>>>(d_ag_flags_[di], dseq, seq);
                } else {
                    const unsigned grid_g = (unsigned) std::max(1, std::min(32, (tot4 + 255) / 256));
                    if (n_pairs_ == 2) {
                        ar_s16_gather_full_gpu_kernel<F16_XPORT, 2, FUSE_POST><<<grid_g, 256u, 0, st>>>(
                            in_buf_[0][0].d_ptr, in_buf_[1][0].d_ptr, nullptr, nullptr,
                            in_buf_[0][1].d_ptr, in_buf_[1][1].d_ptr, nullptr, nullptr, slot_stride_,
                            reinterpret_cast<const unsigned*>(in_seq_buf_[0][0].d_ptr),
                            reinterpret_cast<const unsigned*>(in_seq_buf_[1][0].d_ptr), nullptr, nullptr,
                            reinterpret_cast<const unsigned*>(in_seq_buf_[0][1].d_ptr),
                            reinterpret_cast<const unsigned*>(in_seq_buf_[1][1].d_ptr), nullptr, nullptr,
                            dst_ptrs[di], n0_4, n1_4, dseq, seq, hp);
                    } else {
                        ar_s16_gather_full_gpu_kernel<F16_XPORT, 4, FUSE_POST><<<grid_g, 256u, 0, st>>>(
                            in_buf_[0][0].d_ptr, in_buf_[1][0].d_ptr, in_buf_[2][0].d_ptr, in_buf_[3][0].d_ptr,
                            in_buf_[0][1].d_ptr, in_buf_[1][1].d_ptr, in_buf_[2][1].d_ptr, in_buf_[3][1].d_ptr, slot_stride_,
                            reinterpret_cast<const unsigned*>(in_seq_buf_[0][0].d_ptr),
                            reinterpret_cast<const unsigned*>(in_seq_buf_[1][0].d_ptr),
                            reinterpret_cast<const unsigned*>(in_seq_buf_[2][0].d_ptr),
                            reinterpret_cast<const unsigned*>(in_seq_buf_[3][0].d_ptr),
                            reinterpret_cast<const unsigned*>(in_seq_buf_[0][1].d_ptr),
                            reinterpret_cast<const unsigned*>(in_seq_buf_[1][1].d_ptr),
                            reinterpret_cast<const unsigned*>(in_seq_buf_[2][1].d_ptr),
                            reinterpret_cast<const unsigned*>(in_seq_buf_[3][1].d_ptr),
                            dst_ptrs[di], n0_4, n1_4, dseq, seq, hp);
                    }
                }
            }
        }
        return true;
    }

    template <bool F16_XPORT>
    bool allreduce(float* const* src_ptrs, float* const* dst_ptrs, cudaStream_t const* streams,
                   size_t n_elems, bool graph_mode = false, size_t split_thresh_bytes = 65536) {
        return allreduce_impl<F16_XPORT, false>(src_ptrs, dst_ptrs, streams, n_elems, nullptr, graph_mode, split_thresh_bytes);
    }

    template <bool F16_XPORT>
    bool allreduce_post(float* const* src_ptrs, const strata::ds4::HcPost* hps, cudaStream_t const* streams,
                        size_t n_elems, bool graph_mode = false) {
        return allreduce_impl<F16_XPORT, true>(src_ptrs, src_ptrs, streams, n_elems, hps, graph_mode, 65536);
    }

private:
    bool ready_ = false;
    ArShmMode mode_ = ArShmMode::kGpuSplit;
    bool out_is_wc_ = false;
    int n_pairs_ = 0;
    int n_socks_ = 0;
    int n_devs_ = 0;
    int devs_[kMaxRanks] = {-1, -1, -1, -1, -1, -1, -1, -1};
    size_t max_elems_ = 0;
    size_t slot_stride_ = 0;
    uint32_t seq_ = 0;

    unsigned* d_nv_flags_[kMaxRanks] = {};
    unsigned* d_ag_flags_[kMaxRanks] = {};
    unsigned* d_cnt_s_[kMaxRanks] = {};
    unsigned* d_cnt_g_[kMaxRanks] = {};
    unsigned* d_seq_[kMaxRanks] = {};

    MappedHostBuf in_buf_[kMaxPairs][2];
    MappedHostBuf in_seq_buf_[kMaxPairs][2];
    MappedHostBuf mid_buf_[kMaxSocks][2];
    MappedHostBuf out_buf_[kMaxSocks][2];
    MappedHostBuf out_seq_buf_[kMaxSocks][2];
    HostShmSwitch sw_;
};

/// 100%-CUDA-Graph-Captureable, Grid-Barrier-Free EP Host-SHM All-to-All (`EP=4xTP=2` / `EP=8` / `PP=2x(EP=2xTP=2)`).
/// Each rank `r` holds `src_buf[n_ranks * chunk_bytes]` (row `dst` sent to rank `dst`) and receives
/// `dst_buf[n_ranks * chunk_bytes]` (row `src` received from rank `src`). Self-slice (`src == r`) stays local in VRAM!
struct A2aPeers {
    const uint8_t* buf[kMaxRanks];
    const unsigned* seq[kMaxRanks];
};

__global__ void __launch_bounds__(256) a2a_s16_put_kernel(
    const uint8_t* __restrict__ src_vram, uint8_t* __restrict__ dst_vram,
    uint8_t* __restrict__ my_shm_base, size_t slot_stride,
    unsigned* __restrict__ my_seq_base, unsigned* __restrict__ local_cnt,
    unsigned* __restrict__ d_seq, unsigned seq_imm,
    int my_rank, int n_ranks, int chunk_u4) {
    __shared__ unsigned s_seq;
    if (threadIdx.x == 0) s_seq = (d_seq != nullptr) ? (*d_seq + 1u) : seq_imm;
    __syncthreads();
    const unsigned seq = s_seq;
    const size_t slot = (size_t) (seq & (unsigned) (kRingSlots - 1));
    uint4* shm_out = reinterpret_cast<uint4*>(my_shm_base + slot * slot_stride);
    const uint4* s4 = reinterpret_cast<const uint4*>(src_vram);
    uint4* d4 = reinterpret_cast<uint4*>(dst_vram);

    const int tid = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = (int) (gridDim.x * blockDim.x);
    const bool same_buf = (src_vram == dst_vram);
    for (int dst_r = 0; dst_r < n_ranks; ++dst_r) {
        const size_t base = (size_t) dst_r * (size_t) chunk_u4;
        if (dst_r == my_rank) {
            if (!same_buf) {
                for (int e = tid; e < chunk_u4; e += stride) d4[base + e] = s4[base + e];
            }
        } else {
            for (int e = tid; e < chunk_u4; e += stride) shm_out[base + e] = s4[base + e];
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const unsigned done_ctas = gpu_detail::atom_acq_rel_gpu_add_u32(local_cnt, 1u) + 1u;
        if (done_ctas == gridDim.x) {
            *local_cnt = 0u;
            if (d_seq != nullptr) *d_seq = seq;
            gpu_detail::st_rel_sys_u32(my_seq_base + slot * kFlagStrideU32, seq);
        }
    }
}

__global__ void __launch_bounds__(256) a2a_s16_get_kernel(
    const A2aPeers* __restrict__ peers, size_t slot_stride,
    uint8_t* __restrict__ dst_vram,
    const unsigned* __restrict__ d_seq, unsigned seq_imm,
    int my_rank, int n_ranks, int chunk_u4) {
    __shared__ unsigned s_seq;
    if (threadIdx.x == 0) s_seq = (d_seq != nullptr) ? *d_seq : seq_imm;
    __syncthreads();
    const unsigned seq = s_seq;
    const size_t slot = (size_t) (seq & (unsigned) (kRingSlots - 1));
    const size_t f_off = slot * kFlagStrideU32;
    const size_t b_off = slot * slot_stride;

    if (threadIdx.x == 0) {
        for (int r = 0; r < n_ranks; ++r) {
            if (r != my_rank) gpu_detail::wait_sys_ge(peers->seq[r] + f_off, seq);
        }
    }
    __syncthreads();

    uint4* d4 = reinterpret_cast<uint4*>(dst_vram);
    const int tid = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = (int) (gridDim.x * blockDim.x);
    for (int src_r = 0; src_r < n_ranks; ++src_r) {
        if (src_r == my_rank) continue;
        const size_t dst_base = (size_t) src_r * (size_t) chunk_u4;
        const uint4* src_slice = reinterpret_cast<const uint4*>(peers->buf[src_r] + b_off) + (size_t) my_rank * (size_t) chunk_u4;
        for (int e = tid; e < chunk_u4; e += stride) {
            d4[dst_base + e] = src_slice[e];
        }
    }
}

class HostShmAllToAllGroup {
public:
    HostShmAllToAllGroup() = default;
    HostShmAllToAllGroup(const HostShmAllToAllGroup&) = delete;
    HostShmAllToAllGroup& operator=(const HostShmAllToAllGroup&) = delete;
    ~HostShmAllToAllGroup() { destroy(); }

    bool init(int n_ranks, const int* dev_ids, size_t max_chunk_bytes) {
        destroy();
        if (n_ranks < 2 || n_ranks > kMaxRanks || dev_ids == nullptr || max_chunk_bytes == 0) return false;
        n_ranks_ = n_ranks;
        max_chunk_bytes_ = (max_chunk_bytes + 15u) & ~size_t(15);
        slot_stride_ = (((size_t) n_ranks_ * max_chunk_bytes_) + 255u) & ~size_t(255);
        const size_t ring_bytes = (size_t) kRingSlots * slot_stride_;
        const size_t flag_bytes = (size_t) kRingSlots * kFlagStrideU32 * sizeof(uint32_t);

        for (int r = 0; r < n_ranks_; ++r) {
            devs_[r] = dev_ids[r];
            int numa = 0;
            char bus[64] = {};
            if (cudaDeviceGetPCIBusId(bus, sizeof(bus), devs_[r]) == cudaSuccess) {
                const int nn = os::pci_numa_node(bus);
                if (nn >= 0) numa = nn;
            } else {
                (void) cudaGetLastError();
            }
            cudaSetDevice(devs_[r]);
            if (cudaMalloc(&d_cnt_[r], sizeof(unsigned)) != cudaSuccess ||
                cudaMalloc(&d_seq_[r], sizeof(unsigned)) != cudaSuccess ||
                cudaMalloc(&d_peers_[r], sizeof(A2aPeers)) != cudaSuccess ||
                !shm_buf_[r].alloc_wb(ring_bytes, numa) ||
                !shm_seq_[r].alloc_wb(flag_bytes, numa)) {
                (void) cudaGetLastError();
                destroy();
                return false;
            }
            cudaMemset(d_cnt_[r], 0, sizeof(unsigned));
            cudaMemset(d_seq_[r], 0, sizeof(unsigned));
        }
        A2aPeers peers{};
        for (int r = 0; r < n_ranks_; ++r) {
            peers.buf[r] = shm_buf_[r].d_ptr;
            peers.seq[r] = reinterpret_cast<const unsigned*>(shm_seq_[r].d_ptr);
        }
        for (int r = 0; r < n_ranks_; ++r) {
            cudaSetDevice(devs_[r]);
            if (cudaMemcpy(d_peers_[r], &peers, sizeof(A2aPeers), cudaMemcpyHostToDevice) != cudaSuccess) {
                (void) cudaGetLastError();
                destroy();
                return false;
            }
        }
        seq_ = 0;
        ready_ = true;
        return true;
    }

    void destroy() {
        ready_ = false;
        for (int r = 0; r < n_ranks_; ++r) {
            if (devs_[r] >= 0) cudaSetDevice(devs_[r]);
            if (d_cnt_[r]) { cudaFree(d_cnt_[r]); d_cnt_[r] = nullptr; }
            if (d_seq_[r]) { cudaFree(d_seq_[r]); d_seq_[r] = nullptr; }
            if (d_peers_[r]) { cudaFree(d_peers_[r]); d_peers_[r] = nullptr; }
            shm_buf_[r].free();
            shm_seq_[r].free();
        }
        n_ranks_ = 0;
    }

    /// Execute All-to-All exchanging `chunk_bytes` (multiple of 16, <= max_chunk_bytes_) between every rank pair.
    /// When `graph_mode == true`, captures cleanly into CUDA Graphs for infinite zero-host-sync replay!
    bool all_to_all(void* const* src_ptrs, void* const* dst_ptrs, cudaStream_t const* streams,
                    size_t chunk_bytes, bool graph_mode = false) {
        if (!ready_ || src_ptrs == nullptr || dst_ptrs == nullptr || streams == nullptr ||
            chunk_bytes == 0 || (chunk_bytes & 15u) != 0u || chunk_bytes > max_chunk_bytes_)
            return false;
        for (int r = 0; r < n_ranks_; ++r) {
            if (src_ptrs[r] == nullptr || dst_ptrs[r] == nullptr) return false;
        }
        const uint32_t seq = graph_mode ? 0u : ++seq_;
        const int chunk_u4 = (int) (chunk_bytes >> 4);
        const int tot_u4 = n_ranks_ * chunk_u4;
        const unsigned grid = (unsigned) std::max(1, std::min(32, (tot_u4 + 255) / 256));

        for (int r = 0; r < n_ranks_; ++r) {
            cudaSetDevice(devs_[r]);
            unsigned* dseq = graph_mode ? d_seq_[r] : nullptr;
            a2a_s16_put_kernel<<<grid, 256u, 0, streams[r]>>>(
                static_cast<const uint8_t*>(src_ptrs[r]), static_cast<uint8_t*>(dst_ptrs[r]),
                shm_buf_[r].d_ptr, slot_stride_,
                reinterpret_cast<unsigned*>(shm_seq_[r].d_ptr), d_cnt_[r],
                dseq, seq, r, n_ranks_, chunk_u4);
            a2a_s16_get_kernel<<<grid, 256u, 0, streams[r]>>>(
                d_peers_[r], slot_stride_, static_cast<uint8_t*>(dst_ptrs[r]),
                dseq, seq, r, n_ranks_, chunk_u4);
        }
        return true;
    }

private:
    bool ready_ = false;
    int n_ranks_ = 0;
    int devs_[kMaxRanks] = {-1, -1, -1, -1, -1, -1, -1, -1};
    size_t max_chunk_bytes_ = 0;
    size_t slot_stride_ = 0;
    uint32_t seq_ = 0;
    unsigned* d_cnt_[kMaxRanks] = {};
    unsigned* d_seq_[kMaxRanks] = {};
    A2aPeers* d_peers_[kMaxRanks] = {};
    MappedHostBuf shm_buf_[kMaxRanks];
    MappedHostBuf shm_seq_[kMaxRanks];
};

#endif  // CUDA

}  // namespace strata::ds4::ar16
