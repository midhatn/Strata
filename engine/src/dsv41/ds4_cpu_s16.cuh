// Copyright (c) 2026 Strata contributors (MIT).
// Wave S16: Zero-VRAM sparse-packed CPU prefill D2H (40 MB -> ~0.6 MB on 7-GPU),
// deadlock-free opportunistic per-socket NUMA prefill scheduler, and opt-in CUDA spin-schedule helper.
#pragma once

#include "ds4_pool.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <vector>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if !defined(STRATA_METAL) && !defined(STRATA_USE_HIP) && defined(__CUDACC__)
#include <cuda_runtime.h>
#include "ds4_launch.h"
#endif

namespace strata::ds4 {

/// Opt-in CUDA device spin-schedule flag (DS4_CUDA_SPIN=1): calls cudaSetDeviceFlags(cudaDeviceScheduleSpin |
/// cudaDeviceMapHost) before primary context creation so cudaStreamSynchronize/cudaEventSynchronize avoid 15-50 us
/// OS futex wake jitter on L0-isolated host dispatch cores.
inline bool cuda_spin_setting() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_CUDA_SPIN");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

/// Enable zero-VRAM sparse-packed c.x D2H for DS4_PREFILL_CPU_MAX (default ON; DS4_PREFILL_CPU_SPARSE_D2H=0 rollback).
inline bool prefill_cpu_sparse_d2h_on() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_PREFILL_CPU_SPARSE_D2H");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

/// Enable zero-VRAM mapped scatter-add return for DS4_PREFILL_CPU_MAX (default ON; DS4_PREFILL_CPU_MAPPED_OUT=0 rollback).
inline bool prefill_cpu_mapped_out_on() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_PREFILL_CPU_MAPPED_OUT");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

/// Bind a host allocation [ptr, ptr+bytes) to `numa_node` via MPOL_BIND (optionally migrating already-faulted pages
/// via MPOL_MF_MOVE) so per-GPU prefill staging buffers stay 100% socket-local for Intel L3-DDIO with 0 UPI snoops.
inline bool bind_host_numa(void* ptr, size_t bytes, int numa_node, bool move_pages = true) {
#if defined(__linux__) && defined(SYS_mbind)
    if (ptr == nullptr || bytes == 0 || numa_node < 0 || numa_node >= 256) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t pg_mask = ~uintptr_t(4095);
    const uintptr_t aligned = addr & pg_mask;
    const size_t len = ((addr + bytes + 4095u) & pg_mask) - aligned;
    unsigned long mask[4] = {0, 0, 0, 0};
    mask[numa_node / 64] = 1ul << (numa_node % 64);
    const unsigned flags = move_pages ? (1u << 1) /* MPOL_MF_MOVE */ : 0u;
    return ::syscall(SYS_mbind, reinterpret_cast<void*>(aligned), len, 2 /* MPOL_BIND */, mask, 256ul, flags) == 0;
#else
    (void) ptr; (void) bytes; (void) numa_node; (void) move_pages;
    return false;
#endif
}

/// Enable opportunistic per-socket NUMA locking for DS4_PREFILL_CPU_MAX (default ON; DS4_PREFILL_CPU_SOCKET_SPLIT=0 rollback).
inline bool prefill_cpu_socket_split_on() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_PREFILL_CPU_SOCKET_SPLIT");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

/// Cold-expert count threshold at or below which a prefill CPU burst stays strictly on its local NUMA socket without
/// attempting to acquire the peer socket (DS4_PREFILL_CPU_SOCK_THRESH; default 4).
inline int prefill_cpu_sock_thresh() {
    static const int t = [] {
        const char* e = std::getenv("DS4_PREFILL_CPU_SOCK_THRESH");
        return e != nullptr ? std::max(0, std::atoi(e)) : 4;
    }();
    return t;
}

/// Scan routing picks h_ridx[T * k_picks] against cold-expert mask is_cold[ne_tot] and collect unique touched token
/// indices into out_idx[0..n_touched) in strictly ascending token order. Returns n_touched (and optionally total picks).
inline int prefill_cpu_collect_touched(const int* h_ridx, int T, int k_exp, int k_picks,
                                       const uint8_t* is_cold, int ne_tot,
                                       int* out_idx, int* out_tot_picks = nullptr) {
    int n_touched = 0;
    int tot_picks = 0;
    if (h_ridx == nullptr || is_cold == nullptr || out_idx == nullptr ||
        T <= 0 || k_exp <= 0 || k_picks <= 0 || ne_tot <= 0) {
        if (out_tot_picks != nullptr) *out_tot_picks = 0;
        return 0;
    }
    const int kk = std::min(k_exp, k_picks);
    for (int t = 0; t < T; ++t) {
        const int* ri = h_ridx + (size_t) t * (size_t) k_picks;
        bool touched = false;
        for (int p = 0; p < kk; ++p) {
            const int e = ri[p];
            if (e >= 0 && e < ne_tot && is_cold[(size_t) e] != 0) {
                ++tot_picks;
                touched = true;
            }
        }
        if (touched) out_idx[n_touched++] = t;
    }
    if (out_tot_picks != nullptr) *out_tot_picks = tot_picks;
    return n_touched;
}

/// 3-level priority mutex supporting both blocking lock(prio) and non-blocking try_lock() for deadlock-free
/// opportunistic dual-socket acquisition.
struct PrefillSocketMutex {
    std::mutex mu;
    std::condition_variable cv;
    bool locked = false;
    int waiting[3] = {0, 0, 0};

    void lock(int prio) {
        const int p = prio < 0 ? 0 : (prio > 2 ? 2 : prio);
        std::unique_lock<std::mutex> lk(mu);
        ++waiting[p];
        cv.wait(lk, [&] {
            if (locked) return false;
            for (int q = 0; q < p; ++q)
                if (waiting[q] > 0) return false;
            return true;
        });
        --waiting[p];
        locked = true;
    }

    bool try_lock() {
        std::lock_guard<std::mutex> lk(mu);
        if (locked) return false;
        if (waiting[0] > 0 || waiting[1] > 0 || waiting[2] > 0) return false;
        locked = true;
        return true;
    }

    void unlock() {
        {
            std::lock_guard<std::mutex> lk(mu);
            locked = false;
        }
        cv.notify_all();
    }
};

/// Deadlock-free opportunistic per-socket NUMA lock manager for concurrent PP-stage CPU prefill bursts.
/// Invariant:
///   - When split_on == true: each caller blocks on AT MOST ONE mutex (its local socket `sl`), and uses strictly
///     non-blocking try_lock() on the peer socket when `n_cold > small_thresh` — acyclic wait-for graph (depth <= 1).
///   - When split_on == false (rollback): locks `sock_mu[0..ns-1]` strictly in canonical ascending order.
struct PrefillNumaScheduler {
    static constexpr int kMaxSockets = 4;
    PrefillSocketMutex sock_mu[kMaxSockets];

    struct Lease {
        PrefillNumaScheduler* sched = nullptr;
        int local_sock = 0;
        int peer_sock = -1;
        int n_locked_all = 0;   // > 0 when global mode locked sock_mu[0 .. n_locked_all-1]
        bool dual = false;

        Lease() = default;
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& o) noexcept
            : sched(o.sched),
              local_sock(o.local_sock),
              peer_sock(o.peer_sock),
              n_locked_all(o.n_locked_all),
              dual(o.dual) {
            o.sched = nullptr;
            o.peer_sock = -1;
            o.n_locked_all = 0;
            o.dual = false;
        }
        Lease& operator=(Lease&& o) noexcept {
            if (this != &o) {
                release();
                sched = o.sched;
                local_sock = o.local_sock;
                peer_sock = o.peer_sock;
                n_locked_all = o.n_locked_all;
                dual = o.dual;
                o.sched = nullptr;
                o.peer_sock = -1;
                o.n_locked_all = 0;
                o.dual = false;
            }
            return *this;
        }
        ~Lease() { release(); }

        void release() {
            if (sched == nullptr) return;
            if (n_locked_all > 0) {
                for (int s = n_locked_all - 1; s >= 0; --s) sched->sock_mu[s].unlock();
            } else {
                if (dual && peer_sock >= 0) sched->sock_mu[peer_sock].unlock();
                sched->sock_mu[local_sock].unlock();
            }
            sched = nullptr;
            peer_sock = -1;
            n_locked_all = 0;
            dual = false;
        }
    };

    Lease acquire(int n_sockets, int local_sock, int prio, int n_cold, int small_thresh, bool split_on) {
        Lease l;
        const int ns = std::max(1, std::min(n_sockets, kMaxSockets));
        if (ns == 1 || !split_on) {
            for (int s = 0; s < ns; ++s) sock_mu[s].lock(prio);
            l.sched = this;
            l.local_sock = 0;
            l.peer_sock = -1;
            l.n_locked_all = ns;
            l.dual = (ns > 1);
            return l;
        }
        const int sl = (local_sock >= 0 && local_sock < ns) ? local_sock : 0;
        const int sp = (sl == 0) ? 1 : 0;
        sock_mu[sl].lock(prio);
        l.sched = this;
        l.local_sock = sl;
        l.n_locked_all = 0;
        if (ns == 2 && n_cold > small_thresh && sock_mu[sp].try_lock()) {
            l.peer_sock = sp;
            l.dual = true;
        }
        return l;
    }
};

/// Run per-partition work f[0..NH-1](0..n-1) under a PrefillNumaScheduler::Lease:
/// - If lease.dual && pools.size() >= NH: runs all NH pools concurrently (all 44 cores on Dual-Xeon).
/// - Otherwise: runs ALL NH partitions exclusively on pools[lease.local_sock] (22 local cores, ZERO contention
///   with a concurrent PP stage running on the peer NUMA socket).
template <class PoolPtrVec, class FnArray>
inline void run_prefill_lease_nodes(const PrefillNumaScheduler::Lease& lease, const PoolPtrVec& pools,
                                    int NH, int n, const FnArray& f) {
    if (n <= 0 || pools.empty() || NH <= 0) return;
    if (lease.dual && (int) pools.size() >= NH) {
        for (int X = 0; X < NH; ++X) pools[(size_t) X]->start(n, f[X]);
        pools[(size_t) std::min(lease.local_sock, (int) pools.size() - 1)]->help();
        for (int X = 0; X < NH; ++X) pools[(size_t) X]->wait();
        return;
    }
    const size_t pi = (size_t) std::max(0, std::min(lease.local_sock, (int) pools.size() - 1));
    for (int X = 0; X < NH; ++X) pools[pi]->run(n, f[X]);
}

/// Run an independent 0..n loop under a PrefillNumaScheduler::Lease: uses all pools when lease.dual,
/// else stays strictly inside pools[lease.local_sock].
template <class PoolPtrVec, class Fn>
inline void run_prefill_lease_flat(const PrefillNumaScheduler::Lease& lease, const PoolPtrVec& pools,
                                   int n, const Fn& fn) {
    if (n <= 0 || pools.empty()) return;
    if (lease.dual && pools.size() > 1) {
        run_all_pools(pools, n, fn);
        return;
    }
    const size_t pi = (size_t) std::max(0, std::min(lease.local_sock, (int) pools.size() - 1));
    pools[pi]->run(n, fn);
}

#if !defined(STRATA_METAL) && !defined(STRATA_USE_HIP) && defined(__CUDACC__)

/// Configure spin-wait device flags cleanly before primary context creation (no-op if DS4_CUDA_SPIN=0).
inline bool configure_cuda_spin_device(int dev_id) {
    if (!cuda_spin_setting()) return false;
    if (cudaSetDevice(dev_id) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const cudaError_t e = cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

inline int configure_cuda_spin_all(const int* dev_ids, int n_devs) {
    if (!cuda_spin_setting() || dev_ids == nullptr || n_devs <= 0) return 0;
    int ok = 0;
    for (int i = 0; i < n_devs; ++i) {
        if (configure_cuda_spin_device(dev_ids[i])) ++ok;
    }
    return ok;
}

/// Zero-VRAM vectorized sparse activation gather kernel: packs ONLY the `n_touched` rows of `x_src[T, dim]`
/// referenced by `idx[0..n_touched)` directly into `dst_packed[n_touched, dim]` (which can be a GPU-mapped
/// 2 MiB THP pinned host pointer for zero-VRAM posted PCIe writes straight into Xeon L3 DDIO, or device staging).
__global__ void __launch_bounds__(256) pack_touched_x_kernel(const float* __restrict__ x_src,
                                                             const int* __restrict__ idx,
                                                             float* __restrict__ dst_packed,
                                                             int n_touched, int T, int dim) {
    const int r = (int) blockIdx.x;
    if (r >= n_touched) return;
    const int tok = idx[r];
    if ((unsigned) tok >= (unsigned) T) return;
    const float* __restrict__ src = x_src + (size_t) tok * (size_t) dim;
    float* __restrict__ dst = dst_packed + (size_t) r * (size_t) dim;
    if ((dim & 3) == 0 && ((((uintptr_t) src) | ((uintptr_t) dst)) & 15u) == 0u) {
        const int d4 = dim >> 2;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
        float4* __restrict__ d4p = reinterpret_cast<float4*>(dst);
        for (int i = (int) threadIdx.x; i < d4; i += (int) blockDim.x) {
            d4p[i] = s4[i];
        }
    } else {
        for (int d = (int) threadIdx.x; d < dim; d += (int) blockDim.x) {
            dst[d] = src[d];
        }
    }
}

inline void launch_pack_touched_x(const float* x_src, const int* idx, float* dst_packed,
                                  int n_touched, int T, int dim, cudaStream_t s) {
    if (n_touched <= 0 || T <= 0 || dim <= 0) return;
    strata_ds4_launch(pack_touched_x_kernel, (unsigned) n_touched, 256u, 0, s,
                      x_src, idx, dst_packed, n_touched, T, dim);
}

/// Zero-VRAM vectorized sparse activation scatter-add kernel (exact 0-ULP mirror of pack_touched_x_kernel):
/// reads `n_touched` packed output rows directly from GPU-mapped WB THP host memory `src_packed[n_touched, dim]`
/// and accumulates `acc[idx[r], d] = __fadd_rn(acc[idx[r], d], src_packed[r, d])` in one single kernel, eliminating
/// two cudaMemcpyAsync H2D calls, c.y/c.pos VRAM staging, and c.C chunking overhead.
__global__ void __launch_bounds__(256) scatter_add_touched_out_kernel(float* __restrict__ acc,
                                                                      const float* __restrict__ src_packed,
                                                                      const int* __restrict__ idx,
                                                                      int n_touched, int T, int dim) {
    const int r = (int) blockIdx.x;
    if (r >= n_touched) return;
    const int tok = idx[r];
    if ((unsigned) tok >= (unsigned) T) return;
    float* __restrict__ dst = acc + (size_t) tok * (size_t) dim;
    const float* __restrict__ src = src_packed + (size_t) r * (size_t) dim;
    if ((dim & 3) == 0 && ((((uintptr_t) dst) | ((uintptr_t) src)) & 15u) == 0u) {
        const int d4 = dim >> 2;
        float4* __restrict__ d4p = reinterpret_cast<float4*>(dst);
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
        for (int i = (int) threadIdx.x; i < d4; i += (int) blockDim.x) {
            const float4 a = d4p[i];
            const float4 b = s4[i];
            d4p[i] = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
        }
    } else {
        for (int d = (int) threadIdx.x; d < dim; d += (int) blockDim.x) {
            dst[d] = __fadd_rn(dst[d], src[d]);
        }
    }
}

inline void launch_scatter_add_touched_out(float* acc, const float* src_packed, const int* idx,
                                           int n_touched, int T, int dim, cudaStream_t s) {
    if (n_touched <= 0 || T <= 0 || dim <= 0) return;
    strata_ds4_launch(scatter_add_touched_out_kernel, (unsigned) n_touched, 256u, 0, s,
                      acc, src_packed, idx, n_touched, T, dim);
}

#endif  // CUDA

}  // namespace strata::ds4
