// Cleanroom 1-shot direct NVLink P2P Pull + hc_post kernel (sm_70+ PTX release/acquire.sys)
// and per-device piecewise FFN CUDA Graph cache for Strata dsv41.
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "ds4_kernels.cuh"
#endif

namespace strata::ds4::nvl {

// Bounded FIFO/LRU cache for piecewise per-layer FFN CUDA Graphs (keyed on layer, T, h/h2 swap state, fork mode).
struct FfnGraphKey {
    int il = -1;
    int T = 0;
    const float* h = nullptr;
    const float* h2 = nullptr;
    bool fork_sh = false;

    bool operator==(const FfnGraphKey& o) const {
        return il == o.il && T == o.T && h == o.h && h2 == o.h2 && fork_sh == o.fork_sh;
    }
};

template <typename ExecT>
class FfnGraphCache {
public:
    static constexpr size_t kMinCap = 1;
    static constexpr size_t kMaxCap = 512;

    static size_t clamp_cap(size_t cap) {
        if (cap < kMinCap) return kMinCap;
        if (cap > kMaxCap) return kMaxCap;
        return cap;
    }

    ExecT lookup(const FfnGraphKey& key, unsigned* ar_count_out = nullptr) const {
        for (const Entry& e : entries_) {
            if (e.key == key) {
                if (ar_count_out != nullptr) *ar_count_out = e.ar_count;
                return e.exec;
            }
        }
        return ExecT{};
    }

    template <typename DestroyFn>
    void store(const FfnGraphKey& key, ExecT exec, DestroyFn&& destroy_fn, unsigned ar_count, size_t max_cap) {
        const size_t cap = clamp_cap(max_cap);
        for (Entry& e : entries_) {
            if (e.key == key) {
                if (e.exec != exec && e.exec != ExecT{}) destroy_fn(e.exec);
                e.exec = exec;
                e.ar_count = ar_count;
                return;
            }
        }
        while (entries_.size() >= cap) {
            if (entries_.front().exec != ExecT{}) destroy_fn(entries_.front().exec);
            entries_.erase(entries_.begin());
        }
        entries_.push_back(Entry{key, exec, ar_count});
    }

    template <typename DestroyFn>
    void evict_for(const FfnGraphKey& key, DestroyFn&& destroy_fn, size_t max_cap) {
        const size_t cap = clamp_cap(max_cap);
        for (const Entry& e : entries_) {
            if (e.key == key) return;
        }
        while (entries_.size() >= cap) {
            if (entries_.front().exec != ExecT{}) destroy_fn(entries_.front().exec);
            entries_.erase(entries_.begin());
        }
    }

    template <typename DestroyFn>
    void clear(DestroyFn&& destroy_fn) {
        for (Entry& e : entries_) {
            if (e.exec != ExecT{}) destroy_fn(e.exec);
        }
        entries_.clear();
    }

    size_t live_count() const { return entries_.size(); }

private:
    struct Entry {
        FfnGraphKey key;
        ExecT exec{};
        unsigned ar_count = 0;
    };
    std::vector<Entry> entries_;
};

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDACC__)

namespace detail {

__device__ __forceinline__ void st_rel_sys_u32(unsigned* p, unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    __threadfence_system();
    *(volatile unsigned*) p = v;
    __threadfence_system();
#endif
}

__device__ __forceinline__ unsigned ld_acq_sys_u32(const unsigned* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    unsigned v = *(volatile const unsigned*) p;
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

__device__ __forceinline__ void st_rel_gpu_u32(unsigned* p, unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *(volatile unsigned*) p = v;
    __threadfence();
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

__device__ __forceinline__ void wait_at_least_acq(const unsigned* flag, unsigned seq) {
    while ((int) (ld_acq_sys_u32(flag) - seq) < 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(32);
#endif
    }
}

__device__ __forceinline__ float sat_f16(float x) {
    return fminf(65504.0f, fmaxf(-65504.0f, x));
}

__device__ __forceinline__ float4 round_f16_f4(const float4 v) {
    const __half2 h0 = __floats2half2_rn(sat_f16(v.x), sat_f16(v.y));
    const __half2 h1 = __floats2half2_rn(sat_f16(v.z), sat_f16(v.w));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ void hc_post4_exact(const float4 v, int t, int e0, const strata::ds4::HcPost& hp) {
    const float* rr = hp.res + (size_t) t * hp.hc * hp.dim + e0;
    float* oo = hp.out + (size_t) t * hp.hc * hp.dim + e0;
    const float* pp = hp.post + (size_t) t * 8;
    const float* cc = hp.comb + (size_t) t * 64;
    if (hp.hc == 4) {
        float4 r[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) r[j] = *(const float4*) (rr + (size_t) j * hp.dim);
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
            *(float4*) (oo + (size_t) kk * hp.dim) = a;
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

}  // namespace detail

// 1-shot direct NVLink P2P Pull + hc_post kernel (0 staging copies, 0 extra VRAM, 0 spills, 0-ULP for F16=false).
// Uses p2p_flags[slot * 32 + 0..2] ([0]=rdy, [1]=done, [2]=local_sent) and dedicated device counter local_cnt (d.xcnt).
// Deadlock-free for any gridDim.x: first CTA signals peer_rdy via atomicExch; only the last CTA signals peer_done
// and waits for my_done so peer_x is never overwritten before all CTAs finish pulling.
template <bool F16>
__global__ void __launch_bounds__(256) ar2_p2p_pull_post_kernel(
    const float* __restrict__ my_x, const float* __restrict__ peer_x, int n4,
    unsigned* __restrict__ peer_flags_base, unsigned* __restrict__ local_flags_base,
    unsigned* __restrict__ local_cnt,
    int slots, unsigned seq, const unsigned* __restrict__ seq_ptr, unsigned seq_off,
    int mi, strata::ds4::HcPost hp) {
    const unsigned eff_seq = seq_ptr != nullptr ? (*seq_ptr + seq_off) : seq;
    const int slot = (int) (eff_seq % (unsigned) slots);
    unsigned* peer_rdy   = peer_flags_base  + (size_t) slot * 32 + 0;
    unsigned* peer_done  = peer_flags_base  + (size_t) slot * 32 + 1;
    unsigned* my_rdy     = local_flags_base + (size_t) slot * 32 + 0;
    unsigned* my_done    = local_flags_base + (size_t) slot * 32 + 1;
    unsigned* local_sent = local_flags_base + (size_t) slot * 32 + 2;

    if (threadIdx.x == 0) {
        if (atomicExch(local_sent, eff_seq) != eff_seq) {
            __threadfence_system();
            detail::st_rel_sys_u32(peer_rdy, eff_seq);
        }
        detail::wait_at_least_acq(my_rdy, eff_seq);
    }
    __syncthreads();

    const float4* a4 = (const float4*) my_x;
    const float4* b4 = (const float4*) peer_x;
    const int d4 = hp.dim >> 2;
    for (int q = (int) blockIdx.x * 256 + (int) threadIdx.x; q < n4; q += (int) gridDim.x * 256) {
        float4 a = a4[q];
        float4 b = detail::ld_cs_f4(b4 + q);
        if constexpr (F16) {
            a = detail::round_f16_f4(a);
            b = detail::round_f16_f4(b);
        }
        const float4 p = mi == 0 ? a : b;
        const float4 r = mi == 0 ? b : a;
        const float4 v = make_float4(__fadd_rn(p.x, r.x), __fadd_rn(p.y, r.y), __fadd_rn(p.z, r.z), __fadd_rn(p.w, r.w));
        const int t = q / d4;
        detail::hc_post4_exact(v, t, (q - t * d4) << 2, hp);
    }

    __syncthreads();
    if (threadIdx.x == 0 && detail::atom_acq_rel_gpu_add_u32(local_cnt, 1u) == gridDim.x - 1u) {
        detail::st_rel_gpu_u32(local_cnt, 0u);
        detail::st_rel_sys_u32(peer_done, eff_seq);
        detail::wait_at_least_acq(my_done, eff_seq);
    }
}

inline bool allreduce_pull_post(const float* my_x, const float* peer_x, int n, const strata::ds4::ArGroup& a,
                                int mi, unsigned seq, unsigned* local_cnt, cudaStream_t s,
                                const strata::ds4::HcPost& hp,
                                const unsigned* seq_ptr = nullptr, unsigned seq_off = 0) {
    if (a.nm != 2 || a.p2p_mode <= 0 || a.slots < 2 || a.p2p_flags[0] == nullptr || a.p2p_flags[1] == nullptr ||
        local_cnt == nullptr)
        return false;
    if (my_x == nullptr || peer_x == nullptr || hp.res == nullptr || hp.out == nullptr ||
        hp.post == nullptr || hp.comb == nullptr)
        return false;
    if (hp.dim <= 0 || (hp.dim & 3) != 0 || hp.hc < 1 || hp.hc > 8 || n <= 0 || (n % hp.dim) != 0)
        return false;
    if ((((uintptr_t) my_x | (uintptr_t) peer_x | (uintptr_t) hp.res | (uintptr_t) hp.out) & 15u) != 0)
        return false;
    const int T = n / hp.dim;
    if (T < 1 || T > 64) return false;
    const int peer = 1 - mi;
    const int n4 = n >> 2;
    const int blocks = (n4 + 255) / 256 < 64 ? ((n4 + 255) / 256 > 0 ? (n4 + 255) / 256 : 1) : 64;
    if (a.p2p_mode == 2) {
        ar2_p2p_pull_post_kernel<true><<<blocks, 256, 0, s>>>(
            my_x, peer_x, n4, a.p2p_flags[peer], a.p2p_flags[mi], local_cnt, a.slots, seq, seq_ptr, seq_off, mi, hp);
    } else {
        ar2_p2p_pull_post_kernel<false><<<blocks, 256, 0, s>>>(
            my_x, peer_x, n4, a.p2p_flags[peer], a.p2p_flags[mi], local_cnt, a.slots, seq, seq_ptr, seq_off, mi, hp);
    }
    return true;
}

#endif  // !STRATA_USE_HIP && !STRATA_METAL && __CUDACC__

}  // namespace strata::ds4::nvl
