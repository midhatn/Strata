// Cleanroom 1-shot direct NVLink P2P Pull + hc_post kernel (sm_70+ PTX release/acquire.sys)
// and per-device piecewise FFN CUDA Graph cache for Strata dsv41.
#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>
#include "ds4_s69_gv100.hpp"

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


// Wave S22-B: opt-in zero-staging prefill NVLink P2P pull + fused hc_post and column-shard pull.
// Default OFF (0) until silicon A/B; eliminates 2-slot G.arb.p2p_data staging (80 MiB/GPU at chunk=2048, D=5120).
inline bool parse_prefill_ar_pull(const char* env) {
    return env != nullptr && env[0] != '\0' && std::atoi(env) != 0;
}

inline bool prefill_ar_pull_enabled() {
    static const bool on = parse_prefill_ar_pull(std::getenv("DS4_PREFILL_AR_PULL"));
    return on;
}

struct PrefillArVramPlan {
    bool alloc_arb_p2p_data = false;
    bool borrow_arb_p2p_data = false;
    size_t staging_bytes_per_gpu = 0;
    size_t saved_bytes_per_gpu = 0;
};

inline size_t align256_bytes(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

inline PrefillArVramPlan plan_prefill_ar_vram(int nm, bool p2p_ok, int p2p_mode, bool borrow_all,
                                              bool prefill_ar_pull, int chunk_rows, int dim, int slots) {
    PrefillArVramPlan p{};
    if (nm != 2 || !p2p_ok || p2p_mode <= 0 || chunk_rows <= 0 || dim <= 0 || slots <= 0) return p;
    const size_t full_bytes = align256_bytes((size_t) slots * (size_t) chunk_rows * (size_t) dim * sizeof(float));
    if (prefill_ar_pull) {
        p.alloc_arb_p2p_data = false;
        p.borrow_arb_p2p_data = false;
        p.staging_bytes_per_gpu = 0;
        p.saved_bytes_per_gpu = full_bytes;
        return p;
    }
    p.alloc_arb_p2p_data = !borrow_all;
    p.borrow_arb_p2p_data = true;
    p.staging_bytes_per_gpu = full_bytes;
    p.saved_bytes_per_gpu = 0;
    return p;
}

inline int pull_post_blocks(int n4, int max_blocks) {
    if (n4 <= 0 || max_blocks <= 0) return 1;
    const int need = (n4 + 255) / 256;
    if (need < 1) return 1;
    return need < max_blocks ? need : max_blocks;
}

inline int shard_pull_blocks(size_t tot4, int max_blocks) {
    if (tot4 == 0u || max_blocks <= 0) return 1;
    const size_t need = (tot4 + 255u) / 256u;
    if (need < 1u) return 1;
    return need < (size_t) max_blocks ? (int) need : max_blocks;
}

inline bool can_use_pull_post(int nm, int p2p_mode, int slots, bool has_flags, bool has_cnt, bool has_ptrs,
                              int n, int dim, int hc, bool aligned16, int max_t) {
    if (nm != 2 || p2p_mode <= 0 || slots < 2 || !has_flags || !has_cnt || !has_ptrs) return false;
    if (dim <= 0 || (dim & 3) != 0 || hc < 1 || hc > 8 || n <= 0 || (n % dim) != 0) return false;
    if (!aligned16) return false;
    const int T = n / dim;
    if (T < 1) return false;
    if (max_t > 0 && T > max_t) return false;
    return true;
}

inline bool can_use_shard_exchange(int nm, int p2p_mode, int slots, bool has_flags, bool has_cnt, bool has_ptrs,
                                   int rows, int total_cols, int own_off, int peer_off, int half_cols,
                                   bool aligned16) {
    if (nm != 2 || p2p_mode <= 0 || slots < 2 || !has_flags || !has_cnt || !has_ptrs) return false;
    if (rows <= 0 || total_cols <= 0 || half_cols <= 0 || half_cols * 2 != total_cols) return false;
    if (own_off < 0 || peer_off < 0 || own_off == peer_off) return false;
    if (own_off + half_cols > total_cols || peer_off + half_cols > total_cols) return false;
    const bool disjoint = (own_off + half_cols <= peer_off) || (peer_off + half_cols <= own_off);
    if (!disjoint) return false;
    if (((total_cols | own_off | peer_off | half_cols) & 3) != 0) return false;
    if (!aligned16) return false;
    return true;
}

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

__device__ __forceinline__ void st_cs_f4(float4* p, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    *p = v;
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

__device__ __forceinline__ void hc_post4_exact(const float4 v, int t, int e0, const strata::ds4::HcPost& hp,
                                               bool stream_out = false) {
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
            float4* dst = (float4*) (oo + (size_t) kk * hp.dim);
            if (stream_out) st_cs_f4(dst, a);
            else *dst = a;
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
    const bool stream_out = (n4 >= (d4 << 7));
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
        detail::hc_post4_exact(v, t, (q - t * d4) << 2, hp, stream_out);
    }

    __syncthreads();
    if (threadIdx.x == 0 && detail::atom_acq_rel_gpu_add_u32(local_cnt, 1u) == gridDim.x - 1u) {
        detail::st_rel_gpu_u32(local_cnt, 0u);
        detail::st_rel_sys_u32(peer_done, eff_seq);
        detail::wait_at_least_acq(my_done, eff_seq);
    }
}

// Wave S22-B: 1-pass direct NVLink P2P pull for disjoint TP=2 column-sharded buffers (c.eg_kv, ix_iq, c.qr, c.kvr).
// Each rank reads ONLY peer's disjoint [peer_off, peer_off + half_cols) into its own [peer_off, peer_off + half_cols),
// leaving its own [own_off, own_off + half_cols) immutable until peer signals done (strict RAW + WAR safety, 0 staging).
__global__ void __launch_bounds__(256) ar2_p2p_shard_pull_kernel(
    float* __restrict__ my_buf, const float* __restrict__ peer_buf,
    int rows, int total_cols4, int peer_off4, int half_cols4,
    unsigned* __restrict__ peer_flags_base, unsigned* __restrict__ local_flags_base,
    unsigned* __restrict__ local_cnt,
    int slots, unsigned seq) {
    const int slot = (int) (seq % (unsigned) slots);
    unsigned* peer_rdy   = peer_flags_base  + (size_t) slot * 32 + 0;
    unsigned* peer_done  = peer_flags_base  + (size_t) slot * 32 + 1;
    unsigned* my_rdy     = local_flags_base + (size_t) slot * 32 + 0;
    unsigned* my_done    = local_flags_base + (size_t) slot * 32 + 1;
    unsigned* local_sent = local_flags_base + (size_t) slot * 32 + 2;

    if (threadIdx.x == 0) {
        if (atomicExch(local_sent, seq) != seq) {
            __threadfence_system();
            detail::st_rel_sys_u32(peer_rdy, seq);
        }
        detail::wait_at_least_acq(my_rdy, seq);
    }
    __syncthreads();

    const size_t tot4 = (size_t) rows * (size_t) half_cols4;
    const size_t tid = (size_t) blockIdx.x * 256u + (size_t) threadIdx.x;
    const size_t stride = (size_t) gridDim.x * 256u;
    float4* dst4 = reinterpret_cast<float4*>(my_buf);
    const float4* src4 = reinterpret_cast<const float4*>(peer_buf);
    for (size_t idx = tid; idx < tot4; idx += stride) {
        const size_t r = idx / (size_t) half_cols4;
        const size_t c4 = idx - r * (size_t) half_cols4;
        const size_t pos4 = r * (size_t) total_cols4 + (size_t) peer_off4 + c4;
        dst4[pos4] = detail::ld_cs_f4(src4 + pos4);
    }

    __syncthreads();
    if (threadIdx.x == 0 && detail::atom_acq_rel_gpu_add_u32(local_cnt, 1u) == gridDim.x - 1u) {
        detail::st_rel_gpu_u32(local_cnt, 0u);
        detail::st_rel_sys_u32(peer_done, seq);
        detail::wait_at_least_acq(my_done, seq);
    }
}

inline bool allreduce_pull_post(const float* my_x, const float* peer_x, int n, const strata::ds4::ArGroup& a,
                                int mi, unsigned seq, unsigned* local_cnt, cudaStream_t s,
                                const strata::ds4::HcPost& hp,
                                const unsigned* seq_ptr = nullptr, unsigned seq_off = 0,
                                int max_t = 64, int max_blocks = 0) {
    const bool has_flags = (a.p2p_flags[0] != nullptr && a.p2p_flags[1] != nullptr);
    const bool has_ptrs = (my_x != nullptr && peer_x != nullptr && hp.res != nullptr && hp.out != nullptr &&
                           hp.post != nullptr && hp.comb != nullptr);
    const bool aligned16 = ((((uintptr_t) my_x | (uintptr_t) peer_x | (uintptr_t) hp.res | (uintptr_t) hp.out) & 15u) == 0u);
    if (!can_use_pull_post(a.nm, a.p2p_mode, a.slots, has_flags, local_cnt != nullptr, has_ptrs,
                           n, hp.dim, hp.hc, aligned16, max_t))
        return false;
    const int peer = 1 - mi;
    const int n4 = n >> 2;
    const int eff_max_blocks = strata::ds4::s69::effective_ar2_pull_max_blocks(
        max_blocks, strata::ds4::s69::ar2_pull_post_max_blocks());
    const int blocks = pull_post_blocks(n4, eff_max_blocks);
    if (a.p2p_mode == 2) {
        ar2_p2p_pull_post_kernel<true><<<blocks, 256, 0, s>>>(
            my_x, peer_x, n4, a.p2p_flags[peer], a.p2p_flags[mi], local_cnt, a.slots, seq, seq_ptr, seq_off, mi, hp);
    } else {
        ar2_p2p_pull_post_kernel<false><<<blocks, 256, 0, s>>>(
            my_x, peer_x, n4, a.p2p_flags[peer], a.p2p_flags[mi], local_cnt, a.slots, seq, seq_ptr, seq_off, mi, hp);
    }
    return true;
}

inline bool allreduce_pull_post_prefill(const float* my_x, const float* peer_x, size_t n_elems,
                                        const strata::ds4::ArGroup& a, int mi, unsigned seq, unsigned* local_cnt,
                                        cudaStream_t s, const strata::ds4::HcPost& hp) {
    if (n_elems == 0u || n_elems > (size_t) INT_MAX) return false;
    return allreduce_pull_post(my_x, peer_x, (int) n_elems, a, mi, seq, local_cnt, s, hp, nullptr, 0u, 0, 160);
}

inline bool allreduce_shard_pull(float* my_buf, const float* peer_buf, int rows, int total_cols,
                                 int own_off, int peer_off, int half_cols,
                                 const strata::ds4::ArGroup& a, int mi, unsigned seq, unsigned* local_cnt,
                                 cudaStream_t s) {
    const bool has_flags = (a.p2p_flags[0] != nullptr && a.p2p_flags[1] != nullptr);
    const bool has_ptrs = (my_buf != nullptr && peer_buf != nullptr);
    const bool aligned16 = ((((uintptr_t) my_buf | (uintptr_t) peer_buf) & 15u) == 0u);
    if (!can_use_shard_exchange(a.nm, a.p2p_mode, a.slots, has_flags, local_cnt != nullptr, has_ptrs,
                                rows, total_cols, own_off, peer_off, half_cols, aligned16))
        return false;
    const int peer = 1 - mi;
    const int total_cols4 = total_cols >> 2;
    const int peer_off4 = peer_off >> 2;
    const int half_cols4 = half_cols >> 2;
    const size_t tot4 = (size_t) rows * (size_t) half_cols4;
    const int blocks = shard_pull_blocks(tot4, 160);
    ar2_p2p_shard_pull_kernel<<<blocks, 256, 0, s>>>(
        my_buf, peer_buf, rows, total_cols4, peer_off4, half_cols4,
        a.p2p_flags[peer], a.p2p_flags[mi], local_cnt, a.slots, seq);
    return true;
}

inline int apply_uniform_carveout(int mode) {
    if (!strata::ds4::s69::carveout_applies_glue(mode)) return 0;
    int n = 0;
    n += strata::ds4::s69::set_max_shared_carveout(ar2_p2p_pull_post_kernel<false>);
    n += strata::ds4::s69::set_max_shared_carveout(ar2_p2p_pull_post_kernel<true>);
    n += strata::ds4::s69::set_max_shared_carveout(ar2_p2p_shard_pull_kernel);
    return n;
}

#endif  // !STRATA_USE_HIP && !STRATA_METAL && __CUDACC__

}  // namespace strata::ds4::nvl
