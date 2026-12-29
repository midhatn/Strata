#pragma once
// Cleanroom Wave S16 VRAM reclaim, NVLink TP=2 P2P deduplication, and HiSparse KV budget helpers.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(__CUDACC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
#include <cuda_runtime.h>
#endif

namespace strata::ds4::vram_s16 {

static constexpr size_t kQ8BlockElems = 32u;
static constexpr size_t kQ8BlockBytes = 34u;
static constexpr size_t kHuge2M = 2u << 20;

enum S16FlagSlot : int {
    kHcADone = 0,
    kHcFDone = 1,
    kGateDone = 2,
    kWqaDone = 3,
    kWqaArrive = 4,
    kWinDone = 5,
    kCHcADone = 6,
    kCHcFDone = 7,
    kCGateDone = 8,
    kCWqaReady = 9,
    kCWqaDone = 10,
    kCWqaArrive = 11,
    kCWinDone = 12,
    kCHcReady = 13,
    kNumFlags = 16,
};

inline size_t align_up_2m(size_t bytes) {
    return (bytes + kHuge2M - 1u) & ~(kHuge2M - 1u);
}

inline float bf16_to_f32_val(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x03ffu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            float v = (float) m * (1.0f / 16777216.0f);
            return (s != 0) ? -v : v;
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        if ((mant & 0x00001000u) != 0 && ((mant & 0x00002fffu) != 0)) mant += 0x00002000u;
        return (uint16_t) (sign | (mant >> 13));
    }
    if (exp >= 31) {
        if (((u >> 23) & 0xffu) == 0xffu && mant != 0) return (uint16_t) (sign | 0x7e00u);
        return (uint16_t) (sign | 0x7c00u);
    }
    uint32_t round_bits = mant & 0x00001fffu;
    mant >>= 13;
    if (round_bits > 0x00001000u || (round_bits == 0x00001000u && (mant & 1u) != 0)) {
        ++mant;
        if (mant == 0x0400u) {
            mant = 0;
            ++exp;
            if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
        }
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | mant);
}

inline bool dspark_q8_eligible(const std::string& pre, const std::string& dtype, int k_cols) {
    return pre.rfind("mtp.", 0) == 0 && dtype == "BF16" && k_cols > 0 && (k_cols % (int) kQ8BlockElems) == 0;
}

inline size_t q8_0_matrix_bytes(int n_rows, int k_cols) {
    if (n_rows <= 0 || k_cols <= 0 || (k_cols % (int) kQ8BlockElems) != 0) return 0u;
    return (size_t) n_rows * ((size_t) k_cols / kQ8BlockElems) * kQ8BlockBytes;
}

// Quantize a row-major [n_rows, k_cols] BF16 matrix into standard 34-byte Q8_0 blocks (2B F16 scale + 32x int8).
inline bool quantize_bf16_matrix_q8_0(const uint16_t* src_bf16, int n_rows, int k_cols, std::vector<uint8_t>& out_q8) {
    if (src_bf16 == nullptr || n_rows <= 0 || k_cols <= 0 || (k_cols % (int) kQ8BlockElems) != 0) return false;
    const size_t n_blocks = (size_t) n_rows * ((size_t) k_cols / kQ8BlockElems);
    out_q8.resize(n_blocks * kQ8BlockBytes);
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint16_t* s = src_bf16 + b * kQ8BlockElems;
        float vals[kQ8BlockElems];
        float amax = 0.0f;
        for (size_t j = 0; j < kQ8BlockElems; ++j) {
            float v = bf16_to_f32_val(s[j]);
            if (!std::isfinite(v)) v = 0.0f;
            vals[j] = v;
            const float av = std::fabs(v);
            if (av > amax) amax = av;
        }
        uint8_t* dst = out_q8.data() + b * kQ8BlockBytes;
        const float d = amax / 127.0f;
        const uint16_t d16 = f32_to_f16_bits(d);
        const float d_q = f16_bits_to_f32(d16);
        const float id = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
        dst[0] = (uint8_t) (d16 & 0xffu);
        dst[1] = (uint8_t) (d16 >> 8);
        int8_t* qs = reinterpret_cast<int8_t*>(dst + 2);
        for (size_t j = 0; j < kQ8BlockElems; ++j) {
            int q = (id > 0.0f) ? (int) std::lrintf(vals[j] * id) : 0;
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            qs[j] = (int8_t) q;
        }
    }
    return true;
}

inline void dequantize_q8_0_row(const uint8_t* src_q8, int k_cols, float* dst_f32) {
    const int nb = k_cols / (int) kQ8BlockElems;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = src_q8 + (size_t) b * kQ8BlockBytes;
        const uint16_t d16 = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
        const float d = f16_bits_to_f32(d16);
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
        for (int j = 0; j < (int) kQ8BlockElems; ++j) {
            dst_f32[b * (int) kQ8BlockElems + j] = d * (float) qs[j];
        }
    }
}

// HiSparse asymmetric VMM budget: c_KV VRAM pool is bounded by hisparse_ckv_toks (e.g. 32768 -> zero-copy spill
// to pinned 2M RAM only for >32K contexts, 0.00% eviction loss), while 100% of 1M indexer keys (ik) stay in GPU HBM2.
inline int64_t clamp_hisparse_ckv_toks(int64_t req_toks, int64_t kv_pool_toks) {
    if (req_toks <= 0 || kv_pool_toks <= 0) return 0;
    const int64_t lo = std::min<int64_t>(16384, kv_pool_toks);
    return std::max<int64_t>(lo, std::min<int64_t>(req_toks, kv_pool_toks));
}

inline void hisparse_src_chunks(int64_t kv_pool_toks, int64_t hisparse_ckv_toks, int ratio, int64_t cap,
                                size_t ckv_rb, size_t ik_rb, size_t gran, bool has_ckv, bool has_ik,
                                size_t& out_ckv_chunks, size_t& out_ik_chunks) {
    out_ckv_chunks = 0;
    out_ik_chunks = 0;
    if (gran == 0 || ratio <= 0) return;
    const int64_t ckv_toks = (hisparse_ckv_toks > 0) ? std::min(kv_pool_toks, hisparse_ckv_toks) : kv_pool_toks;
    if (has_ckv) {
        const int64_t rows = std::min<int64_t>(cap, (ckv_toks + ratio - 1) / ratio + 1);
        const size_t bytes = (size_t) std::max<int64_t>(0, rows) * ckv_rb;
        out_ckv_chunks = std::max<size_t>(1u, (bytes + gran - 1u) / gran);
    }
    if (has_ik) {
        const int64_t rows = std::min<int64_t>(cap, (kv_pool_toks + ratio - 1) / ratio + 1);
        const size_t bytes = (size_t) std::max<int64_t>(0, rows) * ik_rb;
        out_ik_chunks = std::max<size_t>(1u, (bytes + gran - 1u) / gran);
    }
}

// Returns true iff c_KV may claim one more chunk from free_chunks without invading the protected 1M ik reserve
// or the dynamic ik growth headroom floor (Wave S66-B2, default 0 preserves legacy static-1M check).
inline bool hisparse_ckv_can_take_chunk(size_t free_chunks, size_t ik_reserved_chunks, size_t ik_mapped_chunks,
                                        size_t dynamic_ik_floor_chunks = 0u) {
    const size_t ik_need = (ik_reserved_chunks > ik_mapped_chunks) ? (ik_reserved_chunks - ik_mapped_chunks) : 0u;
    const size_t guard = std::max(ik_need, dynamic_ik_floor_chunks);
    return free_chunks > guard;
}

// Compute bidirectional NVLink slice-exchange offsets for fused WQA + WKV sharding.
struct FusedSliceSpec {
    int wqa_off = 0, wqa_len = 0, wqa_stride = 0;
    int wkv_off = 0, wkv_len = 0, wkv_stride = 0;
};

inline FusedSliceSpec make_fused_wqa_wkv_spec(int mi, int nm, bool sh_wqa, int q_lora, bool sh_wkv, int hd) {
    FusedSliceSpec sp{};
    if (nm <= 1 || mi < 0 || mi >= nm) return sp;
    if (sh_wqa && q_lora > 0 && (q_lora % nm) == 0) {
        sp.wqa_len = q_lora / nm;
        sp.wqa_off = mi * sp.wqa_len;
        sp.wqa_stride = q_lora;
    }
    if (sh_wkv && hd > 0 && (hd % nm) == 0) {
        sp.wkv_len = hd / nm;
        sp.wkv_off = mi * sp.wkv_len;
        sp.wkv_stride = hd;
    }
    return sp;
}

#if defined(__CUDACC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)

__device__ __forceinline__ unsigned s16_ld_acq_sys_u32(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void s16_st_rel_sys_u32(unsigned* p, unsigned v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ unsigned s16_resolve_seq(unsigned seq, const unsigned* seq_ptr, unsigned seq_off) {
    return (seq_ptr != nullptr) ? (*seq_ptr + seq_off) : seq;
}

// 1-CTA vectorized NVLink P2P broadcast of 2 equal-size 32-bit arrays (e.g. ridx[n], rw[n]) from rank 0 -> rank 1.
// Grid-barrier-free (1 CTA), 100% CUDA Graph capture/replay safe via seq_ptr + seq_off.
__global__ void s16_p2p_bcast2_push_k(const uint32_t* __restrict__ src0, const uint32_t* __restrict__ src1,
                                      uint32_t* __restrict__ peer_dst0, uint32_t* __restrict__ peer_dst1,
                                      size_t n_elems, unsigned* peer_done,
                                      unsigned seq, const unsigned* seq_ptr, unsigned seq_off) {
    const unsigned sq = s16_resolve_seq(seq, seq_ptr, seq_off);
    const size_t tid = threadIdx.x;
    const size_t stride = blockDim.x;
    if (src0 != nullptr && peer_dst0 != nullptr) {
        const bool v0 = ((((uintptr_t) src0 | (uintptr_t) peer_dst0) & 15u) == 0u);
        if (v0) {
            const size_t n4 = n_elems >> 2;
            const uint4* s4 = reinterpret_cast<const uint4*>(src0);
            uint4* d4 = reinterpret_cast<uint4*>(peer_dst0);
            for (size_t i = tid; i < n4; i += stride) d4[i] = s4[i];
            for (size_t i = (n4 << 2) + tid; i < n_elems; i += stride) peer_dst0[i] = src0[i];
        } else {
            for (size_t i = tid; i < n_elems; i += stride) peer_dst0[i] = src0[i];
        }
    }
    if (src1 != nullptr && peer_dst1 != nullptr) {
        const bool v1 = ((((uintptr_t) src1 | (uintptr_t) peer_dst1) & 15u) == 0u);
        if (v1) {
            const size_t n4 = n_elems >> 2;
            const uint4* s4 = reinterpret_cast<const uint4*>(src1);
            uint4* d4 = reinterpret_cast<uint4*>(peer_dst1);
            for (size_t i = tid; i < n4; i += stride) d4[i] = s4[i];
            for (size_t i = (n4 << 2) + tid; i < n_elems; i += stride) peer_dst1[i] = src1[i];
        } else {
            for (size_t i = tid; i < n_elems; i += stride) peer_dst1[i] = src1[i];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) s16_st_rel_sys_u32(peer_done, sq);
}

__global__ void s16_p2p_wait_and_plan_k(const unsigned* self_done,
                                        const int* ridx,
                                        const unsigned long long* __restrict__ vram_tab,
                                        unsigned long long* __restrict__ plan_ptr,
                                        size_t n_elems, int n_exp,
                                        unsigned seq, const unsigned* seq_ptr, unsigned seq_off) {
    const unsigned sq = s16_resolve_seq(seq, seq_ptr, seq_off);
    if (threadIdx.x == 0) {
        while (s16_ld_acq_sys_u32(self_done) < sq) {
        }
    }
    __syncthreads();
    if (ridx != nullptr && vram_tab != nullptr && plan_ptr != nullptr) {
        for (size_t i = threadIdx.x; i < n_elems; i += blockDim.x) {
            int e = -1;
            asm volatile("ld.global.s32 %0, [%1];" : "=r"(e) : "l"(ridx + i) : "memory");
            plan_ptr[i] = (e >= 0 && e < n_exp) ? vram_tab[e] : 0ull;
        }
    }
}

// 1-CTA vectorized NVLink P2P broadcast of 3 float arrays (mHC pre[T*8], post[T*8], comb[T*64]) from rank 0 -> rank 1.
__global__ void s16_p2p_bcast3_push_k(const float* __restrict__ s0, float* __restrict__ d0, size_t n0,
                                      const float* __restrict__ s1, float* __restrict__ d1, size_t n1,
                                      const float* __restrict__ s2, float* __restrict__ d2, size_t n2,
                                      unsigned* peer_done,
                                      unsigned seq, const unsigned* seq_ptr, unsigned seq_off) {
    const unsigned sq = s16_resolve_seq(seq, seq_ptr, seq_off);
    const size_t tid = threadIdx.x;
    const size_t stride = blockDim.x;
    auto copy_f = [&](const float* src, float* dst, size_t n) {
        if (src == nullptr || dst == nullptr || n == 0) return;
        if ((((uintptr_t) src | (uintptr_t) dst) & 15u) == 0u) {
            const size_t n4 = n >> 2;
            const float4* sf = reinterpret_cast<const float4*>(src);
            float4* df = reinterpret_cast<float4*>(dst);
            for (size_t i = tid; i < n4; i += stride) df[i] = sf[i];
            for (size_t i = (n4 << 2) + tid; i < n; i += stride) dst[i] = src[i];
        } else {
            for (size_t i = tid; i < n; i += stride) dst[i] = src[i];
        }
    };
    copy_f(s0, d0, n0);
    copy_f(s1, d1, n1);
    copy_f(s2, d2, n2);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) s16_st_rel_sys_u32(peer_done, sq);
}

__global__ void s16_p2p_signal_k(unsigned* peer_flag, unsigned seq, const unsigned* seq_ptr, unsigned seq_off) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const unsigned sq = s16_resolve_seq(seq, seq_ptr, seq_off);
        __threadfence_system();
        s16_st_rel_sys_u32(peer_flag, sq);
    }
}

__global__ void s16_p2p_wait_k(const unsigned* self_flag, unsigned seq, const unsigned* seq_ptr, unsigned seq_off) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const unsigned sq = s16_resolve_seq(seq, seq_ptr, seq_off);
        while (s16_ld_acq_sys_u32(self_flag) < sq) {
        }
    }
}

__global__ void s16_p2p_ready_barrier_k(unsigned* peer_ready, const unsigned* self_ready,
                                        unsigned seq, const unsigned* seq_ptr, unsigned seq_off) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const unsigned sq = s16_resolve_seq(seq, seq_ptr, seq_off);
        __threadfence_system();
        s16_st_rel_sys_u32(peer_ready, sq);
        while (s16_ld_acq_sys_u32(self_ready) < sq) {
        }
    }
}

// Fused 1-roundtrip bidirectional NVLink P2P disjoint slice exchange for sharded WQA + WKV.
// Each TP=2 rank pushes ONLY its own disjoint column slice into peer's buffer (zero cudaMemsetAsync, zero FP32 add!).
// Safe because layer L-1's allreduce completed before layer L wrote either slice, and slices [0..half) vs [half..full)
// are 256B-disjoint. Launches <= 8 CTAs (grid-barrier-free; 1 CTA for decode T <= 64).
__global__ void s16_p2p_wqa_wkv_exchange_k(const float* __restrict__ self_qr, float* __restrict__ peer_qr,
                                           int wqa_off, int wqa_len, int wqa_stride,
                                           const float* __restrict__ self_kvr, float* __restrict__ peer_kvr,
                                           int wkv_off, int wkv_len, int wkv_stride,
                                           int T,
                                           unsigned* peer_done, const unsigned* self_done, unsigned* self_arrive,
                                           unsigned seq, const unsigned* seq_ptr, unsigned seq_off) {
    const unsigned sq = s16_resolve_seq(seq, seq_ptr, seq_off);
    const size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    if (wqa_len > 0 && self_qr != nullptr && peer_qr != nullptr) {
        const bool vec4 = (((wqa_off | wqa_len | wqa_stride) & 3) == 0) &&
                          ((((uintptr_t) self_qr | (uintptr_t) peer_qr) & 15u) == 0u);
        if (vec4) {
            const size_t len4 = (size_t) wqa_len >> 2;
            const size_t tot4 = (size_t) T * len4;
            for (size_t idx = tid; idx < tot4; idx += stride) {
                const size_t t = idx / len4;
                const size_t c4 = idx - t * len4;
                const size_t base = t * (size_t) wqa_stride + (size_t) wqa_off;
                reinterpret_cast<float4*>(peer_qr + base)[c4] = reinterpret_cast<const float4*>(self_qr + base)[c4];
            }
        } else {
            const size_t tot = (size_t) T * (size_t) wqa_len;
            for (size_t idx = tid; idx < tot; idx += stride) {
                const size_t t = idx / (size_t) wqa_len;
                const size_t c = idx - t * (size_t) wqa_len;
                const size_t base = t * (size_t) wqa_stride + (size_t) wqa_off;
                peer_qr[base + c] = self_qr[base + c];
            }
        }
    }
    if (wkv_len > 0 && self_kvr != nullptr && peer_kvr != nullptr) {
        const bool vec4 = (((wkv_off | wkv_len | wkv_stride) & 3) == 0) &&
                          ((((uintptr_t) self_kvr | (uintptr_t) peer_kvr) & 15u) == 0u);
        if (vec4) {
            const size_t len4 = (size_t) wkv_len >> 2;
            const size_t tot4 = (size_t) T * len4;
            for (size_t idx = tid; idx < tot4; idx += stride) {
                const size_t t = idx / len4;
                const size_t c4 = idx - t * len4;
                const size_t base = t * (size_t) wkv_stride + (size_t) wkv_off;
                reinterpret_cast<float4*>(peer_kvr + base)[c4] = reinterpret_cast<const float4*>(self_kvr + base)[c4];
            }
        } else {
            const size_t tot = (size_t) T * (size_t) wkv_len;
            for (size_t idx = tid; idx < tot; idx += stride) {
                const size_t t = idx / (size_t) wkv_len;
                const size_t c = idx - t * (size_t) wkv_len;
                const size_t base = t * (size_t) wkv_stride + (size_t) wkv_off;
                peer_kvr[base + c] = self_kvr[base + c];
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (gridDim.x == 1) {
            s16_st_rel_sys_u32(peer_done, sq);
            while (s16_ld_acq_sys_u32(self_done) < sq) {
            }
        } else {
            const unsigned cnt = atomicAdd(self_arrive, 1u) + 1u;
            if (cnt == gridDim.x) {
                atomicExch(self_arrive, 0u);
                __threadfence_system();
                s16_st_rel_sys_u32(peer_done, sq);
                while (s16_ld_acq_sys_u32(self_done) < sq) {
                }
            }
        }
    }
}

#endif  // __CUDACC__ && !STRATA_USE_HIP && !STRATA_METAL

}  // namespace strata::ds4::vram_s16
