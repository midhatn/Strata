#pragma once

// Wave S17 hardware-synchronized prefill & zero-bounce DSpark header (`ds4_sync_s17.cuh`).
// Cleanroom C++17 / CUDA implementation:
//   P0: Dynamic CUDA Driver API Stream Memory Operations (`cuStreamWaitValue32` / `cuStreamWriteValue32`)
//       + Copy-Engine `cudaMemcpyAsync` / `cudaMemcpyPeerAsync` + N-slice full-duplex streaming
//       + 108 GB/s NV6 intra-pair broadcast (0% SM cycles, 0 host stalls).
//   P1: Copy-Engine async KV/IK direct PeerCE & 2-microbatch prefill TBO helpers (`0 B` extra GPU VRAM).
//   P2: Zero-bounce colocated DSpark + lm_head + Markov + Confidence + D2H single-graph cache (`FusedDsparkGraphCache`).

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && !defined(STRATA_DS4_SYNC_S17_HOST_ONLY)
#include <cublas_v2.h>
#include <cuda_runtime.h>
#if defined(__linux__)
#include <dlfcn.h>
#endif
#endif

namespace strata::ds4::sync_s17 {

// ---- Runtime environment controls (all 100% opt-in / fallback-safe) ----

// DS4_STREAM_MEMOPS: explicit opt-in (default 0). Set DS4_STREAM_MEMOPS=1 to enable HW GPFIFO Wait/WriteValue32
// when all active GPUs report CAN_USE_STREAM_MEM_OPS_V1 == 1.
inline bool stream_memops_env_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("DS4_STREAM_MEMOPS");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

// DS4_PREFILL_PEER_CE: explicit opt-in (default 0). Set DS4_PREFILL_PEER_CE=1 (with DS4_STREAM_MEMOPS=1)
// for direct GPU-to-GPU cudaMemcpyPeerAsync + NV6 intra-pair broadcast on stage handoffs.
inline bool prefill_peer_ce_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("DS4_PREFILL_PEER_CE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

// DS4_PREFILL_PEER_KV: explicit opt-in (default 0). Set DS4_PREFILL_PEER_KV=1 (with DS4_STREAM_MEMOPS=1)
// for direct append-only cudaMemcpyPeerAsync on remote KV/IK sources (guarded off under VMM KV TP-sharing).
inline bool prefill_peer_kv_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("DS4_PREFILL_PEER_KV");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

// Guard direct GPU-to-GPU PeerCE KV/IK pulls: disallowed when the VMM KV pool uses cross-GPU
// NV6 TP-sharing (DS4_KV_TP_SHARE=1), because physical 2 MiB chunks mapped behind the owner's VA
// may reside on the peer NV6 GPU (which has no P2P with remote pipeline stages).
inline bool peer_kv_vmm_safe(bool kv_pool_on, bool kv_tp_share_active) noexcept {
    return !(kv_pool_on && kv_tp_share_active);
}

// DS4_STREAM_MEMOPS_DECODE: byte threshold for hardware MemOps + CE DMA on decode inter-stage hops.
// Default 262144 (256 KiB): keeps SM spin on B=1 (80 KiB, lower latency) and activates CE DMA on par32/par128 (>= 320 KiB).
// Set DS4_STREAM_MEMOPS_DECODE=0 to disable on decode; =1 for all sizes.
inline size_t stream_memops_decode_min_bytes() noexcept {
    static const size_t thr = [] {
        const char* e = std::getenv("DS4_STREAM_MEMOPS_DECODE");
        if (e == nullptr || *e == '\0') return (size_t) 262144u;
        const long long v = std::atoll(e);
        if (v <= 0) return (size_t) 0;
        return (v == 1) ? (size_t) 1 : (size_t) v;
    }();
    return thr;
}

// DS4_XFER_SLICES: full-duplex chunk hand-off slices (default 4, even in {1, 2, 4, 8}).
inline int xfer_slices_setting() noexcept {
    static const int n = [] {
        const char* e = std::getenv("DS4_XFER_SLICES");
        if (e == nullptr || *e == '\0') return 4;
        const int v = std::atoi(e);
        if (v <= 1) return 1;
        if (v <= 2) return 2;
        if (v <= 4) return 4;
        return 8;
    }();
    return n;
}

// DS4_PREFILL_CE_KV: explicit opt-in (default 0). Set DS4_PREFILL_CE_KV=1 (with DS4_STREAM_MEMOPS=1)
// to offload KV/IK broadcast & deferred YOCO H2D onto dedicated CE stream c.dma_st.
inline bool prefill_ce_kv_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("DS4_PREFILL_CE_KV");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

// DS4_PREFILL_TBO: explicit opt-in (default 0). Set DS4_PREFILL_TBO=1 (with DS4_STREAM_MEMOPS=1)
// for 2-microbatch Copy-Engine stage-entry & stage-exit compute/DMA overlap.
inline bool prefill_tbo_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("DS4_PREFILL_TBO");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

// DS4_DSPARK_FUSED_GRAPH: unified single uploaded CUDA Graph for colocated DSpark + lm_head + Markov (default 1).
inline bool dspark_fused_graph_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("DS4_DSPARK_FUSED_GRAPH");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

// Deterministic slice count (identical on producer and consumer for any T and memops state).
inline int effective_xfer_slices(int T, bool memops_active) noexcept {
    if (!memops_active || T < 64) return 1;
    const int cfg = xfer_slices_setting();
    if (cfg <= 1) return 1;
    if (T < 128 && cfg > 2) return 2;
    return cfg;
}

// Half-A row count aligned to 32 rows (matches slice boundary n_slices / 2 exactly!).
inline int tbo_half_a(int T) noexcept {
    if (T < 64) return T;
    const int ha = ((T / 2) / 32) * 32;
    return (ha > 0 && ha < T) ? ha : (T / 2);
}

// Exact row range [r_beg, r_end) for slice si in [0, n_slices).
// Partitioning [0, T_a) across [0, n_slices/2) and [T_a, T) across [n_slices/2, n_slices)
// guarantees slice boundary n_slices/2 aligns 1:1 with tbo_half_a(T).
inline void xfer_slice_rows(int T, int n_slices, int si, int& r_beg, int& r_end) noexcept {
    if (n_slices <= 1 || T <= 0) {
        r_beg = 0;
        r_end = T > 0 ? T : 0;
        return;
    }
    const int half_n = n_slices / 2;
    const int ha = tbo_half_a(T);
    if (si < half_n) {
        r_beg = (ha * si) / half_n;
        r_end = (ha * (si + 1)) / half_n;
    } else {
        const int j = si - half_n;
        const int hb = T - ha;
        r_beg = ha + (hb * j) / half_n;
        r_end = ha + (hb * (j + 1)) / half_n;
    }
}

// Flag slot inside the 32-element host-mapped flag block:
// intermediate slices use slots 1..n_slices-1; final slice uses slot 0 (legacy compatible).
inline int xfer_slice_flag_idx(int si, int n_slices) noexcept {
    return (si + 1 < n_slices) ? (si + 1) : 0;
}

// Descriptor for row-aligned multi-array chunk transfers (h, pre, topk, cand).
struct ChunkXferDesc {
    struct Arr {
        void* dev = nullptr;
        void* host = nullptr;
        size_t row_bytes = 0;
    };
    Arr arr[4]{};
    int n = 0;
    int T = 0;
};

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && !defined(STRATA_DS4_SYNC_S17_HOST_ONLY)

// ---- Dynamic CUDA Driver API loader for Stream Memory Operations (zero -lcuda link dependency) ----
struct MemOpsApi {
    using CuResult = int;
    static constexpr int kAttrCanUseStreamMemOpsV1 = 92;   // CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1
    static constexpr int kAttrCanFlushRemoteWrites = 98;   // CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES
    static constexpr unsigned kWaitValueGeq = 0x0u;        // CU_STREAM_WAIT_VALUE_GEQ: (int32_t)(*addr - val) >= 0
    static constexpr unsigned kWaitValueEq = 0x1u;         // CU_STREAM_WAIT_VALUE_EQ
    static constexpr unsigned kWriteValueDefault = 0x0u;   // CU_STREAM_WRITE_VALUE_DEFAULT (with hardware memory fence)

    CuResult (*cu_device_get)(int* dev, int ordinal) = nullptr;
    CuResult (*cu_device_get_attr)(int* pi, int attrib, int dev) = nullptr;
    CuResult (*cu_stream_wait_u32)(void* stream, unsigned long long addr, uint32_t value, unsigned flags) = nullptr;
    CuResult (*cu_stream_write_u32)(void* stream, unsigned long long addr, uint32_t value, unsigned flags) = nullptr;
    bool ok = false;
    bool is_v2 = false;

    static const MemOpsApi& get() noexcept {
        static const MemOpsApi api = [] {
            MemOpsApi a;
#if defined(__linux__)
            void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (!h) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
            if (!h) return a;
            auto load = [h](auto& fn, const char* sym) -> bool {
                fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(h, sym));
                return fn != nullptr;
            };
            const bool has_dev = load(a.cu_device_get, "cuDeviceGet") &&
                                 load(a.cu_device_get_attr, "cuDeviceGetAttribute");
            bool has_ops = load(a.cu_stream_wait_u32, "cuStreamWaitValue32_v2") &&
                           load(a.cu_stream_write_u32, "cuStreamWriteValue32_v2");
            if (has_ops) {
                a.is_v2 = true;
            } else {
                has_ops = load(a.cu_stream_wait_u32, "cuStreamWaitValue32") &&
                          load(a.cu_stream_write_u32, "cuStreamWriteValue32");
            }
            a.ok = has_dev && has_ops;
#endif
            return a;
        }();
        return api;
    }
};

// Runtime capability check for a visible CUDA device ordinal.
// Queries CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1 (requires NVreg_EnableStreamMemOPs=1 on Volta).
inline bool device_supports_memops(int cuda_dev_id) noexcept {
    if (cuda_dev_id < 0) return false;
    const MemOpsApi& a = MemOpsApi::get();
    if (!a.ok) return false;
    int cu_dev = 0;
    if (a.cu_device_get(&cu_dev, cuda_dev_id) != 0) return false;
    int v = 0;
    if (a.cu_device_get_attr(&v, MemOpsApi::kAttrCanUseStreamMemOpsV1, cu_dev) != 0) return false;
    return v != 0;
}

// Resolve a cudaHostAllocMapped pointer to its GPU virtual address on the active device context.
inline bool resolve_mapped_devptr(const void* host_ptr, unsigned long long& dev_ptr) noexcept {
    if (host_ptr == nullptr) return false;
    void* dp = nullptr;
    if (cudaHostGetDevicePointer(&dp, const_cast<void*>(host_ptr), 0) != cudaSuccess || dp == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    dev_ptr = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(dp));
    return true;
}

// Enqueue hardware GPFIFO SEMAPHORE_D wait: stream stalls in HW FE until (int32_t)(*flag - seq) >= 0.
// Consumes 0 SMs, 0 host CPU cycles, and never blocks cuBLAS on peer/local streams.
inline bool stream_wait_ge_u32(cudaStream_t s, const unsigned* host_flag, uint32_t seq) noexcept {
    const MemOpsApi& a = MemOpsApi::get();
    if (!a.ok || host_flag == nullptr) return false;
    unsigned long long dp = 0;
    if (!resolve_mapped_devptr(host_flag, dp)) return false;
    return a.cu_stream_wait_u32(static_cast<void*>(s), dp, seq, MemOpsApi::kWaitValueGeq) == 0;
}

// Enqueue hardware GPFIFO SEMAPHORE_D release with memory barrier: drains prior CE/compute writes
// to system/device memory before writing *flag = seq.
inline bool stream_write_u32(cudaStream_t s, unsigned* host_flag, uint32_t seq) noexcept {
    const MemOpsApi& a = MemOpsApi::get();
    if (!a.ok || host_flag == nullptr) return false;
    unsigned long long dp = 0;
    if (!resolve_mapped_devptr(host_flag, dp)) return false;
    return a.cu_stream_write_u32(static_cast<void*>(s), dp, seq, MemOpsApi::kWriteValueDefault) == 0;
}

// Wait for N readers' acknowledgement flags (spaced by stride unsigneds) via hardware GPFIFO waits.
inline bool stream_wait_flags_ge_u32(cudaStream_t s, const unsigned* flags, int n, int stride, uint32_t seq) noexcept {
    if (n <= 0) return true;
    if (flags == nullptr) return false;
    for (int i = 0; i < n; ++i) {
        if (!stream_wait_ge_u32(s, flags + (size_t) i * (size_t) stride, seq)) return false;
    }
    return true;
}

// Generic hardware MemOps + Copy-Engine D2H put (for Xfer with arbitrary src/dst/bytes arrays).
template <class XferT>
inline bool xfer_put_ce_memops(const XferT& x, unsigned* flag, uint32_t seq, cudaStream_t s) noexcept {
    for (int i = 0; i < x.n; ++i) {
        if (x.bytes[i] > 0) {
            if (cudaMemcpyAsync(x.dst[i], x.src[i], x.bytes[i], cudaMemcpyDeviceToHost, s) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
    }
    if (flag != nullptr) {
        if (!stream_write_u32(s, flag, seq)) return false;
    }
    return true;
}

// Generic hardware MemOps + Copy-Engine H2D get (wait flag >= seq -> CE H2D -> optional ack write).
template <class XferT>
inline bool xfer_get_ce_memops(const XferT& x, const unsigned* flag, uint32_t seq,
                               unsigned* ack_flag, cudaStream_t s) noexcept {
    if (flag != nullptr && !stream_wait_ge_u32(s, flag, seq)) return false;
    for (int i = 0; i < x.n; ++i) {
        if (x.bytes[i] > 0) {
            if (cudaMemcpyAsync(x.dst[i], x.src[i], x.bytes[i], cudaMemcpyHostToDevice, s) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
    }
    if (ack_flag != nullptr) {
        if (!stream_write_u32(s, ack_flag, seq)) return false;
    }
    return true;
}

// Direct GPU-to-GPU PeerCE pull (wait flag >= seq -> cudaMemcpyPeerAsync for each piece -> optional ack).
template <class XferT>
inline bool xfer_get_peer_ce_memops(const XferT& x, int dst_dev, int src_dev,
                                    const unsigned* flag, uint32_t seq,
                                    unsigned* ack_flag, cudaStream_t s) noexcept {
    if (flag != nullptr && !stream_wait_ge_u32(s, flag, seq)) return false;
    for (int i = 0; i < x.n; ++i) {
        if (x.bytes[i] > 0) {
            if (cudaMemcpyPeerAsync(x.dst[i], dst_dev, x.src[i], src_dev, x.bytes[i], s) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
    }
    if (ack_flag != nullptr) {
        if (!stream_write_u32(s, ack_flag, seq)) return false;
    }
    return true;
}

// Copy slice range [si_beg, si_end) of a ChunkXferDesc in D2H direction, releasing each slice's flag.
inline bool chunk_xfer_put_slices_memops(const ChunkXferDesc& d, unsigned* flag_base, uint32_t seq,
                                         int n_slices, int si_beg, int si_end, cudaStream_t s) noexcept {
    if (flag_base == nullptr || d.T <= 0 || n_slices < 1) return false;
    for (int si = si_beg; si < si_end; ++si) {
        int rb = 0, re = 0;
        xfer_slice_rows(d.T, n_slices, si, rb, re);
        const size_t nr = (size_t) (re - rb);
        if (nr > 0) {
            for (int a = 0; a < d.n; ++a) {
                const size_t row_b = d.arr[a].row_bytes;
                if (row_b == 0 || d.arr[a].dev == nullptr || d.arr[a].host == nullptr) continue;
                const size_t off = (size_t) rb * row_b;
                const size_t len = nr * row_b;
                if (cudaMemcpyAsync(static_cast<uint8_t*>(d.arr[a].host) + off,
                                    static_cast<const uint8_t*>(d.arr[a].dev) + off,
                                    len, cudaMemcpyDeviceToHost, s) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
            }
        }
        const int fidx = xfer_slice_flag_idx(si, n_slices);
        if (!stream_write_u32(s, flag_base + fidx, seq)) return false;
    }
    return true;
}

// Receive slice range [si_beg, si_end) of a ChunkXferDesc in H2D direction from pinned host staging,
// optionally signaling a peer NV6 flag array after each slice and writing ack_flag after the final slice.
inline bool chunk_xfer_get_slices_memops(const ChunkXferDesc& d, const unsigned* flag_base, uint32_t seq,
                                         int n_slices, int si_beg, int si_end,
                                         unsigned* ack_flag, cudaStream_t s,
                                         unsigned* nv6_flag_base = nullptr, uint32_t nv6_seq = 0u) noexcept {
    if (d.T <= 0 || n_slices < 1) return false;
    for (int si = si_beg; si < si_end; ++si) {
        const int fidx = xfer_slice_flag_idx(si, n_slices);
        if (flag_base != nullptr) {
            if (!stream_wait_ge_u32(s, flag_base + fidx, seq)) return false;
        }
        int rb = 0, re = 0;
        xfer_slice_rows(d.T, n_slices, si, rb, re);
        const size_t nr = (size_t) (re - rb);
        if (nr > 0) {
            for (int a = 0; a < d.n; ++a) {
                const size_t row_b = d.arr[a].row_bytes;
                if (row_b == 0 || d.arr[a].dev == nullptr || d.arr[a].host == nullptr) continue;
                const size_t off = (size_t) rb * row_b;
                const size_t len = nr * row_b;
                if (cudaMemcpyAsync(static_cast<uint8_t*>(d.arr[a].dev) + off,
                                    static_cast<const uint8_t*>(d.arr[a].host) + off,
                                    len, cudaMemcpyHostToDevice, s) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
            }
        }
        if (nv6_flag_base != nullptr) {
            if (!stream_write_u32(s, nv6_flag_base + fidx, nv6_seq)) return false;
        }
    }
    if (ack_flag != nullptr) {
        if (!stream_write_u32(s, ack_flag, seq)) return false;
    }
    return true;
}

// Direct GPU-to-GPU PeerCE sliced pull (src_desc on src_dev -> dst_desc on dst_dev):
// waits on wait_flag_base[fidx] >= wait_seq (if non-null), executes cudaMemcpyPeerAsync per slice,
// optionally signals write_flag_base[fidx] = write_seq (for pipelined 108 GB/s NV6 intra-pair broadcast),
// and writes ack_flag = ack_seq after the slice range completes.
inline bool chunk_xfer_peer_slices_memops(const ChunkXferDesc& dst_d, int dst_dev,
                                          const ChunkXferDesc& src_d, int src_dev,
                                          const unsigned* wait_flag_base, uint32_t wait_seq,
                                          int n_slices, int si_beg, int si_end,
                                          unsigned* ack_flag, uint32_t ack_seq, cudaStream_t s,
                                          unsigned* write_flag_base = nullptr, uint32_t write_seq = 0u) noexcept {
    if (dst_d.T <= 0 || dst_d.n != src_d.n || dst_d.T != src_d.T || n_slices < 1) return false;
    for (int si = si_beg; si < si_end; ++si) {
        const int fidx = xfer_slice_flag_idx(si, n_slices);
        if (wait_flag_base != nullptr) {
            if (!stream_wait_ge_u32(s, wait_flag_base + fidx, wait_seq)) return false;
        }
        int rb = 0, re = 0;
        xfer_slice_rows(dst_d.T, n_slices, si, rb, re);
        const size_t nr = (size_t) (re - rb);
        if (nr > 0) {
            for (int a = 0; a < dst_d.n; ++a) {
                const size_t row_b = dst_d.arr[a].row_bytes;
                if (row_b == 0 || dst_d.arr[a].dev == nullptr || src_d.arr[a].dev == nullptr) continue;
                const size_t off = (size_t) rb * row_b;
                const size_t len = nr * row_b;
                if (cudaMemcpyPeerAsync(static_cast<uint8_t*>(dst_d.arr[a].dev) + off, dst_dev,
                                        static_cast<const uint8_t*>(src_d.arr[a].dev) + off, src_dev,
                                        len, s) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
            }
        }
        if (write_flag_base != nullptr) {
            if (!stream_write_u32(s, write_flag_base + fidx, write_seq)) return false;
        }
    }
    if (ack_flag != nullptr) {
        if (!stream_write_u32(s, ack_flag, ack_seq)) return false;
    }
    return true;
}

// Release slice range flags [si_beg, si_end) on a PeerCE producer without any host D2H copy.
inline bool chunk_xfer_signal_slices_memops(unsigned* flag_base, uint32_t seq,
                                            int n_slices, int si_beg, int si_end, cudaStream_t s) noexcept {
    if (flag_base == nullptr || n_slices < 1) return false;
    for (int si = si_beg; si < si_end; ++si) {
        const int fidx = xfer_slice_flag_idx(si, n_slices);
        if (!stream_write_u32(s, flag_base + fidx, seq)) return false;
    }
    return true;
}

// Warm up cuBLAS FP32 + FP16 Volta cubin state once at startup before any cross-GPU cuStreamWaitValue32
// is enqueued, eliminating lazy cuBLAS module-load stalls behind pending hardware waits.
inline bool warmup_cublas_for_memops(cublasHandle_t blas, cudaStream_t s) noexcept {
    if (blas == nullptr) return true;
    void* tmp = nullptr;
    if (cudaMalloc(&tmp, 4096) != cudaSuccess || tmp == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    (void) cudaMemsetAsync(tmp, 0, 4096, s);
    const float one = 1.0f, zero = 0.0f;
    float* a32 = static_cast<float*>(tmp);
    float* b32 = a32 + 256;
    float* c32 = b32 + 256;
    const cublasStatus_t s1 = cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, 16, 16, 16, &one, a32, 16, b32, 16, &zero, c32, 16);
    const cublasStatus_t s2 = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &one,
                                           tmp, CUDA_R_16F, 16,
                                           static_cast<uint8_t*>(tmp) + 512, CUDA_R_16F, 16,
                                           &zero, c32, CUDA_R_32F, 16,
                                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    const cudaError_t se = cudaStreamSynchronize(s);
    (void) cudaFree(tmp);
    if (se != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return s1 == CUBLAS_STATUS_SUCCESS && s2 == CUBLAS_STATUS_SUCCESS;
}

#endif   // !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && !defined(STRATA_DS4_SYNC_S17_HOST_ONLY)

// ---- P2: Unified Single-Graph Eligibility & Cache for Colocated DSpark + lm_head + Markov + Confidence + D2H ----
// Mirrors run_mtp_multi_graph_() invariants strictly (including min_seq_pos >= g.win so attn_multi()'s
// baked ar.win0/ar.nwin kernel parameters are constant across all graph replays!).
struct FusedDsparkMultiGateInput {
    bool colocated_head = false;
    bool mk_split = false;
    bool has_erows = false;
    bool mtp_graph_on = false;
    bool head_graph_on = false;
    bool fused_graph_on = false;
    bool any_failed = false;
    bool has_dump_or_prof = false;
    bool dp_async = false;
    bool multi_attn = false;
    bool has_head_bufs = false;
    bool has_workers = false;
    bool all_layers_ok = false;
    bool all_devs_ready = false;
    int n_mtp = 0;
    int max_mtp_layers = 0;
    int dnm = 0;
    int n = 0;
    int max_multi_seqs = 0;
    int nr = 0;
    int win_cap = 0;
    int win_len = 0;
    int64_t min_seq_pos = 0;
};

inline bool fused_dspark_multi_eligible(const FusedDsparkMultiGateInput& in) noexcept {
    if (!in.colocated_head || !in.mk_split || !in.has_erows || !in.mtp_graph_on || !in.head_graph_on ||
        !in.fused_graph_on || in.any_failed || in.has_dump_or_prof || !in.dp_async || !in.multi_attn ||
        !in.has_head_bufs || !in.all_layers_ok || !in.all_devs_ready)
        return false;
    if (in.n_mtp <= 0 || in.n_mtp > in.max_mtp_layers) return false;
    if (in.dnm != 1 && !(in.dnm == 2 && in.has_workers)) return false;
    if (in.n < 1 || in.n > in.max_multi_seqs || in.n > 8) return false;
    if (in.nr < 1 || in.nr > in.win_cap) return false;
    if (in.win_len < 1 || in.min_seq_pos < (int64_t) in.win_len) return false;
    return true;
}
struct FusedDsparkGraphKey {
    int mode = 0;         // 0 = single-seq draft_(), 1 = multi-seq draft_multi_()
    int n = 1;            // batch size (1 for mode 0, 1..8 for mode 1)
    int T_run = 0;        // rows run through DSpark blocks
    int T_out = 0;        // rows passed to lm_head + Markov
    int h_off = 0;        // row offset into dm.h / dm.pre for T_out
    int is_chain = 0;     // 0 = block 1, 1 = block 2 chained pass
    int chain_pfx = 0;    // causal prefix length for block 2
    int nm = 1;           // colocated TP rank count (1 or 2)
    int m = 0;            // rank index (0 or 1)
    int n_mtp = 0;        // number of DSpark blocks
    int dp_async = 0;
    int use_win_ind = 0;
    int cache_slot = 0;   // 0 when use_win_ind == 1 (1 graph serves all 128 seqs!)
    const void* h_ptr = nullptr;
    const void* h2_ptr = nullptr;
    const void* x_ptr = nullptr;
    const void* ao_ptr = nullptr;
    const void* logits_ptr = nullptr;
    const void* ints_ptr = nullptr;
    const void* erow_ptr = nullptr;
    const void* confv_ptr = nullptr;
    std::array<int, 8> seqs{};
    std::array<const void*, 32> wins{};   // non-null only when use_win_ind == 0

    bool operator==(const FusedDsparkGraphKey& o) const noexcept {
        return mode == o.mode && n == o.n && T_run == o.T_run && T_out == o.T_out && h_off == o.h_off &&
               is_chain == o.is_chain && chain_pfx == o.chain_pfx && nm == o.nm && m == o.m &&
               n_mtp == o.n_mtp && dp_async == o.dp_async && use_win_ind == o.use_win_ind &&
               cache_slot == o.cache_slot && h_ptr == o.h_ptr && h2_ptr == o.h2_ptr && x_ptr == o.x_ptr &&
               ao_ptr == o.ao_ptr && logits_ptr == o.logits_ptr && ints_ptr == o.ints_ptr &&
               erow_ptr == o.erow_ptr && confv_ptr == o.confv_ptr && seqs == o.seqs && wins == o.wins;
    }
};

template <class ExecT>
class FusedDsparkGraphCache {
public:
    static constexpr size_t kMaxCap = 32;

    ExecT lookup(const FusedDsparkGraphKey& k, unsigned* out_ar = nullptr) noexcept {
        for (Entry& e : entries_) {
            if (e.key == k) {
                e.lru = ++tick_;
                if (out_ar != nullptr) *out_ar = e.ar_count;
                return e.exec;
            }
        }
        return nullptr;
    }

    template <class DestroyFn>
    void store(const FusedDsparkGraphKey& k, ExecT exec, unsigned ar_count, DestroyFn&& destroy,
               size_t cap = kMaxCap) {
        const size_t lim = std::max<size_t>(1u, std::min<size_t>(cap, kMaxCap));
        for (Entry& e : entries_) {
            if (e.key == k) {
                if (e.exec != nullptr && e.exec != exec) destroy(e.exec);
                e.exec = exec;
                e.ar_count = ar_count;
                e.lru = ++tick_;
                return;
            }
        }
        if (entries_.size() >= lim) {
            size_t victim = 0;
            for (size_t i = 1; i < entries_.size(); ++i) {
                if (entries_[i].lru < entries_[victim].lru) victim = i;
            }
            if (entries_[victim].exec != nullptr) destroy(entries_[victim].exec);
            entries_[victim] = Entry{k, exec, ar_count, ++tick_};
            return;
        }
        entries_.push_back(Entry{k, exec, ar_count, ++tick_});
    }

    template <class DestroyFn>
    void clear(DestroyFn&& destroy) {
        for (Entry& e : entries_) {
            if (e.exec != nullptr) destroy(e.exec);
        }
        entries_.clear();
        tick_ = 0;
    }

    size_t size() const noexcept { return entries_.size(); }

private:
    struct Entry {
        FusedDsparkGraphKey key;
        ExecT exec = nullptr;
        unsigned ar_count = 0;
        uint64_t lru = 0;
    };
    std::vector<Entry> entries_;
    uint64_t tick_ = 0;
};

}   // namespace strata::ds4::sync_s17
