// SPDX-License-Identifier: MIT
// Wave S69-H2: Cleanroom Batched & 2-Stage Split-V Sampled Decode CUDA Kernels.
//
// Saturates all Volta GV100 SMs (grid=(S_v, n_rows, 1) with S_v * n_rows >= sm_count)
// across heterogeneous batches mixing greedy (raw-FP32 SGLang#61033 guard), sampled
// (top_k/top_p/min_p/temperature + Philox), and speculative-verify rows (point-mass or
// general SpecList maximal coupling) with +0 B permanent GPU VRAM (reuses idle scratch).
#pragma once

#include "ds4_launch.h"
#include "ds4_s69_splitv_sample.hpp"
#include "strata/dsv41/sampler.hpp"

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDACC__)

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::ds4::s69 {
namespace detail {

__device__ __forceinline__ uint32_t philox4x32_round_s69(uint32_t& c0, uint32_t& c1,
                                                         uint32_t& c2, uint32_t& c3,
                                                         uint32_t k0, uint32_t k1) {
    const uint32_t hi0 = __umulhi(0x9E3779B9u, c0);
    const uint32_t hi1 = __umulhi(0xBB67AE85u, c2);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t lo1 = 0xBB67AE85u * c2;
    const uint32_t n0 = hi1 ^ c1 ^ k0;
    const uint32_t n1 = lo1;
    const uint32_t n2 = hi0 ^ c3 ^ k1;
    const uint32_t n3 = lo0;
    c0 = n0;
    c1 = n1;
    c2 = n2;
    c3 = n3;
    return 0u;
}

__device__ __forceinline__ float philox_uniform_s69(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t)counter;
    uint32_t c1 = (uint32_t)(counter >> 32);
    uint32_t c2 = (uint32_t)seed;
    uint32_t c3 = (uint32_t)(seed >> 32);
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        philox4x32_round_s69(c0, c1, c2, c3, (uint32_t)i, 0u);
    }
    return (float)(c0 >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ uint32_t ordered_float_s69(float x) {
    uint32_t b = __float_as_uint(x);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0u;
    if (b == 0x80000000u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ void slice_bounds_s69(int sv, int n_slices, int n_vocab,
                                                 int& v_beg, int& v_end) {
    if (n_slices <= 1) {
        v_beg = 0;
        v_end = n_vocab;
        return;
    }
    const int vec4_n = n_vocab / 4;
    if (vec4_n >= n_slices) {
        v_beg = (int)(((int64_t)sv * (int64_t)vec4_n) / (int64_t)n_slices) * 4;
        v_end = (sv + 1 == n_slices)
                    ? n_vocab
                    : (int)(((int64_t)(sv + 1) * (int64_t)vec4_n) / (int64_t)n_slices) * 4;
    } else {
        v_beg = (int)(((int64_t)sv * (int64_t)n_vocab) / (int64_t)n_slices);
        v_end = (int)(((int64_t)(sv + 1) * (int64_t)n_vocab) / (int64_t)n_slices);
    }
}

// 256-thread inclusive scan in shared memory (scan[0..255]).
__device__ __forceinline__ void block_inclusive_scan_256(uint32_t* scan, int tid) {
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const uint32_t add = (tid >= off) ? scan[tid - off] : 0u;
        __syncthreads();
        scan[tid] += add;
        __syncthreads();
    }
}

}   // namespace detail

// Stage 1: grid = (n_slices, n_rows, 1), block = 256 (4 CTAs/SM -> <= 64 regs/thread, 0 spills).
// Each CTA processes one disjoint vocab slice [v_beg, v_end) for one row:
//   - Greedy (mode == 0 || !(temp > 0)): raw-FP32 argmax (lowest-ID tie-break, -Inf/NaN exact).
//   - Sampled/Verify: exact top-m (m = min(k, slice_len)) sorted descending by (ordered(x), ~id).
__global__ void __launch_bounds__(256, 4) splitv_stage1_kernel(
    const float* __restrict__ logits, int n_vocab,
    const SplitVRowDesc* __restrict__ rows, int n_rows, int n_slices,
    SplitVCand* __restrict__ cand_out, uint32_t* __restrict__ cand_cnt) {
    const int sv = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (sv >= n_slices || r >= n_rows) return;

    const SplitVRowDesc row = rows[r];
    if (row.logit_row < 0) return;

    int v_beg = 0, v_end = 0;
    detail::slice_bounds_s69(sv, n_slices, n_vocab, v_beg, v_end);
    const int slen = v_end - v_beg;
    const size_t slot = (size_t)r * (size_t)n_slices + (size_t)sv;
    SplitVCand* dst = cand_out + slot * (size_t)kSplitVKMax;

    if (slen <= 0) {
        if (tid == 0) cand_cnt[slot] = 0u;
        return;
    }

    const float* l = logits + (size_t)row.logit_row * (size_t)n_vocab;
    const bool vec4_ok = (((uintptr_t)(l + v_beg) & 15u) == 0u);
    const int v_vec_end = vec4_ok ? (v_beg + (slen & ~3)) : v_beg;

    // 8 KiB shared pool (fits 4 CTAs/SM inside default 48 KiB SMEM on Volta).
    __shared__ __align__(8) uint32_t pool[2048];
    __shared__ int sh_bin;
    __shared__ uint32_t sh_tie_base, sh_ncoarse, sh_prefix, sh_remaining, sh_ncand;

    // Mandatory SGLang#61033 guard: greedy rows run raw-FP32 exact argmax (no softmax/ordered_float).
    if (row.mode == kSplitVModeGreedy || !(row.temperature > 0.0f)) {
        float bv = __int_as_float(0xff800000);   // -Inf
        int best = n_vocab;
        for (int v = v_beg + tid * 4; v < v_vec_end; v += 256 * 4) {
            const float4 fv = *reinterpret_cast<const float4*>(l + v);
            if (fv.x > bv) { bv = fv.x; best = v; }
            if (fv.y > bv) { bv = fv.y; best = v + 1; }
            if (fv.z > bv) { bv = fv.z; best = v + 2; }
            if (fv.w > bv) { bv = fv.w; best = v + 3; }
        }
        for (int v = v_vec_end + tid; v < v_end; v += 256) {
            const float s = l[v];
            if (s > bv) { bv = s; best = v; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_down_sync(0xFFFFFFFFu, best, off);
            if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
        }
        float* sv_buf = reinterpret_cast<float*>(pool);
        int* si_buf = reinterpret_cast<int*>(pool + 8);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        if (lane == 0) {
            sv_buf[warp] = bv;
            si_buf[warp] = best;
        }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? sv_buf[lane] : __int_as_float(0xff800000);
            int wi = (lane < 8) ? si_buf[lane] : n_vocab;
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                const int oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                dst[0] = {__float_as_uint(wv), wi};
                cand_cnt[slot] = 1u;
            }
        }
        return;
    }

    int k = (row.top_k > 0 && row.top_k < kSplitVKMax) ? row.top_k : kSplitVKMax;
    if (k > n_vocab) k = n_vocab;
    const int m = (slen < k) ? slen : k;

    uint32_t* ccand_u = pool;
    int32_t* ccand_i = reinterpret_cast<int32_t*>(pool) + kSplitVCoarseCap;

    // Single-pass shortcut when slice fits directly in shared candidate buffer (slen <= 1024).
    if (slen <= kSplitVCoarseCap) {
        for (int i = tid; i < slen; i += 256) {
            const int v = v_beg + i;
            ccand_u[i] = detail::ordered_float_s69(l[v]);
            ccand_i[i] = v;
        }
        __syncthreads();
        for (int i = tid; i < slen; i += 256) {
            const uint32_t ui = ccand_u[i];
            const int32_t ii = ccand_i[i];
            int rank = 0;
            for (int j = 0; j < slen && rank < m; ++j) {
                const uint32_t uj = ccand_u[j];
                rank += (uj > ui || (uj == ui && ccand_i[j] < ii)) ? 1 : 0;
            }
            if (rank < m) dst[rank] = {ui, ii};
        }
        if (tid == 0) cand_cnt[slot] = (uint32_t)m;
        return;
    }

    // 10-bit coarse histogram fast path (pool[0..1023] = coarse, pool[1024..1279] = scan).
    uint32_t* coarse = pool;
    uint32_t* scan = pool + kSplitVCoarseBins;
    for (int b = tid; b < kSplitVCoarseBins; b += 256) coarse[b] = 0u;
    if (tid == 0) {
        sh_bin = 0;
        sh_tie_base = 0u;
        sh_ncoarse = 0u;
    }
    __syncthreads();

    for (int v = v_beg + tid * 4; v < v_vec_end; v += 256 * 4) {
        const float4 fv = *reinterpret_cast<const float4*>(l + v);
        atomicAdd(&coarse[detail::ordered_float_s69(fv.x) >> 22], 1u);
        atomicAdd(&coarse[detail::ordered_float_s69(fv.y) >> 22], 1u);
        atomicAdd(&coarse[detail::ordered_float_s69(fv.z) >> 22], 1u);
        atomicAdd(&coarse[detail::ordered_float_s69(fv.w) >> 22], 1u);
    }
    for (int v = v_vec_end + tid; v < v_end; v += 256) {
        atomicAdd(&coarse[detail::ordered_float_s69(l[v]) >> 22], 1u);
    }
    __syncthreads();

    // Parallel descending scan of 1024 coarse bins (4 bins/thread across 256 threads).
    {
        const int b_hi = kSplitVCoarseBins - 1 - tid * 4;
        uint32_t mine = coarse[b_hi] + coarse[b_hi - 1] + coarse[b_hi - 2] + coarse[b_hi - 3];
        scan[tid] = mine;
        detail::block_inclusive_scan_256(scan, tid);
        uint32_t above = scan[tid] - mine;
        if (above < (uint32_t)m && above + mine >= (uint32_t)m) {
            for (int j = 0; j < 4; ++j) {
                above += coarse[b_hi - j];
                if (above >= (uint32_t)m) {
                    sh_bin = b_hi - j;
                    sh_tie_base = above;
                    break;
                }
            }
        }
        __syncthreads();
    }

    const int bin = sh_bin;
    const bool coarse_ok = (sh_tie_base <= (uint32_t)kSplitVCoarseCap);
    __syncthreads();

    if (coarse_ok) {
        for (int v = v_beg + tid * 4; v < v_vec_end; v += 256 * 4) {
            const float4 fv = *reinterpret_cast<const float4*>(l + v);
            const uint32_t u0 = detail::ordered_float_s69(fv.x);
            const uint32_t u1 = detail::ordered_float_s69(fv.y);
            const uint32_t u2 = detail::ordered_float_s69(fv.z);
            const uint32_t u3 = detail::ordered_float_s69(fv.w);
            if ((int)(u0 >> 22) >= bin) {
                const uint32_t at = atomicAdd(&sh_ncoarse, 1u);
                if (at < (uint32_t)kSplitVCoarseCap) { ccand_u[at] = u0; ccand_i[at] = v; }
            }
            if ((int)(u1 >> 22) >= bin) {
                const uint32_t at = atomicAdd(&sh_ncoarse, 1u);
                if (at < (uint32_t)kSplitVCoarseCap) { ccand_u[at] = u1; ccand_i[at] = v + 1; }
            }
            if ((int)(u2 >> 22) >= bin) {
                const uint32_t at = atomicAdd(&sh_ncoarse, 1u);
                if (at < (uint32_t)kSplitVCoarseCap) { ccand_u[at] = u2; ccand_i[at] = v + 2; }
            }
            if ((int)(u3 >> 22) >= bin) {
                const uint32_t at = atomicAdd(&sh_ncoarse, 1u);
                if (at < (uint32_t)kSplitVCoarseCap) { ccand_u[at] = u3; ccand_i[at] = v + 3; }
            }
        }
        for (int v = v_vec_end + tid; v < v_end; v += 256) {
            const uint32_t u = detail::ordered_float_s69(l[v]);
            if ((int)(u >> 22) >= bin) {
                const uint32_t at = atomicAdd(&sh_ncoarse, 1u);
                if (at < (uint32_t)kSplitVCoarseCap) { ccand_u[at] = u; ccand_i[at] = v; }
            }
        }
        __syncthreads();
        const int nc = (int)((sh_ncoarse < (uint32_t)kSplitVCoarseCap) ? sh_ncoarse : (uint32_t)kSplitVCoarseCap);
        for (int i = tid; i < nc; i += 256) {
            const uint32_t ui = ccand_u[i];
            const int32_t ii = ccand_i[i];
            int rank = 0;
            for (int j = 0; j < nc && rank < m; ++j) {
                const uint32_t uj = ccand_u[j];
                rank += (uj > ui || (uj == ui && ccand_i[j] < ii)) ? 1 : 0;
            }
            if (rank < m) dst[rank] = {ui, ii};
        }
        if (tid == 0) cand_cnt[slot] = (uint32_t)m;
        return;
    }

    // Exact 4-byte MSB-to-LSB radix select fallback for flat/heavy-tie slices.
    uint32_t* hist = pool;
    uint32_t* cand_u = pool + 256;
    int32_t* cand_i = reinterpret_cast<int32_t*>(pool + 320);
    uint32_t* rscan = pool + 512;

    if (tid == 0) {
        sh_prefix = 0u;
        sh_remaining = (uint32_t)m;
        sh_ncand = 0u;
    }
    __syncthreads();

    uint32_t mask = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t prefix = sh_prefix;
        for (int v = v_beg + tid; v < v_end; v += 256) {
            const uint32_t u = detail::ordered_float_s69(l[v]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t cum = 0u;
            const uint32_t rem = sh_remaining;
            int d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= rem) break;
                cum += hist[d];
            }
            sh_remaining = rem - cum;
            sh_prefix = prefix | ((uint32_t)d << shift);
        }
        mask |= (255u << shift);
        __syncthreads();
    }

    const uint32_t T = sh_prefix;
    const uint32_t need = sh_remaining;
    for (int v = v_beg + tid; v < v_end; v += 256) {
        const uint32_t u = detail::ordered_float_s69(l[v]);
        if (u > T) {
            const uint32_t at = atomicAdd(&sh_ncand, 1u);
            if (at < (uint32_t)kSplitVKMax) { cand_u[at] = u; cand_i[at] = v; }
        }
    }
    __syncthreads();
    if (tid == 0) sh_tie_base = sh_ncand;
    __syncthreads();

    {
        const int chunk = (slen + 255) / 256;
        const int lo = v_beg + tid * chunk;
        const int hi = (lo + chunk < v_end) ? (lo + chunk) : v_end;
        uint32_t mine = 0u;
        for (int v = lo; v < hi; ++v) mine += (detail::ordered_float_s69(l[v]) == T) ? 1u : 0u;
        rscan[tid] = mine;
        detail::block_inclusive_scan_256(rscan, tid);
        uint32_t rank = rscan[tid] - mine;
        for (int v = lo; v < hi && rank < need; ++v) {
            if (detail::ordered_float_s69(l[v]) == T) {
                const uint32_t at = sh_tie_base + rank;
                if (at < (uint32_t)kSplitVKMax) { cand_u[at] = T; cand_i[at] = v; }
                ++rank;
            }
        }
    }
    __syncthreads();

    // Rank-sort exact m survivors so Stage 2 receives ties in strictly ascending id order.
    if (tid < m) {
        const uint32_t ui = cand_u[tid];
        const int32_t ii = cand_i[tid];
        int rank = 0;
        for (int j = 0; j < m; ++j) {
            const uint32_t uj = cand_u[j];
            rank += (uj > ui || (uj == ui && cand_i[j] < ii)) ? 1 : 0;
        }
        dst[rank] = {ui, ii};
    }
    if (tid == 0) cand_cnt[slot] = (uint32_t)m;
}

// Stage 2: grid = (n_rows, 1, 1), block = 256 (4 CTAs/SM -> <= 64 regs/thread, 0 spills).
// Merges per-slice Stage-1 outputs in L2/SMEM and executes exact greedy / sampled / verify tail.
__global__ void __launch_bounds__(256, 4) splitv_stage2_kernel(
    const float* __restrict__ logits, int n_vocab,
    const SplitVRowDesc* __restrict__ rows, int n_rows, int n_slices,
    const SplitVCand* __restrict__ cand_in, const uint32_t* __restrict__ cand_cnt,
    const strata::dsv41k::SpecList* __restrict__ specq,
    int* __restrict__ out) {
    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (r >= n_rows) return;

    const SplitVRowDesc row = rows[r];
    if (row.logit_row < 0 || row.out_idx < 0) return;

    const size_t row_slot0 = (size_t)r * (size_t)n_slices;
    const SplitVCand* row_cands = cand_in + row_slot0 * (size_t)kSplitVKMax;

    // 8 KiB shared pool + small metadata (~9.1 KiB total -> 4 CTAs/SM fits default 48 KiB SMEM).
    __shared__ __align__(8) uint32_t pool[2048];
    __shared__ int32_t sel_ids[kSplitVKMax];
    __shared__ float sel_logit[kSplitVKMax];
    __shared__ uint32_t sh_cnt[kSplitVMaxSlices];
    __shared__ uint32_t sh_off[kSplitVMaxSlices + 1];
    __shared__ int sh_bin;
    __shared__ uint32_t sh_tie_base, sh_ncoarse, sh_prefix, sh_remaining, sh_ncand;

    // Greedy branch: exact raw-FP32 reduction across n_slices (SGLang#61033 guard).
    if (row.mode == kSplitVModeGreedy || !(row.temperature > 0.0f)) {
        float bv = __int_as_float(0xff800000);   // -Inf
        int best = n_vocab;
        if (tid < n_slices) {
            const SplitVCand c = row_cands[(size_t)tid * (size_t)kSplitVKMax];
            bv = __uint_as_float(c.ord_u);
            best = c.id;
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_down_sync(0xFFFFFFFFu, best, off);
            if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
        }
        float* sv_buf = reinterpret_cast<float*>(pool);
        int* si_buf = reinterpret_cast<int*>(pool + 8);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        if (lane == 0) {
            sv_buf[warp] = bv;
            si_buf[warp] = best;
        }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? sv_buf[lane] : __int_as_float(0xff800000);
            int wi = (lane < 8) ? si_buf[lane] : n_vocab;
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                const int oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) out[row.out_idx] = (wi < n_vocab) ? wi : 0;
        }
        return;
    }

    const float* l = logits + (size_t)row.logit_row * (size_t)n_vocab;
    int k = (row.top_k > 0 && row.top_k < kSplitVKMax) ? row.top_k : kSplitVKMax;
    if (k > n_vocab) k = n_vocab;

    if (tid < n_slices) sh_cnt[tid] = cand_cnt[row_slot0 + (size_t)tid];
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        for (int sv = 0; sv < n_slices; ++sv) {
            sh_off[sv] = acc;
            acc += sh_cnt[sv];
        }
        sh_off[n_slices] = acc;
    }
    __syncthreads();

    const int n_cand_total = (int)sh_off[n_slices];
    if (n_cand_total <= 0) {
        if (tid == 0) out[row.out_idx] = 0;
        return;
    }
    if (k > n_cand_total) k = n_cand_total;

    uint32_t* ccand_u = pool;
    int32_t* ccand_i = reinterpret_cast<int32_t*>(pool) + kSplitVCoarseCap;

    if (n_slices == 1) {
        // Stage 1 already wrote the exact sorted top-k into row_cands[0..k-1].
        if (tid < k) {
            const int32_t id = row_cands[tid].id;
            sel_ids[tid] = id;
            sel_logit[tid] = l[id];
        }
        __syncthreads();
    } else if (n_cand_total <= kSplitVCoarseCap) {
        // Direct L2-to-SMEM load (covers all n_rows >= 5 on V100 with zero histogram passes).
        for (int sv = 0; sv < n_slices; ++sv) {
            const int cnt = (int)sh_cnt[sv];
            const int dst0 = (int)sh_off[sv];
            if (tid < cnt) {
                const SplitVCand c = row_cands[(size_t)sv * (size_t)kSplitVKMax + (size_t)tid];
                ccand_u[dst0 + tid] = c.ord_u;
                ccand_i[dst0 + tid] = c.id;
            }
        }
        __syncthreads();
        for (int i = tid; i < n_cand_total; i += 256) {
            const uint32_t ui = ccand_u[i];
            const int32_t ii = ccand_i[i];
            int rank = 0;
            for (int j = 0; j < n_cand_total && rank < k; ++j) {
                const uint32_t uj = ccand_u[j];
                rank += (uj > ui || (uj == ui && ccand_i[j] < ii)) ? 1 : 0;
            }
            if (rank < k) {
                sel_ids[rank] = ii;
                sel_logit[rank] = l[ii];
            }
        }
        __syncthreads();
    } else {
        // 10-bit coarse histogram over contiguous [0, n_slices * 64) Stage-1 table.
        const int total_slots = n_slices * kSplitVKMax;
        uint32_t* coarse = pool;
        uint32_t* scan = pool + kSplitVCoarseBins;
        for (int b = tid; b < kSplitVCoarseBins; b += 256) coarse[b] = 0u;
        if (tid == 0) {
            sh_bin = 0;
            sh_tie_base = 0u;
            sh_ncoarse = 0u;
        }
        __syncthreads();

        for (int pos = tid; pos < total_slots; pos += 256) {
            const int sv = pos >> 6;
            const int j = pos & 63;
            if (j < (int)sh_cnt[sv]) {
                atomicAdd(&coarse[row_cands[pos].ord_u >> 22], 1u);
            }
        }
        __syncthreads();

        {
            const int b_hi = kSplitVCoarseBins - 1 - tid * 4;
            uint32_t mine = coarse[b_hi] + coarse[b_hi - 1] + coarse[b_hi - 2] + coarse[b_hi - 3];
            scan[tid] = mine;
            detail::block_inclusive_scan_256(scan, tid);
            uint32_t above = scan[tid] - mine;
            if (above < (uint32_t)k && above + mine >= (uint32_t)k) {
                for (int j = 0; j < 4; ++j) {
                    above += coarse[b_hi - j];
                    if (above >= (uint32_t)k) {
                        sh_bin = b_hi - j;
                        sh_tie_base = above;
                        break;
                    }
                }
            }
            __syncthreads();
        }

        const int bin = sh_bin;
        const bool coarse_ok = (sh_tie_base <= (uint32_t)kSplitVCoarseCap);
        __syncthreads();

        if (coarse_ok) {
            for (int pos = tid; pos < total_slots; pos += 256) {
                const int sv = pos >> 6;
                const int j = pos & 63;
                if (j < (int)sh_cnt[sv]) {
                    const SplitVCand c = row_cands[pos];
                    if ((int)(c.ord_u >> 22) >= bin) {
                        const uint32_t at = atomicAdd(&sh_ncoarse, 1u);
                        if (at < (uint32_t)kSplitVCoarseCap) {
                            ccand_u[at] = c.ord_u;
                            ccand_i[at] = c.id;
                        }
                    }
                }
            }
            __syncthreads();
            const int nc = (int)((sh_ncoarse < (uint32_t)kSplitVCoarseCap) ? sh_ncoarse : (uint32_t)kSplitVCoarseCap);
            for (int i = tid; i < nc; i += 256) {
                const uint32_t ui = ccand_u[i];
                const int32_t ii = ccand_i[i];
                int rank = 0;
                for (int j = 0; j < nc && rank < k; ++j) {
                    const uint32_t uj = ccand_u[j];
                    rank += (uj > ui || (uj == ui && ccand_i[j] < ii)) ? 1 : 0;
                }
                if (rank < k) {
                    sel_ids[rank] = ii;
                    sel_logit[rank] = l[ii];
                }
            }
            __syncthreads();
        } else {
            // Exact 4-byte radix select fallback; Stage-1 per-slice sort guarantees
            // ascending id order across pos = sv * 64 + j for any tie group.
            uint32_t* hist = pool;
            uint32_t* cand_u = pool + 256;
            int32_t* cand_i = reinterpret_cast<int32_t*>(pool + 320);
            uint32_t* rscan = pool + 512;

            if (tid == 0) {
                sh_prefix = 0u;
                sh_remaining = (uint32_t)k;
                sh_ncand = 0u;
            }
            __syncthreads();

            uint32_t mask = 0u;
            for (int pass = 0; pass < 4; ++pass) {
                const int shift = 24 - 8 * pass;
                hist[tid] = 0u;
                __syncthreads();
                const uint32_t prefix = sh_prefix;
                for (int pos = tid; pos < total_slots; pos += 256) {
                    const int sv = pos >> 6;
                    const int j = pos & 63;
                    if (j < (int)sh_cnt[sv]) {
                        const uint32_t u = row_cands[pos].ord_u;
                        if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    uint32_t cum = 0u;
                    const uint32_t rem = sh_remaining;
                    int d = 255;
                    for (; d > 0; --d) {
                        if (cum + hist[d] >= rem) break;
                        cum += hist[d];
                    }
                    sh_remaining = rem - cum;
                    sh_prefix = prefix | ((uint32_t)d << shift);
                }
                mask |= (255u << shift);
                __syncthreads();
            }

            const uint32_t T = sh_prefix;
            const uint32_t need = sh_remaining;
            for (int pos = tid; pos < total_slots; pos += 256) {
                const int sv = pos >> 6;
                const int j = pos & 63;
                if (j < (int)sh_cnt[sv]) {
                    const SplitVCand c = row_cands[pos];
                    if (c.ord_u > T) {
                        const uint32_t at = atomicAdd(&sh_ncand, 1u);
                        if (at < (uint32_t)kSplitVKMax) { cand_u[at] = c.ord_u; cand_i[at] = c.id; }
                    }
                }
            }
            __syncthreads();
            if (tid == 0) sh_tie_base = sh_ncand;
            __syncthreads();

            {
                const int chunk = (total_slots + 255) / 256;
                const int lo = tid * chunk;
                const int hi = (lo + chunk < total_slots) ? (lo + chunk) : total_slots;
                uint32_t mine = 0u;
                for (int pos = lo; pos < hi; ++pos) {
                    const int sv = pos >> 6;
                    const int j = pos & 63;
                    if (j < (int)sh_cnt[sv] && row_cands[pos].ord_u == T) ++mine;
                }
                rscan[tid] = mine;
                detail::block_inclusive_scan_256(rscan, tid);
                uint32_t rank = rscan[tid] - mine;
                for (int pos = lo; pos < hi && rank < need; ++pos) {
                    const int sv = pos >> 6;
                    const int j = pos & 63;
                    if (j < (int)sh_cnt[sv]) {
                        const SplitVCand c = row_cands[pos];
                        if (c.ord_u == T) {
                            const uint32_t at = sh_tie_base + rank;
                            if (at < (uint32_t)kSplitVKMax) { cand_u[at] = T; cand_i[at] = c.id; }
                            ++rank;
                        }
                    }
                }
            }
            __syncthreads();

            if (tid < k) {
                const uint32_t ui = cand_u[tid];
                const int32_t ii = cand_i[tid];
                int rank = 0;
                for (int j = 0; j < k; ++j) {
                    const uint32_t uj = cand_u[j];
                    rank += (uj > ui || (uj == ui && cand_i[j] < ii)) ? 1 : 0;
                }
                sel_ids[rank] = ii;
                sel_logit[rank] = l[ii];
            }
            __syncthreads();
        }
    }

    // Thread 0 executes the exact double-precision top_p -> min_p -> temperature -> Philox/verify chain
    // matching vendor/sampler.cu instruction-for-instruction (pool[] is reused for 0 B stack spills).
    if (tid != 0) return;

    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) mx = fmaxf(mx, sel_logit[i]);
    if (row.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += exp((double)sel_logit[i] - (double)mx);
        double cum = 0.0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += exp((double)sel_logit[i] - (double)mx) / sum;
            if (cum >= (double)row.top_p) {
                cut = i + 1;
                break;
            }
        }
        const int mk = (row.min_keep > 0) ? row.min_keep : 1;
        if (cut < mk) cut = (mk < k) ? mk : k;
        n_keep = cut;
    }
    if (row.min_p > 0.0f) {
        const float thresh = sel_logit[0] + logf(row.min_p);
        for (int i = 0; i < n_keep; ++i) {
            if (sel_logit[i] < thresh) {
                n_keep = i;
                break;
            }
        }
        if (n_keep < 1) n_keep = 1;
    }

    const float inv_t = 1.0f / row.temperature;
    float smx = sel_logit[0] * inv_t;
    for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, sel_logit[i] * inv_t);
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        sum += exp((double)(sel_logit[i] * inv_t) - (double)smx);
    }

    if (row.mode != kSplitVModeVerify) {
        const float u = detail::philox_uniform_s69(row.seed, row.counter);
        double cum = 0.0;
        int pick = sel_ids[n_keep - 1];
        for (int i = 0; i < n_keep; ++i) {
            cum += exp((double)(sel_logit[i] * inv_t) - (double)smx) / sum;
            if ((double)u < cum) {
                pick = sel_ids[i];
                break;
            }
        }
        out[row.out_idx] = pick;
        return;
    }

    // Reuse pool[] (8 KiB) for w[64] + r[64] (1 KiB total) -> 0 B local stack!
    double* w = reinterpret_cast<double*>(pool);
    for (int i = 0; i < n_keep; ++i) {
        w[i] = exp((double)(sel_logit[i] * inv_t) - (double)smx) / sum;
    }
    auto draw_w = [&](float u) -> int {
        double cum = 0.0;
        int pick = sel_ids[n_keep - 1];
        for (int i = 0; i < n_keep; ++i) {
            cum += w[i];
            if ((double)u < cum) {
                pick = sel_ids[i];
                break;
            }
        }
        return pick;
    };

    const int d = row.draft_tok;
    const bool use_specq = (row.specq_idx >= 0 && specq != nullptr);
    const strata::dsv41k::SpecList* q = use_specq ? (specq + row.specq_idx) : nullptr;
    const int qn = use_specq ? ((q->n < kSplitVKMax) ? q->n : kSplitVKMax) : 1;
    auto qof = [&](int id) -> double {
        if (!use_specq) return (id == d) ? 1.0 : 0.0;
        for (int j = 0; j < qn; ++j) {
            if (q->ids[j] == id) return q->p[j];
        }
        return 0.0;
    };
    double pd = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        if (sel_ids[i] == d) {
            pd = w[i];
            break;
        }
    }
    const double qd = qof(d);
    int pick = -1;
    if (qd <= 0.0) {
        pick = draw_w(detail::philox_uniform_s69(row.seed, row.counter));
    } else if ((double)detail::philox_uniform_s69(row.seed ^ kSpecAcceptKey, row.counter) * qd < pd) {
        pick = d;
    } else {
        double* rv = w + kSplitVKMax;
        double z = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            const double x = w[i] - qof(sel_ids[i]);
            rv[i] = (x > 0.0) ? x : 0.0;
            z += rv[i];
        }
        const float u = detail::philox_uniform_s69(row.seed ^ kSpecResidKey, row.counter);
        if (z > 0.0) {
            double cum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                if (rv[i] <= 0.0) continue;
                pick = sel_ids[i];
                cum += rv[i] / z;
                if ((double)u < cum) break;
            }
        } else {
            pick = draw_w(u);
        }
    }
    out[row.out_idx] = pick;
}

// Host-only pinned ring for async row-descriptor H2D into caller's idle GPU scratch buffer.
// Allocates +0 B permanent GPU VRAM (zero cudaMalloc!).
struct SplitVSamplerState {
    static constexpr int kRingSlots = 16;

    SplitVRowDesc* h_rows = nullptr;
    int slot = 0;
    int cached_dev_id = -1;
    int cached_sm_count = 80;
    bool failed = false;

    bool ensure_host() {
        if (h_rows != nullptr) return true;
        if (failed) return false;
        const size_t hb = (size_t)kRingSlots * (size_t)kSplitVMaxRows * sizeof(SplitVRowDesc);
        if (cudaHostAlloc(&h_rows, hb, cudaHostAllocPortable) != cudaSuccess) {
            (void)cudaGetLastError();
            h_rows = nullptr;
            failed = true;
            return false;
        }
        slot = 0;
        return true;
    }

    int sm_count_for(int target_dev_id) {
        if (cached_dev_id == target_dev_id && cached_sm_count > 0) return cached_sm_count;
        int sms = 80;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, target_dev_id) != cudaSuccess) {
            (void)cudaGetLastError();
            sms = 80;
        }
        cached_dev_id = target_dev_id;
        cached_sm_count = (sms > 0) ? sms : 80;
        return cached_sm_count;
    }

    bool launch(int target_dev_id, const float* logits, int n_vocab,
                const SplitVRowDesc* host_rows, int n_rows, int* d_out,
                const strata::dsv41k::SpecList* d_specq,
                void* d_scratch, size_t scratch_bytes, cudaStream_t s) {
        if (logits == nullptr || host_rows == nullptr || d_out == nullptr || d_scratch == nullptr ||
            n_rows <= 0 || n_rows > kSplitVMaxRows || n_vocab <= 0) {
            return false;
        }
        const int sms = sm_count_for(target_dev_id);
        const SplitVPlan plan = plan_splitv(n_rows, n_vocab, sms, scratch_bytes);
        if (!plan.valid) return false;
        if (!ensure_host()) return false;

        SplitVRowDesc* dst_h = h_rows + (size_t)(slot++ & (kRingSlots - 1)) * (size_t)kSplitVMaxRows;
        std::memcpy(dst_h, host_rows, (size_t)n_rows * sizeof(SplitVRowDesc));

        uint8_t* base = static_cast<uint8_t*>(d_scratch);
        auto* d_rows = reinterpret_cast<SplitVRowDesc*>(base + plan.rows_off);
        auto* d_cand = reinterpret_cast<SplitVCand*>(base + plan.cand_off);
        auto* d_cnt = reinterpret_cast<uint32_t*>(base + plan.cnt_off);

        if (cudaMemcpyAsync(d_rows, dst_h, (size_t)n_rows * sizeof(SplitVRowDesc),
                            cudaMemcpyHostToDevice, s) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }

        const dim3 grid1((unsigned)plan.n_slices, (unsigned)n_rows, 1u);
        strata_ds4_launch(splitv_stage1_kernel, grid1, 256u, 0, s,
                          logits, n_vocab, d_rows, n_rows, plan.n_slices, d_cand, d_cnt);
        strata_ds4_launch(splitv_stage2_kernel, (unsigned)n_rows, 256u, 0, s,
                          logits, n_vocab, d_rows, n_rows, plan.n_slices, d_cand, d_cnt, d_specq, d_out);
        return true;
    }

    void destroy() {
        if (h_rows != nullptr) {
            (void)cudaFreeHost(h_rows);
            h_rows = nullptr;
        }
        slot = 0;
        cached_dev_id = -1;
    }
};

}   // namespace strata::ds4::s69

#endif   // !STRATA_USE_HIP && !STRATA_METAL && __CUDACC__
