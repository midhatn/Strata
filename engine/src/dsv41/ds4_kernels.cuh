// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_kernels.cuh - DeepSeek-V4.1's own device kernels for a window of T tokens (1 <= T <= kWin) at positions
// p0 .. p0 + T - 1 (the EXL3 matrices go through strata::dsv41k::exl3).  The math is DeepSeek's inference/model.py
// (MIT); tools/ds4/ref.py is the oracle the engine is checked against.  Every pointer is device memory, every activation
// F32, rows of a window back to back; the KV caches keep the reference's FP8 / FP4 roundings packed as DeepSeek stores
// them (codes and scales, kv_row_bytes), the window attention's working rows BF16 (those values are exact in BF16).
// What differs from query to query (its window, how much of the compressed KV it sees, how many rows it selects) is
// known on the host and passed by value.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace strata::ds4 {

constexpr int kWin = 64;      // tokens a window takes at most (verify / multi-slot decode; mv slices > 16)
constexpr int kPicks = 8;     // routed experts a token can take at most

/// The caches' rows: DeepSeek's own roundings kept as codes and scales - lossless, the values are on those grids already
/// (the numbers are Finish::quant's; a finish with that quant and a pdst writes the format), a row of d values in
/// kv_row_bytes(fmt, d) bytes, padded to 16 (the hand-offs copy 16-byte units):
///   kKvFp8   the window ring: d E4M3 codes, then d / 32 power-of-two scales (UE8M0: the F32 exponent byte)
///   kKvFp4   the compressed KV: d / 2 bytes of E2M1 codes (value 2i in the low nibble), then d / 16 E4M3 scales
///   kKvFp4p  the index keys: d / 2 bytes of E2M1 codes, then d / 32 UE8M0 scales
/// kKvBf16: plain BF16 rows (a DSpark block's own rows, and the reference the tests check the packed rows against).
constexpr int kKvBf16 = 0, kKvFp8 = 1, kKvFp4 = 2, kKvFp4p = 3;
__host__ __device__ constexpr size_t kv_row_bytes(int fmt, int d) {
    return fmt == kKvBf16  ? (size_t) d * 2
           : fmt == kKvFp8 ? ((size_t) d + (size_t) d / 32 + 15) / 16 * 16
           : fmt == kKvFp4 ? ((size_t) d / 2 + (size_t) d / 16 + 15) / 16 * 16
                           : ((size_t) d / 2 + (size_t) d / 32 + 15) / 16 * 16;
}

/// h[t][s][e] = BF16 rows[t][e] for each of the hc streams.
void embed(const uint16_t* rows_bf16, int T, float* h, int dim, int hc, cudaStream_t s);

/// The per-vector finish: n_vec vectors of len values at x + v * stride, each in order
///   norm  (w != null): x = x * rsqrt(mean(x^2) + eps) * w
///   rope  (rd > 0): the last rd values as adjacent complex pairs rotated by pos_v * freqs[i] (inverse: the conjugate),
///         pos_v = pos + (v / vpp) * pos_step
///   quant 0 none, 1 FP8 E4M3 with a power-of-two scale per 32, 2 FP4 E2M1 with an E4M3 scale per 16, 3 FP4 with a
///         power-of-two scale per 32 (the reference kernels' act_quant / fp4_act_quant, inplace)
/// and written back to x, or as BF16 to dst + v * dst_stride when dst is given, or packed (quant > 0: the cache format of
/// that number, kv_row_bytes) to pdst + v * pdst_stride bytes when pdst is given (x then left as it was).
struct Finish {
    const float* w = nullptr;
    float eps = 1e-20f;
    int rd = 0, pos = 0, inverse = 0, vpp = 1, pos_step = 1;
    const int* pos_ptr = nullptr;   // optional device pointer overriding pos (for CUDA graph replay)
    const float* freqs = nullptr;   // rd / 2 values
    int quant = 0;
    uint16_t* dst = nullptr;
    long long dst_stride = 0;
    int dst_f16 = 0;   // Wave S49-A: when non-zero & dst != nullptr, write FP16 instead of BF16 (0-ULP fused epilogue!)
    uint8_t* pdst = nullptr;
    long long pdst_stride = 0;
};
void finish(float* x, int n_vec, int len, long long stride, const Finish& f, cudaStream_t s);

/// Hyper-Connections, row t of each [T][..] array: mixes[t][m] = (h_flat . fn[m]) * rsqrt(mean(h_flat^2) + eps), then
/// pre / post / comb as hc_split_sinkhorn (comb[t][j * hc + k], j the source stream, k the destination).  Strides: mixes
/// 32, pre / post 8, comb 64 floats a row.
void hc_mix(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s);
/// hc_mix then hc_split in one launch (cnt: T zeroed unsigned counters, left zero; n_mix <= 32, T <= kWin): the last block of a token
/// runs the split - the same arithmetic as the two launches
void hc_mix_split(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, unsigned* cnt,
                  const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre, float* post,
                  float* comb, cudaStream_t s);
void hc_split(const float* mixes, const float* scale, const float* base, int hc, int iters, float hc_eps, int T,
              float* pre, float* post, float* comb, cudaStream_t s);
/// the same two in one dispatch (the Metal kernel ds4_hc_mix_split); the CUDA path calls hc_mix then hc_split.
void hc_mix_split(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes,
                  const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre,
                  float* post, float* comb, cudaStream_t s);
/// 16-bit weight variants of hc_mix / hc_mix_split (DS4_HC_FP16=1 / DS4_HC_BF16=1: 2x less VRAM, FP32 accumulation).
void hc_mix_bf16(const float* h, const uint16_t* fn_bf16, int hcdim, int n_mix, int T, float eps, float* mixes,
                 cudaStream_t s);
void hc_mix_split_bf16(const float* h, const uint16_t* fn_bf16, int hcdim, int n_mix, int T, float eps, float* mixes,
                       unsigned* cnt, const float* scale, const float* base, int hc, int iters, float hc_eps,
                       float* pre, float* post, float* comb, cudaStream_t s);
void hc_mix_fp16(const float* h, const uint16_t* fn_fp16, int hcdim, int n_mix, int T, float eps, float* mixes,
                 cudaStream_t s);
void hc_mix_split_fp16(const float* h, const uint16_t* fn_fp16, int hcdim, int n_mix, int T, float eps, float* mixes,
                       unsigned* cnt, const float* scale, const float* base, int hc, int iters, float hc_eps,
                       float* pre, float* post, float* comb, cudaStream_t s);
void fp16_to_f32(const uint16_t* src, float* dst, size_t n, cudaStream_t s);
/// x[t][e] = sum_s mix[t][s] h[t][s][e], then x = rmsnorm(x) * w (w null: no norm).
void hc_pre_norm(const float* h, const float* mix, const float* w, int dim, int hc, int T, float eps, float* x,
                 cudaStream_t s);
/// out[t][k][e] = post[t][k] y[t][e] + sum_j comb[t][j][k] res[t][j][e]  (out must not alias res).
void hc_post(const float* y, const float* res, const float* post, const float* comb, int dim, int hc, int T,
             float* out, cudaStream_t s);
/// hc_post with out = res (h), the same arithmetic: a chunk keeps one copy of its streams.
void hc_post_inplace(const float* y, float* h, const float* post, const float* comb, int dim, int hc, int T,
                     cudaStream_t s);
/// A chunk's hc_mix: the dots of each row with the n_mix weights already in mixes (a GEMM's, rows 32 apart), times
/// rsqrt(mean(h_row^2) + eps) - hc_mix's value up to the dots' summation order.
void hc_mix_scale(const float* h, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s);
/// (DS4_HC_MIX_FUSED) fused chunk hc_mix + rms scale in one read of h (hcdim % 256 == 0, 1 <= n_mix <= 32).
bool hc_mix_scale_chunk(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes,
                        cudaStream_t s);
/// (DS4_HC_CHUNK_FUSE) fused prefill hc_mix_scale + hc_split(hc=4) + hc_pre_norm (+ optional FP16 x16) in 1 pass over h.
bool hc_chunk_scale_split_prenorm(const float* h, const float* in_pre, const float* norm_w, int dim, int T, float eps,
                                  float* mixes, int n_mix, bool do_scale, bool do_split,
                                  const float* scale, const float* base, int iters, float hc_eps,
                                  float* out_pre, float* out_post, float* out_comb,
                                  float* x, uint16_t* x16, cudaStream_t s);
/// (DS4_HC_MSN) Fused hc_mix + hc_split + hc_pre_norm (+ optional FFN pre_copy) in one launch for T=1..kWin (0-ULP).
struct HcFuse {
    const float* mixes = nullptr;
    const float* scale = nullptr;
    const float* base = nullptr;
    int hc = 0, iters = 0;
    float hc_eps = 0.0f;
    float* pre = nullptr;
    float* post = nullptr;
    float* comb = nullptr;
    float* pre_copy = nullptr;
    const float* h = nullptr;
    const float* mix = nullptr;
    const float* w = nullptr;
    int dim = 0;
    float eps = 0.0f;
    float* x = nullptr;
};
struct HcMsn {
    const float* fn = nullptr;
    const uint16_t* fn16 = nullptr;
    int fn_is_fp16 = 0;   // 0: BF16, 1: FP16 (when fn16 != nullptr)
    int n_mix = 0;
    float mix_eps = 0.0f;
    unsigned* cnt = nullptr;
    HcFuse f;
};
void hc_msn(const HcMsn& a, cudaStream_t s, int T);
/// (DS4_AR_POST / DS4_LATE_POST) Fused hc_post descriptor (0-ULP match to hc_post_kernel).
struct HcPost {
    const float* res = nullptr;
    const float* post = nullptr;
    const float* comb = nullptr;
    int dim = 0, hc = 0;
    float* out = nullptr;
};

/// y[t][r] = alpha * sum_k W[r][k] x[t][k], W F16 bits [n][k] (the indexer's weights_proj).
void gemv_f16(const uint16_t* W, const float* x, int n, int k, int T, float alpha, float* y, cudaStream_t s);
/// The same for T activations x[t] = x + t ldx into y + t ldy, each weight read once for all of them; each output is
/// gemv_f16's bit for bit.
void gemv_f16_rows(const uint16_t* W, const float* x, size_t ldx, int n, int k, int T, float alpha, float* y, size_t ldy,
                   cudaStream_t s);
/// y[t ldy + r] = sum_k W[r][k] x[t][k] in F32 (W [n][k], k % 128 == 0): the router's logits, as DeepSeek's
/// inference computes them (linear(x.float(), weight.float())) - a warp a row, the same summing order for any T, so
/// the token, window and chunk paths get the same bits.
void gemv_f32(const float* W, const float* x, int n, int k, int T, float* y, int ldy, cudaStream_t s);
/// Same exact FP32 accumulation & summation order as gemv_f32 over BF16 weights (DS4_GATE_BF16=1: 0-ULP bit-identical).
void gemv_bf16_f32(const uint16_t* W, const float* x, int n, int k, int T, float* y, int ldy, cudaStream_t s);
/// Convert n BF16 elements (n % 4 == 0) to F32 (used to stage BF16 router weights into scratch for chunked cublasSgemm).
void bf16_to_f32(const uint16_t* src, float* dst, size_t n, cudaStream_t s);
/// Wave S47-A: 128-bit vectorized BF16 -> FP16 conversion (mantissa-exact for all normal BF16 in [6.1e-5, 65504]).
void bf16_to_f16(const uint16_t* src, uint16_t* dst, size_t n, cudaStream_t s);
/// Wave S47-A: 128-bit float4 Mary & Mikaitis 2-word FP16 residual: x_lo[i] = fp16(x[i] - float(x_hi[i])).
void f32_f16_residual_f4(const float* x, const uint16_t* x_hi, uint16_t* x_lo, size_t n, cudaStream_t s);
/// Wave S47-A: 128-bit float4 Mary & Mikaitis 2-word FP16 split: hi = fp16(w), lo = fp16(w - float(hi)).
void f32_split_2f16_f4(const float* w, uint16_t* w_hi, uint16_t* w_lo, size_t n, cudaStream_t s);

/// The router, row t: scores = sqrt(softplus(logits[t])) (n experts, rows 1024 apart), the top `k` of scores + bias;
/// weights from the unbiased scores, normalized to sum 1 (+1e-20) and times route_scale -> idx[t][i], w[t][i] (rows
/// kPicks apart).  Rows of image tokens (bit t of vl) take bias_vl instead (training's noaux_tc_for_vl).
constexpr int kVlRows = 8192;
struct VlBits {
    uint32_t w[kVlRows / 32];
};
void route(const float* logits, const float* bias, int n, int k, int T, float route_scale, int* idx, float* w,
           cudaStream_t s, const float* bias_vl = nullptr, const VlBits* vl = nullptr);

/// h = silu(min(g, lim)) * clamp(u, -lim, lim)  (lim <= 0: no clamp); n values.
void swiglu(const float* g, const float* u, int n, float lim, float* h, cudaStream_t s);
/// Wave S48-B: Fused 128-bit float4 SwiGLU -> FP16 directly (eliminates intermediate FP32 write + read for shared expert).
void swiglu_f16(const float* g, const float* u, int n, float lim, uint16_t* h16, cudaStream_t s);
/// Wave S50-A: Fused 128-bit float4 SwiGLU -> FP16 from row-interleaved [T][2*sff] buffer gu (0-ULP exact!).
void swiglu_interleaved_f16(const float* gu, int T, int sff, float lim, uint16_t* h16, cudaStream_t s);
/// Wave S50-C: 128-bit float4 row-wise 2-way column split src[T][n0+n1] -> dst0[T][ld0] (n0 cols) & dst1[T][ld1] (n1 cols).
void split_cols_2_f4(const float* src, int T, int n0, int n1, float* dst0, int ld0, float* dst1, int ld1, cudaStream_t s);

/// The ratio-r compressor over a window: token t (position p0 + t) takes slot (p0 + t) % r of the state; each token that
/// completes a group writes the group's pooled latent (softmax over the slots, per value, then rmsnorm(w)) to the next
/// row of latent. Optional pos_ptr overrides p0 on the device for predicated CUDA-graph replay.
void compress_win(const float* kv, const float* score, float* kv_state, float* score_state, int ratio, int p0, int T,
                  int d, const float* w, float eps, float* latent, cudaStream_t s, const int* pos_ptr = nullptr);
/// Wave S68-D1 (DS4_ATTN_SEL_BATCH): batched multi-run compressor across mp.nrun runs in 1 launch (0-ULP).
struct CompressRuns {
    float* c_kv[kWin] = {};
    float* c_score[kWin] = {};
    int r0[kWin] = {};
    int T[kWin] = {};
    int p0[kWin] = {};
    int g_off[kWin] = {};
    float* snap_base = nullptr;
    float* rows_base = nullptr;
    int runs = 0;
};
void compress_win_runs(const float* ckr, const float* cgr, const CompressRuns& r, int ratio, int d,
                       const float* w, float eps, float* latent, cudaStream_t s);

/// Per-query sizes, by value - or (gen > 0, a chunk of any length) made on the device from the query's position: query
/// t at position p0 + t has nn = (p0 + t + 1) / R compressed positions and cb = min(ccap, ceil(nn / blk)) candidate
/// blocks;  gen 1: n = nn, k = min(kcap, nn)  (the indexer's scores and their top-k)
///          gen 2: n = nn, k = cb             (index_score over the candidates)
///          gen 3: n = cb * blk, k = min(kcap, nn)   (the top-k of the candidates' scores)
///          gen 4: n = ceil(nn / blk), k = kcap      (the candidate blocks' top-k)
/// Optional pos_ptr (with gen > 0) overrides p0 on the device for CUDA-graph replay (host p0 acts as grid upper bound);
/// pos_per_row != 0 indexes pos_ptr[t] per query, else (*pos_ptr + t).
struct Rows {
    int n[kWin];
    int k[kWin];
    int gen = 0, R = 1, kcap = 0, ccap = 0, blk = 1;
    long long p0 = 0;
    const int* pos_ptr = nullptr;
    int pos_per_row = 0;
};

/// The indexer's scores, row t: out[t][i] = sum_h relu(q[t][h] . k[p]) w[t][h] for i < n (the widest query's), p = i, or
/// with candidates p = cand[t][i / blk] * blk + i % blk for i < lim.k[t] * blk; positions >= lim.n[t] (or past the
/// query's candidates) -> -inf.  q rows heads * hd apart, w rows 64, cand rows cand_stride, out rows out_stride; the keys
/// k rows of format kfmt (the cache's kKvFp4p, or kKvBf16).
void index_score(const float* q, const float* w, const void* k, int heads, int hd, int T, int n, const int* cand,
                 int cand_stride, int blk, const Rows& lim, float* out, long long out_stride, cudaStream_t s,
                 int kfmt = kKvFp4p, const void* k_pfx = nullptr, int k_pfx_n = 0);
/// (DS4_TP_IDX_SPLIT) Score sub-range [pos_beg, pos_end) into out[t][0 .. (pos_end - pos_beg) - 1] so TP ranks score
/// their local HBM2 key slice in parallel before 4 KB Top-K merge.
void index_score_slice(const float* q, const float* w, const void* k, int heads, int hd, int T, int pos_beg,
                       int pos_end, const int* cand, int cand_stride, int blk, const Rows& lim, float* out,
                       long long out_stride, cudaStream_t s, int kfmt = kKvFp4p, const void* k_pfx = nullptr,
                       int k_pfx_n = 0);
/// Pre-allocate opt-in shared-prefix candidate-union scratch (~2.5 MiB/dev when DS4_INDEX_CAND_UNION=1; 0 B default).
bool init_index_cand_union(cudaStream_t s, size_t* bytes_out = nullptr);
/// (DS4_MULTI_ATTN) Per-row key cache pointers passed by value with the launch.
struct KeyRows {
    const void* p[kWin] = {};
    const void* pfx[kWin] = {};
    int pfx_n[kWin] = {};
};
bool index_score_rows(const float* q, const float* w, const KeyRows& k_rows, int heads, int hd, int T, int n,
                      const int* cand, int cand_stride, int blk, const Rows& lim, float* out, long long out_stride,
                      cudaStream_t s, int kfmt = kKvFp4p);
/// (DS4_TP_IDX_SPLIT) Batched KeyRows sub-range scoring [pos_beg, pos_end) into out[t][0 .. (pos_end - pos_beg) - 1].
bool index_score_rows_slice(const float* q, const float* w, const KeyRows& k_rows, int heads, int hd, int T,
                            int pos_beg, int pos_end, const int* cand, int cand_stride, int blk, const Rows& lim,
                            float* out, long long out_stride, cudaStream_t s, int kfmt = kKvFp4p);
/// (DS4_SEL_MULTI_PART) Row-index gather/scatter map for non-contiguous mixed uses_cand indexer partitions.
struct IdxPackMap {
    uint64_t w[8] = {};
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    inline void set(int i, uint8_t v) {
        const int shift = (i & 7) * 8;
        w[i >> 3] = (w[i >> 3] & ~(0xffull << shift)) | ((uint64_t) v << shift);
    }
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    inline uint8_t get(int i) const {
        const uint64_t word =
            (i < 32) ? ((i < 16) ? ((i < 8) ? w[0] : w[1]) : ((i < 24) ? w[2] : w[3]))
                     : ((i < 48) ? ((i < 40) ? w[4] : w[5]) : ((i < 56) ? w[6] : w[7]));
        return (uint8_t) ((word >> ((i & 7) * 8)) & 0xffull);
    }
};
void idx_pack_rows(const float* iq_src, const float* iw_src, const int* cand_src, int heads, int hd,
                   int cand_stride, const IdxPackMap& map, int n_rows, float* iq_dst, float* iw_dst,
                   int* cand_dst, cudaStream_t s);
void idx_unpack_topk(const int* topk_src, int topk_stride, const IdxPackMap& map, int n_rows, int* topk_dst,
                     cudaStream_t s);
/// The top r.k[t] of vals[t][0, r.n[t]) (row t at vals + t * stride): their positions (unordered; with candidates
/// cand[t][i / blk] * blk + i % blk) into out[t][0, k).  r.k[t] >= r.n[t] takes them all.
void topk(const float* vals, long long stride, int T, const Rows& r, const int* cand, int cand_stride, int blk,
          int* out, int out_stride, cudaStream_t s);
/// (DS4_TP_IDX_SPLIT) Top-K extracting BOTH global indices (index + idx_bias when cand == nullptr) and float values.
void topk_vals(const float* vals, long long stride, int T, const Rows& r, int idx_bias, const int* cand,
               int cand_stride, int blk, int* out_idx, float* out_val, int out_stride, cudaStream_t s);
/// (DS4_TP_IDX_SPLIT) Exact 2-way merge of two top-K (idx, val) halves (n0, n1 <= 2048 each) -> global top-K indices
/// with 0-ULP lowest-global-index tie-breaking (optional ascending index sort when sort_idx is true).
void topk_merge2(const int* idx0, const float* val0, int n0_stride, const int* idx1, const float* val1, int n1_stride,
                 int T, const Rows& r0, const Rows& r1, int kcap, int* out_idx, int out_stride, cudaStream_t s,
                 bool sort_idx = false);
/// Level one of the candidate pre-filter, row t: block b's score = the max over its blk positions of the r.n[t] the
/// query sees; the block of its newest position is pinned; the top r.k[t] blocks -> out[t] (bm: scratch rows bm_stride).
void cand_blocks(const float* score, long long stride, int T, const Rows& r, int blk, float* bm, long long bm_stride,
                 int* out, int out_stride, cudaStream_t s);
/// (DS4_TP_IDX_SPLIT) Block-max over local slice [pos_beg, pos_end) (pos_beg % blk == 0), pinning ONLY the true global
/// last block (r.n[t] - 1) / blk when it lies inside [pos_beg, pos_end).
void block_max_slice(const float* score, long long stride, int T, const Rows& r_global, int pos_beg, int pos_end,
                     int blk, float* bm, long long bm_stride, cudaStream_t s);
/// (DS4_TOPK_BMAX_PRUNE) cand_blocks + blk_max-pruned exact Top-K reusing L2-hot bm (0 B extra VRAM, 0-ULP bit-exact).
void cand_blocks_and_topk(const float* score, long long stride, int T, const Rows& r_cand, const Rows& r_topk, int blk,
                          float* bm, long long bm_stride, int* cand_out, int cand_stride, int* topk_out,
                          int topk_stride, cudaStream_t s);

/// Sparse attention, query t: heads x d values of q[t] against win rows win0[t] .. win0[t] + nwin[t] - 1 of the window
/// buffer (d BF16 each) and the nsel[t] compressed rows ckv[sel[t][i]] (format ckv_fmt: the cache's kKvFp4, or kKvBf16);
/// K = V, a learned sink logit per head.  The packed rows, the same bits either way: up to kAttnScratchT queries (with
/// a scratch, heads_per_block 0; or -1, any T) decoded once a query into scr's BF16 rows for the BF16 rows' kernel;
/// else a kernel that decodes each staged row once for heads_per_block heads of a query (1, 2, 4, 8; 0: as many as
/// keep two blocks a multiprocessor).
struct AttnScratch {
    uint16_t* rows = nullptr;   // [max_t * cap][512] BF16
    int max_t = 0, cap = 0;     // queries, rows a query (at least the sel_stride)
    unsigned* split_done = nullptr;   // [mla_s20::kV8DoneCap] zero-init atomic counters for deadlock-free v8 L2 merge
};
constexpr int kAttnScratchT = 7;   // (the staged kernel wins from 8 queries: V100, Sun)
struct AttnRows {
    int win0[kWin], nwin[kWin], nsel[kWin];
    // gen: query t is a chunk's row t0 + t at position p0 + t0 + t (the window buffer: the ring's win rows before p0,
    // then the chunk's), selecting min(kcap, (its position + 1) / R) compressed rows when R > 0.
    // Optional pos_ptr overrides p0 on the device for CUDA-graph replay (pos_per_row != 0 uses pos_ptr[t]).
    int gen = 0, t0 = 0, win = 0, R = 0, kcap = 0;
    long long p0 = 0;
    const int* pos_ptr = nullptr;
    int pos_per_row = 0;
};
void sparse_attn(const float* q, const uint16_t* win, const void* ckv, const int* sel, int sel_stride,
                 const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out, cudaStream_t s,
                 int ckv_fmt = kKvFp4, int heads_per_block = 0, const AttnScratch* scr = nullptr,
                 const void* ckv_pfx = nullptr, int ckv_pfx_n = 0, bool ckv_spilled = false);
/// Pre-allocate DS4_ATTN_SPLIT scratch on the active device for stream s before experts are placed (prevents runtime
/// cudaMalloc deadlocks when DS4_AR_P2P=1 or CUDA Graphs are active). Returns true if disabled or allocated.
bool init_attn_split(cudaStream_t s, int heads, size_t* bytes_out = nullptr);
/// Pre-allocate DS4_TOPK_PAR multi-CTA exact top-k scratch (~1.28 MiB/dev) before experts are placed.
bool init_topk_par(cudaStream_t s, size_t* bytes_out = nullptr);
/// (DS4_MULTI_ATTN) Batched few-queries sparse attention across multiple conversations.
bool attn_few(int T, int sel_stride, const AttnScratch* scr);
struct AttnCkv {
    const void* ckv[kWin] = {};
    const void* pfx[kWin] = {};
    int pfx_n[kWin] = {};
    uint64_t spilled_mask = 0;   // Wave S25 Track 2: bit t=1 if ckv[t] resides in zero-copy pinned host RAM
};
bool sparse_attn_rows(const float* q, const uint16_t* win, const AttnCkv& c, const int* sel, int sel_stride,
                      const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out,
                      cudaStream_t s, bool one, const AttnScratch* scr);
/// Wave S68-C3: query active V8 decode readiness & SM count, and launch coalesced 128-bit FP4 c_KV spill gather.
bool attn_v8_active();
int active_sm_count();
void gather_spilled_fp4_ckv(const AttnCkv& c, const int* sel, int sel_stride, const AttnRows& a,
                            const int* slot_of_t, int T, int kcap, uint8_t* dst_ckv, int* dst_sel,
                            cudaStream_t s);
/// The window buffer: ext[r] = ring[(p0 - n + r) % n] for the n rows before p0 (zeros before position 0); afterwards
/// ring[(p0 + t) % n] = ext[n + t] for t < T.  The ring's rows kKvFp8 (each group of 32 at the smallest power-of-two
/// scale its BF16 values fit under: exact for values on the FP8 grid, the window's), the window buffer's BF16 (p0 = n:
/// the ring's rows as they lie).
void ring_to_ext(const uint8_t* ring, uint16_t* ext, int64_t p0, int n, int d, cudaStream_t s,
                 const int* pos_ptr = nullptr);
void ext_to_ring(const uint16_t* ext, uint8_t* ring, int64_t p0, int n, int T, int d, cudaStream_t s,
                 uint8_t* backup = nullptr, const int* pos_ptr = nullptr);
/// (DS4_KV_ONE + DS4_FIN_FOLD) Fused ring_to_ext + finish(kvr -> ext[n..]) + ext_to_ring (+ optional finish(qx)) in 1 launch.
void kv_rows(uint8_t* ring, uint16_t* ext, int64_t p0, int n, int d, float* x, int len, long long stride,
             const Finish& f, int T, uint8_t* backup, cudaStream_t s, float* qx = nullptr, int nq = 0,
             long long qstride = 0, const Finish* fq = nullptr, const int* pos_ptr = nullptr);
/// (DS4_MULTI_ATTN) Batched per-run ring <-> shared ext buffer transfers, per-row finish, and per-row iota.
struct RingRuns {
    uint8_t* ring[kWin] = {};
    uint8_t* bak[kWin] = {};
    long long p0[kWin] = {};
    int e0[kWin] = {}, T[kWin] = {};
    int runs = 0;
};
void ring_to_ext_runs(const RingRuns& r, uint16_t* ext, int n, int d, cudaStream_t s);
void ext_to_ring_runs(const RingRuns& r, const uint16_t* ext, int n, int d, cudaStream_t s);
struct FinishRows {
    int pos[kWin] = {};
    int dst[kWin] = {};
    const int* pos_ptr = nullptr;   // optional device [T] positions for CUDA-graph-dynamic multi-slot MTP
};
bool finish_rows(float* x, int n_vec, int len, long long stride, const Finish& f, const FinishRows& r, cudaStream_t s);
/// Wave S68-D1 (DS4_ATTN_SEL_BATCH): batched FP4/FP4p finish to per-slot pdst (+ optional fused d.mstage mirror).
struct FinishScatter {
    uint8_t* pdst[kWin] = {};
    int pos[kWin] = {};
    uint8_t* stage_dst = nullptr;
    long long stage_stride = 0;
    int n = 0;
};
bool finish_rows_scatter(const float* x, int len, long long stride, const Finish& f, const FinishScatter& sc,
                         cudaStream_t s);
/// Wave S68-D1 (DS4_ATTN_SEL_BATCH): 1-launch 128-bit scatter/gather between contiguous d.mstage and per-slot KV rows.
struct KvRowXfer {
    uint8_t* ckv[kWin] = {};
    uint8_t* ik[kWin] = {};
    int n = 0;
};
void scatter_kv_rows(const uint8_t* stage, size_t ckv_rb, size_t ik_rb, size_t ik_stage_off,
                     const KvRowXfer& dst, cudaStream_t s);
void gather_kv_rows(uint8_t* stage, size_t ckv_rb, size_t ik_rb, size_t ik_stage_off,
                    const KvRowXfer& src, cudaStream_t s);
struct IotaRows {
    int base[kWin] = {}, n[kWin] = {};
};
void iota_rows_at(int* out, int T, const IotaRows& r, int stride, cudaStream_t s);
/// A speculative window's rollback: ring[(p0 + t) % n] = backup[t] for keep <= t < T (the rows ext_to_ring replaced).
void ring_restore(uint8_t* ring, const uint8_t* backup, int64_t p0, int n, int keep, int T, int d, cudaStream_t s,
                  const int* pos_ptr = nullptr);
/// The same for up to kMaxRingBatch layers' rings at once (one launch).
constexpr int kMaxRingBatch = 64;
struct RingBatch {
    uint8_t* ring[kMaxRingBatch] = {};
    const uint8_t* bak[kMaxRingBatch] = {};
    int n = 0;
};
void ring_restore_batch(const RingBatch& b, int64_t p0, int n, int keep, int T, int d, cudaStream_t s,
                        const int* pos_ptr = nullptr);

/// Engram.  rows: n rows of hd values (row_stride bytes apart; 0 => hd) -> out F32 [n * hd].
/// fmt: 0 FP8 E4M3 + E8M0 scales; 1 Q6_K (210 B / 256); 2 IQ4_NL (18 B / 32); 3 split FP8 + E8M0;
/// 4 BF16 (2 B / elem, official 1214 safetensors); 5 Q8_0 (34 B / 32, Q8_0 Engram GGUF).
void engram_dequant(const uint8_t* rows, const uint8_t* scales, int n, int hd, float* out, cudaStream_t s,
                    int fmt = 0, size_t row_stride = 0);
/// The same over the host's per-token layout (a chunk): token t's cols rows (row_stride bytes each; 0 => hd),
/// then their scales, `per` bytes a token; T tokens -> out F32 [T * cols][hd].
void engram_dequant_tok(const uint8_t* src, size_t per, int cols, int T, int hd, float* out, cudaStream_t s,
                        int fmt = 0, size_t row_stride = 0);
/// Wave S50-B: Direct FP16 Engram dequant (eliminates dead FP32 c.eg_x write + re-read + rows_f16 launch!).
void engram_dequant_tok_f16(const uint8_t* src, size_t per, int cols, int T, int hd, uint16_t* out16, cudaStream_t s,
                            int fmt = 0, size_t row_stride = 0);
/// h[t][k] += gate[t][k] * value[t] with the gate from the normalized dot of h[t][k] * w[k] * key[t][k]
/// (kv[t] = [key hc x dim | value dim]).
void engram_gate(float* h, const float* kv, const float* w, int hc, int dim, int T, float eps, cudaStream_t s);

/// out[r] = x[src[r]] for r < n (rows of cols floats).
struct Gather {
    int src[kWin * kPicks];
};
void gather_rows(const float* x, const Gather& g, int n, int cols, float* out, cudaStream_t s);
/// The MoE's sum, token t: out[t] = sum_j w[t][j] ed[row[t][j]] (its VRAM experts, in pick order) + cpu[t] (when its
/// cpu flag is set) + sh[t].
struct Combine {
    int n[kWin];
    int row[kWin][kPicks];
    float w[kWin][kPicks];
    int cpu[kWin];
};
void combine(const float* ed, const float* cpu, const float* sh, const Combine& c, int T, int dim, float* out,
             cudaStream_t s);

/// The mailboxes of a small window (decode, a draft's verification, the drafter's block): host-mapped memory, a ring of
/// kRing.  The device publishes a layer's routing and its FFN inputs for the window's T tokens (seq written last, after
/// a system fence); the host answers with the CPU lane's weighted part of each token that took a CPU-lane expert.
constexpr int kRing = 256;
constexpr int kMaxDim = 8192;
constexpr int kAhead1 = 16, kAhead = kAhead1 + kPicks;   // a token's guesses for the next layer, then the one after
struct Req {
    unsigned seq;
    int T;
    int na[2];   // lookahead: ahead[t][0 .. na[0]) the next layer's likely picks, ahead[t][kAhead1 ..) +na[1] the one after's
    int ids[kWin][kPicks];
    float w[kWin][kPicks];
    int ahead[kWin][kAhead];
    float x[kWin][kMaxDim];
};
struct Resp {
    unsigned seq;
    int pad[3];
    int cpu[kWin];   // 1: part[t] is the CPU lane's weighted sum for token t
    float part[kWin][kMaxDim];
};
/// route() for the T tokens of a window, plus: plan_ptr[t][i] = vram[idx[t][i]] (0: not on the device), each token's x
/// (dim floats) and picks into the request slot, then T and seq (req null: no request, the plan alone).
void route_publish(const float* logits, const float* bias, int n, int k, int T, float route_scale,
                   const unsigned long long* vram, const float* x, int dim, int* idx, float* w,
                   unsigned long long* plan_ptr, Req* req, unsigned seq, cudaStream_t s, const float* bias_vl = nullptr,
                   uint64_t vl = 0, int na0 = 0, int na1 = 0);
/// Lookahead: the m picks a later layer will likely make (its gate's logits on this layer's FFN input, the routing's
/// score + bias, the m best of n) into req->ahead[t][off ..) for the T tokens - before route_publish, which publishes them.
void route_ahead(const float* logits, const float* bias, int n, int m, int T, Req* req, int off, cudaStream_t s);
/// The RAM store's picks for the device (a decode token's k plan pointers): those the VRAM table left at 0 whose expert zc_tab has (the
/// slot's device address) are copied into stage slot i (stride apart, `bytes` each) and the plan then points there.
void zc_stage(unsigned long long* plan, const int* idx, const unsigned long long* zc_tab, int k, uint8_t* stage, size_t stride, size_t bytes,
              cudaStream_t s);
/// Waits (one thread, on the device) until *seq_ptr == seq.
void wait_seq(const unsigned* seq_ptr, unsigned seq, cudaStream_t s);
/// True once if the router (route / route_publish) had no pick to make on this device since the last call - every score it was
/// given NaN (a non-finite gate input) - and clears it; it took a stand-in expert so nothing read out of bounds, but the layer's
/// output is garbage.  Waits for the stream: call it where the host has the stream's results anyway, not per kernel.
bool router_nonfinite_take(cudaStream_t s);
/// Pre-allocate 3-pass O(T*k) prefill moe_sort scratch (~1 MiB/dev) before experts are placed.
bool init_moe_sort(cudaStream_t s, size_t* bytes_out = nullptr);
/// A chunk's routed experts as sorted rows: the picks (t, i < k) of T tokens (idx rows kPicks apart) by the virtual
/// slot vs[expert] (n_vs of them: the VRAM slots, then the experts streamed in), each slot's rows in token order:
/// bounds[n_vs + 1], row_tok[r], pos[t][i] (the pick's sorted row, rows kPicks apart).
void moe_sort(const int* idx, int T, int k, const int* vs, int n_vs, int* bounds, int* row_tok, int* pos,
              cudaStream_t s);
/// acc[t] += w[t][i] * y[pos[t][i] - r0] for each pick of t (in pick order) whose sorted row is in [r0, r1).
void moe_combine(float* acc, const float* y, const int* pos, const float* w, int T, int k, int r0, int r1, int dim,
                 cudaStream_t s);
/// rows[t][0] = 1, the rest 0 (the first layer's pre-mix: stream 0).
void init_pre(float* pre, int T, cudaStream_t s);

/// out[t][e] = mean over the hc streams of h[t][s][e] (the DSpark drafter's taps), rows out_stride floats apart.
void hc_mean(const float* h, int T, int hc, int dim, float* out, long long out_stride, cudaStream_t s);
/// out[t][i] = i for i < n, rows `stride` apart (the drafter's block rows as every query's selection).
void iota_rows(int* out, int T, int n, int stride, cudaStream_t s);
/// The DSpark markov head: logits[v] += E[*tok] . H[v] for v < V (E BF16 [V][R], H F16 [V][R]).
void markov_add(float* logits, const uint16_t* E, const uint16_t* H, const int* tok, int V, int R, cudaStream_t s);
/// The same bias with the head quantised to Q8_0 blocks of 32 (34 B a block: F16 d and 32 int8, R a multiple of 32).
void markov_add_q8(float* logits, const uint16_t* E, const uint8_t* Hq, const int* tok, int V, int R, cudaStream_t s);
/// The markov bias over a head group: a member's rows [v0, v0 + vn) of it added to its share of a logits row (erow:
/// the previous token's E row, BF16, on the device) - markov_add's sums; the share's argmax (the greedy sampler's rule)
/// into a host-mapped slot {value, index, seq}; every member's slot of the step -> the global argmax into *tok and its
/// E row (E host-mapped) into erow.
void markov_share(float* logits, const uint16_t* H, const uint16_t* erow, int vn, int R, cudaStream_t s);
void argmax_share(const float* row, int vn, int v0, unsigned* slot, unsigned seq, cudaStream_t s);
void markov_pick(const unsigned* slots, int nm, unsigned seq, int* tok, const uint16_t* E, uint16_t* erow, int R,
                 cudaStream_t s);
/// Batched multi-conversation Markov step: reads H ONCE across all n conversations at draft step `step` (0..T-1).
void markov_share_batch(float* logits_base, size_t row_stride, const uint16_t* H, const uint16_t* erows,
                        int n, int T, int step, int vn, int R, cudaStream_t s);
void argmax_share_batch(const float* logits_base, size_t row_stride, int n, int T, int step, int vn, int v0,
                        unsigned* slots_base, int nm, int m, unsigned seq, cudaStream_t s);
void markov_pick_batch(const unsigned* slots_base, int n, int T, int step, int W, int nm, unsigned seq,
                       int* toks_base, const uint16_t* E, uint16_t* erows_base, int R, cudaStream_t s);
/// The DSpark confidence: out[t] = sigmoid(w . [x[t] | E[tok[t]]]) (x rows dim floats, w F32 [dim + R]).
void confidence(const float* x, const uint16_t* E, const int* tok, const float* w, int T, int dim, int R, float* out,
                cudaStream_t s);
/// Batched multi-conversation confidence: n conversations x T rows in one launch (toks laid out stride W = T + 1).
void confidence_multi(const float* x, const uint16_t* E, const int* toks, const float* w, int n, int T, int W,
                      int dim, int R, float* out, cudaStream_t s);

/// The pipeline's hand-offs and tensor parallelism, through host-mapped memory (these cards copy peer to peer only
/// through the driver's staging).  xfer_put copies up to 4 segments (16-byte multiples, 16-byte aligned) device ->
/// host-mapped, then (flag given) sets *flag = seq after a system fence (cnt: a device counter of the stream, 0
/// between uses); xfer_get waits on the device until *flag >= seq, then copies host-mapped -> device.
struct Xfer {
    const void* src[4] = {nullptr, nullptr, nullptr, nullptr};
    void* dst[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t bytes[4] = {0, 0, 0, 0};
    int n = 0;
};
void xfer_put(const Xfer& x, unsigned* flag, unsigned seq, unsigned* cnt, cudaStream_t s);
/// Wave S35-A: Direct NVLink P2P 2D logits scatter from peer logits_part[rows x vn] -> lead_logits[rows x V] at col v0.
void logits_p2p_put_2d(const float* src_part, float* lead_logits, int rows, int vn, int V, int v0,
                       const unsigned* ack_flag, unsigned* done_flag, unsigned seq, unsigned* cnt, cudaStream_t s);
// Windows (WDDM, CUDA and HIP alike) holds launches back until the host waits or queries the stream: the work queued on
// `s` submitted now (cudaStreamQuery, which does not wait).  Elsewhere nothing.  DS4_WIN_SUBMIT=0: off (A/B tests)
void win_submit(cudaStream_t s);
void xfer_get(const Xfer& x, const unsigned* flag, unsigned seq, cudaStream_t s);
/// Waits (one thread) until flags[i * stride] >= seq for i < n (a pipelined chunk's readers have taken a buffer);
/// set_flag: *flag = v after a system fence (a reader's acknowledgement).
void wait_flags(const unsigned* flags, int n, int stride, unsigned seq, cudaStream_t s);
void set_flag(unsigned* flag, unsigned v, cudaStream_t s);
/// Wave S68-D3 (DS4_P2P_WATCHDOG_MS): bounded globaltimer + host-mapped abort flag for P2P/xfer spin-waits.
bool init_p2p_watchdog();
void p2p_watchdog_trigger_abort();
uint32_t p2p_watchdog_status();
/// tab_set: n (address, value) pairs, *pairs[2i] = pairs[2i + 1], in one launch (the expert cache's table entries).
void tab_set(const unsigned long long* pairs, int n, cudaStream_t s);
/// A tensor-parallel group's all-reduce: host-mapped rows data[member][slot] (stride floats), flags[member][slot]
/// (32 apart).  x (n floats, n % 4 == 0: this member's partial) -> the sum of the nm members' partials in member order,
/// the same bits on every member; seq counts the group's all-reduces (the same on each member), slot = seq % slots.
struct ArGroup {
    float* data = nullptr;
    unsigned* flags = nullptr;
    size_t stride = 0;
    int nm = 1, slots = 4;
    // three members or more: a reduce-scatter + all-gather (each member sums its chunk of every block's range, in
    // member order, then reads the others' sums) - [slots][stride] sums, [2][nm][slots][kArBlocks][8] flags
    float* sums = nullptr;
    unsigned* bflags = nullptr;
    // 2-member NVLink P2P all-reduce (DS4_AR_P2P=1 FP32, =2 FP16): direct peer VRAM buffers & flags
    float* p2p_data[2] = {nullptr, nullptr};
    unsigned* p2p_flags[2] = {nullptr, nullptr};
    int p2p_mode = 0;
};
constexpr int kArBlocks = 64;
void allreduce(float* x, int n, const ArGroup& a, int mi, unsigned seq, unsigned* cnt, cudaStream_t s,
               const unsigned* seq_ptr = nullptr, unsigned seq_off = 0);
/// (DS4_AR_POST) 1-launch NVLink P2P allreduce + hc_post for small decode windows (T <= 8, 0-ULP, CUDA-graph safe).
bool allreduce_post(float* x, int n, const ArGroup& a, int mi, unsigned seq, unsigned* cnt, cudaStream_t s,
                    const HcPost& hp, const unsigned* seq_ptr = nullptr, unsigned seq_off = 0);
/// (DS4_MOE_LATE_PART / DS4_LATE_POST) Add host-mapped CPU-lane MoE rows after TP allreduce (+ optional fused hc_post).
void add_part_rows(float* out, int T, int dim, const float* part, size_t stride, const int* flag, cudaStream_t s);
bool late_post(float* out, int T, int dim, const float* part, size_t stride, const int* flag, const HcPost& hp,
               cudaStream_t s);

// Wave S29: 1CatRT #2345-inspired FP16 + per-row FP32 absmax scale PP handoff pack/unpack (2.00x less PCIe/UPI traffic, 0 spills)
void pack_h_fp16_scaled(const float* src_f32, uint16_t* dst_f16, float* dst_scales, int n_rows, int dim, cudaStream_t s);
void unpack_h_fp16_scaled(const uint16_t* src_f16, const float* src_scales, float* dst_f32, int n_rows, int dim, cudaStream_t s);
int apply_uniform_carveout_kernels(int mode);

/// Wave S69-VMM (DS4_VMM_TOPK_CHECK=0|1, default 0): separate diagnostic topk OOB checker (+0 B VRAM when off).
/// Never modifies sparse_attn_packed_kernel / unpack_sel_kernel / sparse_attn_wmma_sm70_kernel registers or spills.
struct TopkOobReport {
    uint32_t count = 0;
    int32_t first_layer = -1;
    int32_t first_row = -1;
    int32_t first_slot = -1;
    int32_t first_bad_val = 0;
    int32_t first_max_valid = 0;
    uint32_t first_p0_lo = 0;
    uint32_t first_p0_hi = 0;
};
bool init_vmm_topk_check();
void vmm_check_topk_bounds(const int* sel, int sel_stride, AttnRows ar, int T, int layer_id,
                           int max_valid_rows, cudaStream_t s);
bool read_vmm_topk_oob(TopkOobReport& out, bool reset = false);

}  // namespace strata::ds4
