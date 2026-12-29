#pragma once
// Cleanroom Wave S17 VRAM reclaim helpers:
//   1. DSpark BF16 -> Q5_K (176 B / 256 elems) LSQ-refined multi-threaded quantizer & reference dequantizer.
//   2. HiSparse VMM accounting (mixed SharedKvPrefix ik/cKV reserve check, zero-progress eviction guard,
//      TP-group consensus hot-KV capacity guard).
//   3. Per-group DS4_WIN_TP_SHARE_MASK selector & DS4_YOCO_2PASS=2 asymmetric S3-DSpark 2-pass split.

#include "ds4_vram_s16.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace strata::ds4::vram_s17 {

static constexpr size_t kQ5kBlockElems = 256u;
static constexpr size_t kQ5kBlockBytes = 176u;
static constexpr size_t kQ5kSubBlocks = 8u;
static constexpr size_t kQ5kSubElems = 32u;

inline bool dspark_q5k_eligible(const std::string& pre, const std::string& dtype, int k_cols) {
    return pre.rfind("mtp.", 0) == 0 && dtype == "BF16" && k_cols > 0 && (k_cols % (int) kQ5kBlockElems) == 0;
}

inline size_t q5_k_matrix_bytes(int n_rows, int k_cols) {
    if (n_rows <= 0 || k_cols <= 0 || (k_cols % (int) kQ5kBlockElems) != 0) return 0u;
    return (size_t) n_rows * ((size_t) k_cols / kQ5kBlockElems) * kQ5kBlockBytes;
}

// Pack 8x 6-bit sub-block scales (sc[0..7] in 0..63) and mins (m[0..7] in 0..63) into the 12-byte Q5_K scale table.
inline void pack_q5k_scales(const uint8_t sc[kQ5kSubBlocks], const uint8_t m[kQ5kSubBlocks], uint8_t out12[12]) {
    for (int j = 0; j < 4; ++j) {
        out12[j] = (uint8_t) ((sc[j] & 63u) | (((sc[j + 4] >> 4) & 3u) << 6));
        out12[j + 4] = (uint8_t) ((m[j] & 63u) | (((m[j + 4] >> 4) & 3u) << 6));
    }
    for (int j = 4; j < 8; ++j) {
        out12[j + 4] = (uint8_t) ((sc[j] & 15u) | ((m[j] & 15u) << 4));
    }
}

// Unpack the 12-byte Q5_K scale table into 8x 6-bit (sc, m) pairs (matches ds4_iq.cu q4k_scale bit-for-bit).
inline void unpack_q5k_scales(const uint8_t in12[12], int j, int& out_sc, int& out_m) {
    if (j < 4) {
        out_sc = (int) (in12[j] & 63u);
        out_m = (int) (in12[j + 4] & 63u);
    } else {
        const uint8_t qj4 = in12[j + 4];
        out_sc = (int) ((qj4 & 0x0fu) | ((in12[j - 4] >> 6) << 4));
        out_m = (int) ((qj4 >> 4) | ((in12[j] >> 6) << 4));
    }
}

// Quantize one 256-element BF16 block into one 176-byte Q5_K super-block using 1-step closed-form LSQ refinement
// per 32-element sub-block. Non-finite inputs are clamped safely to 0.0f.
inline void quantize_bf16_block_q5_k(const uint16_t* src_bf16, uint8_t dst[kQ5kBlockBytes]) {
    float x[kQ5kBlockElems];
    for (size_t i = 0; i < kQ5kBlockElems; ++i) {
        float v = strata::ds4::vram_s16::bf16_to_f32_val(src_bf16[i]);
        if (!std::isfinite(v)) v = 0.0f;
        x[i] = v;
    }

    float sub_s[kQ5kSubBlocks];
    float sub_m[kQ5kSubBlocks];
    float max_s = 0.0f;
    float max_m = 0.0f;

    for (size_t ib = 0; ib < kQ5kSubBlocks; ++ib) {
        const float* xb = x + ib * kQ5kSubElems;
        float vmin = xb[0];
        float vmax = xb[0];
        for (size_t l = 1; l < kQ5kSubElems; ++l) {
            if (xb[l] < vmin) vmin = xb[l];
            if (xb[l] > vmax) vmax = xb[l];
        }
        float off = vmin < 0.0f ? -vmin : 0.0f;
        float span = vmax + off;
        float s = span > 0.0f ? (span / 31.0f) : 0.0f;

        if (s > 0.0f) {
            const float inv_s = 1.0f / s;
            float sq = 0.0f, sqq = 0.0f, sx = 0.0f, sqx = 0.0f;
            float err0 = 0.0f;
            for (size_t l = 0; l < kQ5kSubElems; ++l) {
                int qi = (int) std::lrintf((xb[l] + off) * inv_s);
                if (qi < 0) qi = 0;
                if (qi > 31) qi = 31;
                const float qf = (float) qi;
                const float diff = s * qf - off - xb[l];
                err0 += diff * diff;
                sq += qf;
                sqq += qf * qf;
                sx += xb[l];
                sqx += qf * xb[l];
            }
            const float n_f = (float) kQ5kSubElems;
            const float det = n_f * sqq - sq * sq;
            if (det > 1e-6f) {
                const float s_lsq = (n_f * sqx - sq * sx) / det;
                const float m_lsq = (s_lsq * sq - sx) / n_f;
                if (std::isfinite(s_lsq) && std::isfinite(m_lsq) && s_lsq > 0.0f && m_lsq >= 0.0f) {
                    const float inv_lsq = 1.0f / s_lsq;
                    float err1 = 0.0f;
                    for (size_t l = 0; l < kQ5kSubElems; ++l) {
                        int qi = (int) std::lrintf((xb[l] + m_lsq) * inv_lsq);
                        if (qi < 0) qi = 0;
                        if (qi > 31) qi = 31;
                        const float diff = s_lsq * (float) qi - m_lsq - xb[l];
                        err1 += diff * diff;
                    }
                    if (err1 < err0) {
                        s = s_lsq;
                        off = m_lsq;
                    }
                }
            }
        }
        sub_s[ib] = s;
        sub_m[ib] = off;
        if (s > max_s) max_s = s;
        if (off > max_m) max_m = off;
    }

    const uint16_t d16 = strata::ds4::vram_s16::f32_to_f16_bits(max_s / 63.0f);
    const uint16_t dm16 = strata::ds4::vram_s16::f32_to_f16_bits(max_m / 63.0f);
    const float d = strata::ds4::vram_s16::f16_bits_to_f32(d16);
    const float dmin = strata::ds4::vram_s16::f16_bits_to_f32(dm16);

    uint8_t sc_q[kQ5kSubBlocks];
    uint8_t m_q[kQ5kSubBlocks];
    uint8_t q5[kQ5kBlockElems];
    for (size_t ib = 0; ib < kQ5kSubBlocks; ++ib) {
        int sci = (d > 0.0f) ? (int) std::lrintf(sub_s[ib] / d) : 0;
        int mi = (dmin > 0.0f) ? (int) std::lrintf(sub_m[ib] / dmin) : 0;
        if (sci < 0) sci = 0;
        if (sci > 63) sci = 63;
        if (mi < 0) mi = 0;
        if (mi > 63) mi = 63;
        sc_q[ib] = (uint8_t) sci;
        m_q[ib] = (uint8_t) mi;

        const float eff_s = d * (float) sci;
        const float eff_m = dmin * (float) mi;
        const float inv_es = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;
        const float* xb = x + ib * kQ5kSubElems;
        for (size_t l = 0; l < kQ5kSubElems; ++l) {
            int qi = (inv_es > 0.0f) ? (int) std::lrintf((xb[l] + eff_m) * inv_es) : 0;
            if (qi < 0) qi = 0;
            if (qi > 31) qi = 31;
            q5[ib * kQ5kSubElems + l] = (uint8_t) qi;
        }
    }

    dst[0] = (uint8_t) (d16 & 0xffu);
    dst[1] = (uint8_t) (d16 >> 8);
    dst[2] = (uint8_t) (dm16 & 0xffu);
    dst[3] = (uint8_t) (dm16 >> 8);
    pack_q5k_scales(sc_q, m_q, dst + 4);

    uint8_t* qh = dst + 16;
    std::memset(qh, 0, 32);
    for (size_t ib = 0; ib < kQ5kSubBlocks; ++ib) {
        const uint8_t bit = (uint8_t) (1u << ib);
        const uint8_t* qb = q5 + ib * kQ5kSubElems;
        for (size_t l = 0; l < kQ5kSubElems; ++l) {
            if ((qb[l] & 16u) != 0u) qh[l] |= bit;
        }
    }

    uint8_t* qs = dst + 48;
    for (size_t p = 0; p < 4u; ++p) {
        const uint8_t* qlo = q5 + (2u * p) * kQ5kSubElems;
        const uint8_t* qhi = q5 + (2u * p + 1u) * kQ5kSubElems;
        uint8_t* qd = qs + p * kQ5kSubElems;
        for (size_t l = 0; l < kQ5kSubElems; ++l) {
            qd[l] = (uint8_t) ((qlo[l] & 0x0fu) | ((qhi[l] & 0x0fu) << 4));
        }
    }
}

// Quantize a row-major [n_rows, k_cols] BF16 matrix into Q5_K blocks (bit-deterministic across thread counts).
inline bool quantize_bf16_matrix_q5_k(const uint16_t* src_bf16, int n_rows, int k_cols,
                                      std::vector<uint8_t>& out_q5k, int max_threads = 0) {
    if (src_bf16 == nullptr || n_rows <= 0 || k_cols <= 0 || (k_cols % (int) kQ5kBlockElems) != 0) return false;
    const size_t n_blocks = (size_t) n_rows * ((size_t) k_cols / kQ5kBlockElems);
    out_q5k.resize(n_blocks * kQ5kBlockBytes);

    int nt = max_threads;
    if (nt <= 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        nt = (hc > 1u) ? (int) std::min<unsigned>(hc, 4u) : 1;
    }
    if (n_blocks < 4096u || nt <= 1) {
        for (size_t b = 0; b < n_blocks; ++b) {
            quantize_bf16_block_q5_k(src_bf16 + b * kQ5kBlockElems, out_q5k.data() + b * kQ5kBlockBytes);
        }
        return true;
    }

    const size_t n_workers = (size_t) std::min<int>(nt, (int) n_blocks);
    std::vector<std::thread> workers;
    workers.reserve(n_workers - 1u);
    auto run_range = [&](size_t b0, size_t b1) {
        for (size_t b = b0; b < b1; ++b) {
            quantize_bf16_block_q5_k(src_bf16 + b * kQ5kBlockElems, out_q5k.data() + b * kQ5kBlockBytes);
        }
    };
    for (size_t w = 1; w < n_workers; ++w) {
        const size_t b0 = (n_blocks * w) / n_workers;
        const size_t b1 = (n_blocks * (w + 1u)) / n_workers;
        workers.emplace_back(run_range, b0, b1);
    }
    run_range(0u, n_blocks / n_workers);
    for (auto& th : workers) th.join();
    return true;
}

// Reference Q5_K row dequantizer (exact inverse matching ds4_iq.cu decode_b<kQ5_K>).
inline void dequantize_q5_k_row(const uint8_t* src_q5k, int k_cols, float* dst_f32) {
    const int nb = k_cols / (int) kQ5kBlockElems;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = src_q5k + (size_t) b * kQ5kBlockBytes;
        const uint16_t d16 = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
        const uint16_t dm16 = (uint16_t) p[2] | ((uint16_t) p[3] << 8);
        const float d = strata::ds4::vram_s16::f16_bits_to_f32(d16);
        const float dmin = strata::ds4::vram_s16::f16_bits_to_f32(dm16);
        const uint8_t* scales = p + 4;
        const uint8_t* qh = p + 16;
        for (int ib = 0; ib < (int) kQ5kSubBlocks; ++ib) {
            int sc = 0, m = 0;
            unpack_q5k_scales(scales, ib, sc, m);
            const float ds = d * (float) sc;
            const float dm = dmin * (float) m;
            const uint8_t* qs = p + 48 + 32 * (ib >> 1);
            const int sh = 4 * (ib & 1);
            float* out = dst_f32 + b * (int) kQ5kBlockElems + ib * (int) kQ5kSubElems;
            for (int l = 0; l < (int) kQ5kSubElems; ++l) {
                const int q_lo = (int) ((qs[l] >> sh) & 0x0fu);
                const int q_hi = (int) (((qh[l] >> ib) & 1u) << 4);
                out[l] = ds * (float) (q_lo | q_hi) - dm;
            }
        }
    }
}

// ---- HiSparse VMM accounting & safety guards ----

// Returns true iff taking `need_chunks` chunks (of which `need_ik_chunks` carry ik data and the remaining
// `need_chunks - need_ik_chunks` carry pure c_KV) succeeds without invading the protected 1M ik reserve.
inline bool hisparse_can_take_mixed(size_t free_chunks, size_t need_chunks, size_t need_ik_chunks,
                                    size_t ik_reserved_chunks, size_t ik_mapped_chunks,
                                    size_t dynamic_ik_floor_chunks = 0u) {
    if (free_chunks < need_chunks) return false;
    const size_t ik_take = std::min(need_chunks, need_ik_chunks);
    const size_t ckv_take = need_chunks - ik_take;
    if (ckv_take == 0u) return true;
    const size_t ik_after = ik_mapped_chunks + ik_take;
    const size_t ik_need_after = (ik_reserved_chunks > ik_after) ? (ik_reserved_chunks - ik_after) : 0u;
    const size_t guard = std::max(ik_need_after, dynamic_ik_floor_chunks);
    return (free_chunks - need_chunks) >= guard;
}

// Given pack_prefix_layout's interleaved [ckv_0, ik_0, ckv_1, ik_1, ...] byte sizes and offsets,
// marks every chunk index overlapped by at least one odd-indexed (ik) buffer and returns their count.
inline size_t hisparse_shared_pfx_ik_chunks(const std::vector<size_t>& req_bytes,
                                            const std::vector<size_t>& offs,
                                            size_t need_chunks, size_t gran,
                                            std::vector<uint8_t>& out_chunk_is_ik) {
    out_chunk_is_ik.assign(need_chunks, 0u);
    if (need_chunks == 0u || gran == 0u) return 0u;
    const size_t n = std::min(req_bytes.size(), offs.size());
    for (size_t i = 1u; i < n; i += 2u) {
        if (req_bytes[i] == 0u) continue;
        const size_t b0 = offs[i];
        const size_t b1 = b0 + req_bytes[i] - 1u;
        const size_t c0 = b0 / gran;
        const size_t c1 = std::min(need_chunks - 1u, b1 / gran);
        for (size_t c = c0; c <= c1; ++c) out_chunk_is_ik[c] = 1u;
    }
    size_t cnt = 0u;
    for (uint8_t f : out_chunk_is_ik) cnt += (f != 0u) ? 1u : 0u;
    return cnt;
}

// Enforce TP-group consensus hot c_KV chunk capacity across non-slave TP ranks:
// every active rank in a TP group gets the exact same c_KV capacity (min over ranks of (total - ik_base)),
// while keeping each rank's own 1M ik chunk allocation intact.
// Returns true iff at least one rank was clamped.
inline bool hisparse_tp_consensus_budget(std::vector<size_t>& rank_total_chunks,
                                         const std::vector<size_t>& rank_ik_chunks,
                                         size_t& out_min_ckv_chunks) {
    out_min_ckv_chunks = 0u;
    const size_t m = std::min(rank_total_chunks.size(), rank_ik_chunks.size());
    if (m <= 1u) return false;
    size_t min_ckv = SIZE_MAX;
    size_t active = 0u;
    for (size_t i = 0; i < m; ++i) {
        if (rank_total_chunks[i] == 0u) continue;
        const size_t ik_i = std::min(rank_ik_chunks[i], rank_total_chunks[i]);
        const size_t ckv_i = rank_total_chunks[i] - ik_i;
        if (ckv_i < min_ckv) min_ckv = ckv_i;
        ++active;
    }
    if (active <= 1u || min_ckv == SIZE_MAX) return false;
    out_min_ckv_chunks = min_ckv;
    bool clamped = false;
    for (size_t i = 0; i < m; ++i) {
        if (rank_total_chunks[i] == 0u) continue;
        const size_t ik_i = std::min(rank_ik_chunks[i], rank_total_chunks[i]);
        const size_t target = std::max<size_t>(1u, ik_i + min_ckv);
        if (target < rank_total_chunks[i]) {
            rank_total_chunks[i] = target;
            clamped = true;
        }
    }
    return clamped;
}

// Zero-progress & bounded-iteration guard for VMM spill/eviction loops.
// Prevents infinite loops if a victim spill cannot reclaim chunks or repeats the same victim,
// while still allowing multi-slot sub-arena pages to drain cleanly across distinct victims.
struct HiSparseEvictGuard {
    size_t max_iters = 0u;
    size_t iters = 0u;
    int last_vic = -1;
    uint64_t tried_ckv[4] = {};
    uint64_t tried_full[4] = {};

    explicit HiSparseEvictGuard(size_t n_slots)
        : max_iters(std::max<size_t>(4u, n_slots * 2u)) {}

    bool allow(int vic, bool ckv_only) {
        if (vic < 0 || iters >= max_iters) return false;
        if (vic == last_vic && ckv_only && vic < 256 &&
            ((tried_ckv[vic >> 6] >> (vic & 63)) & 1ULL) != 0ULL) {
            return false;
        }
        uint64_t* mask = ckv_only ? tried_ckv : tried_full;
        if (vic < 256) {
            const uint64_t bit = 1ULL << (vic & 63);
            if ((mask[vic >> 6] & bit) != 0ULL) return false;
            mask[vic >> 6] |= bit;
        } else if (vic == last_vic) {
            return false;
        }
        last_vic = vic;
        ++iters;
        return true;
    }
};

// ---- Per-group DS4_WIN_TP_SHARE_MASK & DS4_YOCO_2PASS=2 asymmetric S3-DSpark split ----

inline bool win_tp_share_grp_enabled(int grp, bool global_on, bool has_mask, uint64_t mask) {
    if (grp < 0 || grp >= 64) return false;
    if (has_mask) return ((mask >> (unsigned) grp) & 1ULL) != 0u;
    return global_on;
}

// Optimal asymmetric 2-pass YOCO split for 40L DeepSeek-V4.1 across 4 TP=2 groups with DSpark on group 3:
//   5@3, 5@1, 4@0, 10@2, 6@0, 1@2, 6@1, 3@3
// Properties:
//   - max_passes == 2 (each group visited at most twice)
//   - Group totals: G0=10, G1=11, G2=11, G3=8 (+ DSpark 3L + lm_head + Markov on G3 -> 0 CPU experts!)
//   - Pre-YOCO (L0..20): G0=4 (hides throttled GPU1), G1=5, G2=7 (incl. L20), G3=5
//   - Post-YOCO (L21..39): G2=3 (zero-bounce from L20), G0=6, G2=1, G1=6, G3=3 (ends on G3 == DSpark/Head)
inline bool s3_asym_2pass_split(int n_groups, int nl, int yoco_layer, int dspark_grp, std::vector<int>& out_grps) {
    if (n_groups != 4 || nl != 40 || yoco_layer != 20 || dspark_grp != 3) return false;
    static constexpr int kRuns[][2] = {
        {5, 3},  // L0..L4   (G3, Pass 0)
        {5, 1},  // L5..L9   (G1, Pass 0)
        {4, 0},  // L10..L13 (G0, Pass 0)
        {10, 2}, // L14..L23 (G2, Pass 0 L14..20 + Pass 1 L21..23 contiguous)
        {6, 0},  // L24..L29 (G0, Pass 1)
        {1, 2},  // L30      (G2, Pass 1)
        {6, 1},  // L31..L36 (G1, Pass 1)
        {3, 3},  // L37..L39 (G3, Pass 1 -> Head & DSpark on G3)
    };
    out_grps.clear();
    out_grps.reserve((size_t) nl);
    for (const auto& r : kRuns) {
        for (int i = 0; i < r[0]; ++i) out_grps.push_back(r[1]);
    }
    return (int) out_grps.size() == nl;
}

inline std::string format_split_runs(const std::vector<int>& grps) {
    std::string out;
    size_t i = 0;
    while (i < grps.size()) {
        size_t j = i + 1;
        while (j < grps.size() && grps[j] == grps[i]) ++j;
        if (!out.empty()) out += ",";
        out += std::to_string(j - i) + "@" + std::to_string(grps[i]);
        i = j;
    }
    return out;
}

}   // namespace strata::ds4::vram_s17
