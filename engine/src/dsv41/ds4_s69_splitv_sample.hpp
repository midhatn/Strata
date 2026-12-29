// SPDX-License-Identifier: MIT
// Wave S69-H2: Cleanroom Batched & 2-Stage Split-V Sampled Decode Policy, Planner & CPU Reference.
//
// Pure C++20 header (zero CUDA/HIP runtime dependencies) providing:
//   - DS4_SPLITV_SAMPLE=0|1 env toggle (default 0 for palindrome A/B ablation)
//   - SplitVRowDesc / SplitVCand POD contracts shared with ds4_s69_splitv_sample.cuh
//   - GV100-aware 2-stage Split-V grid/scratch planner (S_v * n_rows >= sm_count, +0 B VRAM)
//   - Bit-exact (0-ULP) CPU single-pass reference and 2-stage Split-V simulator for unit tests
//     covering raw-FP32 greedy argmax (SGLang#61033 guard), sampled top_k/top_p/min_p/temperature
//     + Philox 4x32-10, and speculative verify (point-mass and general SpecList maximal coupling).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::ds4::s69 {

static constexpr int kSplitVKMax = 64;
static constexpr int kSplitVMaxRows = 128;
static constexpr int kSplitVMaxSlices = 80;
static constexpr int kSplitVCoarseBins = 1024;
static constexpr int kSplitVCoarseCap = 1024;

static constexpr int32_t kSplitVModeGreedy = 0;
static constexpr int32_t kSplitVModeSample = 1;
static constexpr int32_t kSplitVModeVerify = 2;

static constexpr uint64_t kSpecAcceptKey = 0x9e3779b97f4a7c15ull;
static constexpr uint64_t kSpecResidKey = 0xc2b2ae3d27d4eb4full;

// Default OFF (0) so Wave S69 palindrome A/B ablation can toggle DS4_SPLITV_SAMPLE=0 vs 1
// without rebuilding.
inline bool splitv_sample_enabled_from_env(const char* raw) {
    if (raw == nullptr || raw[0] == '\0') return false;
    return std::atoi(raw) != 0;
}

inline bool splitv_sample_enabled() {
    static const bool on = splitv_sample_enabled_from_env(std::getenv("DS4_SPLITV_SAMPLE"));
    return on;
}

struct alignas(16) SplitVRowDesc {
    int32_t logit_row = 0;      // row index in [0, kWin) into logits[logit_row * n_vocab]
    int32_t out_idx = 0;        // output slot index into d_out[out_idx]
    int32_t mode = 0;           // 0 = greedy, 1 = sample, 2 = verify
    int32_t top_k = 0;          // 1..64 as given; 0 or >= 64 -> 64
    float temperature = 0.0f;   // <= 0 forces raw-FP32 greedy argmax regardless of mode
    float top_p = 1.0f;         // >= 1.0 disables nucleus truncation
    float min_p = 0.0f;         // <= 0.0 disables min_p truncation
    int32_t min_keep = 1;       // lower bound on survivors after top_p
    uint64_t seed = 0;          // Philox seed
    uint64_t counter = 0;       // Philox counter for this row
    int32_t draft_tok = -1;     // draft token id (verify mode)
    int32_t specq_idx = -1;     // < 0: point-mass q(draft_tok)=1.0; >= 0: d_specq[specq_idx]
    int32_t _pad0 = 0;
    int32_t _pad1 = 0;
};

static_assert(sizeof(SplitVRowDesc) == 64, "SplitVRowDesc must be 64 bytes");
static_assert(alignof(SplitVRowDesc) == 16, "SplitVRowDesc must be 16-byte aligned");

struct alignas(8) SplitVCand {
    uint32_t ord_u = 0;   // greedy: raw IEEE-754 float bits; sampled/verify: ordered_float(logit)
    int32_t id = 0;       // vocab id in [0, n_vocab), or n_vocab sentinel for greedy -Inf/NaN
};

static_assert(sizeof(SplitVCand) == 8, "SplitVCand must be 8 bytes");

struct SplitVPlan {
    int n_rows = 0;
    int n_vocab = 0;
    int n_slices = 0;
    size_t rows_off = 0;
    size_t cand_off = 0;
    size_t cnt_off = 0;
    size_t total_scratch_bytes = 0;
    bool valid = false;
};

inline constexpr size_t splitv_align_up(size_t n, size_t a = 256u) {
    return (n + (a - 1u)) & ~(a - 1u);
}

// Disjoint contiguous vocab partition [v_beg, v_end) for slice sv in [0, n_slices).
// Interior boundaries are aligned to 4 floats (16 B) whenever n_vocab >= 4 * n_slices.
inline void splitv_slice_bounds(int sv, int n_slices, int n_vocab, int& v_beg, int& v_end) {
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

inline size_t splitv_scratch_bytes_for(int n_rows, int n_slices,
                                       size_t* out_cand_off = nullptr,
                                       size_t* out_cnt_off = nullptr) {
    const size_t rows_b = splitv_align_up((size_t)n_rows * sizeof(SplitVRowDesc), 256u);
    const size_t slots = (size_t)n_rows * (size_t)n_slices;
    const size_t cand_b = splitv_align_up(slots * (size_t)kSplitVKMax * sizeof(SplitVCand), 256u);
    const size_t cnt_b = splitv_align_up(slots * sizeof(uint32_t), 256u);
    if (out_cand_off != nullptr) *out_cand_off = rows_b;
    if (out_cnt_off != nullptr) *out_cnt_off = rows_b + cand_b;
    return rows_b + cand_b + cnt_b;
}

// Plan Split-V grid (S_v, n_rows) so S_v * n_rows >= sm_count (80 on Volta GV100) while
// strictly fitting inside the caller's existing idle device scratch buffer (+0 B GPU VRAM).
inline SplitVPlan plan_splitv(int n_rows, int n_vocab, int sm_count,
                              size_t scratch_bytes, int forced_slices = 0) {
    SplitVPlan p{};
    if (n_rows <= 0 || n_rows > kSplitVMaxRows || n_vocab <= 0) return p;

    const int eff_sm = (sm_count > 0) ? sm_count : 80;
    int sv = 1;
    if (forced_slices > 0) {
        sv = std::min({forced_slices, kSplitVMaxSlices, n_vocab});
    } else {
        const int target_sv = (eff_sm + n_rows - 1) / n_rows;
        const int max_sv_vocab = (n_vocab >= 256) ? (n_vocab / 256) : 1;
        sv = std::clamp(target_sv, 1, std::min(kSplitVMaxSlices, max_sv_vocab));
    }

    // Shrink S_v if needed so the entire layout fits strictly within scratch_bytes.
    while (sv > 1 && splitv_scratch_bytes_for(n_rows, sv) > scratch_bytes) {
        --sv;
    }

    size_t cand_off = 0, cnt_off = 0;
    const size_t total_b = splitv_scratch_bytes_for(n_rows, sv, &cand_off, &cnt_off);
    if (total_b > scratch_bytes) return p;

    p.n_rows = n_rows;
    p.n_vocab = n_vocab;
    p.n_slices = sv;
    p.rows_off = 0;
    p.cand_off = cand_off;
    p.cnt_off = cnt_off;
    p.total_scratch_bytes = total_b;
    p.valid = true;
    return p;
}

// ---------------------------------------------------------------------------
// Bit-exact pure-CPU primitives (matching vendor/sampler.cu instruction-for-instruction)
// ---------------------------------------------------------------------------

inline uint32_t host_float_as_uint(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

inline float host_uint_as_float(uint32_t u) {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

// Order-preserving uint32 key: NaN -> 0u (below -Inf), -0.0f normalized to +0.0f.
inline uint32_t host_ordered_float(float x) {
    uint32_t b = host_float_as_uint(x);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0u;
    if (b == 0x80000000u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

inline uint32_t host_umulhi(uint32_t a, uint32_t b) {
    return (uint32_t)(((uint64_t)a * (uint64_t)b) >> 32);
}

inline float host_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t)counter;
    uint32_t c1 = (uint32_t)(counter >> 32);
    uint32_t c2 = (uint32_t)seed;
    uint32_t c3 = (uint32_t)(seed >> 32);
    for (int i = 0; i < 10; ++i) {
        const uint32_t hi0 = host_umulhi(0x9E3779B9u, c0);
        const uint32_t hi1 = host_umulhi(0xBB67AE85u, c2);
        const uint32_t lo0 = 0x9E3779B9u * c0;
        const uint32_t lo1 = 0xBB67AE85u * c2;
        const uint32_t n0 = hi1 ^ c1 ^ (uint32_t)i;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ c3 ^ 0u;
        const uint32_t n3 = lo0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
    }
    return (float)(c0 >> 8) * (1.0f / 16777216.0f);
}

struct HostSpecList {
    int n = 0;
    int ids[kSplitVKMax] = {};
    double p[kSplitVKMax] = {};
};

inline int host_finish_sampled_or_verify(const int* sel_ids, const float* sel_logit, int k,
                                         const SplitVRowDesc& row, const HostSpecList* specq) {
    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) mx = std::fmax(mx, sel_logit[i]);
    if (row.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double)sel_logit[i] - (double)mx);
        double cum = 0.0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double)sel_logit[i] - (double)mx) / sum;
            if (cum >= (double)row.top_p) {
                cut = i + 1;
                break;
            }
        }
        const int mk = row.min_keep > 0 ? row.min_keep : 1;
        if (cut < mk) cut = mk < k ? mk : k;
        n_keep = cut;
    }
    if (row.min_p > 0.0f) {
        const float thresh = sel_logit[0] + std::log(row.min_p);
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
    for (int i = 1; i < n_keep; ++i) smx = std::fmax(smx, sel_logit[i] * inv_t);
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        sum += std::exp((double)(sel_logit[i] * inv_t) - (double)smx);
    }

    if (row.mode != kSplitVModeVerify) {
        const float u = host_philox_uniform(row.seed, row.counter);
        double cum = 0.0;
        int pick = sel_ids[n_keep - 1];
        for (int i = 0; i < n_keep; ++i) {
            cum += std::exp((double)(sel_logit[i] * inv_t) - (double)smx) / sum;
            if ((double)u < cum) {
                pick = sel_ids[i];
                break;
            }
        }
        return pick;
    }

    double w[kSplitVKMax];
    for (int i = 0; i < n_keep; ++i) {
        w[i] = std::exp((double)(sel_logit[i] * inv_t) - (double)smx) / sum;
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
    const HostSpecList* q = use_specq ? (specq + row.specq_idx) : nullptr;
    const int qn = use_specq ? std::min(q->n, kSplitVKMax) : 1;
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
        pick = draw_w(host_philox_uniform(row.seed, row.counter));
    } else if ((double)host_philox_uniform(row.seed ^ kSpecAcceptKey, row.counter) * qd < pd) {
        pick = d;
    } else {
        double r[kSplitVKMax];
        double z = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            const double x = w[i] - qof(sel_ids[i]);
            r[i] = x > 0.0 ? x : 0.0;
            z += r[i];
        }
        const float u = host_philox_uniform(row.seed ^ kSpecResidKey, row.counter);
        if (z > 0.0) {
            double cum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                if (r[i] <= 0.0) continue;
                pick = sel_ids[i];
                cum += r[i] / z;
                if ((double)u < cum) break;
            }
        } else {
            pick = draw_w(u);
        }
    }
    return pick;
}

// Single-pass reference matching vendor/sampler.cu (sampler_greedy_kernel + sampler_kernel<0,2>).
inline int cpu_sample_ref_row(const float* logits, int n_vocab,
                              const SplitVRowDesc& row, const HostSpecList* specq = nullptr) {
    const float* l = logits + (size_t)row.logit_row * (size_t)n_vocab;
    // Mandatory SGLang#61033 guard: greedy rows always run raw-FP32 argmax before any softmax.
    if (row.mode == kSplitVModeGreedy || !(row.temperature > 0.0f)) {
        float bv = host_uint_as_float(0xff800000u);   // -Inf
        int best = n_vocab;
        for (int v = 0; v < n_vocab; ++v) {
            const float s = l[v];
            if (s > bv) {
                bv = s;
                best = v;
            }
        }
        return (best < n_vocab) ? best : 0;
    }

    int k = (row.top_k > 0 && row.top_k < kSplitVKMax) ? row.top_k : kSplitVKMax;
    if (k > n_vocab) k = n_vocab;

    std::vector<int> idx((size_t)n_vocab);
    for (int v = 0; v < n_vocab; ++v) idx[(size_t)v] = v;
    auto better = [&](int a, int b) {
        const uint32_t ua = host_ordered_float(l[a]);
        const uint32_t ub = host_ordered_float(l[b]);
        if (ua != ub) return ua > ub;
        return a < b;
    };
    if (k < n_vocab) {
        std::nth_element(idx.begin(), idx.begin() + (k - 1), idx.end(), better);
    }
    std::sort(idx.begin(), idx.begin() + k, better);

    int sel_ids[kSplitVKMax];
    float sel_logit[kSplitVKMax];
    for (int i = 0; i < k; ++i) {
        sel_ids[i] = idx[(size_t)i];
        sel_logit[i] = l[sel_ids[i]];
    }
    return host_finish_sampled_or_verify(sel_ids, sel_logit, k, row, specq);
}

// Exact CPU twin of Stage-1 + Stage-2 coarse-histogram / radix-select Split-V algorithm.
inline void host_topk_extract_exact(const SplitVCand* in_cands, int n_in, int k,
                                    SplitVCand* out_sorted, int& out_n) {
    out_n = std::min(k, n_in);
    if (out_n <= 0) return;

    // Fast path when total input fits within kSplitVCoarseCap (1024).
    if (n_in <= kSplitVCoarseCap) {
        for (int i = 0; i < n_in; ++i) {
            const uint32_t ui = in_cands[i].ord_u;
            const int32_t ii = in_cands[i].id;
            int r = 0;
            for (int j = 0; j < n_in && r < out_n; ++j) {
                const uint32_t uj = in_cands[j].ord_u;
                r += (uj > ui || (uj == ui && in_cands[j].id < ii)) ? 1 : 0;
            }
            if (r < out_n) out_sorted[r] = {ui, ii};
        }
        return;
    }

    // 10-bit coarse histogram fast path (mirrors GPU Stage 1 / Stage 2).
    uint32_t coarse[kSplitVCoarseBins] = {};
    for (int i = 0; i < n_in; ++i) {
        ++coarse[in_cands[i].ord_u >> 22];
    }
    uint32_t above = 0;
    int bin = 0;
    for (int b = kSplitVCoarseBins - 1; b >= 0; --b) {
        above += coarse[b];
        if (above >= (uint32_t)out_n) {
            bin = b;
            break;
        }
    }
    if (above <= (uint32_t)kSplitVCoarseCap) {
        SplitVCand ccand[kSplitVCoarseCap];
        int nc = 0;
        for (int i = 0; i < n_in; ++i) {
            if ((int)(in_cands[i].ord_u >> 22) >= bin && nc < kSplitVCoarseCap) {
                ccand[nc++] = in_cands[i];
            }
        }
        for (int i = 0; i < nc; ++i) {
            const uint32_t ui = ccand[i].ord_u;
            const int32_t ii = ccand[i].id;
            int r = 0;
            for (int j = 0; j < nc && r < out_n; ++j) {
                const uint32_t uj = ccand[j].ord_u;
                r += (uj > ui || (uj == ui && ccand[j].id < ii)) ? 1 : 0;
            }
            if (r < out_n) out_sorted[r] = {ui, ii};
        }
        return;
    }

    // Exact 4-byte MSB-to-LSB radix select fallback (assumes ties appear in ascending id order).
    uint32_t prefix = 0u;
    uint32_t mask = 0u;
    uint32_t rem = (uint32_t)out_n;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        uint32_t hist[256] = {};
        for (int i = 0; i < n_in; ++i) {
            const uint32_t u = in_cands[i].ord_u;
            if ((u & mask) == prefix) ++hist[(u >> shift) & 255u];
        }
        uint32_t cum = 0u;
        int d = 255;
        for (; d > 0; --d) {
            if (cum + hist[d] >= rem) break;
            cum += hist[d];
        }
        rem -= cum;
        prefix |= ((uint32_t)d << shift);
        mask |= (255u << shift);
    }
    const uint32_t T = prefix;
    const uint32_t need = rem;
    SplitVCand cand[kSplitVKMax];
    int nc = 0;
    for (int i = 0; i < n_in; ++i) {
        if (in_cands[i].ord_u > T && nc < kSplitVKMax) {
            cand[nc++] = in_cands[i];
        }
    }
    uint32_t took = 0;
    for (int i = 0; i < n_in && took < need; ++i) {
        if (in_cands[i].ord_u == T && nc < kSplitVKMax) {
            cand[nc++] = in_cands[i];
            ++took;
        }
    }
    for (int i = 0; i < out_n; ++i) {
        const uint32_t ui = cand[i].ord_u;
        const int32_t ii = cand[i].id;
        int r = 0;
        for (int j = 0; j < out_n; ++j) {
            const uint32_t uj = cand[j].ord_u;
            r += (uj > ui || (uj == ui && cand[j].id < ii)) ? 1 : 0;
        }
        out_sorted[r] = {ui, ii};
    }
}

inline bool cpu_sample_splitv_batch(const float* logits, int n_vocab,
                                    const SplitVRowDesc* rows, int n_rows,
                                    int n_slices, const HostSpecList* specq, int* out) {
    if (logits == nullptr || rows == nullptr || out == nullptr ||
        n_vocab <= 0 || n_rows <= 0 || n_rows > kSplitVMaxRows ||
        n_slices <= 0 || n_slices > kSplitVMaxSlices || n_slices > n_vocab) {
        return false;
    }

    const size_t total_slots = (size_t)n_rows * (size_t)n_slices;
    std::vector<SplitVCand> stage1_cands(total_slots * (size_t)kSplitVKMax);
    std::vector<uint32_t> stage1_cnt(total_slots, 0u);

    // Stage 1: grid = (n_slices, n_rows)
    std::vector<SplitVCand> slice_buf;
    for (int r = 0; r < n_rows; ++r) {
        const SplitVRowDesc& row = rows[r];
        const float* l = logits + (size_t)row.logit_row * (size_t)n_vocab;
        const bool is_greedy = (row.mode == kSplitVModeGreedy || !(row.temperature > 0.0f));
        int k = (row.top_k > 0 && row.top_k < kSplitVKMax) ? row.top_k : kSplitVKMax;
        if (k > n_vocab) k = n_vocab;

        for (int sv = 0; sv < n_slices; ++sv) {
            int v_beg = 0, v_end = 0;
            splitv_slice_bounds(sv, n_slices, n_vocab, v_beg, v_end);
            const size_t slot = (size_t)r * (size_t)n_slices + (size_t)sv;
            SplitVCand* dst = stage1_cands.data() + slot * (size_t)kSplitVKMax;

            if (is_greedy) {
                float bv = host_uint_as_float(0xff800000u);   // -Inf
                int best = n_vocab;
                for (int v = v_beg; v < v_end; ++v) {
                    const float s = l[v];
                    if (s > bv) {
                        bv = s;
                        best = v;
                    }
                }
                dst[0] = {host_float_as_uint(bv), best};
                stage1_cnt[slot] = 1u;
            } else {
                const int slen = v_end - v_beg;
                slice_buf.resize((size_t)slen);
                for (int v = v_beg; v < v_end; ++v) {
                    slice_buf[(size_t)(v - v_beg)] = {host_ordered_float(l[v]), v};
                }
                int out_n = 0;
                host_topk_extract_exact(slice_buf.data(), slen, k, dst, out_n);
                stage1_cnt[slot] = (uint32_t)out_n;
            }
        }
    }

    // Stage 2: grid = (n_rows)
    std::vector<SplitVCand> merged_in;
    for (int r = 0; r < n_rows; ++r) {
        const SplitVRowDesc& row = rows[r];
        const float* l = logits + (size_t)row.logit_row * (size_t)n_vocab;
        const bool is_greedy = (row.mode == kSplitVModeGreedy || !(row.temperature > 0.0f));
        const size_t row_slot0 = (size_t)r * (size_t)n_slices;

        if (is_greedy) {
            float bv = host_uint_as_float(0xff800000u);   // -Inf
            int best = n_vocab;
            for (int sv = 0; sv < n_slices; ++sv) {
                const SplitVCand c = stage1_cands[(row_slot0 + (size_t)sv) * (size_t)kSplitVKMax];
                const float ov = host_uint_as_float(c.ord_u);
                const int oi = c.id;
                if (ov > bv || (ov == bv && oi < best)) {
                    bv = ov;
                    best = oi;
                }
            }
            out[row.out_idx] = (best < n_vocab) ? best : 0;
            continue;
        }

        int k = (row.top_k > 0 && row.top_k < kSplitVKMax) ? row.top_k : kSplitVKMax;
        if (k > n_vocab) k = n_vocab;

        merged_in.clear();
        for (int sv = 0; sv < n_slices; ++sv) {
            const size_t slot = row_slot0 + (size_t)sv;
            const uint32_t cnt = stage1_cnt[slot];
            const SplitVCand* src = stage1_cands.data() + slot * (size_t)kSplitVKMax;
            for (uint32_t j = 0; j < cnt; ++j) merged_in.push_back(src[j]);
        }

        SplitVCand top_cands[kSplitVKMax];
        int top_n = 0;
        host_topk_extract_exact(merged_in.data(), (int)merged_in.size(), k, top_cands, top_n);

        int sel_ids[kSplitVKMax];
        float sel_logit[kSplitVKMax];
        for (int i = 0; i < top_n; ++i) {
            sel_ids[i] = top_cands[i].id;
            sel_logit[i] = l[sel_ids[i]];
        }
        out[row.out_idx] = host_finish_sampled_or_verify(sel_ids, sel_logit, top_n, row, specq);
    }
    return true;
}

}   // namespace strata::ds4::s69
