// Cleanroom Wave S68-A Prefill Optimization Helpers:
//   - S68-A1 (DS4_PREFILL_STAGE_CKV=1): Temporary HBM2 c_KV stage-in inside d.tail slack
//     during forward_chunks / forward_chunks_batch for HiSparse-spilled slots (0-ULP, +0 B permanent VRAM).
//   - S68-A2a (DS4_PREFILL_2PASS_WAVEFRONT=1): Deadlock-free 2-pass wavefront chunk scheduling
//     in run_dev_chunks using 4 host-pinned handoff slots/pass (+0 B GPU VRAM).
//   - S68-A2b (DS4_PREFILL_BATCH_MAX=8): Chunk-level multi-request coalesced forward_chunks_batch
//     sharing one borrow_begin/borrow_end and pipelined wavefront via Run::seq_id[k].
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::ds4::s68 {

constexpr int kMaxBatchSnapItems = 8;     // matches Model::Impl kSnapN == 8
constexpr int kMaxWavefrontGroups = 4;    // up to 4 TP groups x 2 passes (8 stages)

inline size_t align256(size_t n) {
    return (n + 255u) & ~size_t{255u};
}

inline int env_int_or(const char* name, int def) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return def;
    return std::atoi(v);
}

inline bool prefill_stage_ckv_enabled() {
    static const bool on = env_int_or("DS4_PREFILL_STAGE_CKV", 1) != 0;
    return on;
}

inline size_t prefill_stage_ckv_max_bytes() {
    static const size_t cap = []() -> size_t {
        const int mb = std::clamp(env_int_or("DS4_PREFILL_STAGE_CKV_MAX_MB", 256), 0, 2048);
        return (size_t) mb << 20;
    }();
    return cap;
}

inline bool prefill_2pass_wavefront_enabled() {
    static const bool on = env_int_or("DS4_PREFILL_2PASS_WAVEFRONT", 1) != 0;
    return on;
}

inline int prefill_batch_max() {
    static const int v = std::clamp(env_int_or("DS4_PREFILL_BATCH_MAX", 8), 0, kMaxBatchSnapItems);
    return v;
}

inline size_t prefill_batch_max_tok() {
    static const size_t v = (size_t) std::clamp(env_int_or("DS4_PREFILL_BATCH_MAX_TOK", 32768), 4096, 131072);
    return v;
}

// =========================================================================
// S68-A1: Temporary HBM2 c_KV Stage-In Budget & Yield-Safe Writeback Math
// =========================================================================

struct CkvStageBufReq {
    int seq = 0;
    int src_idx = 0;
    int dev_idx = 0;
    int ratio = 1;
    int64_t pfx_rows = 0;
    int64_t old_pos = 0;
    int64_t n_tok = 0;
    int64_t cap_rows = 0;
    size_t row_bytes = 0;
    size_t host_bytes = 0;
};

struct CkvStageBufPlan {
    int seq = 0;
    int src_idx = 0;
    int dev_idx = 0;
    int ratio = 1;
    int64_t pfx_rows = 0;
    int64_t old_pos = 0;
    int64_t old_rows = 0;
    int64_t need_rows = 0;
    size_t row_bytes = 0;
    size_t stage_off = 0;     // byte offset within device's extra_borrow region
    size_t stage_bytes = 0;   // aligned byte reservation
    size_t copy_in_bytes = 0; // old_rows * row_bytes
};

struct CkvStagePlan {
    std::vector<size_t> extra_borrow_bytes; // [n_devs], 256-aligned
    std::vector<CkvStageBufPlan> bufs;
    std::vector<int> staged_seqs;
    std::vector<int> skipped_seqs;
};

inline int64_t ckv_suffix_rows_at(int64_t pos, int ratio, int64_t pfx_rows) {
    if (ratio <= 0 || pos <= 0) return 0;
    const int64_t r = pos / (int64_t) ratio;
    return r > pfx_rows ? (r - pfx_rows) : 0;
}

// Computes exact byte range to write back to host_spill after forward_chunks finishes `took` tokens.
// Returns {byte_offset, byte_len}; byte_len == 0 when nothing new was written (e.g., cancelled or took == 0).
inline std::pair<size_t, size_t> ckv_writeback_range(
    int64_t old_pos, int64_t took, int ratio, int64_t pfx_rows,
    int64_t staged_rows, size_t row_bytes, size_t host_bytes) {
    if (took <= 0 || ratio <= 0 || row_bytes == 0) return {0u, 0u};
    const int64_t old_r = ckv_suffix_rows_at(old_pos, ratio, pfx_rows);
    int64_t end_r = ckv_suffix_rows_at(old_pos + took, ratio, pfx_rows);
    if (staged_rows >= 0 && end_r > staged_rows) end_r = staged_rows;
    if (end_r <= old_r) return {0u, 0u};
    const size_t off = (size_t) old_r * row_bytes;
    size_t len = (size_t) (end_r - old_r) * row_bytes;
    if (off >= host_bytes) return {0u, 0u};
    if (off + len > host_bytes) len = host_bytes - off;
    return {off, len};
}

// Atomically admits sequences in order into each device's available d.tail headroom.
// All buffers belonging to a given sequence must fit on every owner device; otherwise that sequence
// stays on host_spill cleanly without blocking other sequences or failing borrow_begin.
inline CkvStagePlan plan_ckv_stage_in(
    int n_devs,
    const std::vector<size_t>& base_borrow_need,
    const std::vector<size_t>& tail_bytes,
    const std::vector<size_t>& tail_bak_cap,
    size_t max_stage_bytes_per_dev,
    const std::vector<CkvStageBufReq>& reqs) {
    CkvStagePlan out;
    if (n_devs <= 0 || max_stage_bytes_per_dev == 0 || reqs.empty()) {
        out.extra_borrow_bytes.assign((size_t) std::max(0, n_devs), 0u);
        return out;
    }
    out.extra_borrow_bytes.assign((size_t) n_devs, 0u);

    // Compute per-device slack available above base_borrow_need (preserving 256B alignment guard and tail_bak cap).
    std::vector<size_t> dev_cap((size_t) n_devs, 0u);
    for (int di = 0; di < n_devs; ++di) {
        const size_t need = (size_t) di < base_borrow_need.size() ? base_borrow_need[(size_t) di] : 0u;
        const size_t tb = (size_t) di < tail_bytes.size() ? tail_bytes[(size_t) di] : 0u;
        const size_t bak = (size_t) di < tail_bak_cap.size() ? tail_bak_cap[(size_t) di] : 0u;
        if (tb <= need + 512u) continue;
        size_t slack = (tb - need - 512u) & ~size_t{255u};
        if (bak > 0u) {
            if (bak <= need + 256u) slack = 0u;
            else slack = std::min(slack, (bak - need - 256u) & ~size_t{255u});
        }
        dev_cap[(size_t) di] = std::min(slack, max_stage_bytes_per_dev & ~size_t{255u});
    }

    // Preserve first-seen sequence order.
    std::vector<int> seq_order;
    std::unordered_set<int> seen_seq;
    for (const auto& r : reqs) {
        if (seen_seq.insert(r.seq).second) seq_order.push_back(r.seq);
    }

    for (int s : seq_order) {
        std::vector<size_t> add_dev((size_t) n_devs, 0u);
        std::vector<CkvStageBufPlan> cand;
        bool valid = true;
        for (const auto& r : reqs) {
            if (r.seq != s) continue;
            if (r.dev_idx < 0 || r.dev_idx >= n_devs || r.ratio <= 0 || r.row_bytes == 0) {
                valid = false;
                break;
            }
            const int64_t old_r = ckv_suffix_rows_at(r.old_pos, r.ratio, r.pfx_rows);
            int64_t need_r = ckv_suffix_rows_at(r.old_pos + r.n_tok, r.ratio, r.pfx_rows);
            if (need_r < old_r) need_r = old_r;
            // +2 guard rows for partial compressor boundary, clamped to cap_rows / host_bytes.
            int64_t alloc_r = need_r + 2;
            if (r.cap_rows > 0 && alloc_r > r.cap_rows) alloc_r = r.cap_rows;
            const int64_t host_max_r = (int64_t) (r.host_bytes / r.row_bytes);
            if (need_r > host_max_r) {
                valid = false;
                break;
            }
            if (alloc_r > host_max_r) alloc_r = host_max_r;
            if (alloc_r <= 0) continue;

            const size_t sb = align256((size_t) alloc_r * r.row_bytes);
            CkvStageBufPlan bp;
            bp.seq = r.seq;
            bp.src_idx = r.src_idx;
            bp.dev_idx = r.dev_idx;
            bp.ratio = r.ratio;
            bp.pfx_rows = r.pfx_rows;
            bp.old_pos = r.old_pos;
            bp.old_rows = old_r;
            bp.need_rows = alloc_r;
            bp.row_bytes = r.row_bytes;
            bp.stage_off = out.extra_borrow_bytes[(size_t) r.dev_idx] + add_dev[(size_t) r.dev_idx];
            bp.stage_bytes = sb;
            bp.copy_in_bytes = (size_t) old_r * r.row_bytes;
            add_dev[(size_t) r.dev_idx] += sb;
            cand.push_back(bp);
        }
        if (valid && !cand.empty()) {
            for (int di = 0; di < n_devs; ++di) {
                if (out.extra_borrow_bytes[(size_t) di] + add_dev[(size_t) di] > dev_cap[(size_t) di]) {
                    valid = false;
                    break;
                }
            }
        }
        if (valid && !cand.empty()) {
            for (int di = 0; di < n_devs; ++di) out.extra_borrow_bytes[(size_t) di] += add_dev[(size_t) di];
            out.bufs.insert(out.bufs.end(), cand.begin(), cand.end());
            out.staged_seqs.push_back(s);
        } else {
            out.skipped_seqs.push_back(s);
        }
    }
    return out;
}

// =========================================================================
// S68-A2a: Deadlock-Free 2-Pass Wavefront Chunk Scheduling
// =========================================================================

struct WaveStep {
    int k = 0;
    int pass = -1; // -1 = legacy all-passes for chunk k; 0 = Pass 0 only; 1 = Pass 1 only
};

inline int chunk_hand_slots_for(int max_passes, int n_groups, bool wf_enabled) {
    if (wf_enabled && max_passes == 2 && n_groups >= 2 && n_groups <= kMaxWavefrontGroups) {
        return n_groups;
    }
    return 2;
}

inline bool should_use_2pass_wavefront(
    bool wf_enabled,
    int max_passes,
    int n_groups,
    int nk,
    int hand_slots,
    bool layer_major,
    bool logits_all,
    bool dump_active,
    bool has_pass1_engram = false) {
    return wf_enabled &&
           max_passes == 2 &&
           n_groups >= 2 &&
           n_groups <= kMaxWavefrontGroups &&
           nk >= 2 &&
           hand_slots >= n_groups &&
           !layer_major &&
           !logits_all &&
           !dump_active &&
           !has_pass1_engram;
}


// Generates the identical deterministic (k, pass) schedule executed by every GPU worker thread.
// When depth > 0 (depth == n_groups <= hand_slots):
//   Warm-up fill: (0, P0), ..., (min(depth, nk) - 1, P0)
//   Steady state: for k = 0..nk-1: (k, P1), then (k + depth, P0) if k + depth < nk.
// When depth <= 0: legacy chunk-major (0, -1), ..., (nk - 1, -1).
inline std::vector<WaveStep> build_2pass_wavefront_steps(int nk, int depth) {
    std::vector<WaveStep> steps;
    if (nk <= 0) return steps;
    if (depth <= 0) {
        steps.reserve((size_t) nk);
        for (int k = 0; k < nk; ++k) steps.push_back({k, -1});
        return steps;
    }
    steps.reserve((size_t) nk * 2u);
    const int fill = std::min(nk, depth);
    for (int k = 0; k < fill; ++k) steps.push_back({k, 0});
    for (int k = 0; k < nk; ++k) {
        steps.push_back({k, 1});
        if (k + depth < nk) steps.push_back({k + depth, 0});
    }
    return steps;
}

// Verifies strict monotonicity and zero duplicate/re-drain for yoco_defer `yoco_kd`
// under 2-pass wavefront across arbitrary mixed short+long batches (`runs_p1[k]`).
inline bool verify_yoco_kd_monotonic(int W, int nk, const std::vector<bool>& runs_p1) {
    if (W < 2 || nk <= 0 || (int) runs_p1.size() != nk) return false;
    const auto steps = build_2pass_wavefront_steps(nk, W);
    int yoco_kd = 0;
    std::vector<int> drain_count((size_t) nk, 0);
    auto drain_to = [&](int limit_k) {
        if (limit_k < yoco_kd) return; // monotonic: never rewinds!
        while (yoco_kd < limit_k && yoco_kd < nk) {
            ++drain_count[(size_t) yoco_kd];
            ++yoco_kd;
        }
    };
    for (const auto& st : steps) {
        const int prev_kd = yoco_kd;
        if (st.pass == 0 && !runs_p1[(size_t) st.k]) {
            drain_to(st.k + 1);
        } else if (st.pass == 1 && runs_p1[(size_t) st.k]) {
            drain_to(st.k + 1);
        }
        if (yoco_kd < prev_kd) return false;
    }
    drain_to(nk);
    if (yoco_kd != nk) return false;
    for (int c : drain_count)
        if (c != 1) return false;
    return true;
}

// Discrete-event deadlock & ordering verifier for the 2-pass wavefront protocol across W groups
// with `hand_slots` ring buffers per pass exit and arbitrary per-chunk Pass-1 skip mask (`runs_p1[k]`).
// Returns true iff every group finishes all steps with zero deadlock and strict ascending k per pass.
inline bool verify_2pass_wavefront_protocol(
    int W,
    int nk,
    int hand_slots,
    const std::vector<bool>& runs_p1) {
    if (W < 2 || nk <= 0 || hand_slots < W || (int) runs_p1.size() != nk) return false;
    const auto steps = build_2pass_wavefront_steps(nk, W);
    // Handoff buffers: producer group g, pass p -> slot s = k % hand_slots.
    // state[g][p][s] holds the chunk k currently occupying slot (or -1 if free/acked).
    // Producer must see slot free (-1) before writing; consumer must see slot == k before reading & freeing.
    std::vector<std::vector<std::vector<int>>> buf(
        (size_t) W, std::vector<std::vector<int>>(2, std::vector<int>((size_t) hand_slots, -1)));
    std::vector<size_t> pc((size_t) W, 0u);
    std::vector<int> last_k_p0((size_t) W, -1);
    std::vector<int> last_k_p1((size_t) W, -1);

    for (;;) {
        bool all_done = true;
        bool progressed = false;
        for (int g = 0; g < W; ++g) {
            if (pc[(size_t) g] >= steps.size()) continue;
            all_done = false;
            const WaveStep st = steps[pc[(size_t) g]];
            if (st.pass == 1 && !runs_p1[(size_t) st.k]) {
                ++pc[(size_t) g];
                progressed = true;
                continue;
            }
            const int slot = st.k % hand_slots;
            // Check input availability (all except G0 Pass 0).
            const bool need_in = !(g == 0 && st.pass == 0);
            const int prev_g = (g == 0) ? (W - 1) : (g - 1);
            const int prev_p = (g == 0) ? 0 : st.pass;
            if (need_in && buf[(size_t) prev_g][(size_t) prev_p][(size_t) slot] != st.k) {
                continue;
            }
            // Check output slot free (all except last stage G_{W-1} Pass 1, or G_{W-1} Pass 0 when !runs_p1[k]).
            const bool need_out = (st.pass == 0)
                                      ? (g < W - 1 || runs_p1[(size_t) st.k])
                                      : (g < W - 1);
            if (need_out && buf[(size_t) g][(size_t) st.pass][(size_t) slot] != -1) {
                continue;
            }
            // Enforce strict causal ascending k order per pass.
            int& prev_done = (st.pass == 0) ? last_k_p0[(size_t) g] : last_k_p1[(size_t) g];
            if (st.k <= prev_done) return false;
            prev_done = st.k;
            // Execute step: consume input (ack), produce output (put).
            if (need_in) buf[(size_t) prev_g][(size_t) prev_p][(size_t) slot] = -1;
            if (need_out) buf[(size_t) g][(size_t) st.pass][(size_t) slot] = st.k;
            ++pc[(size_t) g];
            progressed = true;
        }
        if (all_done) return true;
        if (!progressed) return false; // deadlock!
    }
}

// =========================================================================
// S68-A2b: Chunk-Level Multi-Request Coalesced Prefill Planner
// =========================================================================

struct BatchCand {
    int seq = -1;
    size_t rem = 0;
    size_t piece_cap = 0;
    bool eligible = false; // !done && reading && text-only && no interior cuts && rem >= flow_min
};

// Selects up to `max_items` (>= 2) eligible prompts with unique seq IDs and total tokens <= max_tok.
// Returns candidate indices in priority order; returns empty vector if fewer than 2 qualify.
inline std::vector<size_t> select_batch_prefill_indices(
    const std::vector<BatchCand>& cands,
    int max_items,
    size_t max_tok,
    size_t flow_min) {
    std::vector<size_t> picked;
    const int cap = std::min(max_items, kMaxBatchSnapItems);
    if (cap < 2 || cands.size() < 2) return picked;
    std::unordered_set<int> used_seqs;
    size_t sum_tok = 0;
    for (size_t i = 0; i < cands.size() && (int) picked.size() < cap; ++i) {
        const BatchCand& c = cands[i];
        if (!c.eligible || c.seq < 0 || c.rem < std::max<size_t>(2u, flow_min)) continue;
        if (c.piece_cap > 0 && c.rem > c.piece_cap) continue;
        if (!used_seqs.insert(c.seq).second) continue;
        if (!picked.empty() && sum_tok + c.rem > max_tok) continue;
        picked.push_back(i);
        sum_tok += c.rem;
    }
    if (picked.size() < 2) picked.clear();
    return picked;
}

struct BatchItemSpec {
    int seq = 0;
    int64_t pos0 = 0;
    int n = 0;
};

struct BatchChunkDesc {
    int item_idx = 0;
    int seq = 0;
    int rel_k = 0;       // 0..item_nc-1
    int item_per = 0;    // item's chunk stride (for YocoCone)
    int64_t p0 = 0;
    int T = 0;
    bool item_last = false;
};

struct BatchChunkPlan {
    int eff_chunk = 0;
    int max_per = 0;
    std::vector<BatchChunkDesc> chunks;
    std::vector<int> item_nc;
    std::vector<int> item_per;
};

// Chooses eff_chunk (preferring full `chunk` when batch already produces >= n_groups chunks and
// full chunk fits; otherwise `sub2p`) and partitions all batch items cleanly.
inline BatchChunkPlan plan_batch_prefill_chunks(
    const std::vector<BatchItemSpec>& items,
    int chunk,
    int sub2p,
    int max_passes,
    int n_groups,
    bool prefer_full_chunk) {
    BatchChunkPlan pl;
    if (items.empty() || chunk <= 0) return pl;

    int total_nc_full = 0;
    for (const auto& it : items) {
        if (it.n > 0) total_nc_full += (it.n + chunk - 1) / chunk;
    }
    const bool use_sub = (max_passes > 1 && sub2p >= 512 && sub2p < chunk) &&
                         (!prefer_full_chunk || total_nc_full < std::max(2, n_groups));
    pl.eff_chunk = use_sub ? sub2p : chunk;
    pl.item_nc.assign(items.size(), 0);
    pl.item_per.assign(items.size(), 0);

    for (size_t bi = 0; bi < items.size(); ++bi) {
        const int n = items[bi].n;
        if (n <= 0) continue;
        const int nc = (n + pl.eff_chunk - 1) / pl.eff_chunk;
        const int per = (n + nc - 1) / nc;
        pl.item_nc[bi] = nc;
        pl.item_per[bi] = per;
        pl.max_per = std::max(pl.max_per, per);
        int rel_k = 0;
        for (int x = 0; x < n; x += per, ++rel_k) {
            const int T = std::min(per, n - x);
            BatchChunkDesc cd;
            cd.item_idx = (int) bi;
            cd.seq = items[bi].seq;
            cd.rel_k = rel_k;
            cd.item_per = per;
            cd.p0 = items[bi].pos0 + x;
            cd.T = T;
            cd.item_last = (x + T == n);
            pl.chunks.push_back(cd);
        }
    }
    return pl;
}

// Computes exact per-item fed token counts when execution yields/stops at chunk `halt_k`.
inline std::vector<int> compute_batch_fed_counts(
    size_t n_items,
    const std::vector<BatchChunkDesc>& chunks,
    int halt_k) {
    std::vector<int> fed(n_items, 0);
    const int lim = std::min<int>((int) chunks.size(), std::max(0, halt_k));
    for (int k = 0; k < lim; ++k) {
        const int bi = chunks[(size_t) k].item_idx;
        if (bi >= 0 && (size_t) bi < n_items) fed[(size_t) bi] += chunks[(size_t) k].T;
    }
    return fed;
}

} // namespace strata::ds4::s68
