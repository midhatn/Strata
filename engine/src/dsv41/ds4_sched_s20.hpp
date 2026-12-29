// Cleanroom Wave S20 Track 4 helpers:
//   - S20-A: Hybrid selective REST-exits-DSpark + EMA D-cut batched spec (DS4_PIPE_SPEC_HYBRID=1)
//   - S20-B: DS4_FULL_STAGE_GRAPH d_targets tap inclusion (DS4_FSG_TAPS) & multi-slot
//            wp.nrow > 0 stage-graph replay policy (DS4_FSG_MULTI)
//   - S20-C: Yield-safe long-prefill marks guard & short-prefill cut-through
//            (DS4_INTERLEAVE_YIELD_MARKS, DS4_INTERLEAVE_ALONE_PIECE)
//   - S21-A: Restore-point-safe YOCO `after` forwarding & interleaved piece promotion
//            (DS4_INTERLEAVE_YOCO_AFTER, DS4_INTERLEAVE_YOCO_PIECE, DS4_INTERLEAVE_YOCO_MIN_REM)
#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include "ds4_s62_local_kv_and_mixed.hpp"
#include "ds4_s68_cpu_spec.hpp"

namespace strata::ds4::s20 {

inline int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return dflt;
    char* end = nullptr;
    const long val = std::strtol(v, &end, 10);
    if (end == v) return dflt;
    return static_cast<int>(val);
}

inline float env_float(const char* name, float dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return dflt;
    char* end = nullptr;
    const float val = std::strtof(v, &end);
    if (end == v) return dflt;
    return val;
}

// Returns -1 if unset/empty, else 0 or 1.
inline int env_tri_bool(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return -1;
    return std::atoi(v) != 0 ? 1 : 0;
}

// ============================================================================
// S20-A: Hybrid Selective REST-Exits-DSpark + EMA D-cut Batched Spec
// ============================================================================
struct PipeSpecHybridCfg {
    bool enabled = false;    // DS4_PIPE_SPEC_HYBRID (opt-in 0 default; 1 enables par8..par32 hybrid spec)
    int max_slots = 32;      // DS4_PIPE_SPEC_HYBRID_MAX_SLOTS (cap active batch for hybrid spec)
    int row_budget = 32;     // DS4_PIPE_SPEC_HYBRID_BUDGET (<= MULTI_ATTN max_t=32 avoids serial attn cliff!)
    float ema_min = 0.78f;   // DS4_PIPE_SPEC_HYBRID_EMA_MIN (par17..par32 selective DSpark floor)
    float ema_mid = 0.65f;   // DS4_PIPE_SPEC_HYBRID_EMA_MID (par9..par16 selective DSpark floor)
    int dspark_cap = 4;      // DS4_PIPE_SPEC_HYBRID_DSPARK_CAP (max DSpark-drafting slots per wave)
    int k_hi = 5;            // DSpark K cap for small groups (nn <= 2, par4..par8)
    int k_mid = 3;           // DSpark K cap for medium groups (nn <= 4, par9..par16)
    int k_lo = 2;            // DSpark K cap for large groups (nn >= 5, par17..par32)
    int rest_k_hi = 16;      // 0-GPU-cost REST draft K cap for small groups (nn <= 2)
    int rest_k = 6;          // 0-GPU-cost REST draft K cap per slot for medium/large groups (nn >= 3)
    bool probe_first = true; // allow 1 initial DSpark probe when d_off == 0 to calibrate spec_ema
    int reprobe_interval = 12; // DS4_PIPE_SPEC_HYBRID_REPROBE: re-probe EMA-gated slots every N steps (fixes permanent <think> lockout!)
    int k_hi_batch = 0;      // Wave S68-B2: DSpark K cap for B=33..64 (0 = legacy k_lo; from_env defaults to 2)
    bool b_adaptive = false; // Wave S68-B2: live B-adaptive DSpark cap (false on raw struct; from_env defaults to 1)

    int effective_off_at(int env_off_at) const {
        if (!enabled) return env_off_at;
        return std::max(env_off_at, max_slots + 1);
    }

    static PipeSpecHybridCfg from_env() {
        PipeSpecHybridCfg c;
        c.enabled = env_int("DS4_PIPE_SPEC_HYBRID", 0) != 0;
        c.max_slots = std::clamp(env_int("DS4_PIPE_SPEC_HYBRID_MAX_SLOTS", 64), 2, 128);
        c.row_budget = std::clamp(env_int("DS4_PIPE_SPEC_HYBRID_BUDGET", 64), 4, 64);
        c.ema_min = std::clamp(env_float("DS4_PIPE_SPEC_HYBRID_EMA_MIN", 0.78f), 0.10f, 0.99f);
        c.ema_mid = std::clamp(env_float("DS4_PIPE_SPEC_HYBRID_EMA_MID", 0.65f), 0.10f, 0.99f);
        c.dspark_cap = std::clamp(env_int("DS4_PIPE_SPEC_HYBRID_DSPARK_CAP", 4), 0, 32);
        c.k_hi = std::clamp(env_int("DS4_PIPE_SPEC_HYBRID_K_HI", 5), 1, 8);
        c.k_mid = std::clamp(env_int("DS4_PIPE_SPEC_HYBRID_K_MID", 3), 1, 8);
        c.k_lo = std::clamp(env_int("DS4_PIPE_SPEC_HYBRID_K_LO", 2), 1, 8);
        c.rest_k_hi = std::clamp(env_int("DS4_PIPE_SPEC_HYBRID_REST_K_HI", 16), 1, 48);
        c.rest_k = std::clamp(env_int("DS4_PIPE_SPEC_HYBRID_REST_K", 6), 1, 48);
        c.probe_first = env_int("DS4_PIPE_SPEC_HYBRID_PROBE", 1) != 0;
        c.reprobe_interval = std::clamp(env_int("DS4_PIPE_SPEC_HYBRID_REPROBE", 12), 0, 256);
        c.k_hi_batch = strata::ds4::s68::hybrid_k_hi_batch();
        c.b_adaptive = strata::ds4::s68::hybrid_b_adapt_enabled();
        return c;
    }

    static const PipeSpecHybridCfg& get() {
        static const PipeSpecHybridCfg cfg = from_env();
        return cfg;
    }
};

struct HybridSlotInput {
    bool want_spec = false;   // (r.spec < 0 ? global_spec : r.spec != 0) && !cool
    int raw_room = 1;         // hold.clamp_room(base_room, produced)
    int rest_draft_len = 0;   // > 0 iff 0-GPU-cost REST proposed drafts (slot exits DSpark!)
    float spec_ema = 0.75f;   // smoothed per-slot DSpark acceptance EMA
    bool has_probed = false;  // true once slot has observed >= 1 DSpark attempt (d_off > 0)
    bool rest_copy_win = false; // true iff single-slot REST copy-window widened K on long match
    int steps_since_spec = 0;   // consecutive non-speculated steps (Wave S35 periodic re-probe)
};

struct HybridAllocResult {
    std::vector<int> k_cap;          // allocated draft tokens K_i per slot (0 = 1-row anchor only)
    std::vector<uint8_t> use_dspark; // 1 iff slot enters Stage-3 DSpark batch (0 for REST/skipped)
    int eff_budget = 0;              // effective wave row cap (<= min(vmax, multi_attn_max_t))
    int total_rows = 0;              // sum_i (1 + k_cap[i]) <= eff_budget
    int n_rest = 0;                  // slots served by 0-GPU-cost REST (exited DSpark)
    int n_dspark = 0;                // slots entering Stage-3 DSpark batch
};

inline HybridAllocResult hybrid_allocate_spipe(const std::vector<HybridSlotInput>& slots,
                                               int vmax,
                                               int multi_attn_max_t,
                                               int draft_block,
                                               int spec_depth,
                                               const PipeSpecHybridCfg& cfg,
                                               int total_active_b = 0) {
    HybridAllocResult out;
    const int nn = static_cast<int>(slots.size());
    out.k_cap.assign(static_cast<size_t>(nn), 0);
    out.use_dspark.assign(static_cast<size_t>(nn), 0u);
    if (nn <= 0) return out;

    const bool single_cw = (nn == 1) && slots[0].want_spec && slots[0].rest_copy_win && (slots[0].rest_draft_len > 0);
    const int ma_cap = (multi_attn_max_t > 0) ? multi_attn_max_t : vmax;
    const int hard_cap = single_cw ? std::max(nn, vmax) : std::max(nn, std::min(vmax, ma_cap));
    const int base_budget = single_cw ? std::max(cfg.row_budget, 1 + slots[0].rest_draft_len) : cfg.row_budget;
    out.eff_budget = std::clamp(base_budget, nn, hard_cap);

    std::vector<int> max_k(static_cast<size_t>(nn), 0);
    std::vector<float> base_p(static_cast<size_t>(nn), 0.0f);
    std::vector<uint8_t> is_rest(static_cast<size_t>(nn), 0u);
    std::vector<int> dspark_cands;
    dspark_cands.reserve(static_cast<size_t>(nn));

    const auto bplan = strata::ds4::s68::plan_b_adaptive_dspark(
        total_active_b, nn, cfg.dspark_cap, cfg.k_hi, cfg.k_mid, cfg.k_lo,
        cfg.k_hi_batch > 0 ? cfg.k_hi_batch : cfg.k_lo,
        cfg.ema_mid, cfg.ema_min, cfg.max_slots, cfg.b_adaptive);
    const int dspark_k_lim = std::min(
        std::max(0, std::min(draft_block, spec_depth)), bplan.k_lim);
    const int eff_dspark_cap = bplan.dspark_cap;
    const int rest_k_lim = single_cw
        ? std::max({cfg.rest_k_hi, cfg.rest_k, slots[0].rest_draft_len})
        : ((nn <= 2) ? std::max(cfg.rest_k_hi, cfg.rest_k) : cfg.rest_k);
    const float ema_floor = bplan.ema_floor;

    for (int i = 0; i < nn; ++i) {
        const HybridSlotInput& s = slots[static_cast<size_t>(i)];
        if (!s.want_spec || s.raw_room <= 1) continue;
        // Tier 1: 0-GPU-cost REST hits ALWAYS exit DSpark and receive top priority.
        if (s.rest_draft_len > 0 && s.raw_room > 2) {
            const int rk = std::min({s.rest_draft_len, s.raw_room - 1, rest_k_lim});
            if (rk > 0) {
                is_rest[static_cast<size_t>(i)] = 1u;
                max_k[static_cast<size_t>(i)] = rk;
                base_p[static_cast<size_t>(i)] = 0.92f;
                continue;
            }
        }
        // Tier 2: Selective DSpark candidate gating by group size, live B & EMA.
        if (dspark_k_lim <= 0 || eff_dspark_cap <= 0) continue;
        const bool probe_ok = (cfg.probe_first && !s.has_probed) ||
                              (cfg.reprobe_interval > 0 && s.steps_since_spec >= cfg.reprobe_interval);
        if (probe_ok || s.spec_ema >= ema_floor) {
            dspark_cands.push_back(i);
        }
    }

    // Cap DSpark batch width to cfg.dspark_cap highest-EMA slots so Stage-3 DSpark
    // never dominates wave latency at par16..par32.
    if (static_cast<int>(dspark_cands.size()) > eff_dspark_cap) {
        std::stable_sort(dspark_cands.begin(), dspark_cands.end(), [&](int a, int b) {
            const HybridSlotInput& sa = slots[static_cast<size_t>(a)];
            const HybridSlotInput& sb = slots[static_cast<size_t>(b)];
            const bool pa = (!sa.has_probed && cfg.probe_first) || (cfg.reprobe_interval > 0 && sa.steps_since_spec >= cfg.reprobe_interval);
            const bool pb = (!sb.has_probed && cfg.probe_first) || (cfg.reprobe_interval > 0 && sb.steps_since_spec >= cfg.reprobe_interval);
            const float ea = pa ? std::max(sa.spec_ema, ema_floor) : sa.spec_ema;
            const float eb = pb ? std::max(sb.spec_ema, ema_floor) : sb.spec_ema;
            return ea > eb;
        });
        dspark_cands.resize(static_cast<size_t>(eff_dspark_cap));
    }

    for (int idx : dspark_cands) {
        const HybridSlotInput& s = slots[static_cast<size_t>(idx)];
        const int dk = std::min(s.raw_room - 1, dspark_k_lim);
        if (dk > 0) {
            max_k[static_cast<size_t>(idx)] = dk;
            base_p[static_cast<size_t>(idx)] = std::clamp(s.spec_ema, 0.05f, 0.99f);
        }
    }

    // Greedy survival-probability knapsack allocating (eff_budget - nn) draft rows.
    std::vector<float> cur_p = base_p;
    int rem = std::max(0, out.eff_budget - nn);
    while (rem > 0) {
        int best_i = -1;
        float best_val = 0.0f;
        for (int i = 0; i < nn; ++i) {
            if (out.k_cap[static_cast<size_t>(i)] >= max_k[static_cast<size_t>(i)]) continue;
            const float val = cur_p[static_cast<size_t>(i)];
            if (val > best_val) {
                best_val = val;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        ++out.k_cap[static_cast<size_t>(best_i)];
        cur_p[static_cast<size_t>(best_i)] *= base_p[static_cast<size_t>(best_i)];
        --rem;
    }

    out.total_rows = nn;
    for (int i = 0; i < nn; ++i) {
        const int k = out.k_cap[static_cast<size_t>(i)];
        out.total_rows += k;
        if (k > 0) {
            if (is_rest[static_cast<size_t>(i)]) {
                ++out.n_rest;
            } else {
                out.use_dspark[static_cast<size_t>(i)] = 1u;
                ++out.n_dspark;
            }
        }
    }
    return out;
}

// ============================================================================
// S20-B: DS4_FULL_STAGE_GRAPH Tap Capture & Multi-Slot Stage Graph Policy
// ============================================================================
struct FsgS20Cfg {
    bool fsg_taps = true;     // DS4_FSG_TAPS (default 1 when FSG=1; 0 rolls back L37..39 tap exclusion)
    bool fsg_multi = false;   // DS4_FSG_MULTI (opt-in 0 default to avoid variable-T graph churn; 1 enables)
    int multi_stg_cap = 128;  // DS4_STAGE_GRAPH_CAP default under multi-slot (Wave S68-C1: bounds graph VRAM)

    static FsgS20Cfg from_env() {
        FsgS20Cfg c;
        c.fsg_taps = env_int("DS4_FSG_TAPS", 1) != 0;
        c.fsg_multi = env_int("DS4_FSG_MULTI", 0) != 0;
        c.multi_stg_cap = std::clamp(env_int("DS4_STAGE_GRAPH_CAP", 128), 16, 2048);
        return c;
    }

    static const FsgS20Cfg& get() {
        static const FsgS20Cfg cfg = from_env();
        return cfg;
    }
};

// Decide whether per-layer DS4_STAGE_GRAPH is active for this layer invocation:
//   - Explicit DS4_STAGE_GRAPH=0 always disables (instant rollback).
//   - Explicit DS4_STAGE_GRAPH=1 always enables.
//   - When DS4_STAGE_GRAPH is unset (-1), DS4_FULL_STAGE_GRAPH=1 + DS4_FSG_MULTI=1
//     automatically enables DS4_STAGE_GRAPH on multi-slot batches (wp_nrow > 0) where
//     DS4_FULL_STAGE_GRAPH (wp_nrow == 0) cannot fire, leaving b1 (wp_nrow == 0) to FSG.
inline bool fsg_multi_stage_graph_enabled(int explicit_stage_graph_env,
                                          bool full_stage_graph_on,
                                          bool fsg_multi_on,
                                          int wp_nrow) {
    if (explicit_stage_graph_env == 0) return false;
    if (explicit_stage_graph_env > 0) return true;
    return full_stage_graph_on && fsg_multi_on && (wp_nrow > 0);
}

// Decide whether a layer in g.d_targets (e.g. L37..39) may be captured inside DS4_FULL_STAGE_GRAPH.
inline bool fsg_tap_span_allowed(bool fsg_taps_on,
                                 bool has_mtp,
                                 bool pipe_skip_tap,
                                 bool is_d_target,
                                 bool has_tap_ptrs) {
    if (!has_mtp || pipe_skip_tap || !is_d_target) return true;
    return fsg_taps_on && has_tap_ptrs;
}

// Safe benchmark prompt token perturbation: never drifts into special control tokens
// (>= special_floor, e.g. 128823..128826 like DSML/begin_sys) that trigger spurious early EOS.
inline int safe_perturb_token_id(int base_tok, int k, int special_floor = 128000) {
    if (k <= 0) return base_tok;
    const int safe_base = (base_tok >= 1000 && base_tok < special_floor - 512) ? base_tok : 2000;
    return safe_base + k;
}

// ============================================================================
// S20-C: Yield-Safe Long-Prefill Marks Guard & Short-Prefill Cut-Through
// ============================================================================
struct PrefillCutCfg {
    bool yield_over_marks = true;   // DS4_INTERLEAVE_YIELD_MARKS (1: keep yield_fn armed on long prefills)
    int alone_piece_cap = 0;        // DS4_INTERLEAVE_ALONE_PIECE (0: full prompt w/ yield_fn; >0 caps alone piece)
    bool yoco_after = true;         // DS4_INTERLEAVE_YOCO_AFTER (1: pass remaining `after` to Model::feed & promote YOCO piece)
    int yoco_piece_tok = 2048;      // DS4_INTERLEAVE_YOCO_PIECE (min interleaved piece > kYocoMin=1024 so YOCO skip activates; 0=off)
    int yoco_min_rem = 4096;        // DS4_INTERLEAVE_YOCO_MIN_REM (min remaining tokens to next mark/end for YOCO piece promotion)

    static PrefillCutCfg from_env() {
        PrefillCutCfg c;
        c.yield_over_marks = env_int("DS4_INTERLEAVE_YIELD_MARKS", 1) != 0;
        c.alone_piece_cap = std::max(0, env_int("DS4_INTERLEAVE_ALONE_PIECE", 0));
        c.yoco_after = env_int("DS4_INTERLEAVE_YOCO_AFTER", 1) != 0;
        const int yp = env_int("DS4_INTERLEAVE_YOCO_PIECE", 2048);
        c.yoco_piece_tok = (yp <= 0) ? 0 : std::clamp(yp, 1025, 16384);
        c.yoco_min_rem = std::clamp(env_int("DS4_INTERLEAVE_YOCO_MIN_REM", 4096), 2048, 65536);
        return c;
    }

    static const PrefillCutCfg& get() {
        static const PrefillCutCfg cfg = from_env();
        return cfg;
    }
};

// Compute restore-point-safe `after` count for Model::feed(..., after):
// tokens still remaining after [done, done + n) before the next restore-point cut (or prompt end).
// Returning 0 whenever done + n reaches `stop_pos` preserves bit-exact 40-layer sliding-window state
// at every m.mark() and at prompt end, while enabling YOCO skip on interior interleaved chunks.
inline int compute_feed_after(size_t done,
                              size_t n,
                              size_t stop_pos,
                              bool yoco_after_enabled = PrefillCutCfg::get().yoco_after) {
    if (!yoco_after_enabled) return 0;
    const size_t end_pos = done + n;
    if (stop_pos <= end_pos) return 0;
    const size_t rem = stop_pos - end_pos;
    return static_cast<int>(std::min<size_t>(rem, static_cast<size_t>(INT_MAX)));
}

// Decide whether prompt_piece() may coalesce interior cuts into an unyielding feed_marks()
// call. Because prompt_piece() clears yield_to=nullptr when inner marks are non-empty,
// coalescing a long prefill (>= min_rem) silences yield_fn and blocks newly arrived short
// interactive prompts until the entire long prefill finishes. Returning false keeps yield_fn
// armed while preserving exact mark/prefix_keep handling at each cut boundary.
inline bool allow_inner_marks_merge(size_t rest_toks,
                                    bool has_yield_fn,
                                    bool interleave_enabled,
                                    int interleave_min_rem,
                                    const PrefillCutCfg& cfg = PrefillCutCfg::get()) {
    if (!cfg.yield_over_marks || !has_yield_fn || !interleave_enabled || interleave_min_rem <= 0) {
        return true;
    }
    return rest_toks < static_cast<size_t>(interleave_min_rem);
}

// Wave S60-B: Allow merging a tail-only restore mark (`total - first_cut <= 2048`, e.g., `r.tail = total - 512`)
// into a single chunked `feed_marks()` call when no other request is queued (`!yield_now`), eliminating
// the ~780ms `borrow_end()` + `feed_windows(512)` split penalty while keeping the spare SWA checkpoint!
inline bool merge_tail_mark_from_env(const char* e) noexcept {
    return e == nullptr || *e == '\0' || std::atoi(e) != 0;
}

inline bool merge_tail_mark_enabled() noexcept {
    static const bool on = merge_tail_mark_from_env(std::getenv("DS4_MERGE_TAIL_MARK"));
    return on;
}

inline bool allow_tail_mark_merge(int64_t first_cut_pos, size_t total, bool yield_pending) noexcept {
    if (!merge_tail_mark_enabled() || yield_pending || first_cut_pos <= 0 || (size_t) first_cut_pos >= total) {
        return false;
    }
    return (total - (size_t) first_cut_pos) <= 2048u;
}

struct ReadTurnPlan {
    size_t piece = 0;
    bool yield = false;
};

// Compute effective (piece, yield) for read_turn_next():
// - Alone: run full prompt (or alone_piece_cap when explicitly configured) with yield=true
//   so solo YOCO prefill throughput is preserved while newly arriving short prompts cut in.
// - Non-alone: when a long prefill has enough tokens before the next restore point/end
//   (seg_rem >= max(yoco_min_rem, yoco_piece_tok)), promote read_piece (e.g. 1024 <= kYocoMin)
//   to yoco_piece_tok (default 2048) so forward_chunks() activates YOCO skip (n-1 >= kYocoMin=1024),
//   pipelines 2 subchunks under DS4_2PASS_SUBCHUNK=1024, and halves borrow_begin/borrow_end H2D
//   restores. Arm yield=true on promoted/multi-chunk pieces so new short SSE prompts still cut in.
inline ReadTurnPlan plan_read_turn(size_t prompt_len,
                                   size_t rem_toks,
                                   size_t read_piece,
                                   int prompt_chunk,
                                   bool alone,
                                   bool interleave_enabled,
                                   int interleave_min_rem,
                                   const PrefillCutCfg& cfg = PrefillCutCfg::get(),
                                   size_t rem_to_stop = 0) {
    ReadTurnPlan p;
    if (alone) {
        p.piece = (interleave_enabled && cfg.alone_piece_cap > 0 &&
                   interleave_min_rem > 0 && rem_toks >= static_cast<size_t>(interleave_min_rem))
                      ? static_cast<size_t>(cfg.alone_piece_cap)
                      : prompt_len;
        p.yield = true;
        return p;
    }
    p.piece = read_piece;
    const size_t seg_rem = (rem_to_stop > 0) ? std::min(rem_toks, rem_to_stop) : rem_toks;
    bool promoted_yoco = false;
    if (interleave_enabled && cfg.yoco_after && cfg.yoco_piece_tok > 1024 && prompt_chunk > 0) {
        const size_t target = static_cast<size_t>(cfg.yoco_piece_tok);
        const size_t yoco_floor = std::max(static_cast<size_t>(cfg.yoco_min_rem), target);
        if (seg_rem >= yoco_floor && target > p.piece) {
            p.piece = target;
            promoted_yoco = true;
        }
    }
    // Wave S62-B (Item #10): Bound non-alone >=64K prefill burst to <=4096 tok (~220ms) so concurrent
    // DSH decode agents never stall behind ultra-long ingests (solo `alone==true` returns early above!).
    p.piece = strata::ds4::s62::apply_mixed_long_cap(p.piece, rem_toks, alone);
    const bool multi_chunk = prompt_chunk > 0 && p.piece > static_cast<size_t>(prompt_chunk);
    const bool long_rem = interleave_enabled && interleave_min_rem > 0 &&
                          rem_toks >= static_cast<size_t>(interleave_min_rem);
    p.yield = cfg.yield_over_marks && ((multi_chunk && long_rem) || promoted_yoco);
    return p;
}

}   // namespace strata::ds4::s20
