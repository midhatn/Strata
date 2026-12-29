// Cleanroom Wave S66 Track D: High-Concurrency Prefill Bubble Elimination,
// Adaptive Mixed-Load Prefill Phase Budgeting, Ultra-Long Decode Isolation,
// and Anti-Thrash L2 Proactive Park Cooldown.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::ds4::s66 {

inline int prefill_env_int(const char* name, int dflt) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    char* end = nullptr;
    const long val = std::strtol(v, &end, 10);
    if (end == v) return dflt;
    return static_cast<int>(val);
}

inline int64_t prefill_env_i64(const char* name, int64_t dflt) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    char* end = nullptr;
    const long long val = std::strtoll(v, &end, 10);
    if (end == v) return dflt;
    return static_cast<int64_t>(val);
}

inline bool prefill_env_is_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
}

// ============================================================================
// Fix D1-A: Concurrent Multi-Request Wavefront pipe_feed Extension & Budget
// ============================================================================
// Under high concurrency (active decoders >= conc_min_dec or queued readers >=
// min_ext_reqs), extend multi-request wavefront pipe_feed eligibility from
// DS4_PIPE_FEED_MAX (e.g. 2048) up to DS4_PIPE_FEED_MAX_CONC (default 8192) so
// mid-turn 2K-8K tool returns stay on 4-stage pipelined kWin=64 windows with
// zero lent-tail teardown/handback instead of serial stop-the-world forward_chunks.
// Pair this with a bounded per-turn phase budget (tokens + wall time) so active
// decoders never stall behind queued prefills and pure-prefill bursts flush
// completed prompts promptly for low TTFT.
struct PipeFeedConcCfg {
    size_t max_conc = 2048u;        // DS4_PIPE_FEED_MAX_CONC (default 2048; opt-in >2048 only)
    int conc_min_dec = 8;           // DS4_PIPE_FEED_CONC_MIN_DEC
    int ext_min_reqs = 3;           // DS4_PIPE_FEED_EXT_MIN_REQS (clamped to [2, nsl])
    size_t budget_tok = 1024u;      // DS4_PIPE_FEED_BUDGET_TOK when answering==true (0 disables)
    double budget_ms = 700.0;       // DS4_PIPE_FEED_BUDGET_MS when answering==true (0 disables)
    double ultra_budget_ms = 300.0; // DS4_PIPE_FEED_ULTRA_BUDGET_MS when max_ctx >= ultra_ctx_tok
    int64_t ultra_ctx_tok = 262144; // DS4_ULTRA_CTX_TOK (256K)

    static PipeFeedConcCfg from_env() noexcept {
        PipeFeedConcCfg c;
        const int mc = prefill_env_int("DS4_PIPE_FEED_MAX_CONC", 2048);
        c.max_conc = (mc <= 0) ? 0u : static_cast<size_t>(mc);
        c.conc_min_dec = std::max(1, prefill_env_int("DS4_PIPE_FEED_CONC_MIN_DEC", 8));
        c.ext_min_reqs = std::clamp(prefill_env_int("DS4_PIPE_FEED_EXT_MIN_REQS", 3), 2, 8);
        const int bt = prefill_env_int("DS4_PIPE_FEED_BUDGET_TOK", 1024);
        c.budget_tok = (bt <= 0) ? 0u : static_cast<size_t>(bt);
        const int bm = prefill_env_int("DS4_PIPE_FEED_BUDGET_MS", 700);
        c.budget_ms = (bm <= 0) ? 0.0 : static_cast<double>(bm);
        const int ubm = prefill_env_int("DS4_PIPE_FEED_ULTRA_BUDGET_MS", 300);
        c.ultra_budget_ms = (ubm <= 0) ? 0.0 : static_cast<double>(ubm);
        c.ultra_ctx_tok = std::max<int64_t>(0, prefill_env_i64("DS4_ULTRA_CTX_TOK", 262144));
        return c;
    }

    static const PipeFeedConcCfg& get() noexcept {
        static const PipeFeedConcCfg cfg = from_env();
        return cfg;
    }
};

inline int effective_ext_min_reqs(int pipe_slots, const PipeFeedConcCfg& cfg) noexcept {
    const int nsl = std::max(2, pipe_slots);
    return std::clamp(cfg.ext_min_reqs, 2, nsl);
}

// Compute effective unread-token ceiling for multi-request pipe_feed admission.
// Returns base_max when concurrent extension is disabled or concurrency is low.
inline size_t effective_pipe_feed_max(size_t base_max,
                                      size_t n_active_decoders,
                                      size_t read_line_size,
                                      int pipe_slots,
                                      const PipeFeedConcCfg& cfg = PipeFeedConcCfg::get()) noexcept {
    if (cfg.max_conc <= base_max) return base_max;
    const int min_ext = effective_ext_min_reqs(pipe_slots, cfg);
    const bool high_conc = (n_active_decoders >= static_cast<size_t>(cfg.conc_min_dec)) ||
                           (read_line_size >= static_cast<size_t>(min_ext));
    return high_conc ? cfg.max_conc : base_max;
}

// Decide whether a candidate eligible set collected under `eff_max` should run
// through multi-request pipe_feed.
//   - If >= 2 prompts fit within `base_max`, legacy behavior triggers immediately.
//   - If extended prompts (base_max < rem <= eff_max) are needed to reach the
//     batch, require total eligible count >= min_ext_reqs (e.g. 3 of 4 stages)
//     so multi-request pipe_feed saturates >=75% of pipeline stages rather than
//     underfilling a 4-stage pipeline at 50% (where single-req 4-wave feed_windows
//     is faster).
inline bool should_run_pipe_feed_batch(size_t base_elig_count,
                                       size_t total_elig_count,
                                       int pipe_slots,
                                       const PipeFeedConcCfg& cfg = PipeFeedConcCfg::get()) noexcept {
    if (base_elig_count >= 2u) return true;
    const size_t min_ext = static_cast<size_t>(effective_ext_min_reqs(pipe_slots, cfg));
    return total_elig_count >= min_ext;
}

// Decide whether pipe_feed should stop admitting new segments from elig/short_q
// and drain its in-flight pipeline slots back to the event loop.
inline bool should_stop_pipe_feed_admit(bool answering,
                                        size_t toks_submitted,
                                        double elapsed_ms,
                                        size_t done_count,
                                        int pipe_slots,
                                        int win_max,
                                        int64_t max_ctx_tok,
                                        const PipeFeedConcCfg& cfg = PipeFeedConcCfg::get()) noexcept {
    const int nsl = std::max(1, pipe_slots);
    const int wmax = std::max(1, win_max);
    // Always fill at least one full pipeline wave before yielding so every stage works.
    const size_t min_wave_tok = static_cast<size_t>(nsl) * static_cast<size_t>(wmax);
    if (toks_submitted < min_wave_tok) return false;

    const bool is_ultra = (cfg.ultra_ctx_tok > 0 && max_ctx_tok >= cfg.ultra_ctx_tok);
    double eff_ms = cfg.budget_ms;
    if (is_ultra && cfg.ultra_budget_ms > 0.0) {
        eff_ms = (eff_ms > 0.0) ? std::min(eff_ms, cfg.ultra_budget_ms) : cfg.ultra_budget_ms;
    }

    if (answering) {
        if (cfg.budget_tok > 0u && toks_submitted >= cfg.budget_tok) return true;
        if (eff_ms > 0.0 && elapsed_ms >= eff_ms) return true;
        return false;
    }

    // Pure-prefill burst (e.g. Turn-1 96-agent arrival flood): once at least one
    // prompt completes, flush promptly after a full slot wave of completions or
    // after the wall-time slice so finished prompts emit first tokens and enter decode.
    if (done_count > 0u) {
        if (done_count >= static_cast<size_t>(nsl)) return true;
        if (eff_ms > 0.0 && elapsed_ms >= eff_ms) return true;
    }
    return false;
}

// ============================================================================
// Fix D1-B: Single/Pair High-Concurrency 2K-4K Anti-Bubble Window-Feed Cap
// ============================================================================
// When only 1-2 readers are queued while >= min_dec decoders are actively running,
// multi-request pipe_feed does not run for prompts > base_max. If the slot is not
// spilled and the model has a high flow threshold (DS4_BORROW_ALL=1 / DS4_PICK_MIN
// >= 512), bounding each prefill turn's piece strictly below `model_flow_min`
// routes 2K-4K mid-turn tool returns through Wave S24 4-stage pipelined
// feed_windows() (zero borrow/handback, ~1s decode yield cadence) while leaving
// solo (`alone == true`) prefills 100% untouched.
struct ConcWinFeedCfg {
    size_t max_rem = 0u;        // DS4_CONC_WIN_MAX (0 = disabled by default; opt-in only)
    size_t piece_tok = 1024u;   // DS4_CONC_WIN_PIECE (aligned to 4*kWin, < model_flow_min)
    int min_dec = 8;            // DS4_CONC_WIN_MIN_DEC

    static ConcWinFeedCfg from_env() noexcept {
        ConcWinFeedCfg c;
        const int mr = prefill_env_int("DS4_CONC_WIN_MAX", 0);
        c.max_rem = (mr <= 0) ? 0u : static_cast<size_t>(mr);
        const int pt = prefill_env_int("DS4_CONC_WIN_PIECE", 1024);
        c.piece_tok = static_cast<size_t>(std::clamp(pt, 256, 4096));
        c.min_dec = std::max(1, prefill_env_int("DS4_CONC_WIN_MIN_DEC", 8));
        return c;
    }

    static const ConcWinFeedCfg& get() noexcept {
        static const ConcWinFeedCfg cfg = from_env();
        return cfg;
    }
};

// Returns a capped piece size strictly < model_flow_min when the single-reader
// concurrent window-feed path applies; otherwise returns `piece` unchanged.
inline size_t apply_conc_win_piece_cap(size_t piece,
                                       size_t rem_toks,
                                       bool alone,
                                       size_t n_active_decoders,
                                       bool has_pics,
                                       bool pipe_ready,
                                       bool slot_spilled,
                                       int model_flow_min,
                                       int win_max = 64,
                                       const ConcWinFeedCfg& cfg = ConcWinFeedCfg::get()) noexcept {
    if (alone || cfg.max_rem == 0u || has_pics || !pipe_ready || slot_spilled) return piece;
    if (n_active_decoders < static_cast<size_t>(cfg.min_dec)) return piece;
    if (rem_toks == 0u || rem_toks > cfg.max_rem) return piece;
    // Only engage when model_flow_min >= 512 (i.e. multi-GB borrow boxes where windows
    // are fast and avoid lent-tail teardown; no-op on low-flow-min SSD/small-GPU boxes).
    if (model_flow_min < 512) return piece;
    const size_t wave_unit = static_cast<size_t>(std::max(64, win_max * 4));
    const size_t max_below_flow = static_cast<size_t>(model_flow_min - 1);
    size_t target = std::min(cfg.piece_tok, max_below_flow);
    // Align down to a full 4-window wave boundary when possible so Wave S24 fills all 4 stages.
    if (target >= wave_unit) {
        target = (target / wave_unit) * wave_unit;
    }
    if (target < static_cast<size_t>(std::max(64, win_max))) return piece;
    return std::min(piece, target);
}

// ============================================================================
// Fix D2: Adaptive Mixed-Load Prefill Phase Budget, Anti-Livelock & >256K Isolation
// ============================================================================
struct MixedPrefillBudgetCfg {
    size_t high_conc_min_rem = 65536u;   // DS4_PREFILL_MIXED_MIN_REM (S62 >=64K threshold; never chop <64K)
    int high_conc_min_dec = 8;           // DS4_PREFILL_MIXED_MIN_DEC
    size_t high_conc_cap_tok = 4096u;    // DS4_PREFILL_MIXED_MAX_TOK (shared with S62)
    size_t legacy_min_rem = 65536u;      // S62 threshold when active decoders < high_conc_min_dec
    int64_t ultra_cap_ctx = 131072;      // DS4_PREFILL_MIXED_ULTRA_CTX (128K mixed chunk cap)
    size_t ultra_cap_tok = 2048u;        // DS4_PREFILL_MIXED_ULTRA_CAP_TOK (2048 at >=128K mixed)
    double yield_ms = 0.0;               // DS4_PREFILL_MIXED_YIELD_MS (0 = off for <256K; opt-in >=64K only)
    double ultra_yield_ms = 220.0;       // DS4_PREFILL_ULTRA_YIELD_MS (clamped <=220ms at >256K)
    int64_t ultra_ctx_tok = 262144;      // DS4_ULTRA_CTX_TOK (256K)
    int ultra_decode_burst = 4;          // DS4_ULTRA_DECODE_BURST (min decode rounds vs >256K prefill)
    double short_preempt_ms = 1200.0;    // DS4_SHORT_PREEMPT_MS (anti-livelock short preemption)
    bool ultra_decode_iso = true;        // DS4_ULTRA_DECODE_ISO (isolate >256K decode batches)

    static MixedPrefillBudgetCfg from_env() noexcept {
        MixedPrefillBudgetCfg c;
        const int mr = prefill_env_int("DS4_PREFILL_MIXED_MIN_REM", 65536);
        c.high_conc_min_rem = (mr <= 0) ? 0u : static_cast<size_t>(mr);
        c.high_conc_min_dec = std::max(1, prefill_env_int("DS4_PREFILL_MIXED_MIN_DEC", 8));
        const int cap = prefill_env_int("DS4_PREFILL_MIXED_MAX_TOK", 4096);
        c.high_conc_cap_tok = (cap <= 0) ? 0u : static_cast<size_t>(std::max(1024, cap));
        c.ultra_cap_ctx = std::max<int64_t>(0, prefill_env_i64("DS4_PREFILL_MIXED_ULTRA_CTX", 131072));
        const int ucap = prefill_env_int("DS4_PREFILL_MIXED_ULTRA_CAP_TOK", 2048);
        c.ultra_cap_tok = (ucap <= 0) ? 0u : static_cast<size_t>(std::max(512, ucap));
        const int ym = prefill_env_int("DS4_PREFILL_MIXED_YIELD_MS", 0);
        c.yield_ms = (ym <= 0) ? 0.0 : static_cast<double>(ym);
        const int uym = prefill_env_int("DS4_PREFILL_ULTRA_YIELD_MS", 220);
        c.ultra_yield_ms = (uym <= 0) ? 0.0 : static_cast<double>(uym);
        c.ultra_ctx_tok = std::max<int64_t>(0, prefill_env_i64("DS4_ULTRA_CTX_TOK", 262144));
        c.ultra_decode_burst = std::clamp(prefill_env_int("DS4_ULTRA_DECODE_BURST", 4), 1, 64);
        const int spm = prefill_env_int("DS4_SHORT_PREEMPT_MS", 1200);
        c.short_preempt_ms = (spm <= 0) ? 0.0 : static_cast<double>(spm);
        c.ultra_decode_iso = prefill_env_int("DS4_ULTRA_DECODE_ISO", 1) != 0;
        return c;
    }

    static const MixedPrefillBudgetCfg& get() noexcept {
        static const MixedPrefillBudgetCfg cfg = from_env();
        return cfg;
    }
};

// Generalize Wave S62 mixed-load piece cap:
//   - alone == true: 100% untouched (solo cold 30K/128K keeps full piece!).
//   - !alone && kv_pos >= 128K: cap to ultra_cap_tok (2048) even at low concurrency.
//   - !alone && n_active_decoders >= 8 && rem_toks >= 8192: cap to high_conc_cap_tok (4096).
//   - !alone && n_active_decoders < 8 && rem_toks >= 65536: preserve Wave S62 cap (4096).
inline size_t apply_mixed_prefill_cap_s66(size_t piece,
                                          size_t rem_toks,
                                          int64_t kv_pos,
                                          bool alone,
                                          size_t n_active_decoders,
                                          const MixedPrefillBudgetCfg& cfg = MixedPrefillBudgetCfg::get()) noexcept {
    if (alone) return piece;
    size_t out = piece;
    if (cfg.high_conc_cap_tok > 0u) {
        const bool hit_high_conc = (cfg.high_conc_min_rem > 0u) &&
                                   (n_active_decoders >= static_cast<size_t>(cfg.high_conc_min_dec)) &&
                                   (rem_toks >= cfg.high_conc_min_rem);
        const bool hit_legacy = (rem_toks >= cfg.legacy_min_rem);
        if (hit_high_conc || hit_legacy) {
            out = std::min(out, cfg.high_conc_cap_tok);
        }
    }
    if (cfg.ultra_cap_ctx > 0 && cfg.ultra_cap_tok > 0u && kv_pos >= cfg.ultra_cap_ctx) {
        out = std::min(out, cfg.ultra_cap_tok);
    }
    return out;
}

// Compute wall-time yield budget (ms) for a mixed-load forward_chunks read_turn().
// Returns 0.0 when solo, disabled, or for <64K prefills (avoids mid-chunk lent-tail
// chopping on medium/long prefills; ultra >=256K keeps its 220ms cap).
inline double mixed_prefill_yield_budget_ms(bool alone,
                                            bool answering,
                                            size_t n_active_decoders,
                                            size_t rem_toks,
                                            int64_t kv_pos,
                                            const MixedPrefillBudgetCfg& cfg = MixedPrefillBudgetCfg::get()) noexcept {
    if (alone || !answering) return 0.0;
    const bool is_ultra = (cfg.ultra_ctx_tok > 0 && kv_pos >= cfg.ultra_ctx_tok);
    if (is_ultra) {
        if (cfg.ultra_yield_ms <= 0.0) return 0.0;
        return (cfg.yield_ms > 0.0) ? std::min(cfg.yield_ms, cfg.ultra_yield_ms) : cfg.ultra_yield_ms;
    }
    if (cfg.yield_ms <= 0.0) return 0.0;
    const size_t min_yield_rem = (cfg.high_conc_min_rem > 0u) ? cfg.high_conc_min_rem : cfg.legacy_min_rem;
    if (rem_toks < min_yield_rem) return 0.0;
    if (n_active_decoders < static_cast<size_t>(cfg.high_conc_min_dec)) return 0.0;
    return cfg.yield_ms;
}

// Raise minimum decode rounds between prefill turns when an ultra-long (>256K)
// reader is queued alongside active decoders.
inline int effective_read_rounds_s66(int base_read_rounds,
                                     bool has_ultra_reader,
                                     const MixedPrefillBudgetCfg& cfg = MixedPrefillBudgetCfg::get()) noexcept {
    if (!has_ultra_reader) return base_read_rounds;
    return std::max(base_read_rounds, cfg.ultra_decode_burst);
}

// Anti-livelock short-reader selection when 2+ long prefills coexist with a
// waiting short prompt. Returns index to preempt with, or -1 if no override.
struct ReaderCand {
    size_t rem_toks = 0;
    double wait_ms = 0.0;
    bool already_yielded = false;
};

inline int pick_short_reader_anti_livelock(const std::vector<ReaderCand>& cands,
                                           size_t short_max,
                                           size_t long_min,
                                           const MixedPrefillBudgetCfg& cfg = MixedPrefillBudgetCfg::get()) noexcept {
    if (cands.size() < 2u || short_max == 0u || long_min == 0u) return -1;
    size_t long_cnt = 0;
    int best_short = -1;
    double best_wait = -1.0;
    bool best_yielded = false;
    for (size_t i = 0; i < cands.size(); ++i) {
        const ReaderCand& c = cands[i];
        if (c.rem_toks >= long_min) ++long_cnt;
        if (c.rem_toks > 0u && c.rem_toks <= short_max) {
            const bool urgent = c.already_yielded ||
                                (cfg.short_preempt_ms > 0.0 && c.wait_ms >= cfg.short_preempt_ms);
            if (!urgent) continue;
            // Prefer already-yielded short prompts, then longest waiter.
            if (best_short < 0 ||
                (c.already_yielded && !best_yielded) ||
                (c.already_yielded == best_yielded && c.wait_ms > best_wait)) {
                best_short = static_cast<int>(i);
                best_wait = c.wait_ms;
                best_yielded = c.already_yielded;
            }
        }
    }
    return (long_cnt >= 2u) ? best_short : -1;
}

// Ultra-long (>256K) decode batch partitioning: keeps <=256K and >256K slots
// in homogeneous decode batches (including slots that crossed 256K mid-decode)
// with 1:1 alternating cadence when both classes compete for a single batch.
struct UltraDecodeSplit {
    std::vector<size_t> normal_idx;
    std::vector<size_t> ultra_idx;

    bool is_mixed() const noexcept { return !normal_idx.empty() && !ultra_idx.empty(); }
};

inline UltraDecodeSplit partition_ultra_decode(const std::vector<int64_t>& seq_positions,
                                               const MixedPrefillBudgetCfg& cfg = MixedPrefillBudgetCfg::get()) {
    UltraDecodeSplit out;
    out.normal_idx.reserve(seq_positions.size());
    if (!cfg.ultra_decode_iso || cfg.ultra_ctx_tok <= 0) {
        for (size_t i = 0; i < seq_positions.size(); ++i) out.normal_idx.push_back(i);
        return out;
    }
    for (size_t i = 0; i < seq_positions.size(); ++i) {
        if (seq_positions[i] > cfg.ultra_ctx_tok) out.ultra_idx.push_back(i);
        else out.normal_idx.push_back(i);
    }
    return out;
}

// Select which slice runs on this 1:1 alternating turn when normal & ultra are mixed.
// Toggles `ultra_turn` only when mixed so pure-normal and pure-ultra batches stay untouched.
inline const std::vector<size_t>& select_ultra_decode_turn(const UltraDecodeSplit& split,
                                                           bool& ultra_turn) noexcept {
    if (!split.is_mixed()) {
        return split.normal_idx.empty() ? split.ultra_idx : split.normal_idx;
    }
    const bool pick_ultra = ultra_turn;
    ultra_turn = !ultra_turn;
    return pick_ultra ? split.ultra_idx : split.normal_idx;
}

// ============================================================================
// Fix D3: Anti-Thrash Cooldown & VRAM-Pressure Gate for proactive_park_idle_l2
// ============================================================================
// Prevents immediate L2 park -> immediate L2 restore thrash across multi-turn
// agent tool calls (observed live: 495 parks / 494 restores, median 3 log lines
// apart, parking open slots 0 ms after finish_act()!).
struct ParkCooldownCfg {
    double cooldown_ms = 15000.0;        // DS4_KV_HOST_PARK_COOLDOWN_MS (0 disables cooldown)
    int vram_free_pct = 25;              // DS4_KV_HOST_PARK_VRAM_FREE_PCT (fallback DS4_KV_HOST_PARK_PCT)
    int emerg_pct = 5;                   // DS4_KV_HOST_PARK_EMERG_PCT
    double emerg_cooldown_ms = 3000.0;   // DS4_KV_HOST_PARK_EMERG_COOLDOWN_MS (min guard even at <5%)

    static ParkCooldownCfg from_env() noexcept {
        ParkCooldownCfg c;
        const int cd = prefill_env_int("DS4_KV_HOST_PARK_COOLDOWN_MS", 15000);
        c.cooldown_ms = (cd <= 0) ? 0.0 : static_cast<double>(cd);
        const int base_pct = std::clamp(prefill_env_int("DS4_KV_HOST_PARK_PCT", 25), 1, 95);
        c.vram_free_pct = prefill_env_is_set("DS4_KV_HOST_PARK_VRAM_FREE_PCT")
                              ? std::clamp(prefill_env_int("DS4_KV_HOST_PARK_VRAM_FREE_PCT", base_pct), 1, 95)
                              : base_pct;
        c.emerg_pct = std::clamp(prefill_env_int("DS4_KV_HOST_PARK_EMERG_PCT", 5), 0, c.vram_free_pct);
        const int ecd = prefill_env_int("DS4_KV_HOST_PARK_EMERG_COOLDOWN_MS", 3000);
        if (c.cooldown_ms <= 0.0 || ecd <= 0) {
            c.emerg_cooldown_ms = 0.0;
        } else {
            c.emerg_cooldown_ms = std::min(c.cooldown_ms, static_cast<double>(ecd));
        }
        return c;
    }

    static const ParkCooldownCfg& get() noexcept {
        static const ParkCooldownCfg cfg = from_env();
        return cfg;
    }
};

struct ParkCandidateS66 {
    int slot = -1;
    bool active = false;
    bool closed = false;
    bool spilled = false;
    size_t tokens = 0;
    uint64_t last_used = 0;
    double idle_ms = 0.0;   // wall-clock ms elapsed since slot became idle
};

// Select proactive L2 park victims with cooldown & VRAM-pressure protection:
//   - Tier 0 (closed idle slots): 0 ms cooldown, always eligible to free immediately.
//   - Tier 1 (open idle spilled slots, incl. HiSparse c_KV-spilled): MUST exceed
//     effective cooldown (`eff_cooldown_ms`) so hot multi-turn tool callers are never
//     parked 0 ms after finishing a turn.
//   - Tier 2 (open idle VRAM-resident slots): ONLY when `avail_pct < vram_free_pct ||
//     has_active_spilled`, MUST satisfy `tokens >= min_tokens` AND `idle_ms >= eff_cooldown_ms`,
//     and preserves the `eff_hot_protect` most-recently-used eligible open VRAM slots
//     (dropping hot_protect to 0 only under true emergency: avail_pct < emerg_pct && has_active_spilled).
inline std::vector<int> pick_proactive_l2_park_victims_s66(
    const std::vector<ParkCandidateS66>& slots,
    size_t min_tokens,
    int max_victims,
    int avail_pct,
    bool has_active_spilled,
    int base_hot_protect,
    const ParkCooldownCfg& cfg = ParkCooldownCfg::get()) {
    std::vector<int> out;
    if (max_victims <= 0 || slots.empty()) return out;

    const bool low_vram = (avail_pct < cfg.vram_free_pct);
    const bool allow_vram_evict = has_active_spilled || low_vram;
    const bool emergency = (avail_pct < cfg.emerg_pct) && has_active_spilled;
    const double eff_cooldown_ms = emergency ? cfg.emerg_cooldown_ms : cfg.cooldown_ms;
    const int eff_hot_protect = emergency ? 0 : std::max(0, base_hot_protect);

    struct Scored {
        int slot;
        int tier;   // 0 = closed, 1 = stale idle spilled, 2 = stale open idle VRAM
        uint64_t last_used;
    };
    std::vector<Scored> cands;
    std::vector<Scored> open_vram;
    cands.reserve(slots.size());
    open_vram.reserve(slots.size());

    for (const ParkCandidateS66& c : slots) {
        if (c.slot < 0 || c.active || c.tokens == 0u) continue;
        if (c.closed) {
            // Closed sessions are finished: reclaim immediately regardless of cooldown.
            cands.push_back({c.slot, 0, c.last_used});
        } else if (c.spilled) {
            if (c.idle_ms >= eff_cooldown_ms) {
                cands.push_back({c.slot, 1, c.last_used});
            }
        } else if (allow_vram_evict && c.tokens >= min_tokens && c.idle_ms >= eff_cooldown_ms) {
            open_vram.push_back({c.slot, 2, c.last_used});
        }
    }

    if (!open_vram.empty()) {
        std::sort(open_vram.begin(), open_vram.end(), [](const Scored& a, const Scored& b) {
            if (a.last_used != b.last_used) return a.last_used < b.last_used;
            return a.slot < b.slot;
        });
        const size_t keep_hot = static_cast<size_t>(eff_hot_protect);
        const size_t evictable = open_vram.size() > keep_hot ? (open_vram.size() - keep_hot) : 0u;
        for (size_t i = 0; i < evictable; ++i) cands.push_back(open_vram[i]);
    }

    std::sort(cands.begin(), cands.end(), [](const Scored& a, const Scored& b) {
        if (a.tier != b.tier) return a.tier < b.tier;
        if (a.last_used != b.last_used) return a.last_used < b.last_used;
        return a.slot < b.slot;
    });

    const size_t take = std::min<size_t>(static_cast<size_t>(max_victims), cands.size());
    out.reserve(take);
    for (size_t i = 0; i < take; ++i) out.push_back(cands[i].slot);
    return out;
}

}   // namespace strata::ds4::s66
