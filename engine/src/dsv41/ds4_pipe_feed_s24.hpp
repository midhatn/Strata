// Cleanroom Wave S24 Track 1: 4-Stage Looped-Pipeline Single-Seq feed_windows() Planner.
//
// Root cause measured on live WS2 DSH multi-turn sessions (8x V100, 4 TP=2 pairs, max_passes=2):
//   Short/medium turns (128..1023 tokens, e.g. +319..+820 tok tool results) executed feed_windows()
//   serially 64 tokens at a time via forward(), leaving 3 of 4 TP=2 pairs (75% of GPUs) idle (~353 tok/s).
//
// Solution:
//   - Align pos0 to a ratio=4 compressed-KV boundary with a 0..3 token lead window so all pipelined
//     kWin=64 windows occupy strictly disjoint compressed-KV rows (zero cross-window race).
//   - Partition full kWin windows into waves of up to W = min(pipe_slots, max_wave) slots executed
//     in lockstep Pass 0 -> Pass 1 -> Complete via existing zero-VRAM PipeSlot infrastructure.
//   - Always reserve the final 1..kWin tokens for normal forward() when logits_rows > 0 for 0-ULP
//     bit-identical logits & sampler behavior.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::ds4::s24 {

inline int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    return std::atoi(v);
}

inline bool pipe_feed_win_enabled() {
    static const bool on = env_int("DS4_PIPE_FEED_WIN", 1) != 0;
    return on;
}

inline int pipe_feed_win_max_wave() {
    static const int w = std::clamp(env_int("DS4_PIPE_FEED_WIN_WAVE", 4), 2, 4);
    return w;
}

struct PipeWindowSpan {
    int offset = 0;
    int len = 0;
};

struct PipeFeedPlan {
    bool use_pipe = false;
    int lead_len = 0;                               // 0..3 tokens via serial forward() to align pos % ratio == 0
    std::vector<std::vector<PipeWindowSpan>> waves; // each wave has 2..W full kWin windows (or 1 tail wave if >=2)
    int tail_offset = 0;                            // remaining tokens via serial forward() (carries logits_rows)
    int tail_len = 0;
};

inline PipeFeedPlan plan_pipe_feed_windows(
    int64_t pos0,
    int n,
    int kwin,
    int logits_rows,
    int pipe_slots,
    int max_wave,
    int comp_ratio = 4) {
    PipeFeedPlan out{};
    out.tail_offset = 0;
    out.tail_len = std::max(0, n);

    if (n <= 0 || kwin < comp_ratio || (kwin % comp_ratio) != 0 || pipe_slots < 2 || max_wave < 2) {
        return out;
    }

    const int wave_cap = std::min(pipe_slots, max_wave);
    const int rem_mod = (comp_ratio > 1) ? (int) (((pos0 % comp_ratio) + comp_ratio) % comp_ratio) : 0;
    const int lead = (rem_mod == 0) ? 0 : (comp_ratio - rem_mod);
    if (lead >= n) return out;

    const int after_lead = n - lead;
    // Reserve final 1..kwin tokens for normal forward() whenever logits_rows > 0 so logits are bit-exact.
    int reserve_tail = 0;
    if (logits_rows > 0) {
        const int r = after_lead % kwin;
        reserve_tail = (r > 0) ? r : kwin;
        if (reserve_tail < logits_rows) reserve_tail = std::min(after_lead, kwin);
    } else {
        reserve_tail = after_lead % kwin;
    }

    const int pipe_tokens = after_lead - reserve_tail;
    const int full_wins = pipe_tokens / kwin;
    // Only pipeline when we have at least 2 full kWin windows to actually overlap across pipeline stages.
    if (full_wins < 2) return out;

    out.use_pipe = true;
    out.lead_len = lead;
    int off = lead;
    int left = full_wins;
    while (left > 0) {
        const int take = std::min(wave_cap, left);
        if (take == 1) {
            // A single leftover full window is cheaper to run directly in tail (avoids seq_park/unpark overhead).
            break;
        }
        std::vector<PipeWindowSpan> w;
        w.reserve((size_t) take);
        for (int i = 0; i < take; ++i) {
            w.push_back({off, kwin});
            off += kwin;
        }
        out.waves.push_back(std::move(w));
        left -= take;
    }
    out.tail_offset = off;
    out.tail_len = n - off;
    if (out.waves.empty()) {
        out.use_pipe = false;
        out.lead_len = 0;
        out.tail_offset = 0;
        out.tail_len = n;
    }
    return out;
}

}   // namespace strata::ds4::s24
