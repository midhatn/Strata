// Copyright (c) 2026 Strata contributors (MIT License).
// engine/src/dsv41/ds4_s69_shortdelta.hpp - Cleanroom Wave S69-J3 + S69-E C++ host policy:
//   1. DS4_SHORT_DELTA_CHUNK=0|1 (default 0 for A/B): decomposes short follow-up prompts (n <= 60)
//      into warmed decode graph sizes {16, 8, 4, 1} so feed_windows() replays existing decode
//      stage_graphs / full_stage_graphs instead of triggering cold irregular-T captures and LRU churn.
//      Preserves exact final-token logits_rows (0-ULP lossless, +0 B VRAM).
//   2. O(N) incremental newline framing helper (`LineFramer`) eliminating O(N^2) rescan in getline_fd.
// Pure C++20 host-only header (zero CUDA/HIP/Metal dependencies).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <string>

namespace strata::ds4::s69 {

inline bool parse_env_bool(const char* val, bool dflt) noexcept {
    if (val == nullptr || val[0] == '\0') return dflt;
    return std::atoi(val) != 0;
}

inline int parse_env_int(const char* val, int dflt, int lo, int hi) noexcept {
    if (val == nullptr || val[0] == '\0') return std::clamp(dflt, lo, hi);
    return std::clamp(std::atoi(val), lo, hi);
}

// DS4_SHORT_DELTA_CHUNK=0|1 (default 0 = disabled for clean A/B ablation).
inline bool short_delta_chunk_enabled() noexcept {
    static const bool on = parse_env_bool(std::getenv("DS4_SHORT_DELTA_CHUNK"), false);
    return on;
}

// DS4_SHORT_DELTA_MAX_N: maximum follow-up delta length decomposed into {16, 8, 4, 1} chunks (default 60).
inline int short_delta_max_n() noexcept {
    static const int max_n = parse_env_int(std::getenv("DS4_SHORT_DELTA_MAX_N"), 60, 0, 64);
    return max_n;
}

// Worst-case chunk count for n <= 64 using {16, 8, 4, 1} is 8 (63 = 16+16+16+8+4+1+1+1).
constexpr int kShortDeltaMaxChunks = 16;

struct ShortDeltaPlan {
    int n_chunks = 0;
    int lens[kShortDeltaMaxChunks] = {};
};

// Plan warmed decode-sized sub-windows for short single-sequence follow-up prompts.
// Returns n_chunks == 0 when disabled or ineligible (caller falls back to standard kWin loop).
// Invariants whenever n_chunks > 0:
//   - sum(lens[0..n_chunks-1]) == n
//   - every lens[i] is in {16, 8, 4, 1} and <= k_win
//   - logits_rows is in {0, 1} so passing logits_rows only on the final chunk is 0-ULP bit-exact.
inline ShortDeltaPlan plan_short_delta_chunks(int n,
                                              int logits_rows,
                                              int k_win,
                                              int max_n,
                                              bool enabled,
                                              bool has_images = false) noexcept {
    ShortDeltaPlan plan{};
    if (!enabled || has_images) return plan;
    if (logits_rows < 0 || logits_rows > 1) return plan;
    if (k_win < 1 || max_n < 2) return plan;
    if (n <= 1 || n > max_n || n > k_win) return plan;

    static constexpr int kWarmedSizes[4] = {16, 8, 4, 1};
    int rem = n;
    while (rem > 0) {
        int picked = 1;
        for (int sz : kWarmedSizes) {
            if (sz <= rem && sz <= k_win) {
                picked = sz;
                break;
            }
        }
        if (plan.n_chunks >= kShortDeltaMaxChunks) {
            // Defensive overflow guard (unreachable for n <= 64 and k_win >= 16, possible only if k_win < 4).
            plan.n_chunks = 0;
            return plan;
        }
        plan.lens[plan.n_chunks++] = picked;
        rem -= picked;
    }
    return plan;
}

// O(N) incremental newline framing over chunked read() buffers (eliminates O(N^2) buf.find('\n') from 0).
struct LineFramer {
    std::string buf;
    size_t scan_pos = 0;

    bool pop_line(std::string& out) {
        const size_t nlpos = buf.find('\n', scan_pos);
        if (nlpos == std::string::npos) {
            scan_pos = buf.size();
            return false;
        }
        out.assign(buf, 0, nlpos);
        buf.erase(0, nlpos + 1);
        scan_pos = 0;
        return true;
    }

    void append(const char* data, size_t n) {
        if (data != nullptr && n > 0) buf.append(data, n);
    }

    bool flush_eof(std::string& out) {
        if (buf.empty()) return false;
        out.swap(buf);
        buf.clear();
        scan_pos = 0;
        return true;
    }
};

}  // namespace strata::ds4::s69
