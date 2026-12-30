#pragma once

// Wave S70 cleanroom prefill helpers (pure C++20, zero CUDA dependencies):
//   - S70-A (DS4_PREFILL_BOUNDS_EV=0|1): overlap host bounds_pin read + flow/run_set
//     setup with shared-expert GPU compute via an event recorded right after bounds D2H.
//   - S70-B (DS4_PREFILL_ADAPT_CHUNK=0|1): adaptive 2-pass prefill chunk sizing
//     (shrinks 8-stage pipeline fill/drain bubble on 2K-8K medium tool-call deltas
//     and supports configurable sub2p ceiling for Phase-3 A/B ablation).
//   - S70-C: abortable run_yields backpressure wait so a single-device failure never
//     deadlocks peer worker threads waiting on chunk_rec[back].

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <thread>
#include <vector>

namespace strata::ds4::s70 {

inline int parse_env_int(const char* name, int dflt) noexcept {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') return dflt;
    int val = 0;
    const size_t len = std::strlen(raw);
    const auto [ptr, ec] = std::from_chars(raw, raw + len, val);
    if (ec != std::errc{} || ptr != raw + len) return dflt;
    return val;
}

inline bool prefill_bounds_ev_enabled() noexcept {
    static const bool on = parse_env_int("DS4_PREFILL_BOUNDS_EV", 0) != 0;
    return on;
}

inline bool can_use_prefill_bounds_ev(bool enabled, bool has_ev, bool any_dump) noexcept {
    return enabled && has_ev && !any_dump;
}

struct PrefillChunkPolicy {
    bool adapt_on = false;
    int sub2p = 1024;
    int sub2p_max_n = 16384;
    int sub2p_mid = 512;
    int mid_max_n = 8192;
};

inline PrefillChunkPolicy prefill_chunk_policy_from_env() noexcept {
    PrefillChunkPolicy p;
    p.adapt_on = parse_env_int("DS4_PREFILL_ADAPT_CHUNK", 0) != 0;
    p.sub2p = parse_env_int("DS4_2PASS_SUBCHUNK", 1024);
    p.sub2p_max_n = std::max(1024, parse_env_int("DS4_2PASS_SUBCHUNK_MAX_N", 16384));
    p.sub2p_mid = parse_env_int("DS4_2PASS_SUBCHUNK_MID", 512);
    p.mid_max_n = std::max(0, parse_env_int("DS4_2PASS_SUBCHUNK_MID_MAX_N", 8192));
    return p;
}

inline int plan_single_prefill_eff_chunk(int n, int chunk, int max_passes,
                                         const PrefillChunkPolicy& pol) noexcept {
    if (chunk <= 0) return chunk;
    if (max_passes <= 1) return chunk;
    if (!pol.adapt_on) {
        return (pol.sub2p >= 512 && pol.sub2p < chunk && n <= 16384) ? pol.sub2p : chunk;
    }
    if (pol.sub2p_mid >= 256 && pol.sub2p_mid < chunk &&
        pol.mid_max_n > 2048 && n > 2048 && n <= pol.mid_max_n) {
        return std::min(pol.sub2p_mid, chunk);
    }
    if (pol.sub2p >= 256 && pol.sub2p < chunk && n <= pol.sub2p_max_n) {
        return std::min(pol.sub2p, chunk);
    }
    return chunk;
}

enum class YieldBackpressureOutcome {
    Ready,
    Halted,
    Aborted,
};

template <typename ReadyFn, typename HaltedFn>
inline YieldBackpressureOutcome wait_yield_backpressure_abortable(
    ReadyFn&& is_ready,
    HaltedFn&& is_halted,
    const std::atomic<bool>& aborted,
    int sleep_us = 100) noexcept {
    for (;;) {
        if (aborted.load(std::memory_order_acquire)) return YieldBackpressureOutcome::Aborted;
        if (is_ready()) return YieldBackpressureOutcome::Ready;
        if (is_halted()) return YieldBackpressureOutcome::Halted;
        if (sleep_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
        else std::this_thread::yield();
    }
}

// S70-D: Prunes all unexecuted flow-schedule entries for chunks >= min_skipped_k
// starting at cursor `sched_idx` (preserving already-executed prefix [0, sched_idx)).
// Returns the number of removed entries.
template <typename Step>
inline size_t prune_fl_sched_from_chunk(std::vector<Step>& sched,
                                        size_t sched_idx,
                                        int min_skipped_k) {
    if (sched_idx >= sched.size()) return 0u;
    auto first = sched.begin() + static_cast<std::ptrdiff_t>(sched_idx);
    auto new_end = std::remove_if(first, sched.end(), [min_skipped_k](const Step& st) {
        return st.k >= min_skipped_k;
    });
    const size_t removed = static_cast<size_t>(std::distance(new_end, sched.end()));
    sched.erase(new_end, sched.end());
    return removed;
}

}   // namespace strata::ds4::s70
