#pragma once
// Cleanroom Wave S68-B: CPU Pool Spin Tuning, AVX-512 Lane Reduction Grouping,
// NUMA Whole-Expert Dispatch, Copy-Arena THP, and High-Batch (B=8..64) Hybrid Spec Gating.
// Pure C++20 host-only header (zero CUDA/HIP/Metal dependencies).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace strata::ds4::s68 {

inline int parse_env_int(const char* val, int def_val, int lo, int hi) {
    if (val == nullptr || val[0] == '\0') return std::clamp(def_val, lo, hi);
    return std::clamp(std::atoi(val), lo, hi);
}

inline bool parse_env_bool(const char* val, bool def_val) {
    if (val == nullptr || val[0] == '\0') return def_val;
    return std::atoi(val) != 0;
}

// ============================================================================
// S68-B3a: Configurable CPU Pool Spin & Service-Lane Spin Defaults
// ============================================================================
// DS4_POOL_SPIN_US: busy-spin window (us) for CPU-expert worker pools before
// futex sleep. Default 2000 us (down from hardcoded 20000 us) keeps 0-us
// wakeup across decode victim layers (~1.8 ms cadence) while releasing idle
// cores 10x faster during prompt_stream bursts and idle periods.
inline int resolve_pool_spin_us(const char* env_val) {
    return parse_env_int(env_val, 2000, 0, 100000);
}

inline int pool_spin_us() {
    static const int us = resolve_pool_spin_us(std::getenv("DS4_POOL_SPIN_US"));
    return us;
}

// DS4_LANE_SPIN_MS: busy-spin window (ms) for serve_lane() before sleeping.
// Default 50 ms (down from 250 ms) still spans an entire decode cycle while
// parking cleanly during multi-second prefill streams.
inline long resolve_lane_spin_ms(const char* env_val) {
    return static_cast<long>(parse_env_int(env_val, 50, 0, 10000));
}

inline long lane_spin_ms() {
    static const long ms = resolve_lane_spin_ms(std::getenv("DS4_LANE_SPIN_MS"));
    return ms;
}

// DS4_LANE_AVX512_REDUCE=1 (default ON; =0 rolls back to scalar reduction).
inline bool lane_avx512_reduce_enabled() {
    static const bool on = parse_env_bool(std::getenv("DS4_LANE_AVX512_REDUCE"), true);
    return on;
}

// DS4_CPU_WHOLE_EXPERT_NUMA=1 (default ON; =0 rolls back to legacy row-split).
inline bool whole_expert_numa_enabled() {
    static const bool on = parse_env_bool(std::getenv("DS4_CPU_WHOLE_EXPERT_NUMA"), true);
    return on;
}

// DS4_COPY_THP=1 (default ON; =0 rolls back to legacy thp_madvise_allowed()).
// Applies MADV_HUGEPAGE once at model load on copy_experts() >= 2 MiB buffers.
inline bool copy_thp_enabled() {
    static const bool on = parse_env_bool(std::getenv("DS4_COPY_THP"), true);
    return on;
}

// ============================================================================
// S68-B2: DS4_MULTI_ATTN max_t=64 Fix & Live B-Adaptive Hybrid Spec Policy
// ============================================================================
// Resolve MULTI_ATTN max_t for hybrid spipe row budgeting:
//   - DS4_MULTI_ATTN=0 -> 0 (unbounded by MULTI_ATTN scratch)
//   - DS4_MSCR_MAX_T set -> clamp(val, 16, 64)
//   - unset -> 64 (fixes legacy 32 clamp when DS4_MULTI_ATTN supports max_t=64)
inline int resolve_multi_attn_max_t(const char* multi_attn_env, const char* mscr_max_t_env) {
    if (multi_attn_env != nullptr && multi_attn_env[0] != '\0' && std::atoi(multi_attn_env) == 0) {
        return 0;
    }
    if (mscr_max_t_env != nullptr && mscr_max_t_env[0] != '\0') {
        return std::clamp(std::atoi(mscr_max_t_env), 16, 64);
    }
    return 64;
}

// DS4_PIPE_SPEC_HYBRID_B_ADAPT=1 (default ON in from_env; =0 disables B-adaptive tightening).
inline bool hybrid_b_adapt_enabled() {
    return parse_env_bool(std::getenv("DS4_PIPE_SPEC_HYBRID_B_ADAPT"), true);
}

// DS4_PIPE_SPEC_HYBRID_K_HI_BATCH: DSpark K ceiling for B=33..64 (default 2 -> K=2 @ B=33..48, K=1 @ B=49..64).
inline int hybrid_k_hi_batch() {
    return parse_env_int(std::getenv("DS4_PIPE_SPEC_HYBRID_K_HI_BATCH"), 2, 0, 8);
}

// Prevent legacy DS4_SPIPE_NOSPEC_MIN (e.g., =8) from sabotaging DS4_PIPE_SPEC_HYBRID=1
// when hybrid is explicitly managing row_budget <= 64 and max_slots <= 64.
inline bool group_nospec_applies(bool hybrid_enabled, int spipe_nospec_min, int eff_nn_sp) {
    if (hybrid_enabled) return false;
    return spipe_nospec_min > 0 && eff_nn_sp >= spipe_nospec_min;
}

struct BAdaptiveDsparkPlan {
    int k_lim = 0;        // max DSpark draft tokens K per selected slot (0 disables DSpark)
    int dspark_cap = 0;   // max DSpark-drafting slots per pipeline wave
    float ema_floor = 0.0f;
};

// Compute per-wave DSpark K ceiling, slot cap, and EMA floor adapted to live total
// active concurrency `total_active_b` (while preserving exact legacy S20 behavior when
// `b_adaptive == false` or `total_active_b <= 0`).
inline BAdaptiveDsparkPlan plan_b_adaptive_dspark(int total_active_b,
                                                  int nn,
                                                  int dspark_cap_base,
                                                  int k_hi,
                                                  int k_mid,
                                                  int k_lo,
                                                  int k_hi_batch,
                                                  float ema_mid,
                                                  float ema_min,
                                                  int max_slots,
                                                  bool b_adaptive) {
    BAdaptiveDsparkPlan p;
    const int base_cap = std::max(0, dspark_cap_base);
    if (!b_adaptive || total_active_b <= 0) {
        p.k_lim = (nn <= 2) ? k_hi : ((nn <= 4) ? k_mid : k_lo);
        p.dspark_cap = base_cap;
        p.ema_floor = (nn <= 2) ? 0.0f : ((nn <= 4) ? ema_mid : ema_min);
        return p;
    }
    const int eff_max = std::max(2, max_slots);
    // Above max_slots (default 64): strictly disable DSpark so high-concurrency waves
    // never blow T <= 64 or wake excess cold CPU experts (0-GPU-cost REST still runs).
    if (total_active_b > eff_max) {
        p.k_lim = 0;
        p.dspark_cap = 0;
        p.ema_floor = 1.0f;
        return p;
    }
    // B <= 8 (nn <= 2): full DSpark depth.
    if (total_active_b <= 8) {
        p.k_lim = std::max(0, k_hi);
        p.dspark_cap = base_cap;
        p.ema_floor = 0.0f;
        return p;
    }
    // B = 9..16 (nn = 3..4): K <= 3, moderate EMA gating.
    if (total_active_b <= 16) {
        p.k_lim = std::max(0, std::min(k_mid, 3));
        p.dspark_cap = base_cap;
        p.ema_floor = ema_mid;
        return p;
    }
    // B = 17..32 (nn = 5..8): K <= 2, selective EMA gating.
    if (total_active_b <= 32) {
        p.k_lim = std::max(0, std::min(k_lo, 2));
        p.dspark_cap = base_cap;
        p.ema_floor = ema_min;
        return p;
    }
    // B = 33..48 (nn = 9..12): K <= min(k_hi_batch, 2), selective top-4 high-EMA slots.
    if (total_active_b <= 48) {
        p.k_lim = std::max(0, std::min(k_hi_batch, 2));
        p.dspark_cap = std::min(base_cap, 4);
        p.ema_floor = std::max(ema_min, 0.78f);
        return p;
    }
    // B = 49..64 (nn = 13..16): K <= min(k_hi_batch, 1), selective top-3 high-EMA slots.
    p.k_lim = std::max(0, std::min(k_hi_batch, 1));
    p.dspark_cap = std::min(base_cap, 3);
    p.ema_floor = std::max(ema_min, 0.80f);
    return p;
}

// ============================================================================
// S68-B3b: Single-Pass O(nslots) Token Grouping for serve_lane() Reduction
// ============================================================================
struct TokenSlotGroup {
    int tok = 0;   // token index in [0, T)
    int off = 0;   // start offset in slot_indices / slot_weights
    int cnt = 0;   // number of CPU expert slots contributing to tok
};

// Groups `nslots` expert outputs by destination token `tok_of[sl]` in one O(nslots) pass,
// preserving strictly ascending slot order within each token for deterministic reduction.
inline void build_token_slot_groups(const int* tok_of,
                                    const float* wv,
                                    int nslots,
                                    int T,
                                    std::vector<TokenSlotGroup>& groups,
                                    std::vector<int>& slot_indices,
                                    std::vector<float>& slot_weights) {
    groups.clear();
    slot_indices.clear();
    slot_weights.clear();
    if (tok_of == nullptr || wv == nullptr || nslots <= 0 || T <= 0) return;

    std::vector<int> counts(static_cast<size_t>(T), 0);
    int total_valid = 0;
    for (int sl = 0; sl < nslots; ++sl) {
        const int t = tok_of[sl];
        if (t >= 0 && t < T) {
            ++counts[static_cast<size_t>(t)];
            ++total_valid;
        }
    }
    if (total_valid == 0) return;

    std::vector<int> write_pos(static_cast<size_t>(T), 0);
    int cur = 0;
    groups.reserve(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
        const int c = counts[static_cast<size_t>(t)];
        if (c > 0) {
            groups.push_back(TokenSlotGroup{t, cur, c});
            write_pos[static_cast<size_t>(t)] = cur;
            cur += c;
        }
    }
    slot_indices.resize(static_cast<size_t>(total_valid));
    slot_weights.resize(static_cast<size_t>(total_valid));
    for (int sl = 0; sl < nslots; ++sl) {
        const int t = tok_of[sl];
        if (t >= 0 && t < T) {
            const int dst = write_pos[static_cast<size_t>(t)]++;
            slot_indices[static_cast<size_t>(dst)] = sl;
            slot_weights[static_cast<size_t>(dst)] = wv[sl];
        }
    }
}

// ============================================================================
// S68-B3c: Cleanroom NUMA Whole-Expert Partitioner (Zero Cross-Socket Sharing)
// ============================================================================
struct NumaExpertItem {
    int entry_idx = 0;      // index into ents[]
    int token_weight = 1;   // number of tokens routed to this expert (>= 1)
    int pref_node = -1;     // home NUMA node in [0, num_nodes), or -1 if unpinned
};

struct NumaExpertPlan {
    std::vector<std::vector<int>> node_entries;   // per-node list of entry_idx
    std::vector<int> node_load;                   // per-node sum of token_weight
    int local_assigned = 0;                       // count assigned to home pref_node
    int rebalanced = 0;                           // count migrated to prevent socket starvation
};

// Partition whole experts across `num_nodes` NUMA pools so each expert runs
// gate+up -> h-quant -> down entirely on one socket (zero cross-socket atomic
// counters or intermediate activation sharing).
//   1. Home-pinned experts go to `pref_node` first (maximizing local DRAM BW).
//   2. Unpinned experts are LPT-assigned to the lightest-loaded socket.
//   3. Bounded work-stealing migrates lightest experts out of an overloaded
//      socket when skew exceeds `max_skew_ratio` (or another socket is empty
//      while `items.size() >= num_nodes`), avoiding 50% idle-core stalls.
inline NumaExpertPlan partition_whole_experts_numa(const std::vector<NumaExpertItem>& items,
                                                   int num_nodes,
                                                   int max_skew_ratio = 2) {
    NumaExpertPlan plan;
    const int np = std::max(1, num_nodes);
    const int skew = std::max(1, max_skew_ratio);
    plan.node_entries.resize(static_cast<size_t>(np));
    plan.node_load.assign(static_cast<size_t>(np), 0);
    if (items.empty()) return plan;

    struct WorkRef {
        int entry_idx;
        int weight;
        int pref_node;
    };
    std::vector<WorkRef> pinned, unpinned;
    pinned.reserve(items.size());
    unpinned.reserve(items.size());
    for (const NumaExpertItem& it : items) {
        const int w = std::max(1, it.token_weight);
        if (it.pref_node >= 0 && it.pref_node < np) {
            pinned.push_back(WorkRef{it.entry_idx, w, it.pref_node});
        } else {
            unpinned.push_back(WorkRef{it.entry_idx, w, -1});
        }
    }

    auto lpt_cmp = [](const WorkRef& a, const WorkRef& b) {
        if (a.weight != b.weight) return a.weight > b.weight;
        return a.entry_idx < b.entry_idx;
    };
    std::stable_sort(pinned.begin(), pinned.end(), lpt_cmp);
    std::stable_sort(unpinned.begin(), unpinned.end(), lpt_cmp);

    if (np == 1) {
        std::vector<WorkRef> all;
        all.reserve(items.size());
        all.insert(all.end(), pinned.begin(), pinned.end());
        all.insert(all.end(), unpinned.begin(), unpinned.end());
        std::stable_sort(all.begin(), all.end(), lpt_cmp);
        for (const WorkRef& r : all) {
            plan.node_entries[0].push_back(r.entry_idx);
            plan.node_load[0] += r.weight;
            if (r.pref_node == 0) ++plan.local_assigned;
        }
        return plan;
    }

    std::vector<std::vector<WorkRef>> buckets(static_cast<size_t>(np));
    for (const WorkRef& r : pinned) {
        buckets[static_cast<size_t>(r.pref_node)].push_back(r);
        plan.node_load[static_cast<size_t>(r.pref_node)] += r.weight;
        ++plan.local_assigned;
    }
    for (const WorkRef& r : unpinned) {
        int best = 0;
        for (int n = 1; n < np; ++n) {
            if (plan.node_load[static_cast<size_t>(n)] < plan.node_load[static_cast<size_t>(best)]) {
                best = n;
            }
        }
        buckets[static_cast<size_t>(best)].push_back(r);
        plan.node_load[static_cast<size_t>(best)] += r.weight;
    }

    // Bounded rebalance: migrate lightest item from heaviest node if skew > max_skew_ratio
    // (or a node is completely empty while another holds >= 2 experts).
    if (items.size() >= static_cast<size_t>(np)) {
        const size_t max_moves = items.size();
        for (size_t mv = 0; mv < max_moves; ++mv) {
            int hi = -1, lo = 0;
            for (int n = 0; n < np; ++n) {
                if (plan.node_load[static_cast<size_t>(n)] < plan.node_load[static_cast<size_t>(lo)]) {
                    lo = n;
                }
                if (buckets[static_cast<size_t>(n)].size() > 1u) {
                    if (hi < 0 || plan.node_load[static_cast<size_t>(n)] > plan.node_load[static_cast<size_t>(hi)]) {
                        hi = n;
                    }
                }
            }
            if (hi < 0 || hi == lo) break;
            const int hi_load = plan.node_load[static_cast<size_t>(hi)];
            const int lo_load = plan.node_load[static_cast<size_t>(lo)];
            const bool empty_starve = (lo_load == 0);
            const bool high_skew = (hi_load > std::max(1, lo_load) * skew);
            if (!empty_starve && !high_skew) break;

            // Pick lightest item on `hi` (prefer unpinned first, then smallest weight) to minimize cross-socket bytes.
            auto& hb = buckets[static_cast<size_t>(hi)];
            size_t pick = hb.size() - 1u;
            for (size_t i = hb.size(); i-- > 0;) {
                const bool pi_unp = (hb[i].pref_node < 0);
                const bool pk_unp = (hb[pick].pref_node < 0);
                if (hb[i].weight < hb[pick].weight || (hb[i].weight == hb[pick].weight && pi_unp && !pk_unp)) {
                    pick = i;
                }
            }
            const WorkRef moved = hb[pick];
            // Only move if it strictly improves balance (prevents ping-pong).
            if (lo_load + moved.weight >= hi_load) break;
            hb.erase(hb.begin() + static_cast<ptrdiff_t>(pick));
            buckets[static_cast<size_t>(lo)].push_back(moved);
            plan.node_load[static_cast<size_t>(hi)] -= moved.weight;
            plan.node_load[static_cast<size_t>(lo)] += moved.weight;
            if (moved.pref_node == hi) --plan.local_assigned;
            ++plan.rebalanced;
        }
    }

    for (int n = 0; n < np; ++n) {
        auto& b = buckets[static_cast<size_t>(n)];
        std::stable_sort(b.begin(), b.end(), lpt_cmp);
        plan.node_entries[static_cast<size_t>(n)].reserve(b.size());
        for (const WorkRef& r : b) {
            plan.node_entries[static_cast<size_t>(n)].push_back(r.entry_idx);
        }
    }
    return plan;
}

}  // namespace strata::ds4::s68
