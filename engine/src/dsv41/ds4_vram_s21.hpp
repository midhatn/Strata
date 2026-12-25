#pragma once
// Cleanroom Wave S21 Track 1: Layer-Concentrated CPU Expert Placement (DS4_CPU_EXP_CONCENTRATE)
//
// Packs a deficit GPU group's CPU-offloaded experts onto the fewest (or lowest-routing-mass)
// already non-FSG trunk layers (Tier 0: engram / kv_src / ix_src), preserving 384/384 VRAM
// residency on FSG-eligible trunk layers so DS4_FULL_STAGE_GRAPH, DS4_STAGE_GRAPH, and
// DS4_FFN_GRAPH stay active across the maximum number of layers at 0 B extra VRAM.
//
// Modes (opt-in, default 0 = legacy proportional placement):
//   DS4_CPU_EXP_CONCENTRATE=0 : disabled (bit-exact legacy placement).
//   DS4_CPU_EXP_CONCENTRATE=1 : minimum-victim concentration (packs deficit onto fewest
//                               non-FSG layers first -> maximizes 384/384 VRAM layers,
//                               STAGE_GRAPH/FFN_GRAPH coverage, and multi-layer FSG spans).
//   DS4_CPU_EXP_CONCENTRATE=2 : non-FSG minimum-routing-mass concentration (greedy marginal
//                               routing-mass / useful-bytes across all Tier-0 non-FSG layers
//                               before touching FSG layers -> identical multi-layer FSG spans
//                               with lower CPU routing mass and tighter TP twin balance).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace strata::ds4::vram_s21 {

inline int parse_concentrate_mode(const char* env_val) {
    if (env_val == nullptr || *env_val == '\0') return 0;
    const int v = std::atoi(env_val);
    if (v <= 0) return 0;
    return v >= 2 ? 2 : 1;
}

inline int cpu_exp_concentrate_mode() {
    return parse_concentrate_mode(std::getenv("DS4_CPU_EXP_CONCENTRATE"));
}

// Build cumulative coldest-k routing mass fractions cold_cum[0..n_exp] from raw profile counts.
// cold_cum[k] is the fraction in [0, 1] of layer routing mass carried by the k coldest experts.
// Falls back cleanly to uniform mass (k / n_exp) if prof_row is null or all-zero.
inline std::vector<double> build_cold_cum(const uint32_t* prof_row, int n_exp) {
    std::vector<double> cum(static_cast<size_t>(std::max(0, n_exp)) + 1u, 0.0);
    if (n_exp <= 0) return cum;
    if (prof_row == nullptr) {
        for (int k = 1; k <= n_exp; ++k) cum[static_cast<size_t>(k)] = static_cast<double>(k) / static_cast<double>(n_exp);
        return cum;
    }
    std::vector<uint32_t> sorted(prof_row, prof_row + n_exp);
    std::sort(sorted.begin(), sorted.end());
    double total = 0.0;
    for (uint32_t c : sorted) total += static_cast<double>(c);
    if (total <= 0.0) {
        for (int k = 1; k <= n_exp; ++k) cum[static_cast<size_t>(k)] = static_cast<double>(k) / static_cast<double>(n_exp);
        return cum;
    }
    double acc = 0.0;
    for (int k = 0; k < n_exp; ++k) {
        acc += static_cast<double>(sorted[static_cast<size_t>(k)]);
        cum[static_cast<size_t>(k + 1)] = acc / total;
    }
    return cum;
}

struct ConcLayerInput {
    int il = 0;                     // global trunk layer index
    int pass = 0;                   // multi-pass index (FSG spans require matching pass)
    int n_exp = 0;                  // total routed experts in this layer
    bool non_fsg = false;           // inherently non-FSG (eg >= 0 || kv_src || ix_src || untappable d_target)
    std::vector<double> unit;       // per-group-member byte cost per 1 VRAM expert (size == gnm)
    std::vector<double> cold_cum;   // cumulative coldest-k routing mass fraction (size == n_exp + 1)
};

// Classify each trunk layer in a group into 4 victim tiers (lower tier = evicted first):
//   Tier 0: inherently non-FSG (eg / kv_src / ix_src) -> 0 FSG spans broken.
//   Tier 1: isolated FSG-eligible layer (contiguous run len == 1 in same pass) -> 0 multi-layer FSG spans broken.
//   Tier 2: boundary of a multi-layer FSG-eligible run (len >= 2) -> shrinks span by 1 instead of splitting it.
//   Tier 3: interior of a multi-layer FSG-eligible run (len >= 3) -> last resort.
inline std::vector<int> classify_fsg_tiers(const std::vector<ConcLayerInput>& layers) {
    const size_t n = layers.size();
    std::vector<int> tier(n, 0);
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (layers[a].pass != layers[b].pass) return layers[a].pass < layers[b].pass;
        return layers[a].il < layers[b].il;
    });

    size_t i = 0;
    while (i < n) {
        const size_t idx0 = order[i];
        if (layers[idx0].non_fsg) {
            tier[idx0] = 0;
            ++i;
            continue;
        }
        size_t j = i;
        while (j + 1u < n) {
            const size_t cur = order[j];
            const size_t nxt = order[j + 1u];
            if (layers[nxt].non_fsg) break;
            if (layers[nxt].pass != layers[cur].pass) break;
            if (layers[nxt].il != layers[cur].il + 1) break;
            ++j;
        }
        const size_t run_len = j - i + 1u;
        for (size_t k = i; k <= j; ++k) {
            const size_t idx = order[k];
            if (run_len == 1u) {
                tier[idx] = 1;
            } else if (k == i || k == j) {
                tier[idx] = 2;
            } else {
                tier[idx] = 3;
            }
        }
        i = j + 1u;
    }
    return tier;
}

struct ConcGroupResult {
    std::vector<int> n_vram;        // final VRAM expert count per input layer
    std::vector<int> tiers;         // assigned FSG tier [0..3] per input layer
    std::vector<double> mem_used;   // final per-member trunk bytes used
    int total_evicted = 0;
    int partial_layers = 0;
    double est_cpu_mass_sum = 0.0;  // sum over layers of cold_cum[n_exp - n_vram]
};

// Solve layer-concentrated CPU expert placement for one GPU group.
// Guarantees:
//   - 0 <= n_vram[i] <= layers[i].n_exp
//   - mem_used[m] <= mem_rem[m] for every member m (whenever zero-expert budget >= 0)
//   - Preserves n_vram[i] >= min(min_vram_floor, n_exp) whenever feasible so tail borrowing
//     never shrinks prompt chunk size; falls back cleanly to floor=0 only if budget forces it.
inline ConcGroupResult concentrate_group_experts(const std::vector<ConcLayerInput>& layers,
                                                 const std::vector<double>& mem_rem,
                                                 int min_vram_floor,
                                                 int mode) {
    ConcGroupResult res;
    const size_t nl = layers.size();
    const size_t gnm = mem_rem.size();
    res.n_vram.resize(nl, 0);
    res.tiers = classify_fsg_tiers(layers);
    res.mem_used.assign(gnm, 0.0);
    if (nl == 0 || gnm == 0) return res;

    auto cold_at = [&](size_t i, int k) -> double {
        const auto& cc = layers[i].cold_cum;
        const int ne = layers[i].n_exp;
        if (k <= 0 || ne <= 0) return 0.0;
        if (k >= ne) return 1.0;
        if (cc.size() == static_cast<size_t>(ne) + 1u) return cc[static_cast<size_t>(k)];
        return static_cast<double>(k) / static_cast<double>(ne);
    };

    for (size_t i = 0; i < nl; ++i) {
        res.n_vram[i] = std::max(0, layers[i].n_exp);
        for (size_t m = 0; m < gnm && m < layers[i].unit.size(); ++m) {
            res.mem_used[m] += static_cast<double>(res.n_vram[i]) * layers[i].unit[m];
        }
    }

    auto over_budget = [&]() -> bool {
        for (size_t m = 0; m < gnm; ++m) {
            if (res.mem_used[m] > mem_rem[m] + 1e-6) return true;
        }
        return false;
    };

    auto useful_bytes = [&](size_t i, int k_evict) -> double {
        double gain = 0.0;
        for (size_t m = 0; m < gnm && m < layers[i].unit.size(); ++m) {
            const double ov = std::max(0.0, res.mem_used[m] - mem_rem[m]);
            if (ov > 0.0) {
                gain += std::min(ov, static_cast<double>(k_evict) * layers[i].unit[m]);
            }
        }
        return gain;
    };

    auto evict_one = [&](size_t i) {
        --res.n_vram[i];
        for (size_t m = 0; m < gnm && m < layers[i].unit.size(); ++m) {
            res.mem_used[m] -= layers[i].unit[m];
        }
    };

    const int eff_mode = (mode >= 2) ? 2 : 1;
    const int safe_floor = std::max(0, min_vram_floor);
    const int floor_passes[2] = {safe_floor, 0};
    const int n_passes = (safe_floor > 0) ? 2 : 1;

    if (over_budget()) {
        for (int fp = 0; fp < n_passes && over_budget(); ++fp) {
            const int fl = floor_passes[fp];
            for (int t = 0; t <= 3 && over_budget(); ++t) {
                if (eff_mode == 1) {
                    // Mode 1: Minimum victims -- select one victim at a time within tier t,
                    // drain it until budget is satisfied or it reaches floor before opening another.
                    for (size_t step = 0; step < nl && over_budget(); ++step) {
                        int best_i = -1;
                        bool best_clears = false;
                        double best_cost = 1e300;
                        int best_k = 1 << 30;
                        int best_il = 1 << 30;
                        for (size_t i = 0; i < nl; ++i) {
                            if (res.tiers[i] != t) continue;
                            const int layer_fl = std::min(fl, layers[i].n_exp);
                            const int cap = res.n_vram[i] - layer_fl;
                            if (cap <= 0) continue;
                            if (useful_bytes(i, 1) <= 0.0) continue;

                            // Minimum experts to evict from layer i alone to clear every over-budget member.
                            bool can_clear_all = true;
                            int k_need = 0;
                            for (size_t m = 0; m < gnm; ++m) {
                                const double ov = res.mem_used[m] - mem_rem[m];
                                if (ov <= 1e-6) continue;
                                const double um = (m < layers[i].unit.size()) ? layers[i].unit[m] : 0.0;
                                if (um <= 0.0) {
                                    can_clear_all = false;
                                    break;
                                }
                                const int km = static_cast<int>(std::ceil(ov / um));
                                if (km > cap) {
                                    can_clear_all = false;
                                    break;
                                }
                                k_need = std::max(k_need, km);
                            }

                            const int cur_ev = layers[i].n_exp - res.n_vram[i];
                            double cost = 1e300;
                            int cand_k = cap;
                            if (can_clear_all && k_need > 0) {
                                cost = cold_at(i, cur_ev + k_need) - cold_at(i, cur_ev);
                                cand_k = k_need;
                            } else {
                                const double dm = cold_at(i, cur_ev + cap) - cold_at(i, cur_ev);
                                const double ub = useful_bytes(i, cap);
                                if (ub <= 0.0) continue;
                                cost = (dm + 1e-12) / ub;
                                cand_k = cap;
                            }

                            // Prefer already-partial victims on pass 1 (floor=0) to avoid opening new victims,
                            // otherwise prefer candidates that clear the entire deficit alone, then lowest cost.
                            bool better = false;
                            if (best_i < 0) {
                                better = true;
                            } else if (can_clear_all != best_clears) {
                                better = can_clear_all;
                            } else if (std::abs(cost - best_cost) > 1e-12) {
                                better = cost < best_cost;
                            } else if (cand_k != best_k) {
                                better = cand_k < best_k;
                            } else {
                                better = layers[i].il < best_il;
                            }
                            if (better) {
                                best_i = static_cast<int>(i);
                                best_clears = can_clear_all;
                                best_cost = cost;
                                best_k = cand_k;
                                best_il = layers[i].il;
                            }
                        }
                        if (best_i < 0) break;
                        const size_t vi = static_cast<size_t>(best_i);
                        const int layer_fl = std::min(fl, layers[vi].n_exp);
                        while (over_budget() && res.n_vram[vi] > layer_fl && useful_bytes(vi, 1) > 0.0) {
                            evict_one(vi);
                        }
                    }
                } else {
                    // Mode 2: Greedy marginal-cost across all layers in tier t.
                    for (;;) {
                        if (!over_budget()) break;
                        int best_i = -1;
                        double best_sc = 1e300;
                        int best_il = 1 << 30;
                        for (size_t i = 0; i < nl; ++i) {
                            if (res.tiers[i] != t) continue;
                            const int layer_fl = std::min(fl, layers[i].n_exp);
                            if (res.n_vram[i] <= layer_fl) continue;
                            const double gain = useful_bytes(i, 1);
                            if (gain <= 0.0) continue;
                            const int cur_ev = layers[i].n_exp - res.n_vram[i];
                            const double dm = cold_at(i, cur_ev + 1) - cold_at(i, cur_ev);
                            const double sc = (dm + 1e-12) / gain;
                            if (best_i < 0 || sc < best_sc - 1e-15 ||
                                (std::abs(sc - best_sc) <= 1e-15 && layers[i].il < best_il)) {
                                best_i = static_cast<int>(i);
                                best_sc = sc;
                                best_il = layers[i].il;
                            }
                        }
                        if (best_i < 0) break;
                        evict_one(static_cast<size_t>(best_i));
                    }
                }
            }
        }

        // Top-up pass: reclaim any remaining budget slack strictly into already-partial victims
        // (highest marginal routing mass first) without ever creating a new partial layer.
        for (;;) {
            int best_i = -1;
            double best_dm = -1.0;
            int best_il = 1 << 30;
            for (size_t i = 0; i < nl; ++i) {
                if (res.n_vram[i] >= layers[i].n_exp) continue;
                bool fits = true;
                for (size_t m = 0; m < gnm && m < layers[i].unit.size(); ++m) {
                    if (res.mem_used[m] + layers[i].unit[m] > mem_rem[m] + 1e-6) {
                        fits = false;
                        break;
                    }
                }
                if (!fits) continue;
                const int cur_ev = layers[i].n_exp - res.n_vram[i];
                const double dm = cold_at(i, cur_ev) - cold_at(i, cur_ev - 1);
                if (best_i < 0 || dm > best_dm + 1e-15 ||
                    (std::abs(dm - best_dm) <= 1e-15 && layers[i].il < best_il)) {
                    best_i = static_cast<int>(i);
                    best_dm = dm;
                    best_il = layers[i].il;
                }
            }
            if (best_i < 0) break;
            const size_t bi = static_cast<size_t>(best_i);
            ++res.n_vram[bi];
            for (size_t m = 0; m < gnm && m < layers[bi].unit.size(); ++m) {
                res.mem_used[m] += layers[bi].unit[m];
            }
        }
    }

    for (size_t i = 0; i < nl; ++i) {
        const int ev = layers[i].n_exp - res.n_vram[i];
        res.total_evicted += ev;
        if (ev > 0) {
            ++res.partial_layers;
            res.est_cpu_mass_sum += cold_at(i, ev);
        }
    }
    return res;
}

// Slab arena OOM-trim candidate descriptor for physical 2 MiB page-rounding retry.
struct SlabTrimCand {
    int li = -1;
    bool mtp = false;
    bool is_partial = false;
    bool non_fsg = false;
    int nm_main = 0;
};

// Choose 1 expert to trim during contiguous slab OOM retry while preserving 384/384 FSG layers:
//   Pass 0: already-partial trunk layer (nm_main > min_main)
//   Pass 1: non-FSG trunk layer (nm_main > min_main)
//   Pass 2: any trunk layer (nm_main > min_main)
//   Pass 3: MTP fallback (nm_main > min_main)
inline int pick_slab_trim_victim(const std::vector<SlabTrimCand>& cands, int min_main = 4) {
    for (int pass = 0; pass < 4; ++pass) {
        int best_li = -1;
        int best_main = min_main;
        for (const SlabTrimCand& c : cands) {
            if (c.nm_main <= best_main) continue;
            if (pass == 0 && (c.mtp || !c.is_partial)) continue;
            if (pass == 1 && (c.mtp || !c.non_fsg)) continue;
            if (pass == 2 && c.mtp) continue;
            best_main = c.nm_main;
            best_li = c.li;
        }
        if (best_li >= 0) return best_li;
    }
    return -1;
}

struct FsgLayerSummary {
    int il = 0;
    int grp = 0;
    int pass = 0;
    bool non_fsg = false;
    bool full_vram = false;
};

struct FsgStats {
    int full_trunk = 0;
    int total_trunk = 0;
    int multi_spans = 0;
    int multi_span_layers = 0;
};

// Count full-VRAM trunk layers and maximal contiguous multi-layer FSG spans (length >= 2,
// matching grp, pass, !non_fsg, full_vram) for diagnostics and unit tests.
inline FsgStats compute_fsg_stats(const std::vector<FsgLayerSummary>& layers) {
    FsgStats st;
    st.total_trunk = static_cast<int>(layers.size());
    std::vector<FsgLayerSummary> sorted = layers;
    std::sort(sorted.begin(), sorted.end(), [](const FsgLayerSummary& a, const FsgLayerSummary& b) {
        return a.il < b.il;
    });
    for (const auto& l : sorted) {
        if (l.full_vram) ++st.full_trunk;
    }
    size_t i = 0;
    while (i < sorted.size()) {
        if (sorted[i].non_fsg || !sorted[i].full_vram) {
            ++i;
            continue;
        }
        size_t j = i;
        while (j + 1u < sorted.size()) {
            const auto& cur = sorted[j];
            const auto& nxt = sorted[j + 1u];
            if (nxt.non_fsg || !nxt.full_vram) break;
            if (nxt.grp != cur.grp || nxt.pass != cur.pass || nxt.il != cur.il + 1) break;
            ++j;
        }
        const int len = static_cast<int>(j - i + 1u);
        if (len >= 2) {
            ++st.multi_spans;
            st.multi_span_layers += len;
        }
        i = j + 1u;
    }
    return st;
}

}   // namespace strata::ds4::vram_s21
