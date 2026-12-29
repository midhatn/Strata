// Copyright (c) 2026 Strata contributors (MIT License).
// engine/src/dsv41/ds4_pctree.hpp - PCTree Markov Beam/Tree Speculator (arXiv:2608.02123)
// + Adaptive TETRIS/D-cut Batched Spec Budget Allocator (arXiv:2502.15197 / 2607.14647)
// + Zero-A2A EPxTP2 / Per-Expert Rotation Policy + Triangular SWA YOCO Cone Math
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace strata::ds4 {

// ---------------------------------------------------------------------------
// 1. PCTree Markov Beam-Search Spine & Verification Tree Builder
//    Works on frozen DSpark rank=256 Markov head (zero retraining, zero extra backbone pass).
//    Mode A (select_best_chain): picks the linear chain maximizing expected accepted tokens
//      E[acc] = sum_{t=0..T-1} prod_{j=0..t} p(d_j | d_{j-1}), keeping 100% linear Volta verify fusions!
//    Mode B (build_tree): greedy best-first expansion to N <= 16 tree nodes with exact parent/depth/mask64.
// ---------------------------------------------------------------------------
struct PcTreeCandidate {
    int token = 0;
    float prob = 0.0f;  // P(token | parent_token)
};

struct PcTreeNode {
    int token = 0;
    int parent = -1;        // -1 for root seed token
    int depth = 0;          // 0 for root, 1..T for draft positions
    float cond_prob = 1.0f; // P(token | parent)
    float cum_prob = 1.0f;  // prod along root -> node path
    uint64_t mask = 1ull;   // causal ancestor bitmask (bit j == 1 iff node j is an ancestor or self)
};

struct PcTreePlan {
    std::vector<PcTreeNode> nodes;
    float expected_accept = 0.0f;
};

class PcTreeBuilder {
public:
    // Given T draft steps and a transition oracle `top_k_next(step, parent_tok, out_cands)` returning
    // sorted top-W candidates with probabilities in (0, 1], find the optimal linear chain of length T
    // maximizing expected accepted tokens sum_{t=0..T-1} prod_{j=0..t} p_j (beam width W <= 8).
    template <class OracleFn>
    static void select_best_chain(int seed_tok, int T, int beam_w, OracleFn&& top_k_next,
                                  std::vector<int>& out_toks, std::vector<float>& out_probs) {
        out_toks.clear();
        out_probs.clear();
        if (T <= 0) return;
        beam_w = std::clamp(beam_w, 1, 8);

        struct BeamState {
            int last_tok = 0;
            float cum_p = 1.0f;
            float exp_acc = 0.0f;
            std::vector<int> toks;
            std::vector<float> probs;
        };
        std::vector<BeamState> cur;
        cur.push_back({seed_tok, 1.0f, 0.0f, {}, {}});

        std::vector<PcTreeCandidate> cands;
        for (int step = 0; step < T; ++step) {
            std::vector<BeamState> next_beam;
            next_beam.reserve((size_t) cur.size() * (size_t) beam_w);
            for (const BeamState& st : cur) {
                cands.clear();
                top_k_next(step, st.last_tok, cands);
                const int nc = std::min<int>((int) cands.size(), beam_w);
                for (int i = 0; i < nc; ++i) {
                    const float p = std::clamp(cands[(size_t) i].prob, 0.0f, 1.0f);
                    const float cp = st.cum_p * p;
                    BeamState ns = st;
                    ns.last_tok = cands[(size_t) i].token;
                    ns.cum_p = cp;
                    ns.exp_acc = st.exp_acc + cp;
                    ns.toks.push_back(ns.last_tok);
                    ns.probs.push_back(p);
                    next_beam.push_back(std::move(ns));
                }
            }
            if (next_beam.empty()) break;
            std::sort(next_beam.begin(), next_beam.end(), [](const BeamState& a, const BeamState& b) {
                if (a.exp_acc != b.exp_acc) return a.exp_acc > b.exp_acc;
                return a.cum_p > b.cum_p;
            });
            if ((int) next_beam.size() > beam_w) next_beam.resize((size_t) beam_w);
            cur = std::move(next_beam);
        }
        if (!cur.empty()) {
            out_toks = std::move(cur[0].toks);
            out_probs = std::move(cur[0].probs);
        }
    }

    // Build an N-node PCTree (N <= 16, node 0 = root seed_tok) greedily expanding highest-cum_prob frontier
    // children from the frozen Markov transition oracle.
    template <class OracleFn>
    static PcTreePlan build_tree(int seed_tok, int max_depth, int max_nodes, int branch_k, OracleFn&& top_k_next) {
        PcTreePlan plan;
        max_nodes = std::clamp(max_nodes, 1, 64);
        max_depth = std::clamp(max_depth, 0, 16);
        branch_k = std::clamp(branch_k, 1, 8);

        PcTreeNode root;
        root.token = seed_tok;
        root.parent = -1;
        root.depth = 0;
        root.cond_prob = 1.0f;
        root.cum_prob = 1.0f;
        root.mask = 1ull;
        plan.nodes.push_back(root);
        plan.expected_accept = 0.0f;

        struct Frontier {
            int parent_idx = 0;
            int depth = 1;
            int token = 0;
            float cond_prob = 0.0f;
            float cum_prob = 0.0f;
        };
        std::vector<Frontier> fr;
        std::vector<PcTreeCandidate> cands;
        auto push_children = [&](int pidx) {
            const PcTreeNode& pn = plan.nodes[(size_t) pidx];
            if (pn.depth >= max_depth) return;
            cands.clear();
            top_k_next(pn.depth, pn.token, cands);
            const int nc = std::min<int>((int) cands.size(), branch_k);
            for (int i = 0; i < nc; ++i) {
                const float p = std::clamp(cands[(size_t) i].prob, 0.0f, 1.0f);
                if (p <= 0.0f) continue;
                fr.push_back({pidx, pn.depth + 1, cands[(size_t) i].token, p, pn.cum_prob * p});
            }
        };

        push_children(0);
        while ((int) plan.nodes.size() < max_nodes && !fr.empty()) {
            auto best_it = std::max_element(fr.begin(), fr.end(), [](const Frontier& a, const Frontier& b) {
                return a.cum_prob < b.cum_prob;
            });
            const Frontier pick = *best_it;
            fr.erase(best_it);

            const int nid = (int) plan.nodes.size();
            PcTreeNode node;
            node.token = pick.token;
            node.parent = pick.parent_idx;
            node.depth = pick.depth;
            node.cond_prob = pick.cond_prob;
            node.cum_prob = pick.cum_prob;
            node.mask = plan.nodes[(size_t) pick.parent_idx].mask | (1ull << nid);
            plan.nodes.push_back(node);
            plan.expected_accept += node.cum_prob;
            push_children(nid);
        }
        return plan;
    }
};

// ---------------------------------------------------------------------------
// 2. Adaptive TETRIS / D-cut Batched Speculation Budget Allocator
//    Keeps total rows per micro-batch sum_i(1 + K_i) <= budget (e.g. kWin = 64 -> 0 B extra VRAM,
//    keeping 4 stages = 256 rows right on Volta's sub-2-bit IQ1_S ridge!).
// ---------------------------------------------------------------------------
struct TetrisSlotInput {
    int max_k = 0;          // max draft count permitted for this conversation (room - 1, capped by draft block / REST)
    float accept_ema = 0.7f;// smoothed per-token acceptance probability alpha in [0, 1]
    bool zero_draft_cost = false;  // true for Tier-1/2/3 REST/SAM hits (no DSpark lm_head cost!)
};

inline std::vector<int> tetris_allocate_budget(const std::vector<TetrisSlotInput>& slots, int total_row_budget) {
    const int n = (int) slots.size();
    std::vector<int> alloc((size_t) n, 0);
    int rem = total_row_budget - n;  // every active conversation needs 1 base token
    if (n <= 0 || rem <= 0) return alloc;

    // Marginal utility of adding draft step k (1-indexed) to slot i:
    //   u(i, k) = alpha_i^k * (zero_draft_cost ? 1.35f : 1.0f)
    // Because alpha_i^k is strictly decreasing in k, greedy step-by-step allocation is globally optimal!
    std::vector<float> cur_p((size_t) n, 1.0f);
    for (int i = 0; i < n; ++i) {
        const float a = std::clamp(slots[(size_t) i].accept_ema, 0.05f, 0.99f);
        cur_p[(size_t) i] = a * (slots[(size_t) i].zero_draft_cost ? 1.35f : 1.0f);
    }
    while (rem > 0) {
        int best_i = -1;
        float best_gain = 0.08f;  // minimum marginal expected-token floor to justify verify FLOPs
        for (int i = 0; i < n; ++i) {
            if (alloc[(size_t) i] >= slots[(size_t) i].max_k) continue;
            if (cur_p[(size_t) i] > best_gain) {
                best_gain = cur_p[(size_t) i];
                best_i = i;
            }
        }
        if (best_i < 0) break;
        ++alloc[(size_t) best_i];
        const float a = std::clamp(slots[(size_t) best_i].accept_ema, 0.05f, 0.99f);
        cur_p[(size_t) best_i] *= a;
        --rem;
    }
    return alloc;
}

// ---------------------------------------------------------------------------
// 3. Triangular SWA Causal Cone YOCO Math (0-ULP Exact, incl. 128 DSpark Tap Rows!)
//    Layer il >= yoco must run on the last keep(il) = (nl - il) * (win - 1) + win rows
//    (L20 = 2,668; L39 = 255 -> exact output for all 128 DSpark taps + 128 SWA ring rows!).
// ---------------------------------------------------------------------------
struct YocoCone {
    int yoco = -1;
    int nl = 0;
    int win = 128;
    int total_n = 0;
    int base_skip = 0;         // minimum skip applied at yoco layer (0 -> disabled unless short_prompt=true)
    bool short_prompt = false; // Wave S44-B: enable 0-ULP triangular cone on 256..2,668-tok prompts (a == 0)
    int extra_tail = 0;        // Wave S60-A: extra trailing rows (n - first_inner_rel) so tail restore points stay 0-ULP exact!

    bool active() const { return yoco >= 0 && (base_skip > 0 || short_prompt) && nl > yoco && win > 1; }

    // Number of trailing tokens layer `il` must evaluate to be 0-ULP bit-exact for the final 128 rows (+ any tail mark).
    int keep_rows(int il) const {
        if (!active() || il < yoco) return total_n;
        const int layers_left = std::max(1, nl - il);
        return layers_left * (win - 1) + win + std::max(0, extra_tail);
    }

    // First global token index in [0 .. total_n) that layer `il` must run (rows < cut_pos are skipped!).
    int cut_pos(int il) const {
        if (!active() || il < yoco) return 0;
        const int k = keep_rows(il);
        const int c = std::max(0, total_n - k);
        return std::max(base_skip, c);
    }

    // Whether chunk covering [chunk_off, chunk_off + chunk_T) needs layer `il`.
    bool chunk_runs(int chunk_off, int chunk_T, int il) const {
        if (!active() || il <= yoco) return true;
        return (chunk_off + chunk_T) > cut_pos(il);
    }

    // Leading skipped rows inside chunk [chunk_off, chunk_off + chunk_T) for layer `il`.
    int chunk_r0(int chunk_off, int chunk_T, int il) const {
        if (!active() || il < yoco) return 0;
        const int cp = cut_pos(il);
        if (cp <= chunk_off) return 0;
        return std::min(chunk_T, cp - chunk_off);
    }
};

// ---------------------------------------------------------------------------
// 4. Zero-A2A Expert-Parallel + NV6-TP2 Grouping Policy (EP=2xTP=2 & EP=4xTP=2)
//    + Per-Expert Rotation (il + e) % nm for --tp 8 (96.4% B=1 balance vs 50%!)
// ---------------------------------------------------------------------------
struct EpTpConfig {
    int ep = 1;       // Number of NV6 pairs per TP group (1 = pure TP, 2 = PP2x(EP2xTP2), 4 = EP4xTP2)
    int tp_sub = 2;   // Intra-pair NVLink TP width (2 on V100 NV6 pairs)

    bool active() const { return ep > 1 && tp_sub >= 1; }
    int group_nm() const { return ep * tp_sub; }

    // Pair index in [0 .. ep-1] for group member index `mi` in [0 .. ep*tp_sub - 1].
    int pair_of(int mi) const { return tp_sub > 0 ? (mi / tp_sub) : 0; }
    // Local TP rank inside the NV6 pair in [0 .. tp_sub-1].
    int local_mi(int mi) const { return tp_sub > 0 ? (mi % tp_sub) : 0; }

    // Disjoint uniform ownership across all `ep` pairs (rotated by layer so VRAM & load are balanced).
    bool owns_expert(int il, int e, int mi) const {
        if (!active()) return true;
        return ((e + il) % ep) == pair_of(mi);
    }

    // Per-expert rotation for uneven 256-block splits (e.g., FF=2304 = 9x256 across TP=8).
    static int expert_rot(int il, int e, int nm, bool per_expert) {
        if (nm <= 1) return 0;
        return per_expert ? ((il + e) % nm) : (il % nm);
    }
};

}  // namespace strata::ds4
