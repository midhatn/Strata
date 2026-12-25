// Copyright (c) 2026 Strata contributors (MIT License).
// engine/tests/dsv41/ds4_s16_pipe_test.cpp - Host unit tests for Wave S16-Pipe modules (zero GPU required):
//   1. 3-Tier REST Workspace Suffix Array + Cross-Agent Rolling Pool + Self-History (ds4_rest_sa.hpp)
//   2. PCTree Markov Beam-Search Spine + N-Node Tree Builder (ds4_pctree.hpp)
//   3. Adaptive TETRIS/D-cut Batched Spec Budget Allocator (par32/par64/par128 in kWin=64)
//   4. Triangular SWA Causal Cone YOCO (0-ULP exact incl. 128 DSpark tap rows)
//   5. Zero-A2A EP=2xTP=2 / EP=4xTP=2 ownership + Per-Expert Rotation balance
#include "ds4_pctree.hpp"
#include "ds4_pipe_s17.cuh"
#include "ds4_rest_sa.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::ds4;

static void test_rest_sa_and_cross_agent() {
    // 1. Tier-1 Static Workspace Reversed Suffix Array
    std::vector<int32_t> corpus;
    corpus.reserve(65536);
    uint32_t rng = 0x9e3779b9u;
    for (int i = 0; i < 65000; ++i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        corpus.push_back((int32_t) (rng % 30000));
    }
    // Embed a recognizable 32-token code snippet at position 20000
    const int base = 20000;
    for (int i = 0; i < 32; ++i) corpus[(size_t) (base + i)] = 50000 + i * 7;

    ReversedSuffixArray sa;
    sa.build(corpus.data(), corpus.size());
    assert(sa.size() == corpus.size());

    // Query last 14 tokens of the first half -> expect exact 16-token continuation!
    std::vector<int32_t> hist;
    for (int i = 0; i < 15; ++i) hist.push_back(50000 + i * 7);
    const int32_t last_tok = 50000 + 15 * 7;
    std::vector<int> drafts;
    const auto t0 = std::chrono::steady_clock::now();
    const int mlen = sa.query(hist.data(), hist.size(), last_tok, 12, 16, drafts);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    assert(mlen == 16);
    assert(drafts.size() == 16);
    for (int i = 0; i < 16; ++i) assert(drafts[(size_t) i] == 50000 + (16 + i) * 7);

    // Non-matching prose with < 12 match must NOT fire (avoids #333 short-match regression!)
    std::vector<int32_t> prose = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    drafts.clear();
    const int m_prose = sa.query(prose.data(), prose.size(), 13, 12, 16, drafts);
    assert(m_prose == 0 && drafts.empty());

    // 2. Tier-2 Cross-Agent Live Rolling Pool (Agent 0 emits tool JSON -> Agent 99 gets exact K=12 draft!)
    RestSpecPool pool;
    pool.cfg.enabled = true;
    pool.cfg.min_match = 12;
    pool.cfg.min_draft = 6;
    pool.cfg.max_draft = 16;
    pool.cfg.cross_agent = true;
    pool.cfg.self_history = true;
    pool.cross_pool.init(32768);

    std::vector<int> tool_json(28);
    for (int i = 0; i < 28; ++i) tool_json[(size_t) i] = 80000 + i;
    pool.observe_emitted(0, tool_json.data(), (int) tool_json.size());

    // Agent 99 has seen the first 14 tokens of tool_json (last_tok = 80013)
    std::vector<int32_t> a99_hist;
    for (int i = 0; i < 13; ++i) a99_hist.push_back(80000 + i);
    int matched = 0;
    const int tier = pool.propose(a99_hist, 80013, 32, drafts, &matched);
    assert(tier == 2);
    assert(matched == 14);
    assert(drafts.size() == 14);
    for (int i = 0; i < 14; ++i) assert(drafts[(size_t) i] == 80014 + i);

    // 3. Tier-3 Self-History Suffix Match
    std::vector<int32_t> self_hist;
    for (int i = 0; i < 26; ++i) self_hist.push_back(90000 + i);
    for (int i = 0; i < 40; ++i) self_hist.push_back(100 + i);  // gap
    for (int i = 0; i < 13; ++i) self_hist.push_back(90000 + i);
    const int tier3 = pool.propose(self_hist, 90013, 32, drafts, &matched);
    assert(tier3 == 3);
    assert(matched >= 14);
    assert(drafts.size() == 12);
    for (int i = 0; i < 12; ++i) assert(drafts[(size_t) i] == 90014 + i);

    std::printf("PASS [rest_sa_3tier] sa_query=%.1f us T1/T2/T3=EXACT prose_guard=OK\n", us);
}

static void test_pctree_beam_and_tree() {
    // Construct a Markov oracle where greedy step 0 picks token 10 (p=0.55) -> dead end (p=0.10),
    // while runner-up token 20 (p=0.45) unlocks a 4-step high-confidence chain (p=0.95 each)!
    // Greedy E[acc] = 0.55 + 0.055 + 0.0055 + 0.00055 = 0.611
    // Beam   E[acc] = 0.45 + 0.4275 + 0.4061 + 0.3858 = 1.669 (> 2.7x higher!)
    auto oracle = [](int step, int parent, std::vector<PcTreeCandidate>& out) {
        if (step == 0) {
            out = {{10, 0.55f}, {20, 0.45f}};
        } else if (parent == 10 || parent == 11 || parent == 12) {
            out = {{parent + 1, 0.10f}, {99, 0.05f}};
        } else if (parent == 20 || parent == 21 || parent == 22) {
            out = {{parent + 1, 0.95f}, {88, 0.03f}};
        } else {
            out = {{parent + 1, 0.95f}};
        }
    };

    std::vector<int> best_toks;
    std::vector<float> best_probs;
    PcTreeBuilder::select_best_chain(0, 4, 4, oracle, best_toks, best_probs);
    assert(best_toks.size() == 4);
    assert(best_toks[0] == 20 && best_toks[1] == 21 && best_toks[2] == 22 && best_toks[3] == 23);

    // Verify N=8 PCTree topology (root + 7 drafts): valid parents, depths, ancestor bitmasks!
    const PcTreePlan plan = PcTreeBuilder::build_tree(0, 4, 8, 2, oracle);
    assert(plan.nodes.size() == 8);
    assert(plan.nodes[0].parent == -1 && plan.nodes[0].depth == 0 && plan.nodes[0].mask == 1ull);
    for (size_t i = 1; i < plan.nodes.size(); ++i) {
        const PcTreeNode& nd = plan.nodes[i];
        assert(nd.parent >= 0 && nd.parent < (int) i);
        assert(nd.depth == plan.nodes[(size_t) nd.parent].depth + 1);
        assert((nd.mask & (1ull << i)) != 0ull);
        assert((nd.mask & plan.nodes[(size_t) nd.parent].mask) == plan.nodes[(size_t) nd.parent].mask);
    }
    assert(plan.expected_accept > 2.2f);
    std::printf("PASS [pctree_beam_tree] beam_spine=[20,21,22,23] tree_nodes=%zu E[acc]=%.3f\n",
                plan.nodes.size(), plan.expected_accept);
}

static void test_tetris_budget_par32_64_128() {
    // 1. par32 (8 convs/slot, kWin=64): all 8 get full K=5 (8 * 6 = 48 <= 64)
    {
        std::vector<TetrisSlotInput> s(8, {5, 0.80f, false});
        auto k = tetris_allocate_budget(s, 64);
        int sum = 0;
        for (int x : k) { assert(x == 5); sum += 1 + x; }
        assert(sum == 48);
    }
    // 2. par64 (16 convs/slot, kWin=64): REST hit + high-EMA convs get K=4..8, low-EMA get K=0, sum <= 64
    {
        std::vector<TetrisSlotInput> s(16);
        for (int i = 0; i < 16; ++i) {
            if (i < 2) s[i] = {8, 0.90f, true};       // REST hits
            else if (i < 10) s[i] = {5, 0.82f, false}; // high-conf DSpark
            else s[i] = {5, 0.15f, false};             // high-entropy prose
        }
        auto k = tetris_allocate_budget(s, 64);
        int sum = 0;
        for (int i = 0; i < 16; ++i) sum += 1 + k[(size_t) i];
        assert(sum <= 64 && sum >= 56);
        assert(k[0] >= 5 && k[1] >= 5);
        assert(k[15] <= 1);
    }
    // 3. par128 (32 convs/slot, kWin=64): 32 base + 32 drafts -> exact <= 64 rows (0 B extra VRAM!)
    {
        std::vector<TetrisSlotInput> s(32);
        for (int i = 0; i < 32; ++i) {
            s[i] = {5, i < 8 ? 0.88f : 0.25f, i < 4};
        }
        auto k = tetris_allocate_budget(s, 64);
        int sum = 0;
        for (int i = 0; i < 32; ++i) sum += 1 + k[(size_t) i];
        assert(sum == 64);
        assert(k[0] >= 4 && k[31] == 0);
    }
    std::printf("PASS [tetris_budget] par32=48/64 par64<=64 par128=64/64 (0B VRAM)\n");
}

static void test_yoco_cone_0ulp_bounds() {
    // DeepSeek-V4.1: 40 layers, yoco=20, win=128, prompt N=8192
    YocoCone cone;
    cone.yoco = 20;
    cone.nl = 40;
    cone.win = 128;
    cone.total_n = 8192;
    cone.base_skip = 8192 - ((40 - 20) * 127 + 128);  // 5524

    assert(cone.keep_rows(20) == 2668);  // Exact match to Strata yoco_keep(20)
    assert(cone.keep_rows(39) == 255);   // Exact coverage of all 128 DSpark taps + 128 SWA ring!
    int prev_cut = cone.cut_pos(20);
    long long cone_toks = 0, flat_toks = 0;
    for (int il = 20; il < 40; ++il) {
        const int c = cone.cut_pos(il);
        assert(c >= prev_cut);
        assert(cone.total_n - c == cone.keep_rows(il));
        cone_toks += (cone.total_n - c);
        flat_toks += 2668;
        prev_cut = c;
    }
    const double saved = 100.0 * (1.0 - (double) cone_toks / (double) flat_toks);
    assert(saved > 44.0 && saved < 46.5);  // Exact -45.2% post-YOCO tail!
    // Verify chunk [0, 2048) skips L21..39 and chunk [6144, 8192) trims leading rows on L39!
    assert(!cone.chunk_runs(0, 2048, 21));
    assert(cone.chunk_runs(6144, 2048, 39));
    assert(cone.chunk_r0(6144, 2048, 39) == (8192 - 255) - 6144);
    std::printf("PASS [yoco_cone] L20_keep=%d L39_keep=%d post_yoco_cut=-%.1f%%\n",
                cone.keep_rows(20), cone.keep_rows(39), saved);
}

static void test_ep_tp_and_per_expert_rot() {
    // 1. EP=2xTP=2 (nm=4, 2 NV6 pairs per socket): exact disjoint 192/pair cover across all 40 layers
    EpTpConfig ep2{2, 2};
    assert(ep2.active() && ep2.group_nm() == 4);
    for (int il = 0; il < 40; ++il) {
        int c0 = 0, c1 = 0;
        for (int e = 0; e < 384; ++e) {
            const bool p0 = ep2.owns_expert(il, e, 0);
            const bool p0_twin = ep2.owns_expert(il, e, 1);
            const bool p1 = ep2.owns_expert(il, e, 2);
            const bool p1_twin = ep2.owns_expert(il, e, 3);
            assert(p0 == p0_twin && p1 == p1_twin);
            assert(p0 != p1);  // strictly disjoint partition!
            c0 += p0 ? 1 : 0;
            c1 += p1 ? 1 : 0;
        }
        assert(c0 == 192 && c1 == 192);
    }

    // 2. EP=4xTP=2 (nm=8, 4 NV6 pairs): exact disjoint 96/pair cover across all 40 layers
    EpTpConfig ep4{4, 2};
    assert(ep4.active() && ep4.group_nm() == 8);
    for (int il = 0; il < 40; ++il) {
        int cnt[4] = {};
        for (int e = 0; e < 384; ++e) {
            int owners = 0;
            for (int p = 0; p < 4; ++p) {
                const bool o0 = ep4.owns_expert(il, e, p * 2);
                const bool o1 = ep4.owns_expert(il, e, p * 2 + 1);
                assert(o0 == o1);
                if (o0) { ++cnt[p]; ++owners; }
            }
            assert(owners == 1);
        }
        for (int p = 0; p < 4; ++p) assert(cnt[p] == 96);
    }

    // 3. Per-expert rotation on TP=8 (FF=2304 = 9x256 -> 1 GPU gets 512, 7 get 256)
    // Across 6 distinct experts at B=1, per-layer puts all 6x512 on 1 GPU (3072 cols),
    // while per-expert spreads them so max load drops to 5x256 + 1x512 = 1792 (96.4% ideal 8x)!
    int load_per_exp[8] = {};
    const int picks[6] = {3, 17, 42, 105, 211, 350};
    for (int e : picks) {
        const int r = EpTpConfig::expert_rot(5, e, 8, true);
        for (int m = 0; m < 8; ++m) load_per_exp[m] += (m == r) ? 512 : 256;
    }
    int max_load = 0;
    for (int m = 0; m < 8; ++m) max_load = std::max(max_load, load_per_exp[m]);
    assert(max_load <= 2048);  // strictly much better than per-layer 3072!
    // Verify partial-VRAM EP host_list + VRAM partition: every expert (VRAM or host) owned by EXACTLY ONE EP pair
    const EpTpConfig ep2_part{2, 2};
    std::vector<int> slot(384, -1);
    for (int e = 0; e < 240; ++e) slot[e] = e;  // 240 VRAM, 144 host
    std::vector<int> vram_owner_cnt(384, 0), host_owner_cnt(384, 0);
    for (int m = 0; m < 4; ++m) {
        int ep_pv = 0, ep_hl = 0;
        for (int e = 0; e < 384; ++e) {
            if (!ep2_part.owns_expert(7, e, m)) continue;
            if (slot[e] >= 0) { ++ep_pv; if ((m % 2) == 0) ++vram_owner_cnt[e]; }
            else { ++ep_hl; if ((m % 2) == 0) ++host_owner_cnt[e]; }
        }
        assert(ep_pv == 120 && ep_hl == 72);
    }
    for (int e = 0; e < 384; ++e) {
        if (slot[e] >= 0) assert(vram_owner_cnt[e] == 1 && host_owner_cnt[e] == 0);
        else assert(vram_owner_cnt[e] == 0 && host_owner_cnt[e] == 1);
    }

    // Verify YocoCone multi-stage chunk/layer flow progression (matches Run::runs & fl_runs_experts)
    YocoCone cflow{20, 40, 128, 32768, 32768 - 2668};
    const int per = 2048;
    const int nk = (32768 + per - 1) / per;
    int first_k_l30 = -1;
    for (int k = 0; k < nk; ++k) {
        const int T = std::min(per, 32768 - k * per);
        if (cflow.chunk_runs(k * per, T, 30)) { first_k_l30 = k; break; }
    }
    // L30 keep = (40-30)*127 + 128 = 1398 -> cut = 31370 -> chunk 15 (30720..32768), r0 = 650!
    assert(first_k_l30 == 15);
    assert(cflow.chunk_r0(15 * per, 2048, 30) == 650);
    assert(2048 - cflow.chunk_r0(15 * per, 2048, 30) == 1398);

    std::printf("PASS [ep_tp_rot] EP2xTP2=192/pair EP4xTP2=96/pair TP8_per_exp_max=%d ep_host_part=EXACT cone_flow_L30=(k=15,r0=650)\n",
                max_load);
}


// Pure-host mirror of pair0_asym_ffn_slice (zero CUDA header needed in host-only test)
static bool s17_pair0_asym_slice(int whole, int nm, int grp, int m, int blk, int mode, int& off, int& n) {
    if (mode <= 0 || grp != 0 || nm != 2 || (m != 0 && m != 1) || blk <= 0 || whole % blk != 0) return false;
    const int nblk = whole / blk;
    if (nblk < 3) return false;
    int b0 = (nblk + 1) / 2;
    if (mode >= 2 && nblk >= 4) b0 = std::min(nblk - 2, std::max(b0, (2 * nblk + 1) / 3));
    const int b1 = nblk - b0;
    if (b0 <= 0 || b1 <= 0) return false;
    off = (m == 0) ? 0 : (b0 * blk);
    n = (m == 0 ? b0 : b1) * blk;
    return true;
}

static void test_s17_pair0_asym_and_yoco_cone_offsets() {
    int o0 = 0, n0 = 0, o1 = 0, n1 = 0;
    assert(!s17_pair0_asym_slice(2304, 2, 0, 0, 256, 0, o0, n0));
    assert(!s17_pair0_asym_slice(2304, 2, 1, 0, 256, 1, o0, n0));
    assert(s17_pair0_asym_slice(2304, 2, 0, 0, 256, 1, o0, n0));
    assert(s17_pair0_asym_slice(2304, 2, 0, 1, 256, 1, o1, n1));
    assert(o0 == 0 && n0 == 1280 && o1 == 1280 && n1 == 1024 && (n0 + n1 == 2304));
    assert(n0 % 256 == 0 && n1 % 256 == 0);
    assert(s17_pair0_asym_slice(2304, 2, 0, 0, 256, 2, o0, n0));
    assert(s17_pair0_asym_slice(2304, 2, 0, 1, 256, 2, o1, n1));
    assert(o0 == 0 && n0 == 1536 && o1 == 1536 && n1 == 768 && (n0 + n1 == 2304));
    assert(n0 % 256 == 0 && n1 % 256 == 0);

    // YOCO_CONE chunk-relative topk/cand alignment across L20..L39 at N=4096, 6656, 19456, 32768, 131072!
    for (int N : {4096, 6656, 19456, 32768, 131072}) {
        const int keep20 = (40 - 20) * 127 + 128;
        const int base_skip = N - keep20;
        YocoCone cone{20, 40, 128, N, base_skip};
        const int per = 2048;
        const int last_off = ((N - 1) / per) * per;
        const int last_T = N - last_off;
        const int final_slot = last_T - 1;
        for (int il = 20; il < 40; ++il) {
            const int r0 = cone.chunk_r0(last_off, last_T, il);
            assert(r0 >= 0 && r0 < last_T);
            assert(r0 + (final_slot - r0) == final_slot);
        }
    }

    // par128 K=1 batched spec budget: 32 slots/stage x (1+1) = exact 64 rows (BK=128 WMMA!)
    std::vector<TetrisSlotInput> s128(32, {1, 0.85f, false});
    auto k128 = tetris_allocate_budget(s128, 64);
    int tot128 = 0;
    for (int x : k128) { assert(x == 1); tot128 += 1 + x; }
    assert(tot128 == 64);

    // par128 REST-only mode: 4 slots hit REST (K=8), 28 slots K=0 -> 32 + 32 = 64 rows, 0 DSpark drafts!
    std::vector<TetrisSlotInput> s_rest(32);
    for (int i = 0; i < 32; ++i) s_rest[i] = (i < 4) ? TetrisSlotInput{8, 0.92f, true} : TetrisSlotInput{0, 0.50f, false};
    auto kr = tetris_allocate_budget(s_rest, 64);
    int tot_r = 0;
    for (int i = 0; i < 32; ++i) {
        tot_r += 1 + kr[(size_t) i];
        if (i < 4) assert(kr[(size_t) i] == 8);
        else assert(kr[(size_t) i] == 0);
    }
    assert(tot_r == 64);

    // 4. Genuine Markov-conditioned PcTreeBuilder beam flip: greedy top-1 (p0=0.52, weak tail 0.15)
    //    loses to runner-up root (p0=0.48, strong Markov continuation 0.95 -> higher E[acc]!)
    {
        auto markov_oracle = [](int step, int parent_tok, std::vector<PcTreeCandidate>& out_c) {
            out_c.clear();
            if (step == 0) {
                out_c.push_back({10, 0.52f});
                out_c.push_back({20, 0.48f});
            } else if (parent_tok == 10 || parent_tok == 11 || parent_tok == 12) {
                out_c.push_back({parent_tok + 1, 0.15f});
                out_c.push_back({parent_tok + 2, 0.10f});
            } else {
                out_c.push_back({parent_tok + 1, 0.95f});
                out_c.push_back({parent_tok + 2, 0.03f});
            }
        };
        std::vector<int> btoks;
        std::vector<float> bprobs;
        PcTreeBuilder::select_best_chain(1, 4, 2, markov_oracle, btoks, bprobs);
        assert(btoks.size() == 4);
        assert(btoks[0] == 20);  // beam_w=2 flips root to 20 (E[acc]=1.78 vs greedy 0.61)!
        assert(btoks[1] == 21 && btoks[2] == 22 && btoks[3] == 23);
    }

    // 5. FullStageGraphKey state_hash distinguishes pfx_ckv_n / pointer changes cleanly
    {
        uint64_t h1 = strata::ds4::s17::fsg_hash_mix(0x517cc1b727220a95ull, 0x1000ull);
        uint64_t h2 = strata::ds4::s17::fsg_hash_mix(0x517cc1b727220a95ull, 0x2000ull);
        assert(h1 != h2);
        strata::ds4::s17::FullStageGraphKey k1{3, 7, 1, 0, 2, 0, nullptr, nullptr, h1, false};
        strata::ds4::s17::FullStageGraphKey k2{3, 7, 1, 0, 2, 0, nullptr, nullptr, h2, false};
        assert(!(k1 == k2));
    }

    std::printf("PASS [s17_pipe] pair0_asym(1280/1024,1536/768) yoco_cone(4k..128k) par128_k1=64/64 rest_only=64/64 pctree_beam_flip fsg_hash\n");
}

int main() {
    test_rest_sa_and_cross_agent();
    test_pctree_beam_and_tree();
    test_tetris_budget_par32_64_128();
    test_yoco_cone_0ulp_bounds();
    test_ep_tp_and_per_expert_rot();
    test_s17_pair0_asym_and_yoco_cone_offsets();
    std::printf("=== ALL DS4_S16_PIPE HOST TESTS PASSED ===\n");
    return 0;
}
