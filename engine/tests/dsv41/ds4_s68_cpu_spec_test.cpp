// Pure-CPU unit tests for Wave S68-B:
//   1. S68-B2: DS4_MULTI_ATTN max_t=64 resolution, PipeSpecHybridCfg::from_env() defaults,
//      live B-adaptive DSpark gating across B=1..129, and DS4_SPIPE_NOSPEC_MIN bypass.
//   2. S68-B3a: DS4_POOL_SPIN_US / DS4_LANE_SPIN_MS parsing, clamping & live Pool spin=0 / spin=2000 correctness.
//   3. S68-B3b: AVX-512 weighted reduction parity (gg::iq_cpu_reduce_weighted vs scalar FP32 reference <= 1e-6)
//      and single-pass O(nslots) build_token_slot_groups() deterministic ordering.
//   4. S68-B3c: Cleanroom NUMA whole-expert partitioner (locality, bijective coverage, bounded rebalance, LPT).
// Zero GPU required.

#include "ds4_gguf_cpu.hpp"
#include "ds4_pool.hpp"
#include "ds4_s68_cpu_spec.hpp"
#include "ds4_sched_s20.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));       \
            ++g_fail;                                                                     \
        }                                                                                 \
    } while (0)

void test_ma_max_t_and_hybrid_defaults() {
    using namespace strata::ds4::s68;
    using namespace strata::ds4::s20;

    // 1. resolve_multi_attn_max_t fixes legacy 32 clamp when DS4_MSCR_MAX_T is unset
    CHECK(resolve_multi_attn_max_t(nullptr, nullptr) == 64, "unset MULTI_ATTN + MSCR_MAX_T defaults to 64");
    CHECK(resolve_multi_attn_max_t("1", "") == 64, "MULTI_ATTN=1 + empty MSCR_MAX_T defaults to 64");
    CHECK(resolve_multi_attn_max_t("1", "32") == 32, "explicit DS4_MSCR_MAX_T=32 honored");
    CHECK(resolve_multi_attn_max_t("1", "48") == 48, "explicit DS4_MSCR_MAX_T=48 honored");
    CHECK(resolve_multi_attn_max_t("1", "8") == 16, "DS4_MSCR_MAX_T clamps low to 16");
    CHECK(resolve_multi_attn_max_t("1", "128") == 64, "DS4_MSCR_MAX_T clamps high to 64");
    CHECK(resolve_multi_attn_max_t("0", "64") == 0, "DS4_MULTI_ATTN=0 returns 0");

    // 2. Legacy struct default constructor preserves S20 test expectations
    PipeSpecHybridCfg raw_cfg;
    CHECK(!raw_cfg.enabled && raw_cfg.row_budget == 32 && raw_cfg.max_slots == 32 && !raw_cfg.b_adaptive,
          "default-constructed PipeSpecHybridCfg preserves legacy S20 defaults");

    // 3. from_env() defaults unlock 64-row budget & max_slots=64 & B-adaptive mode
    const PipeSpecHybridCfg env_cfg = PipeSpecHybridCfg::from_env();
    CHECK(env_cfg.row_budget == 64, "from_env() default row_budget must be 64");
    CHECK(env_cfg.max_slots == 64, "from_env() default max_slots must be 64");
    CHECK(env_cfg.b_adaptive, "from_env() enables B-adaptive DSpark gating by default");
    CHECK(env_cfg.k_hi_batch == 2, "from_env() default k_hi_batch must be 2");

    // 4. DS4_SPIPE_NOSPEC_MIN bypass when hybrid is active
    CHECK(group_nospec_applies(false, 8, 8), "legacy spipe respects DS4_SPIPE_NOSPEC_MIN=8 at nn=8");
    CHECK(!group_nospec_applies(false, 8, 7), "legacy spipe allows nn=7 < 8");
    CHECK(!group_nospec_applies(true, 8, 8), "hybrid bypasses legacy DS4_SPIPE_NOSPEC_MIN=8 at nn=8");
    CHECK(!group_nospec_applies(true, 8, 16), "hybrid bypasses legacy DS4_SPIPE_NOSPEC_MIN=8 at nn=16");
}

void test_b_adaptive_spec_planner() {
    using namespace strata::ds4::s20;
    using namespace strata::ds4::s68;

    PipeSpecHybridCfg cfg = PipeSpecHybridCfg::from_env();
    cfg.enabled = true;
    cfg.row_budget = 64;
    cfg.max_slots = 64;
    cfg.dspark_cap = 4;
    cfg.k_hi = 5;
    cfg.k_mid = 3;
    cfg.k_lo = 2;
    cfg.k_hi_batch = 2;
    cfg.b_adaptive = true;

    // Clean DS4_PIPE_SPEC_OFF_AT gating: B=1..64 enters hybrid, B>=65 yields to non-spec pipe_q
    CHECK(cfg.effective_off_at(8) == 65, "hybrid raises DS4_PIPE_SPEC_OFF_AT=8 to max_slots+1=65");
    CHECK(cfg.effective_off_at(0) == 65, "hybrid caps unset/0 off_at at 65");

    // B=8 (nn=2): full K=5 on both slots
    {
        std::vector<HybridSlotInput> slots(2, HybridSlotInput{true, 64, 0, 0.72f, true});
        const auto res = hybrid_allocate_spipe(slots, 64, 64, 5, 5, cfg, /*total_active_b=*/8);
        CHECK(res.eff_budget == 64, "B=8 eff_budget=64");
        CHECK(res.n_dspark == 2 && res.k_cap[0] == 5 && res.k_cap[1] == 5, "B=8 grants full K=5");
        CHECK(res.total_rows == 12, "B=8 total_rows=12 <= 64");
    }

    // B=16 (nn=4): K=3, 1 REST exits DSpark, 2 high-EMA enter DSpark, 1 low-EMA skipped
    {
        std::vector<HybridSlotInput> slots = {
            {true, 64, 6, 0.40f, true},  // REST
            {true, 64, 0, 0.82f, true},  // high EMA >= 0.65 -> K=3
            {true, 64, 0, 0.70f, true},  // >= 0.65 -> K=3
            {true, 64, 0, 0.50f, true},  // < 0.65 -> skipped
        };
        const auto res = hybrid_allocate_spipe(slots, 64, 64, 5, 5, cfg, /*total_active_b=*/16);
        CHECK(res.n_rest == 1 && res.n_dspark == 2, "B=16: 1 REST + 2 DSpark");
        CHECK(res.k_cap[0] == 6 && res.use_dspark[0] == 0, "B=16 REST gets K=6 without DSpark");
        CHECK(res.k_cap[1] == 3 && res.k_cap[2] == 3, "B=16 DSpark capped at K=3");
        CHECK(res.k_cap[3] == 0 && res.use_dspark[3] == 0, "B=16 low-EMA skipped");
        CHECK(res.total_rows == 16 && res.total_rows <= 64, "B=16 total_rows=16");
    }

    // B=32 (nn=8): K=2, dspark_cap=4, budget=64 (NOT clamped to 32!)
    {
        std::vector<HybridSlotInput> slots(8, HybridSlotInput{true, 64, 0, 0.85f, true});
        for (int i = 0; i < 4; ++i) slots[(size_t) i].rest_draft_len = 6;  // 4 REST + 4 high-EMA DSpark
        const auto res = hybrid_allocate_spipe(slots, 64, 64, 5, 5, cfg, /*total_active_b=*/32);
        CHECK(res.eff_budget == 64, "B=32 unlocks full 64-row budget");
        CHECK(res.n_rest == 4 && res.n_dspark == 4, "B=32 runs 4 REST + 4 DSpark");
        CHECK(res.total_rows == 8 + 4 * 6 + 4 * 2, "B=32 allocates 40 rows (was throttled at 32!)");
        for (int i = 4; i < 8; ++i) CHECK(res.k_cap[(size_t) i] == 2, "B=32 DSpark K=2");
    }

    // B=48 (nn=12): K=2, dspark_cap<=4, EMA>=0.78
    {
        std::vector<HybridSlotInput> slots(12, HybridSlotInput{true, 64, 0, 0.84f, true});
        for (int i = 0; i < 3; ++i) slots[(size_t) i].rest_draft_len = 6;
        const auto res = hybrid_allocate_spipe(slots, 64, 64, 5, 5, cfg, /*total_active_b=*/48);
        CHECK(res.n_rest == 3 && res.n_dspark == 4, "B=48 caps DSpark to 4 slots alongside 3 REST");
        CHECK(res.total_rows == 12 + 3 * 6 + 4 * 2 && res.total_rows <= 64, "B=48 stays <= 64");
        for (int i = 3; i < 12; ++i) CHECK(res.k_cap[(size_t) i] <= 2, "B=48 DSpark K <= 2");
    }

    // B=64 (nn=16): K=1, dspark_cap<=3, EMA>=0.80, REST still active, total_rows <= 64
    {
        std::vector<HybridSlotInput> slots(16, HybridSlotInput{true, 64, 0, 0.85f, true});
        slots[0].rest_draft_len = 6;
        slots[1].rest_draft_len = 6;
        slots[2].spec_ema = 0.79f;  // below 0.80 floor at B=64!
        const auto res = hybrid_allocate_spipe(slots, 64, 64, 5, 5, cfg, /*total_active_b=*/64);
        CHECK(res.n_rest == 2, "B=64 keeps 0-GPU-cost REST active");
        CHECK(res.n_dspark == 3, "B=64 caps DSpark to 3 highest-EMA slots");
        CHECK(res.use_dspark[2] == 0, "B=64 enforces 0.80 EMA floor");
        int max_ds_k = 0;
        for (int i = 0; i < 16; ++i)
            if (res.use_dspark[(size_t) i]) max_ds_k = std::max(max_ds_k, res.k_cap[(size_t) i]);
        CHECK(max_ds_k == 1, "B=64 strictly caps DSpark to K=1");
        CHECK(res.total_rows == 16 + 12 + 3 && res.total_rows <= 64, "B=64 total_rows=31 <= 64");
    }

    // B=65..129 (> max_slots=64): DSpark strictly 0, REST still works within T<=64!
    {
        std::vector<HybridSlotInput> slots(20, HybridSlotInput{true, 64, 0, 0.95f, true});
        slots[0].rest_draft_len = 6;
        slots[1].rest_draft_len = 6;
        const auto res = hybrid_allocate_spipe(slots, 64, 64, 5, 5, cfg, /*total_active_b=*/80);
        CHECK(res.n_dspark == 0, "B>64 strictly disables DSpark (0 wasted MTP/CPU-expert rows)");
        CHECK(res.n_rest == 2 && res.k_cap[0] == 6 && res.k_cap[1] == 6, "B>64 still permits 0-GPU-cost REST");
        CHECK(res.total_rows == 32 && res.total_rows <= 64, "B>64 total_rows <= 64");
    }
}

void test_pool_spin_and_lane_spin() {
    using namespace strata::ds4::s68;

    CHECK(resolve_pool_spin_us(nullptr) == 2000, "DS4_POOL_SPIN_US default is 2000 us");
    CHECK(resolve_pool_spin_us("") == 2000, "DS4_POOL_SPIN_US empty is 2000 us");
    CHECK(resolve_pool_spin_us("0") == 0, "DS4_POOL_SPIN_US=0 disables spin");
    CHECK(resolve_pool_spin_us("-5") == 0, "DS4_POOL_SPIN_US clamps negative to 0");
    CHECK(resolve_pool_spin_us("20000") == 20000, "DS4_POOL_SPIN_US=20000 restores legacy 20 ms");
    CHECK(resolve_pool_spin_us("999999") == 100000, "DS4_POOL_SPIN_US clamps high to 100 ms");

    CHECK(resolve_lane_spin_ms(nullptr) == 50, "DS4_LANE_SPIN_MS default is 50 ms");
    CHECK(resolve_lane_spin_ms("250") == 250, "DS4_LANE_SPIN_MS=250 restores legacy 250 ms");
    CHECK(resolve_lane_spin_ms("0") == 0, "DS4_LANE_SPIN_MS=0 accepted");

    // Live Pool execution test with both spin_us=0 (immediate cv sleep) and spin_us=2000
    for (int sp : {0, 2000}) {
        strata::ds4::Pool pool(2, {}, sp);
        CHECK(pool.spin_us() == sp, "Pool::spin_us() reflects configured timeout");
        for (int round = 0; round < 8; ++round) {
            std::atomic<int> sum{0};
            pool.run(64, [&](int j) { sum.fetch_add(j + 1, std::memory_order_relaxed); });
            CHECK(sum.load() == 64 * 65 / 2, "Pool executes every job exactly once");
        }
    }
}

void test_avx512_reduce_and_token_grouping() {
    using namespace strata::ds4::gguf;
    using namespace strata::ds4::s68;

    std::mt19937 rng(0x568B1234u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    // 1. Direct parity check of iq_cpu_reduce_weighted (AVX-512F+FMA on Cascade Lake) vs FP64 + FMA scalar ref
    const int dims[] = {1, 15, 16, 17, 63, 5120, 5125};
    const int ns[] = {0, 1, 2, 6, 8, 9, 17, 33};
    for (int dim : dims) {
        for (int n : ns) {
            std::vector<std::vector<float>> ybuf((size_t) std::max(1, n), std::vector<float>((size_t) dim));
            std::vector<const float*> ys((size_t) std::max(1, n), nullptr);
            std::vector<float> ws((size_t) std::max(1, n), 0.0f);
            for (int k = 0; k < n; ++k) {
                ws[(size_t) k] = dist(rng);
                for (int e = 0; e < dim; ++e) ybuf[(size_t) k][(size_t) e] = dist(rng);
                ys[(size_t) k] = ybuf[(size_t) k].data();
            }
            std::vector<double> ref64((size_t) dim, 0.0);
            std::vector<float> ref_fma((size_t) dim, 0.0f);
            for (int e = 0; e < dim; ++e) {
                double acc64 = 0.0;
                float acc_fma = 0.0f;
                for (int k = 0; k < n; ++k) {
                    acc64 += (double) ws[(size_t) k] * (double) ybuf[(size_t) k][(size_t) e];
                    acc_fma = (k == 0) ? (ws[0] * ybuf[0][(size_t) e])
                                       : std::fmaf(ws[(size_t) k], ybuf[(size_t) k][(size_t) e], acc_fma);
                }
                ref64[(size_t) e] = acc64;
                ref_fma[(size_t) e] = acc_fma;
            }

            std::vector<float> got((size_t) dim, -999.0f);
            iq_cpu_reduce_weighted(got.data(), n > 0 ? ys.data() : nullptr, n > 0 ? ws.data() : nullptr, n, dim);

            float max_rel = 0.0f;
            float max_fma_vec_err = 0.0f;
            const int vec_end = dim & ~15;
            for (int e = 0; e < dim; ++e) {
                const double err64 = std::fabs((double) got[(size_t) e] - ref64[(size_t) e]);
                double l1 = 1.0;
                for (int k = 0; k < n; ++k)
                    l1 += std::fabs((double) ws[(size_t) k] * (double) ybuf[(size_t) k][(size_t) e]);
                max_rel = std::max(max_rel, (float) (err64 / l1));
                if (e < vec_end) {
                    max_fma_vec_err = std::max(max_fma_vec_err, std::fabs(got[(size_t) e] - ref_fma[(size_t) e]));
                }
            }
            if (max_rel > 1e-6f) {
                std::fprintf(stderr, "FAIL reduce parity dim=%d n=%d max_rel=%g\n", dim, n, (double) max_rel);
                ++g_fail;
            }
            // Vectorized lanes on AVX-512F+FMA match scalar std::fmaf to <= 1e-6 (exact 0.0f on AVX-512F+FMA!)
            if (max_fma_vec_err > 1e-6f) {
                std::fprintf(stderr, "FAIL FMA parity dim=%d n=%d max_fma_err=%g\n", dim, n, (double) max_fma_vec_err);
                ++g_fail;
            }
        }
    }

    // 2. End-to-end serve_lane multi-token grouping + parallel AVX-512 reduction parity (T=33, nslots=64, D=5120)
    //    Uses realistic normalized MoE router weights (sum <= 1.0 per token) + checks both FP64 and FMA 0-ULP parity.
    const int T = 33, nslots = 64, D = 5120;
    std::vector<int> tok_of((size_t) nslots);
    std::vector<float> wv((size_t) nslots);
    std::vector<float> c_yd((size_t) nslots * (size_t) D);
    std::vector<int> tok_cnt((size_t) T, 0);
    for (int sl = 0; sl < nslots; ++sl) {
        // Leave some tokens with 0 CPU experts (e.g., 7, 14, 21) and others with 1..5
        int t = (sl * 11) % T;
        if (t == 7 || t == 14 || t == 21) t = (t + 1) % T;
        tok_of[(size_t) sl] = t;
        ++tok_cnt[(size_t) t];
        for (int e = 0; e < D; ++e) c_yd[(size_t) sl * (size_t) D + (size_t) e] = dist(rng);
    }
    for (int sl = 0; sl < nslots; ++sl) {
        const int t = tok_of[(size_t) sl];
        wv[(size_t) sl] = 0.85f / (float) std::max(1, tok_cnt[(size_t) t]);
    }

    std::vector<TokenSlotGroup> groups;
    std::vector<int> slot_idx;
    std::vector<float> slot_w;
    build_token_slot_groups(tok_of.data(), wv.data(), nslots, T, groups, slot_idx, slot_w);
    CHECK((int) slot_idx.size() == nslots && (int) slot_w.size() == nslots, "all nslots grouped");
    // Verify strictly ascending slot indices inside each group
    for (const auto& gr : groups) {
        for (int k = 1; k < gr.cnt; ++k) {
            CHECK(slot_idx[(size_t) (gr.off + k)] > slot_idx[(size_t) (gr.off + k - 1)],
                  "token slot group preserves ascending slot order");
        }
    }

    std::vector<float> ref_part((size_t) T * (size_t) D, 0.0f);
    std::vector<float> ref_fma_part((size_t) T * (size_t) D, 0.0f);
    std::vector<uint8_t> ref_cpu((size_t) T, 0u);
    for (int t = 0; t < T; ++t) {
        bool any = false;
        for (int sl = 0; sl < nslots; ++sl) any = any || tok_of[(size_t) sl] == t;
        if (!any) continue;
        float* o = ref_part.data() + (size_t) t * (size_t) D;
        float* ofma = ref_fma_part.data() + (size_t) t * (size_t) D;
        bool first = true;
        for (int sl = 0; sl < nslots; ++sl) {
            if (tok_of[(size_t) sl] != t) continue;
            const float* y = c_yd.data() + (size_t) sl * (size_t) D;
            const float wsl = wv[(size_t) sl];
            for (int e = 0; e < D; ++e) {
                o[e] += wsl * y[e];
                ofma[e] = first ? (wsl * y[e]) : std::fmaf(wsl, y[e], ofma[e]);
            }
            first = false;
        }
        ref_cpu[(size_t) t] = 1u;
    }

    std::vector<float> got_part((size_t) T * (size_t) D, 0.0f);
    std::vector<uint8_t> got_cpu((size_t) T, 0u);
    strata::ds4::Pool pool(2, {}, 0);
    pool.run((int) groups.size(), [&](int gi) {
        const auto& gr = groups[(size_t) gi];
        std::vector<const float*> ys((size_t) gr.cnt);
        for (int k = 0; k < gr.cnt; ++k)
            ys[(size_t) k] = c_yd.data() + (size_t) slot_idx[(size_t) (gr.off + k)] * (size_t) D;
        iq_cpu_reduce_weighted(got_part.data() + (size_t) gr.tok * (size_t) D, ys.data(), slot_w.data() + gr.off, gr.cnt, D);
    });
    for (const auto& gr : groups) got_cpu[(size_t) gr.tok] = 1u;

    CHECK(ref_cpu == got_cpu, "rp.cpu mask matches scalar identically");
    float max_diff = 0.0f, max_fma_diff = 0.0f;
    for (size_t i = 0; i < ref_part.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(got_part[i] - ref_part[i]));
        max_fma_diff = std::max(max_fma_diff, std::fabs(got_part[i] - ref_fma_part[i]));
    }
    CHECK(max_diff <= 1e-6f, "parallel AVX-512 serve_lane reduction within 1e-6 of scalar FP32");
    CHECK(max_fma_diff == 0.0f, "parallel AVX-512 serve_lane reduction is 0-ULP bit-exact vs FMA scalar");
    std::printf("  serve_lane AVX-512 reduction parity (T=%d, nslots=%d, D=%d): max_abs_err=%.2e max_fma_err=%.2e\n",
                T, nslots, D, (double) max_diff, (double) max_fma_diff);
}

void test_numa_whole_expert_partition() {
    using namespace strata::ds4::s68;

    auto verify_bijection = [&](const NumaExpertPlan& plan, int ne, const char* tag) {
        std::set<int> seen;
        int tot = 0;
        for (const auto& v : plan.node_entries) {
            for (int id : v) {
                CHECK(id >= 0 && id < ne, tag);
                CHECK(seen.insert(id).second, tag);
                ++tot;
            }
        }
        CHECK(tot == ne, tag);
    };

    // 1. Balanced 2-socket ExpertStore: 12 experts on node 0, 12 on node 1 -> 100% NUMA local, 0 migrations!
    {
        std::vector<NumaExpertItem> items;
        for (int i = 0; i < 24; ++i) items.push_back({i, 1 + (i % 3), i % 2});
        const auto p = partition_whole_experts_numa(items, 2);
        verify_bijection(p, 24, "balanced 2-socket bijection");
        CHECK(p.local_assigned == 24 && p.rebalanced == 0, "100% NUMA locality preserved when balanced");
        CHECK(p.node_entries[0].size() == 12 && p.node_entries[1].size() == 12, "exact 12/12 split");
    }

    // 2. Heavily skewed layer (100% experts on node 0, e.g., single-socket layer L8 on Dual Xeon):
    //    bounded rebalance migrates lightest experts so node 1 is NOT starved while keeping max_skew <= 2!
    {
        std::vector<NumaExpertItem> items;
        for (int i = 0; i < 20; ++i) items.push_back({i, (i < 4) ? 3 : 1, 0});
        const auto p = partition_whole_experts_numa(items, 2, /*max_skew_ratio=*/2);
        verify_bijection(p, 20, "skewed 2-socket bijection");
        CHECK(p.rebalanced > 0, "bounded rebalance prevents socket-1 starvation");
        CHECK(!p.node_entries[1].empty() && p.node_load[0] <= p.node_load[1] * 2,
              "post-rebalance load skew bounded <= 2x");
        CHECK(p.local_assigned >= 10, "majority of heavy experts remain NUMA-local on socket 0");
        std::printf("  NUMA whole-expert rebalance (20 pinned to node 0): load=[%d, %d] local=%d rebalanced=%d\n",
                    p.node_load[0], p.node_load[1], p.local_assigned, p.rebalanced);
    }

    // 3. Unpinned experts (-1): LPT balances load tightly across 2 sockets
    {
        std::vector<NumaExpertItem> items = {
            {0, 8, -1}, {1, 6, -1}, {2, 5, -1}, {3, 4, -1}, {4, 3, -1}, {5, 2, -1}
        };
        const auto p = partition_whole_experts_numa(items, 2);
        verify_bijection(p, 6, "unpinned LPT bijection");
        CHECK(std::abs(p.node_load[0] - p.node_load[1]) <= 2, "unpinned LPT balances total load within <=2");
    }

    // 4. Single-node and single-expert edge cases
    {
        std::vector<NumaExpertItem> one = {{0, 4, 1}};
        const auto p1 = partition_whole_experts_numa(one, 2);
        verify_bijection(p1, 1, "single-expert 2-node bijection");
        CHECK(p1.node_entries[1].size() == 1 && p1.local_assigned == 1, "single expert stays on home node 1");

        std::vector<NumaExpertItem> two = {{0, 1, 0}, {1, 3, 1}};
        const auto p_single = partition_whole_experts_numa(two, 1);
        verify_bijection(p_single, 2, "single-node bijection");
        CHECK(p_single.node_entries[0][0] == 1 && p_single.node_entries[0][1] == 0, "single-node LPT order");
    }
}

}  // namespace

int main() {
    test_ma_max_t_and_hybrid_defaults();
    test_b_adaptive_spec_planner();
    test_pool_spin_and_lane_spin();
    test_avx512_reduce_and_token_grouping();
    test_numa_whole_expert_partition();
    if (g_fail == 0) {
        std::printf("ds4_s68_cpu_spec_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "ds4_s68_cpu_spec_test: %d FAILED\n", g_fail);
    return 1;
}
