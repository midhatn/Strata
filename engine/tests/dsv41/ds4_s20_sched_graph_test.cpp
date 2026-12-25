// Pure-CPU unit tests for Wave S20 Track 4 (DS4_PIPE_SPEC_HYBRID, DS4_FSG_TAPS,
// DS4_FSG_MULTI, and safe prompt perturbation). Zero GPU required.
#include "ds4_sched_s19.hpp"
#include "ds4_sched_s20.hpp"
#include "ds4_hold_s18.hpp"
#include "ds4_rest_sa.hpp"

#include <cstdio>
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

void test_s20_a_hybrid_spipe() {
    using namespace strata::ds4::s20;
    PipeSpecHybridCfg cfg;
    CHECK(!cfg.enabled, "DS4_PIPE_SPEC_HYBRID must default to opt-in false");
    CHECK(cfg.row_budget == 32, "default row_budget must match MULTI_ATTN max_t=32");
    CHECK(cfg.max_slots == 32, "default max_slots must cover up to par32");
    CHECK(cfg.effective_off_at(8) == 8, "disabled preserves env DS4_PIPE_SPEC_OFF_AT=8");

    cfg.enabled = true;
    CHECK(cfg.effective_off_at(8) == 33, "enabled raises off_at to max_slots+1=33");
    CHECK(cfg.effective_off_at(64) == 64, "enabled respects larger explicit off_at=64");

    // 1. par8 (2 slots/stage): both slots get full DSpark K=5 (k_hi=5) within budget=32
    {
        std::vector<HybridSlotInput> slots = {
            {true, 64, 0, 0.75f, true},
            {true, 64, 0, 0.72f, true},
        };
        const auto res = hybrid_allocate_spipe(slots, 64, 32, 5, 5, cfg);
        CHECK(res.n_dspark == 2 && res.n_rest == 0, "par8 runs DSpark on both slots");
        CHECK(res.k_cap[0] == 5 && res.k_cap[1] == 5, "par8 gets full DSpark k_hi=5");
        CHECK(res.use_dspark[0] == 1 && res.use_dspark[1] == 1, "par8 marks both DSpark");
        CHECK(res.total_rows == 12 && res.total_rows <= 32, "par8 stays well under max_t=32");
    }

    // 1b. S21-B regression: Tier-2 REST returns best_tier=2 with drafts.size()=16;
    //     small-group spipe (nn=1..2) MUST allocate k_cap=16 (rest_k_hi=16), NOT 2!
    {
        strata::ds4::RestSpecPool pool;
        pool.cfg.enabled = true;
        pool.cfg.cross_agent = true;
        pool.cfg.self_history = false;
        pool.cfg.min_match = 12;
        pool.cfg.min_draft = 6;
        pool.cfg.max_draft = 16;
        pool.cross_pool.init(4096);
        std::vector<int> span(96);
        for (int i = 0; i < 96; ++i) span[(size_t) i] = 1000 + i;
        pool.observe_emitted(1, span.data(), (int) span.size());
        std::vector<int32_t> hist(span.begin(), span.begin() + 39);
        const int32_t last_tok = span[39];
        std::vector<int> drafts;
        int mlen = 0;
        const int rtier = pool.propose(hist, last_tok, 64, drafts, &mlen, false);
        CHECK(rtier == 2 && mlen == 40 && drafts.size() == 16,
              "Tier-2 REST returns best_tier=2 while populating 16 draft tokens");
        std::vector<HybridSlotInput> slots = {
            {true, 64, (int) drafts.size(), 0.75f, true, false},
        };
        const auto res = hybrid_allocate_spipe(slots, 64, 32, 5, 5, cfg);
        CHECK(res.n_rest == 1 && res.n_dspark == 0, "nn=1 REST hit exits DSpark");
        CHECK(res.k_cap[0] == 16 && res.total_rows == 17,
              "nn=1 Tier-2 REST allocates full k_cap=16 (not truncated to best_tier=2 or rest_k=6)");
        // nn=2 both hitting REST=16 split the 32-row budget evenly (2 anchors + 15 + 15 drafts = 32)
        std::vector<HybridSlotInput> slots2 = {
            {true, 64, 16, 0.75f, true, false},
            {true, 64, 16, 0.75f, true, false},
        };
        const auto res2 = hybrid_allocate_spipe(slots2, 64, 32, 5, 5, cfg);
        CHECK(res2.total_rows == 32 && res2.k_cap[0] == 15 && res2.k_cap[1] == 15,
              "nn=2 REST shares full 32-row budget (15+15 drafts + 2 anchors)");
    }

    // 1c. S21-B opt-in DS4_REST_COPY_WINDOW: widens single-slot K up to 48 on >=32-tok matches
    {
        strata::ds4::RestSpecPool pool;
        pool.cfg.enabled = true;
        pool.cfg.cross_agent = true;
        pool.cfg.self_history = false;
        pool.cfg.min_match = 12;
        pool.cfg.min_draft = 6;
        pool.cfg.max_draft = 16;
        CHECK(!pool.cfg.copy_window, "DS4_REST_COPY_WINDOW defaults to opt-in false");
        pool.cross_pool.init(4096);
        std::vector<int> span(128);
        for (int i = 0; i < 128; ++i) span[(size_t) i] = 2000 + i;
        pool.observe_emitted(2, span.data(), (int) span.size());
        // 40-tok match (>= 32) with 88 continuation tokens available
        std::vector<int32_t> h40(span.begin(), span.begin() + 39);
        std::vector<int> drafts;
        int mlen = 0;
        // Disabled copy_window keeps K=16
        CHECK(pool.propose(h40, span[39], 64, drafts, &mlen, true) == 2 && drafts.size() == 16,
              "copy_window=false stays capped at max_draft=16");
        // Enable opt-in copy_window
        pool.cfg.copy_window = true;
        pool.cfg.copy_window_min_match = 32;
        pool.cfg.copy_window_max = 48;
        // Multi-slot caller (allow_copy_window=false) stays capped at 16
        CHECK(pool.propose(h40, span[39], 64, drafts, &mlen, false) == 2 && drafts.size() == 16,
              "multi-slot allow_copy_window=false stays capped at 16");
        // Short match (20 < 32) stays capped at 16
        std::vector<int32_t> h20(span.begin() + 20, span.begin() + 39);
        CHECK(pool.propose(h20, span[39], 64, drafts, &mlen, true) == 2 && mlen == 20 && drafts.size() == 16,
              "short match < 32 stays capped at 16");
        // Single-slot long match (>= 32) widens to K=48 bounded by room-1
        CHECK(pool.propose(h40, span[39], 64, drafts, &mlen, true) == 2 && mlen == 40 && drafts.size() == 48,
              "single-slot >=32 match widens copy window to K=48");
        CHECK(pool.propose(h40, span[39], 30, drafts, &mlen, true) == 2 && drafts.size() == 29,
              "copy window strictly respects room-1 bound");
        // hybrid_allocate_spipe accepts nn=1 rest_copy_win=true up to vmax=64
        std::vector<HybridSlotInput> scw = {{true, 64, 48, 0.75f, true, true}};
        const auto rcw = hybrid_allocate_spipe(scw, 64, 32, 5, 5, cfg);
        CHECK(rcw.k_cap[0] == 48 && rcw.total_rows == 49 && rcw.n_rest == 1 && rcw.n_dspark == 0,
              "nn=1 hybrid_allocate_spipe grants full K=48 copy window within kWin=64");
    }

    // 2. par16 (4 slots/stage): 2 REST hits exit DSpark, 1 high-EMA gets DSpark, 1 low-EMA skipped!
    {
        std::vector<HybridSlotInput> slots = {
            {true, 64, 6, 0.50f, true},  // REST hit -> exits DSpark despite low DSpark EMA!
            {true, 64, 5, 0.40f, true},  // REST hit -> exits DSpark
            {true, 64, 0, 0.80f, true},  // high EMA (>= 0.65) -> DSpark K<=3
            {true, 64, 0, 0.45f, true},  // low EMA (< 0.65, already probed) -> K=0 (0 wasted rows!)
        };
        const auto res = hybrid_allocate_spipe(slots, 64, 32, 5, 5, cfg);
        CHECK(res.n_rest == 2, "2 REST hits served without DSpark");
        CHECK(res.n_dspark == 1, "only 1 high-EMA non-REST slot enters DSpark");
        CHECK(res.use_dspark[0] == 0 && res.use_dspark[1] == 0, "REST hits must exit DSpark");
        CHECK(res.use_dspark[2] == 1 && res.k_cap[2] == 3, "high-EMA slot gets K=3");
        CHECK(res.use_dspark[3] == 0 && res.k_cap[3] == 0, "low-EMA probed slot gets K=0");
        CHECK(res.total_rows <= 32, "total rows never exceed MULTI_ATTN max_t=32");
    }

    // 3. par32 (8 slots/stage): 4 REST hits (K<=6) + 2 high-EMA (>=0.78) + 2 low-EMA (<0.78)
    //    Verify strict MULTI_ATTN max_t=32 budget enforcement!
    {
        std::vector<HybridSlotInput> slots = {
            {true, 64, 8, 0.60f, true},  // REST hit (capped at rest_k=6)
            {true, 64, 8, 0.60f, true},  // REST hit
            {true, 64, 8, 0.60f, true},  // REST hit
            {true, 64, 8, 0.60f, true},  // REST hit
            {true, 64, 0, 0.85f, true},  // high EMA >= 0.78 -> DSpark K<=2
            {true, 64, 0, 0.80f, true},  // high EMA >= 0.78 -> DSpark K<=2
            {true, 64, 0, 0.70f, true},  // < 0.78 probed -> skipped!
            {true, 64, 0, 0.55f, true},  // < 0.78 probed -> skipped!
        };
        const auto res = hybrid_allocate_spipe(slots, 64, 32, 5, 5, cfg);
        CHECK(res.eff_budget == 32, "effective budget strictly capped at MULTI_ATTN max_t=32");
        CHECK(res.total_rows == 32, "greedy knapsack utilizes full 32-row budget without overflow");
        CHECK(res.n_rest == 4, "all 4 REST slots receive draft rows");
        CHECK(res.use_dspark[0] == 0 && res.use_dspark[3] == 0, "REST slots never enter DSpark");
        CHECK(res.k_cap[6] == 0 && res.k_cap[7] == 0, "below-0.78 slots waste 0 rows");
        CHECK(res.use_dspark[6] == 0 && res.use_dspark[7] == 0, "below-0.78 slots skip DSpark");
    }

    // 4. par32 all-unprobed + dspark_cap=4: caps Stage-3 DSpark width cleanly to 4 slots!
    {
        std::vector<HybridSlotInput> slots(8, HybridSlotInput{true, 64, 0, 0.75f, false});
        slots[2].spec_ema = 0.90f;
        slots[5].spec_ema = 0.88f;
        const auto res = hybrid_allocate_spipe(slots, 64, 32, 5, 5, cfg);
        CHECK(res.n_dspark == 4, "dspark_cap=4 strictly bounds Stage-3 DSpark batch width");
        CHECK(res.use_dspark[2] == 1 && res.use_dspark[5] == 1, "highest-EMA slots prioritized");
        CHECK(res.total_rows == 8 + 4 * 2, "4 slots x K=2 + 8 anchors = 16 <= 32");
    }

    // 5. Mixed hold_brake / spec=0 slots never starve unconstrained siblings
    {
        strata::ds4::s18::HoldState hold;
        hold.init(100, 999, 50);
        const int braked_room = hold.clamp_room(64, 55);
        CHECK(braked_room == 1, "hold_brake clamps room to 1");
        std::vector<HybridSlotInput> slots = {
            {true, braked_room, 6, 0.90f, true},  // hold_brake -> K=0
            {false, 64, 6, 0.90f, true},          // spec=0 -> K=0
            {true, 64, 5, 0.70f, true},           // unconstrained REST hit
            {true, 64, 0, 0.85f, true},           // unconstrained DSpark
        };
        const auto res = hybrid_allocate_spipe(slots, 64, 32, 5, 5, cfg);
        CHECK(res.k_cap[0] == 0 && res.use_dspark[0] == 0, "hold_brake slot stays 1-row");
        CHECK(res.k_cap[1] == 0 && res.use_dspark[1] == 0, "spec=0 slot stays 1-row");
        CHECK(res.k_cap[2] == 5 && res.use_dspark[2] == 0, "sibling REST keeps full K=5");
        CHECK(res.k_cap[3] == 3 && res.use_dspark[3] == 1, "sibling DSpark keeps full K=3");
    }
}

void test_s20_b_fsg_taps_and_multi() {
    using namespace strata::ds4::s20;

    // S21-B default policy: DS4_FSG_TAPS defaults ON, DS4_FSG_MULTI defaults opt-in OFF
    {
        FsgS20Cfg def_fsg;
        CHECK(def_fsg.fsg_taps, "DS4_FSG_TAPS defaults to enabled");
        CHECK(!def_fsg.fsg_multi, "DS4_FSG_MULTI defaults to opt-in false");
    }

    // Explicit DS4_STAGE_GRAPH=0 always wins (rollback guarantee)
    CHECK(!fsg_multi_stage_graph_enabled(0, true, true, 16), "explicit DS4_STAGE_GRAPH=0 overrides FSG_MULTI");
    // Explicit DS4_STAGE_GRAPH=1 always wins
    CHECK(fsg_multi_stage_graph_enabled(1, false, false, 0), "explicit DS4_STAGE_GRAPH=1 enables on b1");
    // Unset DS4_STAGE_GRAPH (-1) + FSG=1 + FSG_MULTI=1: enables ONLY for wp_nrow > 0 (par4..par128)
    CHECK(!fsg_multi_stage_graph_enabled(-1, true, true, 0), "b1 (wp_nrow==0) stays on FULL_STAGE_GRAPH");
    CHECK(fsg_multi_stage_graph_enabled(-1, true, true, 4), "par4 (wp_nrow>0) activates STAGE_GRAPH");
    CHECK(fsg_multi_stage_graph_enabled(-1, true, true, 32), "par128 stage (wp_nrow>0) activates STAGE_GRAPH");
    // Rollback DS4_FSG_MULTI=0 disables auto multi-slot STAGE_GRAPH
    CHECK(!fsg_multi_stage_graph_enabled(-1, true, false, 16), "DS4_FSG_MULTI=0 rolls back cleanly");
    CHECK(!fsg_multi_stage_graph_enabled(-1, false, true, 16), "FSG=0 does not enable STAGE_GRAPH");

    // FSG tap inclusion for d_targets (L37..L39)
    CHECK(fsg_tap_span_allowed(true, true, false, true, true), "L37..39 allowed when fsg_taps=1 & tap ptrs valid");
    CHECK(!fsg_tap_span_allowed(true, true, false, true, false), "L37..39 rejected if tap ptrs null");
    CHECK(!fsg_tap_span_allowed(false, true, false, true, true), "DS4_FSG_TAPS=0 rolls back L37..39 exclusion");
    CHECK(fsg_tap_span_allowed(false, true, true, true, false), "pipe_skip_tap=true always allows L37..39");
    CHECK(fsg_tap_span_allowed(false, true, false, false, false), "non-target layers unaffected");

    // Safe benchmark perturbation never lands on special control tokens (128823+)
    CHECK(safe_perturb_token_id(128822, 0) == 128822, "k=0 keeps original base token");
    for (int k = 1; k <= 128; ++k) {
        const int tok = safe_perturb_token_id(128822, k);
        CHECK(tok >= 1000 && tok < 128000, "perturbed token stays strictly in safe vocab range < 128000");
    }
}

}   // namespace

void test_s20_c_prefill_cut_through() {
    using namespace strata::ds4::s20;
    PrefillCutCfg def_cfg;
    PrefillCutCfg off_cfg;
    off_cfg.yield_over_marks = false;

    // 64K prompt with yield_fn armed + interleaving on MUST NOT merge inner marks into unyielding feed_marks()
    CHECK(!allow_inner_marks_merge(64188, true, true, 8192, def_cfg),
          "long 64K prefill with yield_fn skips unyielding feed_marks merge");
    CHECK(!allow_inner_marks_merge(8192, true, true, 8192, def_cfg),
          "boundary min_rem=8192 with yield_fn skips unyielding feed_marks merge");
    // Short prompts (< min_rem), non-yielding calls, disabled interleaving, or explicit rollback keep merge
    CHECK(allow_inner_marks_merge(2941, true, true, 8192, def_cfg),
          "short prompt (< min_rem) still merges inner marks");
    CHECK(allow_inner_marks_merge(64188, false, true, 8192, def_cfg),
          "non-yielding call still merges inner marks");
    CHECK(allow_inner_marks_merge(64188, true, false, 8192, def_cfg),
          "interleaving disabled preserves legacy inner marks merge");
    CHECK(allow_inner_marks_merge(64188, true, true, 8192, off_cfg),
          "DS4_INTERLEAVE_YIELD_MARKS=0 rolls back cleanly");

    // read_turn_next planning: alone preserves full YOCO prompt + yield=true by default
    {
        const auto p = plan_read_turn(64215, 64188, 1024, 2048, true, true, 8192, def_cfg);
        CHECK(p.piece == 64215 && p.yield, "alone long prefill uses full prompt with yield=true");
    }
    // Optional DS4_INTERLEAVE_ALONE_PIECE cap bounds alone piece for long prompts only
    {
        PrefillCutCfg cap_cfg;
        cap_cfg.alone_piece_cap = 4096;
        const auto pl = plan_read_turn(64215, 64188, 1024, 2048, true, true, 8192, cap_cfg);
        CHECK(pl.piece == 4096 && pl.yield, "alone_piece_cap bounds long prefill");
        const auto ps = plan_read_turn(2941, 23, 1024, 2048, true, true, 8192, cap_cfg);
        CHECK(ps.piece == 2941 && ps.yield, "alone_piece_cap does not shrink short prompt");
    }
    // Non-alone: S21-A promotes read_piece=1024 -> 2048 (> kYocoMin=1024) on long YOCO-eligible segments
    // with yield=true so new short prompts cut in; tail (< yoco_min_rem=4096) or yoco_after=false keeps 1024.
    {
        const auto p1 = plan_read_turn(64215, 50000, 1024, 2048, false, true, 8192, def_cfg);
        CHECK(p1.piece == 2048 && p1.yield, "long YOCO segment promotes read_piece 1024 -> 2048 with yield=true");
        const auto p1_tail = plan_read_turn(64215, 3000, 1024, 2048, false, true, 8192, def_cfg);
        CHECK(p1_tail.piece == 1024 && !p1_tail.yield, "final tail < 4096 keeps read_piece=1024 and yield=false");
        PrefillCutCfg no_yoco = def_cfg;
        no_yoco.yoco_after = false;
        const auto p1_rb = plan_read_turn(64215, 50000, 1024, 2048, false, true, 8192, no_yoco);
        CHECK(p1_rb.piece == 1024 && !p1_rb.yield, "DS4_INTERLEAVE_YOCO_AFTER=0 restores legacy 1024 piece");
        const auto p2 = plan_read_turn(64215, 50000, 8192, 2048, false, true, 8192, def_cfg);
        CHECK(p2.piece == 8192 && p2.yield, "multi-chunk read_piece=8192 arms yield for short cut-through");
        const auto p3 = plan_read_turn(64215, 50000, 8192, 2048, false, true, 8192, off_cfg);
        CHECK(p3.piece == 8192 && !p3.yield, "rollback disables non-alone multi-chunk yield");
    }

    // S21-A: Restore-point-safe `after` forwarding and interior cut clamping
    {
        // Interior chunk of 64K prompt with no upcoming cut (stop_pos = 64215)
        const int a1 = compute_feed_after(10240, 2048, 64215, true);
        CHECK(a1 == 51927, "interior 64K piece forwards exact remaining tokens (51927)");
        // Verify forward_chunks() YOCO skip activates: min(n-1, n + after - keep) >= kYocoMin(1024)
        const int keep = 2668;
        const int skip_2048 = std::min(2048 - 1, 2048 + a1 - keep);
        CHECK(skip_2048 == 2047 && skip_2048 >= 1024, "promoted n=2048 activates 2047/2048 YOCO skip");
        // Reaching a restore point cut (stop_pos = 30000) MUST pass after=0 for exact 40-layer mark()
        CHECK(compute_feed_after(28976, 1024, 30000, true) == 0, "reaching restore-point cut passes after=0");
        // Ahead of a restore point cut at 30000: passes distance to cut (not total!)
        CHECK(compute_feed_after(10000, 2048, 30000, true) == 17952, "ahead of cut passes remaining to cut");
        // Approaching cut at 30000 (rem_to_stop = 2500 < 4096): does NOT promote 1024 -> 2048
        const auto p_cut = plan_read_turn(64215, 36715, 1024, 2048, false, true, 8192, def_cfg, 2500);
        CHECK(p_cut.piece == 1024 && !p_cut.yield, "near upcoming restore-point cut (<4096) keeps 1024 piece");
        // Rollback DS4_INTERLEAVE_YOCO_AFTER=0 forces after=0
        CHECK(compute_feed_after(10240, 2048, 64215, false) == 0, "yoco_after=false forces after=0 rollback");
    }

    // Verify S19 short-prompt cut-through works alongside S20-C once 64K yields
    {
        strata::ds4::s19::InterleaveCfg ic;
        ic.min_rem = 8192;
        ic.interactive_burst = 2;
        ic.short_prompt_max = 1024;
        ic.short_burst_cap = 4;
        strata::ds4::s19::InterleaveState st(ic);
        // 64K yielded to 54000 rem, 23-tok short SSE arrives behind it
        const int pick = st.pick_short_reader({54000u, 23u});
        CHECK(pick == 1, "23-tok short SSE jumps ahead of yielded 54K prefill");
        const auto tc = st.choose_turn(true, true, true, true, 0, 2, false);
        CHECK(tc == strata::ds4::s19::TurnChoice::kPrefill,
              "short SSE runs immediately even at rounds=0 while sibling decodes");
    }
}

int main() {
    test_s20_a_hybrid_spipe();
    test_s20_b_fsg_taps_and_multi();
    test_s20_c_prefill_cut_through();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_s20_sched_graph_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("ds4_s20_sched_graph_test: ALL PASS\n");
    return 0;
}
