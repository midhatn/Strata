// Wave S66 Track D pure-CPU unit test:
//   - Fix D1-A: Concurrent wavefront pipe_feed threshold (DS4_PIPE_FEED_MAX_CONC=8192) & phase budget
//   - Fix D1-B: Single/pair high-concurrency 2K-4K anti-bubble window-feed cap (solo untouched)
//   - Fix D2:   Adaptive mixed-load prefill cap (>=8K / >=128K->2048), wall-time yield (700ms / 220ms),
//               >256K decode-burst boost, anti-livelock short reader, and >256K 1:1 decode isolation
//   - Fix D3:   Anti-thrash proactive L2 park cooldown & VRAM-pressure gate (resident + HiSparse-spilled)
//   - Bonus:    RunawayDetector uint32_t countdown fix for >=32,735-token repeated prompts
#include "ds4_s66_prefill_sched.hpp"
#include "ds4_sched_s19.hpp"

#include <cstdio>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

static void test_d1a_pipe_feed_conc_and_budget() {
    using namespace strata::ds4::s66;
    PipeFeedConcCfg def_cfg{};
    // Safe silicon-verified default: max_conc=2048 (never forces >2K into kWin=64 windows by default)
    CHECK(def_cfg.max_conc == 2048u, "default DS4_PIPE_FEED_MAX_CONC=2048");
    CHECK(def_cfg.conc_min_dec == 8, "default conc_min_dec=8");
    CHECK(def_cfg.ext_min_reqs == 3, "default ext_min_reqs=3");
    CHECK(def_cfg.budget_tok == 1024u, "default budget_tok=1024");
    CHECK(def_cfg.budget_ms == 700.0, "default budget_ms=700ms");
    CHECK(def_cfg.ultra_budget_ms == 300.0, "default ultra_budget_ms=300ms");
    CHECK(effective_pipe_feed_max(2048u, 96u, 96u, 4, def_cfg) == 2048u,
          "default config keeps >2048 prompts on fast BSOA forward_chunks");

    // Opt-in extended config (DS4_PIPE_FEED_MAX_CONC=8192)
    PipeFeedConcCfg cfg = def_cfg;
    cfg.max_conc = 8192u;

    // Low concurrency stays at base_max (2048)
    CHECK(effective_pipe_feed_max(2048u, 0u, 1u, 4, cfg) == 2048u, "solo stays at base_max");
    CHECK(effective_pipe_feed_max(2048u, 4u, 2u, 4, cfg) == 2048u, "low conc 2 readers stays at base_max");

    // High active decoders (>=8) OR Turn-1 burst (>=3 readers on 4-stage) extends when opted in
    CHECK(effective_pipe_feed_max(2048u, 8u, 2u, 4, cfg) == 8192u, ">=8 decoders extends when opted in");
    CHECK(effective_pipe_feed_max(2048u, 0u, 3u, 4, cfg) == 8192u, "3 readers on 4-stage extends when opted in");
    CHECK(effective_pipe_feed_max(2048u, 0u, 96u, 4, cfg) == 8192u, "Turn-1 96-agent burst extends when opted in");
    CHECK(effective_pipe_feed_max(2048u, 0u, 2u, 2, cfg) == 8192u, "2 readers on 2-stage box extends when opted in");

    // Disabled kill-switch
    PipeFeedConcCfg off = cfg;
    off.max_conc = 0u;
    CHECK(effective_pipe_feed_max(2048u, 96u, 96u, 4, off) == 2048u, "max_conc=0 disables extension");

    // Batch eligibility saturation guard
    CHECK(should_run_pipe_feed_batch(2u, 2u, 4, cfg), "2 base-eligible prompts keep legacy pipe_feed");
    CHECK(!should_run_pipe_feed_batch(0u, 2u, 4, cfg), "2 extended-only prompts on 4-stage avoid 50% bubble");
    CHECK(!should_run_pipe_feed_batch(1u, 2u, 4, cfg), "1 base + 1 ext on 4-stage avoid 50% bubble");
    CHECK(should_run_pipe_feed_batch(0u, 3u, 4, cfg), "3 extended prompts fill 75% of 4-stage pipeline");
    CHECK(should_run_pipe_feed_batch(0u, 4u, 4, cfg), "4 extended prompts fill 100% of 4-stage pipeline");
    CHECK(should_run_pipe_feed_batch(0u, 2u, 2, cfg), "2 extended prompts fill 100% of 2-stage pipeline");

    // Phase budget when answering == true
    CHECK(!should_stop_pipe_feed_admit(true, 192u, 900.0, 0u, 4, 64, 30000, cfg),
          "must always fill at least 1 wave (256 tok) before stopping");
    CHECK(!should_stop_pipe_feed_admit(true, 512u, 350.0, 0u, 4, 64, 30000, cfg),
          "under both token and time budget keeps admitting");
    CHECK(should_stop_pipe_feed_admit(true, 1024u, 350.0, 0u, 4, 64, 30000, cfg),
          "hitting 1024 token budget stops admitting when answering");
    CHECK(should_stop_pipe_feed_admit(true, 256u, 700.0, 0u, 4, 64, 30000, cfg),
          "hitting 700ms wall-time budget stops admitting when answering");
    CHECK(!should_stop_pipe_feed_admit(true, 256u, 350.0, 0u, 4, 64, 30000, cfg),
          "350ms under 700ms for normal ctx keeps admitting");
    CHECK(should_stop_pipe_feed_admit(true, 256u, 300.0, 0u, 4, 64, 262144, cfg),
          ">=256K ultra context tightens wall-time budget to 300ms");

    // Pure-prefill Turn-1 TTFT flush (answering == false)
    CHECK(!should_stop_pipe_feed_admit(false, 2048u, 2000.0, 0u, 4, 64, 21380, cfg),
          "pure prefill does not stop before any prompt completes");
    CHECK(!should_stop_pipe_feed_admit(false, 512u, 200.0, 1u, 4, 64, 21380, cfg),
          "pure prefill with 1 early done under 700ms keeps filling");
    CHECK(should_stop_pipe_feed_admit(false, 10344u, 400.0, 4u, 4, 64, 21380, cfg),
          "pure prefill flushes once full 4-slot wave completes");
    CHECK(should_stop_pipe_feed_admit(false, 2586u, 750.0, 1u, 4, 64, 21380, cfg),
          "pure prefill flushes once >=1 prompt completes and >=700ms elapsed");
}

static void test_d1b_conc_single_win_feed() {
    using namespace strata::ds4::s66;
    ConcWinFeedCfg def_cfg{};
    // Safe silicon-verified default: disabled (max_rem=0) so >2K stays on BSOA forward_chunks
    CHECK(def_cfg.max_rem == 0u, "default DS4_CONC_WIN_MAX=0 (disabled by default)");
    CHECK(apply_conc_win_piece_cap(16384u, 2586u, false, 95u, false, true, false, 2048, 64, def_cfg) == 16384u,
          "default config never chops >2K BSOA prefill into kWin=64 windows");

    // Opt-in config (DS4_CONC_WIN_MAX=4096)
    ConcWinFeedCfg cfg = def_cfg;
    cfg.max_rem = 4096u;

    // Solo cold prefill MUST remain 100% untouched!
    CHECK(apply_conc_win_piece_cap(30720u, 30720u, true, 0u, false, true, false, 2048, 64, cfg) == 30720u,
          "solo 30K untouched");
    CHECK(apply_conc_win_piece_cap(16384u, 2586u, true, 0u, false, true, false, 2048, 64, cfg) == 16384u,
          "solo 2586 untouched");

    // Single mid-turn 2K-4K tool return under >=8 decoders with DS4_PICK_MIN=2048 -> capped to 1024 (<2048)
    CHECK(apply_conc_win_piece_cap(16384u, 2586u, false, 95u, false, true, false, 2048, 64, cfg) == 1024u,
          "95-dec single 2586 tool return capped to 1024 (Wave S24 4-stage feed_windows)");
    CHECK(apply_conc_win_piece_cap(16384u, 4096u, false, 8u, false, true, false, 2048, 64, cfg) == 1024u,
          "8-dec 4096 tool return capped to 1024");

    // Default kBorrowFlowMin=1024 -> aligns strictly below 1024 to 768 (3 full waves of 256)
    CHECK(apply_conc_win_piece_cap(16384u, 2586u, false, 16u, false, true, false, 1024, 64, cfg) == 768u,
          "flow_min=1024 caps piece to 768 (<1024, 3x256 waves)");

    // Safety guards: spilled, low flow_min (SSD box), low dec, >4096, pics, !pipe_ready -> untouched
    CHECK(apply_conc_win_piece_cap(16384u, 2586u, false, 95u, false, true, true, 2048, 64, cfg) == 16384u,
          "spilled slot never forced into slow serial 1-stage fallback");
    CHECK(apply_conc_win_piece_cap(16384u, 2586u, false, 95u, false, true, false, 96, 64, cfg) == 16384u,
          "non-borrow flow_min=96 box untouched");
    CHECK(apply_conc_win_piece_cap(16384u, 2586u, false, 4u, false, true, false, 2048, 64, cfg) == 16384u,
          "<8 decoders untouched");
    CHECK(apply_conc_win_piece_cap(16384u, 6000u, false, 95u, false, true, false, 2048, 64, cfg) == 16384u,
          ">4096 untouched by single-req win cap");
    CHECK(apply_conc_win_piece_cap(16384u, 2586u, false, 95u, true, true, false, 2048, 64, cfg) == 16384u,
          "multimodal pics untouched");
    CHECK(apply_conc_win_piece_cap(16384u, 2586u, false, 95u, false, false, false, 2048, 64, cfg) == 16384u,
          "!pipe_ready untouched");
}

static void test_d2_mixed_prefill_budget_and_ultra_iso() {
    using namespace strata::ds4::s66;
    MixedPrefillBudgetCfg cfg{};
    CHECK(cfg.high_conc_min_rem == 65536u, "default DS4_PREFILL_MIXED_MIN_REM=65536 (S62 floor)");
    CHECK(cfg.yield_ms == 0.0, "default DS4_PREFILL_MIXED_YIELD_MS=0 (never mid-chunk chop <64K)");

    // Solo untouched across all lengths and contexts
    CHECK(apply_mixed_prefill_cap_s66(16384u, 30720u, 0, true, 0u, cfg) == 16384u, "solo 30K untouched");
    CHECK(apply_mixed_prefill_cap_s66(16384u, 131072u, 262144, true, 0u, cfg) == 16384u, "solo 256K untouched");
    CHECK(mixed_prefill_yield_budget_ms(true, false, 0u, 131072u, 300000, cfg) == 0.0, "solo yield budget is 0");

    // Default safe S62 threshold: NEVER chop 8K-63K prefills (e.g. 17,684 tok @ 96K ctx!) into 5 lent-tail runs
    CHECK(apply_mixed_prefill_cap_s66(16384u, 17684u, 96000, false, 32u, cfg) == 16384u,
          "17.7K @ 96K ctx stays unchopped at 16384 under default >=64K floor");
    CHECK(apply_mixed_prefill_cap_s66(16384u, 12000u, 25000, false, 95u, cfg) == 16384u,
          "12K (<64K) stays unchopped under default >=64K floor");
    CHECK(apply_mixed_prefill_cap_s66(16384u, 65536u, 25000, false, 32u, cfg) == 4096u,
          ">=64K mixed load capped to 4096 (Wave S62)");
    CHECK(apply_mixed_prefill_cap_s66(16384u, 65536u, 25000, false, 3u, cfg) == 4096u,
          "low-conc >=64K preserves S62 cap");

    // Opt-in lower min_rem (e.g. DS4_PREFILL_MIXED_MIN_REM=8192) still works when explicitly requested
    MixedPrefillBudgetCfg opt_cfg = cfg;
    opt_cfg.high_conc_min_rem = 8192u;
    opt_cfg.yield_ms = 700.0;
    CHECK(apply_mixed_prefill_cap_s66(16384u, 12000u, 25000, false, 95u, opt_cfg) == 4096u,
          "opt-in 8K floor caps 12K at >=8 dec");

    // >=128K existing KV context mixed cap -> 2048
    CHECK(apply_mixed_prefill_cap_s66(16384u, 4096u, 131072, false, 1u, cfg) == 2048u,
          ">=128K mixed load capped to 2048");
    CHECK(apply_mixed_prefill_cap_s66(1024u, 4096u, 131072, false, 1u, cfg) == 1024u,
          "smaller piece never inflated");

    // Wall-time yield budgets: default 0 for <256K; opt-in only fires >=64K; >=256K keeps 220ms
    CHECK(mixed_prefill_yield_budget_ms(false, true, 95u, 17684u, 96000, cfg) == 0.0,
          "default wall-time yield disabled for 17.7K @ 96K ctx");
    CHECK(mixed_prefill_yield_budget_ms(false, true, 95u, 65536u, 30000, cfg) == 0.0,
          "default wall-time yield disabled for <256K");
    CHECK(mixed_prefill_yield_budget_ms(false, true, 95u, 17684u, 96000, opt_cfg) == 700.0,
          "opt-in yield fires when rem >= opt min_rem");
    CHECK(mixed_prefill_yield_budget_ms(false, true, 95u, 4096u, 96000, opt_cfg) == 0.0,
          "opt-in yield never fires below min_rem");
    CHECK(mixed_prefill_yield_budget_ms(false, true, 2u, 65536u, 30000, opt_cfg) == 0.0,
          "low-conc <=256K does not force wall-time yield");
    CHECK(mixed_prefill_yield_budget_ms(false, true, 1u, 4096u, 262144, cfg) == 220.0,
          ">=256K mixed clamps wall-time yield to 220ms");

    // >256K decode-burst boost
    CHECK(effective_read_rounds_s66(1, false, cfg) == 1, "no ultra reader keeps base_read_rounds");
    CHECK(effective_read_rounds_s66(1, true, cfg) == 4, "ultra reader boosts decode burst to >=4");
    CHECK(effective_read_rounds_s66(16, true, cfg) == 16, "never lowers larger configured read_rounds");

    // Anti-livelock short reader preemption under 2+ long prefills
    {
        std::vector<ReaderCand> cands = {
            {16384u, 5000.0, true},
            {16384u, 4800.0, true},
            {512u, 1500.0, false},
            {256u, 900.0, true},
        };
        CHECK(pick_short_reader_anti_livelock(cands, 1024u, 8192u, cfg) == 3,
              "prefers already-yielded short prompt under 2+ long prefills");
        cands[3].already_yielded = false;
        CHECK(pick_short_reader_anti_livelock(cands, 1024u, 8192u, cfg) == 2,
              "preempts with oldest waiting (>=1200ms) short prompt");
        std::vector<ReaderCand> single_long = {
            {16384u, 5000.0, true},
            {512u, 1500.0, false},
        };
        CHECK(pick_short_reader_anti_livelock(single_long, 1024u, 8192u, cfg) == -1,
              "only activates anti-livelock when >=2 long prefills compete");
    }

    // >256K decode isolation + 1:1 cadence (including mid-decode crossing)
    {
        bool ultra_turn = false;
        auto sp_norm = partition_ultra_decode({25000, 32000, 63000, 262144}, cfg);
        CHECK(!sp_norm.is_mixed() && sp_norm.normal_idx.size() == 4u && sp_norm.ultra_idx.empty(),
              "<=256K stays pure normal (no overhead on 25K-63K fleet)");

        // Slot 2 crossed 256K mid-decode (262145 > 262144)
        auto sp_mix = partition_ultra_decode({30000, 45000, 262145, 300000}, cfg);
        CHECK(sp_mix.is_mixed() && sp_mix.normal_idx.size() == 2u && sp_mix.ultra_idx.size() == 2u,
              "mid-decode >256K crossing dynamically isolated");
        const auto& t0 = select_ultra_decode_turn(sp_mix, ultra_turn);
        CHECK(t0.size() == 2u && t0[0] == 0u && t0[1] == 1u && ultra_turn, "even turn runs normal batch");
        const auto& t1 = select_ultra_decode_turn(sp_mix, ultra_turn);
        CHECK(t1.size() == 2u && t1[0] == 2u && t1[1] == 3u && !ultra_turn, "odd turn runs ultra batch (1:1)");
        const auto& t2 = select_ultra_decode_turn(sp_mix, ultra_turn);
        CHECK(t2.size() == 2u && t2[0] == 0u && t2[1] == 1u && ultra_turn, "alternates cleanly back to normal");
    }
}

static void test_d3_anti_thrash_park_cooldown() {
    using namespace strata::ds4::s66;
    ParkCooldownCfg cfg{};
    CHECK(cfg.cooldown_ms == 15000.0, "default cooldown 15s");
    CHECK(cfg.vram_free_pct == 25, "default vram_free_pct 25%");
    CHECK(cfg.emerg_pct == 5, "default emerg_pct 5%");
    CHECK(cfg.emerg_cooldown_ms == 3000.0, "default emerg_cooldown_ms 3s");

    // 1. Live WS2 thrash scenario: just-finished (0ms and 2000ms idle) open resident & HiSparse-spilled
    //    conversations MUST NOT be parked even at 8% free VRAM or 3% emergency!
    std::vector<ParkCandidateS66> hot_slots = {
        {0, true,  false, true,  29000u, 500u,     0.0}, // active spilled
        {1, false, false, false, 22000u, 499u,     0.0}, // just finished (resident)
        {2, false, false, true,  32045u, 498u,   500.0}, // just finished (HiSparse spilled)
        {3, false, false, true,  24567u, 497u,  2000.0}, // 2s idle (mid-tool-call!)
    };
    auto v_mod = pick_proactive_l2_park_victims_s66(hot_slots, 4096u, 4, /*avail_pct=*/8, /*has_active_spilled=*/false, 2, cfg);
    CHECK(v_mod.empty(), "hot slots within 15s cooldown must NOT park at 8% avail");

    auto v_em = pick_proactive_l2_park_victims_s66(hot_slots, 4096u, 4, /*avail_pct=*/3, /*has_active_spilled=*/true, 2, cfg);
    CHECK(v_em.empty(), "hot slots within 3s emergency guard must NOT park at 0..2s");

    // 2. Closed slot at 0ms idle ALWAYS parks immediately (Tier 0)
    std::vector<ParkCandidateS66> mixed_slots = {
        {1, false, true,  false, 22000u, 400u,     0.0}, // closed (0ms idle) -> Tier 0
        {2, false, false, true,  24000u, 100u, 20000.0}, // stale idle spilled (20s) -> Tier 1
        {3, false, false, true,  25000u, 450u,  5000.0}, // fresh idle spilled (5s) -> protected!
        {4, false, false, false, 26000u,  50u, 30000.0}, // stale cold VRAM (30s) -> Tier 2
        {5, false, false, false, 27000u, 200u, 25000.0}, // stale warmer VRAM (25s) -> hot_protect #2
        {6, false, false, false, 28000u, 300u, 18000.0}, // stale warmest VRAM (18s) -> hot_protect #1
        {7, false, false, false, 29000u, 500u,  1000.0}, // hot VRAM (1s) -> cooldown protected!
    };

    // Ample VRAM (40% >= 25%, no active spill): only closed (1) and stale idle spilled (2) park; open VRAM untouched!
    auto v_ample = pick_proactive_l2_park_victims_s66(mixed_slots, 4096u, 4, 40, false, 2, cfg);
    CHECK(v_ample.size() == 2u && v_ample[0] == 1 && v_ample[1] == 2,
          "ample VRAM only cleans closed (1) + stale idle spilled (2)");

    // Moderate pressure (15% < 25%): closed (1), stale spilled (2), stale cold VRAM (4); hot_protect=2 keeps (5,6) and cooldown keeps (3,7)!
    auto v_press = pick_proactive_l2_park_victims_s66(mixed_slots, 4096u, 4, 15, false, 2, cfg);
    CHECK(v_press.size() == 3u && v_press[0] == 1 && v_press[1] == 2 && v_press[2] == 4,
          "moderate pressure parks closed(1) + stale spilled(2) + cold stale VRAM(4), protecting hot(5,6) & cooldown(3,7)");

    // Emergency pressure (3% < 5% AND active spilled): emerg_cooldown=3s, hot_protect=0 -> slot 3 (5s) eligible, slot 7 (1s) still protected!
    auto v_emerg = pick_proactive_l2_park_victims_s66(mixed_slots, 4096u, 10, 3, true, 2, cfg);
    CHECK(v_emerg.size() == 6u, "emergency parks 6 eligible slots (>=3s or closed) while keeping 1s slot 7");
    CHECK(v_emerg[0] == 1 && v_emerg[1] == 2 && v_emerg[2] == 3 &&
          v_emerg[3] == 4 && v_emerg[4] == 5 && v_emerg[5] == 6,
          "emergency order: closed(1) -> stale spilled(2,3) -> LRU VRAM(4,5,6)");

    // Cooldown disabled (0ms) restores immediate eviction behavior
    ParkCooldownCfg no_cd = cfg;
    no_cd.cooldown_ms = 0.0;
    no_cd.emerg_cooldown_ms = 0.0;
    auto v_nocd = pick_proactive_l2_park_victims_s66(hot_slots, 4096u, 4, 3, true, 2, no_cd);
    CHECK(v_nocd.size() == 3u, "cooldown=0 restores immediate eviction when explicitly requested");
}

static void test_runaway_detector_long_repeated_prompt() {
    using namespace strata::ds4::s19;
    static_assert(sizeof(RunawayDetector) <= 2048, "RunawayDetector must stay <= 2 KiB");
    CHECK(sizeof(RunawayDetector) == 1904u, "RunawayDetector preserves exact 1904 B footprint");

    RunawayCfg cfg{};
    cfg.enabled = true;
    cfg.max_reps = 48;

    const size_t lengths[] = {16u, 32734u, 32735u, 40000u, 90000u};
    for (size_t n : lengths) {
        std::vector<int32_t> prompt(n, 777);
        RunawayDetector det;
        det.init(cfg, prompt.data(), prompt.size());
        size_t first_trig = 0;
        const size_t limit = n + 100u;
        for (size_t step = 1; step <= limit; ++step) {
            if (det.on_token(777, prompt.data(), prompt.size())) {
                first_trig = step;
                break;
            }
        }
        CHECK(first_trig == n + 48u, "RunawayDetector must trigger at exact N + max_reps even for >=32735 repeated prompts");
    }
}

int main() {
    test_d1a_pipe_feed_conc_and_budget();
    test_d1b_conc_single_win_feed();
    test_d2_mixed_prefill_budget_and_ultra_iso();
    test_d3_anti_thrash_park_cooldown();
    test_runaway_detector_long_repeated_prompt();
    if (g_fail == 0) {
        std::printf("ds4_s66_prefill_sched_test: ALL PASS (sizeof(RunawayDetector)=%zu B)\n",
                    sizeof(strata::ds4::s19::RunawayDetector));
        return 0;
    }
    std::fprintf(stderr, "ds4_s66_prefill_sched_test: %d FAILURES\n", g_fail);
    return 1;
}
