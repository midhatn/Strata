// Pure-CPU unit tests for Wave S19 Track 1 scheduling, mixed-tenant spec isolation,
// and stack-resident runaway loop detection (S19-A1, S19-A2, S19-A3).
#include "ds4_sched_s19.hpp"
#include "ds4_hold_s18.hpp"

#include <cstdio>
#include <cstdlib>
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

void test_s19_a1_interleave() {
    using namespace strata::ds4::s19;
    InterleaveCfg cfg;
    CHECK(cfg.min_rem == 8192, "default DS4_INTERLEAVE_MIN_REM must be 8192");
    CHECK(cfg.interactive_burst == 2, "default DS4_INTERACTIVE_BURST must be 2");
    CHECK(cfg.short_prompt_max == 1024, "default short_prompt_max must be 1024");
    CHECK(cfg.enabled(), "interleave enabled by default");
    CHECK(!cfg.is_long_prefill(8191), "8191 < 8192 is not long prefill");
    CHECK(cfg.is_long_prefill(8192), "8192 qualifies as long prefill");
    CHECK(cfg.is_short_prompt(1024), "1024 qualifies as short prompt");
    CHECK(!cfg.is_short_prompt(1025), "1025 is not short prompt");

    InterleaveState st(cfg);
    CHECK(st.should_chunk_admit(16384, 512), "long prompt must chunk-admit when prompt_chunk > 0");
    CHECK(!st.should_chunk_admit(4096, 512), "medium prompt below min_rem keeps default admit");
    CHECK(!st.should_chunk_admit(16384, 0), "prompt_chunk==0 disables chunk admit");

    // Yielded prefill boundary detection & WARM/vision/QUIT deferral
    CHECK(!st.is_yielded_prefill(true, false, 0, 0, 16384), "not started is not mid-yield");
    CHECK(st.is_yielded_prefill(true, false, 0, 2048, 16384), "mid-chunk long prefill is yielded");
    CHECK(!st.is_yielded_prefill(true, false, 0, 16384, 16384), "completed prefill is not yielded");
    CHECK(!st.is_yielded_prefill(true, false, 0, 512, 4096), "short/medium prefill not long-yielded");
    CHECK(st.should_defer_warm(true), "WARM deferred across yielded prefill boundary");
    CHECK(st.should_defer_vision(true), "vision deferred across yielded prefill boundary");
    CHECK(st.should_defer_quit(true), "QUIT teardown deferred across yielded prefill boundary");
    CHECK(!st.should_defer_warm(false), "WARM immediate when no yielded prefill");
    CHECK(!st.should_defer_vision(false), "vision immediate when no yielded prefill");
    CHECK(!st.should_defer_quit(false), "QUIT immediate when no yielded prefill");

    // Interactive burst: with a long prefill queued and sibling decoding, drain 2 decode steps per chunk
    CHECK(st.choose_turn(true, true, true, false, 0, 1, false) == TurnChoice::kDecode,
          "decode step 1 drains before long prefill chunk");
    CHECK(st.choose_turn(true, true, true, false, 1, 1, false) == TurnChoice::kDecode,
          "decode step 2 drains before long prefill chunk");
    CHECK(st.choose_turn(true, true, true, false, 2, 1, false) == TurnChoice::kPrefill,
          "long prefill advances after 2 interactive decode steps");

    // Short prompt (<= 1024) prioritized ahead of long prefill, capped by short_burst_cap
    CHECK(st.pick_short_reader({16384, 256, 32768}) == 1, "short prompt jumps ahead of long prefill");
    CHECK(st.pick_short_reader({2048, 256}) == -1, "no override when no long prefill present");
    InterleaveState st_short(cfg);
    for (int i = 0; i < cfg.short_burst_cap; ++i) {
        CHECK(st_short.choose_turn(true, true, true, true, 0, 1, false) == TurnChoice::kPrefill,
              "short prompt served ahead of long prefill within burst cap");
    }
    CHECK(st_short.choose_turn(true, true, true, true, 0, 1, false) == TurnChoice::kDecode,
          "short prompt burst cap yields back to decode");

    // Rollback (=0): exact legacy behavior restored
    InterleaveCfg off_rem = cfg;
    off_rem.min_rem = 0;
    CHECK(!off_rem.enabled(), "DS4_INTERLEAVE_MIN_REM=0 disables interleaving");
    InterleaveState st_off(off_rem);
    CHECK(!st_off.should_chunk_admit(32768, 512), "disabled does not chunk-admit");
    CHECK(!st_off.should_defer_warm(true), "disabled does not defer WARM");
    CHECK(!st_off.should_defer_vision(true), "disabled does not defer vision");
    CHECK(!st_off.should_defer_quit(true), "disabled does not defer QUIT");
    CHECK(st_off.choose_turn(true, true, true, false, 1, 1, false) == TurnChoice::kPrefill,
          "disabled honors base_read_rounds=1 identically to legacy");

    InterleaveCfg off_burst = cfg;
    off_burst.interactive_burst = 0;
    CHECK(!off_burst.enabled(), "DS4_INTERACTIVE_BURST=0 disables interleaving");
}

void test_s19_a2_mixed_spec_isolation() {
    using namespace strata::ds4::s19;
    using strata::ds4::s18::HoldState;

    // Simulate --parallel 128 mixed workload:
    //   - 8 unconstrained spec=1 agents (room=128)
    //   - 60 spec=0 constrained agents
    //   - 60 hold_brake-active agents (clamp_room -> 1)
    HoldState braked;
    braked.init(100, 999, 50);
    const int braked_room = braked.clamp_room(128, 55);
    CHECK(braked_room == 1, "active hold_brake clamps room to 1");

    HoldState pre_brake;
    pre_brake.init(100, 999, 50);
    const int pre_brake_room = pre_brake.clamp_room(128, 20);
    CHECK(pre_brake_room == 30, "pre-brake hold still allows speculative room > 1");

    std::vector<SpecSlotInfo> slots;
    for (int i = 0; i < 8; ++i) slots.push_back({true, false, 128});
    for (int i = 0; i < 60; ++i) slots.push_back({false, false, 128});
    for (int i = 0; i < 60; ++i) slots.push_back({true, false, braked_room});

    const SpecPartition p = partition_spec_batch(slots);
    CHECK(p.is_mixed(), "128-slot mixed tenant batch detected as mixed");
    CHECK(p.spec_idx.size() == 8u, "exactly 8 unconstrained slots remain spec_eligible");
    CHECK(p.nospec_idx.size() == 120u, "120 spec=0 + hold_brake slots isolated to nospec");
    CHECK(!p.any_pen, "no penalties in baseline mixed batch");

    // Verify share math when 32 constrained + 4 unconstrained share vmax=64:
    // Legacy vmax/nn = 64/36 = 1 (kills DSpark & REST!). Isolated share = (64-32)/4 = 8!
    CHECK(mixed_spec_share(64, 36, 4, false) == 1, "legacy share collapses to 1");
    CHECK(mixed_spec_share(64, 36, 4, true) == 8, "isolated share gives 8 rows/slot to unconstrained siblings");
    CHECK(mixed_spec_share(64, 64, 4, true) == 1, "saturated 64-slot group reports share=1");

    // Verify shared-spipe admissibility:
    // Case A: 4 spec + 12 nospec in 4-slot spipe (row_budget=64, max_grp=32) -> fits cleanly!
    std::vector<SpecSlotInfo> small_mix;
    for (int i = 0; i < 4; ++i) small_mix.push_back({true, false, 64});
    for (int i = 0; i < 12; ++i) small_mix.push_back({false, false, 64});
    const SpecPartition pm_small = partition_spec_batch(small_mix);
    CHECK(can_share_mixed_spipe(pm_small, 4, 32, 64, 0, 2),
          "small penalty-free mixed batch shares spipe with full spec headroom");

    // Case B: Adding 1 penalty slot prevents shared spipe so isolation splits cleanly
    small_mix.push_back({false, true, 64});
    const SpecPartition pm_pen = partition_spec_batch(small_mix);
    CHECK(pm_pen.any_pen && !pm_pen.spec_any_pen, "penalty isolated to nospec slot");
    CHECK(!can_share_mixed_spipe(pm_pen, 4, 32, 64, 0, 2),
          "penalty slot triggers isolated split instead of disabling sibling spec");

    // Case C: 120 nospec + 8 spec with row_budget=32 cannot guarantee >=2 rows per spec slot
    CHECK(!can_share_mixed_spipe(p, 4, 32, 32, 0, 2),
          "tight row_budget triggers clean spec/nospec split");

    // Verify 1-pass vs split policy in verify_multi fallback:
    //   - Small mixed batch (3 spec + 1 cool/braked <= 64) MUST stay 1 forward pass!
    CHECK(!should_split_mixed_verify(3, 1, 64),
          "3 spec + 1 cool (7 <= 64) must stay in 1 verify_multi pass");
    CHECK(mixed_spec_share(64, 4, 3, true) == 21,
          "3 spec + 1 cool shares remaining 63 rows -> 21 rows/spec slot");
    //   - Medium mixed batch (4 spec + 32 nospec -> 32 + 8 = 40 <= 64) also fits 1 pass!
    CHECK(!should_split_mixed_verify(4, 32, 64),
          "4 spec + 32 nospec (40 <= 64) fits in 1 verify_multi pass with 8 rows/spec slot");
    //   - Oversized mixed batches (40 nospec + 24 spec = 88 > 64, or 120 + 8 = 136 > 64) MUST split!
    CHECK(should_split_mixed_verify(24, 40, 64),
          "40 nospec + 24 spec (88 > 64) must split so spec slots are not starved");
    CHECK(should_split_mixed_verify(8, 120, 64),
          "120 nospec + 8 spec (--parallel 128) must split cleanly");
    //   - Homogeneous batches never split
    CHECK(!should_split_mixed_verify(0, 64, 64), "all-nospec never splits");
    CHECK(!should_split_mixed_verify(32, 0, 64), "all-spec never splits");
}

void test_s19_a3_runaway_detector() {
    using namespace strata::ds4::s19;
    static_assert(sizeof(RunawayDetector) <= 2048, "RunawayDetector must be <= 2 KiB");
    CHECK(sizeof(RunawayDetector) <= 2048, "sizeof(RunawayDetector) <= 2048 B");

    RunawayCfg cfg;
    CHECK(cfg.enabled && cfg.max_reps == 48, "default RunawayCfg is enabled=true, max_reps=48");

    // 1. Exact 48x 16-token repetition loop: 47x must NOT trigger, 48th MUST trigger!
    {
        RunawayDetector det;
        std::vector<int32_t> prompt(64);
        for (int i = 0; i < 64; ++i) prompt[static_cast<size_t>(i)] = 1000 + i;
        det.init(cfg, prompt.data(), prompt.size());

        bool tripped = false;
        int tripped_rep = -1;
        for (int rep = 1; rep <= 48; ++rep) {
            for (int j = 0; j < 16; ++j) {
                const bool hit = det.on_token(5000 + j, prompt.data(), prompt.size());
                if (hit && !tripped) {
                    tripped = true;
                    tripped_rep = rep;
                }
            }
        }
        CHECK(tripped, "48x 16-token loop must trigger runaway guard");
        CHECK(tripped_rep == 48, "must trigger on exact 48th repetition (not earlier)");
    }

    // 2. Period-1 repetition loop (same token repeated)
    {
        RunawayDetector det;
        det.init(cfg, nullptr, 0);
        bool tripped = false;
        int tripped_at = -1;
        for (int i = 1; i <= 100; ++i) {
            if (det.on_token(42, nullptr, 0)) {
                tripped = true;
                tripped_at = i;
                break;
            }
        }
        CHECK(tripped, "period-1 loop must trigger runaway guard");
        CHECK(tripped_at == 16 + 47, "period-1 triggers at exact 48th 16-gram (token 63)");
    }

    // 3. Period-32 repetition loop (32 distinct 16-grams repeating in 128-entry table)
    {
        RunawayDetector det;
        det.init(cfg, nullptr, 0);
        bool tripped = false;
        int tripped_rep = -1;
        for (int rep = 1; rep <= 50 && !tripped; ++rep) {
            for (int j = 0; j < 32; ++j) {
                if (det.on_token(9000 + j, nullptr, 0)) {
                    tripped = true;
                    tripped_rep = rep;
                    break;
                }
            }
        }
        CHECK(tripped && tripped_rep == 48, "period-32 loop triggers on exact 48th repetition");
    }

    // 4. Prompt-copy exemption: a 16-token block repeated 60x in a large prompt (2000+ tok)
    //    copied verbatim 60x MUST NOT trigger, while looping 48x BEYOND the prompt MUST trigger!
    {
        RunawayDetector det;
        std::vector<int32_t> prompt;
        prompt.reserve(2500);
        for (int i = 0; i < 1200; ++i) prompt.push_back(20000 + i);
        for (int rep = 0; rep < 60; ++rep) {
            for (int j = 0; j < 16; ++j) prompt.push_back(7700 + j);
        }
        det.init(cfg, prompt.data(), prompt.size());

        bool false_pos = false;
        for (int rep = 1; rep <= 60; ++rep) {
            for (int j = 0; j < 16; ++j) {
                if (det.on_token(7700 + j, prompt.data(), prompt.size())) false_pos = true;
            }
        }
        CHECK(!false_pos, "verbatim copy of 60x repeated prompt block must be exempt (0 false positives)");

        // Continue looping 48 MORE times beyond the prompt's 60 occurrences -> must catch!
        bool caught_excess = false;
        int excess_rep = -1;
        for (int rep = 1; rep <= 50 && !caught_excess; ++rep) {
            for (int j = 0; j < 16; ++j) {
                if (det.on_token(7700 + j, prompt.data(), prompt.size())) {
                    caught_excess = true;
                    excess_rep = rep;
                    break;
                }
            }
        }
        CHECK(caught_excess && excess_rep == 48,
              "excess 48x loop beyond prompt copies must still be caught");
    }

    // 5. Diverse normal generation (4096 tokens, including occasional 20x phrasing) never triggers
    {
        RunawayDetector det;
        det.init(cfg, nullptr, 0);
        bool false_pos = false;
        for (int i = 0; i < 4096; ++i) {
            const int32_t tok = (i % 97 == 0) ? 111 : (30000 + i);
            if (det.on_token(tok, nullptr, 0)) false_pos = true;
        }
        CHECK(!false_pos, "normal diverse generation must never trigger");
    }

    // 6. Sibling isolation: slot A triggers runaway while slot B stays untouched
    {
        RunawayDetector slot_a, slot_b;
        slot_a.init(cfg, nullptr, 0);
        slot_b.init(cfg, nullptr, 0);
        bool a_hit = false, b_hit = false;
        for (int rep = 0; rep < 48; ++rep) {
            for (int j = 0; j < 16; ++j) {
                if (slot_a.on_token(800 + j, nullptr, 0)) a_hit = true;
                if (slot_b.on_token(50000 + rep * 16 + j, nullptr, 0)) b_hit = true;
            }
        }
        CHECK(a_hit && !b_hit, "runaway on slot A must never affect sibling slot B");
    }

    // 7. Rollback (DS4_RUNAWAY_GUARD=0) disables cleanly
    {
        RunawayCfg off = cfg;
        off.enabled = false;
        RunawayDetector det;
        det.init(off, nullptr, 0);
        bool hit = false;
        for (int i = 0; i < 1000; ++i) {
            if (det.on_token(42, nullptr, 0)) hit = true;
        }
        CHECK(!hit, "DS4_RUNAWAY_GUARD=0 must disable runaway detection completely");
    }
}

}   // namespace

int main() {
    test_s19_a1_interleave();
    test_s19_a2_mixed_spec_isolation();
    test_s19_a3_runaway_detector();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_s19_sched_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("ds4_s19_sched_test: ALL PASS (sizeof(RunawayDetector)=%zu B)\n",
                sizeof(strata::ds4::s19::RunawayDetector));
    return 0;
}
