#include "ds4_vmm_promote_s23.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::ds4::s23;

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

static void test_full_and_partial_promote() {
    std::vector<DevVmmBudget> devs = {
        {120, 40, 12, 60, 50},
        {140, 45, 14, 70, 60},
        {140, 45, 14, 70, 60},
        {110, 38, 10, 55, 45},
    };
    auto act = plan_vmm_promote(true, true, true, false, devs, 4, 10, 4);
    CHECK(act == PromoteAction::kPromoteFull, "ample headroom should pick kPromoteFull");

    act = plan_vmm_promote(true, true, true, true, devs, 4, 10, 4);
    CHECK(act == PromoteAction::kNone, "host_mode must return kNone");

    act = plan_vmm_promote(false, false, true, false, devs, 4, 10, 4);
    CHECK(act == PromoteAction::kNone, "unspilled slot must return kNone");

    devs[3].avail_chunks = 20;
    act = plan_vmm_promote(true, true, true, false, devs, 4, 10, 4);
    CHECK(act == PromoteAction::kPromoteIkOnly, "tight VRAM under HiSparse should promote ik-only");

    act = plan_vmm_promote(true, true, false, false, devs, 4, 10, 4);
    CHECK(act == PromoteAction::kNone, "without HiSparse, insufficient full chunks must return kNone");

    act = plan_vmm_promote(false, true, true, false, devs, 4, 10, 4);
    CHECK(act == PromoteAction::kNone, "ckv-only spill with insufficient c_KV room stays HiSparse");

    devs[3].avail_chunks = 90;
    devs[3].need_ik_chunks = 0;
    act = plan_vmm_promote(false, true, true, false, devs, 4, 10, 4);
    CHECK(act == PromoteAction::kPromoteFull, "ckv-only spill with ample room promotes back to full HBM2");
}

static void test_hisparse_ik_reservation_guard() {
    std::vector<DevVmmBudget> devs = {
        {100, 40, 0, 100, 20},
    };
    auto act = plan_vmm_promote(false, true, true, false, devs, 4, 10, 4);
    CHECK(act == PromoteAction::kNone, "must not steal reserved ik chunks during c_KV promote");

    devs[0].avail_chunks = 125;
    act = plan_vmm_promote(false, true, true, false, devs, 4, 10, 4);
    CHECK(act == PromoteAction::kPromoteFull, "should promote when ik reserve + headroom preserved");
}

static void test_cooldown_hysteresis() {
    std::vector<DevVmmBudget> devs = {
        {58, 40, 12, 0, 0},
    };
    auto act = plan_vmm_promote(true, true, false, false, devs, 4, 2, 4);
    CHECK(act == PromoteAction::kNone, "cooldown blocks tight promote to prevent thrash");

    devs[0].avail_chunks = 72;
    act = plan_vmm_promote(true, true, false, false, devs, 4, 1, 4);
    CHECK(act == PromoteAction::kPromoteFull, "abundant free VRAM overrides cooldown");
}

static void test_proactive_l2_victim_selection() {
    std::vector<ParkCandidate> slots = {
        {0, true,  false, false, 250000, 100},
        {1, false, false, true,  200000,  10},
        {2, false, false, false,   1000,  12},
        {3, false, true,  false,    500,  50},
        {4, false, false, false, 180000,  30},
        {5, false, false, false, 190000,  20},
        {6, false, true,  false,  80000,  15},
        {7, false, false, false, 120000,  40},
    };
    auto vic = pick_proactive_l2_park_victims(slots, 4096, 4);
    CHECK(vic.size() == 4, "should select 4 victims");
    CHECK(vic[0] == 6, "oldest closed slot first");
    CHECK(vic[1] == 3, "newer closed slot second");
    CHECK(vic[2] == 5, "oldest open idle slot third");
    CHECK(vic[3] == 4, "second-oldest open idle slot fourth");
}

static void test_s27_4_no_hot_thrash_and_idle_spilled_cleanup() {
    // Scenario observed live on WS2: 1 abandoned idle spilled slot (slot 1), 2 hot open VRAM slots
    // (slot 2 = 520K tok last_used=200, slot 3 = 145K tok last_used=199), 1 cold open VRAM slot (slot 4).
    std::vector<ParkCandidate> slots = {
        {1, false, false, true,   50000,  10},   // idle spilled (stale from earlier burst)
        {2, false, false, false, 520000, 200},   // hottest multi-turn conversation (just finished run_code)
        {3, false, false, false, 145000, 199},   // second-hottest conversation
        {4, false, false, false,  60000,  50},   // cold open VRAM conversation
    };

    // Case 1: Only idle spilled exists (allow_vram_evict=false): clean up slot 1 ONLY, never touch hot VRAM!
    auto v1 = pick_proactive_l2_park_victims(slots, 4096, 4, /*allow_vram_evict=*/false, /*include_idle_spilled=*/true, /*hot_protect=*/2);
    CHECK(v1.size() == 1 && v1[0] == 1, "should park idle spilled slot 1 without evicting hot VRAM slots");

    // Case 2: Moderate VRAM pressure (allow_vram_evict=true, hot_protect=2): park idle spilled (1) + cold (4), keep hot (2, 3)!
    auto v2 = pick_proactive_l2_park_victims(slots, 4096, 4, /*allow_vram_evict=*/true, /*include_idle_spilled=*/true, /*hot_protect=*/2);
    CHECK(v2.size() == 2 && v2[0] == 1 && v2[1] == 4, "should park idle spilled (1) then cold (4), protecting hot (2, 3)");

    // Case 3: Critical VRAM (<10%, hot_protect=0): allow evicting everything LRU after idle spilled
    auto v3 = pick_proactive_l2_park_victims(slots, 4096, 4, /*allow_vram_evict=*/true, /*include_idle_spilled=*/true, /*hot_protect=*/0);
    CHECK(v3.size() == 4 && v3[0] == 1 && v3[1] == 4 && v3[2] == 3 && v3[3] == 2, "critical VRAM (<10%) allows full LRU eviction");
}

int main() {
    test_full_and_partial_promote();
    test_hisparse_ik_reservation_guard();
    test_cooldown_hysteresis();
    test_proactive_l2_victim_selection();
    test_s27_4_no_hot_thrash_and_idle_spilled_cleanup();
    if (g_fail == 0) {
        std::printf("ds4_s23_vmm_promote_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
