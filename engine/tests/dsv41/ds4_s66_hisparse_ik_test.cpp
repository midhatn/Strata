// Cleanroom Wave S66-B unit tests:
//   - Fix B1: True ik-first multi-tier eviction (inactive c_KV -> active c_KV -> self c_KV -> inactive full)
//   - Fix B2: Dynamic ik headroom floor (>1M combined active tokens across 96-256 conversations)
//   - Fix B3: HiSparse-safe feed_windows() gate (kv_ik_is_spilled semantics) & S23 ik-first promote priority
//   - End-to-end 96-slot x 30K-token VMM pool state-machine comparison (legacy vs Wave S66-B)
#include "ds4_s66_hisparse_ik.hpp"
#include "ds4_vmm_promote_s23.hpp"
#include "ds4_vram_s16.cuh"
#include "ds4_vram_s17.cuh"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::ds4::s66;
using namespace strata::ds4::s23;
using namespace strata::ds4::vram_s16;
using namespace strata::ds4::vram_s17;

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

static EvictSlotInfo make_slot(
    int slot, bool active, bool closed, bool held,
    bool slot_sp, bool ckv_sp,
    size_t ckv_excl, size_t ckv_tot,
    bool ik_any, bool ik_excl,
    uint64_t touch) {
    EvictSlotInfo s{};
    s.slot = slot;
    s.active = active;
    s.closed = closed;
    s.held = held;
    s.slot_spilled = slot_sp;
    s.ckv_spilled = ckv_sp;
    s.ckv_has_any = (ckv_tot > 0u);
    s.ckv_has_excl = (ckv_excl > 0u);
    s.ckv_excl_chunks = ckv_excl;
    s.ckv_total_chunks = ckv_tot;
    s.ik_has_any = ik_any;
    s.ik_has_excl = ik_excl;
    s.last_touch = touch;
    return s;
}

static void test_evict_tiers_and_active_ckv_fallback() {
    // 1. Phase 1 (inactive c_KV-only) always beats Phase 2 (active c_KV-only), even if active slot is bigger.
    {
        std::vector<EvictSlotInfo> slots = {
            make_slot(0, /*active=*/true,  false, false, false, false, 20, 20, true, true, 10),  // self
            make_slot(1, /*active=*/true,  false, false, false, false, 50, 50, true, true,  5),  // active huge c_KV
            make_slot(2, /*active=*/false, false, false, false, false,  4,  4, true, true, 30),  // inactive open
            make_slot(3, /*active=*/false, true,  false, false, false,  2,  2, true, true, 40),  // inactive closed
        };
        auto dec = pick_hisparse_evict_victim(slots, /*self=*/0, /*is_ik=*/true, /*hisparse=*/true, /*active_evict=*/true);
        CHECK(dec.victim == 3 && dec.ckv_only && dec.tier == EvictTier::kInactiveCkvOnly,
              "Phase 1 must pick closed inactive c_KV-only before open inactive or active");

        // Mark slot 3 already ckv_spilled -> must pick slot 2 (open inactive c_KV-only), NEVER full-spilling slot 3's ik!
        slots[3].ckv_spilled = true;
        dec = pick_hisparse_evict_victim(slots, 0, true, true, true);
        CHECK(dec.victim == 2 && dec.ckv_only && dec.tier == EvictTier::kInactiveCkvOnly,
              "Phase 1 must pick remaining open inactive c_KV-only and keep slot 3 ik in HBM2");
    }

    // 2. Phase 2 (active c_KV-only): when no inactive c_KV remains, pick active o2 != self_s:
    //    exclusive first -> largest exclusive c_KV chunks -> largest total c_KV -> oldest LRU -> lowest slot.
    {
        std::vector<EvictSlotInfo> slots = {
            make_slot(0, true,  false, false, false, false, 30, 30, true, true,  1),  // self (must NOT pick in Phase 2)
            make_slot(1, true,  false, false, false, false,  0, 40, true, true,  2),  // active shared-only c_KV
            make_slot(2, true,  false, false, false, false, 12, 12, true, true, 50),  // active excl=12 newer
            make_slot(3, true,  false, false, false, false, 16, 16, true, true, 90),  // active excl=16 newest (largest!)
            make_slot(4, true,  false, false, false, false, 16, 16, true, true, 20),  // active excl=16 older (LRU winner!)
            make_slot(5, false, true,  false, false, true,   0,  0, true, true,  3),  // inactive with ONLY ik left
        };
        auto dec = pick_hisparse_evict_victim(slots, 0, /*is_ik=*/true, /*hisparse=*/true, /*active_evict=*/true);
        CHECK(dec.victim == 4 && dec.ckv_only && dec.tier == EvictTier::kActiveCkvOnly,
              "Phase 2 must pick active slot with largest exclusive c_KV chunks, breaking ties by oldest touch");

        // After slot 4 is ckv_spilled, slot 3 (excl=16) must win over slot 2 (excl=12) and slot 1 (excl=0).
        slots[4].ckv_spilled = true;
        dec = pick_hisparse_evict_victim(slots, 0, true, true, true);
        CHECK(dec.victim == 3 && dec.ckv_only && dec.tier == EvictTier::kActiveCkvOnly,
              "Phase 2 must pick next largest exclusive active c_KV victim");

        // After slots 3 and 2 are ckv_spilled, slot 1 (shared-only c_KV) is still picked before spilling any ik!
        slots[3].ckv_spilled = true;
        slots[2].ckv_spilled = true;
        dec = pick_hisparse_evict_victim(slots, 0, true, true, true);
        CHECK(dec.victim == 1 && dec.ckv_only && dec.tier == EvictTier::kActiveCkvOnly,
              "Phase 2 must drain remaining non-exclusive active c_KV before touching any ik");

        // Phase 2b: After slot 1 is ckv_spilled, ONLY self (slot 0) has c_KV -> spill self c_KV before inactive ik!
        slots[1].ckv_spilled = true;
        dec = pick_hisparse_evict_victim(slots, 0, true, true, true);
        CHECK(dec.victim == 0 && dec.ckv_only && dec.tier == EvictTier::kSelfCkvOnly,
              "Phase 2b must spill self c_KV-only before spilling inactive slot 5's ik");

        // Phase 3: Only after ZERO c_KV exists anywhere (including self!), fall back to inactive full-spill (slot 5).
        slots[0].ckv_spilled = true;
        dec = pick_hisparse_evict_victim(slots, 0, true, true, true);
        CHECK(dec.victim == 5 && !dec.ckv_only && dec.tier == EvictTier::kInactiveFull,
              "Phase 3 must fall back to inactive full-spill only when zero c_KV exists anywhere");

        // Phase 4: Once inactive slot 5 is also full-spilled, return kNone (caller falls back to self full-spill).
        slots[5].slot_spilled = true;
        dec = pick_hisparse_evict_victim(slots, 0, true, true, true);
        CHECK(dec.victim == -1 && dec.tier == EvictTier::kNone,
              "Phase 4 must return kNone when 100% of HBM2 is active ik");
    }

    // 3. c_KV requester under HiSparse MUST NEVER evict active slots' c_KV or any slot's ik!
    {
        std::vector<EvictSlotInfo> slots = {
            make_slot(0, true,  false, false, false, false, 10, 10, true, true, 10),
            make_slot(1, true,  false, false, false, false, 50, 50, true, true,  1),
            make_slot(2, false, true,  false, false, true,   0,  0, true, true,  2), // inactive with ik only
        };
        auto dec = pick_hisparse_evict_victim(slots, 0, /*is_ik=*/false, /*hisparse=*/true, /*active_evict=*/true);
        CHECK(dec.victim == -1 && dec.tier == EvictTier::kNone,
              "c_KV requester must NOT evict active c_KV or inactive ik (avoids ping-pong & preserves ik)");
    }

    // 4. Disabling active_ckv_evict (DS4_HISPARSE_ACTIVE_CKV_EVICT=0) skips Phase 2 cleanly.
    {
        std::vector<EvictSlotInfo> slots = {
            make_slot(0, true,  false, false, false, true,   0,  0, true, true, 10),
            make_slot(1, true,  false, false, false, false, 40, 40, true, true,  1),
            make_slot(2, false, true,  false, false, true,   0,  0, true, true,  2),
        };
        auto dec = pick_hisparse_evict_victim(slots, 0, /*is_ik=*/true, /*hisparse=*/true, /*active_evict=*/false);
        CHECK(dec.victim == 2 && !dec.ckv_only && dec.tier == EvictTier::kInactiveFull,
              "active_ckv_evict_on=false must skip active slot 1 and proceed to Phase 3");
    }

    // 5. Legacy non-HiSparse mode preserves original inactive-only full-spill behavior.
    {
        std::vector<EvictSlotInfo> slots = {
            make_slot(0, true,  false, false, false, false, 10, 10, true, true, 10),
            make_slot(1, true,  false, false, false, false, 40, 40, true, true,  1),
            make_slot(2, false, false, true,  false, false,  5,  5, true, true,  2),
            make_slot(3, false, false, false, false, false,  5,  5, true, true, 99),
        };
        auto dec = pick_hisparse_evict_victim(slots, 0, true, /*hisparse=*/false, true);
        CHECK(dec.victim == 3 && !dec.ckv_only && dec.tier == EvictTier::kInactiveFull,
              "non-HiSparse mode must prefer unheld inactive over held inactive and never touch active");
    }

    // 6. HiSparseEvictGuard tried_ckv / tried_full skipping prevents zero-progress loops.
    {
        std::vector<EvictSlotInfo> slots = {
            make_slot(0, true, false, false, false, false,  4,  4, true, true, 50),
            make_slot(1, true, false, false, false, false, 20, 20, true, true, 10),
            make_slot(2, true, false, false, false, false, 10, 10, true, true, 20),
        };
        HiSparseEvictGuard g(slots.size());
        auto d1 = pick_hisparse_evict_victim(slots, 0, true, true, true, g.tried_ckv, g.tried_full);
        CHECK(d1.victim == 1 && d1.tier == EvictTier::kActiveCkvOnly && g.allow(d1.victim, d1.ckv_only),
              "guard iteration 1 picks largest active c_KV (slot 1)");
        // Simulate slot 1 failing to free enough without mutating slots[1].ckv_spilled:
        auto d2 = pick_hisparse_evict_victim(slots, 0, true, true, true, g.tried_ckv, g.tried_full);
        CHECK(d2.victim == 2 && d2.tier == EvictTier::kActiveCkvOnly && g.allow(d2.victim, d2.ckv_only),
              "guard iteration 2 skips already-tried slot 1 and picks slot 2");
        auto d3 = pick_hisparse_evict_victim(slots, 0, true, true, true, g.tried_ckv, g.tried_full);
        CHECK(d3.victim == 0 && d3.tier == EvictTier::kSelfCkvOnly && g.allow(d3.victim, d3.ckv_only),
              "guard iteration 3 advances to Phase 2b self c_KV");
        auto d4 = pick_hisparse_evict_victim(slots, 0, true, true, true, g.tried_ckv, g.tried_full);
        CHECK(d4.victim == -1 && d4.tier == EvictTier::kNone,
              "guard iteration 4 terminates cleanly with zero loop");
    }
}

static void test_dynamic_ik_reserve_above_1m_tokens() {
    const size_t gran = 2u << 20;   // 2 MiB VMM chunk
    // Pair 0 live geometry: 540 chunks (1080 MiB), static 1M ik reserve = 60 chunks.
    const size_t total = 540u;
    const size_t ik_res = 60u;

    // 1. Dynamic floor calculation: max(ceil(540 * 10%), ceil(96 * 256KiB / 2MiB)) = max(54, 12) = 54 chunks.
    const size_t floor_96 = compute_dynamic_ik_floor_chunks(total, gran, /*open_slots=*/96u, /*pct=*/10, /*kib=*/256u);
    CHECK(floor_96 == 54u, "10% of 540 chunks should yield 54-chunk dynamic ik headroom floor");

    // Per-slot KiB override dominates when large (256 slots * 1024 KiB = 128 chunks > 54 chunks).
    const size_t floor_256_big = compute_dynamic_ik_floor_chunks(total, gran, 256u, 10, 1024u);
    CHECK(floor_256_big == 128u, "per-slot KiB floor must override percentage floor when larger");

    // Cap at total / 2 prevents locking >50% of pool as permanently idle headroom.
    const size_t floor_capped = compute_dynamic_ik_floor_chunks(total, gran, 256u, 50, 4096u);
    CHECK(floor_capped == 270u, "dynamic floor must be capped at total_chunks / 2");

    // Edge cases: disabled (0, 0), empty pool (0), 1-chunk pool (1).
    CHECK(compute_dynamic_ik_floor_chunks(total, gran, 96u, 0, 0u) == 0u, "0% & 0 KiB yields 0 floor");
    CHECK(compute_dynamic_ik_floor_chunks(0u, gran, 96u, 10, 256u) == 0u, "0-chunk pool yields 0 floor");
    CHECK(compute_dynamic_ik_floor_chunks(1u, gran, 96u, 10, 256u) == 0u, "1-chunk pool capped at 0");

    // 2. Below 1M combined tokens (ik_mapped = 0 < ik_res = 60): static_need (60) > dyn_floor (54).
    CHECK(effective_ik_guard_chunks(ik_res, 0u, floor_96) == 60u, "below 1M: static reserve dominates");
    CHECK(!hisparse_ckv_can_take_chunk(/*free=*/60u, ik_res, 0u, floor_96), "free==60 blocked by static 60");
    CHECK(hisparse_ckv_can_take_chunk(/*free=*/61u, ik_res, 0u, floor_96), "free==61 allowed");

    // 3. Above 1M combined tokens (96 convs x 30K = 2.88M tok -> ik_mapped = 175 > ik_res = 60)!
    //    Legacy static check (dyn_floor=0) computed ik_need=0 and let c_KV drain free_chunks all the way to 0!
    CHECK(hisparse_ckv_can_take_chunk(/*free=*/1u, ik_res, 175u),
          "legacy 3-arg call (dyn_floor=0) allows c_KV down to free=1 when ik_mapped > ik_reserved");
    //    Wave S66-B2 dynamic floor protects 54 free chunks (108 MiB) even when ik_mapped = 175 >> ik_reserved = 60!
    CHECK(effective_ik_guard_chunks(ik_res, 175u, floor_96) == 54u, "above 1M: dynamic floor protects 54 chunks");
    CHECK(!hisparse_ckv_can_take_chunk(/*free=*/54u, ik_res, 175u, floor_96),
          "above 1M: c_KV MUST be blocked at free==54 to preserve dynamic ik headroom");
    CHECK(!hisparse_ckv_can_take_chunk(/*free=*/10u, ik_res, 175u, floor_96),
          "above 1M: c_KV MUST be blocked at free==10");
    CHECK(hisparse_ckv_can_take_chunk(/*free=*/55u, ik_res, 175u, floor_96),
          "above 1M: c_KV allowed when free > dynamic floor (55 > 54)");

    // 4. SharedKvPrefix mixed check (hisparse_can_take_mixed) with dynamic floor above 1M tokens.
    CHECK(hisparse_can_take_mixed(/*free=*/20u, /*need=*/12u, /*need_ik=*/12u, ik_res, 175u, floor_96),
          "pure ik prefix always allowed regardless of dynamic floor");
    CHECK(!hisparse_can_take_mixed(/*free=*/60u, /*need=*/10u, /*need_ik=*/2u, ik_res, 175u, floor_96),
          "mixed c_KV+ik prefix leaving 50 < 54 must be blocked by dynamic floor");
    CHECK(hisparse_can_take_mixed(/*free=*/64u, /*need=*/10u, /*need_ik=*/2u, ik_res, 175u, floor_96),
          "mixed c_KV+ik prefix leaving 54 >= 54 must succeed");
}

static void test_s23_promote_priority_and_ordering() {
    std::vector<DevVmmBudget> devs = {
        {120, 40, 12, 60, 100, 54},   // >1M ik_used=100, dyn_floor=54
        {140, 40, 12, 60, 100, 64},   // >1M ik_used=100, dyn_floor=64
    };

    // 1. While another live slot has ik spilled (any_other_ik_spilled=true):
    //    - c_KV-only spilled slot MUST defer (kNone) so full-spilled slots reclaim HBM2 ik first!
    auto act = plan_vmm_promote(/*slot_sp=*/false, /*ckv_sp=*/true, /*hisparse=*/true, /*host=*/false,
                                devs, /*headroom=*/4, /*delta=*/10, /*cooldown=*/4, /*any_other_ik=*/true);
    CHECK(act == PromoteAction::kNone,
          "c_KV-only spilled slot must defer promotion while any other slot has ik spilled");

    //    - Full-spilled slot prefers kPromoteIkOnly over kPromoteFull when other ik-spilled slots wait,
    //      so all full-spilled slots recover HBM2 ik before anyone consumes 3.6x larger c_KV!
    act = plan_vmm_promote(/*slot_sp=*/true, /*ckv_sp=*/true, /*hisparse=*/true, /*host=*/false,
                           devs, 4, 10, 4, /*any_other_ik=*/true);
    CHECK(act == PromoteAction::kPromoteIkOnly,
          "full-spilled slot must take kPromoteIkOnly while other slots also have ik spilled");

    // 2. Once NO other slot has ik spilled (any_other_ik_spilled=false):
    //    - c_KV-only slot with avail=120, need_ckv=40 -> avail_after=80 >= max(0, 54)+4=58 -> kPromoteFull!
    devs[0].need_ik_chunks = 0;
    devs[1].need_ik_chunks = 0;
    act = plan_vmm_promote(false, true, true, false, devs, 4, 10, 4, /*any_other_ik=*/false);
    CHECK(act == PromoteAction::kPromoteFull,
          "c_KV-only slot promotes to full HBM2 once no other ik-spilled slot exists and dyn floor preserved");

    //    - Dynamic floor blocks c_KV-only promote when avail_after (120-65=55) < dyn_floor(54)+headroom(4)=58!
    devs[0].need_ckv_chunks = 65;
    act = plan_vmm_promote(false, true, true, false, devs, 4, 10, 4, false);
    CHECK(act == PromoteAction::kNone,
          "c_KV-only promote must not invade dynamic ik headroom floor + headroom margin");

    //    - Full-spilled slot when alone still falls back cleanly to kPromoteIkOnly if full invades dynamic floor!
    devs[0].need_ik_chunks = 12;
    devs[1].need_ik_chunks = 12;
    act = plan_vmm_promote(true, true, true, false, devs, 4, 10, 4, false);
    CHECK(act == PromoteAction::kPromoteIkOnly,
          "full-spilled slot promotes ik-only when c_KV would invade dynamic ik floor");

    // 3. Batch ordering (order_promote_candidates): ik_spilled -> ckv_spilled -> resident (MRU within tier).
    std::vector<PromoteSlotInfo> cands = {
        {0, false, false, 500},   // resident
        {1, false, true,  600},   // ckv-only newer
        {2, true,  true,  100},   // full-spilled older
        {3, false, true,  200},   // ckv-only older
        {4, true,  true,  400},   // full-spilled newer
    };
    const auto ord = order_promote_candidates(cands);
    CHECK(ord.size() == 5u, "order_promote_candidates preserves all candidates");
    CHECK(ord[0] == 4 && ord[1] == 2, "full-spilled (ik spilled) slots must come first, MRU order");
    CHECK(ord[2] == 1 && ord[3] == 3, "c_KV-only spilled slots must come second, MRU order");
    CHECK(ord[4] == 0, "resident slots come last");
}

static void test_kv_ik_is_spilled_and_feed_windows_gate() {
    // Truth table for feed_windows_pipe_allowed(ik_spilled, ckv_spilled, hisparse_pipe_win_on):
    //   HBM2-resident (false, false): always allowed
    CHECK(feed_windows_pipe_allowed(false, false, true),  "HBM2-resident allowed when flag=1");
    CHECK(feed_windows_pipe_allowed(false, false, false), "HBM2-resident allowed when flag=0");
    //   HiSparse c_KV-only spilled (false, true): allowed when flag=1, blocked when flag=0
    CHECK(feed_windows_pipe_allowed(false, true, true),   "HiSparse c_KV-only MUST enable 4-stage feed_windows");
    CHECK(!feed_windows_pipe_allowed(false, true, false), "DS4_HISPARSE_PIPE_FEED_WIN=0 disables HiSparse feed_windows");
    //   Full-spilled (ik on PCIe: true, true or true, false): ALWAYS blocked
    CHECK(!feed_windows_pipe_allowed(true, true, true),   "full-spilled slot blocked from 4-stage feed_windows");
    CHECK(!feed_windows_pipe_allowed(true, true, false),  "full-spilled slot blocked when flag=0");
    CHECK(!feed_windows_pipe_allowed(true, false, true),  "ik-spilled slot always blocked");
}

// End-to-end 96-active-conversation x 30K-token VMM simulation on a 540-chunk (1080 MiB) pair pool:
// Proves legacy S16 suffers massive full ik spills while Wave S66-B achieves ZERO full ik spills!
static void test_96_active_conversations_simulation() {
    struct SimSlot {
        size_t ckv_chunks = 0;
        size_t ik_chunks = 0;
        bool ckv_spilled = false;
        bool slot_spilled = false;
        uint64_t touch = 0;
    };

    auto run_sim = [](bool s66_enabled, int& out_full_spills, int& out_ckv_spills, size_t& out_ik_in_hbm) {
        constexpr int kN = 96;
        constexpr size_t kTotalChunks = 540u;   // Pair 0 live pool = 1080 MiB
        constexpr size_t kIkRes = 60u;          // Static 1M ik reserve
        constexpr size_t kGran = 2u << 20;
        // Each 30K+ conversation on Pair 0 grows c_KV every step (up to 7 chunks = 672 chunks > 540 pool)
        // and grows ik at steps 0, 4, and 6 (3 chunks/slot = 288 chunks < 540 pool, > static 1M ik_res=60).
        // By step 4, combined tokens exceed 1M AND c_KV has completely filled the 540-chunk pool while all 96
        // slots are active â€” reproducing the exact live high-concurrency failure mode!
        constexpr size_t kTargetIk = 3u;
        constexpr size_t kTargetCkv = 7u;

        std::vector<SimSlot> slots(kN);
        size_t free_ch = kTotalChunks;
        size_t ik_mapped = 0u;
        uint64_t clk = 0u;
        out_full_spills = 0;
        out_ckv_spills = 0;

        auto spill_ckv = [&](int idx) {
            SimSlot& x = slots[(size_t) idx];
            if (x.ckv_spilled || x.slot_spilled) return;
            free_ch += x.ckv_chunks;
            x.ckv_chunks = 0u;
            x.ckv_spilled = true;
            ++out_ckv_spills;
        };
        auto spill_full = [&](int idx) {
            SimSlot& x = slots[(size_t) idx];
            if (x.slot_spilled) return;
            free_ch += x.ckv_chunks + x.ik_chunks;
            ik_mapped -= x.ik_chunks;
            x.ckv_chunks = 0u;
            x.ik_chunks = 0u;
            x.ckv_spilled = true;
            x.slot_spilled = true;
            ++out_full_spills;
        };

        // Grow all 96 active conversations lockstep in 7 steps (all 96 are active simultaneously!).
        for (size_t step = 0; step < kTargetCkv; ++step) {
            for (int s = 0; s < kN; ++s) {
                SimSlot& me = slots[(size_t) s];
                me.touch = ++clk;
                if (me.slot_spilled) continue;

                const size_t dyn_floor = s66_enabled
                    ? compute_dynamic_ik_floor_chunks(kTotalChunks, kGran, (size_t) kN, 10, 256u)
                    : 0u;

                auto try_grow = [&](bool is_ik) {
                    if (me.slot_spilled) return;
                    if (!is_ik && me.ckv_spilled) return;
                    if (is_ik && me.ik_chunks >= kTargetIk) return;
                    if (!is_ik && me.ckv_chunks >= kTargetCkv) return;

                    auto allowed = [&]() -> bool {
                        if (is_ik) return free_ch > 0u;
                        return free_ch > 0u && hisparse_ckv_can_take_chunk(free_ch, kIkRes, ik_mapped, dyn_floor);
                    };

                    if (!allowed()) {
                        if (s66_enabled) {
                            HiSparseEvictGuard g(kN);
                            while (!allowed()) {
                                std::vector<EvictSlotInfo> infos;
                                infos.reserve(kN);
                                for (int o = 0; o < kN; ++o) {
                                    const SimSlot& xs = slots[(size_t) o];
                                    infos.push_back(make_slot(
                                        o, /*active=*/true, false, false, xs.slot_spilled, xs.ckv_spilled,
                                        xs.ckv_chunks, xs.ckv_chunks, xs.ik_chunks > 0, xs.ik_chunks > 0, xs.touch));
                                }
                                auto dec = pick_hisparse_evict_victim(infos, s, is_ik, true, true, g.tried_ckv, g.tried_full);
                                if (dec.victim < 0 || !g.allow(dec.victim, dec.ckv_only)) break;
                                if (dec.ckv_only) spill_ckv(dec.victim);
                                else spill_full(dec.victim);
                            }
                        }
                        // Legacy mode: active_mask skips all 96 active slots -> vic == -1 immediately!
                    }

                    if (allowed()) {
                        --free_ch;
                        if (is_ik) { ++me.ik_chunks; ++ik_mapped; }
                        else { ++me.ckv_chunks; }
                    } else {
                        if (!is_ik) spill_ckv(s);
                        else spill_full(s);
                    }
                };

                const bool grow_ik_now = (step == 0u || step == 4u || step == 6u);
                if (s66_enabled) {
                    // S66-B1: grow ik BEFORE c_KV
                    if (grow_ik_now) try_grow(true);
                    try_grow(false);
                } else {
                    // Legacy: grow c_KV BEFORE ik
                    try_grow(false);
                    if (grow_ik_now) try_grow(true);
                }
            }
        }
        out_ik_in_hbm = ik_mapped;
    };

    int leg_full = 0, leg_ckv = 0;
    size_t leg_ik = 0;
    run_sim(false, leg_full, leg_ckv, leg_ik);

    int s66_full = 0, s66_ckv = 0;
    size_t s66_ik = 0;
    run_sim(true, s66_full, s66_ckv, s66_ik);

    CHECK(leg_full > 0, "legacy policy reproduces real full ik spills under 96 active convs > 1M tokens");
    CHECK(s66_full == 0, "Wave S66-B MUST achieve 0 full ik spills across 96 active conversations");
    CHECK(s66_ik == 96u * 3u, "Wave S66-B MUST keep 100% of all 96 conversations' ik chunks in HBM2");
    CHECK(s66_ckv > 0, "Wave S66-B spills excess c_KV cleanly to pinned RAM to make room for ik");
    std::printf("  sim(96x30K on 540 chunks): legacy full_spills=%d (ik_hbm=%zu/288) -> S66-B full_spills=%d ckv_spills=%d (ik_hbm=%zu/288)\n",
                leg_full, leg_ik, s66_full, s66_ckv, s66_ik);
}

int main() {
    test_evict_tiers_and_active_ckv_fallback();
    test_dynamic_ik_reserve_above_1m_tokens();
    test_s23_promote_priority_and_ordering();
    test_kv_ik_is_spilled_and_feed_windows_gate();
    test_96_active_conversations_simulation();
    if (g_fail == 0) {
        std::printf("ds4_s66_hisparse_ik_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "ds4_s66_hisparse_ik_test: %d FAILED\n", g_fail);
    return 1;
}
