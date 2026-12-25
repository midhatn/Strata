// Pure-CPU unit tests for Wave S21 Track 7 MemOps-free CE + NV6 stage handoff policy & state machine.
#include "ds4_handoff_s21.hpp"

#include <cstdio>
#include <cstdlib>

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

static void test_defaults_and_gates() {
    using namespace strata::ds4::handoff_s21;
    if (std::getenv("DS4_HANDOFF_NV6_GET") == nullptr)
        CHECK(!nv6_get_env_enabled(), "DS4_HANDOFF_NV6_GET must default to 0");
    if (std::getenv("DS4_HANDOFF_PUT_ASYNC") == nullptr)
        CHECK(!put_async_env_enabled(), "DS4_HANDOFF_PUT_ASYNC must default to 0");

    // 1. CE get + NV6 broadcast eligibility truth table
    HandoffCeConfig base{};
    base.stream_memops_active = false;
    base.nv6_get_on = true;
    base.put_async_on = true;
    base.has_dma_st = true;
    base.grp_p2p_ok = true;
    base.has_nv6_flags = true;
    base.grp_nm = 2;
    base.put_stage_bytes = 188u << 20;

    CHECK(use_ce_nv6_get(base), "CE get active when MemOps=0 and nv6_get_on=1");
    CHECK(use_nv6_broadcast_get(base), "NV6 broadcast active for TP=2 p2p_ok + nv6_flags");
    CHECK(effective_consumer_acks(base) == 1, "NV6 consumer group only writes rank-0 hand_ack");
    CHECK(can_use_async_put(base, 161u << 20), "async put active when payload fits borrowed staging");
    CHECK(!can_use_async_put(base, 189u << 20), "async put rejected when payload exceeds staging");
    CHECK(!can_use_async_put(base, 0u), "async put rejected for empty payload");

    // MemOps=1 must suppress all MemOps=0 helpers cleanly
    {
        auto c = base;
        c.stream_memops_active = true;
        CHECK(!use_ce_nv6_get(c), "MemOps=1 disables MemOps=0 CE get");
        CHECK(!use_nv6_broadcast_get(c), "MemOps=1 disables MemOps=0 NV6 get");
        CHECK(effective_consumer_acks(c) == 2, "MemOps=1 keeps full nm ack count here");
        CHECK(!can_use_async_put(c, 161u << 20), "MemOps=1 disables MemOps=0 async put");
    }
    // Non-P2P or nm!=2 consumer falls back to CE-H2D per rank (no NV6 broadcast) with full nm acks
    {
        auto c = base;
        c.grp_p2p_ok = false;
        CHECK(use_ce_nv6_get(c), "CE H2D still active without P2P");
        CHECK(!use_nv6_broadcast_get(c), "NV6 broadcast off without P2P");
        CHECK(effective_consumer_acks(c) == 2, "non-NV6 TP=2 writes both rank acks");
    }
    {
        auto c = base;
        c.grp_nm = 1;
        CHECK(!use_nv6_broadcast_get(c), "nm=1 disables NV6 broadcast");
        CHECK(effective_consumer_acks(c) == 1, "nm=1 acks == 1");
    }
    {
        auto c = base;
        c.has_nv6_flags = false;
        CHECK(!use_nv6_broadcast_get(c), "missing nv6_flag/ack disables NV6 broadcast");
        CHECK(effective_consumer_acks(c) == 2, "missing nv6 flags requires both rank acks");
    }
    {
        auto c = base;
        c.has_dma_st = false;
        CHECK(!can_use_async_put(c, 161u << 20), "missing dma_st disables async put");
    }

    // 2. Borrowed staging VRAM budget math (strictly rank 0 with n_exits > 0, 256-byte aligned)
    const size_t hand_2048 = 2048u * (4u * 5120u * 4u + 32u + 512u * 4u + 2048u * 4u);
    CHECK(put_stage_need_bytes(false, false, true, 2, hand_2048) == 0u, "off -> 0 B");
    CHECK(put_stage_need_bytes(true, true, true, 2, hand_2048) == 0u, "memops=1 -> 0 B");
    CHECK(put_stage_need_bytes(true, false, false, 2, hand_2048) == 0u, "rank 1 -> 0 B");
    CHECK(put_stage_need_bytes(true, false, true, 0, hand_2048) == 0u, "n_exits=0 -> 0 B");
    const size_t aligned = put_stage_need_bytes(true, false, true, 2, hand_2048);
    CHECK(aligned >= hand_2048 && (aligned & 255u) == 0u && aligned - hand_2048 < 256u,
          "rank 0 with exits gets 256B-aligned staging matching chunk_hand_bytes_for(C)");
    std::printf("[S21-1] MemOps=0 CE/NV6 gates & borrowed staging VRAM math PASS\n");
}

static void test_sync_state_machine() {
    using namespace strata::ds4::handoff_s21;

    // 1. Clean 57-chunk 2-pass pipeline simulation (mirrors needle128k): zero WAR/RAW hazards
    {
        HandoffSyncTracker tr;
        for (int k = 0; k < 57; ++k) {
            // Consumer rank 0 pulls chunk k via CE H2D and signals NV6
            const uint32_t sq = tr.consumer_r0_ce_get(/*nv6_broadcast=*/true);
            CHECK(sq == (uint32_t) (k + 1), "monotonic nv6_seq");
            // Consumer rank 1 pulls over NV6 and acks
            CHECK(tr.consumer_r1_nv6_get(sq), "rank 1 must observe nv6_flag >= sq");
            // Rank 0 waits nv6_ack before in-place c.h / c.topk / c.cand writes
            tr.consumer_r0_wait_nv6_ack();
            tr.consumer_r0_write_inplace();
            // Producer rank 0 waits prior ev_put_done, copies D2D, launches async D2H
            const bool waited = (k > 0);
            if (waited) tr.producer_complete_dma_put();
            tr.producer_submit_async_put(waited);
        }
        // Final drain before borrow_end()
        tr.producer_complete_dma_put();
        CHECK(tr.clean(), "57-chunk pipeline must have zero hazards and zero pending work");
        CHECK(tr.async_puts == 57u && tr.ce_gets_r0 == 57u && tr.nv6_gets_r1 == 57u, "exact counters");
    }

    // 2. Negative tests: verify tracker catches missing ev_put_done wait and missing nv6_ack WAR barrier
    {
        HandoffSyncTracker tr;
        tr.producer_submit_async_put(false);
        tr.producer_submit_async_put(false);   // missing ev_put_done wait!
        CHECK(tr.put_stage_overwritten_hazard && !tr.clean(), "must detect put_stage WAR hazard");
    }
    {
        HandoffSyncTracker tr;
        const uint32_t sq = tr.consumer_r0_ce_get(true);
        (void) sq;
        tr.consumer_r0_write_inplace();   // overwrote c.h before rank 1 NV6 read finished!
        CHECK(tr.nv6_war_hazard && !tr.clean(), "must detect NV6 WAR hazard");
    }
    std::printf("[S21-2] HandoffSyncTracker 57-chunk WAR/RAW state machine PASS\n");
}

int main() {
    test_defaults_and_gates();
    test_sync_state_machine();
    std::printf("ALL ds4_s21_handoff_test CHECKS PASSED!\n");
    return 0;
}
