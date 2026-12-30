// Copyright (c) 2026 Strata contributors (MIT License).
// engine/tests/dsv41/ds4_s69_vmm_guard_test.cpp - Pure-CPU unit tests for Wave S69-VMM
// (host pre-launch VMM invariant validator, fatal-error VA-table resolver/formatter,
//  forward_chunks_batch Stop/Yield state transitions, materialize_shared_pfx slave skip,
//  and DS4_VMM_TOPK_CHECK bounds math). Zero GPU required.

#include "ds4_s69_vmm_guard.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                                                \
    do {                                                                                                \
        if (cond) {                                                                                     \
            ++g_pass;                                                                                   \
        } else {                                                                                        \
            ++g_fail;                                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                      \
        }                                                                                               \
    } while (0)

using namespace strata::ds4::s69;

KvBufAuditView make_valid_vmm_view() {
    KvBufAuditView v{};
    v.slot = 0;
    v.src_idx = 0;
    v.dev_idx = 0;
    v.is_ik = false;
    v.has_peer_slave = true;
    v.tp_idx0_skip = false;
    v.is_bound_slot = true;
    v.parked = false;
    v.va = 0x2a02800000ull;
    v.va_bytes = 146ull * 1024ull * 1024ull;
    v.row_bytes = 288u;
    v.gran = 2ull * 1024ull * 1024ull;
    v.ratio = 2;
    v.cap = 524289;
    v.mapped_chunks = 4;  // 8 MiB -> 29,127 rows
    v.owner_qptr = v.va;
    v.slave_qptr = v.va;
    v.bound_sptr = v.va;
    v.bound_slave_sptr = v.va;
    v.has_shared_pfx = true;
    v.shared_pfx_released = false;
    v.shared_pfx_pos = 45371;
    v.shared_pfx_ptr = 0xc600000000ull;
    v.slot_pfx_pos = 45371;
    v.target_pos = 96261;  // sfx_rows = 48130 - 22685 = 25445; 25445*288 = 7,328,160 <= 8 MiB (4 chunks)
    return v;
}

void test_env_and_predicates() {
    CHECK(parse_vmm_env_bool(nullptr, true) == true, "env nullptr default true");
    CHECK(parse_vmm_env_bool(nullptr, false) == false, "env nullptr default false");
    CHECK(parse_vmm_env_bool("", true) == true, "env empty default true");
    CHECK(parse_vmm_env_bool("0", true) == false, "env '0' false");
    CHECK(parse_vmm_env_bool("1", false) == true, "env '1' true");
    CHECK(parse_vmm_env_bool("2", false) == true, "env '2' true");

    CHECK(!should_skip_materialize_dev(false), "owner rank must run materialize_shared_pfx");
    CHECK(should_skip_materialize_dev(true), "slave rank must skip materialize_shared_pfx");
}

void test_batch_stop_yield() {
    // No-op when neither stop nor yield fires.
    {
        BatchHaltState st{};
        apply_batch_stop_yield(st, false, false, 3);
        CHECK(!st.stopping && !st.halting && !st.yielding && !st.halt_flag && st.halt_k == INT_MAX,
              "no-op leaves BatchHaltState untouched");
    }
    // Early yield before chunk 0 completes (halt_seen == -1): must clamp halt_k >= 1 and set halt_flag=true.
    {
        BatchHaltState st{};
        apply_batch_stop_yield(st, false, true, -1);
        CHECK(!st.stopping && st.halting && st.yielding && st.halt_flag && st.halt_k == 1,
              "early yield sets halt_k=1, yielding=true, halt_flag=true");
    }
    // Normal yield after chunk 5 started (halt_seen == 5): halt_k = 6.
    {
        BatchHaltState st{};
        apply_batch_stop_yield(st, false, true, 5);
        CHECK(!st.stopping && st.halting && st.yielding && st.halt_flag && st.halt_k == 6,
              "yield with halt_seen=5 sets halt_k=6");
    }
    // Stop before chunk 0 (halt_seen == -1): halt_k = 0, stopping=true, yielding=false, halt_flag=true.
    {
        BatchHaltState st{};
        apply_batch_stop_yield(st, true, false, -1);
        CHECK(st.stopping && st.halting && !st.yielding && st.halt_flag && st.halt_k == 0,
              "early stop sets halt_k=0, stopping=true, yielding=false, halt_flag=true");
    }
    // Stop arriving after an earlier yield: upgrades to stopping, clears yielding, keeps halt_flag=true and original halt_k.
    {
        BatchHaltState st{};
        apply_batch_stop_yield(st, false, true, 2);
        CHECK(st.yielding && !st.stopping && st.halt_k == 3 && st.halt_flag, "initial yield state");
        apply_batch_stop_yield(st, true, false, 4);
        CHECK(st.stopping && !st.yielding && st.halting && st.halt_flag && st.halt_k == 3,
              "late stop overrides yielding while preserving halt_k and halt_flag");
    }
    // Simultaneous stop + yield: stop wins.
    {
        BatchHaltState st{};
        apply_batch_stop_yield(st, true, true, -1);
        CHECK(st.stopping && !st.yielding && st.halt_flag && st.halt_k == 0,
              "simultaneous stop+yield prioritizes stop");
    }
}

void test_validate_slot_kv_buf_valid_modes() {
    // 1. va == 0 is skipped (unused src/dev entry).
    {
        KvBufAuditView v{};
        v.va = 0;
        v.target_pos = 100000;
        const auto r = validate_slot_kv_buf(v);
        CHECK(r.ok(), "va==0 skips validation cleanly");
    }
    // 2. Valid VMM chunk-backed buffer with odd SharedKvPrefix (45371 tok, R=2).
    // split_kv_sfx_rows(96261, 45371, 2, cap) = ((96261+1)/2 + 1) - (45371/2) = 48132 - 22685 = 25447.
    {
        const KvBufAuditView v = make_valid_vmm_view();
        const auto r = validate_slot_kv_buf(v);
        CHECK(r.ok() && r.sfx_rows == 25447 && r.need_bytes == 25447u * 288u && r.avail_bytes == 4u * (2u << 20),
              "valid VMM buffer with odd shared prefix passes");
    }
    // 3. Shared-prefix slot at target_pos == slot_pfx_pos still needs >=1 sentinel suffix row (kv_ensure contract).
    {
        KvBufAuditView v = make_valid_vmm_view();
        v.mapped_chunks = 1;
        v.target_pos = 45371;  // split_kv_sfx_rows(45371, 45371, 2, cap) = 22687 - 22685 = 2
        const auto r = validate_slot_kv_buf(v);
        CHECK(r.ok() && r.sfx_rows == 2 && r.need_bytes == 2u * 288u,
              "shared-prefix slot at pfx boundary with 1 mapped chunk passes");
        v.mapped_chunks = 0;
        const auto r0 = validate_slot_kv_buf(v);
        CHECK(!r0.ok() && r0.code == KvBufFailCode::kVmmUnmapped,
              "shared-prefix slot with 0 mapped chunks fails kVmmUnmapped (matches kv_ensure)");
    }
    // 4. Valid Pair-0 ik under DS4_TP_IDX0=1 (slave_qptr == 0 allowed when tp_idx0_skip==true).
    {
        KvBufAuditView v = make_valid_vmm_view();
        v.is_ik = true;
        v.row_bytes = 80;
        v.tp_idx0_skip = true;
        v.slave_qptr = 0;
        v.bound_slave_sptr = 0;
        const auto r = validate_slot_kv_buf(v);
        CHECK(r.ok(), "Pair-0 ik with tp_idx0_skip=true allows null slave pointer");
    }
    // 5. Valid sub-arena mode.
    {
        KvBufAuditView v = make_valid_vmm_view();
        v.mapped_chunks = 0;
        v.sub_page = 3;
        v.sub_ptr = 0xc700080000ull;
        v.sub_rows = 1820;  // 512 KiB / 288
        v.owner_qptr = v.sub_ptr;
        v.slave_qptr = v.sub_ptr;
        v.bound_sptr = v.sub_ptr;
        v.bound_slave_sptr = v.sub_ptr;
        v.target_pos = 45371 + 2233;  // split_kv_sfx_rows(47604, 45371, 2, cap) = 23803 - 22685 = 1118 <= 1820
        const auto r = validate_slot_kv_buf(v);
        CHECK(r.ok() && r.sfx_rows == 1118, "valid sub-arena buffer passes");
    }
    // 6. Valid static slab mode.
    {
        KvBufAuditView v = make_valid_vmm_view();
        v.mapped_chunks = 0;
        v.in_slab = true;
        v.slab_ptr = 0x10000000ull;
        v.slab_rows = 2048;
        v.owner_qptr = v.slab_ptr;
        v.slave_qptr = v.slab_ptr;
        v.bound_sptr = v.slab_ptr;
        v.bound_slave_sptr = v.slab_ptr;
        v.slot_pfx_pos = 0;
        v.has_shared_pfx = false;
        v.target_pos = 4094;  // split_kv_sfx_rows(4094, 0, 2, cap) = (4095/2) + 1 = 2048 <= 2048
        const auto r = validate_slot_kv_buf(v);
        CHECK(r.ok() && r.sfx_rows == 2048, "valid slab buffer passes");
    }
    // 7. Valid host-spill mode (HiSparse c_KV or full spill).
    {
        KvBufAuditView v = make_valid_vmm_view();
        v.mapped_chunks = 0;
        v.host_spill = 0x7f0010000000ull;
        v.host_bytes = 8ull * 1024ull * 1024ull;
        v.owner_qptr = v.host_spill;
        v.slave_qptr = v.host_spill;
        v.bound_sptr = v.host_spill;
        v.bound_slave_sptr = v.host_spill;
        const auto r = validate_slot_kv_buf(v);
        CHECK(r.ok(), "valid host-spill buffer passes");
    }
    // 8. Parked mode skips bound_sptr check (forward_chunks_batch / pipe_submit).
    {
        KvBufAuditView v = make_valid_vmm_view();
        v.parked = true;
        v.bound_sptr = 0xdeadbeefull;
        v.bound_slave_sptr = 0xdeadbeefull;
        const auto r = validate_slot_kv_buf(v);
        CHECK(r.ok(), "parked=true skips bound srcs mirror check");
    }
}

void test_validate_slot_kv_buf_failure_modes() {
    auto expect_fail = [](const KvBufAuditView& v, KvBufFailCode want, const char* label) {
        const auto r = validate_slot_kv_buf(v);
        CHECK(!r.ok() && r.code == want, label);
        const std::string msg = format_kv_buf_audit_error(v, r);
        CHECK(msg.find(kv_buf_fail_name(want)) != std::string::npos, "error string contains fail code name");
    };

    { auto v = make_valid_vmm_view(); v.slave_qptr = 0x1234ull; expect_fail(v, KvBufFailCode::kSlavePtrMismatch, "slave mismatch"); }
    { auto v = make_valid_vmm_view(); v.bound_sptr = 0x1234ull; expect_fail(v, KvBufFailCode::kBoundSrcMismatch, "bound src mismatch"); }
    { auto v = make_valid_vmm_view(); v.bound_slave_sptr = 0x1234ull; expect_fail(v, KvBufFailCode::kBoundSlaveSrcMismatch, "bound slave src mismatch"); }
    { auto v = make_valid_vmm_view(); v.has_shared_pfx = false; expect_fail(v, KvBufFailCode::kSharedPfxMissing, "missing shared_pfx"); }
    { auto v = make_valid_vmm_view(); v.shared_pfx_released = true; expect_fail(v, KvBufFailCode::kSharedPfxReleased, "released shared_pfx"); }
    { auto v = make_valid_vmm_view(); v.shared_pfx_pos = 45370; expect_fail(v, KvBufFailCode::kSharedPfxShort, "short shared_pfx"); }
    { auto v = make_valid_vmm_view(); v.shared_pfx_ptr = 0; expect_fail(v, KvBufFailCode::kSharedPfxNullPtr, "null shared_pfx ptr"); }

    {
        auto v = make_valid_vmm_view();
        v.host_spill = 0x7f0010000000ull;
        v.host_bytes = 8ull << 20;
        expect_fail(v, KvBufFailCode::kSpillPtrMismatch, "spill ptr mismatch");
    }
    {
        auto v = make_valid_vmm_view();
        v.host_spill = 0x7f0010000000ull;
        v.host_bytes = 1ull << 20;  // too small for 25445 * 288
        v.owner_qptr = v.slave_qptr = v.bound_sptr = v.bound_slave_sptr = v.host_spill;
        expect_fail(v, KvBufFailCode::kSpillShort, "spill too short");
    }
    {
        auto v = make_valid_vmm_view();
        v.in_slab = true;
        v.slab_ptr = 0x10000000ull;
        v.slab_rows = 30000;
        expect_fail(v, KvBufFailCode::kSlabPtrMismatch, "slab ptr mismatch");
    }
    {
        auto v = make_valid_vmm_view();
        v.in_slab = true;
        v.slab_ptr = 0x10000000ull;
        v.slab_rows = 1000;
        v.owner_qptr = v.slave_qptr = v.bound_sptr = v.bound_slave_sptr = v.slab_ptr;
        expect_fail(v, KvBufFailCode::kSlabShort, "slab too short");
    }
    {
        auto v = make_valid_vmm_view();
        v.sub_page = 1;
        v.sub_ptr = 0xc700000000ull;
        v.sub_rows = 30000;
        expect_fail(v, KvBufFailCode::kSubPtrMismatch, "sub ptr mismatch");
    }
    {
        auto v = make_valid_vmm_view();
        v.sub_page = 1;
        v.sub_ptr = 0xc700000000ull;
        v.sub_rows = 1820;
        v.owner_qptr = v.slave_qptr = v.bound_sptr = v.bound_slave_sptr = v.sub_ptr;
        expect_fail(v, KvBufFailCode::kSubShort, "sub too short");
    }
    {
        auto v = make_valid_vmm_view();
        v.owner_qptr = v.slave_qptr = v.bound_sptr = v.bound_slave_sptr = 0xc700000000ull;
        expect_fail(v, KvBufFailCode::kVmmPtrMismatch, "vmm ptr mismatch (stale sub_ptr)");
    }
    {
        auto v = make_valid_vmm_view();
        v.gran = 0;
        expect_fail(v, KvBufFailCode::kVmmInvalidGran, "vmm gran==0");
    }
    {
        auto v = make_valid_vmm_view();
        v.mapped_chunks = 0;
        expect_fail(v, KvBufFailCode::kVmmUnmapped, "vmm 0 mapped chunks for nonzero suffix");
    }
    {
        auto v = make_valid_vmm_view();
        v.mapped_chunks = 3;  // 6 MiB < 7.32 MiB needed
        expect_fail(v, KvBufFailCode::kVmmShortChunks, "vmm short chunks");
    }
    {
        auto v = make_valid_vmm_view();
        v.mapped_chunks = 100;  // 200 MiB > 146 MiB va_bytes
        expect_fail(v, KvBufFailCode::kVmmOverflowVa, "vmm overflow va_bytes");
    }
}

void test_fault_va_resolver_and_formatter() {
    std::vector<VmmRegionEntry> table;

    VmmRegionEntry arena{};
    arena.kind = VmmRegionKind::kDenseArena;
    arena.dev_idx = 0;
    arena.va_start = 0x0a02000000ull;
    arena.va_bytes = 16ull << 30;
    arena.mapped_chunks = 400;
    arena.gran = 2ull << 20;
    table.push_back(arena);

    VmmRegionEntry kv0{};
    kv0.kind = VmmRegionKind::kKvBuf;
    kv0.slot = 0;
    kv0.src_idx = 0;
    kv0.dev_idx = 0;
    kv0.is_ik = false;
    kv0.va_start = 0x2a02800000ull;
    kv0.va_bytes = 146ull << 20;
    kv0.mapped_chunks = 4;  // chunks 0..3 mapped
    kv0.gran = 2ull << 20;
    kv0.row_bytes = 288;
    kv0.ratio = 2;
    kv0.pfx_va = 0xc600000000ull;
    kv0.pfx_chunks = 10;
    kv0.pfx_pos = 45371;
    kv0.pos = 96261;
    table.push_back(kv0);

    VmmRegionEntry sp{};
    sp.kind = VmmRegionKind::kSharedPfx;
    sp.dev_idx = 0;
    sp.va_start = 0xc600000000ull;
    sp.va_bytes = 20ull << 20;
    sp.mapped_chunks = 10;
    sp.gran = 2ull << 20;
    sp.pfx_pos = 45371;
    table.push_back(sp);

    // Exact Wave S66 fault VA: 0x2a_0383a000 -> slot 0, src 0, dev 0, ckv, chunk #8 (UNMAPPED), row 59079 + 32B!
    const auto r1 = resolve_fault_va(table, 0x2a0383a000ull);
    CHECK(r1.found && r1.kind == VmmRegionKind::kKvBuf && r1.slot == 0 && r1.src_idx == 0 && r1.dev_idx == 0 &&
              !r1.is_ik && r1.chunk_idx == 8 && r1.chunk_off == 0x3a000u && !r1.in_mapped_range &&
              r1.row_idx == 59079 && r1.row_off == 32u,
          "resolve_fault_va decodes 0x2a_0383a000 to slot=0 src=0 dev=0 chunk=8 unmapped row=59079+32");

    // In-range mapped VA inside chunk #2 (2 * 2 MiB = 4 MiB offset).
    const auto r2 = resolve_fault_va(table, 0x2a02800000ull + 2ull * (2ull << 20) + 288u * 10u);
    CHECK(r2.found && r2.chunk_idx == 2 && r2.in_mapped_range, "mapped chunk reports in_mapped_range=true");

    // Shared prefix VA resolution.
    const auto r3 = resolve_fault_va(table, 0xc600400000ull);
    CHECK(r3.found && r3.kind == VmmRegionKind::kSharedPfx && r3.chunk_idx == 2 && r3.in_mapped_range,
          "resolve_fault_va resolves SharedKvPrefix VA");

    // Unmatched VA returns found=false.
    const auto r4 = resolve_fault_va(table, 0xff00000000ull);
    CHECK(!r4.found, "unmatched VA returns found=false");

    const std::string line_kv = format_vmm_region_line(kv0);
    const std::string line_sp = format_vmm_region_line(sp);
    const std::string line_ar = format_vmm_region_line(arena);
    CHECK(line_kv.find("kind=kv_buf") != std::string::npos && line_kv.find("chunks=4") != std::string::npos,
          "format_vmm_region_line formats kv_buf");
    CHECK(line_sp.find("kind=shared_pfx") != std::string::npos, "format_vmm_region_line formats shared_pfx");
    CHECK(line_ar.find("kind=dense_arena") != std::string::npos && line_ar.find("used=") == std::string::npos,
          "format_vmm_region_line formats dense_arena without used when used_bytes=0");

    VmmRegionEntry arena_used = arena;
    arena_used.used_bytes = 1249000000u;
    const std::string line_ar_u = format_vmm_region_line(arena_used);
    CHECK(line_ar_u.find("kind=dense_arena") != std::string::npos && line_ar_u.find("used=1249000000B") != std::string::npos,
          "format_vmm_region_line includes used_bytes when > 0");

    DenseScratchDumpView dsv{};
    dsv.dev_idx = 7;
    dsv.mext_va = 0x264b000000ull;
    dsv.mext_bytes = 8388608u;
    dsv.mscr_va = 0x264b800000ull;
    dsv.mscr_bytes = 16777216u;
    dsv.mscr_max_t = 32;
    dsv.mscr_cap = 512;
    dsv.v8_done_va = 0x2603000000ull;
    dsv.spill_valid = true;
    dsv.spill_tp_shared = true;
    dsv.spill_ckv_va = 0x224c200000ull;
    dsv.spill_sel_va = 0x224c7f0000ull;
    dsv.spill_ckv_off = 10485760u;
    dsv.spill_sel_off = 16711680u;
    dsv.spill_kcap = 512;
    dsv.spill_mask = 0x5ull;
    dsv.spill_hits = 42u;
    dsv.spill_misses = 3u;
    const std::string line_dsv = format_dense_scratch_line(dsv);
    CHECK(line_dsv.find("kind=dense_scratch dev=7") != std::string::npos &&
          line_dsv.find("mscr=0x264b800000..0x264c800000(16777216B,max_t=32,cap=512)") != std::string::npos &&
          line_dsv.find("spill_cache(valid=1,tp=1") != std::string::npos &&
          line_dsv.find("h=42,m=3)") != std::string::npos,
          "format_dense_scratch_line formats mext/mscr/v8_done/spill_cache");

    SpipeHeadDumpView shv{};
    shv.member_idx = 1;
    shv.dev_idx = 7;
    shv.draft_ao_va = 0x7f1000000000ull;
    shv.draft_x_va = 0ull;
    shv.draft_logits_va = 0x7f1001000000ull;
    shv.draft_ld = 64640;
    const std::string line_shv = format_spipe_head_line(shv);
    CHECK(line_shv.find("kind=spipe_head m=1 dev=7") != std::string::npos &&
          line_shv.find("logits=0x7f1001000000 ld=64640") != std::string::npos,
          "format_spipe_head_line formats spipe_hd member");
}

void test_topk_bounds_math() {
    CHECK(max_valid_kv_rows_for_chunk(78579, 2048, 2, 524289) == (78579 + 2048) / 2,
          "max_valid_kv_rows R=2");
    CHECK(max_valid_kv_rows_for_chunk(78579, 2048, 1, 1048577) == 78579 + 2048,
          "max_valid_kv_rows R=1");
    CHECK(max_valid_kv_rows_for_chunk(1048570, 2048, 1, 1048577) == 1048577,
          "max_valid_kv_rows clamps to cap");
    CHECK(max_valid_kv_rows_for_chunk(-1, 64, 1, 1024) == 0, "negative p0 returns 0");

    // VMM mapped upper bound with odd shared prefix (22685) + 4 chunks * 2 MiB / 288 = 22685 + 29127 = 51812.
    const int ub_vmm = mapped_kv_rows_upper_bound(
        22685, false, 0, -1, 0, false, 0, 4, 2ull << 20, 288, 524289);
    CHECK(ub_vmm == 22685 + (int) ((4ull * (2ull << 20)) / 288u), "VMM mapped upper bound exact");

    // Sub-arena upper bound.
    const int ub_sub = mapped_kv_rows_upper_bound(
        22685, false, 0, 2, 1820, false, 0, 0, 2ull << 20, 288, 524289);
    CHECK(ub_sub == 22685 + 1820, "sub-arena upper bound exact");

    // Spilled host upper bound.
    const int ub_sp = mapped_kv_rows_upper_bound(
        0, false, 0, -1, 0, true, 4ull << 20, 0, 2ull << 20, 288, 524289);
    CHECK(ub_sp == (int) ((4ull << 20) / 288u), "host spill upper bound exact");

    // Slab upper bound.
    const int ub_sl = mapped_kv_rows_upper_bound(
        0, true, 2048, -1, 0, false, 0, 0, 2ull << 20, 288, 524289);
    CHECK(ub_sl == 2048, "slab upper bound exact");
}

void test_graph_destroy_and_reclaim_policy() {
    CHECK(!should_allow_trunk_graph_reclaim(false, 0, false), "non-OOM never reclaims trunk graphs");
    CHECK(!should_allow_trunk_graph_reclaim(false, 2, true), "non-OOM on draft stream never reclaims");
    CHECK(should_allow_trunk_graph_reclaim(true, 0, false), "OOM on trunk stream with pipe_live_n=0 allows reclaim");
    CHECK(should_allow_trunk_graph_reclaim(true, 2, false), "OOM on trunk stream allows reclaim");
    CHECK(should_allow_trunk_graph_reclaim(true, 0, true), "OOM on draft stream with pipe_live_n=0 allows reclaim");
    CHECK(!should_allow_trunk_graph_reclaim(true, 1, true), "OOM on draft stream with pipe_live_n>0 blocks trunk reclaim");
    CHECK(!should_allow_trunk_graph_reclaim(true, 4, true), "OOM on draft stream with pipe_live_n=4 blocks trunk reclaim");

    int s1 = 1, s2 = 2, s3 = 3;
    std::vector<const void*> synced;
    auto rec = [&](const void* p) { synced.push_back(p); };

    synced.clear();
    CHECK(sync_streams_for_graph_destroy<const void*>(nullptr, nullptr, nullptr, rec) == 0 && synced.empty(),
          "sync_streams_for_graph_destroy skips all null streams");

    synced.clear();
    CHECK(sync_streams_for_graph_destroy<const void*>(&s1, &s2, &s3, rec) == 3 &&
          synced.size() == 3u && synced[0] == &s1 && synced[1] == &s2 && synced[2] == &s3,
          "sync_streams_for_graph_destroy syncs st, sh_st, and st_draft in order");

    synced.clear();
    CHECK(sync_streams_for_graph_destroy<const void*>(&s1, nullptr, &s3, rec) == 2 &&
          synced.size() == 2u && synced[0] == &s1 && synced[1] == &s3,
          "sync_streams_for_graph_destroy syncs st_draft when sh_st is null");

    synced.clear();
    CHECK(sync_streams_for_graph_destroy<const void*>(&s1, &s1, &s1, rec) == 1 &&
          synced.size() == 1u && synced[0] == &s1,
          "sync_streams_for_graph_destroy deduplicates aliased stream handles");

    synced.clear();
    CHECK(sync_streams_for_graph_destroy<const void*>(&s1, &s2, &s2, rec) == 2 &&
          synced.size() == 2u && synced[0] == &s1 && synced[1] == &s2,
          "sync_streams_for_graph_destroy deduplicates st_draft == sh_st");

    int s4 = 4;
    synced.clear();
    CHECK(sync_streams_for_kv_spill_mutation<const void*>(&s1, &s2, &s3, &s4, rec) == 4 &&
          synced.size() == 4u && synced[0] == &s1 && synced[1] == &s2 && synced[2] == &s3 && synced[3] == &s4,
          "sync_streams_for_kv_spill_mutation syncs all 4 distinct streams");

    synced.clear();
    CHECK(sync_streams_for_kv_spill_mutation<const void*>(&s1, &s1, &s2, &s2, rec) == 2 &&
          synced.size() == 2u && synced[0] == &s1 && synced[1] == &s2,
          "sync_streams_for_kv_spill_mutation deduplicates aliased streams");

    synced.clear();
    CHECK(sync_streams_for_kv_spill_mutation<const void*>(&s1, nullptr, &s3, nullptr, rec) == 2 &&
          synced.size() == 2u && synced[0] == &s1 && synced[1] == &s3,
          "sync_streams_for_kv_spill_mutation skips null streams");

    synced.clear();
    CHECK(sync_streams_for_kv_spill_mutation<const void*>(nullptr, nullptr, nullptr, nullptr, rec) == 0 &&
          synced.empty(),
          "sync_streams_for_kv_spill_mutation handles all-null streams");
}

}  // namespace

int main() {
    test_env_and_predicates();
    test_batch_stop_yield();
    test_validate_slot_kv_buf_valid_modes();
    test_validate_slot_kv_buf_failure_modes();
    test_fault_va_resolver_and_formatter();
    test_topk_bounds_math();
    test_graph_destroy_and_reclaim_policy();

    std::printf("ds4_s69_vmm_guard_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
