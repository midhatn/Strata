#include "ds4_s68_prefill.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            std::abort();                                                                             \
        }                                                                                             \
    } while (0)

using namespace strata::ds4::s68;

static void test_s68_a1_ckv_stage_budget_and_writeback() {
    // 1. Row math (R=2 odd/even boundary, R=1, shared prefix)
    CHECK(ckv_suffix_rows_at(0, 2, 0) == 0);
    CHECK(ckv_suffix_rows_at(100, 2, 0) == 50);
    CHECK(ckv_suffix_rows_at(101, 2, 0) == 50);
    CHECK(ckv_suffix_rows_at(102, 2, 0) == 51);
    CHECK(ckv_suffix_rows_at(47000, 2, 9391) == 14109);
    CHECK(ckv_suffix_rows_at(47000, 1, 18783) == 28217);
    CHECK(ckv_suffix_rows_at(10000, 1, 18783) == 0);

    // 2. Writeback range: normal, early yield, odd R=2 boundary, cancel (took=0), clamp
    {
        // Odd old_pos=101, R=2: row 50 was partial before feed; 1 new token finishes row 50 -> writes 1 row at off=50*288
        auto wb = ckv_writeback_range(101, 1, 2, 0, 100, 288, 100 * 288);
        CHECK(wb.first == 50u * 288u);
        CHECK(wb.second == 1u * 288u);

        // Normal 47K ctx + 3000 new tok with 18783 shared prefix, R=1
        auto wb1 = ckv_writeback_range(47000, 3000, 1, 18783, 31219, 288, 40000u * 288u);
        CHECK(wb1.first == 28217u * 288u);
        CHECK(wb1.second == 3000u * 288u);

        // Early yield: only 1024 of 3000 tokens took
        auto wby = ckv_writeback_range(47000, 1024, 1, 18783, 31219, 288, 40000u * 288u);
        CHECK(wby.first == 28217u * 288u);
        CHECK(wby.second == 1024u * 288u);

        // Cancel: took == 0 -> 0 bytes written back
        auto wbc = ckv_writeback_range(47000, 0, 1, 18783, 31219, 288, 40000u * 288u);
        CHECK(wbc.first == 0u && wbc.second == 0u);

        // Clamped by host_bytes
        auto wb_cl = ckv_writeback_range(47000, 3000, 1, 18783, 31219, 288, 29000u * 288u);
        CHECK(wb_cl.first == 28217u * 288u);
        CHECK(wb_cl.second == (29000u - 28217u) * 288u);
    }

    // 3. Realistic WS2 8-GPU d.tail budget (4 owner GPUs: 0, 2, 4, 6; min d.tail 1.01 GB, borrow ~760 MiB)
    const size_t MiB = 1024u * 1024u;
    std::vector<size_t> base_need = {760 * MiB, 760 * MiB, 760 * MiB, 760 * MiB,
                                     760 * MiB, 760 * MiB, 760 * MiB, 760 * MiB};
    std::vector<size_t> tail_bytes = {1450 * MiB, 1160 * MiB, 1010 * MiB, 1030 * MiB,
                                      1080 * MiB, 1100 * MiB, 1030 * MiB, 1030 * MiB};
    std::vector<size_t> tail_bak = tail_bytes;

    auto make_47k_slot = [](int seq, int n_tok) {
        std::vector<CkvStageBufReq> v;
        // 4 owner GPUs (0,2,4,6), typical YOCO sources per owner:
        // CUDA0: src0(R=2), src3(R=1)
        // CUDA2: src0(R=2), src1(R=2), src3(R=1)
        // CUDA4: src1(R=2), src2(R=2), src3(R=1)
        // CUDA6: src2(R=2), src3(R=1)
        const std::pair<int, int> dev_srcs[] = {
            {0, 0}, {0, 3}, {2, 0}, {2, 1}, {2, 3}, {4, 1}, {4, 2}, {4, 3}, {6, 2}, {6, 3}
        };
        for (auto [di, sj] : dev_srcs) {
            const int R = (sj == 3) ? 1 : 2;
            const int64_t pfx_r = 18783 / R;
            CkvStageBufReq r;
            r.seq = seq;
            r.src_idx = sj;
            r.dev_idx = di;
            r.ratio = R;
            r.pfx_rows = pfx_r;
            r.old_pos = 47000;
            r.n_tok = n_tok;
            r.cap_rows = 1048576 / R;
            r.row_bytes = 288;
            r.host_bytes = (size_t) ((47000 + n_tok + 128) / R - pfx_r) * 288u;
            v.push_back(r);
        }
        return v;
    };

    // Single spilled 47K slot: fits with massive headroom (~17.9 MiB on CUDA2/4, ~13.4 MiB on CUDA0/6)
    {
        auto reqs = make_47k_slot(42, 3000);
        auto pl = plan_ckv_stage_in(8, base_need, tail_bytes, tail_bak, 256 * MiB, reqs);
        CHECK(pl.staged_seqs.size() == 1 && pl.staged_seqs[0] == 42);
        CHECK(pl.skipped_seqs.empty());
        CHECK(pl.bufs.size() == reqs.size());
        CHECK(pl.extra_borrow_bytes[1] == 0u && pl.extra_borrow_bytes[3] == 0u);
        CHECK(pl.extra_borrow_bytes[2] > 15 * MiB && pl.extra_borrow_bytes[2] < 22 * MiB);
        for (const auto& b : pl.bufs) {
            CHECK((b.stage_off & 255u) == 0u);
            CHECK((b.stage_bytes & 255u) == 0u);
            CHECK(b.stage_off + b.stage_bytes <= pl.extra_borrow_bytes[(size_t) b.dev_idx]);
        }
    }

    // M=8 coalesced spilled 47K slots: all 8 fit inside WS2's ~250 MiB CUDA2 slack (~143 MiB < 250 MiB)
    {
        std::vector<CkvStageBufReq> reqs;
        for (int s = 0; s < 8; ++s) {
            auto v = make_47k_slot(10 + s, 2600);
            reqs.insert(reqs.end(), v.begin(), v.end());
        }
        auto pl = plan_ckv_stage_in(8, base_need, tail_bytes, tail_bak, 256 * MiB, reqs);
        CHECK(pl.staged_seqs.size() == 8);
        CHECK(pl.skipped_seqs.empty());
        CHECK(pl.extra_borrow_bytes[2] < 160 * MiB);
        CHECK(base_need[2] + pl.extra_borrow_bytes[2] + 512u <= tail_bytes[2]);
    }

    // Tight cap (50 MiB/GPU): admits atomic subset (2 slots), skips remaining 6 cleanly without half-staging!
    {
        std::vector<CkvStageBufReq> reqs;
        for (int s = 0; s < 8; ++s) {
            auto v = make_47k_slot(20 + s, 2600);
            reqs.insert(reqs.end(), v.begin(), v.end());
        }
        auto pl = plan_ckv_stage_in(8, base_need, tail_bytes, tail_bak, 50 * MiB, reqs);
        CHECK(pl.staged_seqs.size() == 2);
        CHECK(pl.skipped_seqs.size() == 6);
        CHECK(pl.bufs.size() == 2u * 10u);
        CHECK(pl.extra_borrow_bytes[2] <= 50 * MiB);
    }

    // Tight tail_bak_cap overrides larger tail_bytes (fallback safely)
    {
        auto reqs = make_47k_slot(7, 3000);
        auto small_bak = base_need; // 0 backup slack above base_need
        auto pl = plan_ckv_stage_in(8, base_need, tail_bytes, small_bak, 256 * MiB, reqs);
        CHECK(pl.staged_seqs.empty());
        CHECK(pl.skipped_seqs.size() == 1 && pl.skipped_seqs[0] == 7);
    }

    // Insufficient host_bytes rejects sequence safely
    {
        auto reqs = make_47k_slot(9, 3000);
        reqs[0].host_bytes = 288; // way too small
        auto pl = plan_ckv_stage_in(8, base_need, tail_bytes, tail_bak, 256 * MiB, reqs);
        CHECK(pl.staged_seqs.empty());
        CHECK(pl.skipped_seqs.size() == 1 && pl.skipped_seqs[0] == 9);
    }

    std::printf("[PASS] S68-A1 c_KV stage-in budget, atomic admission, fallback, and yield-safe writeback\n");
}

static void test_s68_a2a_2pass_wavefront_deadlock_freedom() {
    CHECK(chunk_hand_slots_for(2, 4, true) == 4);
    CHECK(chunk_hand_slots_for(2, 3, true) == 3);
    CHECK(chunk_hand_slots_for(2, 2, true) == 2);
    CHECK(chunk_hand_slots_for(1, 4, true) == 2);
    CHECK(chunk_hand_slots_for(2, 4, false) == 2);
    CHECK(chunk_hand_slots_for(2, 5, true) == 2);

    CHECK(should_use_2pass_wavefront(true, 2, 4, 3, 4, false, false, false));
    CHECK(!should_use_2pass_wavefront(false, 2, 4, 3, 4, false, false, false));
    CHECK(!should_use_2pass_wavefront(true, 1, 4, 3, 4, false, false, false));
    CHECK(!should_use_2pass_wavefront(true, 2, 4, 1, 4, false, false, false));
    CHECK(!should_use_2pass_wavefront(true, 2, 4, 3, 2, false, false, false)); // hand_slots < W!
    CHECK(!should_use_2pass_wavefront(true, 2, 4, 3, 4, true, false, false));  // layer_major
    CHECK(!should_use_2pass_wavefront(true, 2, 4, 3, 4, false, true, false));  // logits_all
    CHECK(!should_use_2pass_wavefront(true, 2, 4, 3, 4, false, false, true));        // dump
    CHECK(!should_use_2pass_wavefront(true, 2, 4, 3, 4, false, false, false, true)); // pass-1 Engram

    // Verify exact schedule for nk=3, W=4 (fill 0,1,2 P0 then 0,1,2 P1)
    {
        auto st = build_2pass_wavefront_steps(3, 4);
        CHECK(st.size() == 6);
        CHECK(st[0].k == 0 && st[0].pass == 0);
        CHECK(st[1].k == 1 && st[1].pass == 0);
        CHECK(st[2].k == 2 && st[2].pass == 0);
        CHECK(st[3].k == 0 && st[3].pass == 1);
        CHECK(st[4].k == 1 && st[4].pass == 1);
        CHECK(st[5].k == 2 && st[5].pass == 1);
    }

    // Verify steady state for nk=6, W=4: fill(0,1,2,3 P0), (0 P1, 4 P0), (1 P1, 5 P0), (2 P1), (3 P1), (4 P1), (5 P1)
    {
        auto st = build_2pass_wavefront_steps(6, 4);
        CHECK(st.size() == 12);
        CHECK(st[4].k == 0 && st[4].pass == 1);
        CHECK(st[5].k == 4 && st[5].pass == 0);
        CHECK(st[6].k == 1 && st[6].pass == 1);
        CHECK(st[7].k == 5 && st[7].pass == 0);
        CHECK(st[8].k == 2 && st[8].pass == 1);
        CHECK(st[11].k == 5 && st[11].pass == 1);
    }

    // Legacy depth=0 produces chunk-major pass=-1
    {
        auto st = build_2pass_wavefront_steps(4, 0);
        CHECK(st.size() == 4);
        for (int k = 0; k < 4; ++k) CHECK(st[(size_t) k].k == k && st[(size_t) k].pass == -1);
    }

    // Exhaustive formal deadlock & FIFO ordering verification across W={2,3,4}, nk=1..32, and all YOCO skip patterns!
    const int nks[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32};
    for (int W : {2, 3, 4}) {
        for (int nk : nks) {
            // Pattern A: all chunks run Pass 1 (delta prefills / coalesced 2K-4K bursts)
            CHECK(verify_2pass_wavefront_protocol(W, nk, W, std::vector<bool>((size_t) nk, true)));
            // Pattern B: all chunks skip Pass 1 (YOCO pre-cut piece)
            CHECK(verify_2pass_wavefront_protocol(W, nk, W, std::vector<bool>((size_t) nk, false)));
            // Pattern C: YOCO prefix skip + tail Pass 1 (14K prompt)
            std::vector<bool> p_tail((size_t) nk, false);
            for (int k = std::max(0, nk - 3); k < nk; ++k) p_tail[(size_t) k] = true;
            CHECK(verify_2pass_wavefront_protocol(W, nk, W, p_tail));
            // Pattern D: mixed multi-request batch (alternating YOCO-skip and full-pass chunks)
            std::vector<bool> p_alt((size_t) nk, false);
            for (int k = 0; k < nk; ++k) p_alt[(size_t) k] = ((k % 3) != 0);
            CHECK(verify_2pass_wavefront_protocol(W, nk, W, p_alt));
            // Pattern E: deterministic pseudo-random skip mask
            std::vector<bool> p_rng((size_t) nk, false);
            uint32_t x = (uint32_t) (W * 977 + nk * 131);
            for (int k = 0; k < nk; ++k) {
                x = x * 1664525u + 1013904223u;
                p_rng[(size_t) k] = ((x >> 16) & 1u) != 0u;
            }
            CHECK(verify_2pass_wavefront_protocol(W, nk, W, p_rng));
            // Monotonic yoco_kd check across all skip patterns (incl. mixed short+long batches!)
            CHECK(verify_yoco_kd_monotonic(W, nk, std::vector<bool>((size_t) nk, true)));
            CHECK(verify_yoco_kd_monotonic(W, nk, std::vector<bool>((size_t) nk, false)));
            CHECK(verify_yoco_kd_monotonic(W, nk, p_tail));
            CHECK(verify_yoco_kd_monotonic(W, nk, p_alt));
            CHECK(verify_yoco_kd_monotonic(W, nk, p_rng));
        }
        // Explicit verifier regression case: Item 0 runs P1 (k=0,1), Item 1 skips P1 (k=2,3) then runs P1 (k=4)
        CHECK(verify_yoco_kd_monotonic(W, 5, {true, true, false, false, true}));
        // Negative check: insufficient hand_slots (< W) is rejected
        if (W > 2) {
            CHECK(!verify_2pass_wavefront_protocol(W, 8, 2, std::vector<bool>(8, true)));
        }
    }

    std::printf("[PASS] S68-A2a 2-pass wavefront schedule & exhaustive deadlock-freedom verification\n");
}

static void test_s68_a2b_batch_selection_and_partitioning() {
    // 1. Candidate selection: rejects <2, filters ineligible/short/dup-seq, respects max_items & max_tok
    {
        std::vector<BatchCand> cands = {
            {1, 1500, 16384, true},   // too short (< 2048 flow_min)
            {2, 2600, 16384, true},   // pick #0
            {2, 2700, 16384, true},   // duplicate seq 2 -> skip!
            {3, 3100, 16384, false},  // ineligible (e.g. vision) -> skip!
            {4, 2900, 16384, true},   // pick #1
            {5, 18000, 16384, true},  // exceeds piece_cap -> skip!
            {6, 4000, 16384, true},   // pick #2
            {7, 25000, 32768, true},  // would push sum 9500+25000 > 32768 -> skip!
            {8, 2500, 16384, true},   // pick #3 (sum 12000 <= 32768)
        };
        auto picked = select_batch_prefill_indices(cands, 8, 32768, 2048);
        CHECK(picked.size() == 4);
        CHECK(picked[0] == 1 && picked[1] == 4 && picked[2] == 6 && picked[3] == 8);
    }

    // Fewer than 2 eligible returns empty (falls through to single-prompt path)
    {
        std::vector<BatchCand> cands = {
            {1, 2600, 16384, true},
            {2, 1800, 16384, true},
        };
        CHECK(select_batch_prefill_indices(cands, 8, 32768, 2048).empty());
    }

    // 2. Partitioning M=8 x 2588 tok with chunk=2048, sub2p=1024, W=4
    {
        std::vector<BatchItemSpec> items;
        for (int i = 0; i < 8; ++i) items.push_back({100 + i, 45000 + i * 100, 2588});

        // Full chunk preferred: total_nc_full = 16 >= W=4 -> eff_chunk = 2048 (16 chunks of 1294 vs 24 subchunks!)
        auto pl = plan_batch_prefill_chunks(items, 2048, 1024, 2, 4, true);
        CHECK(pl.eff_chunk == 2048);
        CHECK(pl.max_per == 1294);
        CHECK(pl.chunks.size() == 16);
        for (int bi = 0; bi < 8; ++bi) {
            CHECK(pl.item_nc[(size_t) bi] == 2);
            CHECK(pl.item_per[(size_t) bi] == 1294);
            const auto& c0 = pl.chunks[(size_t) (bi * 2)];
            const auto& c1 = pl.chunks[(size_t) (bi * 2 + 1)];
            CHECK(c0.seq == 100 + bi && c1.seq == 100 + bi);
            CHECK(c0.item_idx == bi && c1.item_idx == bi);
            CHECK(c0.rel_k == 0 && c1.rel_k == 1);
            CHECK(!c0.item_last && c1.item_last);
            CHECK(c0.p0 == items[(size_t) bi].pos0);
            CHECK(c1.p0 == c0.p0 + c0.T);
            CHECK(c0.T + c1.T == 2588);
        }

        // Fallback to sub2p when d.tail tight (prefer_full_chunk=false) -> 24 chunks of 863
        auto pl_sub = plan_batch_prefill_chunks(items, 2048, 1024, 2, 4, false);
        CHECK(pl_sub.eff_chunk == 1024);
        CHECK(pl_sub.chunks.size() == 24);
        CHECK(pl_sub.max_per == 863);

        // Yield fed-count accounting: halt_k = 5 completes items 0 & 1 (2588 each), partial item 2 (1294), 0 for 3..7
        auto fed = compute_batch_fed_counts(8, pl.chunks, 5);
        CHECK(fed[0] == 2588 && fed[1] == 2588 && fed[2] == 1294);
        for (int bi = 3; bi < 8; ++bi) CHECK(fed[(size_t) bi] == 0);
        auto fed0 = compute_batch_fed_counts(8, pl.chunks, 0);
        for (int bi = 0; bi < 8; ++bi) CHECK(fed0[(size_t) bi] == 0);
        auto fed_all = compute_batch_fed_counts(8, pl.chunks, 999);
        for (int bi = 0; bi < 8; ++bi) CHECK(fed_all[(size_t) bi] == 2588);
    }

    // 3. Small M=2 batch (2048 + 2048): only 2 chunks at 2048 < W=4 -> auto-uses sub2p=1024 (4 chunks) to saturate 4 groups
    {
        std::vector<BatchItemSpec> items = {{1, 20000, 2048}, {2, 22000, 2048}};
        auto pl = plan_batch_prefill_chunks(items, 2048, 1024, 2, 4, true);
        CHECK(pl.eff_chunk == 1024);
        CHECK(pl.chunks.size() == 4);
    }
    // M=2 batch (2050 + 2050): already 4 chunks (1025 each) at 2048 >= W=4 -> keeps eff_chunk=2048
    {
        std::vector<BatchItemSpec> items = {{1, 20000, 2050}, {2, 22000, 2050}};
        auto pl = plan_batch_prefill_chunks(items, 2048, 1024, 2, 4, true);
        CHECK(pl.eff_chunk == 2048);
        CHECK(pl.chunks.size() == 4);
        CHECK(pl.max_per == 1025);
    }

    std::printf("[PASS] S68-A2b batch prefill candidate selection, Run::seq_id[k] partitioning, and yield accounting\n");
}

int main() {
    test_s68_a1_ckv_stage_budget_and_writeback();
    test_s68_a2a_2pass_wavefront_deadlock_freedom();
    test_s68_a2b_batch_selection_and_partitioning();
    std::printf("ALL ds4_s68_prefill_test PASSED\n");
    return 0;
}
