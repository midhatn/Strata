// SPDX-License-Identifier: Apache-2.0
// Pure-CPU unit tests for Wave S68 Track D (ds4_s68_voltasm.hpp):
//   1. S68-D1: batched attn_sel planner, 1:1 multi_put/multi_get order parity across mixed R & run lengths, launch math
//   2. S68-D2: Pair-0 asymmetric 40/24 V8 head split (decode + prefill), scratch capping, unified cls=1 ma_spans
//   3. S68-D3: P2P watchdog env parsing, 4,096-miss cadence, wrap-safe globaltimer timeout, sticky status preservation
#include "ds4_s68_voltasm.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            ++g_fail;                                                                                 \
        }                                                                                             \
    } while (0)

void test_env_parsers() {
    using namespace strata::ds4::s68;
    CHECK(parse_env_default_on(nullptr));
    CHECK(parse_env_default_on(""));
    CHECK(parse_env_default_on("1"));
    CHECK(parse_env_default_on("2"));
    CHECK(!parse_env_default_on("0"));

    CHECK(parse_p2p_watchdog_ms(nullptr) == kWdDefaultTimeoutMs);
    CHECK(parse_p2p_watchdog_ms("") == kWdDefaultTimeoutMs);
    CHECK(parse_p2p_watchdog_ms("abc") == kWdDefaultTimeoutMs);
    CHECK(parse_p2p_watchdog_ms("0") == 0);
    CHECK(parse_p2p_watchdog_ms("-5") == 0);
    CHECK(parse_p2p_watchdog_ms("2500") == 2500);
    CHECK(parse_p2p_watchdog_ms("999999999") == kWdMaxTimeoutMs);

    CHECK(watchdog_timeout_ns(0) == 0ull);
    CHECK(watchdog_timeout_ns(-10) == 0ull);
    CHECK(watchdog_timeout_ns(30000) == 30000000000ull);
    CHECK(watchdog_timeout_ns(kWdMaxTimeoutMs + 100) == static_cast<uint64_t>(kWdMaxTimeoutMs) * 1000000ull);
}

void test_s68_d1_attn_sel_batch_parity() {
    using namespace strata::ds4;
    using namespace strata::ds4::s68;

    // 1. B=64 decode across all 4 KV-source compression ratios R in {1, 4, 8, 16}
    for (int R : {1, 4, 8, 16}) {
        int rseq[kMaRows];
        int64_t rpos[kMaRows];
        for (int i = 0; i < 64; ++i) {
            rseq[i] = i;
            rpos[i] = 1000 + i * 7 + (i % R);
        }
        MaPlan mp{};
        CHECK(ma_plan(rseq, rpos, 64, 128, /*mtp=*/false, mp));
        CHECK(mp.nrun == 64);

        const AttnSelBatchPlan bp = plan_attn_sel_batch(mp, R, /*enabled=*/true, /*eligible=*/true);
        const KvXferRowsPlan xp = plan_kv_xfer_rows(rseq, rpos, 64, R);
        CHECK(bp.active);
        CHECK(bp.nrun == 64);
        CHECK(bp.ng_tot == xp.n_rows);
        if (R == 1) CHECK(bp.ng_tot == 64);

        for (int j = 0; j < bp.ng_tot; ++j) {
            const int k = bp.row_run[j];
            CHECK(k >= 0 && k < mp.nrun);
            CHECK(mp.run[k].seq == xp.row_seq[j]);
            CHECK(bp.row_g_idx[j] == xp.row_g_idx[j]);
            CHECK(bp.row_pos[j] == static_cast<int>(xp.row_g_idx[j] * R));
        }

        // Disabled / single-run / ineligible must cleanly fall back
        CHECK(!plan_attn_sel_batch(mp, R, /*enabled=*/false, /*eligible=*/true).active);
        CHECK(!plan_attn_sel_batch(mp, R, /*enabled=*/true, /*eligible=*/false).active);
        CHECK(!plan_attn_sel_batch(mp, 0, /*enabled=*/true, /*eligible=*/true).active);
    }

    // 2. Mixed spec/verify + decode batch (multi-token runs n=1..6 crossing multiple group boundaries!)
    {
        int rseq[kMaRows];
        int64_t rpos[kMaRows];
        int t = 0;
        const int run_lens[] = {1, 5, 1, 4, 6, 1, 3, 1, 8, 2, 1, 7, 1, 5, 4, 2};
        const int n_specs = static_cast<int>(sizeof(run_lens) / sizeof(run_lens[0]));
        for (int k = 0; k < n_specs; ++k) {
            const int64_t p0 = 4093 + static_cast<int64_t>(k) * 19;
            for (int i = 0; i < run_lens[k]; ++i) {
                rseq[t] = 100 + k;
                rpos[t] = p0 + i;
                ++t;
            }
        }
        CHECK(t == 52);
        MaPlan mp{};
        CHECK(ma_plan(rseq, rpos, t, 128, /*mtp=*/false, mp));
        CHECK(mp.nrun == n_specs);

        for (int R : {1, 4, 8, 16}) {
            const AttnSelBatchPlan bp = plan_attn_sel_batch(mp, R, true, true);
            const KvXferRowsPlan xp = plan_kv_xfer_rows(rseq, rpos, t, R);
            CHECK(bp.active);
            CHECK(bp.ng_tot == xp.n_rows);
            CHECK(bp.ng_tot <= kMaRows);

            int acc = 0;
            for (int k = 0; k < mp.nrun; ++k) {
                CHECK(bp.run_g_off[k] == acc);
                const int64_t g0 = mp.run[k].p0 / R;
                const int64_t g1 = (mp.run[k].p0 + mp.run[k].n) / R;
                CHECK(bp.run_ng[k] == static_cast<int>(g1 - g0));
                for (int lg = 0; lg < bp.run_ng[k]; ++lg) {
                    const int j = acc + lg;
                    CHECK(bp.row_run[j] == k);
                    CHECK(bp.row_g_idx[j] == g0 + lg);
                    CHECK(bp.row_pos[j] == static_cast<int>((g0 + lg) * R));
                    CHECK(xp.row_seq[j] == mp.run[k].seq);
                    CHECK(xp.row_g_idx[j] == bp.row_g_idx[j]);
                }
                acc += bp.run_ng[k];
            }
            CHECK(acc == bp.ng_tot);
        }
    }

    // 3. Single run (nrun == 1) must NOT activate batching (zero overhead for B=1)
    {
        int rseq[4] = {7, 7, 7, 7};
        int64_t rpos[4] = {10, 11, 12, 13};
        MaPlan mp{};
        CHECK(ma_plan(rseq, rpos, 4, 128, false, mp));
        CHECK(mp.nrun == 1);
        CHECK(!plan_attn_sel_batch(mp, 4, true, true).active);
    }

    // 4. Fused multi_put staging guard matrix
    {
        int rseq[4] = {0, 1, 2, 3};
        int64_t rpos[4] = {3, 7, 11, 15};
        MaPlan mp{};
        CHECK(ma_plan(rseq, rpos, 4, 128, false, mp));
        const AttnSelBatchPlan bp = plan_attn_sel_batch(mp, 4, true, true);
        CHECK(bp.active && bp.ng_tot == 4);
        CHECK(can_fuse_multi_put_stage(bp, true, 4, 0, true, 4, true, false, true, true, true));
        CHECK(can_fuse_multi_put_stage(bp, true, 4, 0, true, 4, true, false, false, false, true));
        CHECK(!can_fuse_multi_put_stage(bp, true, 4, 1, true, 4, true, false, true, true, true));  // mi != 0
        CHECK(!can_fuse_multi_put_stage(bp, true, 4, 0, true, 4, false, false, true, true, true)); // !remote
        CHECK(!can_fuse_multi_put_stage(bp, true, 4, 0, true, 4, true, true, true, true, true));   // vmm_slave
        CHECK(!can_fuse_multi_put_stage(bp, true, 4, 0, true, 4, true, false, true, false, true)); // ik not staged
        CHECK(!can_fuse_multi_put_stage(bp, true, 4, 0, true, 4, true, false, true, true, false)); // pfx mismatch
    }
}

void test_s68_d2_v8_asym_split_and_ma_spans() {
    using namespace strata::ds4;
    using namespace strata::ds4::s68;

    constexpr int kSm = 80;
    constexpr size_t kScrFloats = 16u * 512u * 512u / 2u;  // 2,097,152 floats (d.mscr max_t=16)

    // 1. Pair-0 CUDA0 (heads=40) at T=16 and T=64 -> h32(32) + h8(8): 5x -> 2x KV reads (2.5x reduction!)
    for (int T : {16, 32, 64}) {
        const auto base = plan_v8_asym_split(40, T, 640, kSm, kScrFloats, true, true, true, true, 32768, 4096, false);
        CHECK(base.n_parts == 1);
        CHECK(base.parts[0].plan.variant == 8);
        CHECK(base.total_hb == 5);

        const auto asym = plan_v8_asym_split(40, T, 640, kSm, kScrFloats, true, true, true, true, 32768, 4096, true);
        CHECK(asym.n_parts == 2);
        CHECK(asym.parts[0].h_off == 0 && asym.parts[0].n_heads == 32);
        CHECK(asym.parts[0].plan.variant == 32 && asym.parts[0].plan.hb == 1);
        CHECK(asym.parts[1].h_off == 32 && asym.parts[1].n_heads == 8);
        CHECK(asym.parts[1].plan.variant == 8 && asym.parts[1].plan.hb == 1);
        CHECK(asym.total_hb == 2);  // 2.5x fewer KV reads than baseline 5!
        // Verify scratch budget bound holds for full 40-head stride
        const size_t full_per_s = static_cast<size_t>(T) * 40u * 514u;
        CHECK(static_cast<size_t>(asym.max_splits) * full_per_s <= kScrFloats || asym.max_splits == 1);
    }

    // 2. Pair-0 CUDA0 (heads=40) at T=8..15 -> h16(32, hb=2) + h8(8, hb=1): 5x -> 3x KV reads
    {
        const auto asym = plan_v8_asym_split(40, 12, 640, kSm, kScrFloats, true, true, true, true, 32768, 4096, true);
        CHECK(asym.n_parts == 2);
        CHECK(asym.parts[0].h_off == 0 && asym.parts[0].n_heads == 32 && asym.parts[0].plan.variant == 16);
        CHECK(asym.parts[1].h_off == 32 && asym.parts[1].n_heads == 8 && asym.parts[1].plan.variant == 8);
        CHECK(asym.total_hb == 3);
    }

    // 3. Pair-0 CUDA1 (heads=24) at T=16 -> h16(16, hb=1) + h8(8, hb=1): 3x -> 2x KV reads (1.5x reduction!)
    {
        const auto base = plan_v8_asym_split(24, 16, 640, kSm, kScrFloats, true, true, true, true, 32768, 4096, false);
        CHECK(base.n_parts == 1 && base.parts[0].plan.variant == 8 && base.total_hb == 3);

        const auto asym = plan_v8_asym_split(24, 16, 640, kSm, kScrFloats, true, true, true, true, 32768, 4096, true);
        CHECK(asym.n_parts == 2);
        CHECK(asym.parts[0].h_off == 0 && asym.parts[0].n_heads == 16 && asym.parts[0].plan.variant == 16);
        CHECK(asym.parts[1].h_off == 16 && asym.parts[1].n_heads == 8 && asym.parts[1].plan.variant == 8);
        CHECK(asym.total_hb == 2);
    }

    // 4. Small-T decode (T=1..6 with h8_dec_on) keeps 1-part h8 for maximum 2-CTA/SM occupancy
    for (int T : {1, 2, 4, 6}) {
        const auto p = plan_v8_asym_split(40, T, 640, kSm, kScrFloats, true, true, true, true, 32768, 4096, true);
        CHECK(p.n_parts == 1);
        CHECK(p.parts[0].plan.variant == 8);
    }

    // 5. Uniform 32-head / 16-head / 8-head GPUs remain untouched 1-part plans
    for (int H : {8, 16, 32, 64}) {
        const auto p = plan_v8_asym_split(H, 16, 640, kSm, kScrFloats, true, true, true, true, 32768, 4096, true);
        CHECK(p.n_parts == 1);
        CHECK(p.parts[0].h_off == 0 && p.parts[0].n_heads == H);
    }

    // 6. Prefill asymmetric planner (a.gen != 0)
    {
        const auto pf40 = plan_v8_asym_prefill(40, 256, true);
        CHECK(pf40.n_parts == 2);
        CHECK(pf40.parts[0].h_off == 0 && pf40.parts[0].n_heads == 32 && pf40.parts[0].plan.variant == 32);
        CHECK(pf40.parts[1].h_off == 32 && pf40.parts[1].n_heads == 8 && pf40.parts[1].plan.variant == 8);
        CHECK(pf40.total_hb == 2);

        const auto pf24 = plan_v8_asym_prefill(24, 256, true);
        CHECK(pf24.n_parts == 2);
        CHECK(pf24.parts[0].h_off == 0 && pf24.parts[0].n_heads == 16 && pf24.parts[0].plan.variant == 16);
        CHECK(pf24.parts[1].h_off == 16 && pf24.parts[1].n_heads == 8 && pf24.parts[1].plan.variant == 8);
        CHECK(pf24.total_hb == 2);

        const auto pf40_off = plan_v8_asym_prefill(40, 256, false);
        CHECK(pf40_off.n_parts == 1 && pf40_off.parts[0].plan.variant == 8 && pf40_off.total_hb == 5);
    }

    // 7. Unified ma_spans cls=1: mixed alternating decode (n=1) + spec (n=3) runs
    {
        int rseq[16];
        int64_t rpos[16];
        int t = 0;
        // 4 alternating runs: [n=1, n=3, n=1, n=3, n=1, n=3, n=1, n=3] = 16 rows
        for (int k = 0; k < 8; ++k) {
            const int len = (k & 1) == 0 ? 1 : 3;
            for (int i = 0; i < len; ++i) {
                rseq[t] = k;
                rpos[t] = 500 + i;
                ++t;
            }
        }
        CHECK(t == 16);
        MaPlan mp{};
        CHECK(ma_plan(rseq, rpos, 16, 128, false, mp));
        CHECK(mp.nrun == 8);

        int cls_old[kMaRows], cls_new[kMaRows];
        for (int k = 0; k < mp.nrun; ++k) {
            cls_old[k] = classify_ma_run(mp.run[k].n, true, true, /*unify_enabled=*/false);
            cls_new[k] = classify_ma_run(mp.run[k].n, true, true, /*unify_enabled=*/true);
        }
        MaSpan sp_old[kMaRows], sp_new[kMaRows];
        const int ns_old = ma_spans(mp, cls_old, 16, sp_old);
        const int ns_new = ma_spans(mp, cls_new, 16, sp_new);
        CHECK(ns_old == 8);  // shattered into 8 separate launches!
        CHECK(ns_new == 1);  // unified into 1 single launch!
        CHECK(sp_new[0].r0 == 0 && sp_new[0].n == 16 && sp_new[0].cls == 1);

        // Non-V8 GPU or attn_few==false still behaves identically to baseline
        CHECK(classify_ma_run(3, true, /*v8_active=*/false, true) == 2);
        CHECK(classify_ma_run(1, true, /*v8_active=*/false, true) == 1);
        CHECK(classify_ma_run(8, /*attn_few_ok=*/false, true, true) == 0);
    }
}

void test_s68_d3_p2p_watchdog_logic() {
    using namespace strata::ds4::s68;

    // 1. Poll cadence: strictly every 4,096 misses (never on misses 1..4095)
    int polls = 0;
    for (uint32_t m = 1; m <= 16384; ++m) {
        const bool hit = should_poll_watchdog(m);
        if (m % 4096u == 0u) CHECK(hit);
        else CHECK(!hit);
        if (hit) ++polls;
    }
    CHECK(polls == 4);

    // 2. Timeout disabled (timeout_ns == 0) never fires, even after huge elapsed time
    CHECK(!watchdog_timed_out(0ull, UINT64_MAX, 0ull));
    CHECK(watchdog_step_status(kWdStatusOk, 0ull, UINT64_MAX, 0ull) == kWdStatusOk);
    // Host abort still triggers when timeout_ns == 0!
    CHECK(watchdog_step_status(kWdStatusHostAbort, 0ull, 0ull, 0ull) == kWdStatusHostAbort);

    // 3. Normal timeout boundary
    const uint64_t t0 = 1000000000ull;
    const uint64_t lim = 30000000000ull;
    CHECK(!watchdog_timed_out(t0, t0 + lim - 1ull, lim));
    CHECK(watchdog_timed_out(t0, t0 + lim, lim));
    CHECK(watchdog_step_status(kWdStatusOk, t0, t0 + lim - 1ull, lim) == kWdStatusOk);
    CHECK(watchdog_step_status(kWdStatusOk, t0, t0 + lim, lim) == kWdStatusTimeout);

    // 4. 64-bit unsigned wraparound safety (now < t0 mod 2^64)
    const uint64_t wrap_t0 = UINT64_MAX - 999ull;
    const uint64_t wrap_before = 499ull;   // elapsed = 1,499 ns < 2,000 ns
    const uint64_t wrap_exact = 1000ull;   // elapsed = 2,000 ns >= 2,000 ns
    CHECK(!watchdog_timed_out(wrap_t0, wrap_before, 2000ull));
    CHECK(watchdog_timed_out(wrap_t0, wrap_exact, 2000ull));

    // 5. Sticky host abort (1) is never overwritten by timeout (2), and sticky timeout (2) persists
    CHECK(watchdog_step_status(kWdStatusHostAbort, t0, t0 + lim * 10ull, lim) == kWdStatusHostAbort);
    CHECK(watchdog_step_status(kWdStatusTimeout, t0, t0, lim) == kWdStatusTimeout);
}

}  // namespace

int main() {
    test_env_parsers();
    test_s68_d1_attn_sel_batch_parity();
    test_s68_d2_v8_asym_split_and_ma_spans();
    test_s68_d3_p2p_watchdog_logic();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_s68_voltasm_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("ds4_s68_voltasm_test: ALL PASS\n");
    return 0;
}
