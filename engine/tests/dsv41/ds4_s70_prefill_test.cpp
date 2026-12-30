#include "ds4_s68_prefill.hpp"
#include "ds4_s70_prefill.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

namespace {

int g_fail = 0;

#define EXPECT_EQ(a, b)                                                                             \
    do {                                                                                            \
        const auto _a = (a);                                                                        \
        const auto _b = (b);                                                                        \
        if (!(_a == _b)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s != %s\n", __FILE__, __LINE__, #a, #b);             \
            ++g_fail;                                                                               \
        }                                                                                           \
    } while (0)

#define EXPECT_TRUE(cond)                                                                           \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                    \
            ++g_fail;                                                                               \
        }                                                                                           \
    } while (0)

void test_bounds_ev_guard() {
    using namespace strata::ds4::s70;
    EXPECT_TRUE(!can_use_prefill_bounds_ev(false, true, false));
    EXPECT_TRUE(!can_use_prefill_bounds_ev(true, false, false));
    EXPECT_TRUE(!can_use_prefill_bounds_ev(true, true, true));
    EXPECT_TRUE(can_use_prefill_bounds_ev(true, true, false));
}

void test_legacy_and_adaptive_chunk_planner() {
    using namespace strata::ds4::s70;

    // Legacy mode (adapt_on=false): exact Wave S68/S69 behavior.
    PrefillChunkPolicy leg{};
    leg.adapt_on = false;
    leg.sub2p = 1024;
    EXPECT_EQ(plan_single_prefill_eff_chunk(3617, 2048, 2, leg), 1024);
    EXPECT_EQ(plan_single_prefill_eff_chunk(6561, 2048, 2, leg), 1024);
    EXPECT_EQ(plan_single_prefill_eff_chunk(16384, 2048, 2, leg), 1024);
    EXPECT_EQ(plan_single_prefill_eff_chunk(16385, 2048, 2, leg), 2048);
    EXPECT_EQ(plan_single_prefill_eff_chunk(46020, 2048, 2, leg), 2048);
    EXPECT_EQ(plan_single_prefill_eff_chunk(3617, 2048, 1, leg), 2048);
    leg.sub2p = 256; // legacy floor is 512
    EXPECT_EQ(plan_single_prefill_eff_chunk(3617, 2048, 2, leg), 2048);

    // Adaptive mode (adapt_on=true): shrinks 2K..8K tool-turn deltas to 512 (cuts 8-stage bubble),
    // keeps 8K..sub2p_max_n at 1024, and keeps >sub2p_max_n at 2048 for peak MoE TFLOPS.
    PrefillChunkPolicy ad{};
    ad.adapt_on = true;
    ad.sub2p = 1024;
    ad.sub2p_max_n = 16384;
    ad.sub2p_mid = 512;
    ad.mid_max_n = 8192;
    EXPECT_EQ(plan_single_prefill_eff_chunk(1500, 2048, 2, ad), 1024);
    EXPECT_EQ(plan_single_prefill_eff_chunk(2048, 2048, 2, ad), 1024);
    EXPECT_EQ(plan_single_prefill_eff_chunk(3617, 2048, 2, ad), 512);
    EXPECT_EQ(plan_single_prefill_eff_chunk(6561, 2048, 2, ad), 512);
    EXPECT_EQ(plan_single_prefill_eff_chunk(8192, 2048, 2, ad), 512);
    EXPECT_EQ(plan_single_prefill_eff_chunk(8193, 2048, 2, ad), 1024);
    EXPECT_EQ(plan_single_prefill_eff_chunk(16384, 2048, 2, ad), 1024);
    EXPECT_EQ(plan_single_prefill_eff_chunk(46020, 2048, 2, ad), 2048);
    EXPECT_EQ(plan_single_prefill_eff_chunk(120809, 2048, 2, ad), 2048);

    // Custom Phase-3 A/B ceiling (e.g. sub2p_max_n=65536 to test 46K @ 1024).
    ad.sub2p_max_n = 65536;
    EXPECT_EQ(plan_single_prefill_eff_chunk(46020, 2048, 2, ad), 1024);
    EXPECT_EQ(plan_single_prefill_eff_chunk(120809, 2048, 2, ad), 2048);

    // Single-pass stays at full chunk.
    EXPECT_EQ(plan_single_prefill_eff_chunk(6561, 2048, 1, ad), 2048);
}

void test_yield_backpressure_abortable() {
    using namespace strata::ds4::s70;

    // Immediate ready.
    std::atomic<bool> aborted{false};
    auto r1 = wait_yield_backpressure_abortable([] { return true; }, [] { return false; }, aborted, 0);
    EXPECT_TRUE(r1 == YieldBackpressureOutcome::Ready);

    // Immediate halt.
    auto r2 = wait_yield_backpressure_abortable([] { return false; }, [] { return true; }, aborted, 0);
    EXPECT_TRUE(r2 == YieldBackpressureOutcome::Halted);

    // Aborted takes priority even if ready/halted are false (or true).
    aborted.store(true, std::memory_order_release);
    auto r3 = wait_yield_backpressure_abortable([] { return true; }, [] { return true; }, aborted, 0);
    EXPECT_TRUE(r3 == YieldBackpressureOutcome::Aborted);

    // Multi-thread non-hanging unwind when peer fails mid-wait.
    aborted.store(false, std::memory_order_release);
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<int> outcome{0};
    std::thread waiter([&] {
        auto r = wait_yield_backpressure_abortable([] { return false; }, [] { return false; }, aborted, 50);
        outcome.store(r == YieldBackpressureOutcome::Aborted ? 1 : -1, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    aborted.store(true, std::memory_order_release);
    waiter.join();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    EXPECT_EQ(outcome.load(), 1);
    EXPECT_TRUE(ms < 500);
}

}   // namespace

void test_wavefront_yield_fl_sched_prune_and_rearm() {
    using namespace strata::ds4::s68;
    using namespace strata::ds4::s70;

    struct Step { int k = 0, il = 0, rows = 0; };

    // Simulate CUDA0 owning Pass-0 layers [0..5] and Pass-1 layers [21..26] under W=4 wavefront
    // across multiple chunk counts, YOCO kv_only cutoffs, and yield cutoffs halt_k.
    const std::vector<int> fl_layers = {0, 1, 2, 3, 4, 5, 21, 22, 23, 24, 25, 26};
    auto layer_pass = [](int il) { return il >= 21 ? 1 : 0; };

    for (int nk : {2, 3, 4, 6, 8}) {
        for (int kv_only_p1_below : {0, 1, 2, 4}) {
            for (int halt_k = 0; halt_k <= nk; ++halt_k) {
                const auto wave_steps = build_2pass_wavefront_steps(nk, 4);
                std::vector<Step> sched;
                for (const auto& ws : wave_steps) {
                    for (int il : fl_layers) {
                        if (ws.pass >= 0 && layer_pass(il) != ws.pass) continue;
                        if (layer_pass(il) == 1 && ws.k < kv_only_p1_below) continue;
                        sched.push_back({ws.k, il, 1024});
                    }
                }
                size_t idx = 0;
                int spec_k = -1, spec_il = -1;
                if (!sched.empty()) {
                    spec_k = sched[0].k;
                    spec_il = sched[0].il;
                }
                std::vector<char> chunk_skipped((size_t) nk, 0);
                int executed_layers = 0;

                for (const auto& ws : wave_steps) {
                    const int k = ws.k;
                    if (ws.pass == 1 && chunk_skipped[(size_t) k]) continue;
                    if (ws.pass <= 0 && k >= halt_k) {
                        chunk_skipped[(size_t) k] = 1;
                        prune_fl_sched_from_chunk(sched, idx, k);
                        if (spec_k >= k) {
                            spec_k = spec_il = -1;
                            if (idx < sched.size()) {
                                spec_k = sched[idx].k;
                                spec_il = sched[idx].il;
                            }
                        }
                        continue;
                    }
                    for (int il : fl_layers) {
                        if (ws.pass >= 0 && layer_pass(il) != ws.pass) continue;
                        if (layer_pass(il) == 1 && k < kv_only_p1_below) continue;
                        // Exact invariant checked by flow_layer(): MUST NEVER go out of step!
                        EXPECT_EQ(spec_k, k);
                        EXPECT_EQ(spec_il, il);
                        EXPECT_TRUE(idx < sched.size());
                        if (idx < sched.size()) {
                            EXPECT_EQ(sched[idx].k, k);
                            EXPECT_EQ(sched[idx].il, il);
                            ++idx;
                        }
                        if (idx < sched.size()) {
                            spec_k = sched[idx].k;
                            spec_il = sched[idx].il;
                        } else {
                            spec_k = spec_il = -1;
                        }
                        ++executed_layers;
                    }
                }
                // Every surviving scheduled layer was consumed cleanly and spec is disarmed.
                EXPECT_EQ(idx, sched.size());
                EXPECT_EQ(spec_k, -1);
                EXPECT_EQ(spec_il, -1);
                const int expected_p0 = std::min(nk, halt_k) * 6;
                const int expected_p1 = std::max(0, std::min(nk, halt_k) - kv_only_p1_below) * 6;
                EXPECT_EQ(executed_layers, expected_p0 + expected_p1);
            }
        }
    }
}

int main() {
    test_bounds_ev_guard();
    test_legacy_and_adaptive_chunk_planner();
    test_yield_backpressure_abortable();
    test_wavefront_yield_fl_sched_prune_and_rearm();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_s70_prefill_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("ds4_s70_prefill_test: ALL PASSED\n");
    return 0;
}
