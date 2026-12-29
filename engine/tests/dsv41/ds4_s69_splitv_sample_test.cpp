// SPDX-License-Identifier: MIT
// Pure-CPU unit tests for Wave S69-H2 Batched & 2-Stage Split-V Sampled Decode.
// Zero GPU / CUDA runtime dependencies.

#include "ds4_s69_splitv_sample.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::ds4::s69;

int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

void test_env_toggle_default_off() {
    CHECK(!splitv_sample_enabled_from_env(nullptr), "null env must default OFF");
    CHECK(!splitv_sample_enabled_from_env(""), "empty env must default OFF");
    CHECK(!splitv_sample_enabled_from_env("0"), "DS4_SPLITV_SAMPLE=0 must be OFF");
    CHECK(splitv_sample_enabled_from_env("1"), "DS4_SPLITV_SAMPLE=1 must be ON");
    CHECK(splitv_sample_enabled_from_env("2"), "non-zero env must be ON");
}

void test_plan_grid_and_scratch_invariants() {
    constexpr int kVocab = 129280;
    constexpr int kSms = 80;
    // Head device hd.sh_out = kWin (64) * g.dim (4096) * 4 B = 1 MiB.
    constexpr size_t kScratch = 64u * 4096u * sizeof(float);

    const int row_counts[] = {1, 2, 3, 4, 8, 12, 16, 24, 32, 48, 64};
    for (int n_rows : row_counts) {
        const SplitVPlan plan = plan_splitv(n_rows, kVocab, kSms, kScratch);
        CHECK(plan.valid, "plan must be valid for DS4.1 V=129280");
        CHECK(plan.n_slices >= 1 && plan.n_slices <= kSplitVMaxSlices, "n_slices in bounds");
        CHECK(plan.n_slices * n_rows >= kSms, "S_v * n_rows must saturate all 80 GV100 SMs");
        CHECK(plan.total_scratch_bytes <= kScratch, "scratch must fit inside hd.sh_out (+0 B VRAM)");
        CHECK(plan.cand_off % 256u == 0u && plan.cnt_off % 256u == 0u, "256-byte alignment");
        CHECK(plan.total_scratch_bytes <= 96u * 1024u, "total scratch stays under 96 KiB");

        // Verify exact disjoint contiguous vocab partition with 4-float interior alignment.
        int prev_end = 0;
        for (int sv = 0; sv < plan.n_slices; ++sv) {
            int vb = -1, ve = -1;
            splitv_slice_bounds(sv, plan.n_slices, kVocab, vb, ve);
            CHECK(vb == prev_end, "slices must be contiguous");
            CHECK(ve > vb, "slices must be non-empty");
            if (sv > 0) CHECK((vb % 4) == 0, "interior slice start must be 4-float aligned");
            prev_end = ve;
        }
        CHECK(prev_end == kVocab, "slices must cover full vocab");
    }

    // Odd vocab sizes (including tiny vocabs and non-multiples of 4).
    const int odd_vocabs[] = {1, 3, 7, 13, 255, 256, 257, 1025, 4099};
    for (int v : odd_vocabs) {
        const SplitVPlan p = plan_splitv(4, v, kSms, kScratch);
        CHECK(p.valid, "odd vocab plan valid");
        int prev_end = 0;
        for (int sv = 0; sv < p.n_slices; ++sv) {
            int vb = -1, ve = -1;
            splitv_slice_bounds(sv, p.n_slices, v, vb, ve);
            CHECK(vb == prev_end && ve > vb, "odd vocab slice partition exact");
            prev_end = ve;
        }
        CHECK(prev_end == v, "odd vocab full coverage");
    }

    // Tight scratch gracefully shrinks S_v, and undersized scratch fails cleanly (fallback).
    const size_t tight_b = splitv_scratch_bytes_for(8, 2);
    const SplitVPlan p_tight = plan_splitv(8, kVocab, kSms, tight_b);
    CHECK(p_tight.valid && p_tight.n_slices == 2, "tight scratch shrinks S_v to 2");

    const SplitVPlan p_too_small = plan_splitv(8, kVocab, kSms, 512u);
    CHECK(!p_too_small.valid, "undersized scratch returns invalid for safe legacy fallback");

    // Invalid row / vocab counts fail cleanly.
    CHECK(!plan_splitv(0, kVocab, kSms, kScratch).valid, "n_rows=0 invalid");
    CHECK(!plan_splitv(kSplitVMaxRows + 1, kVocab, kSms, kScratch).valid, "n_rows > max invalid");
    CHECK(!plan_splitv(1, 0, kSms, kScratch).valid, "n_vocab=0 invalid");
}

void test_greedy_sglang61033_edge_cases() {
    constexpr int V = 1031;   // prime non-multiple-of-4 vocab
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();
    const float pinf = std::numeric_limits<float>::infinity();

    struct Case {
        const char* name;
        std::vector<float> logits;
        int expected;
    };

    std::vector<Case> cases;

    // 1. Lowest-ID tie across slice boundaries.
    {
        std::vector<float> l(V, -5.0f);
        l[17] = 3.5f;
        l[513] = 3.5f;
        l[999] = 3.5f;
        cases.push_back({"tie_across_slices", l, 17});
    }
    // 2. +0.0f vs -0.0f (lowest ID wins regardless of sign bit!).
    {
        std::vector<float> l(V, -1.0f);
        l[42] = -0.0f;
        l[43] = +0.0f;
        cases.push_back({"neg_zero_before_pos_zero", l, 42});
    }
    {
        std::vector<float> l(V, -1.0f);
        l[42] = +0.0f;
        l[43] = -0.0f;
        cases.push_back({"pos_zero_before_neg_zero", l, 42});
    }
    // 3. NaN mixed with finite values (NaN at 0 must NOT win).
    {
        std::vector<float> l(V, -100.0f);
        l[0] = qnan;
        l[10] = qnan;
        l[777] = -42.25f;
        cases.push_back({"nan_with_finite", l, 777});
    }
    // 4. All -Inf -> 0 (matches vendor/sampler.cu sampler_greedy_kernel).
    cases.push_back({"all_neg_inf", std::vector<float>(V, ninf), 0});
    // 5. All NaN -> 0.
    cases.push_back({"all_nan", std::vector<float>(V, qnan), 0});
    // 6. NaN at 0 and -Inf elsewhere -> 0 (raw FP32 s > -Inf never fires -> best=V -> 0).
    {
        std::vector<float> l(V, ninf);
        l[0] = qnan;
        l[500] = ninf;
        cases.push_back({"nan_and_neg_inf_only", l, 0});
    }
    // 7. +Inf tie-break -> lowest ID.
    {
        std::vector<float> l(V, 10.0f);
        l[300] = pinf;
        l[800] = pinf;
        cases.push_back({"pos_inf_tie", l, 300});
    }
    // 8. All negative finite values with tie.
    {
        std::vector<float> l(V, -1e9f);
        l[601] = -0.125f;
        l[900] = -0.125f;
        cases.push_back({"negative_finite_tie", l, 601});
    }

    const int slice_counts[] = {1, 2, 3, 5, 10, 16, 40, 80};
    for (const Case& c : cases) {
        // Test mode=greedy AND mode=sample/verify with temperature <= 0 (SGLang#61033 guard!).
        const SplitVRowDesc modes[] = {
            {0, 0, kSplitVModeGreedy, 64, 0.0f, 1.0f, 0.0f, 1, 111, 222, -1, -1, 0, 0},
            {0, 0, kSplitVModeSample, 20, 0.0f, 0.95f, 0.05f, 1, 111, 222, -1, -1, 0, 0},
            {0, 0, kSplitVModeSample, 20, -0.0f, 0.95f, 0.05f, 1, 111, 222, -1, -1, 0, 0},
            {0, 0, kSplitVModeVerify, 64, -1.0f, 0.9f, 0.1f, 1, 111, 222, 5, -1, 0, 0},
        };
        for (const SplitVRowDesc& row : modes) {
            const int ref = cpu_sample_ref_row(c.logits.data(), V, row, nullptr);
            CHECK(ref == c.expected, c.name);
            for (int sv : slice_counts) {
                int out = -1;
                CHECK(cpu_sample_splitv_batch(c.logits.data(), V, &row, 1, sv, nullptr, &out),
                      "splitv greedy batch must succeed");
                CHECK(out == ref, c.name);
            }
        }
    }
}

void test_sampled_configs_and_cross_slice_parity() {
    // Realistic vocab with peaked head + heavy tail (V = 8192).
    constexpr int V = 8192;
    std::mt19937 rng(20260417u);
    std::normal_distribution<float> dist(0.0f, 2.5f);
    std::vector<float> logits(V);
    for (int v = 0; v < V; ++v) logits[(size_t)v] = dist(rng);
    // Inject a few sharp logits across different regions of the vocabulary.
    logits[12] = 11.2f;
    logits[1024] = 10.9f;
    logits[4095] = 11.2f;   // exact tie with index 12!
    logits[7900] = 10.4f;

    struct Cfg {
        const char* name;
        int top_k;
        float temp;
        float top_p;
        float min_p;
        int min_keep;
    };
    const Cfg cfgs[] = {
        {"live_T1_topp1_topk0", 0, 1.0f, 1.0f, 0.0f, 1},
        {"topp_095_topk64", 64, 0.8f, 0.95f, 0.0f, 1},
        {"topp_010_minkeep3", 64, 1.0f, 0.10f, 0.0f, 3},
        {"minp_005_topk64", 0, 1.0f, 1.0f, 0.05f, 1},
        {"minp_050_topp095", 40, 0.7f, 0.95f, 0.50f, 1},
        {"topk_20_T15", 20, 1.5f, 0.95f, 0.02f, 1},
        {"topk_1_T10", 1, 1.0f, 1.0f, 0.0f, 1},
        {"topk_200_clamped_64", 200, 0.6f, 0.90f, 0.0f, 1},
    };
    const int slice_counts[] = {1, 2, 3, 5, 10, 16, 40, 80};

    for (const Cfg& cfg : cfgs) {
        for (uint64_t ctr = 0; ctr < 16; ++ctr) {
            SplitVRowDesc row{};
            row.logit_row = 0;
            row.out_idx = 0;
            row.mode = kSplitVModeSample;
            row.top_k = cfg.top_k;
            row.temperature = cfg.temp;
            row.top_p = cfg.top_p;
            row.min_p = cfg.min_p;
            row.min_keep = cfg.min_keep;
            row.seed = 0x123456789abcdef0ull ^ (ctr * 0x9e3779b97f4a7c15ull);
            row.counter = 1000u + ctr;

            const int ref = cpu_sample_ref_row(logits.data(), V, row, nullptr);
            CHECK(ref >= 0 && ref < V, cfg.name);
            for (int sv : slice_counts) {
                int out = -1;
                CHECK(cpu_sample_splitv_batch(logits.data(), V, &row, 1, sv, nullptr, &out),
                      cfg.name);
                CHECK(out == ref, cfg.name);
            }
        }
    }
}

void test_radix_fallback_flat_and_heavy_ties() {
    // Force Stage-1 AND Stage-2 4-byte radix-select fallback (> 1024 ties in the cutoff bin!).
    constexpr int V = 8192;
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    // 1. All equal zeros with alternating -0.0f / +0.0f (must rank 0..63 in exact order!).
    std::vector<float> all_zero(V);
    for (int v = 0; v < V; ++v) all_zero[(size_t)v] = (v & 1) ? -0.0f : +0.0f;

    // 2. Two-plateau heavy-tie distribution: 30 items at +5.0f, 3000 items at +4.0f, rest at 0.0f.
    std::vector<float> two_plateau(V, 0.0f);
    for (int i = 0; i < 30; ++i) two_plateau[(size_t)(i * 257 + 13)] = 5.0f;
    for (int i = 0; i < 3000; ++i) {
        const size_t idx = (size_t)(i * 2 + 1);
        if (two_plateau[idx] < 5.0f) two_plateau[idx] = 4.0f;
    }

    // 3. All NaN logits (ordered_float(NaN) == 0u, tie-break picks 0..63!).
    std::vector<float> all_nan(V, qnan);

    const std::vector<float>* vecs[] = {&all_zero, &two_plateau, &all_nan};
    const char* names[] = {"all_zero_signed", "two_plateau_heavy_ties", "all_nan_sampled"};
    const int slice_counts[] = {1, 2, 5, 16, 40, 80};

    for (int vi = 0; vi < 3; ++vi) {
        for (uint64_t ctr = 0; ctr < 12; ++ctr) {
            SplitVRowDesc row{};
            row.logit_row = 0;
            row.out_idx = 0;
            row.mode = kSplitVModeSample;
            row.top_k = 64;
            row.temperature = 1.0f;
            row.top_p = 1.0f;
            row.min_p = 0.0f;
            row.min_keep = 1;
            row.seed = 0xdeadbeefcafebabeull;
            row.counter = ctr;

            const int ref = cpu_sample_ref_row(vecs[vi]->data(), V, row, nullptr);
            for (int sv : slice_counts) {
                int out = -1;
                CHECK(cpu_sample_splitv_batch(vecs[vi]->data(), V, &row, 1, sv, nullptr, &out),
                      names[vi]);
                CHECK(out == ref, names[vi]);
            }
        }
    }
}

void test_spec_verify_point_mass_and_maximal_coupling() {
    constexpr int V = 4096;
    std::mt19937 rng(77777u);
    std::normal_distribution<float> dist(0.0f, 2.0f);
    std::vector<float> logits(V);
    for (int v = 0; v < V; ++v) logits[(size_t)v] = dist(rng);
    logits[100] = 9.0f;
    logits[200] = 8.6f;
    logits[300] = 8.2f;
    logits[400] = 7.9f;

    const int slice_counts[] = {1, 2, 5, 10, 40, 80};

    // 1. Point-mass q (specq_idx = -1) must be 100% bit-identical to explicit 1-entry SpecList.
    int accepts = 0, rejects = 0;
    for (int trial = 0; trial < 120; ++trial) {
        const int draft_id = (trial % 3 == 0) ? 100 : ((trial % 3 == 1) ? 200 : 3999);
        HostSpecList q{};
        q.n = 1;
        q.ids[0] = draft_id;
        q.p[0] = 1.0;

        SplitVRowDesc row_explicit{};
        row_explicit.logit_row = 0;
        row_explicit.out_idx = 0;
        row_explicit.mode = kSplitVModeVerify;
        row_explicit.top_k = 64;
        row_explicit.temperature = 1.0f;
        row_explicit.top_p = 1.0f;
        row_explicit.min_p = 0.0f;
        row_explicit.min_keep = 1;
        row_explicit.seed = 0xfeedface12345678ull;
        row_explicit.counter = (uint64_t)trial;
        row_explicit.draft_tok = draft_id;
        row_explicit.specq_idx = 0;

        SplitVRowDesc row_pm = row_explicit;
        row_pm.specq_idx = -1;

        const int ref_exp = cpu_sample_ref_row(logits.data(), V, row_explicit, &q);
        const int ref_pm = cpu_sample_ref_row(logits.data(), V, row_pm, nullptr);
        CHECK(ref_exp == ref_pm, "point-mass shortcut must equal explicit 1-entry SpecList");
        if (ref_pm == draft_id) ++accepts;
        else ++rejects;

        for (int sv : slice_counts) {
            int out_exp = -1, out_pm = -1;
            CHECK(cpu_sample_splitv_batch(logits.data(), V, &row_explicit, 1, sv, &q, &out_exp),
                  "verify explicit batch");
            CHECK(cpu_sample_splitv_batch(logits.data(), V, &row_pm, 1, sv, nullptr, &out_pm),
                  "verify point-mass batch");
            CHECK(out_exp == ref_exp && out_pm == ref_pm, "verify cross-slice parity");
        }
    }
    CHECK(accepts > 0 && rejects > 0, "verify test must exercise both accept and reject paths");

    // 2. General multi-entry SpecList maximal coupling (including qd==0 fallback and p==q residual).
    HostSpecList multi_q[2];
    multi_q[0].n = 4;
    multi_q[0].ids[0] = 100; multi_q[0].p[0] = 0.50;
    multi_q[0].ids[1] = 200; multi_q[0].p[1] = 0.25;
    multi_q[0].ids[2] = 300; multi_q[0].p[2] = 0.15;
    multi_q[0].ids[3] = 400; multi_q[0].p[3] = 0.10;

    // q[1] intentionally omits draft_tok=999 so qd == 0 -> plain draw fallback.
    multi_q[1].n = 2;
    multi_q[1].ids[0] = 100; multi_q[1].p[0] = 0.70;
    multi_q[1].ids[1] = 200; multi_q[1].p[1] = 0.30;

    for (int trial = 0; trial < 80; ++trial) {
        SplitVRowDesc row{};
        row.logit_row = 0;
        row.out_idx = 0;
        row.mode = kSplitVModeVerify;
        row.top_k = 32;
        row.temperature = 0.9f;
        row.top_p = 0.95f;
        row.min_p = 0.02f;
        row.min_keep = 1;
        row.seed = 0xabcdef0123456789ull;
        row.counter = (uint64_t)trial;
        row.draft_tok = (trial % 4 == 0) ? 999 : ((trial % 4 == 1) ? 100 : ((trial % 4 == 2) ? 200 : 300));
        row.specq_idx = (trial % 4 == 0) ? 1 : 0;

        const int ref = cpu_sample_ref_row(logits.data(), V, row, multi_q);
        for (int sv : slice_counts) {
            int out = -1;
            CHECK(cpu_sample_splitv_batch(logits.data(), V, &row, 1, sv, multi_q, &out),
                  "multi-entry SpecList verify");
            CHECK(out == ref, "multi-entry SpecList cross-slice parity");
        }
    }
}

void test_mixed_heterogeneous_spipe_batch_and_out_scatter() {
    // Mirrors spipe_finish_head_(): 24 rows mixing greedy runs, sampled verify rows,
    // bonus rows writing to scattered out_idx >= 2 * kWin, and non-contiguous logit_row!
    constexpr int V = 2048;
    constexpr int kWinSim = 64;
    constexpr int kRows = 24;
    std::mt19937 rng(99991u);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    std::vector<float> logits((size_t)kRows * (size_t)V);
    for (float& x : logits) x = dist(rng);
    // Inject exact greedy tie on logit_row 23 (desc i=0, greedy) and NaN on logit_row 19 (desc i=4, greedy).
    logits[23 * V + 55] = 25.0f;
    logits[23 * V + 1500] = 25.0f;
    logits[19 * V + 0] = std::numeric_limits<float>::quiet_NaN();
    logits[19 * V + 777] = 19.5f;

    std::vector<SplitVRowDesc> descs;
    std::vector<HostSpecList> specqs(kRows);
    for (int i = 0; i < kRows; ++i) {
        SplitVRowDesc d{};
        d.logit_row = (kRows - 1) - i;   // reversed logit_row order to verify indirection!
        d.min_keep = 1;
        d.seed = 0x1111222233334444ull + (uint64_t)i * 17u;
        d.counter = 500u + (uint64_t)i;
        if (i % 4 == 0) {
            // Greedy row
            d.mode = kSplitVModeGreedy;
            d.temperature = 0.0f;
            d.out_idx = i;
        } else if (i % 4 == 1) {
            // Point-mass speculative verify row
            d.mode = kSplitVModeVerify;
            d.top_k = 0;
            d.temperature = 1.0f;
            d.top_p = 1.0f;
            d.min_p = 0.0f;
            d.draft_tok = (i * 97) % V;
            d.specq_idx = -1;
            d.out_idx = i;
        } else if (i % 4 == 2) {
            // General SpecList verify row
            specqs[(size_t)i].n = 3;
            specqs[(size_t)i].ids[0] = 10; specqs[(size_t)i].p[0] = 0.5;
            specqs[(size_t)i].ids[1] = 20; specqs[(size_t)i].p[1] = 0.3;
            specqs[(size_t)i].ids[2] = 30; specqs[(size_t)i].p[2] = 0.2;
            d.mode = kSplitVModeVerify;
            d.top_k = 20;
            d.temperature = 0.8f;
            d.top_p = 0.95f;
            d.min_p = 0.05f;
            d.draft_tok = 10;
            d.specq_idx = i;
            d.out_idx = i;
        } else {
            // Sampled bonus row scattered into d_ints + 3 * kWin slot (out_idx = 2 * kWin + slot)
            d.mode = kSplitVModeSample;
            d.top_k = 0;
            d.temperature = 1.0f;
            d.top_p = 1.0f;
            d.min_p = 0.0f;
            d.out_idx = 2 * kWinSim + (i / 4);
        }
        descs.push_back(d);
    }

    std::vector<int> ref_out(3 * kWinSim, -999);
    for (const SplitVRowDesc& d : descs) {
        ref_out[(size_t)d.out_idx] = cpu_sample_ref_row(logits.data(), V, d, specqs.data());
    }

    // Verify SGLang#61033: greedy rows in mixed batch hit exact raw-FP32 argmax tokens.
    CHECK(ref_out[0] == 55, "mixed batch greedy row i=0 tie must pick lowest ID 55");
    CHECK(ref_out[4] == 777, "mixed batch greedy row i=4 NaN guard must pick finite max 777");
    const int slice_counts[] = {1, 2, 4, 8, 16, 40};
    for (int sv : slice_counts) {
        std::vector<int> out(3 * kWinSim, -999);
        CHECK(cpu_sample_splitv_batch(logits.data(), V, descs.data(), kRows, sv, specqs.data(), out.data()),
              "mixed heterogeneous batch");
        for (size_t idx = 0; idx < ref_out.size(); ++idx) {
            CHECK(out[idx] == ref_out[idx], "mixed batch 0-ULP parity and untouched-slot check");
        }
    }
}

void test_full_ds41_vocab_smoke() {
    // Full DeepSeek-V4.1 V = 129280 with S_v = 80 (B=1) and S_v = 5 (B=16) via plan_splitv.
    constexpr int V = 129280;
    std::vector<float> logits(V);
    for (int v = 0; v < V; ++v) {
        // Deterministic pseudo-random logits without slow RNG overhead.
        uint32_t h = (uint32_t)v * 2654435761u;
        h ^= (h >> 16);
        logits[(size_t)v] = (float)((int32_t)(h & 0xffffu) - 32768) * 0.0002f;
    }
    logits[129279] = 14.25f;
    logits[64640] = 14.25f;   // tie right on slice boundary!
    logits[0] = 14.0f;

    const SplitVPlan p1 = plan_splitv(1, V, 80, 64u * 4096u * 4u);
    CHECK(p1.valid && p1.n_slices == 80, "B=1 V=129280 must pick S_v=80");

    // Greedy at S_v=80.
    SplitVRowDesc g{};
    g.logit_row = 0;
    g.out_idx = 0;
    g.mode = kSplitVModeGreedy;
    g.temperature = 0.0f;
    int g_out = -1;
    CHECK(cpu_sample_splitv_batch(logits.data(), V, &g, 1, p1.n_slices, nullptr, &g_out), "full vocab greedy");
    CHECK(g_out == 64640, "full vocab greedy boundary tie resolves to lowest ID 64640");

    // Sampled T=1.0, top_p=1.0 at S_v=80 and S_v=5.
    SplitVRowDesc s{};
    s.logit_row = 0;
    s.out_idx = 0;
    s.mode = kSplitVModeSample;
    s.top_k = 0;
    s.temperature = 1.0f;
    s.top_p = 1.0f;
    s.min_p = 0.0f;
    s.min_keep = 1;
    s.seed = 42u;
    s.counter = 7u;
    const int s_ref = cpu_sample_ref_row(logits.data(), V, s, nullptr);
    int s_out80 = -1, s_out5 = -1;
    CHECK(cpu_sample_splitv_batch(logits.data(), V, &s, 1, 80, nullptr, &s_out80), "full vocab sampled S_v=80");
    CHECK(cpu_sample_splitv_batch(logits.data(), V, &s, 1, 5, nullptr, &s_out5), "full vocab sampled S_v=5");
    CHECK(s_out80 == s_ref && s_out5 == s_ref, "full vocab sampled 0-ULP parity");
}

}   // namespace

int main() {
    test_env_toggle_default_off();
    test_plan_grid_and_scratch_invariants();
    test_greedy_sglang61033_edge_cases();
    test_sampled_configs_and_cross_slice_parity();
    test_radix_fallback_flat_and_heavy_ties();
    test_spec_verify_point_mass_and_maximal_coupling();
    test_mixed_heterogeneous_spipe_batch_and_out_scatter();
    test_full_ds41_vocab_smoke();

    if (g_failures != 0) {
        std::fprintf(stderr, "ds4_s69_splitv_sample_test: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("ds4_s69_splitv_sample_test: ALL PASSED\n");
    return 0;
}
