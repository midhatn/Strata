// SPDX-License-Identifier: Apache-2.0
// Wave S71-E: Zero-stall lossless DSpark dead-expert pruning (DS4_DSPARK_KEEP=<counts_file>:<k0,k1,k2>).
// Pure-CPU header-only parser & planner (unit-tested in ds4_s71_dspark_keep_test.cpp).
//
// Prunes cold/unused DSpark drafter experts (never the target trunk model!) by:
//   1. Ranking each DSpark stage's routed experts by descending activation count (tie-broken by expert index).
//   2. Compacting only the top-k_s experts into Pair-0 HBM2 VRAM (reclaiming 2.52-3.36 GiB MXFP4 VRAM).
//   3. Masking every pruned expert's router bias to -1e4f so top-k routing never selects a pruned expert
//      (0 CPU-lane stalls, 0 host RAM copy, keeps host_free_mtp GPU-only CUDA graph fast path active).
// Target model output remains 100% 0-ULP lossless because every draft token is verified by the full target model.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace strata::ds4::s71 {

constexpr float kPrunedRouterBias = -1e4f;

struct DSparkStagePlan {
    int keep_n = 0;                 // number of active kept experts in VRAM (0 = pruning inactive)
    double kept_mass = 1.0;         // fraction of activation counts retained
    std::vector<uint8_t> keep_mask; // [n_exp]: 1 = kept in VRAM, 0 = pruned (-1e4f bias)
    std::vector<int> order;         // [n_exp]: kept experts first (descending count), then pruned
};

struct DSparkKeepPlan {
    bool active = false;
    std::string source_path;
    std::vector<DSparkStagePlan> stages; // [n_mtp]
};

inline bool parse_dspark_keep_spec(const std::string& spec, std::string& path_out, std::vector<int>& ks_out) {
    path_out.clear();
    ks_out.clear();
    if (spec.empty()) return false;
    // Split on the LAST ':' so Windows drive letters ("C:\...") still parse cleanly.
    const size_t colon = spec.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= spec.size()) return false;
    path_out = spec.substr(0, colon);
    const std::string kstr = spec.substr(colon + 1);
    std::stringstream ss(kstr);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        size_t b = 0, e = tok.size();
        while (b < e && std::isspace((unsigned char) tok[b])) ++b;
        while (e > b && std::isspace((unsigned char) tok[e - 1])) --e;
        if (b == e) return false;
        for (size_t i = b; i < e; ++i)
            if (!std::isdigit((unsigned char) tok[i])) return false;
        const int v = std::atoi(tok.substr(b, e - b).c_str());
        if (v <= 0) return false;
        ks_out.push_back(v);
    }
    return !ks_out.empty();
}

inline bool build_dspark_keep_plan_from_counts(const std::vector<std::vector<uint64_t>>& counts,
                                               const std::vector<int>& ks, int n_mtp, int n_exp, int k_exp,
                                               DSparkKeepPlan& out, std::string& err) {
    out = DSparkKeepPlan{};
    if (n_mtp <= 0 || n_exp <= 0 || k_exp <= 0 || k_exp > n_exp) {
        err = "DS4_DSPARK_KEEP: invalid model geometry";
        return false;
    }
    if ((int) counts.size() < n_mtp) {
        err = "DS4_DSPARK_KEEP: counts file has " + std::to_string(counts.size()) + " rows, need " +
              std::to_string(n_mtp);
        return false;
    }
    if (ks.size() != 1u && (int) ks.size() != n_mtp) {
        err = "DS4_DSPARK_KEEP: expected 1 or " + std::to_string(n_mtp) + " keep counts, got " +
              std::to_string(ks.size());
        return false;
    }
    out.stages.resize((size_t) n_mtp);
    bool any_pruned = false;
    for (int s = 0; s < n_mtp; ++s) {
        if ((int) counts[(size_t) s].size() < n_exp) {
            err = "DS4_DSPARK_KEEP: stage " + std::to_string(s) + " has " +
                  std::to_string(counts[(size_t) s].size()) + " entries, need " + std::to_string(n_exp);
            return false;
        }
        const int req_k = ks.size() == 1u ? ks[0] : ks[(size_t) s];
        const int keep_n = std::clamp(req_k, k_exp, n_exp);
        DSparkStagePlan sp;
        sp.keep_n = keep_n;
        sp.order.resize((size_t) n_exp);
        std::iota(sp.order.begin(), sp.order.end(), 0);
        const auto& row = counts[(size_t) s];
        std::stable_sort(sp.order.begin(), sp.order.end(), [&](int a, int b) {
            return row[(size_t) a] > row[(size_t) b];
        });
        sp.keep_mask.assign((size_t) n_exp, 0u);
        double tot_sum = 0.0, kept_sum = 0.0;
        for (int e = 0; e < n_exp; ++e) tot_sum += (double) row[(size_t) e];
        for (int i = 0; i < keep_n; ++i) {
            const int e = sp.order[(size_t) i];
            sp.keep_mask[(size_t) e] = 1u;
            kept_sum += (double) row[(size_t) e];
        }
        sp.kept_mass = tot_sum > 0.0 ? (kept_sum / tot_sum) : 1.0;
        if (keep_n < n_exp) any_pruned = true;
        out.stages[(size_t) s] = std::move(sp);
    }
    out.active = any_pruned;
    return true;
}

inline bool load_dspark_keep_plan(const std::string& spec, int n_mtp, int n_exp, int k_exp,
                                  DSparkKeepPlan& out, std::string& err) {
    std::string path;
    std::vector<int> ks;
    if (!parse_dspark_keep_spec(spec, path, ks)) {
        err = "DS4_DSPARK_KEEP: invalid syntax (expected <counts_file>:<k0,k1,k2>): " + spec;
        return false;
    }
    std::ifstream f(path);
    if (!f) {
        err = "DS4_DSPARK_KEEP: cannot open counts file: " + path;
        return false;
    }
    std::vector<std::vector<uint64_t>> counts;
    std::string line;
    while (std::getline(f, line)) {
        // Strip optional comments and replace commas with spaces
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        for (char& ch : line)
            if (ch == ',') ch = ' ';
        std::istringstream iss(line);
        std::vector<uint64_t> row;
        uint64_t v = 0;
        while (iss >> v) row.push_back(v);
        if (!row.empty()) counts.push_back(std::move(row));
    }
    if (!build_dspark_keep_plan_from_counts(counts, ks, n_mtp, n_exp, k_exp, out, err)) return false;
    out.source_path = path;
    return true;
}

inline int apply_dspark_prune_bias(std::vector<float>& bias, const DSparkStagePlan& sp) {
    int masked = 0;
    const size_t n = std::min(bias.size(), sp.keep_mask.size());
    for (size_t e = 0; e < n; ++e) {
        if (sp.keep_mask[e] == 0u) {
            bias[e] = kPrunedRouterBias;
            ++masked;
        }
    }
    return masked;
}

}   // namespace strata::ds4::s71
