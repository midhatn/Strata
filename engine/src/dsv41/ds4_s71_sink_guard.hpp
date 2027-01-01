// SPDX-License-Identifier: Apache-2.0
// Wave S71-F: Opt-in DeepSeek-V4.1-Flash-1214 BOS-sink router guard (DS4_SINK_GUARD=0|1).
// Pure-CPU header-only table & bias masker (unit-tested in ds4_s71_sink_guard_test.cpp).
//
// Prevents mid-reply activation of the 22 published 1214 BOS-sink (layer, expert) pairs during decode/verify
// (pos > 0) while leaving prompt position 0 (and prefill) untouched.
// Default OFF (DS4_SINK_GUARD=0) so greedy 0-ULP parity with baseline is strictly preserved unless enabled.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace strata::ds4::s71 {

using SinkExperts = std::vector<std::pair<int, int>>;   // sorted unique (layer, expert)
constexpr float kSinkMaskedBias = -1e4f;

// 22 published DeepSeek-V4.1-Flash-1214 BOS-sink (layer, expert) pairs across 19 trunk layers.
inline SinkExperts bos_sinks_1214() {
    return {
        {15, 355}, {16, 3},   {18, 147}, {20, 180}, {21, 320}, {22, 121}, {23, 268}, {24, 339},
        {25, 244}, {26, 170}, {27, 223}, {28, 7},   {29, 18},  {29, 243}, {30, 50},  {31, 370},
        {33, 332}, {34, 344}, {35, 282}, {35, 316}, {35, 364}, {37, 290},
    };
}

// Parse custom table syntax "15:355;29:18/243" (bounds-checked against [0, n_layers) and [0, n_experts)).
inline bool parse_sink_table(const std::string& s, int n_layers, int n_experts, SinkExperts& out) {
    out.clear();
    if (s.empty() || n_layers <= 0 || n_experts <= 0) return false;
    size_t i = 0;
    auto read_num = [&](int& v) -> bool {
        const size_t b = i;
        long x = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9' && (i - b) < 6) x = x * 10 + (s[i++] - '0');
        v = (int) x;
        return i > b;
    };
    while (i < s.size()) {
        int l = 0, e = 0;
        if (!read_num(l) || l < 0 || l >= n_layers || i >= s.size() || s[i++] != ':') {
            out.clear();
            return false;
        }
        for (;;) {
            if (!read_num(e) || e < 0 || e >= n_experts) {
                out.clear();
                return false;
            }
            out.emplace_back(l, e);
            if (i < s.size() && s[i] == '/') {
                ++i;
                continue;
            }
            break;
        }
        if (i < s.size() && s[i++] != ';') {
            out.clear();
            return false;
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return !out.empty();
}

inline bool sink_guard_enabled() {
    const char* e = std::getenv("DS4_SINK_GUARD");
    if (!e || !*e) e = std::getenv("STRATA_SINK_GUARD");
    return e != nullptr && std::atoi(e) > 0;
}

inline SinkExperts resolve_sink_experts(int n_layers, int n_experts) {
    const char* tbl = std::getenv("DS4_SINK_TABLE");
    if (tbl && *tbl) {
        SinkExperts custom;
        if (parse_sink_table(tbl, n_layers, n_experts, custom)) return custom;
    }
    SinkExperts def = bos_sinks_1214();
    def.erase(std::remove_if(def.begin(), def.end(),
                             [&](const std::pair<int, int>& p) {
                                 return p.first < 0 || p.first >= n_layers || p.second < 0 || p.second >= n_experts;
                             }),
              def.end());
    return def;
}

inline int mask_sink_layer_bias(std::vector<float>& bias, int layer, const SinkExperts& list) {
    int masked = 0;
    for (const auto& p : list) {
        if (p.first == layer && p.second >= 0 && (size_t) p.second < bias.size()) {
            bias[(size_t) p.second] = kSinkMaskedBias;
            ++masked;
        }
    }
    return masked;
}

}   // namespace strata::ds4::s71
