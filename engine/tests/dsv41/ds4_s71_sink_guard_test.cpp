// SPDX-License-Identifier: Apache-2.0
#include "ds4_s71_sink_guard.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

using namespace strata::ds4::s71;

int main() {
    const auto sinks = bos_sinks_1214();
    CHECK(sinks.size() == 22);
    CHECK(sinks.front().first == 15 && sinks.front().second == 355);
    CHECK(sinks.back().first == 37 && sinks.back().second == 290);

    SinkExperts custom;
    CHECK(parse_sink_table("15:355;29:18/243;35:282/316/364", 40, 384, custom));
    CHECK(custom.size() == 6);
    CHECK(!parse_sink_table("40:1", 40, 384, custom));
    CHECK(!parse_sink_table("15:384", 40, 384, custom));
    CHECK(!parse_sink_table("bad", 40, 384, custom));

    std::vector<float> b35(384, 0.25f);
    CHECK(mask_sink_layer_bias(b35, 35, sinks) == 3);
    CHECK(b35[282] == kSinkMaskedBias && b35[316] == kSinkMaskedBias && b35[364] == kSinkMaskedBias);
    CHECK(std::fabs(b35[0] - 0.25f) < 1e-7f);

    std::vector<float> b0(384, 0.25f);
    CHECK(mask_sink_layer_bias(b0, 0, sinks) == 0);
    CHECK(std::fabs(b0[0] - 0.25f) < 1e-7f);

    std::printf("ds4_s71_sink_guard_test: PASS\n");
    return 0;
}
