// SPDX-License-Identifier: Apache-2.0
#include "ds4_s71_dspark_keep.hpp"
#include "ds4_slotmeta.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

using namespace strata::ds4::s71;

static void test_dspark_keep_parse_and_plan() {
    std::string path;
    std::vector<int> ks;
    CHECK(parse_dspark_keep_spec("/tmp/counts.txt:112,80,48", path, ks));
    CHECK(path == "/tmp/counts.txt");
    CHECK(ks.size() == 3 && ks[0] == 112 && ks[1] == 80 && ks[2] == 48);

    CHECK(parse_dspark_keep_spec("C:\\profiles\\counts.txt:96,64,32", path, ks));
    CHECK(path == "C:\\profiles\\counts.txt");
    CHECK(ks.size() == 3 && ks[0] == 96 && ks[1] == 64 && ks[2] == 32);

    CHECK(!parse_dspark_keep_spec("no_colon_here", path, ks));
    CHECK(!parse_dspark_keep_spec("/tmp/counts.txt:0,10,10", path, ks));
    CHECK(!parse_dspark_keep_spec(":10,10,10", path, ks));

    std::vector<std::vector<uint64_t>> counts = {
        {10, 0, 50, 5, 100, 0, 20, 15},
        {0, 0, 200, 0, 100, 0, 50, 50},
        {0, 500, 0, 0, 0, 0, 0, 500},
    };
    DSparkKeepPlan plan;
    std::string err;
    CHECK(build_dspark_keep_plan_from_counts(counts, {5, 4, 3}, 3, 8, 3, plan, err));
    CHECK(plan.active);
    CHECK(plan.stages.size() == 3);
    CHECK(plan.stages[0].keep_n == 5);
    CHECK(plan.stages[0].keep_mask[4] == 1 && plan.stages[0].keep_mask[2] == 1 &&
          plan.stages[0].keep_mask[6] == 1 && plan.stages[0].keep_mask[7] == 1 &&
          plan.stages[0].keep_mask[0] == 1);
    CHECK(plan.stages[0].keep_mask[1] == 0 && plan.stages[0].keep_mask[3] == 0 &&
          plan.stages[0].keep_mask[5] == 0);
    CHECK(std::fabs(plan.stages[0].kept_mass - 0.975) < 1e-6);

    CHECK(plan.stages[2].keep_n == 3);
    CHECK(plan.stages[2].keep_mask[1] == 1 && plan.stages[2].keep_mask[7] == 1 &&
          plan.stages[2].keep_mask[0] == 1);
    CHECK(std::fabs(plan.stages[2].kept_mass - 1.0) < 1e-6);

    std::vector<float> bias = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    const int masked = apply_dspark_prune_bias(bias, plan.stages[0]);
    CHECK(masked == 3);
    CHECK(bias[1] == kPrunedRouterBias && bias[3] == kPrunedRouterBias && bias[5] == kPrunedRouterBias);
    CHECK(std::fabs(bias[4] - 0.5f) < 1e-7f && std::fabs(bias[0] - 0.1f) < 1e-7f);

    CHECK(build_dspark_keep_plan_from_counts(counts, {1, 2, 1}, 3, 8, 3, plan, err));
    CHECK(plan.stages[0].keep_n == 3 && plan.stages[1].keep_n == 3 && plan.stages[2].keep_n == 3);
}

static void test_slotmeta_v3_pictures() {
    namespace sm = strata::ds4::slotmeta;
    const auto tmp = std::filesystem::temp_directory_path() / "ds4_s71_slotmeta_v3.meta";
    const std::string id = "model-id-s71";
    const std::vector<int32_t> toks = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const std::vector<int64_t> cks = {5, 10};
    const std::vector<sm::Pic> pics = {{2, 0xdeadbeef12345678ull, 3}};

    CHECK(sm::write(tmp.string(), id, toks, 4096, cks, pics));
    std::vector<int32_t> rtoks;
    uint64_t rbytes = 0;
    std::vector<int64_t> rcks;
    std::vector<sm::Pic> rpics;
    CHECK(sm::read(tmp.string(), id, 1024, rtoks, rbytes, rcks, &rpics));
    CHECK(rtoks == toks && rbytes == 4096 && rcks == cks);
    CHECK(rpics.size() == 1 && rpics[0].start == 2 && rpics[0].hash == 0xdeadbeef12345678ull && rpics[0].len == 3);

    std::vector<int> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    std::vector<sm::Cand> cands = {{&toks, &cks, &pics}};
    size_t len = 0;
    CHECK(sm::pick(cands, prompt, 0, &len, pics) == 0 && len == 10);

    const std::vector<sm::Pic> bad_pics = {{2, 0x1111111111111111ull, 3}};
    len = 0;
    CHECK(sm::pick(cands, prompt, 0, &len, bad_pics) == SIZE_MAX);

    std::error_code ec;
    std::filesystem::remove(tmp, ec);
}

int main() {
    test_dspark_keep_parse_and_plan();
    test_slotmeta_v3_pictures();
    std::printf("ds4_s71_dspark_keep_test: PASS\n");
    return 0;
}
