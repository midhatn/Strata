// Wave S59 pure-CPU unit test:
//   1. Pair-0 reverse MTP asymmetry (`DS4_PAIR0_MTP_ON_RANK1=1`): trunk GPU0>=55.6%, MTP GPU1=66.7% + 2:6 heads!
//   2. L39 FFN/MoE tail-row slice (`DS4_L39_FFN_SLICE=1`): exact trailing keep rows for DSpark vs no-DSpark.
#include "ds4_pipe_s17.cuh"
#include "ds4_s59_l39_slice.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s17;
    using namespace strata::ds4::s59;

    // 1. Pair-0 MTP reverse FFN (768 on GPU0 / 1536 on GPU1) & 2:6 heads (16/48)
    int o0 = -1, n0 = -1, o1 = -1, n1 = -1;
    CHECK(pair0_asym_ffn_slice(2304, 2, 0, 0, 256, 1, o0, n0, 40, true, true), "MTP m=0 ok");
    CHECK(pair0_asym_ffn_slice(2304, 2, 0, 1, 256, 1, o1, n1, 40, true, true), "MTP m=1 ok");
    CHECK(o0 == 0 && n0 == 768 && o1 == 768 && n1 == 1536, "MTP reversed 768/1536 onto GPU1");
    CHECK(pair0_asym_og0(8, 2, 0, true, 1, true) == 2, "MTP reversed 2:6 (16:48 heads) onto GPU1");
    CHECK(pair0_asym_og0(8, 2, 0, false, 1, true) == 5, "Trunk stays 5:3 (40:24 heads) onto GPU0");

    // 2. L39 FFN/MoE tail-row slice
    CHECK(l39_ffn_keep_rows(39, 40, false, false, 3, 255, 128) == 128, "L39 cone 255 -> 128 with DSpark");
    CHECK(l39_ffn_keep_rows(39, 40, false, false, 3, 2048, 128) == 128, "L39 non-cone 2048 -> 128 with DSpark");
    CHECK(l39_ffn_keep_rows(39, 40, false, false, 0, 255, 128) == 1, "L39 -> 1 without DSpark");
    CHECK(l39_ffn_keep_rows(38, 40, false, false, 3, 382, 128) == 382, "L38 untouched");
    CHECK(l39_ffn_keep_rows(39, 40, false, true,  3, 255, 128) == 255, "logits_all untouched");
    CHECK(l39_ffn_keep_rows(39, 40, false, false, 3, 64,  128) == 64,  "T<=128 untouched");

    if (g_fail == 0) {
        std::printf("ds4_s59_pair0_mtp_l39_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
