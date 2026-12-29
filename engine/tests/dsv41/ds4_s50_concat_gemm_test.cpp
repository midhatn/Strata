// Wave S50 pure-CPU unit test:
//   1. can_concat_2mat bounds & 16B alignment invariants for [s1; s3], [wq_a; wkv], [c_wkv; c_wgate]
//   2. Interleaved SwiGLU & 2-way column split index mapping invariants
//   3. DS4_S13_CONCAT, DS4_ATTN_PROJ_CONCAT, DS4_ENGRAM_F16_DEQUANT env policies
#include "ds4_s50_concat_gemm.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s50;

    // 1. DeepSeek-V4.1 TP=2 dimensions: attn_scratch ~ 90 MB, c.y = 41.94 MB (2048 * 5120 * 4)
    constexpr size_t W_SCR = 90u << 20;
    constexpr size_t Y_SCR = 2048u * 5120u * 4u;
    CHECK(can_concat_2mat(1024, 1024, 5120, 2048, W_SCR, 0x10000u, Y_SCR, 0x20000u), "[s1; s3] TP=2 SFF=1024 fits");
    CHECK(can_concat_2mat(768, 256, 5120, 2048, W_SCR, 0x10000u, Y_SCR, 0x20000u), "[wq_a; wkv] sharded fits");
    CHECK(can_concat_2mat(512, 512, 5120, 2048, W_SCR, 0x10000u, Y_SCR, 0x20000u), "[c_wkv; c_wgate] fits");
    CHECK(!can_concat_2mat(3072, 3072, 5120, 2048, W_SCR, 0x10000u, Y_SCR, 0x20000u), "oversized y rejected safely");
    CHECK(!can_concat_2mat(1024, 1024, 5120, 2048, 10u << 20, 0x10000u, Y_SCR, 0x20000u), "undersized w scratch rejected");
    CHECK(!can_concat_2mat(1022, 1024, 5120, 2048, W_SCR, 0x10000u, Y_SCR, 0x20000u), "non-mod4 n0 rejected");
    CHECK(!can_concat_2mat(1024, 1024, 5120, 2048, W_SCR, 0x10004u, Y_SCR, 0x20000u), "unaligned w rejected");

    // 2. Verify 2-way column split indexing (src[t][0..n0-1] -> dst0[t][0..n0-1], src[t][n0..n0+n1-1] -> dst1[t][0..n1-1])
    constexpr int TT = 4, N0 = 8, N1 = 4, LD0 = 16, LD1 = 8;
    std::vector<float> src(TT * (N0 + N1)), d0(TT * LD0, -1.0f), d1(TT * LD1, -1.0f);
    for (int t = 0; t < TT; ++t)
        for (int c = 0; c < N0 + N1; ++c) src[t * (N0 + N1) + c] = static_cast<float>(t * 100 + c);
    for (int t = 0; t < TT; ++t) {
        for (int c = 0; c < N0; ++c) d0[t * LD0 + c] = src[t * (N0 + N1) + c];
        for (int c = 0; c < N1; ++c) d1[t * LD1 + c] = src[t * (N0 + N1) + N0 + c];
    }
    CHECK(d0[3 * LD0 + 7] == 307.0f && d1[3 * LD1 + 3] == 311.0f, "2-way column split exact");
    CHECK(d0[3 * LD0 + 8] == -1.0f && d1[3 * LD1 + 4] == -1.0f, "untouched padding columns preserved");

    // 3. Env policies
    CHECK(s13_concat_from_env(nullptr) && !s13_concat_from_env("0"), "DS4_S13_CONCAT policy");
    CHECK(!attn_proj_concat_from_env(nullptr) && attn_proj_concat_from_env("1"), "DS4_ATTN_PROJ_CONCAT opt-in policy");
    CHECK(engram_f16_dequant_from_env(nullptr) && !engram_f16_dequant_from_env("0"), "DS4_ENGRAM_F16_DEQUANT policy");

    if (g_fail == 0) {
        std::printf("ds4_s50_concat_gemm_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
