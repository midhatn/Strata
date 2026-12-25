#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "ds4_vram_s16.cuh"

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                     \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

using namespace strata::ds4::vram_s16;

static uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

static void test_q8_0_quant_roundtrip() {
    const int n_rows = 8;
    const int k_cols = 256;
    std::vector<uint16_t> bf16((size_t) n_rows * k_cols);
    for (int r = 0; r < n_rows; ++r) {
        for (int c = 0; c < k_cols; ++c) {
            float v = 0.0f;
            if (r == 0) {
                v = 0.0f;  // all-zero row edge case
            } else if (r == 1) {
                v = ((c & 1) ? 1.0f : -1.0f) * (0.01f * (float) ((c % 32) + 1));
            } else {
                const float x = std::sin((float) (r * 131 + c * 17) * 0.037f);
                v = x * (0.05f * (float) r);
            }
            bf16[(size_t) r * k_cols + c] = f32_to_bf16_bits(v);
        }
    }
    CHECK(dspark_q8_eligible("mtp.0.attn.wq_b", "BF16", 1280));
    CHECK(dspark_q8_eligible("mtp.0.main_proj", "BF16", 15360));
    CHECK(!dspark_q8_eligible("layers.0.attn.wq_b", "BF16", 1280));
    CHECK(!dspark_q8_eligible("mtp.0.attn.wq_b", "Q8_0", 1280));
    CHECK(!dspark_q8_eligible("mtp.0.attn.wq_b", "BF16", 30));
    CHECK(q8_0_matrix_bytes(n_rows, k_cols) == (size_t) n_rows * (size_t) (k_cols / 32) * 34u);

    std::vector<uint8_t> q8;
    CHECK(quantize_bf16_matrix_q8_0(bf16.data(), n_rows, k_cols, q8));
    CHECK(q8.size() == q8_0_matrix_bytes(n_rows, k_cols));

    // Verify 0-error on all-zero row and tiny relative L2 error (< 0.008) on all non-zero rows.
    std::vector<float> dec(k_cols);
    for (int r = 0; r < n_rows; ++r) {
        dequantize_q8_0_row(q8.data() + (size_t) r * (k_cols / 32) * 34u, k_cols, dec.data());
        double num = 0.0, den = 0.0;
        for (int c = 0; c < k_cols; ++c) {
            const float ref = bf16_to_f32_val(bf16[(size_t) r * k_cols + c]);
            const double diff = (double) dec[c] - (double) ref;
            num += diff * diff;
            den += (double) ref * (double) ref;
        }
        if (r == 0) {
            CHECK(num == 0.0);
        } else {
            const double rel_l2 = std::sqrt(num / den);
            CHECK(rel_l2 < 0.008);
        }
    }
}

static void test_hisparse_budget_and_protection() {
    const size_t gran = 2u << 20;
    const size_t ckv_rb = 288u;
    const size_t ik_rb = 80u;
    const int64_t cap_1m = 1048576;

    CHECK(clamp_hisparse_ckv_toks(0, cap_1m) == 0);
    CHECK(clamp_hisparse_ckv_toks(8192, cap_1m) == 16384);
    CHECK(clamp_hisparse_ckv_toks(32768, cap_1m) == 32768);
    CHECK(clamp_hisparse_ckv_toks(2097152, cap_1m) == cap_1m);

    // Ratio=1 (L20) with HiSparse 32K cKV + full 1M ik:
    size_t c_ch = 0, i_ch = 0;
    hisparse_src_chunks(cap_1m, 32768, 1, cap_1m, ckv_rb, ik_rb, gran, true, true, c_ch, i_ch);
    CHECK(c_ch == 5u);   // 32769 * 288 = 9.0003 MiB -> 5 chunks (10 MiB) vs 144 chunks (288 MiB)!
    CHECK(i_ch == 40u);  // 1048576 * 80 = 80.00 MiB -> 40 chunks (80 MiB), 100% 1M ik preserved!

    // Ratio=2 (L2/L8/L14) with HiSparse 32K cKV + full 1M ik:
    hisparse_src_chunks(cap_1m, 32768, 2, cap_1m / 2, ckv_rb, ik_rb, gran, true, true, c_ch, i_ch);
    CHECK(c_ch == 3u);   // 16385 * 288 = 4.5003 MiB -> 3 chunks (6 MiB) vs 72 chunks (144 MiB)!
    CHECK(i_ch == 20u);  // 524288 * 80 = 40.00 MiB -> 20 chunks (40 MiB)!

    // Disabled HiSparse (0) keeps full 1M cKV (144 chunks) + 1M ik (40 chunks):
    hisparse_src_chunks(cap_1m, 0, 1, cap_1m, ckv_rb, ik_rb, gran, true, true, c_ch, i_ch);
    CHECK(c_ch == 144u);
    CHECK(i_ch == 40u);

    // Protected ik reserve check: c_KV MUST NOT invade ik_reserved_chunks - ik_mapped_chunks.
    CHECK(hisparse_ckv_can_take_chunk(/*free=*/46, /*ik_res=*/41, /*ik_map=*/0));
    CHECK(!hisparse_ckv_can_take_chunk(/*free=*/41, /*ik_res=*/41, /*ik_map=*/0));
    CHECK(hisparse_ckv_can_take_chunk(/*free=*/41, /*ik_res=*/41, /*ik_map=*/1));
    CHECK(!hisparse_ckv_can_take_chunk(/*free=*/10, /*ik_res=*/41, /*ik_map=*/31));
    CHECK(hisparse_ckv_can_take_chunk(/*free=*/1, /*ik_res=*/41, /*ik_map=*/41));
}

static void test_fused_slice_and_2m_align() {
    const auto s0 = make_fused_wqa_wkv_spec(0, 2, true, 1280, true, 512);
    const auto s1 = make_fused_wqa_wkv_spec(1, 2, true, 1280, true, 512);
    CHECK(s0.wqa_off == 0 && s0.wqa_len == 640 && s0.wqa_stride == 1280);
    CHECK(s1.wqa_off == 640 && s1.wqa_len == 640 && s1.wqa_stride == 1280);
    CHECK(s0.wkv_off == 0 && s0.wkv_len == 256 && s0.wkv_stride == 512);
    CHECK(s1.wkv_off == 256 && s1.wkv_len == 256 && s1.wkv_stride == 512);

    const auto s_only_wkv = make_fused_wqa_wkv_spec(1, 2, false, 1280, true, 512);
    CHECK(s_only_wkv.wqa_len == 0 && s_only_wkv.wkv_off == 256 && s_only_wkv.wkv_len == 256);

    CHECK(align_up_2m(0) == 0);
    CHECK(align_up_2m(1) == kHuge2M);
    CHECK(align_up_2m(kHuge2M) == kHuge2M);
    CHECK(align_up_2m(kHuge2M + 256) == 2u * kHuge2M);
}

int main() {
    test_q8_0_quant_roundtrip();
    test_hisparse_budget_and_protection();
    test_fused_slice_and_2m_align();
    std::printf("ds4_vram_s16_test: ALL PASS\n");
    return 0;
}
