// Cleanroom unit tests for Wave S17 VRAM reclaim, DSpark Q5_K quantizer, HiSparse accounting/evict guard,
// TP-group consensus hot-KV capacity, DS4_WIN_TP_SHARE_MASK, and DS4_YOCO_2PASS=2 split. Zero GPU required.

#include "ds4_kv_subarena.hpp"
#include "ds4_vram_s17.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {

int g_fail = 0;

#define EXPECT_TRUE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fail; \
    } \
} while (0)

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

void test_q5k_scale_pack_roundtrip() {
    uint8_t sc[8], m[8], packed[12];
    for (int seed = 0; seed < 256; ++seed) {
        for (int j = 0; j < 8; ++j) {
            sc[j] = (uint8_t) ((seed * 13 + j * 9) & 63);
            m[j] = (uint8_t) ((seed * 29 + j * 17 + 5) & 63);
        }
        strata::ds4::vram_s17::pack_q5k_scales(sc, m, packed);
        for (int j = 0; j < 8; ++j) {
            int usc = -1, um = -1;
            strata::ds4::vram_s17::unpack_q5k_scales(packed, j, usc, um);
            EXPECT_TRUE(usc == (int) sc[j]);
            EXPECT_TRUE(um == (int) m[j]);
        }
    }
    // Exhaustive corner values (0 and 63) across all 8 sub-blocks
    const uint8_t corners[2] = {0u, 63u};
    for (int mask = 0; mask < 256; ++mask) {
        for (int j = 0; j < 8; ++j) {
            sc[j] = corners[(mask >> j) & 1];
            m[j] = corners[((mask ^ 0xaa) >> j) & 1];
        }
        strata::ds4::vram_s17::pack_q5k_scales(sc, m, packed);
        for (int j = 0; j < 8; ++j) {
            int usc = -1, um = -1;
            strata::ds4::vram_s17::unpack_q5k_scales(packed, j, usc, um);
            EXPECT_TRUE(usc == (int) sc[j]);
            EXPECT_TRUE(um == (int) m[j]);
        }
    }
}

void test_q5k_quant_accuracy_edges_and_determinism() {
    using namespace strata::ds4::vram_s17;
    EXPECT_TRUE(dspark_q5k_eligible("mtp.0.main_proj", "BF16", 15360));
    EXPECT_TRUE(dspark_q5k_eligible("mtp.2.ffn.shared_experts.w2", "BF16", 2304));
    EXPECT_TRUE(!dspark_q5k_eligible("layers.0.attn.wq_a", "BF16", 5120));
    EXPECT_TRUE(!dspark_q5k_eligible("mtp.0.attn.wq_a", "Q8_0", 5120));
    EXPECT_TRUE(!dspark_q5k_eligible("mtp.0.attn.wq_a", "BF16", 200));
    EXPECT_TRUE(q5_k_matrix_bytes(5120, 15360) == (size_t) 5120 * 60u * 176u);

    // Pseudo-Gaussian matrix (16 rows x 1024 cols -> 64 blocks; test SQNR >= 27 dB & cos >= 0.999)
    const int n = 16, k = 1024;
    std::vector<uint16_t> bf16((size_t) n * k);
    std::vector<float> ref((size_t) n * k);
    uint64_t rng = 0x123456789abcdef0ULL;
    auto next_u = [&]() -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (float) ((rng >> 40) & 0xffffffu) / 16777216.0f;
    };
    for (size_t i = 0; i < ref.size(); ++i) {
        // Approximate Gaussian via sum of 6 uniforms - 3
        float g = (next_u() + next_u() + next_u() + next_u() + next_u() + next_u() - 3.0f) * 0.04f;
        bf16[i] = f32_to_bf16(g);
        ref[i] = strata::ds4::vram_s16::bf16_to_f32_val(bf16[i]);
    }
    std::vector<uint8_t> q5;
    EXPECT_TRUE(quantize_bf16_matrix_q5_k(bf16.data(), n, k, q5, 1));
    EXPECT_TRUE(q5.size() == q5_k_matrix_bytes(n, k));

    double sig2 = 0.0, err2 = 0.0, dot = 0.0, n2 = 0.0;
    std::vector<float> row_out((size_t) k);
    const size_t rb = q5_k_matrix_bytes(1, k);
    for (int r = 0; r < n; ++r) {
        dequantize_q5_k_row(q5.data() + (size_t) r * rb, k, row_out.data());
        for (int c = 0; c < k; ++c) {
            const double a = ref[(size_t) r * k + c];
            const double b = row_out[(size_t) c];
            sig2 += a * a;
            err2 += (a - b) * (a - b);
            dot += a * b;
            n2 += b * b;
        }
    }
    const double sqnr_db = 10.0 * std::log10(sig2 / (err2 + 1e-30));
    const double cos_sim = dot / std::sqrt((sig2 + 1e-30) * (n2 + 1e-30));
    EXPECT_TRUE(sqnr_db >= 27.0);
    EXPECT_TRUE(cos_sim >= 0.999);

    // Edge cases: all-zero, all-positive, all-negative, NaN/Inf sanitized
    std::vector<uint16_t> edges(4 * 256, 0);
    for (int i = 0; i < 256; ++i) edges[256 + i] = f32_to_bf16(1.0f + 0.005f * (float) i);      // all positive
    for (int i = 0; i < 256; ++i) edges[512 + i] = f32_to_bf16(-2.5f - 0.005f * (float) i);     // all negative
    edges[768 + 0] = 0x7fc0u;  // NaN
    edges[768 + 1] = 0x7f80u;  // +Inf
    edges[768 + 2] = 0xff80u;  // -Inf
    edges[768 + 3] = f32_to_bf16(0.25f);
    std::vector<uint8_t> qe;
    EXPECT_TRUE(quantize_bf16_matrix_q5_k(edges.data(), 4, 256, qe, 1));
    std::vector<float> out256(256);
    for (int r = 0; r < 4; ++r) {
        dequantize_q5_k_row(qe.data() + (size_t) r * kQ5kBlockBytes, 256, out256.data());
        for (int c = 0; c < 256; ++c) EXPECT_TRUE(std::isfinite(out256[(size_t) c]));
    }
    for (int c = 0; c < 256; ++c) EXPECT_TRUE(out256[(size_t) c] == out256[(size_t) c]);
    // All-zero block stays exact 0
    dequantize_q5_k_row(qe.data(), 256, out256.data());
    for (int c = 0; c < 256; ++c) EXPECT_TRUE(out256[(size_t) c] == 0.0f);

    // Multi-threaded determinism: >= 4096 blocks (1024 rows x 1024 cols = 4096 blocks)
    const int mn = 1024, mk = 1024;
    std::vector<uint16_t> big((size_t) mn * mk);
    for (size_t i = 0; i < big.size(); ++i) big[i] = f32_to_bf16(0.03f * (float) ((int) (i % 61) - 30));
    std::vector<uint8_t> q_t1, q_t4;
    EXPECT_TRUE(quantize_bf16_matrix_q5_k(big.data(), mn, mk, q_t1, 1));
    EXPECT_TRUE(quantize_bf16_matrix_q5_k(big.data(), mn, mk, q_t4, 4));
    EXPECT_TRUE(q_t1 == q_t4);
}

void test_hisparse_subarena_and_shared_pfx_simulation() {
    using namespace strata::ds4;
    using namespace strata::ds4::vram_s17;

    constexpr size_t kGran = 2u << 20;  // 2 MiB
    // Simulate a HiSparse device pool: total = 90 chunks, ik_reserved = 70 chunks, cKV budget = 20 chunks
    // (models a realistic S17 GPU with HS=65536 and 1M ik reserve across 4 sources).
    size_t free_chunks = 90;
    const size_t ik_reserved = 70;
    uint64_t next_handle = 1;
    std::unordered_map<uint64_t, uint32_t> ik_ref;
    SubChunkArena ckv_arena, ik_arena;

    auto ik_inc = [&](uint64_t h) { ++ik_ref[h]; };
    auto ik_dec = [&](uint64_t h) {
        auto it = ik_ref.find(h);
        if (it != ik_ref.end()) {
            if (it->second <= 1u) ik_ref.erase(it);
            else --(it->second);
        }
    };

    // Scenario A: par128_short (128 slots allocating small c_KV + ik sub-blocks)
    struct SlotSub { int cp = -1, cs = -1, ip = -1, is = -1; };
    std::vector<SlotSub> slots(128);
    for (int s = 0; s < 128; ++s) {
        // Allocate 32 KiB c_KV (cls=1 -> 64 slots/page -> 2 pages total)
        uint64_t va = 0;
        if (!ckv_arena.try_alloc_existing(1, slots[(size_t) s].cp, slots[(size_t) s].cs, va)) {
            EXPECT_TRUE(hisparse_can_take_mixed(free_chunks, 1u, 0u, ik_reserved, ik_ref.size()));
            --free_chunks;
            const uint64_t h = next_handle++;
            EXPECT_TRUE(ckv_arena.add_page(1, kGran, 0x10000000ULL + h * kGran, h, slots[(size_t) s].cp, slots[(size_t) s].cs, va));
        }
        // Allocate 16 KiB ik (cls=0 -> 128 slots/page -> 1 page total, tracked in ik_ref!)
        if (!ik_arena.try_alloc_existing(0, slots[(size_t) s].ip, slots[(size_t) s].is, va)) {
            EXPECT_TRUE(hisparse_can_take_mixed(free_chunks, 1u, 1u, ik_reserved, ik_ref.size()));
            --free_chunks;
            const uint64_t h = next_handle++;
            ik_inc(h);
            EXPECT_TRUE(ik_arena.add_page(0, kGran, 0x20000000ULL + h * kGran, h, slots[(size_t) s].ip, slots[(size_t) s].is, va));
        }
    }
    // Separate arenas: c_KV took 2 pages, ik took 1 page, ik_ref.size() == 1 (NOT 0!)
    EXPECT_TRUE(ckv_arena.alive_pages() == 2u);
    EXPECT_TRUE(ik_arena.alive_pages() == 1u);
    EXPECT_TRUE(ik_ref.size() == 1u);
    EXPECT_TRUE(free_chunks == 87u);

    // Scenario B: SharedKvPrefix packing a 27K prompt across 4 sources (3x ratio=2, 1x ratio=1)
    std::vector<size_t> req_bytes = {
        13824u * 288u, 13824u * 80u,
        13824u * 288u, 13824u * 80u,
        13824u * 288u, 13824u * 80u,
        27648u * 288u, 27648u * 80u
    };
    std::vector<size_t> offs;
    size_t need_chunks = 0;
    const size_t va_b = pack_prefix_layout(req_bytes, kGran, offs, need_chunks);
    EXPECT_TRUE(va_b == need_chunks * kGran && need_chunks > 0u);
    std::vector<uint8_t> chunk_is_ik;
    const size_t need_ik = hisparse_shared_pfx_ik_chunks(req_bytes, offs, need_chunks, kGran, chunk_is_ik);
    EXPECT_TRUE(need_ik > 0u && need_ik < need_chunks);
    EXPECT_TRUE(hisparse_can_take_mixed(free_chunks, need_chunks, need_ik, ik_reserved, ik_ref.size()));

    std::vector<uint64_t> pfx_chunks, pfx_ik_chunks;
    for (size_t ci = 0; ci < need_chunks; ++ci) {
        --free_chunks;
        const uint64_t h = next_handle++;
        pfx_chunks.push_back(h);
        if (chunk_is_ik[ci] != 0u) {
            pfx_ik_chunks.push_back(h);
            ik_inc(h);
        }
    }
    EXPECT_TRUE(ik_ref.size() == 1u + need_ik);

    // Scenario C: Spilling ONLY c_KV slots cleanly drains ALL c_KV sub-arena pages without touching ik_arena!
    for (int s = 0; s < 128; ++s) {
        uint64_t fva = 0, fh = 0;
        if (ckv_arena.free_slot(slots[(size_t) s].cp, slots[(size_t) s].cs, fva, fh)) {
            ++free_chunks;
        }
        slots[(size_t) s].cp = -1;
    }
    EXPECT_TRUE(ckv_arena.alive_pages() == 0u);
    EXPECT_TRUE(ik_arena.alive_pages() == 1u);
    EXPECT_TRUE(ik_ref.size() == 1u + need_ik);

    // Scenario D: Verify 1M ik reserve protection — c_KV cannot invade remaining ik_need!
    const size_t ik_need_now = ik_reserved - ik_ref.size();
    EXPECT_TRUE(hisparse_can_take_mixed(ik_need_now + 1u, 1u, 0u, ik_reserved, ik_ref.size()));
    EXPECT_TRUE(!hisparse_can_take_mixed(ik_need_now, 1u, 0u, ik_reserved, ik_ref.size()));
    // But ik ITSELF can always claim its own reserved chunks down to free == 1!
    EXPECT_TRUE(hisparse_can_take_mixed(ik_need_now, 1u, 1u, ik_reserved, ik_ref.size()));
    EXPECT_TRUE(hisparse_can_take_mixed(1u, 1u, 1u, ik_reserved, ik_ref.size()));
    EXPECT_TRUE(!hisparse_can_take_mixed(0u, 1u, 1u, ik_reserved, ik_ref.size()));

    // Release SharedKvPrefix + ik_arena -> exact conservation (ik_ref == 0, free_chunks == 90)
    for (uint64_t h : pfx_ik_chunks) ik_dec(h);
    free_chunks += pfx_chunks.size();
    for (int s = 0; s < 128; ++s) {
        uint64_t fva = 0, fh = 0;
        if (ik_arena.free_slot(slots[(size_t) s].ip, slots[(size_t) s].is, fva, fh)) {
            ik_dec(fh);
            ++free_chunks;
        }
    }
    EXPECT_TRUE(ik_arena.alive_pages() == 0u);
    EXPECT_TRUE(ik_ref.empty());
    EXPECT_TRUE(free_chunks == 90u);
}

void test_evict_guard_and_tp_consensus() {
    using namespace strata::ds4::vram_s17;

    // 1. Adversarial zero-progress eviction loop: same victim returned forever must terminate in 1 step!
    HiSparseEvictGuard g1(128);
    EXPECT_TRUE(g1.allow(5, true));
    EXPECT_TRUE(!g1.allow(5, true));  // immediate break on repeated victim!
    // Same slot allowed once for full-spill fallback if needed, then blocked forever:
    EXPECT_TRUE(g1.allow(5, false));
    EXPECT_TRUE(!g1.allow(5, false));

    // 2. Ping-pong victims (A, B, A, B) terminate immediately on repeat
    HiSparseEvictGuard g2(16);
    EXPECT_TRUE(g2.allow(1, true));
    EXPECT_TRUE(g2.allow(2, true));
    EXPECT_TRUE(!g2.allow(1, true));

    // 3. Draining a 16-slot sub-arena page across 16 distinct victims succeeds cleanly
    HiSparseEvictGuard g3(16);
    for (int v = 0; v < 16; ++v) EXPECT_TRUE(g3.allow(v, true));
    EXPECT_TRUE(!g3.allow(0, true));

    // 4. TP-group consensus hot-KV capacity guard (1CatRT#2193)
    {
        // Asymmetric rank caps with tp_idx0 (rank 0 holds ik=40, rank 1 holds ik=0)
        std::vector<size_t> tot = {70, 20};
        std::vector<size_t> ik = {40, 0};
        size_t min_ckv = 999;
        EXPECT_TRUE(hisparse_tp_consensus_budget(tot, ik, min_ckv));
        EXPECT_TRUE(min_ckv == 20u);
        EXPECT_TRUE(tot[0] == 60u);  // 40 ik + 20 cKV
        EXPECT_TRUE(tot[1] == 20u);  // 0 ik + 20 cKV
    }
    {
        // Symmetric balanced ranks -> no clamping needed
        std::vector<size_t> tot = {65, 25};
        std::vector<size_t> ik = {40, 0};
        size_t min_ckv = 0;
        EXPECT_TRUE(!hisparse_tp_consensus_budget(tot, ik, min_ckv));
        EXPECT_TRUE(min_ckv == 25u);
        EXPECT_TRUE(tot[0] == 65u && tot[1] == 25u);
    }
    {
        // Single active rank (DS4_KV_TP_SHARE=1 slave omitted) -> no-op
        std::vector<size_t> tot = {65};
        std::vector<size_t> ik = {40};
        size_t min_ckv = 0;
        EXPECT_TRUE(!hisparse_tp_consensus_budget(tot, ik, min_ckv));
        EXPECT_TRUE(tot[0] == 65u);
    }
}

void test_win_tp_share_mask_and_s3_asym_split() {
    using namespace strata::ds4::vram_s17;

    // Mask unset -> falls back to global flag
    EXPECT_TRUE(!win_tp_share_grp_enabled(2, false, false, 0u));
    EXPECT_TRUE(win_tp_share_grp_enabled(0, true, false, 0u));
    EXPECT_TRUE(win_tp_share_grp_enabled(2, true, false, 0u));

    // Explicit mask=0x4 (Pair 2 only) overrides global flag
    EXPECT_TRUE(!win_tp_share_grp_enabled(0, true, true, 0x4u));
    EXPECT_TRUE(!win_tp_share_grp_enabled(1, true, true, 0x4u));
    EXPECT_TRUE(win_tp_share_grp_enabled(2, false, true, 0x4u));
    EXPECT_TRUE(!win_tp_share_grp_enabled(3, true, true, 0x4u));
    EXPECT_TRUE(!win_tp_share_grp_enabled(-1, true, true, 0xffu));
    EXPECT_TRUE(!win_tp_share_grp_enabled(64, true, true, 0xffu));

    // DS4_YOCO_2PASS=2 asymmetric S3-DSpark 2-pass split verification
    std::vector<int> grps;
    EXPECT_TRUE(!s3_asym_2pass_split(4, 40, 20, 0, grps));
    EXPECT_TRUE(s3_asym_2pass_split(4, 40, 20, 3, grps));
    EXPECT_TRUE(grps.size() == 40u);
    EXPECT_TRUE(format_split_runs(grps) == "5@3,5@1,4@0,10@2,6@0,1@2,6@1,3@3");

    // Verify per-group totals, pre-YOCO counts, and max_passes <= 2
    int tot[4] = {}, pre[4] = {}, visits[4] = {};
    for (int il = 0; il < 40; ++il) {
        const int g = grps[(size_t) il];
        EXPECT_TRUE(g >= 0 && g < 4);
        ++tot[g];
        if (il <= 20) ++pre[g];
        if (il == 0 || grps[(size_t) (il - 1)] != g) ++visits[g];
    }
    EXPECT_TRUE(tot[0] == 10 && tot[1] == 11 && tot[2] == 11 && tot[3] == 8);
    EXPECT_TRUE(pre[0] == 4 && pre[1] == 5 && pre[2] == 7 && pre[3] == 5);
    for (int g = 0; g < 4; ++g) EXPECT_TRUE(visits[g] == 2);
    EXPECT_TRUE(grps[39] == 3);  // ends on G3 == DSpark & lm_head
}

}   // namespace

int main() {
    test_q5k_scale_pack_roundtrip();
    test_q5k_quant_accuracy_edges_and_determinism();
    test_hisparse_subarena_and_shared_pfx_simulation();
    test_evict_guard_and_tp_consensus();
    test_win_tp_share_mask_and_s3_asym_split();
    if (g_fail == 0) {
        std::printf("ds4_vram_s17_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "ds4_vram_s17_test: %d FAILED\n", g_fail);
    return 1;
}
