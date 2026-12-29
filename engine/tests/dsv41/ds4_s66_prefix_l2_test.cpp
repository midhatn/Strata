// Wave S66 Track A pure-CPU unit test:
//   - Fix A1: DS4_PREFIX_INFLIGHT near-match gate & DS4_PREFIX_SPLIT suffix reuse
//   - Fix A2: DS4_L2_KEEP_PREFIX=1 SharedKvPrefix survival across L2/L3 restore
//   - Byte-level 0-ULP bit-exact verification across ratios (1, 2, 4, 8), multimodal
//     picture safety, weak-ptr registry selection, last-holder self-restore, and
//     fail-closed VMM refcount cleanup (zero GPU required).

#include "ds4_s66_prefix_l2.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);                   \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

namespace {

using namespace strata::ds4;
using namespace strata::ds4::s66;

constexpr size_t kCkvRb = 288u;
constexpr size_t kIkRb = 80u;

// Deterministic byte generator for logical row `row` and byte offset `b`.
uint8_t make_kv_byte(int64_t row, size_t b, uint32_t salt) {
    uint64_t x = (uint64_t) row * 0x9E3779B97F4A7C15ull ^ ((uint64_t) b * 0xBF58476D1CE4E5B9ull) ^ (uint64_t) salt;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    return (uint8_t) (x & 0xFFu);
}

std::vector<uint8_t> make_kv_rows(int64_t rows, size_t rb, uint32_t salt) {
    std::vector<uint8_t> buf((size_t) rows * rb);
    for (int64_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < rb; ++b) {
            buf[(size_t) r * rb + b] = make_kv_byte(r, b, salt);
        }
    }
    return buf;
}

// Reconstruct logical rows [0, total_rows) from (shared_pfx + private_sfx) at pfx_rows.
std::vector<uint8_t> read_logical_split(const std::vector<uint8_t>& pfx, const std::vector<uint8_t>& sfx,
                                        int64_t pfx_rows, int64_t total_rows, size_t rb) {
    std::vector<uint8_t> out((size_t) total_rows * rb, 0u);
    for (int64_t r = 0; r < total_rows; ++r) {
        bool in_pfx = false;
        size_t off = 0;
        split_kv_row_addr(r, pfx_rows, rb, in_pfx, off);
        const uint8_t* src = in_pfx ? (pfx.data() + off) : (sfx.data() + off);
        std::memcpy(out.data() + (size_t) r * rb, src, rb);
    }
    return out;
}

void test_inflight_near_match_gate() {
    constexpr size_t kMinPfx = 1024u;
    constexpr size_t kMinGain = 256u;
    constexpr int kMaxReadyPct = 98;

    // 1. Cold start (ready == 0): MUST still wait for any target >= min_prefix.
    CHECK(should_wait_inflight_prefix(18783u, 0u, kMinPfx, kMinGain, kMaxReadyPct),
          "cold start 18783 must wait");
    CHECK(should_wait_inflight_prefix(1024u, 0u, kMinPfx, kMinGain, kMaxReadyPct),
          "cold start exact min_prefix must wait");
    CHECK(!should_wait_inflight_prefix(1023u, 0u, kMinPfx, kMinGain, kMaxReadyPct),
          "target below min_prefix must never wait");

    // 2. Exact real-world near-match cliff cases: ready=18783 vs target=18784..18794.
    for (size_t t : {18783u, 18784u, 18785u, 18786u, 18790u, 18794u, 19000u, 19039u}) {
        CHECK(!should_wait_inflight_prefix(t, 18783u, kMinPfx, kMinGain, kMaxReadyPct),
              "near-match above 18783 must NOT stall behind leader");
    }

    // 3. Ratio cutoff: ready=18455, target=18783 => gain=328 > 256, but 18455/18783 = 98.25% >= 98% -> no wait.
    CHECK(!should_wait_inflight_prefix(18783u, 18455u, kMinPfx, kMinGain, kMaxReadyPct),
          "98.25% ready coverage must not stall behind leader");
    // Just under 98%: ready=18400, target=18783 => 97.96% < 98% and gain=383 > 256 -> waits.
    CHECK(should_wait_inflight_prefix(18783u, 18400u, kMinPfx, kMinGain, kMaxReadyPct),
          "97.96% ready coverage with >256 gain should wait");

    // 4. Genuine large sub-branch: ready=18783, target=25000 => gain=6217, 75.1% -> waits.
    CHECK(should_wait_inflight_prefix(25000u, 18783u, kMinPfx, kMinGain, kMaxReadyPct),
          "large 6K sub-branch should wait");

    // 5. Small absolute gain boundary: ready=1000, target=1256 (gain=256 <= 256) -> no wait; 1257 -> waits.
    CHECK(!should_wait_inflight_prefix(1256u, 1000u, kMinPfx, kMinGain, kMaxReadyPct),
          "gain == min_gain_tok must not wait");
    CHECK(should_wait_inflight_prefix(1257u, 1000u, kMinPfx, kMinGain, kMaxReadyPct),
          "gain == min_gain_tok + 1 below pct must wait");

    // 6. Legacy escape hatch: min_gain=0, max_ready_pct=100 restores strict target > ready.
    CHECK(should_wait_inflight_prefix(18784u, 18783u, kMinPfx, 0u, 100),
          "escape hatch min_gain=0, max_ready_pct=100 restores legacy wait");
    CHECK(!should_wait_inflight_prefix(18783u, 18783u, kMinPfx, 0u, 100),
          "escape hatch still rejects equal target == ready");

    // 7. Overflow safety on huge size_t values.
    const size_t big = (std::numeric_limits<size_t>::max() / 4u);
    CHECK(ready_covers_pct(big, big, 98), "overflow-safe equal big");
    CHECK(ready_covers_pct(big - (big / 100u), big, 98), "overflow-safe 99% >= 98%");
    CHECK(!ready_covers_pct(big - (big / 20u), big, 98), "overflow-safe 95% < 98%");
}

void test_split_prefix_reuse_plan() {
    constexpr int64_t kDelta = 2048;
    constexpr int kPct = 90;

    CHECK(plan_split_prefix_reuse(18783, 18783, kDelta, kPct) == SplitReusePlan::ExactAttach,
          "exact match -> ExactAttach");
    CHECK(plan_split_prefix_reuse(10000, 18783, kDelta, kPct) == SplitReusePlan::ExactAttach,
          "shorter match -> ExactAttach");
    CHECK(plan_split_prefix_reuse(18784, 18783, kDelta, kPct) == SplitReusePlan::ReuseWithSuffix,
          "+1 token near-match -> ReuseWithSuffix");
    CHECK(plan_split_prefix_reuse(18790, 18783, kDelta, kPct) == SplitReusePlan::ReuseWithSuffix,
          "+7 token near-match -> ReuseWithSuffix");
    CHECK(plan_split_prefix_reuse(18783 + 2048, 18783, kDelta, kPct) == SplitReusePlan::ReuseWithSuffix,
          "exact delta boundary -> ReuseWithSuffix");
    CHECK(plan_split_prefix_reuse(100000, 91000, kDelta, kPct) == SplitReusePlan::ReuseWithSuffix,
          "91% coverage beyond delta -> ReuseWithSuffix");
    CHECK(plan_split_prefix_reuse(40000, 18783, kDelta, kPct) == SplitReusePlan::PackNew,
          "40K sub-branch from 18.8K -> PackNew");
    CHECK(plan_split_prefix_reuse(18784, 0, kDelta, kPct) == SplitReusePlan::PackNew,
          "no existing shared_pfx -> PackNew");

    // Legacy escape hatch: delta=0, pct=100
    CHECK(plan_split_prefix_reuse(18784, 18783, 0, 100) == SplitReusePlan::PackNew,
          "escape hatch delta=0, pct=100 -> PackNew");
}

void test_nested_prefix_promotion_selection() {
    // Regression test for nested prefix promotion:
    //   seq 0 -> seq 1 (27 tok): seq 1 holds shared_pfx = sp_27 (pfx_pos = 27)
    //   seq 1 -> seq 2 (45371 tok): packs sp_45371, sets seq 1 exported_pfx = sp_45371 (45371)
    //   seq 1 -> seq 3..31 (45371 tok): MUST prefer sp_45371 over sp_27 -> ExactAttach (0 B, 0 chunks)!
    CHECK(is_better_split_reuse_candidate(45371, 27, 0), "first candidate 27 beats empty");
    CHECK(is_better_split_reuse_candidate(45371, 45371, 27),
          "45371 exported/registered prefix MUST beat 27-tok Smut.shared_pfx");
    CHECK(!is_better_split_reuse_candidate(45371, 27, 45371),
          "27-tok prefix must never displace 45371 exact cover");
    CHECK(is_better_split_reuse_candidate(45371, 45371, 80000),
          "tighter exact cover 45371 beats bloated 80000 cover");
    CHECK(!is_better_split_reuse_candidate(45371, 80000, 45371),
          "bloated 80000 cover must not displace exact 45371 cover");
    CHECK(is_better_split_reuse_candidate(18784, 18783, 27),
          "longer non-covering prefix 18783 beats 27 for near-match 18784");
    CHECK(!is_better_split_reuse_candidate(18784, 27, 18783),
          "shorter 27 must not displace 18783 for near-match 18784");

    // End-to-end multi-slot clone simulation: seq 1 holds sp_27 + exported sp_45371;
    // seq 2..31 all clone 45371 from seq 1 -> exactly 1 pack (seq 2) and 29 zero-copy ExactAttaches!
    struct SimSlot {
        int id = 0;
        int64_t pfx_pos = 0;
        int exported_id = 0;
        int64_t exported_pos = 0;
    };
    SimSlot seq1{1, 27, 0, 0};
    int next_sp_id = 2;
    int packs_45k = 0;
    int exact_reuses_45k = 0;
    std::vector<int> attached_ids;
    for (int follower = 2; follower <= 31; ++follower) {
        int best_id = 0;
        int64_t best_pos = 0;
        if (seq1.id > 0 && is_better_split_reuse_candidate(45371, seq1.pfx_pos, best_pos)) {
            best_id = seq1.id;
            best_pos = seq1.pfx_pos;
        }
        if (seq1.exported_id > 0 && is_better_split_reuse_candidate(45371, seq1.exported_pos, best_pos)) {
            best_id = seq1.exported_id;
            best_pos = seq1.exported_pos;
        }
        const auto plan = plan_split_prefix_reuse(45371, best_pos, 2048, 90);
        if (best_id > 0 && plan == SplitReusePlan::ExactAttach) {
            ++exact_reuses_45k;
            attached_ids.push_back(best_id);
        } else {
            const int new_id = next_sp_id++;
            ++packs_45k;
            seq1.exported_id = new_id;
            seq1.exported_pos = 45371;
            attached_ids.push_back(new_id);
        }
    }
    CHECK(packs_45k == 1, "45371-tok SharedKvPrefix must be packed ONCE across 30 followers");
    CHECK(exact_reuses_45k == 29, "followers 3..31 must all zero-copy ExactAttach");
    for (int aid : attached_ids) {
        CHECK(aid == attached_ids.front(), "all 30 followers must share identical SharedKvPrefix pointer");
    }
}

void test_logical_row_range_and_bit_exact_clone() {
    // Verify plan_logical_row_range across all boundary intersections.
    {
        auto p = plan_logical_row_range(0, 10, 10);
        CHECK(p.pfx_start == 0 && p.pfx_count == 10 && p.sfx_count == 0, "pure prefix range");

        p = plan_logical_row_range(10, 5, 10);
        CHECK(p.pfx_count == 0 && p.sfx_start == 0 && p.sfx_count == 5, "pure suffix range at boundary");

        p = plan_logical_row_range(12, 5, 10);
        CHECK(p.pfx_count == 0 && p.sfx_start == 2 && p.sfx_count == 5, "pure suffix range offset");

        p = plan_logical_row_range(7, 8, 10);
        CHECK(p.pfx_start == 7 && p.pfx_count == 3 && p.sfx_start == 0 && p.sfx_count == 5,
              "straddling prefix+suffix range");

        p = plan_logical_row_range(5, 8, 0);
        CHECK(p.pfx_count == 0 && p.sfx_start == 5 && p.sfx_count == 8, "unsplit source (pfx=0)");
    }

    // End-to-end 0-ULP bit-exact simulation of near-match seq_copy_prefix ReuseWithSuffix
    // for ratios 1, 2, 4, 8 and non-multiple positions (18783 % 4 == 3, 18784 % 4 == 0, etc.).
    const int ratios[] = {1, 2, 4, 8};
    const int64_t n_positions[] = {18784, 18785, 18786, 18790, 19500};
    const int64_t sp_pos = 18783;
    const int64_t src_pfx_cases[] = {0, 10000, 18783};

    for (int ratio : ratios) {
        for (int64_t n_pos : n_positions) {
            const int64_t tot_r = n_pos / ratio;
            const int64_t dst_pfx_r = split_kv_pfx_rows(sp_pos, ratio);
            const int64_t dst_sfx_r = tot_r - dst_pfx_r;

            const auto truth_ckv = make_kv_rows(tot_r, kCkvRb, 0x1111u + (uint32_t) ratio);
            const auto truth_ik = make_kv_rows(tot_r, kIkRb, 0x2222u + (uint32_t) ratio);

            // SharedKvPrefix holds [0, dst_pfx_r).
            std::vector<uint8_t> sp_ckv(truth_ckv.begin(), truth_ckv.begin() + (ptrdiff_t) ((size_t) dst_pfx_r * kCkvRb));
            std::vector<uint8_t> sp_ik(truth_ik.begin(), truth_ik.begin() + (ptrdiff_t) ((size_t) dst_pfx_r * kIkRb));

            for (int64_t src_pfx_pos : src_pfx_cases) {
                const int64_t src_pfx_r = split_kv_pfx_rows(src_pfx_pos, ratio);
                std::vector<uint8_t> src_pfx_ckv(truth_ckv.begin(),
                                                 truth_ckv.begin() + (ptrdiff_t) ((size_t) src_pfx_r * kCkvRb));
                std::vector<uint8_t> src_sfx_ckv(truth_ckv.begin() + (ptrdiff_t) ((size_t) src_pfx_r * kCkvRb),
                                                 truth_ckv.end());
                std::vector<uint8_t> src_pfx_ik(truth_ik.begin(),
                                                truth_ik.begin() + (ptrdiff_t) ((size_t) src_pfx_r * kIkRb));
                std::vector<uint8_t> src_sfx_ik(truth_ik.begin() + (ptrdiff_t) ((size_t) src_pfx_r * kIkRb),
                                                truth_ik.end());

                // Simulate copy_seq_kv_row_range(src, row_start=dst_pfx_r, row_count=dst_sfx_r) -> dst_sfx.
                std::vector<uint8_t> dst_sfx_ckv((size_t) std::max<int64_t>(0, dst_sfx_r) * kCkvRb, 0u);
                std::vector<uint8_t> dst_sfx_ik((size_t) std::max<int64_t>(0, dst_sfx_r) * kIkRb, 0u);
                const auto plan = plan_logical_row_range(dst_pfx_r, dst_sfx_r, src_pfx_r);
                if (plan.pfx_count > 0) {
                    std::memcpy(dst_sfx_ckv.data(),
                                src_pfx_ckv.data() + (size_t) plan.pfx_start * kCkvRb,
                                (size_t) plan.pfx_count * kCkvRb);
                    std::memcpy(dst_sfx_ik.data(),
                                src_pfx_ik.data() + (size_t) plan.pfx_start * kIkRb,
                                (size_t) plan.pfx_count * kIkRb);
                }
                if (plan.sfx_count > 0) {
                    std::memcpy(dst_sfx_ckv.data() + (size_t) plan.pfx_count * kCkvRb,
                                src_sfx_ckv.data() + (size_t) plan.sfx_start * kCkvRb,
                                (size_t) plan.sfx_count * kCkvRb);
                    std::memcpy(dst_sfx_ik.data() + (size_t) plan.pfx_count * kIkRb,
                                src_sfx_ik.data() + (size_t) plan.sfx_start * kIkRb,
                                (size_t) plan.sfx_count * kIkRb);
                }

                const auto recon_ckv = read_logical_split(sp_ckv, dst_sfx_ckv, dst_pfx_r, tot_r, kCkvRb);
                const auto recon_ik = read_logical_split(sp_ik, dst_sfx_ik, dst_pfx_r, tot_r, kIkRb);
                CHECK(recon_ckv == truth_ckv, "near-match clone ckv must be 0-ULP bit-exact");
                CHECK(recon_ik == truth_ik, "near-match clone ik must be 0-ULP bit-exact");
            }
        }
    }
}

void test_l2_park_restore_bit_exact() {
    // End-to-end L2 park -> restore with SharedKvPrefix re-attachment (full match, exact
    // boundary n_pos == pfx_pos, +1 token, long Turn-2+ 31376 tok, partial attach from a
    // longer 30900-tok SharedKvPrefix, and unsplit attach_pfx_pos == 0).
    const int ratios[] = {1, 2, 4, 8};
    struct Case {
        int64_t sp_pos;
        int64_t attach_pos;
        int64_t n_pos;
    };
    const Case cases[] = {
        {18783, 0,     31376},  // legacy unsplit
        {18783, 18783, 18783},  // exact prefix boundary (0 suffix rows!)
        {18783, 18783, 18784},  // +1 token beyond prefix
        {18783, 18783, 31376},  // multi-turn L2 restore
        {30900, 18783, 25000},  // partial attach onto strictly longer SharedKvPrefix
    };

    for (int ratio : ratios) {
        for (const Case& c : cases) {
            const int64_t tot_r = c.n_pos / ratio;
            const int64_t sp_r = split_kv_pfx_rows(c.sp_pos, ratio);
            const int64_t max_r = std::max(tot_r, sp_r);

            const auto truth_ckv = make_kv_rows(max_r, kCkvRb, 0xA5A5u + (uint32_t) ratio);
            const auto truth_ik = make_kv_rows(max_r, kIkRb, 0x5A5Au + (uint32_t) ratio);

            // Serialized DS4SLOT1/2 source block layout: contiguous [ckv: tot_r][ik: tot_r].
            std::vector<uint8_t> blob((size_t) tot_r * (kCkvRb + kIkRb));
            std::memcpy(blob.data(), truth_ckv.data(), (size_t) tot_r * kCkvRb);
            std::memcpy(blob.data() + (size_t) tot_r * kCkvRb, truth_ik.data(), (size_t) tot_r * kIkRb);

            // SharedKvPrefix holds [0, sp_r) on GPU.
            std::vector<uint8_t> sp_ckv(truth_ckv.begin(), truth_ckv.begin() + (ptrdiff_t) ((size_t) sp_r * kCkvRb));
            std::vector<uint8_t> sp_ik(truth_ik.begin(), truth_ik.begin() + (ptrdiff_t) ((size_t) sp_r * kIkRb));

            // Plan suffix-only H2D slice.
            const auto sl = plan_l2_restore_slice(c.n_pos, c.attach_pos, ratio, kCkvRb, kIkRb);
            CHECK(sl.total_rows == tot_r, "slice total_rows mismatch");
            CHECK(sl.pfx_rows + sl.sfx_rows == tot_r, "slice pfx + sfx == total");
            CHECK(sl.ckv_src_byte_off + sl.ckv_copy_bytes == (size_t) tot_r * kCkvRb, "ckv slice end mismatch");
            CHECK(sl.ik_src_byte_off + sl.ik_copy_bytes == (size_t) tot_r * (kCkvRb + kIkRb), "ik slice end mismatch");
            CHECK(sl.skipped_h2d_bytes == (size_t) sl.pfx_rows * (kCkvRb + kIkRb), "skipped_h2d_bytes mismatch");

            if (c.attach_pos == 0) {
                CHECK(sl.pfx_rows == 0 && sl.skipped_h2d_bytes == 0u, "unsplit skips 0 B");
            }
            if (c.attach_pos == c.n_pos) {
                CHECK(sl.sfx_rows == 0 && sl.ckv_copy_bytes == 0u && sl.ik_copy_bytes == 0u,
                      "exact prefix restore copies 0 B of ckv/ik");
            }

            // Copy ONLY the suffix slice into private suffix buffers.
            std::vector<uint8_t> dst_sfx_ckv(sl.ckv_copy_bytes, 0u);
            std::vector<uint8_t> dst_sfx_ik(sl.ik_copy_bytes, 0u);
            if (sl.ckv_copy_bytes > 0) {
                std::memcpy(dst_sfx_ckv.data(), blob.data() + sl.ckv_src_byte_off, sl.ckv_copy_bytes);
            }
            if (sl.ik_copy_bytes > 0) {
                std::memcpy(dst_sfx_ik.data(), blob.data() + sl.ik_src_byte_off, sl.ik_copy_bytes);
            }

            // Reconstruct all logical rows [0, tot_r) via split_kv_row_addr and verify 0-ULP identity.
            const auto recon_ckv = read_logical_split(sp_ckv, dst_sfx_ckv, sl.pfx_rows, tot_r, kCkvRb);
            const auto recon_ik = read_logical_split(sp_ik, dst_sfx_ik, sl.pfx_rows, tot_r, kIkRb);
            CHECK(std::memcmp(recon_ckv.data(), truth_ckv.data(), (size_t) tot_r * kCkvRb) == 0,
                  "L2 restore ckv must be 0-ULP bit-exact");
            CHECK(std::memcmp(recon_ik.data(), truth_ik.data(), (size_t) tot_r * kIkRb) == 0,
                  "L2 restore ik must be 0-ULP bit-exact");

            // Also verify split_kv_sfx_rows allocation covers all suffix rows + next kWin tokens.
            const int64_t alloc_sfx = split_kv_sfx_rows(c.n_pos + 64, c.attach_pos, ratio, 1048576);
            CHECK(alloc_sfx >= sl.sfx_rows, "split_kv_sfx_rows must cover all restored suffix rows");
        }
    }
}

void test_picture_safety_and_token_matching() {
    // 1. first_pic_start
    std::vector<SlotPic> pics_after = {{25000, 512, 0x1234ull, 1u, 0u}, {30000, 256, 0x5678ull, 1u, 0u}};
    CHECK(first_pic_start(pics_after, 35000) == 25000, "CUA screenshot at 25000 leaves [0, 25000) text-only");
    CHECK(first_pic_start({}, 35000) == 35000, "no pics -> full n_pos");

    std::vector<SlotPic> pics_inside = {{25000, 512, 0x1234ull, 1u, 0u}, {5000, 128, 0x9999ull, 0u, 0u}};
    CHECK(first_pic_start(pics_inside, 35000) == 5000, "unsorted earliest pic clamps limit to 5000");

    // 2. first_img_in_ctoks & token_lcp_text_only
    std::vector<int32_t> tok_a(20000), tok_b(20000), ctok_b(20000, 42);
    for (size_t i = 0; i < 20000; ++i) {
        tok_a[i] = (int32_t) (100 + (i % 997));
        tok_b[i] = tok_a[i];
    }
    tok_b[18783] ^= 1;
    CHECK(token_lcp_text_only(tok_a.data(), tok_a.size(), tok_b.data(), tok_b.size(),
                              ctok_b.data(), ctok_b.size(), 20000) == 18783,
          "text-only LCP stops at first token mismatch");

    ctok_b[3000] = -1;
    CHECK(first_img_in_ctoks(ctok_b, 20000) == 3000, "first_img_in_ctoks catches -1");
    CHECK(token_lcp_text_only(tok_a.data(), tok_a.size(), tok_b.data(), tok_b.size(),
                              ctok_b.data(), ctok_b.size(), 20000) == 3000,
          "token_lcp_text_only stops strictly before peer vision token");

    // 3. match_shared_pfx_tokens: exact full match, CUA-after-prefix match, pic-inside-prefix rejection,
    //    partial match onto longer SharedKvPrefix, and single-token mismatch rejection.
    std::vector<int32_t> sp_18783(tok_a.begin(), tok_a.begin() + 18783);
    bool exact = false;
    CHECK(match_shared_pfx_tokens(tok_a.data(), 25000, sp_18783, 1024, exact) == 18783 && exact,
          "CUA screenshot at 25000 still exact-matches 18783 shared prefix");

    // Picture at 5000: cannot exact-match 18783, partial match capped at 5000 (>= 1024).
    CHECK(match_shared_pfx_tokens(tok_a.data(), 5000, sp_18783, 1024, exact) == 5000 && !exact,
          "pic at 5000 caps match to 5000 partial");
    // Picture at 500 (< min_partial=1024): rejected cleanly (returns 0).
    CHECK(match_shared_pfx_tokens(tok_a.data(), 500, sp_18783, 1024, exact) == 0 && !exact,
          "pic at 500 below min_partial_tok rejects cleanly");

    // Single-token diff at index 10000 inside 18783: partial match at 10000, NOT 18783!
    auto tok_diff = tok_a;
    tok_diff[10000] ^= 0x55;
    CHECK(match_shared_pfx_tokens(tok_diff.data(), 25000, sp_18783, 1024, exact) == 10000 && !exact,
          "mid-prefix divergence returns exact LCP 10000 (not full 18783)");

    // Single-token diff at index 0: immediate reject.
    auto tok_diff0 = tok_a;
    tok_diff0[0] ^= 1;
    CHECK(match_shared_pfx_tokens(tok_diff0.data(), 25000, sp_18783, 1024, exact) == 0,
          "token 0 mismatch rejected immediately");

    // 4. Tie-breaking comparator (candunion convergence!).
    CHECK(is_better_shared_pfx_match(18783, true, 1, 10000, true, 90),
          "longer prefix beats shorter");
    CHECK(is_better_shared_pfx_match(18783, true, 1, 18783, false, 90),
          "exact full match beats partial of bloated prefix at same length");
    CHECK(is_better_shared_pfx_match(18783, true, 48, 18783, true, 2),
          "higher use_count wins tie for candunion pointer convergence");
    CHECK(!is_better_shared_pfx_match(18783, true, 2, 18783, true, 48),
          "lower use_count loses tie");
}

// Simulate SharedKvPrefix weak_ptr registry, SharedPfxGuard, last-holder self-restore,
// and fail-closed rollback to guarantee 0 VMM leaks and 0 double-releases.
struct MockPrefix {
    std::vector<int32_t> tokens;
    bool released = false;
    int release_calls = 0;
};

struct MockPool {
    std::vector<std::weak_ptr<MockPrefix>> reg;
    int active_vmm_prefixes = 0;

    void release(std::shared_ptr<MockPrefix>& sp) {
        if (!sp) return;
        if (sp.use_count() == 1 && !sp->released) {
            sp->released = true;
            ++sp->release_calls;
            --active_vmm_prefixes;
        }
        sp.reset();
    }

    struct Guard {
        MockPool& pool;
        std::shared_ptr<MockPrefix> sp;
        ~Guard() {
            if (sp) pool.release(sp);
        }
    };

    std::shared_ptr<MockPrefix> create(std::vector<int32_t> toks) {
        auto sp = std::make_shared<MockPrefix>();
        sp->tokens = std::move(toks);
        ++active_vmm_prefixes;
        reg.emplace_back(sp);
        return sp;
    }

    std::shared_ptr<MockPrefix> find(const std::vector<int32_t>& toks, int64_t& out_pos) {
        out_pos = 0;
        std::shared_ptr<MockPrefix> best;
        int64_t best_len = 0;
        bool best_ex = false;
        long best_u = -1;
        std::vector<std::weak_ptr<MockPrefix>> live;
        for (const auto& wp : reg) {
            auto cur = wp.lock();
            if (!cur || cur->released) continue;
            live.push_back(wp);
            bool ex = false;
            const int64_t m = match_shared_pfx_tokens(toks.data(), (int64_t) toks.size(), cur->tokens, 1024, ex);
            if (m <= 0) continue;
            const long u = cur.use_count() - 1;
            if (is_better_shared_pfx_match(m, ex, u, best_len, best_ex, best_u)) {
                best = std::move(cur);
                best_len = m;
                best_ex = ex;
                best_u = u;
            }
        }
        reg.swap(live);
        if (best) out_pos = best_len;
        return best;
    }
};

void test_refcount_last_holder_and_fail_closed() {
    MockPool pool;
    std::vector<int32_t> pfx(18783);
    for (size_t i = 0; i < pfx.size(); ++i) pfx[i] = (int32_t) (i + 7);
    auto full_turn2 = pfx;
    full_turn2.resize(31376, 999);

    // Slot 0 creates the only live SharedKvPrefix (use_count == 1).
    std::shared_ptr<MockPrefix> slot0 = pool.create(pfx);
    const MockPrefix* raw_ptr = slot0.get();
    CHECK(pool.active_vmm_prefixes == 1 && slot0.use_count() == 1, "initial single holder");

    // Case 1: Last-holder self-restore on Slot 0!
    // Lock match BEFORE kv_trim(slot0, 0) -> kv_trim drops use_count 2 -> 1 (does NOT release!) -> re-attach!
    {
        int64_t pos = 0;
        MockPool::Guard g{pool, pool.find(full_turn2, pos)};
        CHECK(g.sp.get() == raw_ptr && pos == 18783 && slot0.use_count() == 2,
              "guard holds second ref before kv_trim");
        pool.release(slot0);  // simulates kv_trim(sq_bound, 0)
        CHECK(!raw_ptr->released && raw_ptr->release_calls == 0 && pool.active_vmm_prefixes == 1,
              "kv_trim must NOT destroy prefix while guard holds it");
        slot0 = std::move(g.sp);
    }
    CHECK(slot0.get() == raw_ptr && slot0.use_count() == 1 && !raw_ptr->released,
          "last holder survived self-restore with exact same pointer");

    // Case 2: Fail-closed rollback when last holder's restore fails BEFORE transfer to slot0!
    {
        int64_t pos = 0;
        MockPool::Guard g{pool, pool.find(full_turn2, pos)};
        pool.release(slot0);  // kv_trim released slot0
        // Simulate early error return: Guard destructor releases the last reference cleanly!
    }
    CHECK(pool.active_vmm_prefixes == 0, "fail-closed released VMM chunks with zero leak");
    {
        int64_t pos = 0;
        auto again = pool.find(full_turn2, pos);
        CHECK(!again && pos == 0 && pool.reg.empty(), "expired weak_ptr pruned cleanly from registry");
    }

    // Case 3: Multiple slots sharing + partial release + final cleanup (0 double-release).
    std::shared_ptr<MockPrefix> s1 = pool.create(pfx);
    std::shared_ptr<MockPrefix> s2;
    {
        int64_t pos = 0;
        MockPool::Guard g{pool, pool.find(full_turn2, pos)};
        s2 = std::move(g.sp);
    }
    CHECK(s1.get() == s2.get() && s1.use_count() == 2 && pool.active_vmm_prefixes == 1,
          "s2 attached to identical SharedKvPrefix pointer");
    MockPrefix* p2 = s1.get();
    pool.release(s1);
    CHECK(!p2->released && p2->release_calls == 0 && pool.active_vmm_prefixes == 1,
          "releasing 1 of 2 holders keeps prefix live");
    // Hold weak check of release_calls via separate raw observation before final release:
    int calls_after = 0;
    {
        // Keep control block? Check active_vmm_prefixes == 0 after final release.
        pool.release(s2);
        calls_after = pool.active_vmm_prefixes;
    }
    CHECK(calls_after == 0, "releasing last holder frees VMM chunks exactly once");
}

}  // namespace

int main() {
    test_inflight_near_match_gate();
    test_split_prefix_reuse_plan();
    test_nested_prefix_promotion_selection();
    test_logical_row_range_and_bit_exact_clone();
    test_l2_park_restore_bit_exact();
    test_picture_safety_and_token_matching();
    test_refcount_last_holder_and_fail_closed();

    if (g_fail == 0) {
        std::printf("ds4_s66_prefix_l2_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "ds4_s66_prefix_l2_test: %d FAILURE(S)\n", g_fail);
    return 1;
}
