// Copyright (c) 2026 Strata contributors (MIT License).
// engine/tests/dsv41/ds4_s69_rest_shortdelta_test.cpp
// Pure host C++20 unit tests (zero GPU required) for Wave S69-C2 (DS4_REST_ADAPT_K),
// Wave S69-J3 (DS4_SHORT_DELTA_CHUNK), and Wave S69-E C++ (O(N) LineFramer + mark_victim preserve_shared).
#include "ds4_marks.hpp"
#include "ds4_rest_sa.hpp"
#include "ds4_s69_shortdelta.hpp"

#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                                        \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);      \
            ++g_fail;                                                                                \
        }                                                                                            \
    } while (0)

// Build synthetic history where a unique `match_len`-token suffix appears earlier with `cont_len` known
// continuation tokens immediately after it.
void make_match_case(int match_len, int cont_len, std::vector<int32_t>& hist, int32_t& last_tok,
                     std::vector<int>& expected_cont) {
    hist.clear();
    expected_cont.clear();
    // Prefix filler (distinct tokens 1000..1019)
    for (int i = 0; i < 20; ++i) hist.push_back(1000 + i);
    // Pattern tokens 2000..2000+match_len-1
    for (int i = 0; i < match_len; ++i) hist.push_back(2000 + i);
    // Continuation tokens 5000..5000+cont_len-1
    for (int i = 0; i < cont_len; ++i) {
        hist.push_back(5000 + i);
        expected_cont.push_back(5000 + i);
    }
    // Separator filler (distinct tokens 3000..3029)
    for (int i = 0; i < 30; ++i) hist.push_back(3000 + i);
    // Repeat pattern at tail: first match_len-1 tokens in hist, last token in last_tok
    for (int i = 0; i < match_len - 1; ++i) hist.push_back(2000 + i);
    last_tok = 2000 + match_len - 1;
}

void test_rest_adapt_k_helpers() {
    using namespace strata::ds4;
    // Mode 0 (legacy off): returns base_cap or cw_cap when copy_window triggers
    CHECK(rest_adapt_k_limit(10, 12, 48, false, 32, 0) == 12, "mode 0 base_cap");
    CHECK(rest_adapt_k_limit(12, 12, 48, true, 32, 0) == 12, "mode 0 below cw_min_match");
    CHECK(rest_adapt_k_limit(32, 12, 48, true, 32, 0) == 48, "mode 0 copy_window");
    CHECK(rest_short_min_match(0) == 0, "mode 0 short_min_match");

    // Mode 1 (HiPrec-B): 6..9->2, 10..15->3, 16..31->6, >=32->base_cap/cw_cap
    CHECK(rest_short_min_match(1) == 6, "mode 1 short_min_match == 6");
    CHECK(rest_adapt_k_limit(5, 12, 48, false, 32, 1) == 0, "mode 1 m=5 -> 0");
    CHECK(rest_adapt_k_limit(6, 12, 48, false, 32, 1) == 2, "mode 1 m=6 -> 2");
    CHECK(rest_adapt_k_limit(9, 12, 48, false, 32, 1) == 2, "mode 1 m=9 -> 2");
    CHECK(rest_adapt_k_limit(10, 12, 48, false, 32, 1) == 3, "mode 1 m=10 -> 3");
    CHECK(rest_adapt_k_limit(15, 12, 48, false, 32, 1) == 3, "mode 1 m=15 -> 3");
    CHECK(rest_adapt_k_limit(16, 12, 48, false, 32, 1) == 6, "mode 1 m=16 -> 6");
    CHECK(rest_adapt_k_limit(31, 12, 48, false, 32, 1) == 6, "mode 1 m=31 -> 6");
    CHECK(rest_adapt_k_limit(32, 12, 48, false, 32, 1) == 12, "mode 1 m=32 no cw -> 12");
    CHECK(rest_adapt_k_limit(32, 12, 48, true, 32, 1) == 48, "mode 1 m=32 cw -> 48");
    CHECK(rest_adapt_k_limit(16, 4, 48, false, 32, 1) == 4, "mode 1 clamps to base_cap");

    // Mode 2 (HiPrec-C): 4..5->1, 6..9->2, 10..15->4, 16..31->8, >=32->base_cap/cw_cap
    CHECK(rest_short_min_match(2) == 4, "mode 2 short_min_match == 4");
    CHECK(rest_adapt_k_limit(3, 12, 48, false, 32, 2) == 0, "mode 2 m=3 -> 0");
    CHECK(rest_adapt_k_limit(4, 12, 48, false, 32, 2) == 1, "mode 2 m=4 -> 1");
    CHECK(rest_adapt_k_limit(5, 12, 48, false, 32, 2) == 1, "mode 2 m=5 -> 1");
    CHECK(rest_adapt_k_limit(6, 12, 48, false, 32, 2) == 2, "mode 2 m=6 -> 2");
    CHECK(rest_adapt_k_limit(9, 12, 48, false, 32, 2) == 2, "mode 2 m=9 -> 2");
    CHECK(rest_adapt_k_limit(10, 12, 48, false, 32, 2) == 4, "mode 2 m=10 -> 4");
    CHECK(rest_adapt_k_limit(15, 12, 48, false, 32, 2) == 4, "mode 2 m=15 -> 4");
    CHECK(rest_adapt_k_limit(16, 12, 48, false, 32, 2) == 8, "mode 2 m=16 -> 8");
    CHECK(rest_adapt_k_limit(31, 12, 48, false, 32, 2) == 8, "mode 2 m=31 -> 8");
    CHECK(rest_adapt_k_limit(32, 12, 48, false, 32, 2) == 12, "mode 2 m=32 no cw -> 12");
    CHECK(rest_adapt_k_limit(40, 12, 48, true, 32, 2) == 48, "mode 2 m=40 cw -> 48");
}

void test_rest_pool_propose_and_non_dspark() {
    using namespace strata::ds4;

    auto make_pool = [](int adapt_k) {
        RestSpecPool p;
        p.cfg.enabled = true;
        p.cfg.min_match = 10;
        p.cfg.min_draft = 6;
        p.cfg.max_draft = 12;
        p.cfg.copy_window = true;
        p.cfg.copy_window_min_match = 32;
        p.cfg.copy_window_max = 48;
        p.cfg.cross_agent = true;
        p.cfg.self_history = true;
        p.cfg.adapt_k = adapt_k;
        p.cross_pool.init(4096);
        return p;
    };

    std::vector<int32_t> hist;
    int32_t lt = 0;
    std::vector<int> exp_c, out;
    int ml = 0;

    // 1. Mode 0 (legacy): m=12 -> full 12 drafts; propose_non_dspark disabled -> 0
    {
        auto p = make_pool(0);
        make_match_case(12, 20, hist, lt, exp_c);
        const int t = p.propose(hist, lt, 20, out, &ml, false);
        CHECK(t == 3 && ml == 12 && out.size() == 12, "mode 0 m=12 -> t=%d ml=%d sz=%zu", t, ml, out.size());
        CHECK(out[0] == exp_c[0] && out[11] == exp_c[11], "mode 0 exact tokens");

        make_match_case(7, 10, hist, lt, exp_c);
        CHECK(p.propose(hist, lt, 20, out, &ml, false) == 0, "mode 0 misses m=7");
        CHECK(p.propose_non_dspark(hist, lt, 20, out, &ml) == 0, "mode 0 non_dspark disabled");
    }

    // 2. Mode 1 (HiPrec-B): primary propose NEVER fires on m=4..9 (protects B=1..8 DSpark!),
    //    caps m=10..15 -> 3, m=16..31 -> 6, m>=32 -> 12 (or 48 with copy_window);
    //    propose_non_dspark fires on m=6..9 -> 2, rejects m=4..5.
    {
        auto p = make_pool(1);
        make_match_case(5, 10, hist, lt, exp_c);
        CHECK(p.propose(hist, lt, 20, out, &ml, false) == 0, "mode 1 primary misses m=5");
        CHECK(p.propose_non_dspark(hist, lt, 20, out, &ml) == 0, "mode 1 non_dspark rejects m=5");

        make_match_case(7, 10, hist, lt, exp_c);
        CHECK(p.propose(hist, lt, 20, out, &ml, false) == 0, "mode 1 primary NEVER preempts DSpark on m=7");
        const uint64_t q_before = p.queries;
        const int ts = p.propose_non_dspark(hist, lt, 10, out, &ml);
        CHECK(ts == 3 && ml == 7 && out.size() == 2, "mode 1 non_dspark m=7 -> ts=%d ml=%d sz=%zu", ts, ml, out.size());
        CHECK(out[0] == exp_c[0] && out[1] == exp_c[1], "mode 1 non_dspark m=7 exact tokens");
        CHECK(p.queries == q_before, "propose_non_dspark does not double-count queries");

        // Room clamp: room=2 allows 1 draft token on non-DSpark fallback
        CHECK(p.propose_non_dspark(hist, lt, 2, out, &ml) == 3 && out.size() == 1 && out[0] == exp_c[0],
              "mode 1 non_dspark room=2 clamps to K=1");

        make_match_case(12, 20, hist, lt, exp_c);
        const int t12 = p.propose(hist, lt, 20, out, &ml, false);
        CHECK(t12 == 3 && ml == 12 && out.size() == 3, "mode 1 primary m=12 -> K=3 (got %zu)", out.size());

        make_match_case(20, 20, hist, lt, exp_c);
        const int t20 = p.propose(hist, lt, 20, out, &ml, false);
        CHECK(t20 == 3 && ml == 20 && out.size() == 6, "mode 1 primary m=20 -> K=6 (got %zu)", out.size());

        make_match_case(36, 40, hist, lt, exp_c);
        const int t36_no_cw = p.propose(hist, lt, 50, out, &ml, false);
        CHECK(t36_no_cw == 3 && ml == 36 && out.size() == 12, "mode 1 primary m=36 no cw -> K=12 (got %zu)", out.size());
        const int t36_cw = p.propose(hist, lt, 50, out, &ml, true);
        CHECK(t36_cw == 3 && ml == 36 && out.size() == 48 && out[0] == exp_c[0] && out[39] == exp_c[39],
              "mode 1 primary m=36 cw -> K=48 (got %zu)", out.size());
        const int t36_cw_room = p.propose(hist, lt, 25, out, &ml, true);
        CHECK(t36_cw_room == 3 && ml == 36 && out.size() == 24,
              "mode 1 primary m=36 cw room=25 -> K=24 (got %zu)", out.size());

        // Tier-1 static SA respects adapt_k AND stops at negative file-break sentinel (-1)
        std::vector<int32_t> corpus = {9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008, 9009, 9010, 9101, 9102, 9103, -1, 9999};
        p.static_sa.build(corpus.data(), corpus.size());
        std::vector<int32_t> qh_t1 = {1, 2, 3, 9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008, 9009};
        const int t1 = p.propose(qh_t1, 9010, 20, out, &ml, false);
        CHECK(t1 == 1 && ml == 10 && out.size() == 3 && out[0] == 9101 && out[2] == 9103,
              "mode 1 Tier-1 m=10 stops at -1 sentinel & caps K=3 (t=%d ml=%d sz=%zu)", t1, ml, out.size());
    }

    // 3. Mode 2 (HiPrec-C): primary still never fires on m=4..9; m=10..15->4, m=16..31->8, m>=32->12/48;
    //    propose_non_dspark fires on m=4..5 -> 1 and m=6..9 -> 2!
    {
        auto p = make_pool(2);
        make_match_case(4, 10, hist, lt, exp_c);
        CHECK(p.propose(hist, lt, 20, out, &ml, false) == 0, "mode 2 primary misses m=4");
        const int t4 = p.propose_non_dspark(hist, lt, 10, out, &ml);
        CHECK(t4 == 3 && ml == 4 && out.size() == 1 && out[0] == exp_c[0], "mode 2 non_dspark m=4 -> K=1");

        make_match_case(8, 10, hist, lt, exp_c);
        CHECK(p.propose(hist, lt, 20, out, &ml, false) == 0, "mode 2 primary misses m=8");
        const int t8 = p.propose_non_dspark(hist, lt, 10, out, &ml);
        CHECK(t8 == 3 && ml == 8 && out.size() == 2 && out[0] == exp_c[0] && out[1] == exp_c[1],
              "mode 2 non_dspark m=8 -> K=2");

        make_match_case(13, 20, hist, lt, exp_c);
        CHECK(p.propose(hist, lt, 20, out, &ml, false) == 3 && out.size() == 4, "mode 2 primary m=13 -> K=4");

        make_match_case(24, 20, hist, lt, exp_c);
        CHECK(p.propose(hist, lt, 20, out, &ml, false) == 3 && out.size() == 8, "mode 2 primary m=24 -> K=8");

        // Tier-2 cross-agent short match works in propose_non_dspark too
        std::vector<int> peer_toks = {7001, 7002, 7003, 7004, 7005, 8888, 9999};
        p.observe_emitted(1, peer_toks.data(), (int) peer_toks.size());
        std::vector<int32_t> qh = {10, 11, 12, 7001, 7002, 7003, 7004};
        const int t2 = p.propose_non_dspark(qh, 7005, 8, out, &ml);
        CHECK(t2 == 2 && ml == 5 && out.size() == 1 && out[0] == 8888,
              "mode 2 non_dspark Tier-2 m=5 -> t=%d ml=%d sz=%zu tok=%d", t2, ml, out.size(), out.empty() ? -1 : out[0]);
    }
}

void test_short_delta_chunk_plan() {
    using namespace strata::ds4::s69;

    // Disabled -> empty
    CHECK(plan_short_delta_chunks(44, 1, 64, 60, false).n_chunks == 0, "disabled returns 0");
    // Has images -> empty
    CHECK(plan_short_delta_chunks(44, 1, 64, 60, true, /*has_images=*/true).n_chunks == 0, "has_images returns 0");
    // Multi-row logits -> empty (preserves eval/perplexity)
    CHECK(plan_short_delta_chunks(44, 2, 64, 60, true).n_chunks == 0, "logits_rows=2 returns 0");
    CHECK(plan_short_delta_chunks(44, -1, 64, 60, true).n_chunks == 0, "negative logits_rows returns 0");
    // Boundary n <= 1 or n > max_n or n > k_win -> empty
    CHECK(plan_short_delta_chunks(0, 1, 64, 60, true).n_chunks == 0, "n=0 returns 0");
    CHECK(plan_short_delta_chunks(1, 1, 64, 60, true).n_chunks == 0, "n=1 returns 0");
    CHECK(plan_short_delta_chunks(61, 1, 64, 60, true).n_chunks == 0, "n=61 > max_n returns 0");
    CHECK(plan_short_delta_chunks(33, 1, 32, 60, true).n_chunks == 0, "n > k_win returns 0");

    // Exhaustive verification for ALL n in [2..60] with logits_rows in {0, 1}
    for (int lr : {0, 1}) {
        for (int n = 2; n <= 60; ++n) {
            const ShortDeltaPlan pl = plan_short_delta_chunks(n, lr, 64, 60, true, false);
            CHECK(pl.n_chunks >= 1 && pl.n_chunks <= 8, "n=%d chunks=%d out of [1..8]", n, pl.n_chunks);
            int sum = 0;
            for (int i = 0; i < pl.n_chunks; ++i) {
                const int c = pl.lens[i];
                CHECK(c == 16 || c == 8 || c == 4 || c == 1, "n=%d invalid chunk %d", n, c);
                if (i > 0) CHECK(c <= pl.lens[i - 1], "n=%d non-increasing chunks", n);
                sum += c;
            }
            CHECK(sum == n, "n=%d sum=%d mismatch", n, sum);
        }
    }

    // Spot checks matching #975 / #977
    {
        const auto p44 = plan_short_delta_chunks(44, 1, 64, 60, true);
        CHECK(p44.n_chunks == 4 && p44.lens[0] == 16 && p44.lens[1] == 16 && p44.lens[2] == 8 && p44.lens[3] == 4,
              "n=44 -> 16+16+8+4");
        const auto p23 = plan_short_delta_chunks(23, 1, 64, 60, true);
        CHECK(p23.n_chunks == 5 && p23.lens[0] == 16 && p23.lens[1] == 4 && p23.lens[2] == 1 &&
              p23.lens[3] == 1 && p23.lens[4] == 1, "n=23 -> 16+4+1+1+1");
        const auto p16 = plan_short_delta_chunks(16, 1, 64, 60, true);
        CHECK(p16.n_chunks == 1 && p16.lens[0] == 16, "n=16 -> 16");
        const auto p60 = plan_short_delta_chunks(60, 0, 64, 60, true);
        CHECK(p60.n_chunks == 5 && p60.lens[0] == 16 && p60.lens[1] == 16 && p60.lens[2] == 16 &&
              p60.lens[3] == 8 && p60.lens[4] == 4, "n=60 -> 16+16+16+8+4");
    }

    // Smaller k_win=8 clamps chunk sizes <= 8
    {
        const auto p8 = plan_short_delta_chunks(8, 1, 8, 60, true);
        CHECK(p8.n_chunks == 1 && p8.lens[0] == 8, "k_win=8 n=8 -> 8");
        const auto p7 = plan_short_delta_chunks(7, 1, 8, 60, true);
        CHECK(p7.n_chunks == 4 && p7.lens[0] == 4 && p7.lens[1] == 1 && p7.lens[2] == 1 && p7.lens[3] == 1,
              "k_win=8 n=7 -> 4+1+1+1");
    }
}

void test_line_framer_and_preserve_shared_marks() {
    using namespace strata::ds4;
    using namespace strata::ds4::s69;

    // 1. O(N) LineFramer across multi-chunk lines (>64KB), multi-line chunks, and EOF without newline
    {
        LineFramer fr;
        std::string out;
        std::string big(130000, '7');
        // Feed big line in 4096-byte pieces without '\n'
        for (size_t off = 0; off < big.size(); off += 4096) {
            const size_t n = std::min<size_t>(4096, big.size() - off);
            fr.append(big.data() + off, n);
            CHECK(!fr.pop_line(out), "no newline yet at off=%zu", off);
            CHECK(fr.scan_pos == off + n, "scan_pos advances O(N) to %zu (got %zu)", off + n, fr.scan_pos);
        }
        const char* tail = "\nline2\r\nline3";
        fr.append(tail, 13);
        CHECK(fr.pop_line(out) && out == big, "big line exact match");
        CHECK(fr.scan_pos == 0, "scan_pos resets after pop");
        CHECK(fr.pop_line(out) && out == "line2\r", "second line exact match");
        CHECK(!fr.pop_line(out), "third line awaits EOF");
        CHECK(fr.flush_eof(out) && out == "line3", "EOF flush returns trailing line");
        CHECK(!fr.flush_eof(out), "second EOF flush returns false");
    }

    // 2. mark_victim(..., preserve_shared=true) never evicts shared marks
    {
        std::vector<MarkUse> all_shared = {
            {1000, true, 1},
            {2000, true, 2},
        };
        CHECK(mark_victim(all_shared, false) == 0, "default evicts LRU shared when all shared");
        CHECK(mark_victim(all_shared, true) == -1, "preserve_shared refuses to evict when all shared");

        std::vector<MarkUse> mixed = {
            {1000, true, 1},   // older but shared
            {2000, false, 5},  // non-shared, older among non-shared
            {3000, false, 9},  // non-shared, newer
        };
        CHECK(mark_victim(mixed, false) == 1, "default evicts LRU non-shared (idx 1)");
        CHECK(mark_victim(mixed, true) == 1, "preserve_shared evicts LRU non-shared (idx 1)");

        std::vector<MarkUse> empty;
        CHECK(mark_victim(empty, true) == -1, "empty vector -> -1");
    }
}

}  // namespace

int main() {
    test_rest_adapt_k_helpers();
    test_rest_pool_propose_and_non_dspark();
    test_short_delta_chunk_plan();
    test_line_framer_and_preserve_shared_marks();
    if (g_fail == 0) {
        std::printf("ds4_s69_rest_shortdelta_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "ds4_s69_rest_shortdelta_test: %d FAILURE(S)\n", g_fail);
    return 1;
}
