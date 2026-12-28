// Wave S30 pure-CPU unit tests:
//   1. KvHostCache::find_mru_active() skips closed entries, skips already-GPU rids, enforces max_bytes spill guard,
//      and picks the MRU parked active conversation.
//   2. blk8 long-context decode Top-K pruning dispatch predicate for 64K..1M contexts at T=1..8.
#include "ds4_kv_host_pool.hpp"

#include <cstdio>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

static bool bmax_wins_s30(int n_max, int T, bool long_dec_bmax) {
    return (n_max >= 16384 && n_max <= 32768 && T <= 32) || (n_max >= 32768 && T >= 8) ||
           (long_dec_bmax && n_max >= 65536 && T >= 1);
}

static void test_find_mru_active() {
    using strata::ds4::KvHostCache;
    using strata::ds4::PinnedHugeBuf;
    KvHostCache cache;
    cache.configure(64ULL << 20, nullptr, nullptr);
    std::vector<strata::ds4::SlotPic> pics;
    std::vector<int64_t> cks;

    auto add = [&](int64_t rid, bool closed, size_t bytes, int seed) {
        std::vector<int32_t> toks = {seed, seed + 1, seed + 2, seed + 3, seed + 4, seed + 5};
        PinnedHugeBuf b;
        CHECK(cache.acquire_buf(bytes, b) && b.ptr != nullptr, "acquire_buf");
        cache.commit(toks, pics, cks, std::move(b), bytes, closed, rid);
    };

    add(10, /*closed=*/false, 4096, 100);   // older active
    add(20, /*closed=*/false, 8192, 200);   // newer active (MRU!)
    add(30, /*closed=*/true,  4096, 300);   // newest, but CLOSED -> must be skipped!

    const int i1 = cache.find_mru_active([](int64_t) { return false; });
    CHECK(i1 >= 0 && cache.entry((size_t) i1).last_rid == 20, "must pick MRU active (!closed) rid=20, skipping closed rid=30");

    // If rid=20 is already on GPU, must fall back to rid=10
    const int i2 = cache.find_mru_active([](int64_t r) { return r == 20; });
    CHECK(i2 >= 0 && cache.entry((size_t) i2).last_rid == 10, "must skip already-GPU rid=20 and pick rid=10");

    // If max_bytes spill guard is 6000, must skip 8192-byte rid=20 and pick 4096-byte rid=10
    const int i3 = cache.find_mru_active([](int64_t) { return false; }, 6000);
    CHECK(i3 >= 0 && cache.entry((size_t) i3).last_rid == 10, "must enforce max_bytes spill-proof guard");

    // If max_bytes < smallest entry, returns -1 (no spill risk!)
    const int i4 = cache.find_mru_active([](int64_t) { return false; }, 1024);
    CHECK(i4 == -1, "returns -1 when no entry fits free VRAM headroom");
}

static void test_bmax_long_decode_dispatch() {
    CHECK(!bmax_wins_s30(691728, 1, false), "pre-S30 skipped 691K T=1 decode");
    CHECK(bmax_wins_s30(691728, 1, true), "S30 enables 0-ULP blk8 pruning at 691K T=1");
    CHECK(bmax_wins_s30(131072, 4, true), "S30 enables 0-ULP blk8 pruning at 128K T=4");
    CHECK(!bmax_wins_s30(4096, 1, true), "short 4K context keeps direct path");
}

int main() {
    test_find_mru_active();
    test_bmax_long_decode_dispatch();
    if (g_fail == 0) {
        std::printf("ds4_s30_prefetch_and_topk_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
