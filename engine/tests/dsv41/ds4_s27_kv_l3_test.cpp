#include "ds4_kv_l3_s27.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace strata::ds4;
using namespace strata::ds4::s27;

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

static void test_roundtrip_restart_and_supersede(const std::filesystem::path& dir) {
    const std::string id = "dsv41|iq1m|tp2|ctx1m";
    std::vector<int32_t> t1 = {10, 20, 30, 40, 50};
    std::vector<int32_t> t2 = {10, 20, 30, 40, 50, 60, 70, 80};
    std::vector<SlotPic> p2 = {{2, 2, 0xABCDEF1234567890ull, 1u, 0u}};
    std::vector<int64_t> ck2 = {4, 6};
    std::vector<uint8_t> b1(4096, 0x5A);
    std::vector<uint8_t> b2(8192, 0xA5);

    {
        KvL3DiskCache c;
        size_t loaded = 0, pruned = 0;
        CHECK(c.configure(dir, 16u << 20, id, 0u, &loaded, &pruned), "configure clean dir");
        CHECK(loaded == 0 && pruned == 0, "empty dir starts at 0");
        CHECK(c.save_bytes(t1, {}, {3}, b1.data(), b1.size()), "save t1");
        CHECK(c.entry_count() == 1 && c.total_bytes() == 4096u, "1 entry after t1");

        // Growing t1 -> t2 (with pic at pos 2) must save cleanly; exact re-save must dedupe
        CHECK(c.save_bytes(t2, p2, ck2, b2.data(), b2.size()), "save t2 with multimodal pic");
        CHECK(c.has_exact(t2, p2), "has_exact finds t2");
        CHECK(c.save_bytes(t2, p2, ck2, b2.data(), b2.size()), "duplicate save is no-op");
    }

    // Simulate full process restart on the SAME directory
    {
        KvL3DiskCache c2;
        size_t loaded = 0, pruned = 0;
        CHECK(c2.configure(dir, 16u << 20, id, 0u, &loaded, &pruned), "reload after restart");
        CHECK(loaded == 2 && pruned == 0, "both non-conflicting entries survive restart");

        // Prompt continuing t2 with matching pic -> matches all 8 tokens!
        std::vector<int32_t> pr = {10, 20, 30, 40, 50, 60, 70, 80, 90};
        size_t mlen = 0, wlen = 0;
        uint64_t mbytes = 0;
        const size_t idx = c2.pick(pr, p2, 1, mlen, &mbytes, &wlen);
        CHECK(idx != SIZE_MAX && mlen == 8 && wlen == 8 && mbytes == 8192u, "exact multimodal match across restart");

        std::vector<uint8_t> dst(mbytes, 0);
        uint64_t got_b = 0;
        size_t got_w = 0;
        CHECK(c2.load_into(idx, dst.data(), dst.size(), got_b, got_w), "load_into succeeds");
        CHECK(got_b == 8192u && got_w == 8 && dst == b2, "loaded bytes are bit-exact");

        // Prompt diverging at token 7 -> rewinds to checkpoint 6!
        std::vector<int32_t> pr_div = {10, 20, 30, 40, 50, 60, 70, 999};
        const size_t idx2 = c2.pick(pr_div, p2, 1, mlen);
        CHECK(idx2 != SIZE_MAX && mlen == 6, "diverging prompt rewinds to valid checkpoint 6");
    }

    // Identity mismatch (model/quant upgrade) must auto-purge old files!
    {
        KvL3DiskCache c3;
        size_t loaded = 0, pruned = 0;
        CHECK(c3.configure(dir, 16u << 20, "dsv41|iq2s|NEW_MODEL", 0u, &loaded, &pruned), "configure new identity");
        CHECK(loaded == 0 && pruned == 2, "incompatible entries auto-purged on upgrade");
    }
}

static void test_lru_budget_and_async_writer(const std::filesystem::path& dir) {
    const std::string id = "dsv41|budget";
    KvL3DiskCache c;
    CHECK(c.configure(dir, 10000u, id, 0u), "configure 10KB budget");
    KvL3AsyncWriter w;
    w.start(&c);

    std::vector<uint8_t> blob(6000u, 0x33);
    CHECK(w.enqueue({1, 2, 3, 4}, {}, {}, blob.data(), blob.size()), "async enqueue #1");
    CHECK(w.enqueue({9, 8, 7, 6}, {}, {}, blob.data(), blob.size()), "async enqueue #2");
    w.stop_and_flush();

    // 12000 > 10000 budget -> oldest entry evicted, newest survives!
    CHECK(c.entry_count() == 1 && c.total_bytes() == 6000u, "LRU budget evicted oldest async write");
    CHECK(c.has_exact({9, 8, 7, 6}, {}), "newest entry kept");
    CHECK(!c.has_exact({1, 2, 3, 4}, {}), "oldest entry evicted");

    // Corrupt/orphan .tmp cleanup check
    {
        std::ofstream f(dir / "l3-999-1.bin.tmp", std::ios::binary);
        f << "partial";
    }
    KvL3DiskCache c2;
    size_t loaded = 0, pruned = 0;
    CHECK(c2.configure(dir, 10000u, id, 0u, &loaded, &pruned), "re-scan cleans leftover .tmp");
    CHECK(loaded == 1 && pruned == 1, "leftover .tmp pruned, valid entry kept");
}

int main() {
    const auto base = std::filesystem::temp_directory_path() / "ds4_s27_kv_l3_test_tmp";
    std::error_code ec;
    std::filesystem::remove_all(base, ec);
    test_roundtrip_restart_and_supersede(base / "t1");
    test_lru_budget_and_async_writer(base / "t2");
    std::filesystem::remove_all(base, ec);
    if (g_fail == 0) {
        std::printf("ds4_s27_kv_l3_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
