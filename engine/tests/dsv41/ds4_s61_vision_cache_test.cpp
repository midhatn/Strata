// Wave S61 pure-CPU unit test:
//   Verifies VisionEmbedCache 128-bit pixel hash sensitivity, bit-exact hit recall, and LRU byte eviction.
#include "ds4_s61_vision_cache.hpp"

#include <cstdio>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s61;

    std::vector<uint8_t> img1(64 * 64 * 3, 42);
    std::vector<uint8_t> img2 = img1;
    img2[1024] ^= 1u;  // 1-bit pixel flip!

    const VisionKey k1 = make_vision_key(img1.data(), 64, 64);
    const VisionKey k2 = make_vision_key(img2.data(), 64, 64);
    CHECK(!(k1 == k2), "1-bit pixel flip produces distinct 128-bit VisionKey");

    VisionEmbedCache cache(1024u);  // tiny 1 KiB budget to exercise LRU eviction
    std::vector<uint16_t> r1(256, 0x3c00u);  // 512 B
    std::vector<uint16_t> r2(256, 0x4000u);  // 512 B
    std::vector<uint16_t> r3(256, 0x4200u);  // 512 B -> evicts LRU!

    cache.insert(k1, r1, 4, 4);
    cache.insert(k2, r2, 4, 4);
    std::vector<uint16_t> out;
    int nh = 0, nw = 0;
    CHECK(cache.lookup(k1, out, nh, nw) && nh == 4 && nw == 4 && out == r1, "k1 hit promotes k1 to MRU");

    std::vector<uint8_t> img3(64 * 64 * 3, 99);
    const VisionKey k3 = make_vision_key(img3.data(), 64, 64);
    cache.insert(k3, r3, 4, 4);
    CHECK(cache.bytes() <= 1024u, "LRU cache honors byte budget");
    CHECK(!cache.lookup(k2, out, nh, nw), "LRU entry k2 evicted");
    CHECK(cache.lookup(k1, out, nh, nw) && out == r1, "MRU entry k1 retained");
    CHECK(cache.lookup(k3, out, nh, nw) && out == r3, "newly inserted k3 retained");

    if (g_fail == 0) {
        std::printf("ds4_s61_vision_cache_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
