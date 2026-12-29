// Wave S62 pure-CPU unit test:
//   1. Local-first twin VMM chunk stack: LIFO pop_back() yields ALL n0 local HBM2 chunks first, then n1 peer NV6 chunks!
//   2. Mixed-load >=64K prefill cap bounds non-alone giant ingests to <=4096 while keeping solo & <64K untouched!
#include "ds4_s62_local_kv_and_mixed.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::s62;

    // 1. Local-first stack order: 245 local (0) + 295 peer (1)
    auto stack = build_local_first_twin_order(245, 295);
    CHECK(stack.size() == 540u, "total 540 chunks preserved");
    for (int i = 0; i < 245; ++i) {
        CHECK(stack.back() == 0u, "first 245 LIFO pops are 100% local 900 GB/s HBM2");
        stack.pop_back();
    }
    for (int i = 0; i < 295; ++i) {
        CHECK(stack.back() == 1u, "remaining 295 LIFO pops fall back to 150 GB/s NV6 peer");
        stack.pop_back();
    }

    // 2. Mixed-load >=64K prefill burst cap
    CHECK(apply_mixed_long_cap(16384u, 200000u, true)  == 16384u, "solo 200K prefill untouched");
    CHECK(apply_mixed_long_cap(16384u, 30720u,  false) == 16384u, "mixed 30K (<64K) untouched");
    CHECK(apply_mixed_long_cap(16384u, 131072u, false) == 4096u,  "mixed 128K capped to 4096 (~220ms)");
    CHECK(apply_mixed_long_cap(2048u,  131072u, false) == 2048u,  "smaller piece never inflated");

    if (g_fail == 0) {
        std::printf("ds4_s62_local_kv_and_mixed_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
