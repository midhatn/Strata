// Wave S64 pure-CPU unit test:
//   Verifies all Wave S58-S64 production defaults compose cleanly without regressions.
#include "ds4_pipe_s17.cuh"
#include "ds4_s59_l39_slice.hpp"
#include "ds4_s61_vision_cache.hpp"
#include "ds4_s62_local_kv_and_mixed.hpp"
#include "ds4_s63_bsoa_4cta.hpp"
#include "ds4_sched_s20.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    CHECK(strata::ds4::s17::pair0_mtp_on_rank1_from_env(nullptr), "S59 Pair-0 reverse MTP default ON");
    CHECK(strata::ds4::s59::l39_ffn_slice_from_env(nullptr),      "S59 L39 FFN tail-row slice default ON");
    CHECK(strata::ds4::s20::merge_tail_mark_from_env(nullptr),    "S60 single-pass tail-mark merge default ON");
    CHECK(strata::ds4::s61::vision_cache_from_env(nullptr),       "S61 64MiB LRU VisionEmbedCache default ON");
    CHECK(strata::ds4::s62::kv_local_first_from_env(nullptr),     "S62 local-first 900GB/s KV_TP_SHARE default ON");
    CHECK(strata::ds4::s62::mixed_long_prefill_cap_from_env(nullptr) == 4096u, "S62 mixed >=64K cap=4096");
    CHECK(!strata::ds4::s63::bsoa_bm64_4cta_from_env(nullptr),    "S63/S64 4-CTA opt-in default OFF (3-CTA dbl-buf wins)");

    if (g_fail == 0) {
        std::printf("ds4_s64_defaults_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
