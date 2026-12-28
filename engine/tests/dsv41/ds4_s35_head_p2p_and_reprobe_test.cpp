// Wave S35 pure-CPU unit test: Direct NV6 Logits P2P Scatter Policy + Periodic DSpark Re-Probe.
#include "ds4_head_p2p_s35.hpp"
#include "ds4_sched_s20.hpp"

#include <cstdio>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    // 1. Direct NV6 logits scatter eligibility (DeepSeek-V4.1 V=129280, TP2 split128 -> v0=64640, vn=64640)
    using strata::ds4::s35::can_use_head_p2p;
    CHECK(can_use_head_p2p(true, 2, true, 64, 64640, 64640, 129280, true), "DeepSeek-V4.1 TP2 NV6 T=64 eligible");
    CHECK(can_use_head_p2p(true, 2, true, 1, 0, 64640, 129280, true), "Lead T=1 eligible");
    CHECK(!can_use_head_p2p(false, 2, true, 16, 64640, 64640, 129280, true), "gather=false (DSpark mk_split) disabled");
    CHECK(!can_use_head_p2p(true, 4, true, 16, 32320, 32320, 129280, true), "nm=4 falls back to host stage");
    CHECK(!can_use_head_p2p(true, 2, false, 16, 64640, 64640, 129280, true), "p2p_ok=false falls back");
    CHECK(!can_use_head_p2p(true, 2, true, 16, 64640, 64640, 129280, false), "env disabled falls back");
    CHECK(!can_use_head_p2p(true, 2, true, 16, 64642, 64638, 129280, true), "non-4-aligned columns rejected");

    // 2. Periodic DSpark re-probe recovers slots locked out after <think> EMA dip!
    using namespace strata::ds4::s20;
    PipeSpecHybridCfg cfg;
    cfg.enabled = true;
    cfg.row_budget = 64;
    cfg.ema_mid = 0.65f;
    cfg.ema_min = 0.78f;
    cfg.dspark_cap = 12;
    cfg.k_mid = 5;
    cfg.k_lo = 4;
    cfg.reprobe_interval = 12;

    // 4 slots (16-agent stage wave): slot 2 dipped to 0.50 EMA, 5 steps ago -> gated off
    std::vector<HybridSlotInput> slots(4);
    for (int i = 0; i < 4; ++i) {
        slots[i].want_spec = true;
        slots[i].raw_room = 100;
        slots[i].has_probed = true;
        slots[i].spec_ema = (i == 2) ? 0.50f : 0.80f;
        slots[i].steps_since_spec = (i == 2) ? 5 : 0;
    }
    auto r1 = hybrid_allocate_spipe(slots, 64, 64, 5, 5, cfg);
    CHECK(r1.use_dspark[2] == 0u, "slot 2 gated off before reprobe_interval");
    CHECK(r1.n_dspark == 3, "other 3 slots draft normally");

    // Once slot 2 reaches steps_since_spec == 12 -> automatically re-probed!
    slots[2].steps_since_spec = 12;
    auto r2 = hybrid_allocate_spipe(slots, 64, 64, 5, 5, cfg);
    CHECK(r2.use_dspark[2] == 1u && r2.k_cap[2] >= 1, "slot 2 automatically re-probed at interval=12!");
    CHECK(r2.n_dspark == 4, "all 4 slots active on re-probe");

    // 10 slots (39-agent stage wave) with dspark_cap=12, k_lo=4, ema_min=0.40 -> all 10 slots draft within 64-row budget!
    cfg.ema_min = 0.40f;
    std::vector<HybridSlotInput> swarm(10);
    for (auto& s : swarm) {
        s.want_spec = true; s.raw_room = 100; s.has_probed = true; s.spec_ema = 0.72f;
    }
    auto r3 = hybrid_allocate_spipe(swarm, 64, 64, 5, 5, cfg);
    CHECK(r3.n_dspark == 10, "39-agent stage wave: all 10 slots use DSpark with dspark_cap=12!");
    CHECK(r3.total_rows == 50 && r3.total_rows <= 64, "10 x (1+4) = 50 rows <= 64 budget");

    if (g_fail == 0) {
        std::printf("ds4_s35_head_p2p_and_reprobe_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
