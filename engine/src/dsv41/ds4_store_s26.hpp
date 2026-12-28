// Cleanroom Wave S26: Zero-Disk-Wait Prefill Expert Streaming on TP=2 Multi-GPU Systems.
//
// Root cause observed on live 294K-token WS2 prefill (8x V100 TP=2, Wave S25):
//   1. borrow_begin() backed up step st0 from bak_b0 = st0 * tail_step, but saved tail_bak_b0 = b0,
//      causing every slot straddling b0 (or lowered by asymmetric peer min(pv_n)) to fail the
//      tail_bak bounds check (t_off < tail_bak_b0) and read 18.3 GB from NVMe disk (15.5 s stall!).
//   2. flow_push() gated ExpertStore lookup on `l.nm == 1`, completely bypassing the 2 MB THP
//      ExpertStore on all TP=2 layers even though flow_pump() already supports TP=2 slicing & dpart.
//   3. preload_store() did not prioritize lent-tail slots (slot >= n_main) ahead of permanent VRAM
//      slots (slot < n_main), wasting RAM on experts that are never streamed.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::ds4::s26 {

inline int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    return std::atoi(v);
}

inline bool store_tp2_enabled() {
    static const bool on = env_int("DS4_STORE_TP2", 1) != 0;
    return on;
}

inline bool tail_bak_full_step_enabled() {
    static const bool on = env_int("DS4_TAIL_BAK_FULL_STEP", 1) != 0;
    return on;
}

struct TailBakCoverage {
    int st0 = 0;            // first tail step to back up into d.tail_bak
    size_t valid_b0 = 0;    // lowest valid byte offset in d.tail backed up in d.tail_bak
    size_t valid_end = 0;   // exclusive upper byte offset backed up (= tail_bytes)
    size_t restore_b0 = 0;  // exact byte offset borrow_end() must restore to GPU (= b0)
    size_t restore_len = 0; // exact byte length borrow_end() must restore (= tail_bytes - b0)
};

// Compute tail_bak backup range so straddling slots (t_off in [bak_b0, b0)) and 1-step asymmetric
// TP=2 peer min(pv_n) slots are backed up and hit direct pinned DMA, while borrow_end() restores
// only [b0, tail_bytes) with zero extra H2D copy.
inline TailBakCoverage plan_tail_bak_coverage(
    size_t b0,
    size_t tail_bytes,
    size_t tail_step,
    int tail_k,
    size_t tail_bak_cap,
    bool full_step_on) {
    TailBakCoverage out{};
    out.restore_b0 = b0;
    out.restore_len = tail_bytes > b0 ? (tail_bytes - b0) : 0u;
    out.valid_b0 = b0;
    out.valid_end = tail_bytes;
    if (tail_step == 0u || tail_k <= 0 || tail_bytes == 0u || tail_bak_cap == 0u) return out;

    const size_t base_b0 = tail_bytes - std::min(tail_bytes, tail_bak_cap);
    int st = (int) std::min<size_t>((size_t) tail_k, b0 / tail_step);
    if (full_step_on && st > 0) {
        // Include 1 preceding step if it fits within tail_bak_cap (covers asymmetric peer min(pv_n) at 0 ms repeat cost).
        const size_t prev_b0 = (size_t) (st - 1) * tail_step;
        if (prev_b0 >= base_b0 && (tail_bytes - prev_b0) <= tail_bak_cap) {
            --st;
        }
    }
    const size_t cov_b0 = (size_t) st * tail_step;
    if (full_step_on && cov_b0 >= base_b0 && (tail_bytes - cov_b0) <= tail_bak_cap) {
        out.st0 = st;
        out.valid_b0 = cov_b0;
    } else {
        out.st0 = (int) std::min<size_t>((size_t) tail_k, b0 / tail_step);
        out.valid_b0 = b0;
    }
    return out;
}

inline bool tail_bak_covers_expert(
    size_t t_off,
    size_t unit_bytes,
    size_t valid_b0,
    size_t valid_end,
    size_t base_b0) {
    if (valid_end <= valid_b0 || unit_bytes == 0u) return false;
    return t_off >= valid_b0 && t_off >= base_b0 && (t_off + unit_bytes) <= valid_end;
}

// Preload priority tier for ExpertStore:
//   0 = CPU-lane experts (slot < 0, seen in profile)
//   1 = Lent-tail VRAM experts (slot >= n_main, evicted on every chunked prefill!)
//   2 = Unseen CPU-lane experts (slot < 0, profile == 0)
//   3 = Permanent VRAM experts (0 <= slot < n_main, only streamed if evicted by expert_cache)
inline int preload_tier(int slot, int n_main, uint32_t prof_count) {
    if (slot < 0) return prof_count > 0 ? 0 : 2;
    if (n_main >= 0 && slot >= n_main) return 1;
    return 3;
}

enum class FlowRamSource {
    kFile = 0,
    kStaticRam = 1,
    kTailBakDirect = 2,
    kExpertStore = 3,
};

// Choose fastest zero-disk RAM source for a streamed expert in flow_push().
// Priority: static RAM copy -> tail_bak direct pinned DMA (half_blob, 0 staging memcpy) -> ExpertStore (TP=1 & TP=2) -> file.
inline FlowRamSource choose_flow_ram_source(
    bool in_static_ram,
    bool in_tail_bak,
    bool in_store,
    int nm,
    bool store_tp2_on) {
    if (in_static_ram) return FlowRamSource::kStaticRam;
    if (in_tail_bak) return FlowRamSource::kTailBakDirect;
    if (in_store && (nm == 1 || store_tp2_on)) return FlowRamSource::kExpertStore;
    return FlowRamSource::kFile;
}

}   // namespace strata::ds4::s26
