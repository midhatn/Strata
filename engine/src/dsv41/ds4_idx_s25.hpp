// Cleanroom Wave S25:
//   Track 1 (1CatRT #2079): Volta SM70 Regrouped Mode-A Indexer (T=2..4 regkey<4>, lower regkey threshold 4 -> 2)
//           Cuts HBM2 indexer key reads by 2x-3x on speculative verify (T=2..3) and 2..3-agent shared-prefix decode.
//   Track 2 (HorizonKV): Coalesced 128-bit Top-K GPU Gather for Spilled c_KV slots inside existing AttnScratch (0 B VRAM)
//           Reads each selected FP4 c_KV row (288 B) ONCE over PCIe instead of 4x-16x across head groups & splits (0-ULP).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::ds4::s25 {

inline int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    return std::atoi(v);
}

inline int idx_regkey_min_t() {
    static const int v = std::clamp(env_int("DS4_IDX_REGKEY_MIN_T", 2), 2, 16);
    return v;
}

inline bool spill_gather_enabled() {
    static const bool on = env_int("DS4_SPILL_GATHER_TOPK", 1) != 0;
    return on;
}

// Choose T_TILE specialization (4, 16, 32, 64) for indexer_m8n8k4_regkey_kernel<T_TILE>.
// Returns 0 if T_cnt < min_t (caller falls back to stream kernel).
inline int choose_regkey_tile(int T_cnt, int bx, int sm_count, int min_t) {
    if (T_cnt < min_t) return 0;
    if (T_cnt <= 4) return 4;
    if (T_cnt > 32 && bx >= sm_count) return 64;
    if (T_cnt > 16 && bx >= sm_count) return 32;
    return 16;
}

struct SpillGatherPlan {
    bool active = false;
    int n_spilled = 0;          // number of queries t in [0, T) that have spilled c_KV
    int kcap = 0;               // max selected rows per query
    size_t ckv_offset_b = 0;    // 256-byte aligned byte offset in scr->rows for gathered FP4 c_KV [n_spilled * kcap * 288]
    size_t sel_offset_b = 0;    // 256-byte aligned byte offset in scr->rows for remapped sel [T * kcap * 4]
    size_t total_end_b = 0;     // total bytes consumed from scr->rows (must be <= scr_bytes)
    int slot_of_t[64] = {};     // maps query t -> compact spilled slot [0..n_spilled-1], or -1 if HBM2 resident
};

constexpr size_t kFp4CkvRowBytes = 288u;   // kv_row_bytes(kKvFp4, 512) = 256 + 32

inline size_t align256_b(size_t x) { return (x + 255u) & ~size_t(255u); }

// Pure layout & eligibility planner for HorizonKV-style coalesced Top-K host->GPU gather into existing AttnScratch.
// Places gathered c_KV + remapped sel strictly AFTER part_bytes (part_o + part_ml) with 256-byte alignment (0 B extra VRAM).
inline SpillGatherPlan plan_spill_gather(
    int T,
    int kcap,
    uint64_t spilled_mask,
    size_t scr_bytes,
    size_t part_bytes,
    bool enabled) {
    SpillGatherPlan out{};
    for (int i = 0; i < 64; ++i) out.slot_of_t[i] = -1;
    if (!enabled || spilled_mask == 0u || T < 1 || T > 64 || kcap <= 0 || scr_bytes == 0u) return out;

    int n_sp = 0;
    for (int t = 0; t < T; ++t) {
        if ((spilled_mask & (uint64_t{1} << t)) != 0u) {
            out.slot_of_t[t] = n_sp++;
        }
    }
    if (n_sp <= 0) return out;

    const size_t ckv_off = align256_b(part_bytes);
    const size_t ckv_bytes = (size_t) n_sp * (size_t) kcap * kFp4CkvRowBytes;
    const size_t sel_off = align256_b(ckv_off + ckv_bytes);
    const size_t sel_bytes = (size_t) T * (size_t) kcap * sizeof(int);
    const size_t end_b = align256_b(sel_off + sel_bytes);

    if (end_b > scr_bytes) return out;

    out.active = true;
    out.n_spilled = n_sp;
    out.kcap = kcap;
    out.ckv_offset_b = ckv_off;
    out.sel_offset_b = sel_off;
    out.total_end_b = end_b;
    return out;
}

}   // namespace strata::ds4::s25
