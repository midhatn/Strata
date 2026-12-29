// Copyright (c) 2026 Strata contributors (MIT License).
// engine/src/dsv41/ds4_s68_vmm_ckv.hpp - Wave S68-C:
//   1. Elastic VMM rematerialization OOM recovery (graph-cache reclaim + retry + peer-device fallback)
//      preventing LIFO head-of-line lockup when one rank of a DS4_KV_TP_SHARE pair runs tight on VRAM.
//   2. YOCO cross-layer + NVLink TP=2 shared spilled-c_KV top-of-scratch gather cache (+0 B VRAM, 0-ULP)
//      and coalesced uint4 gather enablement for T=41..64 (hb*S == 1) on V100 sm_70.
// Pure C++ host policy header (zero CUDA header dependency; 100% pure-CPU unit testable).
#pragma once

#include "ds4_idx_s25.hpp"
#include "ds4_mla_s20.cuh"
#include "ds4_s68_voltasm.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::ds4::s68 {

// Reserved slot 14 of Dev::s16_flags (kNumFlags = 16; slots 0..13 used by S16).
// Signals rank-0 -> rank-1 completion of gather_spilled_fp4_ckv_kernel into d0.mscr.rows (+0 B VRAM).
constexpr int kSpillGatherDoneFlagSlot = 14;

inline bool parse_vmm_env_bool(const char* val, bool dflt) noexcept {
    if (val == nullptr || val[0] == '\0') return dflt;
    return std::atoi(val) != 0;
}

inline bool vmm_elastic_oom_fix_enabled() noexcept {
    static const bool on = parse_vmm_env_bool(std::getenv("DS4_VMM_ELASTIC_OOM_FIX"), true);
    return on;
}

inline bool spill_gather_yoco_cache_enabled() noexcept {
    static const bool on = parse_vmm_env_bool(std::getenv("DS4_SPILL_GATHER_YOCO_CACHE"), true);
    return on;
}

inline bool spill_gather_tp_share_enabled() noexcept {
    static const bool on = parse_vmm_env_bool(std::getenv("DS4_SPILL_GATHER_TP_SHARE"), true);
    return on;
}

inline bool spill_gather_coalesce_h32_enabled() noexcept {
    static const bool on = parse_vmm_env_bool(
        std::getenv("DS4_SPILL_GATHER_COALESCE_H32"),
        spill_gather_yoco_cache_enabled());
    return on;
}

// ============================================================================
// S68-C1: Elastic VMM Remat OOM Graph-Reclaim + Peer-Device Fallback
// ============================================================================
enum class SlabCreateStatus : int {
    kOk = 0,
    kOom = 1,
    kHardError = 2,
};

struct ElasticAcquireResult {
    SlabCreateStatus status = SlabCreateStatus::kOom;
    int loc_id = -1;
    bool reclaimed_graphs = false;
    bool used_peer_fallback = false;
    int oom_attempts = 0;
};

// Acquire one released 2 MiB VMM slab from `released_dev_ids` with deterministic OOM recovery:
//   - When `oom_fix_enabled == false`: preserves exact legacy LIFO `.back()` pop/push behavior.
//   - When `oom_fix_enabled == true`:
//       1. Selects candidate index from `released_dev_ids` (preferring `prefer_dev_id` from the back if >= 0,
//          otherwise `.back()`).
//       2. On `kOom`: calls `reclaim_graphs_fn(loc_id)` once per distinct `loc_id` and retries `try_create_fn(loc_id)`.
//       3. If still `kOom`, defers the failed `loc_id` and scans remaining `released_dev_ids` for any distinct
//          peer device ID (avoiding LIFO head-of-line lockup on a full GPU while its TP peer still has free VRAM!).
//       4. Any deferred failed `loc_id` entries are re-inserted at the FRONT of `released_dev_ids` so subsequent
//          calls prioritize healthy peer entries at the back without leaking or duplicating any entry.
template <typename TryCreateFn, typename ReclaimGraphsFn>
inline ElasticAcquireResult acquire_released_slab_with_fallback(
    std::vector<int>& released_dev_ids,
    int prefer_dev_id,
    bool oom_fix_enabled,
    TryCreateFn&& try_create_fn,
    ReclaimGraphsFn&& reclaim_graphs_fn) {
    ElasticAcquireResult res{};
    if (released_dev_ids.empty()) {
        res.status = SlabCreateStatus::kOom;
        return res;
    }

    auto pick_index = [&](const int* skip_devs, int n_skip, int pref) -> size_t {
        auto is_skipped = [&](int id) -> bool {
            for (int k = 0; k < n_skip; ++k) {
                if (skip_devs[k] == id) return true;
            }
            return false;
        };
        if (pref >= 0 && !is_skipped(pref)) {
            for (size_t i = released_dev_ids.size(); i-- > 0;) {
                if (released_dev_ids[i] == pref) return i;
            }
        }
        for (size_t i = released_dev_ids.size(); i-- > 0;) {
            if (!is_skipped(released_dev_ids[i])) return i;
        }
        return released_dev_ids.size();
    };

    if (!oom_fix_enabled) {
        const int loc_id = released_dev_ids.back();
        released_dev_ids.pop_back();
        const SlabCreateStatus st = try_create_fn(loc_id);
        if (st == SlabCreateStatus::kOk) {
            res.status = SlabCreateStatus::kOk;
            res.loc_id = loc_id;
            return res;
        }
        released_dev_ids.push_back(loc_id);
        res.status = st;
        res.loc_id = loc_id;
        res.oom_attempts = (st == SlabCreateStatus::kOom) ? 1 : 0;
        return res;
    }

    int failed_devs[16] = {};
    int n_failed_devs = 0;
    std::vector<int> deferred_ids;
    deferred_ids.reserve(4);
    int first_loc_id = -1;

    while (!released_dev_ids.empty()) {
        const size_t idx = pick_index(failed_devs, n_failed_devs, prefer_dev_id);
        if (idx >= released_dev_ids.size()) break;
        const int loc_id = released_dev_ids[idx];
        released_dev_ids.erase(released_dev_ids.begin() + (ptrdiff_t) idx);
        if (first_loc_id < 0) first_loc_id = loc_id;

        SlabCreateStatus st = try_create_fn(loc_id);
        if (st == SlabCreateStatus::kOom) {
            ++res.oom_attempts;
            if (reclaim_graphs_fn(loc_id)) {
                res.reclaimed_graphs = true;
                st = try_create_fn(loc_id);
                if (st == SlabCreateStatus::kOom) ++res.oom_attempts;
            }
        }
        if (st == SlabCreateStatus::kOk) {
            if (!deferred_ids.empty()) {
                released_dev_ids.insert(released_dev_ids.begin(), deferred_ids.begin(), deferred_ids.end());
            }
            res.status = SlabCreateStatus::kOk;
            res.loc_id = loc_id;
            res.used_peer_fallback = (first_loc_id >= 0 && loc_id != first_loc_id);
            return res;
        }
        if (st == SlabCreateStatus::kHardError) {
            released_dev_ids.push_back(loc_id);
            if (!deferred_ids.empty()) {
                released_dev_ids.insert(released_dev_ids.begin(), deferred_ids.begin(), deferred_ids.end());
            }
            res.status = SlabCreateStatus::kHardError;
            res.loc_id = loc_id;
            return res;
        }
        // Still OOM on loc_id: remember it so we move on to any distinct peer device ID.
        deferred_ids.push_back(loc_id);
        if (n_failed_devs < 16) failed_devs[n_failed_devs++] = loc_id;
    }

    if (!deferred_ids.empty()) {
        released_dev_ids.insert(released_dev_ids.begin(), deferred_ids.begin(), deferred_ids.end());
    }
    res.status = SlabCreateStatus::kOom;
    res.loc_id = first_loc_id;
    return res;
}

// ============================================================================
// S68-C3: Top-of-Scratch Spill Gather Layout + YOCO / TP-Shared Cache
// ============================================================================
inline bool should_use_spill_gather(int hb, int n_splits, bool allow_single_use) noexcept {
    const int uses = hb * n_splits;
    return allow_single_use ? (uses >= 1) : (uses > 1);
}

// Compute exact byte footprint of sparse_attn_v8 split-KV partial buffers [part_o | part_ml]
// at the low end [0, part_bytes) of AttnScratch::rows.
inline size_t compute_v8_part_bytes(int heads, int T, int explicit_total_max, int sm_cnt,
                                    size_t scr_bytes, bool has_done_buf,
                                    bool h8_dec_on, bool fused_reduce_on,
                                    int64_t h8_min_ctx_t1,
                                    bool asym_enabled = v8_asym_split_enabled()) noexcept {
    if (heads <= 0 || (heads % 8) != 0 || T < 1 || T > 64) return 0u;
    int64_t ctx_est = 0;
    int total_eff = 0;
    strata::ds4::mla_s20::estimate_v8_ctx_and_total(
        false, 0, 0, 0, 0, T, explicit_total_max, ctx_est, total_eff);
    const bool has_scr = (scr_bytes > 0u);
    const size_t avail_f = scr_bytes / sizeof(float);
    const auto aplan = plan_v8_asym_split(
        heads, T, total_eff, sm_cnt, avail_f, has_scr, has_done_buf,
        h8_dec_on, fused_reduce_on, ctx_est, h8_min_ctx_t1, asym_enabled);
    if (aplan.max_splits <= 1) return 0u;
    return (size_t) T * (size_t) aplan.max_splits * (size_t) heads * (size_t) (512 + 2) * sizeof(float);
}

// Plan a 256-byte-aligned spill-gather region anchored at the HIGH END [ckv_off, scr_bytes) of AttnScratch::rows.
// Because `ckv_offset_b` and `sel_offset_b` depend ONLY on `(T, kcap, spilled_mask, scr_bytes)` and NEVER on
// `part_bytes`, consecutive YOCO layers (and TP=2 peer ranks with asymmetric head counts) share the exact same
// gathered FP4 c_KV + remapped sel buffer with zero overlap against `[0, max_part_bytes)`.
inline strata::ds4::s25::SpillGatherPlan plan_spill_gather_top(
    int T,
    int kcap,
    uint64_t spilled_mask,
    size_t scr_bytes,
    size_t max_part_bytes,
    bool enabled) noexcept {
    strata::ds4::s25::SpillGatherPlan out{};
    for (int i = 0; i < 64; ++i) out.slot_of_t[i] = -1;
    if (!enabled || spilled_mask == 0u || T < 1 || T > 64 || kcap <= 0 || scr_bytes == 0u) return out;

    int n_sp = 0;
    for (int t = 0; t < T; ++t) {
        if ((spilled_mask & (uint64_t{1} << t)) != 0u) {
            out.slot_of_t[t] = n_sp++;
        }
    }
    if (n_sp <= 0) return out;

    const size_t ckv_aligned = strata::ds4::s25::align256_b(
        (size_t) n_sp * (size_t) kcap * strata::ds4::s25::kFp4CkvRowBytes);
    const size_t sel_aligned = strata::ds4::s25::align256_b(
        (size_t) T * (size_t) kcap * sizeof(int));
    const size_t need_top = ckv_aligned + sel_aligned;
    const size_t usable_top = scr_bytes & ~size_t(255u);
    const size_t low_end = strata::ds4::s25::align256_b(max_part_bytes);
    if (usable_top < need_top) return out;

    const size_t sel_off = usable_top - sel_aligned;
    const size_t ckv_off = sel_off - ckv_aligned;
    if (ckv_off < low_end) return out;

    out.active = true;
    out.n_spilled = n_sp;
    out.kcap = kcap;
    out.ckv_offset_b = ckv_off;
    out.sel_offset_b = sel_off;
    out.total_end_b = usable_top;
    return out;
}

inline uint64_t mix_u64(uint64_t h, uint64_t v) noexcept {
    v ^= v >> 30;
    v *= 0xbf58476d1ce4e5b9ull;
    v ^= v >> 27;
    v *= 0x94d049bb133111ebull;
    v ^= v >> 31;
    return h ^ (v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
}

// Order-sensitive hash over rank-invariant per-row metadata (seq id, pos, nsel, pfx_n).
// Guaranteed identical on both mi == 0 and mi == 1 of a TP=2 pair.
inline uint64_t hash_spill_rows(const int* rseq, const int64_t* rpos,
                                const int* nsel, const int* pfx_n, int T) noexcept {
    uint64_t h = 0x243f6a8885a308d3ull;
    h = mix_u64(h, (uint64_t) (uint32_t) T);
    for (int t = 0; t < T; ++t) {
        const uint64_t s = rseq != nullptr ? (uint64_t) (uint32_t) rseq[t] : 0ull;
        const uint64_t p = rpos != nullptr ? (uint64_t) rpos[t] : 0ull;
        const uint64_t n = nsel != nullptr ? (uint64_t) (uint32_t) nsel[t] : 0ull;
        const uint64_t x = pfx_n != nullptr ? (uint64_t) (uint32_t) pfx_n[t] : 0ull;
        h = mix_u64(h, (s << 32) | n);
        h = mix_u64(h, p ^ (x << 40));
    }
    return h;
}

struct SpillYocoKey {
    unsigned win = 0u;
    int pass = -1;
    int src_idx = -1;
    uint64_t topk_epoch = 0ull;
    int r0 = 0;
    int T = 0;
    int sel_stride = 0;
    int kcap = 0;
    uint64_t spilled_mask = 0ull;
    uint64_t rows_hash = 0ull;
    bool tp_shared = false;

    bool operator==(const SpillYocoKey& o) const noexcept {
        return win == o.win && pass == o.pass && src_idx == o.src_idx &&
               topk_epoch == o.topk_epoch && r0 == o.r0 && T == o.T &&
               sel_stride == o.sel_stride && kcap == o.kcap &&
               spilled_mask == o.spilled_mask && rows_hash == o.rows_hash &&
               tp_shared == o.tp_shared;
    }
};

struct SpillYocoCache {
    bool valid = false;
    SpillYocoKey key{};
    strata::ds4::s25::SpillGatherPlan plan{};
    uint8_t* ckv_base = nullptr;
    int* sel_base = nullptr;
    uint64_t hits = 0ull;
    uint64_t misses = 0ull;

    void invalidate() noexcept {
        valid = false;
        ckv_base = nullptr;
        sel_base = nullptr;
    }

    bool matches(const SpillYocoKey& k, size_t cur_part_bytes) const noexcept {
        if (!valid || !plan.active || ckv_base == nullptr || sel_base == nullptr) return false;
        if (!(key == k)) return false;
        const size_t low_end = strata::ds4::s25::align256_b(cur_part_bytes);
        return plan.ckv_offset_b >= low_end;
    }

    void store(const SpillYocoKey& k, const strata::ds4::s25::SpillGatherPlan& p,
               uint8_t* dst_ckv, int* dst_sel) noexcept {
        key = k;
        plan = p;
        ckv_base = dst_ckv;
        sel_base = dst_sel;
        valid = p.active && dst_ckv != nullptr && dst_sel != nullptr;
    }
};

}  // namespace strata::ds4::s68
