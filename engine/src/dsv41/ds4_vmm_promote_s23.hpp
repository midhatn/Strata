// Cleanroom Wave S23 Track 1: Active Spilled-Slot HBM2 Auto-Promotion & Proactive Idle-Slot L2 Parking.
//
// Root cause observed under live 43-agent -> 2-agent multi-turn workloads on 8x V100:
//   1. Once a conversation slot spills to zero-copy pinned host RAM during a concurrency burst,
//      it remained permanently trapped on PCIe (~3.2x slower decode & prefill) even after other
//      agents finished and HBM2 chunks could be freed.
//   2. Idle finished conversations remained mapped in HBM2 while an 80 GiB pinned-2M Host KV L2
//      pool sat mostly empty, forcing active conversations to spill instead of parking idle slots.
//
// Policy:
//   - plan_vmm_promote(): decides whether a spilled active slot can be promoted back to full HBM2
//     (c_KV + ik) or HiSparse ik-only HBM2, with hysteresis cooldown to avoid burst thrashing.
//   - pick_proactive_l2_park_victims(): chooses up to max_victims idle non-active VRAM-resident
//     slots (closed first, then LRU) to park to Host KV L2 and release 100% of their HBM2 chunks.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::ds4::s23 {

inline int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    return std::atoi(v);
}

inline bool vmm_promote_enabled() {
    static const bool on = env_int("DS4_KV_VMM_PROMOTE", 1) != 0;
    return on;
}

inline size_t vmm_promote_headroom_chunks() {
    static const size_t h = (size_t) std::clamp(env_int("DS4_KV_VMM_PROMOTE_HEADROOM", 4), 0, 64);
    return h;
}

inline uint64_t vmm_promote_cooldown_ticks() {
    static const uint64_t c = (uint64_t) std::clamp(env_int("DS4_KV_VMM_PROMOTE_COOLDOWN", 4), 0, 256);
    return c;
}

inline bool proactive_l2_park_enabled() {
    static const bool on = env_int("DS4_KV_HOST_PROACTIVE_PARK", 1) != 0;
    return on;
}

inline int proactive_l2_park_pct() {
    static const int p = std::clamp(env_int("DS4_KV_HOST_PARK_PCT", 25), 1, 95);
    return p;
}

inline int proactive_l2_park_max() {
    static const int m = std::clamp(env_int("DS4_KV_HOST_PARK_MAX", 4), 1, 32);
    return m;
}

inline int proactive_l2_hot_protect() {
    static const int h = std::clamp(env_int("DS4_KV_HOST_HOT_PROTECT", 2), 0, 16);
    return h;
}

enum class PromoteAction {
    kNone = 0,
    kPromoteIkOnly = 1,
    kPromoteFull = 2,
};

struct DevVmmBudget {
    size_t avail_chunks = 0;
    size_t need_ckv_chunks = 0;
    size_t need_ik_chunks = 0;
    size_t ik_reserved_chunks = 0;
    size_t ik_used_chunks = 0;
    size_t ik_dynamic_floor_chunks = 0;   // Wave S66-B2: dynamic ik headroom floor (default 0)
};

inline PromoteAction plan_vmm_promote(
    bool slot_spilled,
    bool ckv_spilled,
    bool hisparse_on,
    bool host_mode,
    const std::vector<DevVmmBudget>& devs,
    size_t headroom_chunks,
    uint64_t ticks_since_spill,
    uint64_t cooldown_ticks,
    bool any_other_ik_spilled = false) {
    if (host_mode || (!slot_spilled && !ckv_spilled) || devs.empty()) return PromoteAction::kNone;
    // Wave S66-B3: While any other live slot still has its ik spilled on PCIe, defer promoting
    // c_KV-only spilled slots back to full HBM2 so full-spilled ik slots reclaim HBM2 first.
    if (hisparse_on && !slot_spilled && ckv_spilled && any_other_ik_spilled) return PromoteAction::kNone;

    const bool in_cooldown = (cooldown_ticks > 0 && ticks_since_spill < cooldown_ticks);
    const size_t req_margin = in_cooldown ? std::max<size_t>(headroom_chunks * 4u, 16u) : headroom_chunks;

    bool any_ckv = false;
    bool any_ik = false;
    bool can_full = true;
    bool can_ik_only = (hisparse_on && slot_spilled);

    for (const DevVmmBudget& d : devs) {
        if (d.need_ckv_chunks > 0) any_ckv = true;
        if (d.need_ik_chunks > 0) any_ik = true;

        const size_t need_tot = d.need_ckv_chunks + d.need_ik_chunks;
        if (need_tot > 0) {
            if (d.avail_chunks < need_tot + req_margin) {
                can_full = false;
            } else if (hisparse_on && d.need_ckv_chunks > 0) {
                const size_t ik_used_after = d.ik_used_chunks + d.need_ik_chunks;
                const size_t ik_rem_res =
                    d.ik_reserved_chunks > ik_used_after ? (d.ik_reserved_chunks - ik_used_after) : 0u;
                const size_t ik_guard = std::max(ik_rem_res, d.ik_dynamic_floor_chunks);
                const size_t avail_after = d.avail_chunks - need_tot;
                if (avail_after < ik_guard + req_margin) can_full = false;
            }
        }

        if (can_ik_only && d.need_ik_chunks > 0) {
            if (d.avail_chunks < d.need_ik_chunks + req_margin) can_ik_only = false;
        }
    }

    if (!any_ckv && !any_ik) return PromoteAction::kNone;
    // Wave S66-B3: When multiple slots have ik spilled under HiSparse, promote this slot's ik first
    // instead of consuming 3.6x larger c_KV chunks so every spilled slot gets HBM2 ik first.
    if (hisparse_on && slot_spilled && any_other_ik_spilled && can_ik_only && any_ik) {
        return PromoteAction::kPromoteIkOnly;
    }
    if (can_full) return PromoteAction::kPromoteFull;
    if (can_ik_only && any_ik) return PromoteAction::kPromoteIkOnly;
    return PromoteAction::kNone;
}

struct ParkCandidate {
    int slot = -1;
    bool active = false;
    bool closed = false;
    bool spilled = false;
    size_t tokens = 0;
    uint64_t last_used = 0;
};

// Wave S27.4: Prevent hot-conversation L2 park->restore ping-pong thrashing!
//   - tier 0: closed idle slots (always safe to clear)
//   - tier 1: idle spilled slots (when include_idle_spilled=true: park to L2/L3 + reset so stale spills clear)
//   - tier 2: open idle VRAM-resident slots (ONLY when allow_vram_evict=true, skipping the `hot_protect`
//             most-recently-used non-spilled open idle slots so active multi-turn tool loops stay in HBM2)
inline std::vector<int> pick_proactive_l2_park_victims(
    const std::vector<ParkCandidate>& slots,
    size_t min_tokens,
    int max_victims,
    bool allow_vram_evict = true,
    bool include_idle_spilled = false,
    int hot_protect = 0) {
    std::vector<int> out;
    if (max_victims <= 0 || slots.empty()) return out;

    struct Scored {
        int slot;
        int tier;   // 0 = closed, 1 = idle spilled, 2 = open idle VRAM
        uint64_t last_used;
    };
    std::vector<Scored> cands;
    std::vector<Scored> open_vram;
    cands.reserve(slots.size());
    open_vram.reserve(slots.size());
    for (const ParkCandidate& c : slots) {
        if (c.slot < 0 || c.active || c.tokens == 0) continue;
        if (c.closed) {
            if (!c.spilled || include_idle_spilled) cands.push_back({c.slot, 0, c.last_used});
        } else if (c.spilled) {
            if (include_idle_spilled) cands.push_back({c.slot, 1, c.last_used});
        } else if (allow_vram_evict && c.tokens >= min_tokens) {
            open_vram.push_back({c.slot, 2, c.last_used});
        }
    }
    if (!open_vram.empty()) {
        std::sort(open_vram.begin(), open_vram.end(), [](const Scored& a, const Scored& b) {
            if (a.last_used != b.last_used) return a.last_used < b.last_used;
            return a.slot < b.slot;
        });
        const size_t keep_hot = (hot_protect > 0) ? (size_t) hot_protect : 0u;
        const size_t evictable = open_vram.size() > keep_hot ? (open_vram.size() - keep_hot) : 0u;
        for (size_t i = 0; i < evictable; ++i) cands.push_back(open_vram[i]);
    }
    std::sort(cands.begin(), cands.end(), [](const Scored& a, const Scored& b) {
        if (a.tier != b.tier) return a.tier < b.tier;
        if (a.last_used != b.last_used) return a.last_used < b.last_used;
        return a.slot < b.slot;
    });
    const size_t take = std::min<size_t>((size_t) max_victims, cands.size());
    out.reserve(take);
    for (size_t i = 0; i < take; ++i) out.push_back(cands[i].slot);
    return out;
}

}   // namespace strata::ds4::s23
