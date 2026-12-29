// Cleanroom Wave S66 Track B: True ik-First Active-Slot c_KV Eviction, Dynamic ik Headroom Floor,
// HiSparse-Safe feed_windows() Gate, and S23 ik-First Auto-Promotion Priority.
//
// Motivation:
//   Under high-concurrency HiSparse workloads (e.g., 96+ active conversations sharing a VMM KV pool
//   where c_KV row size is 3.60x larger than ik row size):
//     1. Static 1M-token ik_reserved_chunks drops to 0 remaining protection once combined active tokens
//        exceed 1M, allowing c_KV allocations to drain free_chunks to 0 and starve ik growth.
//     2. When an ik allocation hits 0 free chunks while all resident slots are active, legacy eviction
//        skipped active slots and immediately fell back to full-spilling the requester's own ik to RAM.
//     3. feed_windows() gated 4-stage pipelining on !kv_slot_is_spilled(s), which also blocked HiSparse
//        c_KV-only spilled slots whose ik remains 100% in GPU HBM2.
//
// Policy:
//   - Fix B1 (pick_hisparse_evict_victim): For ik allocations under HiSparse, evict strictly in order:
//       Tier 1: Inactive non-ckv-spilled slot (c_KV-only, NEVER evicting its ik)
//       Tier 2: Active other slot (o2 != self_s, c_KV-only, exclusive chunks -> largest c_KV -> LRU)
//       Tier 2b: Self slot (self_s, c_KV-only) before ANY ik spill
//       Tier 3: Inactive full spill (last resort only when zero c_KV chunks remain anywhere)
//     For c_KV allocations under HiSparse: Tier 1 inactive c_KV-only ONLY (never evicts active c_KV
//     or any slot's ik; falls back to self c_KV-only spill).
//   - Fix B2 (compute_dynamic_ik_floor_chunks): Maintains a configurable free-chunk floor for ongoing
//     ik growth (max of percentage of total_chunks and per-open-slot KiB budget, capped at total/2)
//     so c_KV never drains the pool to 0 even when total active tokens exceed 1M.
//   - Fix B3 (feed_windows_pipe_allowed + order_promote_candidates): Allows 4-stage pipelined
//     feed_windows() when only c_KV is spilled (ik in HBM2), while blocking full-spilled slots;
//     prioritizes full-spilled (ik on PCIe) slots ahead of c_KV-only spilled slots during S23 promotion.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::ds4::s66 {

inline int hisparse_env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    return std::atoi(v);
}

// Fix B1 toggle: allow ik allocations to evict ONLY c_KV from an active slot (after syncing GPU streams)
// when no inactive c_KV victim exists. Default ON (1).
inline bool hisparse_active_ckv_evict_enabled() {
    static const bool on = hisparse_env_int("DS4_HISPARSE_ACTIVE_CKV_EVICT", 1) != 0;
    return on;
}

// Fix B2 toggle: percentage of per-device VMM total_chunks kept as dynamic free headroom for ik growth
// once combined tokens exceed the static 1M ik_reserved_chunks. Default 10% (clamped [0, 50]).
inline int hisparse_ik_floor_pct() {
    static const int pct = std::clamp(hisparse_env_int("DS4_HISPARSE_IK_FLOOR_PCT", 10), 0, 50);
    return pct;
}

// Fix B2 per-open-slot KiB headroom floor (e.g. 256 KiB/slot -> 12 chunks at 96 slots, 32 chunks at 256 slots).
// Combined via max(pct_floor, slot_floor) and capped at total_chunks / 2. Default 256 KiB (clamped [0, 4096]).
inline size_t hisparse_ik_floor_kib_per_slot() {
    static const size_t kib = (size_t) std::clamp(hisparse_env_int("DS4_HISPARSE_IK_FLOOR_KIB_PER_SLOT", 256), 0, 4096);
    return kib;
}

// Fix B3 toggle: allow 4-stage pipelined feed_windows() on HiSparse c_KV-only spilled slots (ik in HBM2).
// Default ON (1).
inline bool hisparse_pipe_feed_win_enabled() {
    static const bool on = hisparse_env_int("DS4_HISPARSE_PIPE_FEED_WIN", 1) != 0;
    return on;
}

// Compute dynamic free-chunk headroom floor that c_KV allocations must leave for ongoing ik growth
// even after ik_mapped_chunks >= ik_reserved_chunks (>1M combined tokens across concurrent slots).
// Note: actual ik allocations are NEVER blocked by this floor; only c_KV growth is gated.
inline size_t compute_dynamic_ik_floor_chunks(
    size_t total_chunks,
    size_t gran_bytes,
    size_t open_slots,
    int floor_pct,
    size_t per_slot_kib) {
    if (total_chunks == 0u) return 0u;
    const int pct = std::clamp(floor_pct, 0, 50);
    const size_t pct_chunks = (pct > 0) ? ((total_chunks * (size_t) pct + 99u) / 100u) : 0u;
    size_t slot_chunks = 0u;
    if (open_slots > 0u && per_slot_kib > 0u && gran_bytes > 0u) {
        const size_t gran_kib = (gran_bytes >= 1024u) ? (gran_bytes / 1024u) : 1u;
        const size_t want_kib = open_slots * per_slot_kib;
        slot_chunks = (want_kib + gran_kib - 1u) / gran_kib;
    }
    const size_t raw = std::max(pct_chunks, slot_chunks);
    const size_t cap = total_chunks / 2u;
    return std::min(raw, cap);
}

inline size_t effective_ik_guard_chunks(
    size_t ik_reserved_chunks,
    size_t ik_mapped_chunks,
    size_t dynamic_floor_chunks) {
    const size_t static_need =
        (ik_reserved_chunks > ik_mapped_chunks) ? (ik_reserved_chunks - ik_mapped_chunks) : 0u;
    return std::max(static_need, dynamic_floor_chunks);
}

// ---- Fix B1: True ik-First Multi-Tier HiSparse Eviction Policy ----

enum class EvictTier : int {
    kNone = 0,
    kInactiveCkvOnly = 1,   // Phase 1: inactive slot, spill ONLY c_KV (preserves its ik in HBM2)
    kActiveCkvOnly   = 2,   // Phase 2: active other slot (o2 != self_s), spill ONLY c_KV (largest HBM2 c_KV -> LRU)
    kSelfCkvOnly     = 3,   // Phase 2b: self slot (self_s), spill ONLY own c_KV before any ik spill
    kInactiveFull    = 4,   // Phase 3: inactive slot full spill (only when zero c_KV chunks exist anywhere)
};

struct EvictSlotInfo {
    int slot = -1;
    bool active = false;          // present in active_mask
    bool closed = false;          // seq_closed[slot]
    bool held = false;            // sqs[slot].slot_held
    bool slot_spilled = false;    // kv_slot_spilled[slot] (full spill: ik + c_KV on host)
    bool ckv_spilled = false;     // kv_ckv_spilled[slot] (c_KV already on host)
    bool ckv_has_any = false;     // holds >=1 VMM chunk or sub-arena slot in c_KV on dev_i
    bool ckv_has_excl = false;    // spilling c_KV immediately reclaims >=1 chunk (or matching c_KV sub-slot)
    size_t ckv_excl_chunks = 0;   // exclusive VMM chunks + exclusive sub-pages held by c_KV on dev_i
    size_t ckv_total_chunks = 0;  // total VMM chunks + sub-pages held by c_KV on dev_i
    bool ik_has_any = false;      // holds >=1 VMM chunk or sub-arena slot in ik on dev_i
    bool ik_has_excl = false;     // spilling ik immediately reclaims >=1 chunk (or matching ik sub-slot)
    uint64_t last_touch = 0;      // seq_touch[slot] (smaller = older / LRU)
};

struct EvictDecision {
    int victim = -1;
    bool ckv_only = false;
    EvictTier tier = EvictTier::kNone;
};

inline bool slot_mask_tested(const uint64_t mask[4], int slot) {
    if (mask == nullptr || slot < 0 || slot >= 256) return false;
    return ((mask[slot >> 6] >> (slot & 63)) & 1ULL) != 0ULL;
}

inline EvictDecision pick_hisparse_evict_victim(
    const std::vector<EvictSlotInfo>& slots,
    int self_s,
    bool requester_is_ik,
    bool hisparse_on,
    bool active_ckv_evict_on,
    const uint64_t* tried_ckv = nullptr,
    const uint64_t* tried_full = nullptr) {
    // Mode A: Legacy non-HiSparse eviction (inactive full-spill only).
    if (!hisparse_on) {
        int best = -1;
        int best_sub = 99;
        uint64_t best_ts = UINT64_MAX;
        for (const EvictSlotInfo& c : slots) {
            if (c.slot < 0 || c.slot == self_s || c.active || c.slot_spilled) continue;
            if (slot_mask_tested(tried_full, c.slot)) continue;
            const bool has_any = c.ckv_has_any || c.ik_has_any;
            if (!has_any) continue;
            const bool has_excl = c.ckv_has_excl || c.ik_has_excl;
            const int sub = (has_excl ? 0 : 3) + (c.closed ? 0 : (!c.held ? 1 : 2));
            if (best < 0 || sub < best_sub || (sub == best_sub && c.last_touch < best_ts) ||
                (sub == best_sub && c.last_touch == best_ts && c.slot < best)) {
                best = c.slot;
                best_sub = sub;
                best_ts = c.last_touch;
            }
        }
        if (best >= 0) return {best, false, EvictTier::kInactiveFull};
        return {};
    }

    // Phase 1 (both c_KV and ik requesters under HiSparse):
    // Evict ONLY c_KV from an inactive non-ckv-spilled slot (NEVER touching its ik).
    {
        int best = -1;
        int best_sub = 99;
        uint64_t best_ts = UINT64_MAX;
        size_t best_excl = 0u;
        for (const EvictSlotInfo& c : slots) {
            if (c.slot < 0 || c.slot == self_s || c.active || c.slot_spilled || c.ckv_spilled) continue;
            if (!c.ckv_has_any) continue;
            if (slot_mask_tested(tried_ckv, c.slot)) continue;
            const int sub = (c.ckv_has_excl ? 0 : 3) + (c.closed ? 0 : (!c.held ? 1 : 2));
            const bool better =
                (best < 0) ||
                (sub < best_sub) ||
                (sub == best_sub && c.last_touch < best_ts) ||
                (sub == best_sub && c.last_touch == best_ts && c.ckv_excl_chunks > best_excl) ||
                (sub == best_sub && c.last_touch == best_ts && c.ckv_excl_chunks == best_excl && c.slot < best);
            if (better) {
                best = c.slot;
                best_sub = sub;
                best_ts = c.last_touch;
                best_excl = c.ckv_excl_chunks;
            }
        }
        if (best >= 0) return {best, true, EvictTier::kInactiveCkvOnly};
    }

    // Mode B: c_KV requester under HiSparse MUST NOT evict active slots' c_KV or anyone's ik.
    // Returning kNone causes the caller to spill ONLY its own c_KV, preserving 100% of ik in HBM2.
    if (!requester_is_ik) return {};

    // Mode C: ik requester under HiSparse.
    // Phase 2: Evict ONLY c_KV from an active other slot (o2 != self_s).
    // Ranking: exclusive-reclaimable first -> largest exclusive c_KV chunks -> largest total c_KV chunks
    //          -> oldest last_touch (LRU) -> lowest slot id.
    if (active_ckv_evict_on) {
        int best = -1;
        bool best_has_excl = false;
        size_t best_excl = 0u;
        size_t best_tot = 0u;
        uint64_t best_ts = UINT64_MAX;
        for (const EvictSlotInfo& c : slots) {
            if (c.slot < 0 || c.slot == self_s || !c.active || c.slot_spilled || c.ckv_spilled) continue;
            if (!c.ckv_has_any) continue;
            if (slot_mask_tested(tried_ckv, c.slot)) continue;
            const bool better =
                (best < 0) ||
                (c.ckv_has_excl != best_has_excl ? c.ckv_has_excl :
                 (c.ckv_excl_chunks != best_excl ? (c.ckv_excl_chunks > best_excl) :
                  (c.ckv_total_chunks != best_tot ? (c.ckv_total_chunks > best_tot) :
                   (c.last_touch != best_ts ? (c.last_touch < best_ts) : (c.slot < best)))));
            if (better) {
                best = c.slot;
                best_has_excl = c.ckv_has_excl;
                best_excl = c.ckv_excl_chunks;
                best_tot = c.ckv_total_chunks;
                best_ts = c.last_touch;
            }
        }
        if (best >= 0) return {best, true, EvictTier::kActiveCkvOnly};
    }

    // Phase 2b: Before spilling ANY slot's ik (inactive or self), spill self_s's own c_KV if it still
    // holds VMM/sub-arena c_KV chunks on this device! Keeps 100% of all slots' ik in HBM2.
    for (const EvictSlotInfo& c : slots) {
        if (c.slot != self_s) continue;
        if (!c.slot_spilled && !c.ckv_spilled && c.ckv_has_any && !slot_mask_tested(tried_ckv, c.slot)) {
            return {c.slot, true, EvictTier::kSelfCkvOnly};
        }
        break;
    }

    // Phase 3: Last resort before self full-spill â€” ZERO c_KV chunks exist anywhere to reclaim,
    // so fall back to full-spilling an inactive slot (if any inactive slot holds ik chunks).
    {
        int best = -1;
        int best_sub = 99;
        uint64_t best_ts = UINT64_MAX;
        for (const EvictSlotInfo& c : slots) {
            if (c.slot < 0 || c.slot == self_s || c.active || c.slot_spilled) continue;
            if (slot_mask_tested(tried_full, c.slot)) continue;
            const bool has_any = c.ckv_has_any || c.ik_has_any;
            if (!has_any) continue;
            const bool has_excl = c.ckv_has_excl || c.ik_has_excl;
            const int sub = (has_excl ? 0 : 3) + (c.closed ? 0 : (!c.held ? 1 : 2));
            if (best < 0 || sub < best_sub || (sub == best_sub && c.last_touch < best_ts) ||
                (sub == best_sub && c.last_touch == best_ts && c.slot < best)) {
                best = c.slot;
                best_sub = sub;
                best_ts = c.last_touch;
            }
        }
        if (best >= 0) return {best, false, EvictTier::kInactiveFull};
    }

    return {};
}

// ---- Fix B3: HiSparse-Safe feed_windows() Gate & S23 Promotion Ordering ----

// Returns true iff 4-stage pipelined feed_windows() is allowed for a conversation slot:
//   - HBM2-resident (slot_spilled=false, ckv_spilled=false): allowed.
//   - HiSparse c_KV-only spilled (slot_spilled=false, ckv_spilled=true): allowed when hisparse_pipe_win_on=true
//     (ik is 100% in GPU HBM2 and c_KV reads are coalesced by DS4_SPILL_GATHER_TOPK=1).
//   - Full-spilled (slot_spilled=true): blocked (ik on PCIe would contend across all 4 pairs).
inline bool feed_windows_pipe_allowed(bool ik_spilled, bool ckv_spilled, bool hisparse_pipe_win_on) {
    if (ik_spilled) return false;
    if (ckv_spilled && !hisparse_pipe_win_on) return false;
    return true;
}

struct PromoteSlotInfo {
    int slot = -1;
    bool ik_spilled = false;    // kv_slot_spilled[slot] (highest priority!)
    bool ckv_spilled = false;   // kv_ckv_spilled[slot] (lower priority)
    uint64_t last_touch = 0;    // higher = more recently used
};

// Orders slots in a batch so full-spilled (ik on PCIe) slots are promoted/ensured BEFORE
// c_KV-only spilled slots, and both before resident slots (tie-break: MRU first, then slot id).
inline std::vector<int> order_promote_candidates(const std::vector<PromoteSlotInfo>& cands) {
    std::vector<PromoteSlotInfo> sorted = cands;
    auto prio = [](const PromoteSlotInfo& p) -> int {
        if (p.ik_spilled) return 0;
        if (p.ckv_spilled) return 1;
        return 2;
    };
    std::sort(sorted.begin(), sorted.end(), [&](const PromoteSlotInfo& a, const PromoteSlotInfo& b) {
        const int pa = prio(a);
        const int pb = prio(b);
        if (pa != pb) return pa < pb;
        if (a.last_touch != b.last_touch) return a.last_touch > b.last_touch;
        return a.slot < b.slot;
    });
    std::vector<int> out;
    out.reserve(sorted.size());
    for (const PromoteSlotInfo& p : sorted) out.push_back(p.slot);
    return out;
}

}   // namespace strata::ds4::s66
