// Copyright (c) 2026 Strata contributors (MIT License).
// engine/src/dsv41/ds4_s69_vmm_guard.hpp - Wave S69-VMM:
//   1. Pure-CPU host pre-launch VMM invariant validator (DS4_VMM_PRECHECK=1, toggleable 0|1)
//      checking owner/slave TP=2 pointer parity, bound srcs mirror parity, live SharedKvPrefix
//      coverage, and backing-mode (VMM chunks / sub-arena / slab / host-spill) capacity before
//      forward_chunks, forward_chunks_batch, and pipe_*_submit dispatch.
//   2. Zero-hot-path-cost fatal-error VMM VA-table formatting & fault-VA resolver so any Xid 31
//      FAULT_PDE VA maps deterministically to exact (slot, src, dev, chunk, row) on hit #1.
//   3. Exact Stop/Yield state transition helper for forward_chunks_batch (matching forward_chunks
//      halt_flag + max(1, halt_seen + 1) yield semantics), materialize_shared_pfx slave skip
//      predicate, DS4_VMM_PEER_MAP_SYNC=0|1 toggle, and DS4_VMM_TOPK_CHECK=0|1 bounds helpers.
// Pure C++20 host header (zero CUDA header dependency; 100% pure-CPU unit testable).
#pragma once

#include "ds4_kv_subarena.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::ds4::s69 {

inline bool parse_vmm_env_bool(const char* val, bool dflt) noexcept {
    if (val == nullptr || val[0] == '\0') return dflt;
    return std::atoi(val) != 0;
}

// Host O(srcs) VMM state pre-check before GPU launch (default ON; toggleable 0|1 for A/B).
inline bool vmm_precheck_enabled() noexcept {
    static const bool on = parse_vmm_env_bool(std::getenv("DS4_VMM_PRECHECK"), true);
    return on;
}

// Sync both owner and TP=2 peer streams after cuMemSetAccess in VMM chunk mapping (default OFF for A/B).
inline bool vmm_peer_map_sync_enabled() noexcept {
    static const bool on = parse_vmm_env_bool(std::getenv("DS4_VMM_PEER_MAP_SYNC"), false);
    return on;
}

// Launch separate tiny diagnostic topk OOB check kernel before sparse_attn (default OFF; +0 B VRAM when off).
inline bool vmm_topk_check_enabled() noexcept {
    static const bool on = parse_vmm_env_bool(std::getenv("DS4_VMM_TOPK_CHECK"), false);
    return on;
}

// Fix 1 predicate: under DS4_KV_TP_SHARE=1, slave rank shares identical VMM destination pointers with
// its owner rank and must be skipped in materialize_shared_pfx() to avoid concurrent unsynchronized copies.
inline bool should_skip_materialize_dev(bool is_vmm_slave) noexcept {
    return is_vmm_slave;
}

// Fix 3 helper: Stop/Yield transition for forward_chunks_batch matching forward_chunks exact contract
// (sets halt_flag=true, preserves stopping priority over yield, and clamps yield halt_k >= 1).
struct BatchHaltState {
    bool stopping = false;
    bool halting = false;
    bool yielding = false;
    bool halt_flag = false;
    int halt_k = INT_MAX;
};

inline void apply_batch_stop_yield(BatchHaltState& st, bool stop, bool yield, int halt_seen) noexcept {
    if (!stop && !yield) return;
    st.stopping = st.stopping || stop;
    st.yielding = !st.stopping;
    st.halting = true;
    if (st.halt_k == INT_MAX) {
        st.halt_k = st.stopping ? (halt_seen + 1) : std::max(1, halt_seen + 1);
    }
    st.halt_flag = true;
}

// ---------------------------------------------------------------------------
// Host Pre-Launch VMM Invariant Validator (O(srcs * owner_devs), zero GPU sync)
// ---------------------------------------------------------------------------
enum class KvBufFailCode : int {
    kOk = 0,
    kSlavePtrMismatch,
    kBoundSrcMismatch,
    kBoundSlaveSrcMismatch,
    kSharedPfxMissing,
    kSharedPfxReleased,
    kSharedPfxShort,
    kSharedPfxNullPtr,
    kSpillPtrMismatch,
    kSpillShort,
    kSlabPtrMismatch,
    kSlabShort,
    kSubPtrMismatch,
    kSubShort,
    kVmmPtrMismatch,
    kVmmInvalidGran,
    kVmmUnmapped,
    kVmmShortChunks,
    kVmmOverflowVa,
};

inline const char* kv_buf_fail_name(KvBufFailCode c) noexcept {
    switch (c) {
        case KvBufFailCode::kOk: return "ok";
        case KvBufFailCode::kSlavePtrMismatch: return "slave_ptr_mismatch";
        case KvBufFailCode::kBoundSrcMismatch: return "bound_src_mismatch";
        case KvBufFailCode::kBoundSlaveSrcMismatch: return "bound_slave_src_mismatch";
        case KvBufFailCode::kSharedPfxMissing: return "shared_pfx_missing";
        case KvBufFailCode::kSharedPfxReleased: return "shared_pfx_released";
        case KvBufFailCode::kSharedPfxShort: return "shared_pfx_short";
        case KvBufFailCode::kSharedPfxNullPtr: return "shared_pfx_null_ptr";
        case KvBufFailCode::kSpillPtrMismatch: return "spill_ptr_mismatch";
        case KvBufFailCode::kSpillShort: return "spill_short";
        case KvBufFailCode::kSlabPtrMismatch: return "slab_ptr_mismatch";
        case KvBufFailCode::kSlabShort: return "slab_short";
        case KvBufFailCode::kSubPtrMismatch: return "sub_ptr_mismatch";
        case KvBufFailCode::kSubShort: return "sub_short";
        case KvBufFailCode::kVmmPtrMismatch: return "vmm_ptr_mismatch";
        case KvBufFailCode::kVmmInvalidGran: return "vmm_invalid_gran";
        case KvBufFailCode::kVmmUnmapped: return "vmm_unmapped";
        case KvBufFailCode::kVmmShortChunks: return "vmm_short_chunks";
        case KvBufFailCode::kVmmOverflowVa: return "vmm_overflow_va";
    }
    return "unknown";
}

struct KvBufAuditView {
    int slot = -1;
    int src_idx = -1;
    int dev_idx = -1;
    bool is_ik = false;
    bool has_peer_slave = false;
    bool tp_idx0_skip = false;   // Pair-0 rank-1 skips ik allocation under DS4_TP_IDX0=1
    bool is_bound_slot = false;
    bool parked = false;

    uint64_t va = 0;
    size_t va_bytes = 0;
    size_t row_bytes = 0;
    size_t gran = 0;
    int ratio = 1;
    int64_t cap = 0;
    size_t mapped_chunks = 0;

    bool in_slab = false;
    uint64_t slab_ptr = 0;
    int64_t slab_rows = 0;

    int sub_page = -1;
    uint64_t sub_ptr = 0;
    int64_t sub_rows = 0;

    uint64_t host_spill = 0;
    size_t host_bytes = 0;

    uint64_t owner_qptr = 0;
    uint64_t slave_qptr = 0;
    uint64_t bound_sptr = 0;
    uint64_t bound_slave_sptr = 0;

    bool has_shared_pfx = false;
    bool shared_pfx_released = false;
    int64_t shared_pfx_pos = 0;
    uint64_t shared_pfx_ptr = 0;

    int64_t slot_pfx_pos = 0;
    int64_t target_pos = 0;
};

struct KvBufAuditResult {
    KvBufFailCode code = KvBufFailCode::kOk;
    int64_t sfx_rows = 0;
    size_t need_bytes = 0;
    size_t avail_bytes = 0;

    bool ok() const noexcept { return code == KvBufFailCode::kOk; }
};

inline KvBufAuditResult validate_slot_kv_buf(const KvBufAuditView& v) noexcept {
    KvBufAuditResult res{};
    if (v.va == 0) return res;

    if (v.has_peer_slave && !v.tp_idx0_skip && v.owner_qptr != v.slave_qptr) {
        res.code = KvBufFailCode::kSlavePtrMismatch;
        return res;
    }
    if (v.is_bound_slot && !v.parked) {
        if (v.bound_sptr != v.owner_qptr) {
            res.code = KvBufFailCode::kBoundSrcMismatch;
            return res;
        }
        if (v.has_peer_slave && !v.tp_idx0_skip && v.bound_slave_sptr != v.owner_qptr) {
            res.code = KvBufFailCode::kBoundSlaveSrcMismatch;
            return res;
        }
    }

    if (v.slot_pfx_pos > 0) {
        if (!v.has_shared_pfx) {
            res.code = KvBufFailCode::kSharedPfxMissing;
            return res;
        }
        if (v.shared_pfx_released) {
            res.code = KvBufFailCode::kSharedPfxReleased;
            return res;
        }
        if (v.shared_pfx_pos < v.slot_pfx_pos) {
            res.code = KvBufFailCode::kSharedPfxShort;
            return res;
        }
        const int64_t pfx_r = strata::ds4::split_kv_pfx_rows(v.slot_pfx_pos, v.ratio);
        if (pfx_r > 0 && v.shared_pfx_ptr == 0) {
            res.code = KvBufFailCode::kSharedPfxNullPtr;
            return res;
        }
    }

    const int64_t sfx_rows = strata::ds4::split_kv_sfx_rows(v.target_pos, v.slot_pfx_pos, v.ratio, v.cap);
    const size_t need_bytes = (sfx_rows > 0) ? (size_t) sfx_rows * v.row_bytes : 0u;
    res.sfx_rows = sfx_rows;
    res.need_bytes = need_bytes;

    if (v.host_spill != 0) {
        res.avail_bytes = v.host_bytes;
        if (v.owner_qptr != v.host_spill) {
            res.code = KvBufFailCode::kSpillPtrMismatch;
            return res;
        }
        if (need_bytes > v.host_bytes) {
            res.code = KvBufFailCode::kSpillShort;
            return res;
        }
        return res;
    }

    if (v.in_slab) {
        res.avail_bytes = (v.slab_rows > 0) ? (size_t) v.slab_rows * v.row_bytes : 0u;
        if (v.slab_ptr == 0 || v.owner_qptr != v.slab_ptr) {
            res.code = KvBufFailCode::kSlabPtrMismatch;
            return res;
        }
        if (sfx_rows > v.slab_rows) {
            res.code = KvBufFailCode::kSlabShort;
            return res;
        }
        return res;
    }

    if (v.sub_page >= 0) {
        res.avail_bytes = (v.sub_rows > 0) ? (size_t) v.sub_rows * v.row_bytes : 0u;
        if (v.sub_ptr == 0 || v.owner_qptr != v.sub_ptr) {
            res.code = KvBufFailCode::kSubPtrMismatch;
            return res;
        }
        if (sfx_rows > v.sub_rows) {
            res.code = KvBufFailCode::kSubShort;
            return res;
        }
        return res;
    }

    // VMM chunk-backed mode.
    if (v.owner_qptr != v.va) {
        res.code = KvBufFailCode::kVmmPtrMismatch;
        return res;
    }
    if (v.mapped_chunks > 0 && v.gran == 0) {
        res.code = KvBufFailCode::kVmmInvalidGran;
        return res;
    }
    if (v.gran > 0 && v.mapped_chunks > (v.va_bytes / v.gran)) {
        res.code = KvBufFailCode::kVmmOverflowVa;
        return res;
    }
    const size_t mapped_bytes = (v.gran > 0) ? v.mapped_chunks * v.gran : 0u;
    res.avail_bytes = mapped_bytes;
    if (need_bytes > 0) {
        if (v.gran == 0) {
            res.code = KvBufFailCode::kVmmInvalidGran;
            return res;
        }
        if (v.mapped_chunks == 0) {
            res.code = KvBufFailCode::kVmmUnmapped;
            return res;
        }
        if (mapped_bytes < need_bytes) {
            res.code = KvBufFailCode::kVmmShortChunks;
            return res;
        }
    }
    return res;
}

inline std::string format_kv_buf_audit_error(const KvBufAuditView& v, const KvBufAuditResult& r) {
    char buf[384];
    std::snprintf(
        buf, sizeof(buf),
        "VMM precheck failed (%s): slot=%d src=%d dev=%d %s target_pos=%lld pfx_pos=%lld "
        "sfx_rows=%lld need=%zu avail=%zu mapped_chunks=%zu va=0x%llx qptr=0x%llx slave=0x%llx",
        kv_buf_fail_name(r.code), v.slot, v.src_idx, v.dev_idx, v.is_ik ? "ik" : "ckv",
        (long long) v.target_pos, (long long) v.slot_pfx_pos, (long long) r.sfx_rows,
        r.need_bytes, r.avail_bytes, v.mapped_chunks,
        (unsigned long long) v.va, (unsigned long long) v.owner_qptr,
        (unsigned long long) v.slave_qptr);
    return std::string(buf);
}

// ---------------------------------------------------------------------------
// Fatal-Error VMM VA-Table Formatter & Fault-VA Resolver (0 hot-path cost)
// ---------------------------------------------------------------------------
enum class VmmRegionKind : int {
    kDenseArena = 0,
    kTail,
    kKvBuf,
    kSubArena,
    kSharedPfx,
};

inline const char* vmm_region_kind_name(VmmRegionKind k) noexcept {
    switch (k) {
        case VmmRegionKind::kDenseArena: return "dense_arena";
        case VmmRegionKind::kTail: return "dev_tail";
        case VmmRegionKind::kKvBuf: return "kv_buf";
        case VmmRegionKind::kSubArena: return "sub_arena";
        case VmmRegionKind::kSharedPfx: return "shared_pfx";
    }
    return "unknown";
}

struct VmmRegionEntry {
    VmmRegionKind kind = VmmRegionKind::kKvBuf;
    int slot = -1;
    int src_idx = -1;
    int dev_idx = -1;
    bool is_ik = false;
    uint64_t va_start = 0;
    size_t va_bytes = 0;
    size_t mapped_chunks = 0;
    size_t used_bytes = 0;
    size_t gran = 0;
    size_t row_bytes = 0;
    int ratio = 1;
    uint64_t sub_ptr = 0;
    size_t sub_bytes = 0;
    uint64_t host_spill = 0;
    size_t host_bytes = 0;
    uint64_t pfx_va = 0;
    size_t pfx_chunks = 0;
    int64_t pfx_pos = 0;
    int64_t pos = 0;
};

struct FaultVaResolution {
    bool found = false;
    size_t entry_index = 0;
    VmmRegionKind kind = VmmRegionKind::kKvBuf;
    int slot = -1;
    int src_idx = -1;
    int dev_idx = -1;
    bool is_ik = false;
    uint64_t offset = 0;
    size_t chunk_idx = 0;
    size_t chunk_off = 0;
    bool in_mapped_range = false;
    int64_t row_idx = -1;
    size_t row_off = 0;
};

inline FaultVaResolution resolve_fault_va(const std::vector<VmmRegionEntry>& entries, uint64_t fault_va) noexcept {
    FaultVaResolution out{};
    if (fault_va == 0) return out;
    for (size_t i = 0; i < entries.size(); ++i) {
        const VmmRegionEntry& e = entries[i];
        if (e.va_start == 0 || e.va_bytes == 0) continue;
        if (fault_va >= e.va_start && fault_va - e.va_start < (uint64_t) e.va_bytes) {
            out.found = true;
            out.entry_index = i;
            out.kind = e.kind;
            out.slot = e.slot;
            out.src_idx = e.src_idx;
            out.dev_idx = e.dev_idx;
            out.is_ik = e.is_ik;
            out.offset = fault_va - e.va_start;
            if (e.gran > 0) {
                out.chunk_idx = (size_t) (out.offset / (uint64_t) e.gran);
                out.chunk_off = (size_t) (out.offset % (uint64_t) e.gran);
                out.in_mapped_range = (out.chunk_idx < e.mapped_chunks);
            } else {
                out.in_mapped_range = true;
            }
            if (e.row_bytes > 0) {
                out.row_idx = (int64_t) (out.offset / (uint64_t) e.row_bytes);
                out.row_off = (size_t) (out.offset % (uint64_t) e.row_bytes);
            }
            return out;
        }
    }
    return out;
}

inline std::string format_vmm_region_line(const VmmRegionEntry& e) {
    char buf[384];
    if (e.kind == VmmRegionKind::kKvBuf) {
        std::snprintf(
            buf, sizeof(buf),
            "ds4 vmm_dump: kind=kv_buf slot=%d src=%d dev=%d %s va=0x%llx..0x%llx chunks=%zu gran=%zu "
            "sub=0x%llx(%zuB) spill=0x%llx(%zuB) pfx_va=0x%llx(%zu) pfx_pos=%lld pos=%lld",
            e.slot, e.src_idx, e.dev_idx, e.is_ik ? "ik" : "ckv",
            (unsigned long long) e.va_start, (unsigned long long) (e.va_start + e.va_bytes),
            e.mapped_chunks, e.gran,
            (unsigned long long) e.sub_ptr, e.sub_bytes,
            (unsigned long long) e.host_spill, e.host_bytes,
            (unsigned long long) e.pfx_va, e.pfx_chunks,
            (long long) e.pfx_pos, (long long) e.pos);
    } else if (e.kind == VmmRegionKind::kSharedPfx) {
        std::snprintf(
            buf, sizeof(buf),
            "ds4 vmm_dump: kind=shared_pfx dev=%d va=0x%llx..0x%llx chunks=%zu gran=%zu pfx_pos=%lld",
            e.dev_idx, (unsigned long long) e.va_start, (unsigned long long) (e.va_start + e.va_bytes),
            e.mapped_chunks, e.gran, (long long) e.pfx_pos);
    } else if (e.kind == VmmRegionKind::kDenseArena && e.used_bytes > 0) {
        std::snprintf(
            buf, sizeof(buf),
            "ds4 vmm_dump: kind=%s dev=%d va=0x%llx..0x%llx mapped=%zuB used=%zuB gran=%zu",
            vmm_region_kind_name(e.kind), e.dev_idx,
            (unsigned long long) e.va_start, (unsigned long long) (e.va_start + e.va_bytes),
            e.mapped_chunks * (e.gran > 0 ? e.gran : 1u), e.used_bytes, e.gran);
    } else {
        std::snprintf(
            buf, sizeof(buf),
            "ds4 vmm_dump: kind=%s dev=%d va=0x%llx..0x%llx mapped=%zuB gran=%zu",
            vmm_region_kind_name(e.kind), e.dev_idx,
            (unsigned long long) e.va_start, (unsigned long long) (e.va_start + e.va_bytes),
            e.mapped_chunks * (e.gran > 0 ? e.gran : 1u), e.gran);
    }
    return std::string(buf);
}

struct DenseScratchDumpView {
    int dev_idx = -1;
    uint64_t mext_va = 0;
    size_t mext_bytes = 0;
    uint64_t mscr_va = 0;
    size_t mscr_bytes = 0;
    int mscr_max_t = 0;
    int mscr_cap = 0;
    uint64_t v8_done_va = 0;
    bool spill_valid = false;
    bool spill_tp_shared = false;
    uint64_t spill_ckv_va = 0;
    uint64_t spill_sel_va = 0;
    size_t spill_ckv_off = 0;
    size_t spill_sel_off = 0;
    int spill_kcap = 0;
    uint64_t spill_mask = 0;
    uint64_t spill_hits = 0;
    uint64_t spill_misses = 0;
};

inline std::string format_dense_scratch_line(const DenseScratchDumpView& v) {
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "ds4 vmm_dump: kind=dense_scratch dev=%d mext=0x%llx..0x%llx(%zuB) "
        "mscr=0x%llx..0x%llx(%zuB,max_t=%d,cap=%d) v8_done=0x%llx "
        "spill_cache(valid=%d,tp=%d,ckv=0x%llx,sel=0x%llx,off=%zu/%zu,kcap=%d,mask=0x%llx,h=%llu,m=%llu)",
        v.dev_idx,
        (unsigned long long) v.mext_va, (unsigned long long) (v.mext_va + v.mext_bytes), v.mext_bytes,
        (unsigned long long) v.mscr_va, (unsigned long long) (v.mscr_va + v.mscr_bytes), v.mscr_bytes,
        v.mscr_max_t, v.mscr_cap,
        (unsigned long long) v.v8_done_va,
        v.spill_valid ? 1 : 0, v.spill_tp_shared ? 1 : 0,
        (unsigned long long) v.spill_ckv_va, (unsigned long long) v.spill_sel_va,
        v.spill_ckv_off, v.spill_sel_off, v.spill_kcap,
        (unsigned long long) v.spill_mask,
        (unsigned long long) v.spill_hits, (unsigned long long) v.spill_misses);
    return std::string(buf);
}

struct SpipeHeadDumpView {
    int member_idx = -1;
    int dev_idx = -1;
    uint64_t draft_ao_va = 0;
    uint64_t draft_x_va = 0;
    uint64_t draft_logits_va = 0;
    int draft_ld = 0;
};

inline std::string format_spipe_head_line(const SpipeHeadDumpView& v) {
    char buf[256];
    std::snprintf(
        buf, sizeof(buf),
        "ds4 vmm_dump: kind=spipe_head m=%d dev=%d ao=0x%llx x=0x%llx logits=0x%llx ld=%d",
        v.member_idx, v.dev_idx,
        (unsigned long long) v.draft_ao_va,
        (unsigned long long) v.draft_x_va,
        (unsigned long long) v.draft_logits_va,
        v.draft_ld);
    return std::string(buf);
}

// ---------------------------------------------------------------------------
// Opt-in DS4_VMM_TOPK_CHECK=0|1 Bounds Helpers (pure CPU math)
// ---------------------------------------------------------------------------
inline int max_valid_kv_rows_for_chunk(int64_t p0, int T, int ratio, int64_t cap) noexcept {
    const int R = std::max(1, ratio);
    if (p0 < 0 || T <= 0 || cap <= 0) return 0;
    const int64_t logical = (p0 + (int64_t) T) / (int64_t) R;
    const int64_t clamped = std::min<int64_t>(cap, std::max<int64_t>(0, logical));
    return (int) std::min<int64_t>(clamped, (int64_t) INT_MAX);
}

inline int mapped_kv_rows_upper_bound(int64_t pfx_rows, bool in_slab, int64_t slab_rows,
                                      int sub_page, int64_t sub_rows, bool is_spilled,
                                      size_t host_bytes, size_t mapped_chunks, size_t gran,
                                      size_t row_bytes, int64_t cap) noexcept {
    if (row_bytes == 0 || cap <= 0) return 0;
    int64_t sfx_cap = 0;
    if (is_spilled) {
        sfx_cap = (int64_t) (host_bytes / row_bytes);
    } else if (in_slab) {
        sfx_cap = std::max<int64_t>(0, slab_rows);
    } else if (sub_page >= 0) {
        sfx_cap = std::max<int64_t>(0, sub_rows);
    } else {
        sfx_cap = (int64_t) ((mapped_chunks * gran) / row_bytes);
    }
    const int64_t tot = std::max<int64_t>(0, pfx_rows) + sfx_cap;
    const int64_t clamped = std::min<int64_t>(cap, tot);
    return (int) std::min<int64_t>(clamped, (int64_t) INT_MAX);
}

// ---------------------------------------------------------------------------
// Wave S70-F: Stream-Safe CUDA Graph Destroy & Concurrent OOM Reclaim Policy
// ---------------------------------------------------------------------------
// Returns true when OOM reclamation of trunk CUDA graph caches (full_stage_graphs,
// stage_graphs, ffn_graphs) is safe. When executing from a concurrent draft stream
// (spipe_hd[m].st_draft) while pipe_live_n > 0, trunk streams hold an in-flight
// pipeline step and must not have their trunk graph caches mutated or drained.
inline bool should_allow_trunk_graph_reclaim(bool is_oom, int pipe_live_n, bool from_draft_stream) noexcept {
    if (!is_oom) return false;
    if (from_draft_stream && pipe_live_n > 0) return false;
    return true;
}

// Invokes `sync_fn(stream)` once for each unique non-null stream in `{st, sh_st, st_draft}`.
// Ensures cudaGraphExecDestroy never frees a graph executable still in flight on any
// compute, forked-shared, or concurrent head draft stream of the owning device.
template <typename StreamT, typename SyncFn>
inline int sync_streams_for_graph_destroy(StreamT st, StreamT sh_st, StreamT st_draft, SyncFn&& sync_fn) noexcept {
    int count = 0;
    if (st != nullptr) {
        sync_fn(st);
        ++count;
    }
    if (sh_st != nullptr && sh_st != st) {
        sync_fn(sh_st);
        ++count;
    }
    if (st_draft != nullptr && st_draft != st && st_draft != sh_st) {
        sync_fn(st_draft);
        ++count;
    }
    return count;
}

// Wave S70-G: Invokes `sync_fn(stream)` once for each unique non-null stream in
// `{st, sh_st, kv_dma_st, st_draft}` before mutating or freeing zero-copy host-spill buffers.
template <typename StreamT, typename SyncFn>
inline int sync_streams_for_kv_spill_mutation(StreamT st, StreamT sh_st, StreamT kv_dma_st, StreamT st_draft,
                                              SyncFn&& sync_fn) noexcept {
    StreamT uniq[4] = {nullptr, nullptr, nullptr, nullptr};
    int n = 0;
    auto add = [&](StreamT s) {
        if (s == nullptr) return;
        for (int i = 0; i < n; ++i) {
            if (uniq[i] == s) return;
        }
        uniq[n++] = s;
    };
    add(st);
    add(sh_st);
    add(kv_dma_st);
    add(st_draft);
    for (int i = 0; i < n; ++i) sync_fn(uniq[i]);
    return n;
}

}  // namespace strata::ds4::s69
