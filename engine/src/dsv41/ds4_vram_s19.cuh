#pragma once
// Cleanroom Wave S19 VRAM & Multi-GPU Prefill Reliability Helpers:
//   1. S19-D1 Elastic CUDA VMM Tail-Slab Reclaim policy, watermark/hysteresis math, and
//      reference conservation state machine (zero VA fragmentation, OOM-safe fallback).
//   2. S19-D2 Non-Hanging run_dev_chunks() error unwind (abortable host wait + root error selector)
//      working identically for both DS4_STREAM_MEMOPS=0 and DS4_STREAM_MEMOPS=1.

#include "ds4_vram_s16.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace strata::ds4::vram_s19 {

static constexpr const char* kPeerAbortErr = "chunk run aborted due to peer device error";

// ---- S19-D1: Elastic CUDA VMM Tail-Slab Reclaim Policy ----

// Idle watermark reclaim with hysteresis:
// Releases excess materialized free chunks down to `keep_watermark` ONLY once
// `free_cnt > keep_watermark + hysteresis`, preventing create/release thrashing on small bursts.
inline size_t compute_idle_reclaim_count(size_t free_cnt, size_t keep_watermark, size_t hysteresis) {
    if (free_cnt <= keep_watermark) return 0u;
    const size_t excess = free_cnt - keep_watermark;
    if (excess <= hysteresis) return 0u;
    return excess;
}

// Urgent single-device reclaim (e.g. before vision_lend() or lazy vision encode on CUDA0):
// want_bytes == 0 releases all idle materialized chunks residing on that device;
// otherwise releases ceil(want_bytes / gran) capped by `free_on_dev`.
inline size_t compute_urgent_reclaim_count(size_t free_on_dev, size_t want_bytes, size_t gran) {
    if (free_on_dev == 0u) return 0u;
    if (want_bytes == 0u || gran == 0u) return free_on_dev;
    const size_t need = (want_bytes + gran - 1u) / gran;
    return std::min(free_on_dev, need);
}

// Pure-C++ reference state machine for elastic physical slab conservation & testing.
// Enforces the exact invariant:
//   live_mapped + free_chunks.size() + released_dev_ids.size() == total_chunks
struct ElasticPoolState {
    size_t gran = 2u << 20;
    size_t total_chunks = 0u;
    size_t live_mapped = 0u;
    size_t ik_reserved_chunks = 0u;
    size_t ik_mapped_chunks = 0u;
    uint64_t next_handle = 1u;
    std::vector<uint64_t> free_chunks;
    std::unordered_map<uint64_t, int> chunk_loc;
    std::vector<int> released_dev_ids;
    size_t reclaimed_total = 0u;
    size_t remat_total = 0u;
    size_t remat_oom = 0u;

    void init(const std::vector<int>& initial_dev_ids, size_t ik_res = 0u, size_t gran_bytes = 2u << 20) {
        gran = gran_bytes;
        total_chunks = initial_dev_ids.size();
        live_mapped = 0u;
        ik_reserved_chunks = std::min(ik_res, total_chunks);
        ik_mapped_chunks = 0u;
        next_handle = 1u;
        free_chunks.clear();
        chunk_loc.clear();
        released_dev_ids.clear();
        reclaimed_total = 0u;
        remat_total = 0u;
        remat_oom = 0u;
        for (int dev_id : initial_dev_ids) {
            const uint64_t h = next_handle++;
            chunk_loc[h] = dev_id;
            free_chunks.push_back(h);
        }
    }

    size_t avail_chunks() const {
        return free_chunks.size() + released_dev_ids.size();
    }

    size_t materialized_chunks() const {
        return chunk_loc.size();
    }

    bool conservation_ok() const {
        return (live_mapped + free_chunks.size() + released_dev_ids.size() == total_chunks) &&
               (live_mapped + free_chunks.size() == chunk_loc.size());
    }

    bool ckv_allowed(bool is_ik) const {
        if (is_ik || ik_reserved_chunks == 0u) return avail_chunks() > 0u;
        return strata::ds4::vram_s16::hisparse_ckv_can_take_chunk(
            avail_chunks(), ik_reserved_chunks, ik_mapped_chunks);
    }

    // Acquire one materialized chunk (fast-path from free_chunks, or elastic re-materialization
    // from released_dev_ids via `create_cb(dev_id)` returning false on simulated OOM).
    template <class CreateFn>
    bool acquire(bool is_ik, uint64_t& out_h, CreateFn&& create_cb) {
        out_h = 0u;
        if (!ckv_allowed(is_ik)) return false;
        if (!free_chunks.empty()) {
            out_h = free_chunks.back();
            free_chunks.pop_back();
            ++live_mapped;
            if (is_ik) ++ik_mapped_chunks;
            return true;
        }
        if (released_dev_ids.empty()) return false;
        const int loc_id = released_dev_ids.back();
        released_dev_ids.pop_back();
        if (!create_cb(loc_id)) {
            released_dev_ids.push_back(loc_id);
            ++remat_oom;
            return false;
        }
        const uint64_t h = next_handle++;
        chunk_loc[h] = loc_id;
        ++remat_total;
        ++live_mapped;
        if (is_ik) ++ik_mapped_chunks;
        out_h = h;
        return true;
    }

    bool unmap_to_free(uint64_t h, bool is_ik) {
        if (h == 0u || chunk_loc.find(h) == chunk_loc.end() || live_mapped == 0u) return false;
        --live_mapped;
        if (is_ik && ik_mapped_chunks > 0u) --ik_mapped_chunks;
        free_chunks.push_back(h);
        return true;
    }

    // Release idle materialized chunks down to watermark (if target_dev_id < 0) or matching target_dev_id.
    template <class ReleaseFn>
    size_t reclaim_idle(size_t keep_watermark, size_t hysteresis, int target_dev_id,
                        size_t max_release, ReleaseFn&& release_cb) {
        size_t released = 0u;
        if (target_dev_id < 0) {
            const size_t want = std::min(max_release,
                compute_idle_reclaim_count(free_chunks.size(), keep_watermark, hysteresis));
            for (size_t i = 0; i < want && !free_chunks.empty(); ++i) {
                const uint64_t h = free_chunks.back();
                free_chunks.pop_back();
                auto it = chunk_loc.find(h);
                if (it == chunk_loc.end()) continue;
                const int loc_id = it->second;
                release_cb(h, loc_id);
                chunk_loc.erase(it);
                released_dev_ids.push_back(loc_id);
                ++reclaimed_total;
                ++released;
            }
            return released;
        }
        std::vector<uint64_t> kept;
        kept.reserve(free_chunks.size());
        for (size_t i = free_chunks.size(); i > 0; --i) {
            const uint64_t h = free_chunks[i - 1u];
            auto it = chunk_loc.find(h);
            if (released < max_release && it != chunk_loc.end() && it->second == target_dev_id) {
                release_cb(h, target_dev_id);
                chunk_loc.erase(it);
                released_dev_ids.push_back(target_dev_id);
                ++reclaimed_total;
                ++released;
            } else {
                kept.push_back(h);
            }
        }
        std::reverse(kept.begin(), kept.end());
        free_chunks.swap(kept);
        return released;
    }

    // Teardown releases strictly currently materialized handles in chunk_loc (zero double-release
    // even when 100% of handles were elastically released so chunk_loc is empty).
    template <class ReleaseFn>
    size_t teardown(ReleaseFn&& release_cb) {
        size_t released = 0u;
        for (const auto& kv : chunk_loc) {
            if (kv.first != 0u) {
                release_cb(kv.first, kv.second);
                ++released;
            }
        }
        chunk_loc.clear();
        free_chunks.clear();
        released_dev_ids.clear();
        live_mapped = 0u;
        ik_mapped_chunks = 0u;
        total_chunks = 0u;
        return released;
    }
};

// ---- S19-D2: Non-Hanging run_dev_chunks() Error Unwind ----

// Polls `*flag >= seq` (signed wrap-safe difference) while also observing `aborted`.
// Returns true iff `*flag >= seq` was observed without abort; returns false immediately
// if `aborted` becomes true, eliminating 120s peer hangs on single-device error.
inline bool host_wait_at_least_abortable(const unsigned* flag, unsigned seq,
                                         const std::atomic<bool>& aborted) {
    if (flag == nullptr) return !aborted.load(std::memory_order_acquire);
    for (int spin = 0; (int) (*(volatile const unsigned*) flag - seq) < 0; ++spin) {
        if (aborted.load(std::memory_order_acquire)) return false;
        if (spin < 1000) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    return !aborted.load(std::memory_order_acquire);
}

// Selects the primary (root-cause) error from per-device `errs[]`:
// Prefers the first real error that is neither empty, nor `halted_marker`, nor a secondary
// `peer_abort_marker` (so GPU 0 waking from abort never shadows the true root failure on GPU k).
inline std::string pick_primary_chunk_error(const std::vector<std::string>& errs,
                                            const char* halted_marker,
                                            const char* peer_abort_marker = kPeerAbortErr) {
    std::string secondary;
    for (const std::string& e : errs) {
        if (e.empty()) continue;
        if (halted_marker != nullptr && e == halted_marker) continue;
        if (peer_abort_marker != nullptr && e == peer_abort_marker) {
            if (secondary.empty()) secondary = e;
            continue;
        }
        return e;
    }
    return secondary;
}

}   // namespace strata::ds4::vram_s19
