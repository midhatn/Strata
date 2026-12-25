// Dynamic power-of-2 sub-chunk arena & split-prefix KV layout policy for shared VMM KV pools.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::ds4 {

// Power-of-2 sub-chunk allocator carved on demand from 2 MiB CUDA VMM physical chunks.
// Zero upfront VRAM: pages are allocated only when small buffers exist and returned to the
// VMM free pool as soon as their last slot is freed.
class SubChunkArena {
public:
    static constexpr int kSubClasses = 7;              // 16 KiB .. 1024 KiB (256B aligned)
    static constexpr size_t kSubMinBytes = 16ULL << 10;
    static constexpr int kMaxSlotsPerPage = 128;       // 2 MiB / 16 KiB = 128 slots/page

    struct Page {
        uint64_t va = 0;
        uint64_t handle = 0;
        int cls = -1;
        int n_slots = 0;
        int used_cnt = 0;
        uint64_t used_lo = 0;   // bits 0..63
        uint64_t used_hi = 0;   // bits 64..127
        bool alive = false;
    };

    static constexpr size_t block_bytes(int cls) {
        return (cls >= 0 && cls < kSubClasses) ? (kSubMinBytes << (unsigned) cls) : 0u;
    }

    static constexpr int class_for(size_t bytes, size_t gran) {
        if (gran < kSubMinBytes * 2 || bytes == 0 || bytes > gran / 2) return -1;
        for (int c = 0; c < kSubClasses; ++c) {
            const size_t sz = kSubMinBytes << (unsigned) c;
            if (sz > gran / 2) return -1;
            if (bytes <= sz) return c;
        }
        return -1;
    }

    static constexpr int slots_for(int cls, size_t gran) {
        const size_t sz = block_bytes(cls);
        if (sz == 0 || gran < sz) return 0;
        const size_t raw = gran / sz;
        return raw > (size_t) kMaxSlotsPerPage ? kMaxSlotsPerPage : (int) raw;
    }

    bool try_alloc_existing(int cls, int& out_page, int& out_slot, uint64_t& out_va) {
        const size_t bsz = block_bytes(cls);
        if (bsz == 0) return false;
        for (size_t pi = 0; pi < pages_.size(); ++pi) {
            Page& p = pages_[pi];
            if (!p.alive || p.cls != cls || p.used_cnt >= p.n_slots) continue;
            const int slot = find_free_bit(p);
            if (slot < 0) continue;
            set_bit(p, slot);
            ++p.used_cnt;
            out_page = (int) pi;
            out_slot = slot;
            out_va = p.va + (uint64_t) slot * (uint64_t) bsz;
            return true;
        }
        return false;
    }

    bool add_page(int cls, size_t gran, uint64_t va, uint64_t handle, int& out_page, int& out_slot, uint64_t& out_va) {
        const int ns = slots_for(cls, gran);
        if (ns <= 0 || va == 0) return false;
        int pi = -1;
        for (size_t i = 0; i < pages_.size(); ++i) {
            if (!pages_[i].alive) {
                pi = (int) i;
                break;
            }
        }
        if (pi < 0) {
            pi = (int) pages_.size();
            pages_.emplace_back();
        }
        Page& p = pages_[(size_t) pi];
        p = Page{};
        p.va = va;
        p.handle = handle;
        p.cls = cls;
        p.n_slots = ns;
        p.used_cnt = 1;
        p.used_lo = 1ULL;
        p.used_hi = 0ULL;
        p.alive = true;
        out_page = pi;
        out_slot = 0;
        out_va = va;
        return true;
    }

    // Frees (page, slot). Returns true iff the page drained to 0 used slots and must be unmapped & returned to pool.
    bool free_slot(int page, int slot, uint64_t& out_freed_va, uint64_t& out_freed_handle) {
        out_freed_va = 0;
        out_freed_handle = 0;
        if (page < 0 || (size_t) page >= pages_.size()) return false;
        Page& p = pages_[(size_t) page];
        if (!p.alive || slot < 0 || slot >= p.n_slots) return false;
        if (!test_bit(p, slot)) return false;
        clear_bit(p, slot);
        --p.used_cnt;
        if (p.used_cnt == 0) {
            out_freed_va = p.va;
            out_freed_handle = p.handle;
            p = Page{};
            return true;
        }
        return false;
    }

    bool page_is_exclusive(int page) const {
        if (page < 0 || (size_t) page >= pages_.size()) return false;
        const Page& p = pages_[(size_t) page];
        return p.alive && p.used_cnt == 1;
    }

    int page_cls(int page) const {
        if (page < 0 || (size_t) page >= pages_.size()) return -1;
        return pages_[(size_t) page].alive ? pages_[(size_t) page].cls : -1;
    }

    size_t alive_pages() const {
        size_t n = 0;
        for (const Page& p : pages_)
            if (p.alive) ++n;
        return n;
    }

    size_t total_used_slots() const {
        size_t n = 0;
        for (const Page& p : pages_)
            if (p.alive) n += (size_t) p.used_cnt;
        return n;
    }

    template <class Fn>
    void clear_all(Fn&& on_alive_page) {
        for (Page& p : pages_) {
            if (p.alive) {
                on_alive_page(p.va, p.handle);
                p = Page{};
            }
        }
        pages_.clear();
    }

private:
    static bool test_bit(const Page& p, int slot) {
        return slot < 64 ? (((p.used_lo >> (unsigned) slot) & 1ULL) != 0)
                         : (((p.used_hi >> (unsigned) (slot - 64)) & 1ULL) != 0);
    }
    static void set_bit(Page& p, int slot) {
        if (slot < 64) p.used_lo |= (1ULL << (unsigned) slot);
        else p.used_hi |= (1ULL << (unsigned) (slot - 64));
    }
    static void clear_bit(Page& p, int slot) {
        if (slot < 64) p.used_lo &= ~(1ULL << (unsigned) slot);
        else p.used_hi &= ~(1ULL << (unsigned) (slot - 64));
    }
    static int ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
        return __builtin_ctzll(x);
#else
        int n = 0;
        while ((x & 1ULL) == 0ULL) { x >>= 1; ++n; }
        return n;
#endif
    }
    static int find_free_bit(const Page& p) {
        const int lo_lim = p.n_slots < 64 ? p.n_slots : 64;
        const uint64_t lo_mask = lo_lim == 64 ? ~0ULL : ((1ULL << (unsigned) lo_lim) - 1ULL);
        const uint64_t lo_free = (~p.used_lo) & lo_mask;
        if (lo_free != 0ULL) return ctz64(lo_free);
        if (p.n_slots > 64) {
            const int hi_lim = p.n_slots - 64;
            const uint64_t hi_mask = hi_lim >= 64 ? ~0ULL : ((1ULL << (unsigned) hi_lim) - 1ULL);
            const uint64_t hi_free = (~p.used_hi) & hi_mask;
            if (hi_free != 0ULL) return 64 + ctz64(hi_free);
        }
        return -1;
    }

    std::vector<Page> pages_;
};

// Row-exact split-prefix helpers (shared by host VMM manager and unit tests).
inline int64_t split_kv_pfx_rows(int64_t pfx_pos, int ratio) {
    return (pfx_pos > 0 && ratio > 0) ? (pfx_pos / ratio) : 0;
}

inline int64_t split_kv_sfx_rows(int64_t need_pos, int64_t pfx_pos, int ratio, int64_t cap) {
    const int r = ratio > 0 ? ratio : 1;
    const int64_t tot = std::min<int64_t>(cap, std::max<int64_t>(1, (need_pos + r - 1) / r + 1));
    const int64_t pfx_r = split_kv_pfx_rows(pfx_pos, r);
    return std::max<int64_t>(1, tot - pfx_r);
}

inline void split_kv_row_addr(int64_t row, int64_t pfx_rows, size_t rb, bool& in_pfx, size_t& byte_off) {
    if (row < pfx_rows) {
        in_pfx = true;
        byte_off = (size_t) row * rb;
    } else {
        in_pfx = false;
        byte_off = (size_t) (row - pfx_rows) * rb;
    }
}

// Packs non-zero buffers tightly at 256-byte alignment into a single VMM VA region.
// Returns the chunk-aligned VA size (out_chunks * gran); sets out_offs[i] and out_chunks.
inline size_t pack_prefix_layout(const std::vector<size_t>& buf_bytes, size_t gran,
                                 std::vector<size_t>& out_offs, size_t& out_chunks) {
    out_offs.assign(buf_bytes.size(), 0u);
    size_t cur = 0;
    for (size_t i = 0; i < buf_bytes.size(); ++i) {
        if (buf_bytes[i] == 0) continue;
        cur = (cur + 255u) & ~size_t(255u);
        out_offs[i] = cur;
        cur += buf_bytes[i];
    }
    if (cur == 0 || gran == 0) {
        out_chunks = 0;
        return 0;
    }
    out_chunks = (cur + gran - 1u) / gran;
    return out_chunks * gran;
}

// Parse a scalar ("48") or comma-separated per-device list ("20,20,28,28,60,60,56,56") into n_devs entries.
// A single non-empty entry broadcasts to all devices; shorter lists repeat their last entry; empty/null -> all zeros.
inline std::vector<uint64_t> parse_per_dev_u64_list(const char* env_val, size_t n_devs) {
    std::vector<uint64_t> out(n_devs, 0u);
    if (env_val == nullptr || *env_val == '\0' || n_devs == 0) return out;
    std::vector<uint64_t> parsed;
    const char* p = env_val;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == ',') ++p;
        if (*p == '\0') break;
        char* end = nullptr;
        const long long v = std::strtoll(p, &end, 10);
        if (end == p) {
            while (*p != '\0' && *p != ',') ++p;
            continue;
        }
        parsed.push_back(v > 0 ? (uint64_t) v : 0u);
        p = end;
    }
    if (parsed.empty()) return out;
    for (size_t i = 0; i < n_devs; ++i)
        out[i] = parsed[i < parsed.size() ? i : (parsed.size() - 1u)];
    return out;
}

// Shared per-device VMM chunk budget policy (used by alloc_seqs and unit tests).
// With sub_arena_on, each slot shares 16 KiB..1 MiB pages so lazy mode defaults def_floor=min(n_seqs, 4)
// instead of n_bufs*n_seqs (~6.95 GB). Explicit pool_mb_dev (DS4_KV_POOL_MB) or lazy_chunks_dev
// (DS4_KV_POOL_LAZY_CHUNKS) provides exact per-device floors without multi-GB eager over-allocation.
inline size_t compute_vmm_pool_chunks(size_t base_chunks, size_t n_bufs, size_t n_seqs, size_t gran,
                                      bool host_mode, bool lazy, bool sub_arena_on, int64_t slab_rows,
                                      int lazy_floor, uint64_t pool_mb_dev, uint64_t lazy_chunks_dev) {
    if (host_mode || n_bufs == 0 || gran == 0) return 0u;
    const size_t mb_chunks = pool_mb_dev > 0 ? (size_t) (((pool_mb_dev << 20) + gran - 1u) / gran) : 0u;
    const size_t explicit_floor = std::max<size_t>(mb_chunks, (size_t) lazy_chunks_dev);
    if (lazy) {
        const size_t def_floor = (slab_rows > 0 || sub_arena_on) ? std::min<size_t>(n_seqs, 4u) : n_seqs;
        const size_t floor_n = lazy_floor > 0 ? std::min<size_t>(n_seqs, (size_t) lazy_floor) : def_floor;
        const size_t min_for_n = n_bufs * floor_n;
        return std::max<size_t>(std::max<size_t>(base_chunks, min_for_n), explicit_floor);
    }
    if (explicit_floor > 0) return std::max<size_t>(base_chunks, explicit_floor);
    return base_chunks + n_bufs * (n_seqs > 0 ? (n_seqs - 1u) : 0u);
}

// Compute balanced physical VMM chunk split (out_n0 on rank 0, out_n1 on rank 1) for a TP=2
// NVLink pair sharing one VMM pool of `total_chunks` physical chunks of size `gran`.
// `slack0_bytes` and `slack1_bytes` are each rank's net free headroom before VMM allocation
// (free_vram - reserve - remaining_expert_demand). Biases handles toward the rank with larger
// slack so both ranks enter place_experts() with <= 1 chunk (<= 2 MiB) twin skew.
inline void compute_twin_vmm_split(size_t total_chunks, size_t gran,
                                   double slack0_bytes, double slack1_bytes,
                                   size_t& out_n0, size_t& out_n1) {
    if (total_chunks == 0) {
        out_n0 = 0;
        out_n1 = 0;
        return;
    }
    double n0_f = 0.5 * (double) total_chunks;
    if (gran > 0) n0_f += 0.5 * ((slack0_bytes - slack1_bytes) / (double) gran);
    if (n0_f <= 0.0) {
        out_n0 = 0;
    } else if (n0_f >= (double) total_chunks) {
        out_n0 = total_chunks;
    } else {
        out_n0 = (size_t) std::floor(n0_f + 0.5);
    }
    out_n1 = total_chunks - out_n0;
}

// Bresenham-interleaved owner sequence of length n0 + n1 containing exactly n0 zeros (rank 0)
// and n1 ones (rank 1), so sequential chunk pops distribute physical pages evenly across both GPUs.
inline std::vector<uint8_t> build_interleaved_twin_order(size_t n0, size_t n1) {
    const size_t total = n0 + n1;
    std::vector<uint8_t> order;
    order.reserve(total);
    size_t c0 = 0, c1 = 0;
    for (size_t i = 0; i < total; ++i) {
        if (c0 < n0 && (c1 >= n1 || c0 * n1 <= c1 * n0)) {
            order.push_back(0u);
            ++c0;
        } else {
            order.push_back(1u);
            ++c1;
        }
    }
    return order;
}

}  // namespace strata::ds4
