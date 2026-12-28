// Pinned 2 MiB-hugepage Host-RAM L2 KV cache pool & multimodal prefix matcher for Strata dsv41.
// Zero CUDA header dependency: callers supply pin_fn/unpin_fn callbacks (e.g. cudaHostRegister/Unregister).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#include <unistd.h>
#endif

namespace strata::ds4 {

// Lightweight 32-byte descriptor of a multimodal picture span inside a saved KV slot (0 B pixel data).
// Matches incoming prompts on (start, hash, hash_kind) so both DSI1 (hash_kind=0) and lazy DSI2
// (hash_kind=1, where incoming len==0 prior to vision encoding) hit cleanly without false positives.
struct SlotPic {
    int64_t start = 0;
    int64_t len = 0;
    uint64_t hash = 0;
    uint32_t hash_kind = 0;   // 0 = FNV-1a (DSI1), 1 = DSI2 content hash
    uint32_t reserved = 0;
};
static_assert(sizeof(SlotPic) == 32, "SlotPic must be 32 bytes for stable DS4SLOT2 layout");

// Total physical host RAM in bytes (~0 if unknown).
inline uint64_t host_ram_total_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX s{};
    s.dwLength = sizeof(s);
    return GlobalMemoryStatusEx(&s) ? (uint64_t) s.ullTotalPhys : ~uint64_t{0};
#elif defined(__linux__)
    if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256] = {};
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) {
                std::fclose(f);
                return (uint64_t) kb * 1024ull;
            }
        }
        std::fclose(f);
    }
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long ps = ::sysconf(_SC_PAGESIZE);
    return (pages > 0 && ps > 0) ? (uint64_t) pages * (uint64_t) ps : ~uint64_t{0};
#else
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long ps = ::sysconf(_SC_PAGESIZE);
    return (pages > 0 && ps > 0) ? (uint64_t) pages * (uint64_t) ps : ~uint64_t{0};
#endif
}

// Compute safe byte cap for the Host-RAM pinned KV pool, clamped against BOTH:
//   (1) Live available RAM minus `margin_bytes` (accounts for Engram RAM, copied experts, OS headroom), and
//   (2) `max_pin_frac * total_ram - existing_pinned_bytes` (respects driver pinned-memory ceiling, e.g. 7/8 RAM).
// Rounded down to 2 MiB hugepage granularity.
inline uint64_t compute_kv_host_budget_bytes(double req_gb, uint64_t avail_ram, uint64_t total_ram,
                                             uint64_t existing_pinned_bytes,
                                             uint64_t margin_bytes = 16ULL << 30,
                                             double max_pin_frac = 0.70) {
    if (!(req_gb > 0.0)) return 0u;
    const double max_dbl = (double) (std::numeric_limits<uint64_t>::max() - (2ULL << 20));
    const double req_bytes_d = req_gb * 1073741824.0;
    uint64_t want = req_bytes_d >= max_dbl ? (std::numeric_limits<uint64_t>::max() - (2ULL << 20)) : (uint64_t) req_bytes_d;
    if (avail_ram != ~uint64_t{0}) {
        const uint64_t avail_cap = avail_ram > margin_bytes ? (avail_ram - margin_bytes) : 0u;
        want = std::min(want, avail_cap);
    }
    if (total_ram != ~uint64_t{0} && total_ram > 0 && max_pin_frac > 0.0) {
        const uint64_t pin_lim = (uint64_t) ((double) total_ram * max_pin_frac);
        const uint64_t pin_cap = pin_lim > existing_pinned_bytes ? (pin_lim - existing_pinned_bytes) : 0u;
        want = std::min(want, pin_cap);
    }
    constexpr uint64_t kHuge = 2ULL << 20;
    return want & ~(kHuge - 1u);
}

// Decide whether automatic ExpertStore ("RAM store") allocation should be skipped because all CPU-lane
// experts are already copied into host RAM (`uncopied_cpu == 0`) and either every trunk layer is TP>1
// (where flow_push/store_put bypass ExpertStore), expert_cache is disabled, or host KV pool is enabled.
// Explicit --ssd-cache / DS4_STORE_GB always disables auto-skip.
inline bool kv_host_should_skip_store(bool explicit_store, size_t uncopied_cpu, bool all_tp2,
                                      bool expert_cache, double kv_host_gb) {
    if (explicit_store) return false;
    if (uncopied_cpu > 0) return false;
    return all_tp2 || !expert_cache || kv_host_gb > 0.0;
}

// Prefer zero-copy resident GPU prefix sharing (DS4_PREFIX_SHARE=1) over Host-RAM L2 H2D restore
// on ALL ties (gpu_len >= l2_len) and strict wins, avoiding 128x redundant physical KV copies.
// Only restore from Host-RAM L2 when L2 covers strictly more tokens than any resident GPU prefix.
inline bool kv_host_prefer_gpu_clone(size_t gpu_len, size_t l2_len, size_t local_floor) {
    return gpu_len > local_floor && gpu_len >= l2_len;
}

// Sliding-window ring & partial-compressor-group boundary helpers (SWA correctness invariants).
// Valid ring rows in [0, win): when pos < win, slots [pos, win) are unwritten and must be zeroed.
inline int64_t swa_valid_ring_rows(int64_t pos, int64_t win) {
    if (pos <= 0 || win <= 0) return 0;
    return pos < win ? pos : win;
}

// First unwritten partial-compressor slot index in [0, ratio) at `pos`; slots [rem, ratio) must be zeroed
// whenever `ratio > 1 && rem < ratio` (when rem == 0, the full partial buffer [0, ratio) is unwritten).
inline int swa_comp_used_rows(int64_t pos, int ratio) {
    if (ratio <= 1 || pos <= 0) return 0;
    return (int) (pos % (int64_t) ratio);
}

// Align a shorter live SWA prefix hit `limit` (when src_pos <= win) down to an exact common multiple
// of all layer compression ratios so every layer's partial compressor group starts cleanly at slot 0.
inline int64_t swa_live_prefix_align(int64_t limit, const std::vector<int>& ratios) {
    if (limit <= 0) return 0;
    int64_t lcm_r = 1;
    for (int r : ratios) {
        if (r <= 1) continue;
        int64_t a = lcm_r, b = r;
        while (b != 0) {
            const int64_t t = a % b;
            a = b;
            b = t;
        }
        const int64_t step = r / a;
        if (lcm_r > std::numeric_limits<int64_t>::max() / step) return 0;
        lcm_r *= step;
    }
    return (limit / lcm_r) * lcm_r;
}

// Exact longest prefix length c <= max_len where tokens[0..c) match AND every picture span
// starting before c matches on (start, hash, hash_kind) and lies completely within [0, c).
inline size_t multimodal_prefix_cap(const std::vector<int32_t>& saved_toks,
                                    const std::vector<SlotPic>& saved_pics,
                                    const std::vector<int32_t>& prompt_toks,
                                    const std::vector<SlotPic>& prompt_pics,
                                    size_t max_len) {
    size_t c = 0;
    const size_t lim = std::min(max_len, std::min(saved_toks.size(), prompt_toks.size()));
    while (c < lim && saved_toks[c] == prompt_toks[c]) ++c;
    if (saved_pics.empty() && prompt_pics.empty()) return c;

    auto has_pic = [](const std::vector<SlotPic>& v, const SlotPic& q) -> bool {
        for (const SlotPic& x : v) {
            if (x.start == q.start && x.hash == q.hash && x.hash_kind == q.hash_kind) return true;
        }
        return false;
    };
    bool changed = true;
    while (changed && c > 0) {
        changed = false;
        for (const SlotPic& p : saved_pics) {
            if (p.start < 0 || (size_t) p.start >= c) continue;
            const bool whole_inside = (p.len <= 0) || ((uint64_t) p.start + (uint64_t) p.len <= (uint64_t) c);
            if (!whole_inside || !has_pic(prompt_pics, p)) {
                c = (size_t) p.start;
                changed = true;
            }
        }
        for (const SlotPic& q : prompt_pics) {
            if (q.start < 0 || (size_t) q.start >= c) continue;
            const bool whole_inside = (q.len <= 0) || ((uint64_t) q.start + (uint64_t) q.len <= (uint64_t) c);
            if (!whole_inside || !has_pic(saved_pics, q)) {
                c = (size_t) q.start;
                changed = true;
            }
        }
    }
    return c;
}

// Check whether Linux THP MADV_HUGEPAGE is safe (non-blocking defrag policy) or explicitly forced via STRATA_DS4_THP.
inline bool kv_host_thp_safe() {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    static const bool ok = [] {
        if (const char* e = std::getenv("STRATA_DS4_THP")) return std::atoi(e) != 0;
        std::FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/defrag", "r");
        if (!f) return true;
        char buf[128] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        const std::string s(buf, n);
        return s.find("[madvise]") == std::string::npos && s.find("[always]") == std::string::npos &&
               s.find("[defer+madvise]") == std::string::npos;
    }();
    return ok;
#else
    return false;
#endif
}

// NUMA-balanced placement & parallel prefault helpers for PinnedHugeBuf (zero extra header deps).
namespace kv_host_detail {

struct NodeAvail {
    int node = 0;
    uint64_t avail_bytes = 0;
    uint64_t total_bytes = 0;
    uint32_t sysfs_weight = 0;
};

struct SlabMbindSlice {
    size_t off = 0;
    size_t len = 0;
    int mode = 0;   // 2=MPOL_BIND, 3=MPOL_INTERLEAVE, 6=MPOL_WEIGHTED_INTERLEAVE
    unsigned long mask[4] = {0, 0, 0, 0};
};

inline bool kv_host_numa_enabled() {
    const char* e = std::getenv("DS4_KV_HOST_NUMA");
    return e == nullptr || std::atoi(e) != 0;
}

inline bool kv_host_numa_weighted_enabled() {
    const char* e = std::getenv("DS4_KV_HOST_NUMA_WEIGHTED");
    return e == nullptr || std::atoi(e) != 0;
}

/// Parse comma/colon-separated positive integer NUMA weights (e.g. "2,3" or "40:60").
inline std::vector<uint32_t> parse_numa_weights(const char* s) {
    std::vector<uint32_t> out;
    if (s == nullptr || *s == '\0') return out;
    const char* p = s;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == ':' || *p == ';') ++p;
        if (*p == '\0') break;
        if (*p < '0' || *p > '9') return {};
        char* end = nullptr;
        const unsigned long v = std::strtoul(p, &end, 10);
        if (end == p || v == 0ul) return {};
        out.push_back((uint32_t) std::min<unsigned long>(v, 1000ul));
        p = end;
    }
    return out;
}

inline uint64_t kv_host_node_floor_bytes() {
    const char* e = std::getenv("DS4_KV_HOST_NODE_FLOOR_GB");
    if (e == nullptr || *e == '\0') return 16ULL << 30;
    const double gb = std::atof(e);
    return gb <= 0.0 ? 0ULL : (uint64_t) (gb * 1073741824.0);
}

inline std::vector<NodeAvail> query_numa_avail() {
    std::vector<NodeAvail> out;
#if defined(__linux__)
    std::vector<int> ids;
    if (std::FILE* nf = std::fopen("/sys/devices/system/node/online", "r")) {
        char buf[256] = {};
        if (std::fgets(buf, (int) sizeof(buf), nf) != nullptr) {
            const char* p = buf;
            while (*p != '\0') {
                while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r') ++p;
                if (*p < '0' || *p > '9') break;
                char* end1 = nullptr;
                unsigned long a = std::strtoul(p, &end1, 10);
                unsigned long b = a;
                p = end1;
                if (*p == '-') {
                    ++p;
                    char* end2 = nullptr;
                    b = std::strtoul(p, &end2, 10);
                    p = end2;
                }
                for (unsigned long nd = a; nd <= b && nd < 256ul; ++nd) ids.push_back((int) nd);
            }
        }
        std::fclose(nf);
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    for (int nd : ids) {
        char path[160] = {};
        std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/meminfo", nd);
        uint64_t total = 0, free_b = 0, file_b = 0, srecl = 0, shmem_b = 0, unev_b = 0;
        if (std::FILE* f = std::fopen(path, "r")) {
            char line[256] = {};
            while (std::fgets(line, (int) sizeof(line), f)) {
                unsigned long long kb = 0;
                const char* colon = std::strchr(line, ':');
                if (colon == nullptr) continue;
                if (std::strstr(line, " MemTotal:") && std::sscanf(colon + 1, "%llu", &kb) == 1) total = (uint64_t) kb << 10;
                else if (std::strstr(line, " MemFree:") && std::sscanf(colon + 1, "%llu", &kb) == 1) free_b = (uint64_t) kb << 10;
                else if (std::strstr(line, " FilePages:") && std::sscanf(colon + 1, "%llu", &kb) == 1) file_b = (uint64_t) kb << 10;
                else if (std::strstr(line, " SReclaimable:") && std::sscanf(colon + 1, "%llu", &kb) == 1) srecl = (uint64_t) kb << 10;
                else if (std::strstr(line, " Shmem:") && std::sscanf(colon + 1, "%llu", &kb) == 1) shmem_b = (uint64_t) kb << 10;
                else if (std::strstr(line, " Unevictable:") && std::sscanf(colon + 1, "%llu", &kb) == 1) unev_b = (uint64_t) kb << 10;
            }
            std::fclose(f);
        }
        const uint64_t non_recl = shmem_b + unev_b;
        const uint64_t recl_file = file_b > non_recl ? (file_b - non_recl) : 0ull;
        const uint64_t est = free_b + recl_file + srecl;
        uint32_t sw = 0;
        std::snprintf(path, sizeof(path), "/sys/kernel/mm/mempolicy/weighted_interleave/node%d", nd);
        if (std::FILE* wf = std::fopen(path, "r")) {
            unsigned long wv = 0;
            if (std::fscanf(wf, "%lu", &wv) == 1 && wv > 0ul) sw = (uint32_t) std::min<unsigned long>(wv, 1000ul);
            std::fclose(wf);
        }
        out.push_back({nd, total > 0 ? std::min(total, est) : est, total, sw});
    }
#endif
    return out;
}

/// Pure NUMA selection policy for a PinnedHugeBuf slab (testable without syscalls).
/// Returns mode (0=none, 2=MPOL_BIND, 3=MPOL_INTERLEAVE) and fills `mask[4]`.
inline int choose_slab_numa_policy(const std::vector<NodeAvail>& nodes, size_t cap, int target_numa,
                                   uint64_t floor_bytes, unsigned long mask[4]) {
    mask[0] = mask[1] = mask[2] = mask[3] = 0;
    if (nodes.size() <= 1 || target_numa == -1) return 0;

    auto best_node = [&]() -> int {
        int best = nodes[0].node;
        uint64_t best_a = nodes[0].avail_bytes;
        for (const NodeAvail& na : nodes) {
            if (na.avail_bytes > best_a) { best_a = na.avail_bytes; best = na.node; }
        }
        return best;
    };

    if (target_numa >= 0 && target_numa < 256) {
        int pick = -1;
        for (const NodeAvail& na : nodes) {
            if (na.node == target_numa && na.avail_bytes >= floor_bytes + (uint64_t) cap) {
                pick = target_numa;
                break;
            }
        }
        if (pick < 0) pick = best_node();
        if (pick >= 0 && pick < 256) {
            mask[pick / 64] = 1ul << (pick % 64);
            return 2;   // MPOL_BIND
        }
        return 0;
    }

    // target_numa == -2 (balanced auto):
    // - Slabs >= 64 MiB: MPOL_INTERLEAVE across all nodes above `floor_bytes` (auto-protects smaller Node 0!).
    // - Slabs <  64 MiB: MPOL_BIND to the node with highest live avail RAM (naturally drains excess on larger socket).
    if (cap >= (64ULL << 20)) {
        int n_qual = 0;
        for (const NodeAvail& na : nodes) {
            if (na.node >= 0 && na.node < 256 && na.avail_bytes >= floor_bytes) {
                mask[na.node / 64] |= 1ul << (na.node % 64);
                ++n_qual;
            }
        }
        if (n_qual >= 2) return 3;   // MPOL_INTERLEAVE
        if (n_qual == 1) return 2;   // MPOL_BIND (only one node has headroom above floor!)
    }
    const int pick = best_node();
    if (pick >= 0 && pick < 256) {
        mask[pick / 64] = 1ul << (pick % 64);
        return 2;   // MPOL_BIND
    }
    return 0;
}

/// Plan 2 MiB-aligned NUMA mbind slices for a PinnedHugeBuf slab (pure algorithm, zero syscalls).
/// Supports Linux 6.9+ MPOL_WEIGHTED_INTERLEAVE (mode=6) when sysfs weights already match the desired ratio,
/// and unprivileged multi-slice water-fill (MPOL_BIND + MPOL_INTERLEAVE, <= N VMAs) on all Linux kernels.
inline std::vector<SlabMbindSlice> plan_slab_numa_slices(const std::vector<NodeAvail>& nodes, size_t cap,
                                                         int target_numa, uint64_t floor_bytes, size_t align,
                                                         bool weighted_enabled,
                                                         const std::vector<uint32_t>& explicit_weights) {
    std::vector<SlabMbindSlice> slices;
    if (nodes.size() <= 1 || target_numa == -1 || cap == 0) return slices;
    const size_t al = align == 0 ? (size_t) 4096 : align;

    // Explicit GPU-local target or small slab (< 64 MiB): delegate to existing single-slice policy.
    if (target_numa >= 0 || cap < (64ULL << 20)) {
        SlabMbindSlice sl{};
        sl.off = 0;
        sl.len = cap;
        sl.mode = choose_slab_numa_policy(nodes, cap, target_numa, floor_bytes, sl.mask);
        if (sl.mode == 2 || sl.mode == 3) slices.push_back(sl);
        return slices;
    }

    // Collect qualifying nodes above the headroom safety floor.
    std::vector<NodeAvail> qual;
    qual.reserve(nodes.size());
    for (const NodeAvail& na : nodes) {
        if (na.node >= 0 && na.node < 256 && na.avail_bytes >= floor_bytes) qual.push_back(na);
    }
    if (qual.size() <= 1) {
        SlabMbindSlice sl{};
        sl.off = 0;
        sl.len = cap;
        sl.mode = choose_slab_numa_policy(nodes, cap, target_numa, floor_bytes, sl.mask);
        if (sl.mode == 2 || sl.mode == 3) slices.push_back(sl);
        return slices;
    }

    auto make_interleave_all = [&](int mode) -> SlabMbindSlice {
        SlabMbindSlice sl{};
        sl.off = 0;
        sl.len = cap;
        sl.mode = mode;
        for (const NodeAvail& na : qual) sl.mask[na.node / 64] |= 1ul << (na.node % 64);
        return sl;
    };

    if (!weighted_enabled) {
        slices.push_back(make_interleave_all(3 /* MPOL_INTERLEAVE */));
        return slices;
    }

    // Resolve target positive weights per qualifying node.
    struct WeightedNode {
        int node;
        uint32_t w;
        uint32_t sysfs_w;
    };
    std::vector<WeightedNode> wn;
    wn.reserve(qual.size());

    bool used_explicit = false;
    if (!explicit_weights.empty()) {
        bool by_node_id = true;
        for (const NodeAvail& na : qual) {
            if ((size_t) na.node >= explicit_weights.size() || explicit_weights[(size_t) na.node] == 0) {
                by_node_id = false;
                break;
            }
        }
        if (by_node_id) {
            for (const NodeAvail& na : qual) wn.push_back({na.node, explicit_weights[(size_t) na.node], na.sysfs_weight});
            used_explicit = true;
        } else if (explicit_weights.size() == qual.size()) {
            for (size_t i = 0; i < qual.size(); ++i) wn.push_back({qual[i].node, explicit_weights[i], qual[i].sysfs_weight});
            used_explicit = true;
        }
    }

    if (!used_explicit) {
        // Check if kernel sysfs weighted_interleave already carries non-uniform admin-configured weights.
        bool all_sysfs = true;
        uint32_t smin = ~0u, smax = 0u;
        for (const NodeAvail& na : qual) {
            if (na.sysfs_weight == 0) { all_sysfs = false; break; }
            smin = std::min(smin, na.sysfs_weight);
            smax = std::max(smax, na.sysfs_weight);
        }
        if (all_sysfs && smax > smin) {
            slices.push_back(make_interleave_all(6 /* MPOL_WEIGHTED_INTERLEAVE */));
            return slices;
        }

        // Auto-derive weights from total_bytes (when asymmetric > 5%), else live avail_bytes (when > 5%).
        bool have_tot = true;
        uint64_t tmin = ~0ULL, tmax = 0ULL;
        for (const NodeAvail& na : qual) {
            if (na.total_bytes == 0) { have_tot = false; break; }
            tmin = std::min(tmin, na.total_bytes);
            tmax = std::max(tmax, na.total_bytes);
        }
        if (have_tot && tmax > tmin + (tmin / 20ULL)) {
            for (const NodeAvail& na : qual) {
                const uint32_t w = (uint32_t) std::max<uint64_t>(1ULL, (na.total_bytes * 100ULL + tmin / 2ULL) / tmin);
                wn.push_back({na.node, w, na.sysfs_weight});
            }
        } else {
            uint64_t amin = ~0ULL, amax = 0ULL;
            for (const NodeAvail& na : qual) {
                amin = std::min(amin, na.avail_bytes);
                amax = std::max(amax, na.avail_bytes);
            }
            if (amin > 0 && amax > amin + (amin / 20ULL)) {
                for (const NodeAvail& na : qual) {
                    const uint32_t w = (uint32_t) std::max<uint64_t>(1ULL, (na.avail_bytes * 100ULL + amin / 2ULL) / amin);
                    wn.push_back({na.node, w, na.sysfs_weight});
                }
            } else {
                slices.push_back(make_interleave_all(3 /* MPOL_INTERLEAVE */));
                return slices;
            }
        }
    }

    // If all resolved weights are within 5% of uniform, single standard MPOL_INTERLEAVE suffices.
    uint32_t wmin = ~0u, wmax = 0u;
    uint64_t wsum = 0;
    for (const WeightedNode& x : wn) {
        wmin = std::min(wmin, x.w);
        wmax = std::max(wmax, x.w);
        wsum += x.w;
    }
    if (wsum == 0 || (uint64_t) wmax * 20ULL <= (uint64_t) wmin * 21ULL) {
        slices.push_back(make_interleave_all(3 /* MPOL_INTERLEAVE */));
        return slices;
    }

    // If kernel sysfs weighted_interleave already matches the exact requested ratio, use 1-VMA mode=6.
    bool sysfs_matches = true;
    for (const WeightedNode& x : wn) {
        if (x.sysfs_w == 0 || (uint64_t) x.w * (uint64_t) wn[0].sysfs_w != (uint64_t) wn[0].w * (uint64_t) x.sysfs_w) {
            sysfs_matches = false;
            break;
        }
    }
    if (sysfs_matches) {
        slices.push_back(make_interleave_all(6 /* MPOL_WEIGHTED_INTERLEAVE */));
        return slices;
    }

    // Unprivileged multi-slice water-fill decomposition (at most wn.size() VMAs, exact 2 MiB alignment).
    std::sort(wn.begin(), wn.end(), [](const WeightedNode& a, const WeightedNode& b) {
        return a.w != b.w ? (a.w > b.w) : (a.node < b.node);
    });
    auto make_top_slice = [&](size_t off, size_t len, size_t count) -> SlabMbindSlice {
        SlabMbindSlice sl{};
        sl.off = off;
        sl.len = len;
        sl.mode = (count <= 1) ? 2 /* MPOL_BIND */ : 3 /* MPOL_INTERLEAVE */;
        for (size_t i = 0; i < count; ++i) sl.mask[wn[i].node / 64] |= 1ul << (wn[i].node % 64);
        return sl;
    };

    size_t pos = 0;
    size_t rem = cap;
    for (size_t k = 1; k < wn.size() && rem > 0; ++k) {
        if (wn[k - 1].w <= wn[k].w) continue;
        const uint64_t diff = (uint64_t) (wn[k - 1].w - wn[k].w);
        const uint64_t num = (uint64_t) k * diff * (uint64_t) cap;
        size_t take = (size_t) ((num + wsum / 2ULL) / wsum);
        take = ((take + al / 2u) / al) * al;
        if (take > rem) take = rem;
        if (take == 0) continue;
        slices.push_back(make_top_slice(pos, take, k));
        pos += take;
        rem -= take;
    }
    if (rem > 0) {
        slices.push_back(make_top_slice(pos, rem, wn.size()));
    }
    if (slices.empty()) {
        slices.push_back(make_interleave_all(3 /* MPOL_INTERLEAVE */));
    }
    return slices;
}

inline void prefault_huge_parallel(uint8_t* ptr, size_t cap, size_t step) {
    if (ptr == nullptr || cap == 0 || step == 0) return;
    constexpr size_t kMinPar = 32ULL << 20;
    constexpr size_t kPerThr = 16ULL << 20;
    const int nth = cap >= kMinPar ? std::max(1, std::min(8, (int) (cap / kPerThr))) : 1;
    auto touch = [ptr, step](size_t s0, size_t s1) {
        volatile uint8_t* p = ptr;
        for (size_t off = s0; off < s1; off += step) p[off] = 0;
    };
    if (nth <= 1) {
        touch(0, cap);
        return;
    }
    const size_t n_pages = (cap + step - 1u) / step;
    const size_t per = (n_pages + (size_t) nth - 1u) / (size_t) nth;
    std::vector<std::thread> th;
    th.reserve((size_t) (nth - 1));
    for (int t = 1; t < nth; ++t) {
        const size_t s0 = std::min(cap, (size_t) t * per * step);
        const size_t s1 = std::min(cap, (size_t) (t + 1) * per * step);
        if (s0 < s1) th.emplace_back(touch, s0, s1);
    }
    touch(0, std::min(cap, per * step));
    for (auto& w : th) w.join();
}

}  // namespace kv_host_detail

// 2 MiB-aligned anonymous host buffer with asymmetric-NUMA balancing, optional THP MADV_HUGEPAGE, and parallel
// pre-touch BEFORE GPU pinning (ensuring 2 MiB GPU sysmem leaf PTEs and 3x-4x faster large-slab allocation).
struct PinnedHugeBuf {
    static constexpr size_t kHuge = 2ULL << 20;

    uint8_t* ptr = nullptr;
    size_t cap = 0;        // 2 MiB-rounded backing capacity
    bool pinned = false;
    bool huge_advised = false;
    int numa_policy_mode = 0;      // 0=default, 2=MPOL_BIND, 3=MPOL_INTERLEAVE, 6=MPOL_WEIGHTED_INTERLEAVE/multi-slice
    int numa_slices_applied = 0;   // number of mbind slices successfully applied

    PinnedHugeBuf() = default;
    PinnedHugeBuf(const PinnedHugeBuf&) = delete;
    PinnedHugeBuf& operator=(const PinnedHugeBuf&) = delete;
    PinnedHugeBuf(PinnedHugeBuf&& o) noexcept
        : ptr(o.ptr),
          cap(o.cap),
          pinned(o.pinned),
          huge_advised(o.huge_advised),
          numa_policy_mode(o.numa_policy_mode),
          numa_slices_applied(o.numa_slices_applied) {
        o.ptr = nullptr;
        o.cap = 0;
        o.pinned = false;
        o.huge_advised = false;
        o.numa_policy_mode = 0;
        o.numa_slices_applied = 0;
    }
    PinnedHugeBuf& operator=(PinnedHugeBuf&& o) noexcept {
        if (this != &o) {
            ptr = o.ptr;
            cap = o.cap;
            pinned = o.pinned;
            huge_advised = o.huge_advised;
            numa_policy_mode = o.numa_policy_mode;
            numa_slices_applied = o.numa_slices_applied;
            o.ptr = nullptr;
            o.cap = 0;
            o.pinned = false;
            o.huge_advised = false;
            o.numa_policy_mode = 0;
            o.numa_slices_applied = 0;
        }
        return *this;
    }

    static size_t round_huge(size_t n) {
        if (n > std::numeric_limits<size_t>::max() - kHuge) return 0u;
        return n == 0 ? kHuge : ((n + kHuge - 1u) & ~(kHuge - 1u));
    }

    // target_numa: -2 = smart balanced auto (default), -1 = OS default (MPOL_LOCAL), >=0 = preferred NUMA node w/ headroom guard.
    bool allocate(size_t min_bytes, const std::function<bool(void*, size_t)>& pin_fn, int target_numa = -2) {
        if (ptr != nullptr) return false;
        const size_t sz = round_huge(min_bytes);
        if (sz == 0u || sz > std::numeric_limits<size_t>::max() - kHuge) return false;
#if defined(_WIN32)
        (void) target_numa;
        void* p = VirtualAlloc(nullptr, sz, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!p) return false;
        ptr = (uint8_t*) p;
        cap = sz;
        huge_advised = false;
        numa_policy_mode = 0;
#else
        // Over-map by +2 MiB and trim leading/trailing unaligned edges so VA is strictly 2 MiB-aligned.
        const size_t over = sz + kHuge;
        void* raw = ::mmap(nullptr, over, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) return false;
        const uintptr_t base = (uintptr_t) raw;
        const uintptr_t aligned = (base + (kHuge - 1u)) & ~(uintptr_t) (kHuge - 1u);
        const size_t head = (size_t) (aligned - base);
        const size_t tail = over - head - sz;
        if (head > 0) (void) ::munmap((void*) base, head);
        if (tail > 0) (void) ::munmap((void*) (aligned + sz), tail);
        ptr = (uint8_t*) aligned;
        cap = sz;
        numa_policy_mode = 0;
        numa_slices_applied = 0;
#if defined(__linux__) && defined(SYS_mbind)
        if (target_numa != -1 && kv_host_detail::kv_host_numa_enabled()) {
            auto nodes = kv_host_detail::query_numa_avail();
            const uint64_t floor_b = kv_host_detail::kv_host_node_floor_bytes();
            const bool weighted = kv_host_detail::kv_host_numa_weighted_enabled();
            const auto explicit_w = kv_host_detail::parse_numa_weights(std::getenv("DS4_KV_HOST_NUMA_WEIGHTS"));
            auto slices = kv_host_detail::plan_slab_numa_slices(
                nodes, cap, target_numa, floor_b, kHuge, weighted, explicit_w);
            if (slices.size() == 1 && slices[0].mode == 6 /* MPOL_WEIGHTED_INTERLEAVE */) {
                if (::syscall(SYS_mbind, ptr + slices[0].off, slices[0].len, 6, slices[0].mask, 256ul, 0ul) == 0) {
                    numa_policy_mode = 6;
                    numa_slices_applied = 1;
                } else {
                    // Fallback for kernels without MPOL_WEIGHTED_INTERLEAVE: unprivileged multi-slice mbind.
                    for (auto& na : nodes) na.sysfs_weight = 0;
                    slices = kv_host_detail::plan_slab_numa_slices(
                        nodes, cap, target_numa, floor_b, kHuge, weighted, explicit_w);
                }
            }
            if (numa_slices_applied == 0 && !slices.empty()) {
                int ok_cnt = 0;
                for (const auto& sl : slices) {
                    if (sl.len > 0 && (sl.mode == 2 || sl.mode == 3) &&
                        ::syscall(SYS_mbind, ptr + sl.off, sl.len, sl.mode, sl.mask, 256ul, 0ul) == 0) {
                        ++ok_cnt;
                    }
                }
                if (ok_cnt == (int) slices.size()) {
                    numa_slices_applied = ok_cnt;
                    numa_policy_mode = (slices.size() > 1) ? 6 : slices[0].mode;
                }
            }
        }
#else
        (void) target_numa;
#endif
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (kv_host_thp_safe()) {
            if (::madvise(ptr, cap, MADV_HUGEPAGE) == 0) huge_advised = true;
        }
#endif
        // Parallel-fault every 2 MiB page BEFORE pinning so the OS backs them with contiguous 2 MiB THP pages.
        kv_host_detail::prefault_huge_parallel(ptr, cap, kHuge);
#endif
        pinned = (pin_fn && pin_fn(ptr, cap));
        return true;
    }

    void release(const std::function<void(void*)>& unpin_fn) {
        if (ptr == nullptr) return;
        if (pinned && unpin_fn) unpin_fn(ptr);
#if defined(_WIN32)
        VirtualFree(ptr, 0, MEM_RELEASE);
#else
        (void) ::munmap(ptr, cap);
#endif
        ptr = nullptr;
        cap = 0;
        pinned = false;
        huge_advised = false;
        numa_policy_mode = 0;
        numa_slices_applied = 0;
    }
};

// Size bucket helper for pinned slab reuse (keeps steady-state park/evict zero-syscall & zero-RM-mutex).
inline size_t kv_host_bucket_bytes(size_t need_bytes) {
    if (need_bytes <= (16ULL << 20)) return 16ULL << 20;
    if (need_bytes <= (128ULL << 20)) return ((need_bytes + (16ULL << 20) - 1u) & ~((16ULL << 20) - 1u));
    if (need_bytes <= (512ULL << 20)) return ((need_bytes + (32ULL << 20) - 1u) & ~((32ULL << 20) - 1u));
    if (need_bytes > std::numeric_limits<size_t>::max() - (64ULL << 20)) return 0u;
    return ((need_bytes + (64ULL << 20) - 1u) & ~((64ULL << 20) - 1u));
}

// Budgeted LRU + closed-priority Host-RAM L2 KV Cache with pinned hugepage slab recycling.
class KvHostCache {
public:
    struct Entry {
        std::vector<int32_t> tokens;
        std::vector<SlotPic> pics;
        std::vector<int64_t> cks;
        PinnedHugeBuf buf;
        uint64_t used_bytes = 0;
        uint64_t clock = 0;
        int64_t last_rid = -1;
        bool closed = false;
        bool stale = false;       // outdated turn restored onto GPU: evict before unrelated active entries
        bool superseded = false;  // transient tier-0 mark while parking a newer turn of the same conversation
    };

    struct Stats {
        uint64_t saves = 0;
        uint64_t hits = 0;
        uint64_t evictions = 0;
        uint64_t slab_reuses = 0;
        uint64_t direct_victim_reuses = 0;
        uint64_t slab_allocs = 0;
        uint64_t pin_failures = 0;
        uint64_t dedup_skips = 0;
    };

    // 4-tier eviction priority: Superseded (0) -> Closed (1) -> Outdated/stale (2) -> Active (3).
    static int eviction_tier(const Entry& e) {
        if (e.superseded) return 0;
        if (e.closed) return 1;
        if (e.stale) return 2;
        return 3;
    }

    static bool is_better_victim(const Entry& a, const Entry& b) {
        const int ta = eviction_tier(a);
        const int tb = eviction_tier(b);
        return ta != tb ? (ta < tb) : (a.clock < b.clock);
    }

    KvHostCache() = default;
    ~KvHostCache() { clear(); }
    KvHostCache(const KvHostCache&) = delete;
    KvHostCache& operator=(const KvHostCache&) = delete;

    void configure(uint64_t budget_bytes,
                   std::function<bool(void*, size_t)> pin_fn,
                   std::function<void(void*)> unpin_fn) {
        clear();
        budget_bytes_ = budget_bytes;
        pin_fn_ = std::move(pin_fn);
        unpin_fn_ = std::move(unpin_fn);
    }

    bool enabled() const { return budget_bytes_ > 0; }
    uint64_t budget_bytes() const { return budget_bytes_; }
    uint64_t live_alloc_bytes() const { return live_alloc_bytes_; }
    uint64_t free_alloc_bytes() const { return free_alloc_bytes_; }
    uint64_t total_alloc_bytes() const { return live_alloc_bytes_ + free_alloc_bytes_; }
    uint64_t pinned_alloc_bytes() const {
        uint64_t p = 0;
        for (const Entry& e : entries_) if (e.buf.pinned) p += e.buf.cap;
        for (const FreeBuf& fb : free_list_) if (fb.buf.pinned) p += fb.buf.cap;
        return p;
    }
    size_t entry_count() const { return entries_.size(); }
    const Entry& entry(size_t i) const { return entries_[i]; }
    const Stats& stats() const { return stats_; }

    void clear() {
        for (Entry& e : entries_) e.buf.release(unpin_fn_);
        entries_.clear();
        for (FreeBuf& fb : free_list_) fb.buf.release(unpin_fn_);
        free_list_.clear();
        live_alloc_bytes_ = 0;
        free_alloc_bytes_ = 0;
    }

    // Wave S30: Locate the most-recently-parked active (!closed) L2 entry not currently resident on GPU
    // (used by DS4_KV_L2_AUTO_PREFETCH=1 to warm parked tool-executing conversations back into HBM2 at 0 ms TTFT).
    template <class IsOnGpuFn>
    int find_mru_active(IsOnGpuFn&& is_on_gpu, size_t max_bytes = ~size_t{0}) const {
        int best = -1;
        uint64_t best_clk = 0;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const Entry& e = entries_[i];
            if (e.closed || e.last_rid < 0 || e.buf.ptr == nullptr || e.tokens.empty()) continue;
            if ((size_t) e.used_bytes > max_bytes) continue;
            if (is_on_gpu(e.last_rid)) continue;
            if (best < 0 || e.clock > best_clk) {
                best = (int) i;
                best_clk = e.clock;
            }
        }
        return best;
    }

    // Wave S28: Locate most recent parked L2 entry by conversation last_rid (for non-blocking PREFETCH <rid>).
    int find_by_rid(int64_t rid) const {
        if (rid < 0) return -1;
        int best = -1;
        uint64_t best_clk = 0;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const Entry& e = entries_[i];
            if (e.last_rid != rid || e.buf.ptr == nullptr || e.tokens.empty()) continue;
            if (best < 0 || e.clock > best_clk) {
                best = (int) i;
                best_clk = e.clock;
            }
        }
        return best;
    }

    // True if an identical (tokens, pics) state is already cached (bumps clock, restores active status, skips D2H).
    bool has_exact(const std::vector<int32_t>& tokens, const std::vector<SlotPic>& pics, int64_t last_rid = -1) {
        for (Entry& e : entries_) {
            if (e.tokens.size() == tokens.size() && e.pics.size() == pics.size() &&
                multimodal_prefix_cap(e.tokens, e.pics, tokens, pics, tokens.size()) == tokens.size()) {
                e.clock = ++clock_;
                e.stale = false;
                e.closed = false;
                e.superseded = false;
                if (last_rid >= 0) e.last_rid = last_rid;
                ++stats_.dedup_skips;
                return true;
            }
        }
        return false;
    }

    // Non-destructively mark same-conversation strict-prefix entries as tier-0 Superseded before
    // acquire_buf() so full-budget parking evicts/reuses the conversation's own earlier turn first.
    // Call clear_superseded() (or use ScopedSupersede) so entries stay intact if save fails.
    size_t mark_superseded_for(const std::vector<int32_t>& tokens, const std::vector<SlotPic>& pics) {
        size_t n = 0;
        for (Entry& e : entries_) {
            if (!e.tokens.empty() && e.tokens.size() <= tokens.size()) {
                const size_t c = multimodal_prefix_cap(e.tokens, e.pics, tokens, pics, e.tokens.size());
                if (c == e.tokens.size()) {
                    if (!e.superseded) ++n;
                    e.superseded = true;
                }
            }
        }
        return n;
    }

    void clear_superseded() {
        for (Entry& e : entries_) e.superseded = false;
    }

    struct ScopedSupersede {
        KvHostCache* cache = nullptr;
        ScopedSupersede(KvHostCache& c, const std::vector<int32_t>& tokens, const std::vector<SlotPic>& pics)
            : cache(&c) {
            cache->mark_superseded_for(tokens, pics);
        }
        ~ScopedSupersede() {
            if (cache != nullptr) cache->clear_superseded();
        }
        ScopedSupersede(const ScopedSupersede&) = delete;
        ScopedSupersede& operator=(const ScopedSupersede&) = delete;
    };

    // Acquire a pinned hugepage buffer of at least `need_bytes` (reusing free-list when possible,
    // evicting free-list then 4-tier victims so total_alloc_bytes() + cap <= budget_bytes_, and
    // directly reusing a matching-bucket victim slab without unpin/remap churn).
    bool acquire_buf(size_t need_bytes, PinnedHugeBuf& out) {
        if (budget_bytes_ == 0 || need_bytes == 0) return false;
        const size_t rounded = PinnedHugeBuf::round_huge(need_bytes);
        if (rounded == 0u || rounded > budget_bytes_) return false;
        const size_t raw_bucket = kv_host_bucket_bytes(need_bytes);
        const size_t bucket = (raw_bucket > 0u && raw_bucket <= budget_bytes_) ? raw_bucket : (size_t) rounded;

        // 1. Best-fit recycle from already-pinned free list (avoids RM mutex + page faults!).
        size_t best_f = SIZE_MAX;
        for (size_t i = 0; i < free_list_.size(); ++i) {
            const size_t c = free_list_[i].buf.cap;
            if (c >= need_bytes && c <= bucket + (bucket >> 1)) {
                if (best_f == SIZE_MAX || c < free_list_[best_f].buf.cap) best_f = i;
            }
        }
        if (best_f != SIZE_MAX) {
            out = std::move(free_list_[best_f].buf);
            free_alloc_bytes_ -= out.cap;
            free_list_.erase(free_list_.begin() + (ptrdiff_t) best_f);
            ++stats_.slab_reuses;
            return true;
        }

        // 2. Make room inside budget_bytes_ (free-list oldest first, then 4-tier victim order);
        //    directly steal a matching-bucket victim slab to avoid unpin/munmap/mmap/mbind/pin churn.
        PinnedHugeBuf stolen;
        if (!ensure_room(bucket, need_bytes, &stolen)) return false;
        if (stolen.ptr != nullptr) {
            out = std::move(stolen);
            ++stats_.slab_reuses;
            ++stats_.direct_victim_reuses;
            return true;
        }

        PinnedHugeBuf fresh;
        if (!fresh.allocate(bucket, pin_fn_)) return false;
        if (pin_fn_ && !fresh.pinned) ++stats_.pin_failures;
        ++stats_.slab_allocs;
        out = std::move(fresh);
        return true;
    }

    // Return an unused/failed buffer back into the recycled free-list (or release if over budget).
    void recycle_buf(PinnedHugeBuf&& buf) {
        if (buf.ptr == nullptr) return;
        if (live_alloc_bytes_ + free_alloc_bytes_ + buf.cap <= budget_bytes_) {
            free_alloc_bytes_ += buf.cap;
            free_list_.push_back({std::move(buf), ++clock_});
        } else {
            buf.release(unpin_fn_);
        }
    }

    // Commit a filled buffer as a cached conversation entry, superseding any strict-prefix entry
    // of the same conversation (and returning its slab to the free-list).
    void commit(std::vector<int32_t> tokens, std::vector<SlotPic> pics, std::vector<int64_t> cks,
                PinnedHugeBuf&& buf, uint64_t used_bytes, bool closed = false, int64_t last_rid = -1) {
        if (buf.ptr == nullptr || tokens.empty()) {
            recycle_buf(std::move(buf));
            return;
        }
        // Drop any strictly shorter (or equal) superseded state of the same conversation.
        for (size_t i = entries_.size(); i-- > 0;) {
            const Entry& e = entries_[i];
            if (e.tokens.size() <= tokens.size()) {
                const size_t c = multimodal_prefix_cap(e.tokens, e.pics, tokens, pics, e.tokens.size());
                if (c == e.tokens.size()) {
                    drop_entry(i, /*recycle=*/true);
                }
            }
        }
        const size_t cap = buf.cap;
        // Trim free_list if superseding + new buf temporarily pushes over budget.
        while (!free_list_.empty() && live_alloc_bytes_ + free_alloc_bytes_ + cap > budget_bytes_) {
            drop_oldest_free();
        }
        while (!entries_.empty() && live_alloc_bytes_ + free_alloc_bytes_ + cap > budget_bytes_) {
            evict_one(/*recycle=*/false);
        }
        clear_superseded();
        if (live_alloc_bytes_ + cap > budget_bytes_) {
            buf.release(unpin_fn_);
            return;
        }
        Entry ent;
        ent.tokens = std::move(tokens);
        ent.pics = std::move(pics);
        ent.cks = std::move(cks);
        ent.buf = std::move(buf);
        ent.used_bytes = used_bytes;
        ent.clock = ++clock_;
        ent.last_rid = last_rid;
        ent.closed = closed;
        ent.stale = false;
        ent.superseded = false;
        live_alloc_bytes_ += cap;
        entries_.push_back(std::move(ent));
        ++stats_.saves;
    }

    // Pick best entry matching `prompt` + `prompt_pics` strictly beyond `floor` tokens.
    // Sets `out_len` to the restorable token count (whole entry or best interior checkpoint <= c).
    size_t pick(const std::vector<int32_t>& prompt, const std::vector<SlotPic>& prompt_pics,
                size_t floor, size_t& out_len) const {
        out_len = 0;
        if (entries_.empty() || prompt.size() < 2) return SIZE_MAX;
        size_t best = SIZE_MAX;
        const size_t lim = prompt.size() - 1;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const Entry& e = entries_[i];
            if (e.tokens.size() <= floor) continue;
            const size_t c = multimodal_prefix_cap(e.tokens, e.pics, prompt, prompt_pics, lim);
            if (c <= floor) continue;
            size_t u = (c == e.tokens.size()) ? c : 0u;
            if (u == 0) {
                for (int64_t k : e.cks) {
                    if (k > 0 && (size_t) k <= c && (size_t) k > u) {
                        // Also ensure checkpoint k does not split a saved picture span.
                        bool splits_pic = false;
                        for (const SlotPic& p : e.pics) {
                            if (p.start >= 0 && (size_t) p.start < (size_t) k && p.len > 0 &&
                                (uint64_t) p.start + (uint64_t) p.len > (uint64_t) k) {
                                splits_pic = true;
                                break;
                            }
                        }
                        if (!splits_pic) u = (size_t) k;
                    }
                }
            }
            if (u > out_len && u > floor) {
                best = i;
                out_len = u;
            }
        }
        return best;
    }

    void touch(size_t idx, int64_t last_rid = -1) {
        if (idx < entries_.size()) {
            entries_[idx].clock = ++clock_;
            entries_[idx].closed = false;
            if (last_rid >= 0) entries_[idx].last_rid = last_rid;
            ++stats_.hits;
        }
    }

    // Record a restore onto a live GPU slot: this host copy is now an older/outdated turn
    // (tier 2) and leaves host RAM before unrelated active parked entries under pressure.
    void mark_outdated(size_t idx, int64_t last_rid = -1) {
        if (idx < entries_.size()) {
            entries_[idx].clock = ++clock_;
            entries_[idx].closed = false;
            entries_[idx].stale = true;
            if (last_rid >= 0) entries_[idx].last_rid = last_rid;
            ++stats_.hits;
        }
    }

    int mark_closed(const std::vector<int32_t>& tokens, const std::vector<SlotPic>& pics) {
        int n = 0;
        for (Entry& e : entries_) {
            if (e.tokens.size() == tokens.size() &&
                multimodal_prefix_cap(e.tokens, e.pics, tokens, pics, tokens.size()) == tokens.size()) {
                if (!e.closed) ++n;
                e.closed = true;
            }
        }
        return n;
    }

    int mark_closed_rid(int64_t rid) {
        if (rid < 0) return 0;
        int n = 0;
        for (Entry& e : entries_) {
            if (e.last_rid == rid) {
                if (!e.closed) ++n;
                e.closed = true;
            }
        }
        return n;
    }

    void drop(size_t idx) {
        if (idx < entries_.size()) drop_entry(idx, /*recycle=*/true);
    }

private:
    struct FreeBuf {
        PinnedHugeBuf buf;
        uint64_t clock = 0;
    };

    void drop_oldest_free() {
        if (free_list_.empty()) return;
        size_t old = 0;
        for (size_t i = 1; i < free_list_.size(); ++i)
            if (free_list_[i].clock < free_list_[old].clock) old = i;
        free_alloc_bytes_ -= free_list_[old].buf.cap;
        free_list_[old].buf.release(unpin_fn_);
        free_list_.erase(free_list_.begin() + (ptrdiff_t) old);
    }

    void drop_entry(size_t idx, bool recycle) {
        live_alloc_bytes_ -= entries_[idx].buf.cap;
        PinnedHugeBuf b = std::move(entries_[idx].buf);
        entries_.erase(entries_.begin() + (ptrdiff_t) idx);
        if (recycle && live_alloc_bytes_ + free_alloc_bytes_ + b.cap <= budget_bytes_) {
            free_alloc_bytes_ += b.cap;
            free_list_.push_back({std::move(b), ++clock_});
        } else {
            b.release(unpin_fn_);
        }
    }

    size_t pick_victim() const {
        if (entries_.empty()) return SIZE_MAX;
        size_t vic = 0;
        for (size_t i = 1; i < entries_.size(); ++i) {
            if (is_better_victim(entries_[i], entries_[vic])) vic = i;
        }
        return vic;
    }

    bool evict_one(bool recycle) {
        const size_t vic = pick_victim();
        if (vic == SIZE_MAX) return false;
        drop_entry(vic, recycle);
        ++stats_.evictions;
        return true;
    }

    bool ensure_room(size_t need_cap, size_t min_bytes = 0, PinnedHugeBuf* stolen = nullptr) {
        while (!free_list_.empty() && live_alloc_bytes_ + free_alloc_bytes_ + need_cap > budget_bytes_) {
            drop_oldest_free();
        }
        const size_t max_steal = (need_cap <= std::numeric_limits<size_t>::max() - (need_cap >> 1))
                                     ? (need_cap + (need_cap >> 1))
                                     : std::numeric_limits<size_t>::max();
        while (!entries_.empty() && live_alloc_bytes_ + free_alloc_bytes_ + need_cap > budget_bytes_) {
            const size_t vic = pick_victim();
            if (vic == SIZE_MAX) break;
            if (stolen != nullptr && stolen->ptr == nullptr && min_bytes > 0) {
                const size_t vc = entries_[vic].buf.cap;
                if (vc >= min_bytes && vc <= max_steal) {
                    live_alloc_bytes_ -= vc;
                    *stolen = std::move(entries_[vic].buf);
                    entries_.erase(entries_.begin() + (ptrdiff_t) vic);
                    ++stats_.evictions;
                    return true;
                }
            }
            drop_entry(vic, /*recycle=*/false);
            ++stats_.evictions;
        }
        return live_alloc_bytes_ + free_alloc_bytes_ + need_cap <= budget_bytes_;
    }

    uint64_t budget_bytes_ = 0;
    uint64_t live_alloc_bytes_ = 0;
    uint64_t free_alloc_bytes_ = 0;
    uint64_t clock_ = 0;
    std::vector<Entry> entries_;
    std::vector<FreeBuf> free_list_;
    std::function<bool(void*, size_t)> pin_fn_;
    std::function<void(void*)> unpin_fn_;
    Stats stats_;
};

}  // namespace strata::ds4
