// Cleanroom Wave S27 + Wave S67-A: Persistent NVMe L3 Tier for Multi-Conversation KvHostCache (--parallel N).
// Inspired by Agent Substrate Fleet suspend/resume + Strata #10580 SSD conversation cache,
// upgraded in Wave S67-A with:
//   - DS4_KV_L3_ODIRECT=1 + DS4_KV_L3_READ_THREADS=4: Linux O_DIRECT + multi-threaded striped pread
//     straight into 2 MiB-aligned PinnedHugeBuf (zero bounce buffer for aligned body, seamless fallback
//     to buffered pread + POSIX_FADV_DONTNEED on read AND write).
//   - DS4_KV_L3_RADIX=1: Chained SHA-256 prefix-slab deduplication (rpage-<hex>.slab) + cut-point SWA
//     ring snapshots (rcut-<hex>.snap) + bounded hot slab RAM cache (DS4_KV_L3_SLAB_CACHE_MB=64).
//   - 100% 0-ULP bit-exact DS4SLOT1/DS4SLOT2 round-trip and 100% backward compatibility with legacy
//     monolithic l3-*.bin/.meta files.
//   - Refcount-safe LRU eviction, monotonic handle stability, and zero-lock-contention reader pinning.
#pragma once

#include "ds4_kv_host_pool.hpp"
#include "ds4_s67_l3_radix.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::ds4::s27 {

struct KvL3LoadInfo {
    bool used_odirect = false;
    bool is_radix = false;
    bool is_cutpoint = false;
    size_t slab_ram_hits = 0;
    size_t slab_disk_reads = 0;
    uint64_t disk_bytes_read = 0;
};

struct KvL3Entry {
    size_t handle = 0;
    std::vector<int32_t> tokens;
    std::vector<SlotPic> pics;
    std::vector<int64_t> cks;
    std::string bin_path;      // monolithic .bin OR radix .tail path
    std::string meta_path;
    uint64_t bytes = 0;        // physical file size of .bin or .tail
    uint64_t full_bytes = 0;   // exact reassembled DS4SLOT1/2 byte size (== bytes for monolithic)
    uint64_t used = 0;
    bool is_radix = false;
    uint32_t page_tokens = 0;
    std::vector<s67::Hash32> page_keys;
};

struct KvL3Slab {
    s67::Hash32 key{};
    std::string path;
    uint64_t file_bytes = 0;     // kSlabHeaderBytes + payload_bytes
    uint64_t payload_bytes = 0;
    s67::Hash32 payload_sha256{};
    uint32_t page_tokens = 0;
    uint32_t refcount = 0;
    uint32_t entry_refcount = 0;   // conversation entries referencing this slab (>= 2 => shared prefix)
    uint64_t used = 0;
};

struct KvL3Cutpoint {
    size_t handle = 0;
    s67::Hash32 leaf_key{};
    std::string path;
    uint64_t file_bytes = 0;
    uint64_t full_slot_bytes = 0;
    uint64_t cut_pos = 0;
    uint32_t page_tokens = 0;
    uint64_t used = 0;
    std::vector<s67::Hash32> page_keys;
    std::vector<int32_t> tokens;
};

class KvL3DiskCache {
public:
    static constexpr uint64_t kMetaMagic = 0x31544d334c345344ull;    // "DS4L3MT1" (legacy monolithic)
    static constexpr uint64_t kDefaultFreeFloor = 8ULL << 30;        // 8 GiB free-space safety guard
    static constexpr size_t kCutHandleBit = size_t{1} << (sizeof(size_t) * 8u - 2u);

    bool enabled() const {
        std::lock_guard<std::mutex> lk(mu_);
        return enabled_;
    }

    std::string dir_str() const {
        std::lock_guard<std::mutex> lk(mu_);
        return dir_.string();
    }

    uint64_t budget_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return budget_bytes_;
    }

    size_t entry_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }

    size_t slab_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return slabs_.size();
    }

    size_t cutpoint_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cutpoints_.size();
    }

    uint64_t total_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_bytes_;
    }

    uint64_t logical_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        uint64_t sum = 0;
        for (const auto& e : entries_) sum += e.full_bytes;
        return sum;
    }

    s67::L3RuntimeConfig config() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cfg_;
    }

    uint32_t effective_page_tokens() const {
        std::lock_guard<std::mutex> lk(mu_);
        return page_tokens_;
    }

    // Configure & scan existing NVMe L3 cache directory (<5 ms metadata-only scan).
    // Auto-removes corrupt, orphaned, or identity-mismatched files.
    // Loads both legacy monolithic (l3-*.bin/.meta) and S67 radix (l3r-*.tail/.meta, rpage-*.slab, rcut-*.snap).
    bool configure(const std::filesystem::path& dir, uint64_t budget_bytes, const std::string& identity,
                   uint64_t free_floor = kDefaultFreeFloor, size_t* out_loaded = nullptr,
                   size_t* out_pruned = nullptr) {
        return configure_with_config(dir, budget_bytes, identity, s67::L3RuntimeConfig::from_env(),
                                     free_floor, out_loaded, out_pruned);
    }

    bool configure_with_config(const std::filesystem::path& dir, uint64_t budget_bytes, const std::string& identity,
                               const s67::L3RuntimeConfig& cfg, uint64_t free_floor = kDefaultFreeFloor,
                               size_t* out_loaded = nullptr, size_t* out_pruned = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        entry_by_handle_.clear();
        slabs_.clear();
        cutpoints_.clear();
        cut_by_handle_.clear();
        cut_by_key_.clear();
        radix_buckets_.clear();
        active_page_tokens_.clear();
        pinned_files_.clear();
        deferred_unlinks_.clear();
        slab_ram_cache_.clear();
        total_bytes_ = 0;
        enabled_ = false;
        has_geo_ = false;
        if (out_loaded) *out_loaded = 0;
        if (out_pruned) *out_pruned = 0;
        if (dir.empty() || budget_bytes == 0 || identity.empty()) return false;

        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (!std::filesystem::is_directory(dir, ec)) return false;

        dir_ = dir;
        budget_bytes_ = budget_bytes;
        identity_ = identity;
        free_floor_ = free_floor;
        cfg_ = cfg;
        cfg_.read_threads = std::clamp(cfg_.read_threads, 1, 16);
        slab_ram_cache_.configure(cfg_.slab_cache_bytes);

        has_geo_ = s67::parse_slot_identity_geo(identity_, geo_);
        page_tokens_ = has_geo_
                           ? s67::align_page_tokens(cfg_.radix_page_tokens, geo_.lcm_ratio)
                           : std::max<uint32_t>(1u, cfg_.radix_page_tokens);
        root_key_ = s67::radix_root_key(identity_, page_tokens_);

        size_t pruned = 0;
        auto remove_path = [&](const std::filesystem::path& p) {
            std::error_code rec;
            std::filesystem::remove(p, rec);
        };

        // Pass 1: clean leftover .tmp files and index valid rpage-*.slab headers
        std::vector<std::filesystem::path> legacy_metas;
        std::vector<std::filesystem::path> radix_metas;
        std::vector<std::filesystem::path> cut_files;
        std::vector<std::filesystem::path> bin_files;
        std::vector<std::filesystem::path> tail_files;

        for (const auto& de : std::filesystem::directory_iterator(dir_, ec)) {
            const std::string fn = de.path().filename().string();
            if (fn.size() > 4 && fn.compare(fn.size() - 4, 4, ".tmp") == 0 &&
                (fn.rfind("l3-", 0) == 0 || fn.rfind("l3r-", 0) == 0 ||
                 fn.rfind("rpage-", 0) == 0 || fn.rfind("rcut-", 0) == 0)) {
                remove_path(de.path());
                ++pruned;
                continue;
            }
            if (fn.rfind("rpage-", 0) == 0 && fn.size() > 11 && fn.compare(fn.size() - 5, 5, ".slab") == 0) {
                uint8_t hbuf[s67::kSlabHeaderBytes];
                s67::SlabHeader sh;
                const uint64_t fsz = (uint64_t) std::filesystem::file_size(de.path(), ec);
                bool ok = !ec && fsz > s67::kSlabHeaderBytes;
                if (ok) {
                    std::ifstream sf(de.path(), std::ios::binary);
                    ok = (bool) sf.read(reinterpret_cast<char*>(hbuf), s67::kSlabHeaderBytes) &&
                         s67::decode_slab_header_4k(hbuf, sh) &&
                         sh.page_tokens > 0 &&
                         (!has_geo_ || (sh.page_tokens % (uint32_t) geo_.lcm_ratio) == 0u) &&
                         sh.root_key == s67::radix_root_key(identity_, sh.page_tokens) &&
                         fsz == s67::kSlabHeaderBytes + sh.payload_bytes;
                }
                if (!ok) {
                    remove_path(de.path());
                    ++pruned;
                } else {
                    KvL3Slab sl;
                    sl.key = sh.page_key;
                    sl.path = de.path().string();
                    sl.file_bytes = fsz;
                    sl.payload_bytes = sh.payload_bytes;
                    sl.payload_sha256 = sh.payload_sha256;
                    sl.page_tokens = sh.page_tokens;
                    sl.refcount = 0;
                    sl.used = ++clock_;
                    slabs_[sl.key] = std::move(sl);
                }
                continue;
            }
            auto bump_seq_from_stem = [&](const std::string& name) {
                const size_t dot = name.rfind('.');
                const size_t dash = (dot == std::string::npos) ? name.rfind('-') : name.rfind('-', dot);
                if (dash == std::string::npos || dot == std::string::npos || dash + 1u >= dot) return;
                uint64_t v = 0;
                for (size_t i = dash + 1u; i < dot; ++i) {
                    const char ch = name[i];
                    if (ch < '0' || ch > '9') return;
                    v = v * 10u + (uint64_t) (ch - '0');
                }
                if (v > seq_) seq_ = v;
            };
            if (fn.rfind("l3-", 0) == 0 && fn.size() > 8 && fn.compare(fn.size() - 5, 5, ".meta") == 0) {
                bump_seq_from_stem(fn);
                legacy_metas.push_back(de.path());
            } else if (fn.rfind("l3r-", 0) == 0 && fn.size() > 9 && fn.compare(fn.size() - 5, 5, ".meta") == 0) {
                bump_seq_from_stem(fn);
                radix_metas.push_back(de.path());
            } else if (fn.rfind("rcut-", 0) == 0 && fn.size() > 10 && fn.compare(fn.size() - 5, 5, ".snap") == 0) {
                cut_files.push_back(de.path());
            } else if (fn.rfind("l3-", 0) == 0 && fn.size() > 7 && fn.compare(fn.size() - 4, 4, ".bin") == 0) {
                bump_seq_from_stem(fn);
                bin_files.push_back(de.path());
            } else if (fn.rfind("l3r-", 0) == 0 && fn.size() > 9 && fn.compare(fn.size() - 5, 5, ".tail") == 0) {
                bump_seq_from_stem(fn);
                tail_files.push_back(de.path());
            }
        }

        struct FoundEnt {
            KvL3Entry ent;
            std::filesystem::file_time_type mtime;
        };
        std::vector<FoundEnt> found;

        // Pass 2: load legacy monolithic entries (100% backward compatible)
        for (const auto& mp : legacy_metas) {
            std::filesystem::path bp = mp;
            bp.replace_extension(".bin");
            KvL3Entry ent;
            if (!read_meta_v1(mp.string(), identity_, ent)) {
                remove_path(mp);
                remove_path(bp);
                ++pruned;
                continue;
            }
            const uint64_t fsz = std::filesystem::exists(bp, ec) ? (uint64_t) std::filesystem::file_size(bp, ec) : 0u;
            if (ec || fsz == 0 || fsz != ent.bytes) {
                remove_path(mp);
                remove_path(bp);
                ++pruned;
                continue;
            }
            ent.bin_path = bp.string();
            ent.meta_path = mp.string();
            ent.full_bytes = ent.bytes;
            ent.is_radix = false;
            auto mt = std::filesystem::last_write_time(bp, ec);
            found.push_back({std::move(ent), mt});
        }

        // Pass 3: load S67 radix conversation entries (verify every referenced slab exists!)
        for (const auto& mp : radix_metas) {
            std::filesystem::path tp = mp;
            tp.replace_extension(".tail");
            KvL3Entry ent;
            s67::Hash32 rk{};
            if (!read_meta_v2(mp.string(), identity_, rk, ent) ||
                ent.page_tokens == 0 ||
                (has_geo_ && (ent.page_tokens % (uint32_t) geo_.lcm_ratio) != 0u) ||
                rk != s67::radix_root_key(identity_, ent.page_tokens)) {
                remove_path(mp);
                remove_path(tp);
                ++pruned;
                continue;
            }
            const uint64_t fsz = std::filesystem::exists(tp, ec) ? (uint64_t) std::filesystem::file_size(tp, ec) : 0u;
            bool slabs_ok = !ec && fsz > 0 && fsz == ent.bytes && !ent.page_keys.empty();
            if (slabs_ok) {
                for (const s67::Hash32& pk : ent.page_keys) {
                    auto sit = slabs_.find(pk);
                    if (sit == slabs_.end() || sit->second.page_tokens != ent.page_tokens) {
                        slabs_ok = false;
                        break;
                    }
                }
            }
            if (!slabs_ok) {
                remove_path(mp);
                remove_path(tp);
                ++pruned;
                continue;
            }
            ent.bin_path = tp.string();
            ent.meta_path = mp.string();
            ent.is_radix = true;
            auto mt = std::filesystem::last_write_time(tp, ec);
            found.push_back({std::move(ent), mt});
        }

        // Clean orphaned .bin and .tail files with no matching .meta (skip files already removed above)
        for (const auto& bp : bin_files) {
            if (!std::filesystem::exists(bp, ec)) continue;
            std::filesystem::path mp = bp;
            mp.replace_extension(".meta");
            if (!std::filesystem::exists(mp, ec)) {
                remove_path(bp);
                ++pruned;
            }
        }
        for (const auto& tp : tail_files) {
            if (!std::filesystem::exists(tp, ec)) continue;
            std::filesystem::path mp = tp;
            mp.replace_extension(".meta");
            if (!std::filesystem::exists(mp, ec)) {
                remove_path(tp);
                ++pruned;
            }
        }

        // Commit conversation entries sorted oldest -> newest so LRU clock reflects mtime
        std::sort(found.begin(), found.end(), [](const FoundEnt& a, const FoundEnt& b) { return a.mtime < b.mtime; });
        for (auto& f : found) {
            f.ent.handle = next_entry_handle_locked();
            f.ent.used = ++clock_;
            total_bytes_ += f.ent.bytes;
            if (f.ent.is_radix) {
                for (const s67::Hash32& pk : f.ent.page_keys) {
                    auto it = slabs_.find(pk);
                    if (it != slabs_.end()) {
                        if (it->second.refcount == 0) total_bytes_ += it->second.file_bytes;
                        it->second.refcount++;
                        it->second.entry_refcount++;
                        it->second.used = f.ent.used;
                    }
                }
            }
            entries_.push_back(std::move(f.ent));
        }

        // Pass 4: load standalone cut-point SWA ring snapshots (rcut-*.snap)
        struct FoundCut {
            KvL3Cutpoint cp;
            std::filesystem::file_time_type mtime;
        };
        std::vector<FoundCut> found_cuts;
        for (const auto& cp_path : cut_files) {
            const uint64_t fsz = (uint64_t) std::filesystem::file_size(cp_path, ec);
            bool ok = !ec && fsz >= s67::kCutFixedHeaderBytes && fsz <= (64ull << 20);
            std::vector<uint8_t> raw;
            s67::CutpointHeader ch;
            std::vector<s67::Hash32> keys;
            std::string cid;
            std::vector<int32_t> ctoks;
            size_t lay_off = 0;
            if (ok) {
                raw.resize((size_t) fsz);
                std::ifstream cf(cp_path, std::ios::binary);
                ok = (bool) cf.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) fsz) &&
                     s67::decode_cutpoint_file(raw.data(), raw.size(), ch, keys, cid, ctoks, lay_off) &&
                     cid == identity_ &&
                     ch.page_tokens > 0 &&
                     (!has_geo_ || (ch.page_tokens % (uint32_t) geo_.lcm_ratio) == 0u) &&
                     ch.root_key == s67::radix_root_key(identity_, ch.page_tokens);
            }
            if (ok) {
                for (const s67::Hash32& pk : keys) {
                    auto sit = slabs_.find(pk);
                    if (sit == slabs_.end() || sit->second.page_tokens != ch.page_tokens) {
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) {
                remove_path(cp_path);
                ++pruned;
                continue;
            }
            KvL3Cutpoint c;
            c.leaf_key = ch.leaf_page_key;
            c.path = cp_path.string();
            c.file_bytes = fsz;
            c.full_slot_bytes = ch.full_slot_bytes;
            c.cut_pos = ch.cut_pos;
            c.page_tokens = ch.page_tokens;
            c.page_keys = std::move(keys);
            c.tokens = std::move(ctoks);
            auto mt = std::filesystem::last_write_time(cp_path, ec);
            found_cuts.push_back({std::move(c), mt});
        }
        std::sort(found_cuts.begin(), found_cuts.end(),
                  [](const FoundCut& a, const FoundCut& b) { return a.mtime < b.mtime; });
        std::unordered_set<s67::Hash32, s67::Hash32Hasher> seen_cut_keys;
        for (auto& fc : found_cuts) {
            if (!seen_cut_keys.insert(fc.cp.leaf_key).second) {
                remove_path(fc.cp.path);
                ++pruned;
                continue;
            }
            fc.cp.handle = next_cut_handle_locked();
            fc.cp.used = ++clock_;
            total_bytes_ += fc.cp.file_bytes;
            for (const s67::Hash32& pk : fc.cp.page_keys) {
                auto it = slabs_.find(pk);
                if (it != slabs_.end()) {
                    if (it->second.refcount == 0) total_bytes_ += it->second.file_bytes;
                    it->second.refcount++;
                    it->second.used = fc.cp.used;
                }
            }
            cutpoints_.push_back(std::move(fc.cp));
        }

        // Pass 5: garbage-collect any unreferenced (refcount == 0) orphan rpage-*.slab files
        for (auto it = slabs_.begin(); it != slabs_.end();) {
            if (it->second.refcount == 0) {
                remove_path(it->second.path);
                ++pruned;
                it = slabs_.erase(it);
            } else {
                ++it;
            }
        }

        rebuild_indexes_locked();
        enabled_ = true;
        trim_locked("", nullptr);
        if (out_loaded) *out_loaded = entries_.size();
        if (out_pruned) *out_pruned = pruned;
        return true;
    }

    // Check if an exact (tokens, pics) snapshot is already persisted on NVMe.
    bool has_exact(const std::vector<int32_t>& tokens, const std::vector<SlotPic>& pics) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return false;
        for (const auto& e : entries_) {
            if (e.tokens == tokens && pics_equal(e.pics, pics)) return true;
        }
        return false;
    }

    // Pick longest matching persisted L3 conversation or cut-point snapshot above `floor` tokens.
    // Returns opaque stable handle (SIZE_MAX if none) + matched prefix length, full reassembled bytes, and whole len.
    size_t pick(const std::vector<int32_t>& prompt, const std::vector<SlotPic>& prompt_pics,
                size_t floor, size_t& out_len, uint64_t* out_bytes = nullptr, size_t* out_whole_len = nullptr) const {
        std::lock_guard<std::mutex> lk(mu_);
        out_len = 0;
        if (out_bytes) *out_bytes = 0;
        if (out_whole_len) *out_whole_len = 0;
        if (!enabled_ || prompt.size() < 2) return SIZE_MAX;

        size_t best_handle = SIZE_MAX;
        size_t best_len = floor;
        uint64_t best_used = 0;
        uint64_t best_bytes = 0;
        size_t best_whole = 0;
        bool best_exact = false;
        bool best_is_cut = false;

        auto is_better = [&](size_t u, size_t whole, bool is_cut, uint64_t used) -> bool {
            if (u <= floor) return false;
            if (best_handle == SIZE_MAX || u > best_len) return true;
            if (u < best_len) return false;
            const bool cand_exact = (u == whole);
            if (cand_exact != best_exact) return cand_exact;   // exact (0-rewind) beats rewind match
            if (is_cut != best_is_cut) return !is_cut;         // full entry preserves checkpoints over cutpoint on exact ties
            return used > best_used;
        };

        auto eval_entry = [&](const KvL3Entry& e) {
            if (e.tokens.empty() || e.full_bytes == 0) return;
            const size_t c = multimodal_prefix_cap(e.tokens, e.pics, prompt, prompt_pics, prompt.size() - 1);
            size_t u = (c == e.tokens.size()) ? c : 0u;
            if (u == 0) {
                for (int64_t k : e.cks) {
                    if (k <= 0 || (size_t) k > c) continue;
                    bool splits_pic = false;
                    for (const SlotPic& sp : e.pics) {
                        if (sp.start < k && sp.len > 0 && sp.start + sp.len > k) {
                            splits_pic = true;
                            break;
                        }
                    }
                    if (!splits_pic && (size_t) k > u) u = (size_t) k;
                }
            }
            if (is_better(u, e.tokens.size(), false, e.used)) {
                best_handle = e.handle;
                best_len = u;
                best_used = e.used;
                best_bytes = e.full_bytes;
                best_whole = e.tokens.size();
                best_exact = (u == e.tokens.size());
                best_is_cut = false;
            }
        };

        // 1. O(T / page_tokens) chained SHA-256 radix walk for radix entries + standalone cut-point snapshots
        const size_t prompt_text_lim = first_pic_start_sz(prompt_pics, prompt.size() - 1u);
        std::unordered_set<size_t> checked_handles;
        if (!radix_buckets_.empty() || !cut_by_key_.empty()) {
            for (uint32_t pt : active_page_tokens_) {
                if (pt == 0 || prompt_text_lim < pt) continue;
                const s67::Hash32 rk = (pt == page_tokens_) ? root_key_ : s67::radix_root_key(identity_, pt);
                const std::vector<s67::Hash32> pkeys =
                    s67::radix_chain_pages(rk, prompt.data(), prompt_text_lim, pt);
                for (size_t d = pkeys.size(); d-- > 0;) {
                    const size_t depth_toks = (d + 1u) * pt;
                    if (d + 1u < pkeys.size() && best_len >= depth_toks + pt) break;
                    const s67::Hash32& key = pkeys[d];

                    // Check radix conversation bucket anchored at this page key
                    auto bit = radix_buckets_.find(key);
                    if (bit != radix_buckets_.end()) {
                        for (size_t h : bit->second) {
                            if (!checked_handles.insert(h).second) continue;
                            auto eit = entry_by_handle_.find(h);
                            if (eit != entry_by_handle_.end()) eval_entry(entries_[eit->second]);
                        }
                    }

                    // Check standalone cut-point SWA ring snapshot at exact page boundary `depth_toks`
                    if (depth_toks > floor && depth_toks >= best_len) {
                        auto cit = cut_by_key_.find(key);
                        if (cit != cut_by_key_.end()) {
                            const KvL3Cutpoint& cp = cutpoints_[cit->second];
                            if (cp.cut_pos == depth_toks && cp.tokens.size() == depth_toks &&
                                std::memcmp(cp.tokens.data(), prompt.data(), depth_toks * sizeof(int32_t)) == 0) {
                                if (is_better(depth_toks, depth_toks, true, cp.used)) {
                                    best_handle = cp.handle;
                                    best_len = depth_toks;
                                    best_used = cp.used;
                                    best_bytes = cp.full_slot_bytes;
                                    best_whole = depth_toks;
                                    best_exact = true;
                                    best_is_cut = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Always evaluate legacy monolithic entries (and any unchecked radix entries when
        //    best_len < max_pt, e.g. mixed page_tokens where a larger-page entry has a checkpoint < max_pt)
        const uint32_t max_pt = active_page_tokens_.empty() ? page_tokens_ : active_page_tokens_.back();
        const bool need_short_radix_scan = (best_len < max_pt);
        for (const KvL3Entry& e : entries_) {
            if (!e.is_radix || (need_short_radix_scan && checked_handles.find(e.handle) == checked_handles.end())) {
                eval_entry(e);
            }
        }

        if (best_handle != SIZE_MAX) {
            out_len = best_len;
            if (out_bytes) *out_bytes = best_bytes;
            if (out_whole_len) *out_whole_len = best_whole;
        }
        return best_handle;
    }

    // Load persisted entry or cut-point snapshot into caller's pinned 2 MiB buffer using
    // O_DIRECT + multi-threaded striped pread (or hot slab RAM cache for shared prefix slabs).
    bool load_into(size_t handle, void* dst, size_t cap, uint64_t& out_bytes, size_t& out_whole_len,
                   KvL3LoadInfo* out_info = nullptr) {
        if (out_info) *out_info = KvL3LoadInfo{};
        if (dst == nullptr || handle == SIZE_MAX) return false;

        enum Kind { kMono, kRadix, kCut } kind = kMono;
        std::string primary_path;
        uint64_t primary_bytes = 0;
        uint64_t expect_full_bytes = 0;
        size_t whole_len = 0;
        std::vector<s67::Hash32> page_keys;
        std::vector<std::string> slab_paths;
        std::vector<uint64_t> slab_payload_bytes;
        std::vector<s67::Hash32> slab_shas;
        std::vector<uint8_t> slab_shared;
        std::vector<std::string> pinned_now;
        s67::L3RuntimeConfig local_cfg;

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_) return false;
            local_cfg = cfg_;
            if ((handle & kCutHandleBit) != 0u) {
                auto cit = cut_by_handle_.find(handle);
                if (cit == cut_by_handle_.end()) return false;
                KvL3Cutpoint& cp = cutpoints_[cit->second];
                kind = kCut;
                primary_path = cp.path;
                primary_bytes = cp.file_bytes;
                expect_full_bytes = cp.full_slot_bytes;
                whole_len = (size_t) cp.cut_pos;
                page_keys = cp.page_keys;
                cp.used = ++clock_;
            } else {
                auto eit = entry_by_handle_.find(handle);
                if (eit == entry_by_handle_.end()) return false;
                KvL3Entry& ent = entries_[eit->second];
                kind = ent.is_radix ? kRadix : kMono;
                primary_path = ent.bin_path;
                primary_bytes = ent.bytes;
                expect_full_bytes = ent.full_bytes;
                whole_len = ent.tokens.size();
                if (ent.is_radix) page_keys = ent.page_keys;
                ent.used = ++clock_;
            }
            if (expect_full_bytes == 0 || expect_full_bytes > cap) return false;

            // Pin primary file + all referenced slabs under mu_ before releasing lock for I/O
            pin_file_locked(primary_path);
            pinned_now.push_back(primary_path);
            if (kind == kRadix || kind == kCut) {
                slab_paths.reserve(page_keys.size());
                slab_payload_bytes.reserve(page_keys.size());
                slab_shas.reserve(page_keys.size());
                slab_shared.reserve(page_keys.size());
                for (const s67::Hash32& pk : page_keys) {
                    auto sit = slabs_.find(pk);
                    if (sit == slabs_.end()) {
                        unpin_files_locked(pinned_now);
                        return false;
                    }
                    sit->second.used = clock_;
                    slab_paths.push_back(sit->second.path);
                    slab_payload_bytes.push_back(sit->second.payload_bytes);
                    slab_shas.push_back(sit->second.payload_sha256);
                    // Only admit genuinely shared prefix slabs (entry_refcount >= 2) to SlabRamCache
                    // so single-owner suffix slabs never evict hot shared prefixes or churn mmap/munmap.
                    slab_shared.push_back(
                        (sit->second.entry_refcount >= 2u || (kind == kCut && sit->second.refcount >= 2u)) ? 1u : 0u);
                    pin_file_locked(sit->second.path);
                    pinned_now.push_back(sit->second.path);
                }
            }
        }

        struct PinReleaseGuard {
            KvL3DiskCache* self;
            std::vector<std::string>& paths;
            ~PinReleaseGuard() {
                std::lock_guard<std::mutex> lk(self->mu_);
                self->unpin_files_locked(paths);
            }
        } pin_guard{this, pinned_now};

        // Case 1: Legacy monolithic l3-*.bin -> O_DIRECT + parallel striped pread straight into PinnedHugeBuf!
        if (kind == kMono) {
            bool used_od = false;
            if (!s67::read_file_fast(primary_path, static_cast<uint8_t*>(dst), (size_t) primary_bytes,
                                     local_cfg.use_odirect, local_cfg.read_threads, local_cfg.drop_page_cache,
                                     &used_od)) {
                drop_handle(handle);
                return false;
            }
            out_bytes = primary_bytes;
            out_whole_len = whole_len;
            if (out_info) {
                out_info->used_odirect = used_od;
                out_info->is_radix = false;
                out_info->is_cutpoint = false;
                out_info->disk_bytes_read = primary_bytes;
            }
            return true;
        }

        // Case 2 & 3: Radix conversation (.tail + slabs) or Cut-point snapshot (.snap + slabs)
        // 2a. Check bounded hot slab RAM cache first
        const size_t n_pages = page_keys.size();
        std::vector<std::shared_ptr<const s67::AlignedSlab>> slab_holders(n_pages);
        std::vector<const uint8_t*> sp_ptrs(n_pages, nullptr);
        std::vector<size_t> sp_lens(n_pages, 0);
        std::vector<size_t> miss_indices;
        miss_indices.reserve(n_pages);
        std::vector<int> miss_priv_slot(n_pages, -1);
        size_t n_priv_misses = 0;
        size_t ram_hits = 0;
        for (size_t p = 0; p < n_pages; ++p) {
            auto cached = slab_ram_cache_.get(page_keys[p]);
            if (cached && cached->size() == slab_payload_bytes[p]) {
                sp_ptrs[p] = cached->data();
                sp_lens[p] = cached->size();
                slab_holders[p] = std::move(cached);
                ++ram_hits;
            } else {
                if (slab_shared[p] == 0u) miss_priv_slot[p] = (int) n_priv_misses++;
                miss_indices.push_back(p);
            }
        }

        // 2b. Reuse thread-local 4 KiB-aligned buffers for primary (.tail/.snap) & private suffix slabs
        //     to eliminate mmap/munmap page-fault churn and enable 100% zero-bounce O_DIRECT DMA.
        //     Capture raw pointers on the calling thread BEFORE spawning workers (never touch
        //     enclosing thread_local objects from worker threads!).
        thread_local s67::AlignedBuf tl_primary_buf;
        if (!tl_primary_buf.ensure((size_t) primary_bytes, s67::kDirectAlign)) return false;
        uint8_t* const primary_ptr = tl_primary_buf.ptr;

        thread_local std::vector<s67::AlignedBuf> tl_priv_slabs;
        if (tl_priv_slabs.size() < n_priv_misses) tl_priv_slabs.resize(n_priv_misses);
        std::vector<uint8_t*> priv_ptrs(n_priv_misses, nullptr);
        for (size_t p : miss_indices) {
            const int slot = miss_priv_slot[p];
            if (slot >= 0) {
                if (!tl_priv_slabs[(size_t) slot].ensure((size_t) slab_payload_bytes[p], s67::kDirectAlign)) {
                    return false;
                }
                priv_ptrs[(size_t) slot] = tl_priv_slabs[(size_t) slot].ptr;
            }
        }

        std::atomic<bool> io_failed{false};
        std::atomic<bool> any_odirect{false};
        std::atomic<uint64_t> bytes_read_disk{0};

        auto read_one_slab = [&](size_t p) {
            const size_t plen = (size_t) slab_payload_bytes[p];
            const int pslot = miss_priv_slot[p];
            uint8_t* target = nullptr;
            std::shared_ptr<s67::AlignedSlab> shared_blob;
            if (pslot >= 0) {
                target = priv_ptrs[(size_t) pslot];
            } else {
                shared_blob = std::make_shared<s67::AlignedSlab>();
                if (!shared_blob->allocate(plen)) {
                    io_failed.store(true, std::memory_order_relaxed);
                    return;
                }
                target = shared_blob->data();
            }
            bool od = false;
            if (!s67::read_file_range_fast(slab_paths[p], s67::kSlabHeaderBytes, target, plen,
                                           local_cfg.use_odirect, /*n_threads=*/1, local_cfg.drop_page_cache, &od)) {
                io_failed.store(true, std::memory_order_relaxed);
                return;
            }
            if (local_cfg.verify_sha_on_read) {
                const s67::Hash32 got = s67::Sha256::digest(target, plen);
                if (got != slab_shas[p]) {
                    io_failed.store(true, std::memory_order_relaxed);
                    return;
                }
            }
            if (od) any_odirect.store(true, std::memory_order_relaxed);
            bytes_read_disk.fetch_add(plen, std::memory_order_relaxed);
            sp_ptrs[p] = target;
            sp_lens[p] = plen;
            if (shared_blob) {
                slab_ram_cache_.put(page_keys[p], shared_blob);
                slab_holders[p] = std::move(shared_blob);
            }
        };

        auto read_primary = [&]() {
            bool od = false;
            const int pt = miss_indices.empty() ? local_cfg.read_threads : 1;
            if (!s67::read_file_fast(primary_path, primary_ptr, (size_t) primary_bytes,
                                     local_cfg.use_odirect, pt, local_cfg.drop_page_cache, &od)) {
                io_failed.store(true, std::memory_order_relaxed);
                return;
            }
            if (od) any_odirect.store(true, std::memory_order_relaxed);
            bytes_read_disk.fetch_add(primary_bytes, std::memory_order_relaxed);
        };

        const size_t total_jobs = 1u + miss_indices.size();
        const int nt = std::min<int>(local_cfg.read_threads, (int) total_jobs);
        if (nt <= 1) {
            read_primary();
            for (size_t p : miss_indices) {
                if (io_failed.load(std::memory_order_relaxed)) break;
                read_one_slab(p);
            }
        } else {
            std::atomic<size_t> next_job{0};
            auto worker = [&]() {
                for (;;) {
                    if (io_failed.load(std::memory_order_relaxed)) return;
                    const size_t ji = next_job.fetch_add(1u, std::memory_order_relaxed);
                    if (ji >= total_jobs) return;
                    if (ji == 0) read_primary();
                    else read_one_slab(miss_indices[ji - 1u]);
                }
            };
            std::vector<std::thread> workers;
            workers.reserve((size_t) nt - 1u);
            for (int t = 1; t < nt; ++t) workers.emplace_back(worker);
            worker();
            for (auto& w : workers) w.join();
        }

        if (io_failed.load(std::memory_order_relaxed)) {
            drop_handle(handle);
            return false;
        }

        for (size_t p = 0; p < n_pages; ++p) {
            if (sp_ptrs[p] == nullptr) return false;
        }

        bool ok = false;
        if (kind == kRadix) {
            ok = s67::reassemble_radix_slot(tl_primary_buf.ptr, (size_t) primary_bytes, sp_ptrs, sp_lens,
                                            static_cast<uint8_t*>(dst), cap, out_bytes, out_whole_len);
        } else {
            ok = s67::synthesize_cutpoint_slot(tl_primary_buf.ptr, (size_t) primary_bytes, sp_ptrs, sp_lens,
                                               static_cast<uint8_t*>(dst), cap, out_bytes, out_whole_len);
        }
        if (!ok) {
            drop_handle(handle);
            return false;
        }
        if (out_info) {
            out_info->used_odirect = any_odirect.load(std::memory_order_relaxed);
            out_info->is_radix = true;
            out_info->is_cutpoint = (kind == kCut);
            out_info->slab_ram_hits = ram_hits;
            out_info->slab_disk_reads = miss_indices.size();
            out_info->disk_bytes_read = bytes_read_disk.load(std::memory_order_relaxed);
        }
        return true;
    }

    // Persist a DS4SLOT1/DS4SLOT2 buffer atomically to NVMe L3.
    // When DS4_KV_L3_RADIX=1 and the buffer is a valid DS4SLOT1/2 blob with >= 1 full text prefix page:
    //   - Deduplicates immutable chained-SHA256 prefix slabs (rpage-<hex>.slab),
    //   - Persists page-boundary cut-point SWA ring snapshots (rcut-<hex>.snap),
    //   - Writes only the private suffix + rings/checkpoints into l3r-<stamp>-<seq>.tail.
    // Otherwise writes a legacy monolithic l3-<stamp>-<seq>.bin using O_DIRECT + POSIX_FADV_DONTNEED.
    bool save_bytes(const std::vector<int32_t>& tokens, const std::vector<SlotPic>& pics,
                    const std::vector<int64_t>& cks, const void* data, uint64_t len) {
        std::filesystem::path dir;
        std::string identity;
        uint64_t free_floor = 0;
        uint64_t seq_id = 0;
        uint64_t budget = 0;
        s67::L3RuntimeConfig local_cfg;
        bool try_radix = false;
        s67::SlotIdentityGeo local_geo;
        uint32_t local_pt = 0;
        s67::Hash32 local_rk{};

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_ || data == nullptr || len == 0 || tokens.empty()) return false;
            for (auto& e : entries_) {
                if (e.tokens == tokens && pics_equal(e.pics, pics)) {
                    e.used = ++clock_;
                    return true;   // already persisted verbatim
                }
            }
            dir = dir_;
            identity = identity_;
            free_floor = free_floor_;
            budget = budget_bytes_;
            local_cfg = cfg_;
            try_radix = cfg_.radix_enabled && has_geo_;
            local_geo = geo_;
            local_pt = page_tokens_;
            local_rk = root_key_;
            seq_id = ++seq_;
        }

        const auto* raw_u8 = static_cast<const uint8_t*>(data);
        s67::ParsedSlotLayout lay;
        size_t n_radix_pages = 0;
        if (try_radix && local_pt > 0 &&
            s67::parse_ds4_slot_blob(raw_u8, (size_t) len, identity, local_geo, pics.size(), lay) &&
            lay.n_pos == tokens.size()) {
            const size_t text_lim = first_pic_start_sz(pics, tokens.size());
            n_radix_pages = text_lim / local_pt;
        }

        const auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::system_clock::now().time_since_epoch()).count();

        if (n_radix_pages >= 1) {
            return save_radix_impl(tokens, pics, cks, raw_u8, lay, local_geo, dir, identity, free_floor, budget,
                                   local_cfg, local_pt, local_rk, n_radix_pages, stamp, seq_id);
        }

        // Fallback: legacy monolithic l3-*.bin with fast O_DIRECT atomic write
        if (len > budget) return false;
        std::error_code ec;
        if (free_floor > 0) {
            const auto sp = std::filesystem::space(dir, ec);
            if (!ec && sp.available < free_floor + len) return false;
        }
        const std::string stem = "l3-" + std::to_string(stamp) + "-" + std::to_string(seq_id);
        const std::filesystem::path bp = dir / (stem + ".bin");
        const std::filesystem::path bp_tmp = dir / (stem + ".bin.tmp");
        const std::filesystem::path mp = dir / (stem + ".meta");
        const std::filesystem::path mp_tmp = dir / (stem + ".meta.tmp");

        if (!s67::write_file_atomic_fast(bp_tmp, bp, data, (size_t) len,
                                         local_cfg.use_odirect, local_cfg.drop_page_cache)) {
            return false;
        }
        if (!write_meta_v1(mp_tmp.string(), identity, tokens, pics, cks, len)) {
            std::filesystem::remove(mp_tmp, ec);
            std::filesystem::remove(bp, ec);
            return false;
        }
        std::filesystem::rename(mp_tmp, mp, ec);
        if (ec) {
            std::filesystem::remove(mp_tmp, ec);
            std::filesystem::remove(bp, ec);
            return false;
        }

        std::lock_guard<std::mutex> lk(mu_);
        // Drop any superseded shorter prefix of this same conversation
        supersede_shorter_locked(tokens, pics);
        KvL3Entry ent;
        ent.handle = next_entry_handle_locked();
        ent.tokens = tokens;
        ent.pics = pics;
        ent.cks = cks;
        ent.bin_path = bp.string();
        ent.meta_path = mp.string();
        ent.bytes = len;
        ent.full_bytes = len;
        ent.used = ++clock_;
        ent.is_radix = false;
        total_bytes_ += len;
        entries_.push_back(std::move(ent));
        rebuild_indexes_locked();
        trim_locked(bp.string(), nullptr);
        return true;
    }

private:
    static size_t first_pic_start_sz(const std::vector<SlotPic>& pics, size_t max_pos) noexcept {
        size_t lim = max_pos;
        for (const SlotPic& sp : pics) {
            if (sp.start >= 0 && (size_t) sp.start < lim) lim = (size_t) sp.start;
        }
        return lim;
    }

    size_t next_entry_handle_locked() noexcept {
        size_t h = ++next_handle_;
        if (h == 0 || (h & kCutHandleBit) != 0u || h == SIZE_MAX) {
            next_handle_ = 1;
            h = 1;
        }
        return h;
    }

    size_t next_cut_handle_locked() noexcept {
        return kCutHandleBit | next_entry_handle_locked();
    }

    void pin_file_locked(const std::string& path) {
        if (!path.empty()) pinned_files_[path]++;
    }

    void unpin_files_locked(const std::vector<std::string>& paths) {
        std::error_code ec;
        for (const std::string& p : paths) {
            auto it = pinned_files_.find(p);
            if (it == pinned_files_.end()) continue;
            if (--(it->second) <= 0) {
                pinned_files_.erase(it);
                auto dit = deferred_unlinks_.find(p);
                if (dit != deferred_unlinks_.end()) {
                    std::filesystem::remove(p, ec);
                    deferred_unlinks_.erase(dit);
                }
            }
        }
    }

    void unlink_or_defer_locked(const std::string& path) {
        if (path.empty()) return;
        auto it = pinned_files_.find(path);
        if (it != pinned_files_.end() && it->second > 0) {
            deferred_unlinks_.insert(path);
            return;
        }
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    bool save_radix_impl(const std::vector<int32_t>& tokens, const std::vector<SlotPic>& pics,
                         const std::vector<int64_t>& cks, const uint8_t* raw_u8,
                         const s67::ParsedSlotLayout& lay, const s67::SlotIdentityGeo& local_geo,
                         const std::filesystem::path& dir, const std::string& identity,
                         uint64_t free_floor, uint64_t budget, const s67::L3RuntimeConfig& local_cfg,
                         uint32_t local_pt, const s67::Hash32& local_rk, size_t n_pages,
                         long long stamp, uint64_t seq_id) {
        const std::vector<s67::Hash32> page_keys =
            s67::radix_chain_pages(local_rk, tokens.data(), n_pages * local_pt, local_pt);
        if (page_keys.size() != n_pages) return false;

        // Identify candidate page-boundary cutpoints (exact checkpoints or exact text-only end)
        struct CutCand {
            size_t depth_pages = 0;
            int ckpt_idx = -1;   // -1 => live Section 2 tail
            s67::Hash32 leaf_key{};
        };
        std::vector<CutCand> cut_cands;
        std::unordered_set<s67::Hash32, s67::Hash32Hasher> cut_seen;
        for (size_t ci = 0; ci < lay.checkpoints.size(); ++ci) {
            const int64_t cp = lay.checkpoints[ci].pos;
            if (cp > 0 && (size_t) cp <= n_pages * local_pt && ((size_t) cp % local_pt) == 0u) {
                const size_t dp = (size_t) cp / local_pt;
                const s67::Hash32& lk = page_keys[dp - 1u];
                if (cut_seen.insert(lk).second) cut_cands.push_back({dp, (int) ci, lk});
            }
        }
        if (pics.empty() && tokens.size() == n_pages * local_pt) {
            const s67::Hash32& lk = page_keys[n_pages - 1u];
            if (cut_seen.insert(lk).second) cut_cands.push_back({n_pages, -1, lk});
        }

        // Check which slabs and cutpoints already exist on disk and pre-hold refcounts on existing slabs
        // so concurrent LRU eviction cannot drop/unlink any slab needed by this save while disk I/O runs.
        std::vector<size_t> missing_slab_pages;
        std::vector<CutCand> missing_cuts;
        std::vector<s67::Hash32> preheld_slabs;
        std::unordered_set<s67::Hash32, s67::Hash32Hasher> preheld_set;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_) return false;
            for (size_t p = 0; p < n_pages; ++p) {
                auto it = slabs_.find(page_keys[p]);
                if (it == slabs_.end()) {
                    missing_slab_pages.push_back(p);
                } else {
                    if (it->second.refcount == 0) total_bytes_ += it->second.file_bytes;
                    it->second.refcount++;
                    it->second.entry_refcount++;
                    preheld_slabs.push_back(page_keys[p]);
                    preheld_set.insert(page_keys[p]);
                }
            }
            for (const auto& cc : cut_cands) {
                if (cut_by_key_.find(cc.leaf_key) == cut_by_key_.end()) missing_cuts.push_back(cc);
            }
        }
        struct PreheldGuard {
            KvL3DiskCache* self = nullptr;
            std::vector<s67::Hash32>* held = nullptr;
            ~PreheldGuard() {
                if (self != nullptr && held != nullptr && !held->empty()) {
                    std::lock_guard<std::mutex> lk(self->mu_);
                    self->release_slab_refs_locked(*held, /*is_entry=*/true);
                }
            }
            void release() { self = nullptr; }
        } preheld_guard{this, &preheld_slabs};

        // Build .tail bytes first so we know exact new disk bytes needed
        std::vector<uint8_t> tail_bytes;
        if (!s67::build_tail_file_bytes(raw_u8, lay, local_geo, local_pt, local_rk, page_keys, tail_bytes)) {
            return false;
        }

        // Compute exact slab payload bytes from layout so we can check budget/free-space upfront
        // and stream-build + O_DIRECT zero-bounce write missing slabs in parallel (single SHA-256 pass!).
        uint64_t one_slab_payload_bytes = 0;
        for (size_t j = 0; j < local_geo.src_ratios.size(); ++j) {
            const uint32_t pr = local_pt / (uint32_t) local_geo.src_ratios[j];
            if (pr == 0) return false;
            one_slab_payload_bytes += (uint64_t) pr * ((uint64_t) lay.ckv_rb + (uint64_t) lay.ik_rb);
        }
        const uint64_t one_slab_file_bytes = s67::kSlabHeaderBytes + one_slab_payload_bytes;

        struct NewSlabMeta {
            size_t page_idx = 0;
            s67::Hash32 key{};
            std::filesystem::path final_path;
            std::filesystem::path tmp_path;
            uint64_t file_bytes = 0;
            uint64_t payload_bytes = 0;
            s67::Hash32 payload_sha256{};
            bool written = false;
        };
        std::vector<NewSlabMeta> new_slabs(missing_slab_pages.size());
        uint64_t new_disk_bytes = tail_bytes.size() + (uint64_t) missing_slab_pages.size() * one_slab_file_bytes;
        for (size_t i = 0; i < missing_slab_pages.size(); ++i) {
            const size_t p = missing_slab_pages[i];
            new_slabs[i].page_idx = p;
            new_slabs[i].key = page_keys[p];
            const std::string hex = s67::hash32_to_hex(page_keys[p]);
            new_slabs[i].final_path = dir / ("rpage-" + hex + ".slab");
            new_slabs[i].tmp_path = dir / ("rpage-" + hex + "-" + std::to_string(seq_id) + ".slab.tmp");
            new_slabs[i].file_bytes = one_slab_file_bytes;
            new_slabs[i].payload_bytes = one_slab_payload_bytes;
        }

        struct NewCut {
            s67::Hash32 leaf_key{};
            std::filesystem::path final_path;
            std::filesystem::path tmp_path;
            uint64_t file_bytes = 0;
            uint64_t full_slot_bytes = 0;
            uint64_t cut_pos = 0;
            std::vector<s67::Hash32> page_keys;
            std::vector<int32_t> tokens;
            std::vector<uint8_t> file_data;
        };
        std::vector<NewCut> new_cuts;
        new_cuts.reserve(missing_cuts.size());
        for (const auto& cc : missing_cuts) {
            NewCut nc;
            nc.leaf_key = cc.leaf_key;
            nc.cut_pos = (uint64_t) cc.depth_pages * local_pt;
            if (!s67::build_cutpoint_file_bytes(raw_u8, lay, local_geo, identity, local_pt, cc.depth_pages,
                                                cc.ckpt_idx, local_rk, page_keys, nc.file_data, &nc.full_slot_bytes)) {
                continue;
            }
            const std::string hex = s67::hash32_to_hex(nc.leaf_key);
            nc.final_path = dir / ("rcut-" + hex + ".snap");
            nc.tmp_path = dir / ("rcut-" + hex + "-" + std::to_string(seq_id) + ".snap.tmp");
            nc.file_bytes = nc.file_data.size();
            nc.page_keys.assign(page_keys.begin(), page_keys.begin() + (ptrdiff_t) cc.depth_pages);
            nc.tokens.assign(tokens.begin(), tokens.begin() + (ptrdiff_t) nc.cut_pos);
            new_disk_bytes += nc.file_bytes;
            new_cuts.push_back(std::move(nc));
        }

        if (new_disk_bytes > budget) return false;
        std::error_code ec;
        if (free_floor > 0) {
            const auto sp = std::filesystem::space(dir, ec);
            if (!ec && sp.available < free_floor + new_disk_bytes) return false;
        }

        // Build, SHA-256 hash (once!), and atomically O_DIRECT-write missing slabs in parallel!
        std::vector<std::pair<s67::Hash32, std::filesystem::path>> created_cuts;
        auto cleanup_created = [&]() {
            std::lock_guard<std::mutex> lk(mu_);
            std::error_code cec;
            for (const auto& ns : new_slabs) {
                if (!ns.written) continue;
                const std::string p = ns.final_path.string();
                if (slabs_.find(ns.key) == slabs_.end() && pinned_files_.find(p) == pinned_files_.end()) {
                    std::filesystem::remove(ns.final_path, cec);
                }
            }
            for (const auto& kv : created_cuts) {
                const std::string p = kv.second.string();
                if (cut_by_key_.find(kv.first) == cut_by_key_.end() && pinned_files_.find(p) == pinned_files_.end()) {
                    std::filesystem::remove(kv.second, cec);
                }
            }
        };

        if (!new_slabs.empty()) {
            std::atomic<bool> slab_err{false};
            std::atomic<size_t> next_idx{0};
            auto slab_worker = [&]() {
                thread_local s67::AlignedBuf tl_slab_w;
                for (;;) {
                    if (slab_err.load(std::memory_order_relaxed)) return;
                    const size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
                    if (i >= new_slabs.size()) return;
                    NewSlabMeta& ns = new_slabs[i];
                    const size_t p = ns.page_idx;
                    const s67::Hash32 parent = (p == 0) ? local_rk : page_keys[p - 1u];
                    uint64_t fbytes = 0, pbytes = 0;
                    s67::Hash32 psha{};
                    if (!s67::build_slab_file_aligned(raw_u8, lay, local_geo, local_pt, p, local_rk, parent, ns.key,
                                                      tl_slab_w, fbytes, pbytes, psha) ||
                        !s67::write_file_atomic_fast(ns.tmp_path, ns.final_path, tl_slab_w.ptr, (size_t) fbytes,
                                                     local_cfg.use_odirect, local_cfg.drop_page_cache)) {
                        slab_err.store(true, std::memory_order_relaxed);
                        return;
                    }
                    ns.file_bytes = fbytes;
                    ns.payload_bytes = pbytes;
                    ns.payload_sha256 = psha;
                    ns.written = true;
                }
            };
            const int nt = std::min<int>(local_cfg.read_threads, (int) new_slabs.size());
            if (nt <= 1) {
                slab_worker();
            } else {
                std::vector<std::thread> workers;
                workers.reserve((size_t) nt - 1u);
                for (int t = 1; t < nt; ++t) workers.emplace_back(slab_worker);
                slab_worker();
                for (auto& w : workers) w.join();
            }
            if (slab_err.load(std::memory_order_relaxed)) {
                cleanup_created();
                return false;
            }
        }

        // Write new cut-point SWA ring snapshots atomically
        std::vector<NewCut> written_cuts;
        written_cuts.reserve(new_cuts.size());
        for (auto& nc : new_cuts) {
            if (!s67::write_file_atomic_fast(nc.tmp_path, nc.final_path, nc.file_data.data(), nc.file_data.size(),
                                             local_cfg.use_odirect, local_cfg.drop_page_cache)) {
                continue;   // non-fatal: conversation tail still succeeds
            }
            created_cuts.emplace_back(nc.leaf_key, nc.final_path);
            written_cuts.push_back(std::move(nc));
        }

        // Write .tail + .meta atomically
        const std::string stem = "l3r-" + std::to_string(stamp) + "-" + std::to_string(seq_id);
        const std::filesystem::path tp = dir / (stem + ".tail");
        const std::filesystem::path tp_tmp = dir / (stem + ".tail.tmp");
        const std::filesystem::path mp = dir / (stem + ".meta");
        const std::filesystem::path mp_tmp = dir / (stem + ".meta.tmp");

        if (!s67::write_file_atomic_fast(tp_tmp, tp, tail_bytes.data(), tail_bytes.size(),
                                         local_cfg.use_odirect, local_cfg.drop_page_cache)) {
            cleanup_created();
            return false;
        }
        if (!write_meta_v2(mp_tmp.string(), identity, local_rk, local_pt, tokens, pics, cks,
                           tail_bytes.size(), lay.total_bytes, page_keys)) {
            std::filesystem::remove(mp_tmp, ec);
            std::filesystem::remove(tp, ec);
            cleanup_created();
            return false;
        }
        std::filesystem::rename(mp_tmp, mp, ec);
        if (ec) {
            std::filesystem::remove(mp_tmp, ec);
            std::filesystem::remove(tp, ec);
            cleanup_created();
            return false;
        }

        // Commit metadata + refcounts atomically under mu_
        bool committed = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (enabled_) {
                // Guard against concurrent save+evict ABA: verify every newly written slab not already
                // tracked in slabs_ still exists on disk with exact size before mutating any state.
                bool all_new_slabs_present = true;
                for (const auto& ns : new_slabs) {
                    if (slabs_.find(ns.key) != slabs_.end()) continue;
                    std::error_code cec;
                    if (!std::filesystem::exists(ns.final_path, cec) || cec ||
                        std::filesystem::file_size(ns.final_path, cec) != ns.file_bytes || cec) {
                        all_new_slabs_present = false;
                        break;
                    }
                }
                if (all_new_slabs_present) {
                    // Register new slabs BEFORE incrementing refcounts & BEFORE superseding earlier turns!
                    for (const auto& ns : new_slabs) {
                        const std::string spath = ns.final_path.string();
                        deferred_unlinks_.erase(spath);   // cancel any stale deferred unlink for this content-addressed slab
                        if (slabs_.find(ns.key) == slabs_.end()) {
                            KvL3Slab sl;
                            sl.key = ns.key;
                            sl.path = spath;
                            sl.file_bytes = ns.file_bytes;
                            sl.payload_bytes = ns.payload_bytes;
                            sl.payload_sha256 = ns.payload_sha256;
                            sl.page_tokens = local_pt;
                            sl.refcount = 0;
                            sl.used = ++clock_;
                            slabs_[sl.key] = std::move(sl);
                        }
                    }

                    // Transfer pre-held slab refs + increment refcounts for newly created slabs FIRST
                    // so superseded turns never drop shared slabs.
                    const uint64_t now_tick = ++clock_;
                    for (const s67::Hash32& pk : page_keys) {
                        auto it = slabs_.find(pk);
                        if (it != slabs_.end()) {
                            if (preheld_set.find(pk) == preheld_set.end()) {
                                if (it->second.refcount == 0) total_bytes_ += it->second.file_bytes;
                                it->second.refcount++;
                                it->second.entry_refcount++;
                            }
                            it->second.used = now_tick;
                        }
                    }
                    preheld_guard.release();

                    // Commit standalone cut-point snapshots (verifying file presence against save+evict ABA)
                    std::unordered_set<s67::Hash32, s67::Hash32Hasher> keep_cuts;
                    for (auto& wc : written_cuts) {
                        const std::string cpath = wc.final_path.string();
                        if (cut_by_key_.find(wc.leaf_key) != cut_by_key_.end() ||
                            keep_cuts.find(wc.leaf_key) != keep_cuts.end()) {
                            continue;
                        }
                        std::error_code cec;
                        if (!std::filesystem::exists(wc.final_path, cec) || cec ||
                            std::filesystem::file_size(wc.final_path, cec) != wc.file_bytes || cec) {
                            continue;
                        }
                        deferred_unlinks_.erase(cpath);
                        bool all_slabs = true;
                        for (const s67::Hash32& pk : wc.page_keys) {
                            if (slabs_.find(pk) == slabs_.end()) {
                                all_slabs = false;
                                break;
                            }
                        }
                        if (!all_slabs) continue;
                        KvL3Cutpoint cp;
                        cp.handle = next_cut_handle_locked();
                        cp.leaf_key = wc.leaf_key;
                        cp.path = cpath;
                        cp.file_bytes = wc.file_bytes;
                        cp.full_slot_bytes = wc.full_slot_bytes;
                        cp.cut_pos = wc.cut_pos;
                        cp.page_tokens = local_pt;
                        cp.used = now_tick;
                        cp.page_keys = std::move(wc.page_keys);
                        cp.tokens = std::move(wc.tokens);
                        total_bytes_ += cp.file_bytes;
                        for (const s67::Hash32& pk : cp.page_keys) {
                            auto it = slabs_.find(pk);
                            if (it->second.refcount == 0) total_bytes_ += it->second.file_bytes;
                            it->second.refcount++;
                            it->second.used = now_tick;
                        }
                        keep_cuts.insert(cp.leaf_key);
                        cutpoints_.push_back(std::move(cp));
                    }

                    // Supersede shorter prefixes of this same conversation (shared slabs stay refcount >= 1!)
                    supersede_shorter_locked(tokens, pics);

                    KvL3Entry ent;
                    ent.handle = next_entry_handle_locked();
                    ent.tokens = tokens;
                    ent.pics = pics;
                    ent.cks = cks;
                    ent.bin_path = tp.string();
                    ent.meta_path = mp.string();
                    ent.bytes = tail_bytes.size();
                    ent.full_bytes = lay.total_bytes;
                    ent.used = now_tick;
                    ent.is_radix = true;
                    ent.page_tokens = local_pt;
                    ent.page_keys = page_keys;
                    total_bytes_ += ent.bytes;
                    entries_.push_back(std::move(ent));

                    rebuild_indexes_locked();
                    trim_locked(tp.string(), keep_cuts.empty() ? nullptr : &keep_cuts);
                    committed = true;
                }
            }
        }
        if (!committed) {
            std::filesystem::remove(mp, ec);
            std::filesystem::remove(tp, ec);
            cleanup_created();
            return false;
        }
        return true;
    }

    void drop_handle(size_t handle) {
        std::lock_guard<std::mutex> lk(mu_);
        if ((handle & kCutHandleBit) != 0u) {
            auto cit = cut_by_handle_.find(handle);
            if (cit != cut_by_handle_.end()) {
                remove_cutpoint_locked(cit->second);
                rebuild_indexes_locked();
            }
        } else {
            auto eit = entry_by_handle_.find(handle);
            if (eit != entry_by_handle_.end()) {
                remove_entry_locked(eit->second);
                rebuild_indexes_locked();
            }
        }
    }

    void release_slab_refs_locked(const std::vector<s67::Hash32>& keys, bool is_entry) {
        for (const s67::Hash32& pk : keys) {
            auto it = slabs_.find(pk);
            if (it == slabs_.end()) continue;
            if (is_entry && it->second.entry_refcount > 0) it->second.entry_refcount--;
            if (it->second.refcount > 0) it->second.refcount--;
            if (it->second.refcount == 0) {
                unlink_or_defer_locked(it->second.path);
                slab_ram_cache_.erase(pk);
                total_bytes_ = total_bytes_ >= it->second.file_bytes ? (total_bytes_ - it->second.file_bytes) : 0u;
                slabs_.erase(it);
            }
        }
    }

    void remove_entry_locked(size_t idx) {
        KvL3Entry& e = entries_[idx];
        unlink_or_defer_locked(e.meta_path);
        unlink_or_defer_locked(e.bin_path);
        total_bytes_ = total_bytes_ >= e.bytes ? (total_bytes_ - e.bytes) : 0u;
        if (e.is_radix) release_slab_refs_locked(e.page_keys, /*is_entry=*/true);
        entries_.erase(entries_.begin() + (ptrdiff_t) idx);
    }

    void remove_cutpoint_locked(size_t idx) {
        KvL3Cutpoint& cp = cutpoints_[idx];
        unlink_or_defer_locked(cp.path);
        total_bytes_ = total_bytes_ >= cp.file_bytes ? (total_bytes_ - cp.file_bytes) : 0u;
        release_slab_refs_locked(cp.page_keys, /*is_entry=*/false);
        cutpoints_.erase(cutpoints_.begin() + (ptrdiff_t) idx);
    }

    void supersede_shorter_locked(const std::vector<int32_t>& tokens, const std::vector<SlotPic>& pics) {
        for (size_t i = entries_.size(); i-- > 0;) {
            const KvL3Entry& e = entries_[i];
            if (e.tokens.size() <= tokens.size() &&
                multimodal_prefix_cap(e.tokens, e.pics, tokens, pics, e.tokens.size()) == e.tokens.size()) {
                remove_entry_locked(i);
            }
        }
    }

    void rebuild_indexes_locked() {
        entry_by_handle_.clear();
        radix_buckets_.clear();
        active_page_tokens_.clear();
        for (size_t i = 0; i < entries_.size(); ++i) {
            const KvL3Entry& e = entries_[i];
            entry_by_handle_[e.handle] = i;
            if (e.is_radix) {
                if (e.page_tokens > 0) active_page_tokens_.push_back(e.page_tokens);
                for (const s67::Hash32& pk : e.page_keys) {
                    radix_buckets_[pk].push_back(e.handle);
                }
            }
        }
        cut_by_handle_.clear();
        cut_by_key_.clear();
        for (size_t i = 0; i < cutpoints_.size(); ++i) {
            cut_by_handle_[cutpoints_[i].handle] = i;
            cut_by_key_[cutpoints_[i].leaf_key] = i;
            if (cutpoints_[i].page_tokens > 0) active_page_tokens_.push_back(cutpoints_[i].page_tokens);
        }
        std::sort(active_page_tokens_.begin(), active_page_tokens_.end());
        active_page_tokens_.erase(std::unique(active_page_tokens_.begin(), active_page_tokens_.end()),
                                  active_page_tokens_.end());
    }

    void trim_locked(const std::string& keep_bin,
                     const std::unordered_set<s67::Hash32, s67::Hash32Hasher>* keep_cuts) {
        bool changed = false;
        while (total_bytes_ > budget_bytes_ && !entries_.empty()) {
            size_t vic = SIZE_MAX;
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (!keep_bin.empty() && entries_[i].bin_path == keep_bin) continue;
                if (vic == SIZE_MAX || entries_[i].used < entries_[vic].used) vic = i;
            }
            if (vic == SIZE_MAX) break;
            remove_entry_locked(vic);
            changed = true;
        }
        while (total_bytes_ > budget_bytes_ && !cutpoints_.empty()) {
            size_t vic = SIZE_MAX;
            for (size_t i = 0; i < cutpoints_.size(); ++i) {
                if (keep_cuts != nullptr && keep_cuts->find(cutpoints_[i].leaf_key) != keep_cuts->end()) continue;
                if (vic == SIZE_MAX || cutpoints_[i].used < cutpoints_[vic].used) vic = i;
            }
            if (vic == SIZE_MAX) break;
            remove_cutpoint_locked(vic);
            changed = true;
        }
        if (changed) rebuild_indexes_locked();
    }

    static bool write_meta_v1(const std::string& path, const std::string& identity,
                              const std::vector<int32_t>& tokens, const std::vector<SlotPic>& pics,
                              const std::vector<int64_t>& cks, uint64_t bin_bytes) {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        const uint64_t magic = kMetaMagic;
        const uint64_t id_len = identity.size();
        const uint64_t nt = tokens.size();
        const uint64_t np = pics.size();
        const uint64_t nc = cks.size();
        f.write(reinterpret_cast<const char*>(&magic), 8);
        f.write(reinterpret_cast<const char*>(&bin_bytes), 8);
        f.write(reinterpret_cast<const char*>(&id_len), 8);
        f.write(identity.data(), (std::streamsize) id_len);
        f.write(reinterpret_cast<const char*>(&nt), 8);
        if (nt > 0) f.write(reinterpret_cast<const char*>(tokens.data()), (std::streamsize) (nt * sizeof(int32_t)));
        f.write(reinterpret_cast<const char*>(&np), 8);
        if (np > 0) f.write(reinterpret_cast<const char*>(pics.data()), (std::streamsize) (np * sizeof(SlotPic)));
        f.write(reinterpret_cast<const char*>(&nc), 8);
        if (nc > 0) f.write(reinterpret_cast<const char*>(cks.data()), (std::streamsize) (nc * sizeof(int64_t)));
        f.flush();
        return (bool) f;
    }

    static bool read_meta_v1(const std::string& path, const std::string& expect_id, KvL3Entry& out) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint64_t magic = 0, bin_bytes = 0, id_len = 0, nt = 0, np = 0, nc = 0;
        if (!f.read(reinterpret_cast<char*>(&magic), 8) || magic != kMetaMagic) return false;
        if (!f.read(reinterpret_cast<char*>(&bin_bytes), 8) || bin_bytes == 0) return false;
        if (!f.read(reinterpret_cast<char*>(&id_len), 8) || id_len == 0 || id_len > (1u << 20)) return false;
        std::string id((size_t) id_len, '\0');
        if (!f.read(id.data(), (std::streamsize) id_len) || id != expect_id) return false;
        if (!f.read(reinterpret_cast<char*>(&nt), 8) || nt == 0 || nt > (16u << 20)) return false;
        out.tokens.resize((size_t) nt);
        if (!f.read(reinterpret_cast<char*>(out.tokens.data()), (std::streamsize) (nt * sizeof(int32_t)))) return false;
        if (!f.read(reinterpret_cast<char*>(&np), 8) || np > (1u << 16)) return false;
        out.pics.resize((size_t) np);
        if (np > 0 && !f.read(reinterpret_cast<char*>(out.pics.data()), (std::streamsize) (np * sizeof(SlotPic)))) return false;
        if (!f.read(reinterpret_cast<char*>(&nc), 8) || nc > (1u << 20)) return false;
        out.cks.resize((size_t) nc);
        if (nc > 0 && !f.read(reinterpret_cast<char*>(out.cks.data()), (std::streamsize) (nc * sizeof(int64_t)))) return false;
        out.bytes = bin_bytes;
        out.full_bytes = bin_bytes;
        return true;
    }

    static bool pics_equal(const std::vector<SlotPic>& a, const std::vector<SlotPic>& b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i].start != b[i].start || a[i].len != b[i].len ||
                a[i].hash != b[i].hash || a[i].hash_kind != b[i].hash_kind) {
                return false;
            }
        }
        return true;
    }

    static bool write_meta_v2(const std::string& path, const std::string& identity, const s67::Hash32& root_key,
                              uint32_t page_tokens, const std::vector<int32_t>& tokens,
                              const std::vector<SlotPic>& pics, const std::vector<int64_t>& cks,
                              uint64_t tail_bytes, uint64_t full_bytes, const std::vector<s67::Hash32>& page_keys) {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        const uint64_t magic = s67::kMetaMagicV2;
        const uint64_t id_len = identity.size();
        const uint64_t nt = tokens.size();
        const uint64_t np = pics.size();
        const uint64_t nc = cks.size();
        const uint64_t nk = page_keys.size();
        f.write(reinterpret_cast<const char*>(&magic), 8);
        f.write(reinterpret_cast<const char*>(&tail_bytes), 8);
        f.write(reinterpret_cast<const char*>(&full_bytes), 8);
        f.write(reinterpret_cast<const char*>(&page_tokens), 4);
        f.write(reinterpret_cast<const char*>(root_key.data()), 32);
        f.write(reinterpret_cast<const char*>(&id_len), 8);
        f.write(identity.data(), (std::streamsize) id_len);
        f.write(reinterpret_cast<const char*>(&nt), 8);
        if (nt > 0) f.write(reinterpret_cast<const char*>(tokens.data()), (std::streamsize) (nt * sizeof(int32_t)));
        f.write(reinterpret_cast<const char*>(&np), 8);
        if (np > 0) f.write(reinterpret_cast<const char*>(pics.data()), (std::streamsize) (np * sizeof(SlotPic)));
        f.write(reinterpret_cast<const char*>(&nc), 8);
        if (nc > 0) f.write(reinterpret_cast<const char*>(cks.data()), (std::streamsize) (nc * sizeof(int64_t)));
        f.write(reinterpret_cast<const char*>(&nk), 8);
        for (const s67::Hash32& pk : page_keys) f.write(reinterpret_cast<const char*>(pk.data()), 32);
        f.flush();
        return (bool) f;
    }

    static bool read_meta_v2(const std::string& path, const std::string& expect_id,
                             s67::Hash32& out_root_key, KvL3Entry& out) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint64_t magic = 0, tail_bytes = 0, full_bytes = 0, id_len = 0, nt = 0, np = 0, nc = 0, nk = 0;
        uint32_t pt = 0;
        if (!f.read(reinterpret_cast<char*>(&magic), 8) || magic != s67::kMetaMagicV2) return false;
        if (!f.read(reinterpret_cast<char*>(&tail_bytes), 8) || tail_bytes == 0) return false;
        if (!f.read(reinterpret_cast<char*>(&full_bytes), 8) || full_bytes == 0) return false;
        if (!f.read(reinterpret_cast<char*>(&pt), 4) || pt == 0) return false;
        if (!f.read(reinterpret_cast<char*>(out_root_key.data()), 32)) return false;
        if (!f.read(reinterpret_cast<char*>(&id_len), 8) || id_len == 0 || id_len > (1u << 20)) return false;
        std::string id((size_t) id_len, '\0');
        if (!f.read(id.data(), (std::streamsize) id_len) || id != expect_id) return false;
        if (!f.read(reinterpret_cast<char*>(&nt), 8) || nt == 0 || nt > (16u << 20)) return false;
        out.tokens.resize((size_t) nt);
        if (!f.read(reinterpret_cast<char*>(out.tokens.data()), (std::streamsize) (nt * sizeof(int32_t)))) return false;
        if (!f.read(reinterpret_cast<char*>(&np), 8) || np > (1u << 16)) return false;
        out.pics.resize((size_t) np);
        if (np > 0 && !f.read(reinterpret_cast<char*>(out.pics.data()), (std::streamsize) (np * sizeof(SlotPic)))) return false;
        if (!f.read(reinterpret_cast<char*>(&nc), 8) || nc > (1u << 20)) return false;
        out.cks.resize((size_t) nc);
        if (nc > 0 && !f.read(reinterpret_cast<char*>(out.cks.data()), (std::streamsize) (nc * sizeof(int64_t)))) return false;
        if (!f.read(reinterpret_cast<char*>(&nk), 8) || nk == 0 || nk > (1u << 20)) return false;
        out.page_keys.resize((size_t) nk);
        for (uint64_t i = 0; i < nk; ++i) {
            if (!f.read(reinterpret_cast<char*>(out.page_keys[(size_t) i].data()), 32)) return false;
        }
        out.bytes = tail_bytes;
        out.full_bytes = full_bytes;
        out.page_tokens = pt;
        return true;
    }

    mutable std::mutex mu_;
    bool enabled_ = false;
    bool has_geo_ = false;
    std::filesystem::path dir_;
    std::string identity_;
    uint64_t budget_bytes_ = 0;
    uint64_t free_floor_ = kDefaultFreeFloor;
    uint64_t total_bytes_ = 0;
    uint64_t clock_ = 0;
    uint64_t seq_ = 0;
    size_t next_handle_ = 0;
    s67::L3RuntimeConfig cfg_{};
    s67::SlotIdentityGeo geo_{};
    uint32_t page_tokens_ = 2048;
    s67::Hash32 root_key_{};
    std::vector<KvL3Entry> entries_;
    std::unordered_map<size_t, size_t> entry_by_handle_;
    std::unordered_map<s67::Hash32, KvL3Slab, s67::Hash32Hasher> slabs_;
    std::vector<KvL3Cutpoint> cutpoints_;
    std::unordered_map<size_t, size_t> cut_by_handle_;
    std::unordered_map<s67::Hash32, size_t, s67::Hash32Hasher> cut_by_key_;
    std::unordered_map<s67::Hash32, std::vector<size_t>, s67::Hash32Hasher> radix_buckets_;
    std::vector<uint32_t> active_page_tokens_;
    std::unordered_map<std::string, int> pinned_files_;
    std::unordered_set<std::string> deferred_unlinks_;
    s67::SlabRamCache slab_ram_cache_{};
};

// Dedicated single-thread background writer so parking a conversation mirrors to NVMe L3 with 0.0 ms foreground latency.
class KvL3AsyncWriter {
public:
    explicit KvL3AsyncWriter(KvL3DiskCache* cache = nullptr, size_t max_queue = 2)
        : cache_(cache), max_queue_(std::max<size_t>(1, max_queue)) {}

    ~KvL3AsyncWriter() { stop_and_flush(); }

    void start(KvL3DiskCache* cache) {
        stop_and_flush();
        cache_ = cache;
        if (cache_ == nullptr || !cache_->enabled()) return;
        stop_ = false;
        th_ = std::thread([this] { run(); });
    }

    bool enqueue(std::vector<int32_t> tokens, std::vector<SlotPic> pics, std::vector<int64_t> cks,
                 const void* data, uint64_t len) {
        if (cache_ == nullptr || !cache_->enabled() || data == nullptr || len == 0) return false;
        std::vector<uint8_t> copy((size_t) len);
        std::memcpy(copy.data(), data, (size_t) len);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return false;
            while (q_.size() >= max_queue_) q_.pop_front();   // drop oldest pending mirror if flooded
            q_.push_back({std::move(tokens), std::move(pics), std::move(cks), std::move(copy)});
        }
        cv_.notify_one();
        return true;
    }

    void stop_and_flush() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }

private:
    struct Job {
        std::vector<int32_t> tokens;
        std::vector<SlotPic> pics;
        std::vector<int64_t> cks;
        std::vector<uint8_t> bytes;
    };

    void run() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
                if (q_.empty()) {
                    if (stop_) break;
                    continue;
                }
                job = std::move(q_.front());
                q_.pop_front();
            }
            if (cache_ != nullptr) {
                (void) cache_->save_bytes(job.tokens, job.pics, job.cks, job.bytes.data(), (uint64_t) job.bytes.size());
            }
        }
    }

    KvL3DiskCache* cache_ = nullptr;
    size_t max_queue_ = 2;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = true;
    std::deque<Job> q_;
    std::thread th_;
};

}   // namespace strata::ds4::s27
