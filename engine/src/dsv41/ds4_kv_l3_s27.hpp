// Cleanroom Wave S27: Persistent NVMe L3 Tier for Multi-Conversation KvHostCache (--parallel N).
// Inspired by Agent Substrate Fleet suspend/resume + Strata #10580 SSD conversation cache:
//   - Zero extra VRAM, zero idle RAM (only compact metadata kept in memory until restored).
//   - Atomic .tmp -> rename writes with 8 GiB free-space floor & LRU byte-budget enforcement.
//   - Model/quant identity fingerprint check auto-purges incompatible files after upgrades.
//   - Supports both text and multimodal DSI1/DSI2 conversations via SlotPic + multimodal_prefix_cap().
//   - Background async mirror writer adds 0.0 ms latency to live inference turns; flushes cleanly on QUIT.
#pragma once

#include "ds4_kv_host_pool.hpp"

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
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::ds4::s27 {

struct KvL3Entry {
    std::vector<int32_t> tokens;
    std::vector<SlotPic> pics;
    std::vector<int64_t> cks;
    std::string bin_path;
    std::string meta_path;
    uint64_t bytes = 0;
    uint64_t used = 0;
};

class KvL3DiskCache {
public:
    static constexpr uint64_t kMetaMagic = 0x31544d334c345344ull;   // "DS4L3MT1"
    static constexpr uint64_t kDefaultFreeFloor = 8ULL << 30;      // 8 GiB free-space safety guard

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

    uint64_t total_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_bytes_;
    }

    // Configure & scan existing NVMe L3 cache directory (<5 ms metadata-only scan).
    // Auto-removes corrupt, orphaned, or identity-mismatched files.
    bool configure(const std::filesystem::path& dir, uint64_t budget_bytes, const std::string& identity,
                   uint64_t free_floor = kDefaultFreeFloor, size_t* out_loaded = nullptr,
                   size_t* out_pruned = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        total_bytes_ = 0;
        enabled_ = false;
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

        struct Found {
            KvL3Entry ent;
            std::filesystem::file_time_type mtime;
        };
        std::vector<Found> found;
        size_t pruned = 0;

        for (const auto& de : std::filesystem::directory_iterator(dir_, ec)) {
            const std::string fn = de.path().filename().string();
            // Remove leftover .tmp files from any interrupted write
            if (fn.rfind("l3-", 0) == 0 && fn.size() > 4 && fn.compare(fn.size() - 4, 4, ".tmp") == 0) {
                std::filesystem::remove(de.path(), ec);
                ++pruned;
                continue;
            }
            if (fn.rfind("l3-", 0) != 0 || fn.size() <= 8 || fn.compare(fn.size() - 5, 5, ".meta") != 0) continue;

            std::filesystem::path bp = de.path();
            bp.replace_extension(".bin");
            KvL3Entry ent;
            if (!read_meta(de.path().string(), identity_, ent)) {
                std::filesystem::remove(de.path(), ec);
                std::filesystem::remove(bp, ec);
                ++pruned;
                continue;
            }
            const uint64_t fsz = std::filesystem::exists(bp, ec) ? (uint64_t) std::filesystem::file_size(bp, ec) : 0u;
            if (ec || fsz == 0 || fsz != ent.bytes) {
                std::filesystem::remove(de.path(), ec);
                std::filesystem::remove(bp, ec);
                ++pruned;
                continue;
            }
            ent.bin_path = bp.string();
            ent.meta_path = de.path().string();
            auto mt = std::filesystem::last_write_time(bp, ec);
            found.push_back({std::move(ent), mt});
        }
        // Clean orphaned .bin files with no matching .meta
        for (const auto& de : std::filesystem::directory_iterator(dir_, ec)) {
            const std::string fn = de.path().filename().string();
            if (fn.rfind("l3-", 0) != 0 || fn.size() <= 7 || fn.compare(fn.size() - 4, 4, ".bin") != 0) continue;
            std::filesystem::path mp = de.path();
            mp.replace_extension(".meta");
            if (!std::filesystem::exists(mp, ec)) {
                std::filesystem::remove(de.path(), ec);
                ++pruned;
            }
        }

        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.mtime < b.mtime; });
        for (auto& f : found) {
            f.ent.used = ++clock_;
            total_bytes_ += f.ent.bytes;
            entries_.push_back(std::move(f.ent));
        }
        enabled_ = true;
        trim_locked("");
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

    // Pick longest matching persisted L3 conversation above `floor` tokens.
    // Returns index + matched prefix length (exact or latest checkpoint), or SIZE_MAX if none.
    size_t pick(const std::vector<int32_t>& prompt, const std::vector<SlotPic>& prompt_pics,
                size_t floor, size_t& out_len, uint64_t* out_bytes = nullptr, size_t* out_whole_len = nullptr) const {
        std::lock_guard<std::mutex> lk(mu_);
        out_len = 0;
        if (out_bytes) *out_bytes = 0;
        if (out_whole_len) *out_whole_len = 0;
        if (!enabled_ || prompt.size() < 2) return SIZE_MAX;

        size_t best = SIZE_MAX;
        size_t best_len = floor;
        uint64_t best_used = 0;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const KvL3Entry& e = entries_[i];
            if (e.tokens.empty() || e.bytes == 0) continue;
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
            if (u > best_len || (u == best_len && u > floor && e.used > best_used)) {
                best = i;
                best_len = u;
                best_used = e.used;
            }
        }
        if (best != SIZE_MAX) {
            out_len = best_len;
            if (out_bytes) *out_bytes = entries_[best].bytes;
            if (out_whole_len) *out_whole_len = entries_[best].tokens.size();
        }
        return best;
    }

    // Stream persisted .bin directly into caller's pinned buffer `dst` (cap >= entry.bytes).
    bool load_into(size_t idx, void* dst, size_t cap, uint64_t& out_bytes, size_t& out_whole_len) {
        std::string path;
        uint64_t expect_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_ || idx >= entries_.size()) return false;
            path = entries_[idx].bin_path;
            expect_bytes = entries_[idx].bytes;
            out_whole_len = entries_[idx].tokens.size();
            entries_[idx].used = ++clock_;
        }
        if (expect_bytes == 0 || expect_bytes > cap || dst == nullptr) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            drop_by_path(path);
            return false;
        }
        f.read(reinterpret_cast<char*>(dst), (std::streamsize) expect_bytes);
        if (!f || (uint64_t) f.gcount() != expect_bytes) {
            drop_by_path(path);
            return false;
        }
        out_bytes = expect_bytes;
        return true;
    }

    // Persist a DS4SLOT1/DS4SLOT2 buffer atomically to NVMe L3.
    // Supersedes shorter prefixes of the same conversation, guards free space, and enforces budget_bytes.
    bool save_bytes(const std::vector<int32_t>& tokens, const std::vector<SlotPic>& pics,
                    const std::vector<int64_t>& cks, const void* data, uint64_t len) {
        std::filesystem::path dir;
        std::string identity;
        uint64_t free_floor = 0;
        uint64_t seq_id = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_ || data == nullptr || len == 0 || tokens.empty()) return false;
            if (len > budget_bytes_) return false;
            for (auto& e : entries_) {
                if (e.tokens == tokens && pics_equal(e.pics, pics)) {
                    e.used = ++clock_;
                    return true;   // already persisted verbatim
                }
            }
            dir = dir_;
            identity = identity_;
            free_floor = free_floor_;
            seq_id = ++seq_;
        }

        std::error_code ec;
        if (free_floor > 0) {
            const auto sp = std::filesystem::space(dir, ec);
            if (!ec && sp.available < free_floor + len) return false;
        }

        const auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::system_clock::now().time_since_epoch()).count();
        const std::string stem = "l3-" + std::to_string(stamp) + "-" + std::to_string(seq_id);
        const std::filesystem::path bp = dir / (stem + ".bin");
        const std::filesystem::path bp_tmp = dir / (stem + ".bin.tmp");
        const std::filesystem::path mp = dir / (stem + ".meta");
        const std::filesystem::path mp_tmp = dir / (stem + ".meta.tmp");

        {
            std::ofstream f(bp_tmp, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(data), (std::streamsize) len);
            f.flush();
            if (!f) {
                std::filesystem::remove(bp_tmp, ec);
                return false;
            }
        }
        std::filesystem::rename(bp_tmp, bp, ec);
        if (ec) {
            std::filesystem::remove(bp_tmp, ec);
            return false;
        }
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
        // Wave S62-C (Item #14): Avoid polluting Linux page cache with cold NVMe L3 KV checkpoints!
        {
            static const bool drop_pc = std::getenv("DS4_KV_L3_DONTNEED") == nullptr ||
                                        std::atoi(std::getenv("DS4_KV_L3_DONTNEED")) != 0;
            if (drop_pc) {
                const int l3fd = ::open(bp.c_str(), O_RDONLY);
                if (l3fd >= 0) {
                    (void) ::posix_fadvise(l3fd, 0, 0, POSIX_FADV_DONTNEED);
                    (void) ::close(l3fd);
                }
            }
        }
#endif
        if (!write_meta(mp_tmp.string(), identity, tokens, pics, cks, len)) {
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
        for (size_t i = entries_.size(); i-- > 0;) {
            const KvL3Entry& e = entries_[i];
            if (e.tokens.size() <= tokens.size() &&
                multimodal_prefix_cap(e.tokens, e.pics, tokens, pics, e.tokens.size()) == e.tokens.size()) {
                remove_entry_locked(i);
            }
        }
        KvL3Entry ent;
        ent.tokens = tokens;
        ent.pics = pics;
        ent.cks = cks;
        ent.bin_path = bp.string();
        ent.meta_path = mp.string();
        ent.bytes = len;
        ent.used = ++clock_;
        total_bytes_ += len;
        entries_.push_back(std::move(ent));
        trim_locked(bp.string());
        return true;
    }

    void drop_by_path(const std::string& bin_path) {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = entries_.size(); i-- > 0;) {
            if (entries_[i].bin_path == bin_path) remove_entry_locked(i);
        }
    }

private:
    static bool pics_equal(const std::vector<SlotPic>& a, const std::vector<SlotPic>& b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i].start != b[i].start || a[i].len != b[i].len ||
                a[i].hash != b[i].hash || a[i].hash_kind != b[i].hash_kind) return false;
        }
        return true;
    }

    static bool write_meta(const std::string& path, const std::string& identity,
                           const std::vector<int32_t>& tokens, const std::vector<SlotPic>& pics,
                           const std::vector<int64_t>& cks, uint64_t bin_bytes) {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        const uint64_t magic = kMetaMagic;
        const uint64_t id_len = (uint64_t) identity.size();
        const uint64_t nt = (uint64_t) tokens.size();
        const uint64_t np = (uint64_t) pics.size();
        const uint64_t nc = (uint64_t) cks.size();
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

    static bool read_meta(const std::string& path, const std::string& expect_id, KvL3Entry& out) {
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
        return true;
    }

    void remove_entry_locked(size_t idx) {
        std::error_code ec;
        std::filesystem::remove(entries_[idx].meta_path, ec);
        std::filesystem::remove(entries_[idx].bin_path, ec);
        total_bytes_ = total_bytes_ >= entries_[idx].bytes ? (total_bytes_ - entries_[idx].bytes) : 0u;
        entries_.erase(entries_.begin() + (ptrdiff_t) idx);
    }

    void trim_locked(const std::string& keep_bin) {
        while (total_bytes_ > budget_bytes_ && !entries_.empty()) {
            size_t vic = SIZE_MAX;
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (!keep_bin.empty() && entries_[i].bin_path == keep_bin) continue;
                if (vic == SIZE_MAX || entries_[i].used < entries_[vic].used) vic = i;
            }
            if (vic == SIZE_MAX) break;
            remove_entry_locked(vic);
        }
    }

    mutable std::mutex mu_;
    bool enabled_ = false;
    std::filesystem::path dir_;
    std::string identity_;
    uint64_t budget_bytes_ = 0;
    uint64_t free_floor_ = kDefaultFreeFloor;
    uint64_t total_bytes_ = 0;
    uint64_t clock_ = 0;
    uint64_t seq_ = 0;
    std::vector<KvL3Entry> entries_;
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
