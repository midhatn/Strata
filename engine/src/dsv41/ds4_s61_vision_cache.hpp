#pragma once
// Wave S61-A (Item #7): Zero-VRAM 64 MiB Host LRU VisionEmbedCache (`DS4_VISION_CACHE=1`).
// Keyed by exact (width, height, byte_len) + independent 128-bit pixel hash (FNV-1a-64 + SplitMix64),
// returning 0-ULP bit-identical BF16 vision rows in < 1 ms for repeated CUA frames & multi-turn image chats!

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace strata::ds4::s61 {

inline bool vision_cache_from_env(const char* e) noexcept {
    return e == nullptr || *e == '\0' || std::atoi(e) != 0;
}

inline bool vision_cache_enabled() noexcept {
    static const bool on = vision_cache_from_env(std::getenv("DS4_VISION_CACHE"));
    return on;
}

inline size_t vision_cache_mb_from_env(const char* e) noexcept {
    if (e == nullptr || *e == '\0') return 64u;
    const int v = std::atoi(e);
    return (v <= 0) ? 0u : (size_t) std::min(v, 512);
}

struct VisionKey {
    uint64_t h1 = 0;
    uint64_t h2 = 0;
    int width = 0;
    int height = 0;
    size_t len = 0;
    bool operator==(const VisionKey& o) const noexcept {
        return h1 == o.h1 && h2 == o.h2 && width == o.width && height == o.height && len == o.len;
    }
};

struct VisionKeyHash {
    size_t operator()(const VisionKey& k) const noexcept {
        return (size_t) (k.h1 ^ (k.h2 * 0x9e3779b97f4a7c15ull) ^ ((uint64_t) k.width << 32) ^ (uint64_t) k.height);
    }
};

inline uint64_t mix64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

inline VisionKey make_vision_key(const uint8_t* rgb, int width, int height) noexcept {
    VisionKey k{};
    k.width = width;
    k.height = height;
    if (rgb == nullptr || width <= 0 || height <= 0) return k;
    k.len = (size_t) width * (size_t) height * 3u;
    uint64_t a = 14695981039346656037ull ^ (uint64_t) width ^ ((uint64_t) height << 32);
    uint64_t b = 0x243f6a8885a308d3ull ^ (uint64_t) k.len;
    size_t i = 0;
    for (; i + 8u <= k.len; i += 8u) {
        uint64_t w = 0;
        std::memcpy(&w, rgb + i, 8u);
        a = (a ^ w) * 1099511628211ull;
        b = mix64(b ^ (w + 0x9e3779b97f4a7c15ull + (i >> 3)));
    }
    for (; i < k.len; ++i) {
        a = (a ^ rgb[i]) * 1099511628211ull;
        b = mix64(b ^ ((uint64_t) rgb[i] + i));
    }
    k.h1 = mix64(a);
    k.h2 = mix64(b ^ a);
    return k;
}

class VisionEmbedCache {
  public:
    struct Val {
        int n_h = 0;
        int n_w = 0;
        std::vector<uint16_t> rows;
    };

    explicit VisionEmbedCache(size_t max_bytes = 64u << 20) : max_bytes_(max_bytes) {}

    bool lookup(const VisionKey& k, std::vector<uint16_t>& rows_out, int& nh_out, int& nw_out) {
        if (max_bytes_ == 0u || k.len == 0u) return false;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(k);
        if (it == map_.end()) {
            ++misses_;
            return false;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        const Val& v = it->second->second;
        rows_out = v.rows;
        nh_out = v.n_h;
        nw_out = v.n_w;
        ++hits_;
        return true;
    }

    void insert(const VisionKey& k, const std::vector<uint16_t>& rows, int nh, int nw) {
        if (max_bytes_ == 0u || k.len == 0u || rows.empty()) return;
        const size_t nb = rows.size() * sizeof(uint16_t);
        if (nb > max_bytes_) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(k);
        if (it != map_.end()) {
            cur_bytes_ -= it->second->second.rows.size() * sizeof(uint16_t);
            it->second->second = Val{nh, nw, rows};
            cur_bytes_ += nb;
            lru_.splice(lru_.begin(), lru_, it->second);
        } else {
            lru_.emplace_front(k, Val{nh, nw, rows});
            map_[k] = lru_.begin();
            cur_bytes_ += nb;
        }
        while (cur_bytes_ > max_bytes_ && !lru_.empty()) {
            const auto& back = lru_.back();
            cur_bytes_ -= back.second.rows.size() * sizeof(uint16_t);
            map_.erase(back.first);
            lru_.pop_back();
        }
    }

    uint64_t hits() const { std::lock_guard<std::mutex> lk(mu_); return hits_; }
    uint64_t misses() const { std::lock_guard<std::mutex> lk(mu_); return misses_; }
    size_t bytes() const { std::lock_guard<std::mutex> lk(mu_); return cur_bytes_; }

  private:
    using Item = std::pair<VisionKey, Val>;
    size_t max_bytes_ = 64u << 20;
    size_t cur_bytes_ = 0u;
    uint64_t hits_ = 0u;
    uint64_t misses_ = 0u;
    std::list<Item> lru_;
    std::unordered_map<VisionKey, std::list<Item>::iterator, VisionKeyHash> map_;
    mutable std::mutex mu_;
};

inline VisionEmbedCache& global_vision_cache() {
    static VisionEmbedCache cache(vision_cache_mb_from_env(std::getenv("DS4_VISION_CACHE_MB")) << 20);
    return cache;
}

}  // namespace strata::ds4::s61
