// Cleanroom Wave S67-A: O_DIRECT + Multi-Threaded Striped pread & Chained SHA-256
// Prefix-Slab Deduplication + Cut-Point SWA Ring Snapshots for NVMe L3 KV Cache.
//
// Design invariants:
//   - Pure C++20 host-only header (zero CUDA / OpenSSL / third-party dependencies).
//   - 100% 0-ULP bit-exact DS4SLOT1 / DS4SLOT2 round-trip and cut-point synthesis.
//   - Multimodal-safe: never radix-splits pages overlapping or after first SlotPic.
//   - Zero-bounce Linux O_DIRECT straight into 2 MiB-aligned PinnedHugeBuf (handling
//     < 4 KiB EOF tails via aligned bounce buffer) with automatic buffered pread +
//     POSIX_FADV_DONTNEED fallback on filesystems or buffers where O_DIRECT is declined.
#pragma once

#include "ds4_kv_host_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::ds4::s67 {

// ---- Runtime knobs (opt-in-default-on with clean escape hatches) ----

inline constexpr size_t kDirectAlign = 4096u;
inline constexpr size_t kSlabHeaderBytes = 4096u;
inline constexpr uint32_t kRadixFormatVersion = 1u;

inline constexpr uint64_t kSlotMagicV1 = 0x31544f4c53345344ull;    // "DS4SLOT1"
inline constexpr uint64_t kSlotMagicV2 = 0x32544f4c53345344ull;    // "DS4SLOT2"
inline constexpr uint64_t kSlabMagic   = 0x3147415052345344ull;    // "DS4RPAG1"
inline constexpr uint64_t kTailMagic   = 0x314c415452345344ull;    // "DS4RTAL1"
inline constexpr uint64_t kCutMagic    = 0x3154554352345344ull;    // "DS4RCUT1"
inline constexpr uint64_t kMetaMagicV2 = 0x32544d334c345344ull;    // "DS4L3MT2"

inline constexpr uint32_t kSlabFlagHasSha256 = 1u << 0;
inline constexpr size_t kMaxSrcs = 16u;

inline bool env_flag_default(const char* primary, const char* fallback, bool def_val) noexcept {
    const char* e = std::getenv(primary);
    if (e == nullptr && fallback != nullptr) e = std::getenv(fallback);
    if (e == nullptr || *e == '\0') return def_val;
    return std::atoi(e) != 0;
}

inline int env_int_clamped(const char* primary, const char* fallback, int def_val, int lo, int hi) noexcept {
    const char* e = std::getenv(primary);
    if (e == nullptr && fallback != nullptr) e = std::getenv(fallback);
    if (e == nullptr || *e == '\0') return def_val;
    return std::clamp(std::atoi(e), lo, hi);
}

inline bool l3_odirect_enabled() noexcept {
#if defined(__linux__) && defined(O_DIRECT)
    return env_flag_default("DS4_KV_L3_ODIRECT", "STRATA_DS4_KV_L3_ODIRECT", true);
#else
    return false;
#endif
}

inline int l3_read_threads() noexcept {
    return env_int_clamped("DS4_KV_L3_READ_THREADS", "STRATA_DS4_KV_L3_READ_THREADS", 4, 1, 16);
}

inline bool l3_dontneed_enabled() noexcept {
    return env_flag_default("DS4_KV_L3_DONTNEED", "STRATA_DS4_KV_L3_DONTNEED", true);
}

inline bool l3_radix_enabled() noexcept {
    return env_flag_default("DS4_KV_L3_RADIX", "STRATA_DS4_KV_L3_RADIX", true);
}

inline uint32_t l3_radix_page_tokens() noexcept {
    return (uint32_t) env_int_clamped("DS4_KV_L3_RADIX_PAGE_TOK", "STRATA_DS4_KV_L3_RADIX_PAGE_TOK", 2048, 64, 65536);
}

inline uint64_t l3_slab_cache_bytes() noexcept {
    const int mb = env_int_clamped("DS4_KV_L3_SLAB_CACHE_MB", "STRATA_DS4_KV_L3_SLAB_CACHE_MB", 64, 0, 4096);
    return (uint64_t) mb << 20;
}

inline bool l3_verify_sha_enabled() noexcept {
    return env_flag_default("DS4_KV_L3_VERIFY_SHA", "STRATA_DS4_KV_L3_VERIFY_SHA", false);
}

struct L3RuntimeConfig {
    bool use_odirect = true;
    int read_threads = 4;
    bool drop_page_cache = true;
    bool radix_enabled = true;
    uint32_t radix_page_tokens = 2048;
    uint64_t slab_cache_bytes = 64ULL << 20;
    bool verify_sha_on_read = false;

    static L3RuntimeConfig from_env() noexcept {
        L3RuntimeConfig c;
        c.use_odirect = l3_odirect_enabled();
        c.read_threads = l3_read_threads();
        c.drop_page_cache = l3_dontneed_enabled();
        c.radix_enabled = l3_radix_enabled();
        c.radix_page_tokens = l3_radix_page_tokens();
        c.slab_cache_bytes = l3_slab_cache_bytes();
        c.verify_sha_on_read = l3_verify_sha_enabled();
        return c;
    }
};

// ---- Cleanroom FIPS 180-4 SHA-256 (Zero External Dependencies) ----

using Hash32 = std::array<uint8_t, 32>;

struct Hash32Hasher {
    size_t operator()(const Hash32& h) const noexcept {
        uint64_t a = 0, b = 0;
        std::memcpy(&a, h.data(), 8);
        std::memcpy(&b, h.data() + 8, 8);
        return (size_t) (a ^ (b * 0x9e3779b97f4a7c15ull));
    }
};

class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        total_bytes_ = 0;
        buf_len_ = 0;
    }

    void update(const void* data, size_t len) noexcept {
        if (len == 0 || data == nullptr) return;
        const auto* p = static_cast<const uint8_t*>(data);
        total_bytes_ += len;
        if (buf_len_ > 0) {
            const size_t take = std::min(len, 64u - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (len >= 64u) {
            compress(p);
            p += 64u;
            len -= 64u;
        }
        if (len > 0) {
            std::memcpy(buf_, p, len);
            buf_len_ = len;
        }
    }

    void update_u32_le(uint32_t v) noexcept {
        uint8_t b[4] = {(uint8_t) (v & 0xffu), (uint8_t) ((v >> 8) & 0xffu),
                        (uint8_t) ((v >> 16) & 0xffu), (uint8_t) ((v >> 24) & 0xffu)};
        update(b, 4);
    }

    Hash32 final() noexcept {
        const uint64_t total_bits = total_bytes_ * 8ull;
        uint8_t pad = 0x80u;
        update(&pad, 1);
        uint8_t zero[64] = {};
        if (buf_len_ > 56u) {
            update(zero, 64u - buf_len_);
        }
        if (buf_len_ < 56u) {
            update(zero, 56u - buf_len_);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = (uint8_t) ((total_bits >> (56 - 8 * i)) & 0xffu);
        update(len_be, 8);

        Hash32 out{};
        for (int i = 0; i < 8; ++i) {
            out[(size_t) i * 4 + 0] = (uint8_t) ((h_[(size_t) i] >> 24) & 0xffu);
            out[(size_t) i * 4 + 1] = (uint8_t) ((h_[(size_t) i] >> 16) & 0xffu);
            out[(size_t) i * 4 + 2] = (uint8_t) ((h_[(size_t) i] >> 8) & 0xffu);
            out[(size_t) i * 4 + 3] = (uint8_t) (h_[(size_t) i] & 0xffu);
        }
        return out;
    }

    static Hash32 digest(const void* data, size_t len) noexcept {
        Sha256 s;
        s.update(data, len);
        return s.final();
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t blk[64]) noexcept {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t) blk[i * 4 + 0] << 24) | ((uint32_t) blk[i * 4 + 1] << 16) |
                   ((uint32_t) blk[i * 4 + 2] << 8) | (uint32_t) blk[i * 4 + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    std::array<uint32_t, 8> h_{};
    uint64_t total_bytes_ = 0;
    uint8_t buf_[64] = {};
    size_t buf_len_ = 0;
};

inline std::string hash32_to_hex(const Hash32& h) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        s[2 * i]     = kHex[(h[i] >> 4) & 0xfu];
        s[2 * i + 1] = kHex[h[i] & 0xfu];
    }
    return s;
}

inline bool hex_to_hash32(const std::string& hex, Hash32& out) noexcept {
    if (hex.size() != 64u) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        const int hi = nib(hex[2 * i]);
        const int lo = nib(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = (uint8_t) ((hi << 4) | lo);
    }
    return true;
}

// Chained SHA-256 radix keys:
//   root_key = SHA256("ds4-l3-radix-v1\0" || le32(fmt_ver) || le32(page_tokens) || sha256(identity))
//   page_key = SHA256("ds4-l3-radix-page-v1\0" || parent_key || le32(n_tokens) || token_ids_le32[0..n))
inline Hash32 radix_root_key(const std::string& identity, uint32_t page_tokens,
                             uint32_t fmt_ver = kRadixFormatVersion) noexcept {
    const Hash32 id_hash = Sha256::digest(identity.data(), identity.size());
    Sha256 h;
    static constexpr char kDom[] = "ds4-l3-radix-v1";
    h.update(kDom, sizeof(kDom));   // includes trailing NUL
    h.update_u32_le(fmt_ver);
    h.update_u32_le(page_tokens);
    h.update(id_hash.data(), id_hash.size());
    return h.final();
}

inline Hash32 radix_chain_key(const Hash32& parent_key, const int32_t* token_ids, size_t n_tokens) noexcept {
    Sha256 h;
    static constexpr char kDom[] = "ds4-l3-radix-page-v1";
    h.update(kDom, sizeof(kDom));   // includes trailing NUL
    h.update(parent_key.data(), parent_key.size());
    h.update_u32_le((uint32_t) n_tokens);
    for (size_t i = 0; i < n_tokens; ++i) {
        h.update_u32_le((uint32_t) token_ids[i]);
    }
    return h.final();
}

inline std::vector<Hash32> radix_chain_pages(const Hash32& root_key, const int32_t* tokens, size_t n_tokens,
                                             uint32_t page_tokens) {
    std::vector<Hash32> out;
    if (page_tokens == 0 || tokens == nullptr || n_tokens < page_tokens) return out;
    const size_t n_pages = n_tokens / page_tokens;
    out.reserve(n_pages);
    Hash32 cur = root_key;
    for (size_t p = 0; p < n_pages; ++p) {
        cur = radix_chain_key(cur, tokens + p * page_tokens, page_tokens);
        out.push_back(cur);
    }
    return out;
}

// ---- Aligned Buffer & Fast O_DIRECT + Multi-Threaded Striped pread I/O ----

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    size_t cap = 0;

    AlignedBuf() = default;
    ~AlignedBuf() { reset(); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), cap(o.cap) {
        o.ptr = nullptr;
        o.cap = 0;
    }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            cap = o.cap;
            o.ptr = nullptr;
            o.cap = 0;
        }
        return *this;
    }

    bool ensure(size_t bytes, size_t align = kDirectAlign) noexcept {
        const size_t want = ((std::max<size_t>(bytes, align) + align - 1u) / align) * align;
        if (ptr != nullptr && cap >= want) return true;
        reset();
#if defined(_WIN32)
        ptr = static_cast<uint8_t*>(_aligned_malloc(want, align));
#else
        void* p = nullptr;
        if (::posix_memalign(&p, align, want) == 0) ptr = static_cast<uint8_t*>(p);
#endif
        if (ptr != nullptr) {
            cap = want;
            return true;
        }
        return false;
    }

    void reset() noexcept {
        if (ptr != nullptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            cap = 0;
        }
    }
};

inline bool is_aligned_ptr(const void* p, size_t align = kDirectAlign) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u;
}

inline size_t align_down_sz(size_t v, size_t align = kDirectAlign) noexcept {
    return v & ~(align - 1u);
}

inline size_t align_up_sz(size_t v, size_t align = kDirectAlign) noexcept {
    return (v + align - 1u) & ~(align - 1u);
}

#if !defined(_WIN32)
inline bool pread_exact_loop(int fd, uint8_t* dst, size_t len, uint64_t off, int* out_errno = nullptr) noexcept {
    size_t got = 0;
    while (got < len) {
        const ssize_t n = ::pread(fd, dst + got, len - got, (off_t) (off + got));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (out_errno) *out_errno = errno;
            return false;
        }
        if (n == 0) {
            if (out_errno) *out_errno = 0;
            return false;
        }
        got += (size_t) n;
    }
    return true;
}

inline bool pwrite_exact_loop(int fd, const uint8_t* src, size_t len, uint64_t off, int* out_errno = nullptr) noexcept {
    size_t put = 0;
    while (put < len) {
        const ssize_t n = ::pwrite(fd, src + put, len - put, (off_t) (off + put));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (out_errno) *out_errno = errno;
            return false;
        }
        if (n == 0) {
            if (out_errno) *out_errno = EIO;
            return false;
        }
        put += (size_t) n;
    }
    return true;
}

inline void fadvise_dontneed_fd(int fd) noexcept {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    if (fd >= 0) (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#else
    (void) fd;
#endif
}
#endif

// Read `len` bytes starting at `file_off` from `path` into `dst`.
// On Linux when `use_odirect=true`:
//   - Opens with O_DIRECT (falls back cleanly to buffered pread + POSIX_FADV_DONTNEED if unsupported).
//   - When `dst` and `file_off` are 4 KiB-aligned (always true for PinnedHugeBuf + offset 0 or 4096):
//     reads the 4 KiB-aligned body straight into `dst` (ZERO bounce buffer, ZERO page-cache copy!)
//     striped across up to `n_threads` worker threads, and reads any < 4 KiB EOF tail via a
//     4 KiB-aligned bounce buffer.
//   - When `dst` or `file_off` is unaligned: reads via per-thread 1 MiB 4 KiB-aligned bounce buffers.
inline bool read_file_range_fast(const std::string& path, uint64_t file_off, uint8_t* dst, size_t len,
                                 bool use_odirect, int n_threads, bool drop_page_cache,
                                 bool* out_used_odirect = nullptr) {
    if (out_used_odirect) *out_used_odirect = false;
    if (len == 0) return true;
    if (dst == nullptr || path.empty()) return false;
    const int threads = std::clamp(n_threads, 1, 16);

#if defined(_WIN32)
    (void) use_odirect;
    (void) threads;
    (void) drop_page_cache;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg((std::streamoff) file_off, std::ios::beg);
    f.read(reinterpret_cast<char*>(dst), (std::streamsize) len);
    return (bool) f && (size_t) f.gcount() == len;
#else
    auto run_buffered = [&]() -> bool {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        const size_t min_stripe = 256u << 10;
        const int nt = (len >= 2u * min_stripe && threads > 1)
                           ? std::min(threads, (int) (len / min_stripe))
                           : 1;
        bool ok = true;
        if (nt <= 1) {
            ok = pread_exact_loop(fd, dst, len, file_off);
        } else {
            std::atomic<bool> failed{false};
            const size_t chunk = align_up_sz((len + (size_t) nt - 1u) / (size_t) nt, kDirectAlign);
            std::vector<std::thread> workers;
            workers.reserve((size_t) nt - 1u);
            auto work = [&](int tid) {
                const size_t lo = (size_t) tid * chunk;
                if (lo >= len) return;
                const size_t sz = std::min(chunk, len - lo);
                if (!pread_exact_loop(fd, dst + lo, sz, file_off + lo)) {
                    failed.store(true, std::memory_order_relaxed);
                }
            };
            for (int t = 1; t < nt; ++t) workers.emplace_back(work, t);
            work(0);
            for (auto& w : workers) w.join();
            ok = !failed.load(std::memory_order_relaxed);
        }
        if (drop_page_cache) fadvise_dontneed_fd(fd);
        (void) ::close(fd);
        return ok;
    };

#if defined(__linux__) && defined(O_DIRECT)
    if (use_odirect) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd >= 0) {
            const bool direct_zero_copy = is_aligned_ptr(dst, kDirectAlign) && ((file_off & (kDirectAlign - 1u)) == 0u);
            bool fallback_needed = false;
            bool ok = true;

            if (direct_zero_copy) {
                const size_t aligned_body = align_down_sz(len, kDirectAlign);
                const size_t tail = len - aligned_body;
                if (aligned_body > 0) {
                    const size_t min_stripe = 256u << 10;
                    const int nt = (aligned_body >= 2u * min_stripe && threads > 1)
                                       ? std::min(threads, (int) (aligned_body / min_stripe))
                                       : 1;
                    if (nt <= 1) {
                        int err = 0;
                        if (!pread_exact_loop(fd, dst, aligned_body, file_off, &err)) {
                            ok = false;
                            if (err == EINVAL) fallback_needed = true;
                        }
                    } else {
                        std::atomic<bool> failed{false};
                        std::atomic<bool> einval{false};
                        const size_t chunk = align_up_sz((aligned_body + (size_t) nt - 1u) / (size_t) nt, 65536u);
                        std::vector<std::thread> workers;
                        workers.reserve((size_t) nt - 1u);
                        auto work = [&](int tid) {
                            const size_t lo = (size_t) tid * chunk;
                            if (lo >= aligned_body) return;
                            const size_t sz = std::min(chunk, aligned_body - lo);
                            int err = 0;
                            if (!pread_exact_loop(fd, dst + lo, sz, file_off + lo, &err)) {
                                failed.store(true, std::memory_order_relaxed);
                                if (err == EINVAL) einval.store(true, std::memory_order_relaxed);
                            }
                        };
                        for (int t = 1; t < nt; ++t) workers.emplace_back(work, t);
                        work(0);
                        for (auto& w : workers) w.join();
                        ok = !failed.load(std::memory_order_relaxed);
                        fallback_needed = einval.load(std::memory_order_relaxed);
                    }
                }
                if (ok && tail > 0) {
                    thread_local AlignedBuf tl_tail;
                    if (!tl_tail.ensure(kDirectAlign, kDirectAlign)) {
                        ok = false;
                    } else {
                        // O_DIRECT read of final partial sector returns exact `tail` bytes at EOF
                        // (or full 4096 bytes if more bytes follow in the file).
                        size_t got = 0;
                        while (got < tail) {
                            const ssize_t n = ::pread(fd, tl_tail.ptr + got, kDirectAlign - got,
                                                      (off_t) (file_off + aligned_body + got));
                            if (n < 0) {
                                if (errno == EINTR) continue;
                                if (errno == EINVAL) fallback_needed = true;
                                ok = false;
                                break;
                            }
                            if (n == 0) {
                                ok = false;
                                break;
                            }
                            got += (size_t) n;
                            if (got >= tail) break;
                            if ((got & (kDirectAlign - 1u)) != 0u) {
                                // Short non-aligned read means we hit EOF before `tail`
                                ok = false;
                                break;
                            }
                        }
                        if (ok) std::memcpy(dst + aligned_body, tl_tail.ptr, tail);
                    }
                }
            } else {
                // Unaligned dst or file_off: read through thread-local 1 MiB aligned bounce buffers.
                const uint64_t a_off = file_off & ~(uint64_t) (kDirectAlign - 1u);
                const size_t lead = (size_t) (file_off - a_off);
                const size_t total_span = align_up_sz(lead + len, kDirectAlign);
                const size_t bounce_cap = 1u << 20;
                const size_t min_stripe = 512u << 10;
                const int nt = (total_span >= 2u * min_stripe && threads > 1)
                                   ? std::min(threads, (int) (total_span / min_stripe))
                                   : 1;
                std::atomic<bool> failed{false};
                std::atomic<bool> einval{false};
                const size_t stripe = align_up_sz((total_span + (size_t) nt - 1u) / (size_t) nt, 65536u);
                auto work = [&](int tid) {
                    const size_t s_lo = (size_t) tid * stripe;
                    if (s_lo >= total_span) return;
                    const size_t s_hi = std::min(total_span, s_lo + stripe);
                    thread_local AlignedBuf tl_b;
                    if (!tl_b.ensure(bounce_cap, kDirectAlign)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    size_t cur = s_lo;
                    while (cur < s_hi) {
                        const size_t want = std::min(bounce_cap, s_hi - cur);
                        // Compute how many logical bytes we actually need in [cur, cur + want)
                        const size_t req_end = std::min(cur + want, lead + len);
                        const size_t req_min = (req_end > cur) ? (req_end - cur) : 0u;
                        size_t got = 0;
                        while (got < req_min) {
                            const ssize_t n = ::pread(fd, tl_b.ptr + got, want - got, (off_t) (a_off + cur + got));
                            if (n < 0) {
                                if (errno == EINTR) continue;
                                if (errno == EINVAL) einval.store(true, std::memory_order_relaxed);
                                failed.store(true, std::memory_order_relaxed);
                                return;
                            }
                            if (n == 0) {
                                failed.store(true, std::memory_order_relaxed);
                                return;
                            }
                            got += (size_t) n;
                            if (got >= req_min) break;
                            if ((got & (kDirectAlign - 1u)) != 0u) {
                                failed.store(true, std::memory_order_relaxed);
                                return;
                            }
                        }
                        if (req_end > lead && cur < lead + len) {
                            const size_t copy_lo = std::max(cur, lead);
                            const size_t copy_len = req_end - copy_lo;
                            std::memcpy(dst + (copy_lo - lead), tl_b.ptr + (copy_lo - cur), copy_len);
                        }
                        cur += want;
                    }
                };
                if (nt <= 1) {
                    work(0);
                } else {
                    std::vector<std::thread> workers;
                    workers.reserve((size_t) nt - 1u);
                    for (int t = 1; t < nt; ++t) workers.emplace_back(work, t);
                    work(0);
                    for (auto& w : workers) w.join();
                }
                ok = !failed.load(std::memory_order_relaxed);
                fallback_needed = einval.load(std::memory_order_relaxed);
            }

            (void) ::close(fd);
            if (ok) {
                if (out_used_odirect) *out_used_odirect = true;
                return true;
            }
            if (!fallback_needed) return false;
        } else if (errno != EINVAL && errno != EOPNOTSUPP && errno != EPERM) {
            return false;
        }
    }
#else
    (void) use_odirect;
#endif
    return run_buffered();
#endif
}

inline bool read_file_fast(const std::string& path, uint8_t* dst, size_t expect_bytes,
                           bool use_odirect, int n_threads, bool drop_page_cache,
                           bool* out_used_odirect = nullptr) {
    return read_file_range_fast(path, 0u, dst, expect_bytes, use_odirect, n_threads, drop_page_cache, out_used_odirect);
}

// Atomically write `len` bytes to `final_path` via `tmp_path` + rename.
// Uses Linux O_DIRECT when enabled (zero-copy for aligned body + ftruncate exact size for < 4 KiB tail)
// and falls back cleanly to buffered write + POSIX_FADV_DONTNEED.
inline bool write_file_atomic_fast(const std::filesystem::path& tmp_path,
                                   const std::filesystem::path& final_path,
                                   const void* data, size_t len,
                                   bool use_odirect, bool drop_page_cache,
                                   bool* out_used_odirect = nullptr) {
    if (out_used_odirect) *out_used_odirect = false;
    if (data == nullptr && len > 0) return false;
    std::error_code ec;
    const auto* src = static_cast<const uint8_t*>(data);

#if defined(_WIN32)
    (void) use_odirect;
    (void) drop_page_cache;
    {
        std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
        if (len > 0) f.write(reinterpret_cast<const char*>(src), (std::streamsize) len);
        f.flush();
        if (!f) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
    }
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
    return true;
#else
    auto write_buffered = [&]() -> bool {
        const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) return false;
        bool ok = (len == 0) || pwrite_exact_loop(fd, src, len, 0u);
        if (ok && drop_page_cache) {
#if defined(__linux__)
            (void) ::fdatasync(fd);
#else
            (void) ::fsync(fd);
#endif
            fadvise_dontneed_fd(fd);
        }
        (void) ::close(fd);
        if (!ok) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
        return true;
    };

#if defined(__linux__) && defined(O_DIRECT)
    if (use_odirect && len >= kDirectAlign) {
        const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0600);
        if (fd >= 0) {
            bool ok = true;
            bool fallback_needed = false;
            const size_t aligned_body = align_down_sz(len, kDirectAlign);
            const size_t tail = len - aligned_body;
            if (is_aligned_ptr(src, kDirectAlign)) {
                int err = 0;
                if (aligned_body > 0 && !pwrite_exact_loop(fd, src, aligned_body, 0u, &err)) {
                    ok = false;
                    if (err == EINVAL) fallback_needed = true;
                }
            } else if (aligned_body > 0) {
                const size_t bcap = 1u << 20;
                thread_local AlignedBuf tl_w;
                if (!tl_w.ensure(bcap, kDirectAlign)) {
                    ok = false;
                } else {
                    size_t off = 0;
                    while (off < aligned_body) {
                        const size_t step = std::min(bcap, aligned_body - off);
                        std::memcpy(tl_w.ptr, src + off, step);
                        int err = 0;
                        if (!pwrite_exact_loop(fd, tl_w.ptr, step, off, &err)) {
                            ok = false;
                            if (err == EINVAL) fallback_needed = true;
                            break;
                        }
                        off += step;
                    }
                }
            }
            if (ok && tail > 0) {
                thread_local AlignedBuf tl_t;
                if (!tl_t.ensure(kDirectAlign, kDirectAlign)) {
                    ok = false;
                } else {
                    std::memset(tl_t.ptr, 0, kDirectAlign);
                    std::memcpy(tl_t.ptr, src + aligned_body, tail);
                    int err = 0;
                    if (!pwrite_exact_loop(fd, tl_t.ptr, kDirectAlign, aligned_body, &err)) {
                        ok = false;
                        if (err == EINVAL) fallback_needed = true;
                    } else if (::ftruncate(fd, (off_t) len) != 0) {
                        ok = false;
                    }
                }
            }
            (void) ::close(fd);
            if (ok) {
                std::filesystem::rename(tmp_path, final_path, ec);
                if (!ec) {
                    if (out_used_odirect) *out_used_odirect = true;
                    return true;
                }
                std::filesystem::remove(tmp_path, ec);
                return false;
            }
            std::filesystem::remove(tmp_path, ec);
            if (!fallback_needed) return false;
        } else if (errno != EINVAL && errno != EOPNOTSUPP && errno != EPERM) {
            return false;
        }
    }
#else
    (void) use_odirect;
#endif
    return write_buffered();
#endif
}

// ---- DS4SLOT1/2 Identity Geometry & Exact Wire-Format Parser ----

inline constexpr size_t kv_row_bytes_fp8(size_t d) noexcept {
    return ((d + d / 32u + 15u) / 16u) * 16u;
}

inline constexpr size_t kv_row_bytes_fp4(size_t d) noexcept {
    return ((d / 2u + d / 16u + 15u) / 16u) * 16u;
}

struct SlotIdentityGeo {
    uint32_t hd = 0;
    uint32_t win = 0;
    size_t win_rb = 0;
    size_t ckv_rb = 0;
    std::vector<int> ratios;
    std::vector<int> kv_src;
    std::vector<int> src_ratios;
    uint32_t lcm_ratio = 1;
};

// Parse geometry tokens ("hd=512 win=128 ratios=0,0,2,..., kv=2,8,14,20,") from Model::slot_identity().
inline bool parse_slot_identity_geo(const std::string& identity, SlotIdentityGeo& out) {
    out = SlotIdentityGeo{};
    auto find_token = [&](const char* key) -> std::string {
        const size_t klen = std::strlen(key);
        size_t pos = 0;
        while (pos < identity.size()) {
            const size_t sp = identity.find(' ', pos);
            const size_t end = (sp == std::string::npos) ? identity.size() : sp;
            if (end - pos > klen && identity.compare(pos, klen, key) == 0) {
                return identity.substr(pos + klen, end - (pos + klen));
            }
            if (sp == std::string::npos) break;
            pos = sp + 1;
        }
        return {};
    };
    auto parse_u32 = [](const std::string& s, uint32_t& v) -> bool {
        if (s.empty()) return false;
        char* ep = nullptr;
        const unsigned long r = std::strtoul(s.c_str(), &ep, 10);
        if (ep == s.c_str() || *ep != '\0' || r == 0 || r > (1ul << 24)) return false;
        v = (uint32_t) r;
        return true;
    };
    auto parse_csv = [](const std::string& s, std::vector<int>& vec) -> bool {
        vec.clear();
        if (s.empty()) return false;
        size_t p = 0;
        while (p < s.size()) {
            const size_t cm = s.find(',', p);
            const size_t end = (cm == std::string::npos) ? s.size() : cm;
            if (end > p) {
                char* ep = nullptr;
                const long v = std::strtol(s.c_str() + p, &ep, 10);
                if (ep != s.c_str() + end || v < 0 || v > 65536) return false;
                vec.push_back((int) v);
            }
            if (cm == std::string::npos) break;
            p = cm + 1;
        }
        return !vec.empty();
    };

    if (!parse_u32(find_token("hd="), out.hd)) return false;
    if (!parse_u32(find_token("win="), out.win)) return false;
    if ((out.hd % 16u) != 0u) return false;
    if (!parse_csv(find_token("ratios="), out.ratios)) return false;
    if (!parse_csv(find_token("kv="), out.kv_src)) return false;
    if (out.kv_src.size() > kMaxSrcs) return false;

    out.win_rb = kv_row_bytes_fp8(out.hd);
    out.ckv_rb = kv_row_bytes_fp4(out.hd);
    out.src_ratios.reserve(out.kv_src.size());
    uint32_t lcm_r = 1;
    for (int lid : out.kv_src) {
        if (lid < 0 || (size_t) lid >= out.ratios.size()) return false;
        const int r = out.ratios[(size_t) lid];
        if (r <= 0) return false;
        out.src_ratios.push_back(r);
        lcm_r = std::lcm(lcm_r, (uint32_t) r);
    }
    out.lcm_ratio = std::max<uint32_t>(1u, lcm_r);
    return true;
}

inline uint32_t align_page_tokens(uint32_t req_page_tokens, uint32_t lcm_ratio) noexcept {
    const uint32_t r = std::max<uint32_t>(1u, lcm_ratio);
    const uint32_t base = std::max<uint32_t>(r, req_page_tokens);
    return ((base + r - 1u) / r) * r;
}

struct ParsedLayerSpan {
    size_t wb = 0;        // window ring bytes
    uint64_t cn = 0;      // compressor float count (2 * cn * 4 bytes follow)
    size_t comp_bytes = 0;
};

struct ParsedCheckpoint {
    uint64_t role = 0;
    int64_t pos = 0;
    size_t payload_off = 0;   // offset inside DS4SLOT1/2 blob where layer win/comp bytes start
};

struct ParsedSlotLayout {
    uint64_t magic = 0;
    size_t n_pos = 0;
    size_t toks_off = 0;
    size_t layers_off = 0;
    size_t srcs_off = 0;
    size_t ck_off = 0;
    size_t pics_off = 0;
    size_t total_bytes = 0;
    size_t ckv_rb = 0;
    size_t ik_rb = 0;
    size_t check_payload_bytes = 0;
    size_t check_record_bytes = 0;
    std::vector<ParsedLayerSpan> layers;
    std::vector<size_t> src_data_off;   // offset of c_KV rows for source j (after 8B rows header)
    std::vector<uint64_t> src_rows;
    std::vector<ParsedCheckpoint> checkpoints;
};

inline bool parse_ds4_slot_blob(const uint8_t* data, size_t len, const std::string& identity,
                                const SlotIdentityGeo& geo, size_t expect_n_pics, ParsedSlotLayout& out) {
    out = ParsedSlotLayout{};
    if (data == nullptr || len < 40u || identity.empty() || geo.kv_src.empty()) return false;
    auto room = [&](size_t off, size_t b) noexcept { return b <= len && off <= len - b; };
    auto rd64 = [&](size_t off) noexcept {
        uint64_t v = 0;
        std::memcpy(&v, data + off, 8);
        return v;
    };

    size_t off = 0;
    const uint64_t magic = rd64(0);
    const uint64_t il = rd64(8);
    off = 16;
    if ((magic != kSlotMagicV1 && magic != kSlotMagicV2) || il != identity.size()) return false;
    if (!room(off, (size_t) il + 8u)) return false;
    if (std::memcmp(data + off, identity.data(), (size_t) il) != 0) return false;
    off += (size_t) il;

    const uint64_t n = rd64(off);
    off += 8;
    if (n == 0 || n > (16ull << 20) || !room(off, (size_t) n * 4u)) return false;
    out.magic = magic;
    out.n_pos = (size_t) n;
    out.toks_off = off;
    off += (size_t) n * 4u;

    // Validate trailing magic + optional pics block from the end
    if (rd64(len - 8u) != magic) return false;
    size_t end_of_cks = len - 8u;
    if (magic == kSlotMagicV2) {
        const size_t pbytes = expect_n_pics * sizeof(SlotPic);
        if (expect_n_pics == 0 || end_of_cks < 8u + pbytes) return false;
        const size_t p_off = end_of_cks - pbytes - 8u;
        if (rd64(p_off) != expect_n_pics) return false;
        out.pics_off = p_off;
        end_of_cks = p_off;
    } else {
        if (expect_n_pics != 0) return false;
        out.pics_off = end_of_cks;
    }

    // Pass 1: walk L.size() layer window rings + compressor partial groups
    out.layers_off = off;
    const size_t n_layers = geo.ratios.size();
    out.layers.resize(n_layers);
    const size_t expect_wb = (size_t) geo.win * geo.win_rb;
    size_t ck_payload = 0;
    for (size_t i = 0; i < n_layers; ++i) {
        if (!room(off, 8u)) return false;
        const uint64_t wb = rd64(off);
        off += 8;
        if (wb != expect_wb || !room(off, (size_t) wb + 8u)) return false;
        off += (size_t) wb;
        const uint64_t cn = rd64(off);
        off += 8;
        if (cn > (uint64_t) (64u * geo.hd)) return false;
        const size_t cb = (size_t) cn * 4u;
        const size_t c_tot = 2u * cb;
        if (c_tot > 0 && !room(off, c_tot)) return false;
        off += c_tot;
        out.layers[i] = {(size_t) wb, cn, c_tot};
        ck_payload += (size_t) wb + c_tot;
    }
    out.srcs_off = off;
    out.ckv_rb = geo.ckv_rb;
    out.check_payload_bytes = ck_payload;
    out.check_record_bytes = 16u + ck_payload;
    out.total_bytes = len;

    if (off >= end_of_cks) return false;
    const size_t n_srcs = geo.src_ratios.size();
    out.src_rows.resize(n_srcs);
    uint64_t total_src_rows = 0;
    for (size_t j = 0; j < n_srcs; ++j) {
        out.src_rows[j] = n / (uint64_t) std::max(1, geo.src_ratios[j]);
        total_src_rows += out.src_rows[j];
    }
    if (total_src_rows == 0) return false;

    const size_t srcs_and_cks = end_of_cks - off;
    const size_t fixed_hdrs = 8u * n_srcs + 8u;
    if (srcs_and_cks < fixed_hdrs) return false;

    // Solve (nc, ik_rb) uniquely and verify every source row header + checkpoint header!
    auto try_solution = [&](uint64_t cand_nc) -> bool {
        const size_t ck_bytes = (size_t) cand_nc * out.check_record_bytes;
        if (fixed_hdrs + ck_bytes > srcs_and_cks) return false;
        const size_t kv_bytes = srcs_and_cks - fixed_hdrs - ck_bytes;
        if ((kv_bytes % total_src_rows) != 0u) return false;
        const size_t row_sum = kv_bytes / total_src_rows;
        if (row_sum <= out.ckv_rb) return false;
        const size_t cand_ik = row_sum - out.ckv_rb;
        if (cand_ik == 0 || (cand_ik % 16u) != 0u || cand_ik > 4096u) return false;

        size_t p = out.srcs_off;
        std::vector<size_t> s_offs(n_srcs, 0);
        for (size_t j = 0; j < n_srcs; ++j) {
            if (!room(p, 8u)) return false;
            if (rd64(p) != out.src_rows[j]) return false;
            p += 8u;
            s_offs[j] = p;
            const size_t sb = (size_t) out.src_rows[j] * (out.ckv_rb + cand_ik);
            if (!room(p, sb)) return false;
            p += sb;
        }
        if (p + 8u + ck_bytes != end_of_cks) return false;
        if (rd64(p) != cand_nc) return false;
        const size_t cko = p;
        p += 8u;
        std::vector<ParsedCheckpoint> cks;
        cks.reserve((size_t) cand_nc);
        for (uint64_t k = 0; k < cand_nc; ++k) {
            const uint64_t role = rd64(p);
            const uint64_t cp = rd64(p + 8u);
            if (role > 4u || cp == 0 || cp > n) return false;
            cks.push_back({role, (int64_t) cp, p + 16u});
            p += out.check_record_bytes;
        }
        if (p != end_of_cks) return false;
        out.ik_rb = cand_ik;
        out.ck_off = cko;
        out.src_data_off = std::move(s_offs);
        out.checkpoints = std::move(cks);
        return true;
    };

    const uint64_t max_nc = std::min<uint64_t>(256u, (srcs_and_cks - fixed_hdrs) / out.check_record_bytes);
    for (uint64_t cand_nc = 0; cand_nc <= max_nc; ++cand_nc) {
        if (try_solution(cand_nc)) return true;
    }
    return false;
}

// ---- Binary Framing: Radix Slab (4 KiB Header), Tail, and Cut-Point Snapshot ----

struct SlabHeader {
    uint64_t magic = kSlabMagic;
    uint32_t format_version = kRadixFormatVersion;
    uint32_t page_tokens = 0;
    uint32_t n_srcs = 0;
    uint32_t ckv_rb = 0;
    uint32_t ik_rb = 0;
    uint32_t flags = kSlabFlagHasSha256;
    uint64_t depth_pages = 0;
    uint64_t payload_bytes = 0;
    Hash32 root_key{};
    Hash32 page_key{};
    Hash32 parent_key{};
    Hash32 payload_sha256{};
    uint32_t src_rows_per_page[kMaxSrcs] = {};
};

inline void encode_slab_header_4k(const SlabHeader& h, uint8_t out_4k[kSlabHeaderBytes]) noexcept {
    std::memset(out_4k, 0, kSlabHeaderBytes);
    size_t o = 0;
    auto put = [&](const void* s, size_t b) noexcept { std::memcpy(out_4k + o, s, b); o += b; };
    put(&h.magic, 8);
    put(&h.format_version, 4);
    put(&h.page_tokens, 4);
    put(&h.n_srcs, 4);
    put(&h.ckv_rb, 4);
    put(&h.ik_rb, 4);
    put(&h.flags, 4);
    put(&h.depth_pages, 8);
    put(&h.payload_bytes, 8);
    put(h.root_key.data(), 32);
    put(h.page_key.data(), 32);
    put(h.parent_key.data(), 32);
    put(h.payload_sha256.data(), 32);
    put(h.src_rows_per_page, sizeof(h.src_rows_per_page));
}

inline bool decode_slab_header_4k(const uint8_t in_4k[kSlabHeaderBytes], SlabHeader& out) noexcept {
    out = SlabHeader{};
    size_t o = 0;
    auto get = [&](void* d, size_t b) noexcept { std::memcpy(d, in_4k + o, b); o += b; };
    get(&out.magic, 8);
    get(&out.format_version, 4);
    get(&out.page_tokens, 4);
    get(&out.n_srcs, 4);
    get(&out.ckv_rb, 4);
    get(&out.ik_rb, 4);
    get(&out.flags, 4);
    get(&out.depth_pages, 8);
    get(&out.payload_bytes, 8);
    get(out.root_key.data(), 32);
    get(out.page_key.data(), 32);
    get(out.parent_key.data(), 32);
    get(out.payload_sha256.data(), 32);
    get(out.src_rows_per_page, sizeof(out.src_rows_per_page));
    if (out.magic != kSlabMagic || out.format_version != kRadixFormatVersion) return false;
    if (out.page_tokens == 0 || out.n_srcs == 0 || out.n_srcs > kMaxSrcs || out.depth_pages == 0) return false;
    if (out.ckv_rb == 0 || out.ik_rb == 0) return false;
    uint64_t expect_bytes = 0;
    for (uint32_t j = 0; j < out.n_srcs; ++j) {
        if (out.src_rows_per_page[j] == 0) return false;
        expect_bytes += (uint64_t) out.src_rows_per_page[j] * ((uint64_t) out.ckv_rb + (uint64_t) out.ik_rb);
    }
    return expect_bytes == out.payload_bytes && out.payload_bytes > 0;
}

// Extract one immutable radix page `p` from a validated DS4SLOT1/2 buffer directly into a 4 KiB-aligned
// buffer (`out_buf`, `out_file_bytes`) for zero-bounce O_DIRECT writes, computing payload SHA-256 once.
inline bool build_slab_file_aligned(const uint8_t* slot_data, const ParsedSlotLayout& lay,
                                    const SlotIdentityGeo& geo, uint32_t page_tokens, size_t page_idx,
                                    const Hash32& root_key, const Hash32& parent_key, const Hash32& page_key,
                                    AlignedBuf& out_buf, uint64_t& out_file_bytes,
                                    uint64_t& out_payload_bytes, Hash32& out_payload_sha256) {
    SlabHeader hdr;
    hdr.page_tokens = page_tokens;
    hdr.n_srcs = (uint32_t) geo.src_ratios.size();
    hdr.ckv_rb = (uint32_t) lay.ckv_rb;
    hdr.ik_rb = (uint32_t) lay.ik_rb;
    hdr.depth_pages = (uint64_t) (page_idx + 1u);
    hdr.root_key = root_key;
    hdr.page_key = page_key;
    hdr.parent_key = parent_key;
    uint64_t payload_b = 0;
    for (uint32_t j = 0; j < hdr.n_srcs; ++j) {
        const uint32_t pr = page_tokens / (uint32_t) geo.src_ratios[j];
        if (pr == 0 || (page_idx + 1u) * (uint64_t) pr > lay.src_rows[j]) return false;
        hdr.src_rows_per_page[j] = pr;
        payload_b += (uint64_t) pr * ((uint64_t) lay.ckv_rb + (uint64_t) lay.ik_rb);
    }
    hdr.payload_bytes = payload_b;
    const size_t total_b = kSlabHeaderBytes + (size_t) payload_b;
    if (!out_buf.ensure(total_b, kDirectAlign)) return false;
    uint8_t* pay = out_buf.ptr + kSlabHeaderBytes;
    size_t po = 0;
    for (uint32_t j = 0; j < hdr.n_srcs; ++j) {
        const size_t pr = hdr.src_rows_per_page[j];
        const size_t total_r = (size_t) lay.src_rows[j];
        const size_t pcb = pr * lay.ckv_rb;
        const size_t pib = pr * lay.ik_rb;
        const uint8_t* ckv_base = slot_data + lay.src_data_off[j];
        const uint8_t* ik_base = ckv_base + total_r * lay.ckv_rb;
        std::memcpy(pay + po, ckv_base + page_idx * pcb, pcb);
        po += pcb;
        std::memcpy(pay + po, ik_base + page_idx * pib, pib);
        po += pib;
    }
    hdr.payload_sha256 = Sha256::digest(pay, (size_t) payload_b);
    encode_slab_header_4k(hdr, out_buf.ptr);
    out_file_bytes = total_b;
    out_payload_bytes = payload_b;
    out_payload_sha256 = hdr.payload_sha256;
    return true;
}

// Extract one immutable radix page `p` from a validated DS4SLOT1/2 buffer into `out_file` (4 KiB header + payload).
inline bool build_slab_file_bytes(const uint8_t* slot_data, const ParsedSlotLayout& lay,
                                  const SlotIdentityGeo& geo, uint32_t page_tokens, size_t page_idx,
                                  const Hash32& root_key, const Hash32& parent_key, const Hash32& page_key,
                                  std::vector<uint8_t>& out_file, std::vector<uint8_t>* out_payload_copy = nullptr) {
    SlabHeader hdr;
    hdr.page_tokens = page_tokens;
    hdr.n_srcs = (uint32_t) geo.src_ratios.size();
    hdr.ckv_rb = (uint32_t) lay.ckv_rb;
    hdr.ik_rb = (uint32_t) lay.ik_rb;
    hdr.depth_pages = (uint64_t) (page_idx + 1u);
    hdr.root_key = root_key;
    hdr.page_key = page_key;
    hdr.parent_key = parent_key;
    uint64_t payload_b = 0;
    for (uint32_t j = 0; j < hdr.n_srcs; ++j) {
        const uint32_t pr = page_tokens / (uint32_t) geo.src_ratios[j];
        if (pr == 0 || (page_idx + 1u) * (uint64_t) pr > lay.src_rows[j]) return false;
        hdr.src_rows_per_page[j] = pr;
        payload_b += (uint64_t) pr * ((uint64_t) lay.ckv_rb + (uint64_t) lay.ik_rb);
    }
    hdr.payload_bytes = payload_b;
    out_file.resize(kSlabHeaderBytes + (size_t) payload_b);
    uint8_t* pay = out_file.data() + kSlabHeaderBytes;
    size_t po = 0;
    for (uint32_t j = 0; j < hdr.n_srcs; ++j) {
        const size_t pr = hdr.src_rows_per_page[j];
        const size_t total_r = (size_t) lay.src_rows[j];
        const size_t pcb = pr * lay.ckv_rb;
        const size_t pib = pr * lay.ik_rb;
        const uint8_t* ckv_base = slot_data + lay.src_data_off[j];
        const uint8_t* ik_base = ckv_base + total_r * lay.ckv_rb;
        std::memcpy(pay + po, ckv_base + page_idx * pcb, pcb);
        po += pcb;
        std::memcpy(pay + po, ik_base + page_idx * pib, pib);
        po += pib;
    }
    hdr.payload_sha256 = Sha256::digest(pay, (size_t) payload_b);
    encode_slab_header_4k(hdr, out_file.data());
    if (out_payload_copy != nullptr) {
        out_payload_copy->assign(pay, pay + payload_b);
    }
    return true;
}

struct TailHeader {
    uint64_t magic = kTailMagic;
    uint32_t format_version = kRadixFormatVersion;
    uint32_t page_tokens = 0;
    uint32_t n_pages = 0;
    uint32_t n_srcs = 0;
    uint32_t ckv_rb = 0;
    uint32_t ik_rb = 0;
    uint64_t slot_magic = 0;
    uint64_t n_pos = 0;
    uint64_t full_slot_bytes = 0;
    uint64_t prefix_hdr_bytes = 0;      // [0 .. srcs_off)
    uint64_t suffix_kv_bytes = 0;       // unshared suffix rows across all sources
    uint64_t trailer_section_bytes = 0; // [ck_off .. total_bytes)
    Hash32 root_key{};
    uint64_t src_total_rows[kMaxSrcs] = {};
    uint32_t src_rows_per_page[kMaxSrcs] = {};
};

inline constexpr size_t kTailFixedHeaderBytes =
    8 + 4 * 6 + 8 * 6 + 32 + sizeof(uint64_t) * kMaxSrcs + sizeof(uint32_t) * kMaxSrcs;

inline bool build_tail_file_bytes(const uint8_t* slot_data, const ParsedSlotLayout& lay,
                                  const SlotIdentityGeo& geo, uint32_t page_tokens,
                                  const Hash32& root_key, const std::vector<Hash32>& page_keys,
                                  std::vector<uint8_t>& out_tail) {
    TailHeader h;
    h.page_tokens = page_tokens;
    h.n_pages = (uint32_t) page_keys.size();
    h.n_srcs = (uint32_t) geo.src_ratios.size();
    h.ckv_rb = (uint32_t) lay.ckv_rb;
    h.ik_rb = (uint32_t) lay.ik_rb;
    h.slot_magic = lay.magic;
    h.n_pos = lay.n_pos;
    h.full_slot_bytes = lay.total_bytes;
    h.prefix_hdr_bytes = lay.srcs_off;
    h.trailer_section_bytes = lay.total_bytes - lay.ck_off;
    h.root_key = root_key;
    uint64_t sfx_kv_b = 0;
    for (uint32_t j = 0; j < h.n_srcs; ++j) {
        const uint32_t pr = page_tokens / (uint32_t) geo.src_ratios[j];
        const uint64_t pfx_r = (uint64_t) h.n_pages * pr;
        if (pfx_r > lay.src_rows[j]) return false;
        h.src_total_rows[j] = lay.src_rows[j];
        h.src_rows_per_page[j] = pr;
        sfx_kv_b += (lay.src_rows[j] - pfx_r) * ((uint64_t) lay.ckv_rb + (uint64_t) lay.ik_rb);
    }
    h.suffix_kv_bytes = sfx_kv_b;

    const size_t keys_b = (size_t) h.n_pages * 32u;
    const size_t total = kTailFixedHeaderBytes + keys_b + (size_t) h.prefix_hdr_bytes +
                         (size_t) h.suffix_kv_bytes + (size_t) h.trailer_section_bytes;
    out_tail.resize(total);
    size_t o = 0;
    auto put = [&](const void* s, size_t b) noexcept {
        if (b > 0) {
            std::memcpy(out_tail.data() + o, s, b);
            o += b;
        }
    };
    put(&h.magic, 8);
    put(&h.format_version, 4);
    put(&h.page_tokens, 4);
    put(&h.n_pages, 4);
    put(&h.n_srcs, 4);
    put(&h.ckv_rb, 4);
    put(&h.ik_rb, 4);
    put(&h.slot_magic, 8);
    put(&h.n_pos, 8);
    put(&h.full_slot_bytes, 8);
    put(&h.prefix_hdr_bytes, 8);
    put(&h.suffix_kv_bytes, 8);
    put(&h.trailer_section_bytes, 8);
    put(h.root_key.data(), 32);
    put(h.src_total_rows, sizeof(h.src_total_rows));
    put(h.src_rows_per_page, sizeof(h.src_rows_per_page));
    for (const Hash32& pk : page_keys) put(pk.data(), 32);
    put(slot_data, (size_t) h.prefix_hdr_bytes);
    for (uint32_t j = 0; j < h.n_srcs; ++j) {
        const size_t total_r = (size_t) h.src_total_rows[j];
        const size_t pfx_r = (size_t) h.n_pages * h.src_rows_per_page[j];
        const size_t sfx_r = total_r - pfx_r;
        const uint8_t* ckv_base = slot_data + lay.src_data_off[j];
        const uint8_t* ik_base = ckv_base + total_r * lay.ckv_rb;
        put(ckv_base + pfx_r * lay.ckv_rb, sfx_r * lay.ckv_rb);
        put(ik_base + pfx_r * lay.ik_rb, sfx_r * lay.ik_rb);
    }
    put(slot_data + lay.ck_off, (size_t) h.trailer_section_bytes);
    return o == total;
}

inline bool decode_tail_file(const uint8_t* raw, size_t raw_len, TailHeader& h,
                             std::vector<Hash32>& out_keys, size_t& out_payload_off) {
    h = TailHeader{};
    out_keys.clear();
    if (raw == nullptr || raw_len < kTailFixedHeaderBytes) return false;
    size_t o = 0;
    auto get = [&](void* d, size_t b) noexcept { std::memcpy(d, raw + o, b); o += b; };
    get(&h.magic, 8);
    get(&h.format_version, 4);
    get(&h.page_tokens, 4);
    get(&h.n_pages, 4);
    get(&h.n_srcs, 4);
    get(&h.ckv_rb, 4);
    get(&h.ik_rb, 4);
    get(&h.slot_magic, 8);
    get(&h.n_pos, 8);
    get(&h.full_slot_bytes, 8);
    get(&h.prefix_hdr_bytes, 8);
    get(&h.suffix_kv_bytes, 8);
    get(&h.trailer_section_bytes, 8);
    get(h.root_key.data(), 32);
    get(h.src_total_rows, sizeof(h.src_total_rows));
    get(h.src_rows_per_page, sizeof(h.src_rows_per_page));
    if (h.magic != kTailMagic || h.format_version != kRadixFormatVersion) return false;
    if (h.n_srcs == 0 || h.n_srcs > kMaxSrcs || h.page_tokens == 0 || h.ckv_rb == 0 || h.ik_rb == 0) return false;
    const size_t keys_b = (size_t) h.n_pages * 32u;
    if (raw_len < o + keys_b) return false;
    out_keys.resize(h.n_pages);
    for (uint32_t p = 0; p < h.n_pages; ++p) {
        std::memcpy(out_keys[p].data(), raw + o, 32);
        o += 32;
    }
    out_payload_off = o;
    return o + h.prefix_hdr_bytes + h.suffix_kv_bytes + h.trailer_section_bytes == raw_len;
}

// Reassemble bit-exact DS4SLOT1/2 into `dst` from `.tail` buffer + ordered slab payloads `slab_payloads[0..n_pages)`.
inline bool reassemble_radix_slot(const uint8_t* tail_raw, size_t tail_len,
                                  const std::vector<const uint8_t*>& slab_payloads,
                                  const std::vector<size_t>& slab_sizes,
                                  uint8_t* dst, size_t dst_cap, uint64_t& out_bytes, size_t& out_whole_len) {
    TailHeader h;
    std::vector<Hash32> keys;
    size_t pay_off = 0;
    if (!decode_tail_file(tail_raw, tail_len, h, keys, pay_off)) return false;
    if (slab_payloads.size() != h.n_pages || slab_sizes.size() != h.n_pages) return false;
    if (dst == nullptr || dst_cap < h.full_slot_bytes) return false;

    // 1. Header + tokens + live 43L rings/partial compressors
    std::memcpy(dst, tail_raw + pay_off, (size_t) h.prefix_hdr_bytes);
    size_t dst_off = (size_t) h.prefix_hdr_bytes;
    size_t sfx_off = pay_off + (size_t) h.prefix_hdr_bytes;

    // Precompute source offsets inside dst & inside each slab payload
    std::array<size_t, kMaxSrcs> dst_src_ckv{}, dst_src_ik{}, slab_src_ckv_off{}, slab_src_ik_off{};
    size_t expect_slab_bytes = 0;
    for (uint32_t j = 0; j < h.n_srcs; ++j) {
        const uint64_t rows = h.src_total_rows[j];
        std::memcpy(dst + dst_off, &rows, 8);
        dst_off += 8;
        dst_src_ckv[j] = dst_off;
        dst_src_ik[j] = dst_off + (size_t) rows * h.ckv_rb;
        dst_off += (size_t) rows * ((size_t) h.ckv_rb + (size_t) h.ik_rb);

        slab_src_ckv_off[j] = expect_slab_bytes;
        expect_slab_bytes += (size_t) h.src_rows_per_page[j] * h.ckv_rb;
        slab_src_ik_off[j] = expect_slab_bytes;
        expect_slab_bytes += (size_t) h.src_rows_per_page[j] * h.ik_rb;
    }

    // 2. Scatter immutable radix page slabs into exact [0 .. pfx_r) positions
    for (uint32_t p = 0; p < h.n_pages; ++p) {
        if (slab_payloads[p] == nullptr || slab_sizes[p] != expect_slab_bytes) return false;
        const uint8_t* sp = slab_payloads[p];
        for (uint32_t j = 0; j < h.n_srcs; ++j) {
            const size_t pcb = (size_t) h.src_rows_per_page[j] * h.ckv_rb;
            const size_t pib = (size_t) h.src_rows_per_page[j] * h.ik_rb;
            std::memcpy(dst + dst_src_ckv[j] + (size_t) p * pcb, sp + slab_src_ckv_off[j], pcb);
            std::memcpy(dst + dst_src_ik[j] + (size_t) p * pib, sp + slab_src_ik_off[j], pib);
        }
    }

    // 3. Copy unshared suffix rows [pfx_r .. total_r) from .tail
    for (uint32_t j = 0; j < h.n_srcs; ++j) {
        const size_t pfx_r = (size_t) h.n_pages * h.src_rows_per_page[j];
        const size_t sfx_r = (size_t) h.src_total_rows[j] - pfx_r;
        const size_t scb = sfx_r * h.ckv_rb;
        const size_t sib = sfx_r * h.ik_rb;
        if (scb > 0) {
            std::memcpy(dst + dst_src_ckv[j] + pfx_r * h.ckv_rb, tail_raw + sfx_off, scb);
            sfx_off += scb;
        }
        if (sib > 0) {
            std::memcpy(dst + dst_src_ik[j] + pfx_r * h.ik_rb, tail_raw + sfx_off, sib);
            sfx_off += sib;
        }
    }

    // 4. Copy checkpoints + optional pics + trailing magic verbatim
    const size_t tr_off = pay_off + (size_t) h.prefix_hdr_bytes + (size_t) h.suffix_kv_bytes;
    if (sfx_off != tr_off || dst_off + h.trailer_section_bytes != h.full_slot_bytes) return false;
    std::memcpy(dst + dst_off, tail_raw + tr_off, (size_t) h.trailer_section_bytes);

    out_bytes = h.full_slot_bytes;
    out_whole_len = (size_t) h.n_pos;
    return true;
}

// ---- Cut-Point SWA Ring Snapshot (rcut-<hex>.snap) ----

struct CutpointHeader {
    uint64_t magic = kCutMagic;
    uint32_t format_version = kRadixFormatVersion;
    uint32_t page_tokens = 0;
    uint32_t depth_pages = 0;
    uint32_t n_srcs = 0;
    uint32_t ckv_rb = 0;
    uint32_t ik_rb = 0;
    uint64_t cut_pos = 0;
    uint64_t identity_bytes = 0;
    uint64_t layers_section_bytes = 0;   // exact DS4SLOT1 Section (2): [8B wb][wb B][8B cn][2*cn*4 B] x L
    uint64_t full_slot_bytes = 0;        // exact byte size of synthesized DS4SLOT1 blob at cut_pos
    Hash32 root_key{};
    Hash32 leaf_page_key{};
    uint32_t src_rows_per_page[kMaxSrcs] = {};
};

inline constexpr size_t kCutFixedHeaderBytes =
    8 + 4 * 6 + 8 * 4 + 32 * 2 + sizeof(uint32_t) * kMaxSrcs;

// Extract exact Section (2) bytes (with [8B wb][wb][8B cn][comp] headers) either from live slot tail
// (if `ckpt_idx < 0`) or from checkpoint `lay.checkpoints[ckpt_idx]`.
inline bool build_cutpoint_file_bytes(const uint8_t* slot_data, const ParsedSlotLayout& lay,
                                      const SlotIdentityGeo& geo, const std::string& identity,
                                      uint32_t page_tokens, size_t depth_pages, int ckpt_idx,
                                      const Hash32& root_key, const std::vector<Hash32>& page_keys,
                                      std::vector<uint8_t>& out_cut, uint64_t* out_synth_slot_bytes = nullptr) {
    if (depth_pages == 0 || depth_pages > page_keys.size()) return false;
    const uint64_t cut_pos = (uint64_t) depth_pages * page_tokens;
    if (cut_pos > lay.n_pos) return false;

    const size_t layers_sec_b = lay.srcs_off - lay.layers_off;
    CutpointHeader h;
    h.page_tokens = page_tokens;
    h.depth_pages = (uint32_t) depth_pages;
    h.n_srcs = (uint32_t) geo.src_ratios.size();
    h.ckv_rb = (uint32_t) lay.ckv_rb;
    h.ik_rb = (uint32_t) lay.ik_rb;
    h.cut_pos = cut_pos;
    h.identity_bytes = identity.size();
    h.layers_section_bytes = layers_sec_b;
    h.root_key = root_key;
    h.leaf_page_key = page_keys[depth_pages - 1u];

    uint64_t kv_sec_b = 0;
    for (uint32_t j = 0; j < h.n_srcs; ++j) {
        const uint32_t pr = page_tokens / (uint32_t) geo.src_ratios[j];
        h.src_rows_per_page[j] = pr;
        kv_sec_b += 8u + (uint64_t) depth_pages * pr * ((uint64_t) lay.ckv_rb + (uint64_t) lay.ik_rb);
    }
    // Synthesized DS4SLOT1 size: magic(8) + il(8) + id + n(8) + toks(4*cut_pos) + layers_sec + kv_sec + nc=0(8) + magic(8)
    h.full_slot_bytes = 8u + 8u + identity.size() + 8u + cut_pos * 4u + layers_sec_b + kv_sec_b + 8u + 8u;
    if (out_synth_slot_bytes) *out_synth_slot_bytes = h.full_slot_bytes;

    const size_t keys_b = depth_pages * 32u;
    const size_t toks_b = (size_t) cut_pos * 4u;
    const size_t total = kCutFixedHeaderBytes + keys_b + identity.size() + toks_b + layers_sec_b;
    out_cut.resize(total);
    size_t o = 0;
    auto put = [&](const void* s, size_t b) noexcept {
        if (b > 0) {
            std::memcpy(out_cut.data() + o, s, b);
            o += b;
        }
    };
    put(&h.magic, 8);
    put(&h.format_version, 4);
    put(&h.page_tokens, 4);
    put(&h.depth_pages, 4);
    put(&h.n_srcs, 4);
    put(&h.ckv_rb, 4);
    put(&h.ik_rb, 4);
    put(&h.cut_pos, 8);
    put(&h.identity_bytes, 8);
    put(&h.layers_section_bytes, 8);
    put(&h.full_slot_bytes, 8);
    put(h.root_key.data(), 32);
    put(h.leaf_page_key.data(), 32);
    put(h.src_rows_per_page, sizeof(h.src_rows_per_page));
    for (size_t p = 0; p < depth_pages; ++p) put(page_keys[p].data(), 32);
    put(identity.data(), identity.size());
    put(slot_data + lay.toks_off, toks_b);

    if (ckpt_idx < 0) {
        // Exact end of conversation at cut_pos: Section (2) is already verbatim in slot_data!
        put(slot_data + lay.layers_off, layers_sec_b);
    } else {
        if ((size_t) ckpt_idx >= lay.checkpoints.size()) return false;
        const ParsedCheckpoint& ck = lay.checkpoints[(size_t) ckpt_idx];
        if ((uint64_t) ck.pos != cut_pos) return false;
        size_t cp = ck.payload_off;
        for (const ParsedLayerSpan& ls : lay.layers) {
            const uint64_t wb = ls.wb;
            const uint64_t cn = ls.cn;
            put(&wb, 8);
            put(slot_data + cp, ls.wb);
            cp += ls.wb;
            put(&cn, 8);
            if (ls.comp_bytes > 0) {
                put(slot_data + cp, ls.comp_bytes);
                cp += ls.comp_bytes;
            }
        }
    }
    return o == total;
}

inline bool decode_cutpoint_file(const uint8_t* raw, size_t raw_len, CutpointHeader& h,
                                 std::vector<Hash32>& out_keys, std::string& out_identity,
                                 std::vector<int32_t>& out_tokens, size_t& out_layers_off) {
    h = CutpointHeader{};
    out_keys.clear();
    out_identity.clear();
    out_tokens.clear();
    if (raw == nullptr || raw_len < kCutFixedHeaderBytes) return false;
    size_t o = 0;
    auto get = [&](void* d, size_t b) noexcept { std::memcpy(d, raw + o, b); o += b; };
    get(&h.magic, 8);
    get(&h.format_version, 4);
    get(&h.page_tokens, 4);
    get(&h.depth_pages, 4);
    get(&h.n_srcs, 4);
    get(&h.ckv_rb, 4);
    get(&h.ik_rb, 4);
    get(&h.cut_pos, 8);
    get(&h.identity_bytes, 8);
    get(&h.layers_section_bytes, 8);
    get(&h.full_slot_bytes, 8);
    get(h.root_key.data(), 32);
    get(h.leaf_page_key.data(), 32);
    get(h.src_rows_per_page, sizeof(h.src_rows_per_page));
    if (h.magic != kCutMagic || h.format_version != kRadixFormatVersion) return false;
    if (h.depth_pages == 0 || h.n_srcs == 0 || h.n_srcs > kMaxSrcs || h.page_tokens == 0) return false;
    if (h.cut_pos != (uint64_t) h.depth_pages * h.page_tokens || h.identity_bytes == 0 || h.identity_bytes > (1u << 20)) return false;

    const size_t keys_b = (size_t) h.depth_pages * 32u;
    const size_t toks_b = (size_t) h.cut_pos * 4u;
    if (o + keys_b + h.identity_bytes + toks_b + h.layers_section_bytes != raw_len) return false;

    out_keys.resize(h.depth_pages);
    for (uint32_t p = 0; p < h.depth_pages; ++p) {
        std::memcpy(out_keys[p].data(), raw + o, 32);
        o += 32;
    }
    if (out_keys.back() != h.leaf_page_key) return false;
    out_identity.assign(reinterpret_cast<const char*>(raw + o), (size_t) h.identity_bytes);
    o += (size_t) h.identity_bytes;
    out_tokens.resize((size_t) h.cut_pos);
    std::memcpy(out_tokens.data(), raw + o, toks_b);
    o += toks_b;
    out_layers_off = o;
    return true;
}

// Synthesize a 100% valid, 0-ULP bit-exact DS4SLOT1 blob at `h.cut_pos` from `rcut-*.snap` + ancestor slabs!
inline bool synthesize_cutpoint_slot(const uint8_t* cut_raw, size_t cut_len,
                                     const std::vector<const uint8_t*>& slab_payloads,
                                     const std::vector<size_t>& slab_sizes,
                                     uint8_t* dst, size_t dst_cap, uint64_t& out_bytes, size_t& out_whole_len) {
    CutpointHeader h;
    std::vector<Hash32> keys;
    std::string id;
    std::vector<int32_t> toks;
    size_t lay_off = 0;
    if (!decode_cutpoint_file(cut_raw, cut_len, h, keys, id, toks, lay_off)) return false;
    if (slab_payloads.size() != h.depth_pages || slab_sizes.size() != h.depth_pages) return false;
    if (dst == nullptr || dst_cap < h.full_slot_bytes) return false;

    size_t o = 0;
    auto put = [&](const void* s, size_t b) noexcept {
        if (b > 0) {
            std::memcpy(dst + o, s, b);
            o += b;
        }
    };
    const uint64_t magic = kSlotMagicV1;
    const uint64_t il = id.size();
    const uint64_t n = h.cut_pos;
    put(&magic, 8);
    put(&il, 8);
    put(id.data(), id.size());
    put(&n, 8);
    put(toks.data(), toks.size() * 4u);
    put(cut_raw + lay_off, (size_t) h.layers_section_bytes);

    std::array<size_t, kMaxSrcs> dst_src_ckv{}, dst_src_ik{}, slab_src_ckv_off{}, slab_src_ik_off{};
    size_t expect_slab_bytes = 0;
    for (uint32_t j = 0; j < h.n_srcs; ++j) {
        const uint64_t rows = (uint64_t) h.depth_pages * h.src_rows_per_page[j];
        put(&rows, 8);
        dst_src_ckv[j] = o;
        dst_src_ik[j] = o + (size_t) rows * h.ckv_rb;
        o += (size_t) rows * ((size_t) h.ckv_rb + (size_t) h.ik_rb);

        slab_src_ckv_off[j] = expect_slab_bytes;
        expect_slab_bytes += (size_t) h.src_rows_per_page[j] * h.ckv_rb;
        slab_src_ik_off[j] = expect_slab_bytes;
        expect_slab_bytes += (size_t) h.src_rows_per_page[j] * h.ik_rb;
    }

    for (uint32_t p = 0; p < h.depth_pages; ++p) {
        if (slab_payloads[p] == nullptr || slab_sizes[p] != expect_slab_bytes) return false;
        const uint8_t* sp = slab_payloads[p];
        for (uint32_t j = 0; j < h.n_srcs; ++j) {
            const size_t pcb = (size_t) h.src_rows_per_page[j] * h.ckv_rb;
            const size_t pib = (size_t) h.src_rows_per_page[j] * h.ik_rb;
            std::memcpy(dst + dst_src_ckv[j] + (size_t) p * pcb, sp + slab_src_ckv_off[j], pcb);
            std::memcpy(dst + dst_src_ik[j] + (size_t) p * pib, sp + slab_src_ik_off[j], pib);
        }
    }

    const uint64_t nc = 0;
    put(&nc, 8);
    put(&magic, 8);
    if (o != h.full_slot_bytes) return false;
    out_bytes = h.full_slot_bytes;
    out_whole_len = (size_t) h.cut_pos;
    return true;
}

// 4 KiB-aligned immutable slab payload holder (zero zero-fill, zero-bounce O_DIRECT DMA target).
struct AlignedSlab {
    AlignedBuf buf;
    size_t sz = 0;

    bool allocate(size_t bytes) noexcept {
        if (!buf.ensure(bytes, kDirectAlign)) return false;
        sz = bytes;
        return true;
    }
    uint8_t* data() noexcept { return buf.ptr; }
    const uint8_t* data() const noexcept { return buf.ptr; }
    size_t size() const noexcept { return sz; }
    bool empty() const noexcept { return sz == 0 || buf.ptr == nullptr; }
};

// ---- Bounded In-Memory LRU Cache for Hot Immutable Radix Slabs ----
// Eliminates redundant NVMe reads of shared prefix slabs across 96+ concurrent cold-restarting conversations.
class SlabRamCache {
public:
    explicit SlabRamCache(uint64_t cap_bytes = 0) : cap_bytes_(cap_bytes) {}

    void configure(uint64_t cap_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        cap_bytes_ = cap_bytes;
        evict_locked();
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        lru_.clear();
        map_.clear();
        cur_bytes_ = 0;
    }

    uint64_t bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cur_bytes_;
    }

    std::shared_ptr<const AlignedSlab> get(const Hash32& key) {
        std::lock_guard<std::mutex> lk(mu_);
        if (cap_bytes_ == 0) return nullptr;
        auto it = map_.find(key);
        if (it == map_.end()) return nullptr;
        lru_.splice(lru_.begin(), lru_, it->second);
        return it->second->payload;
    }

    void put(const Hash32& key, std::shared_ptr<const AlignedSlab> payload) {
        std::lock_guard<std::mutex> lk(mu_);
        if (cap_bytes_ == 0 || !payload || payload->empty() || payload->size() > cap_bytes_) return;
        auto it = map_.find(key);
        if (it != map_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            return;
        }
        cur_bytes_ += payload->size();
        lru_.push_front({key, std::move(payload)});
        map_[key] = lru_.begin();
        evict_locked();
    }

    void erase(const Hash32& key) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) return;
        cur_bytes_ = cur_bytes_ >= it->second->payload->size() ? (cur_bytes_ - it->second->payload->size()) : 0u;
        lru_.erase(it->second);
        map_.erase(it);
    }

private:
    struct Node {
        Hash32 key;
        std::shared_ptr<const AlignedSlab> payload;
    };

    void evict_locked() {
        while (cur_bytes_ > cap_bytes_ && !lru_.empty()) {
            const auto& back = lru_.back();
            cur_bytes_ = cur_bytes_ >= back.payload->size() ? (cur_bytes_ - back.payload->size()) : 0u;
            map_.erase(back.key);
            lru_.pop_back();
        }
    }

    mutable std::mutex mu_;
    uint64_t cap_bytes_ = 0;
    uint64_t cur_bytes_ = 0;
    std::list<Node> lru_;
    std::unordered_map<Hash32, std::list<Node>::iterator, Hash32Hasher> map_;
};

}   // namespace strata::ds4::s67
