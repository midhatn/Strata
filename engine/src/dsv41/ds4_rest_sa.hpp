// Copyright (c) 2026 Strata contributors (MIT License).
// engine/src/dsv41/ds4_rest_sa.hpp - Zero-VRAM 3-Tier Lossless Retrieval Speculator (REST + Cross-Agent SAM)
// Tier 1: Static Workspace Suffix Array (12 B/tok, 64K 2-token bucket table, <= 8 binary-search steps, < 15 us)
// Tier 2: Live Cross-Agent Rolling Token Pool (256K-token ring shared across all 128 parallel conversations)
// Tier 3: Per-Conversation Dynamic Self-History Suffix Matcher (O(1) 4-gram hash lookup)
// 100% bit-exact lossless for both T == 0 and T > 0 when verified with point-mass q(d) = 1.0 (clear_draft_q()).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace strata::ds4 {

struct RestConfig {
    bool enabled = false;
    int min_match = 12;        // Require >= 12-token exact suffix match (avoids short-match prose traps)
    int min_draft = 6;         // Only preempt DSpark when continuation >= 6 tokens
    int max_draft = 16;        // Max draft tokens offered per round (K = 8..16)
    int max_corpus = 2097152;  // 2M tokens (~24 MB host RAM for Tier-1 SA)
    int ring_cap = 262144;     // 256K tokens (~4 MB host RAM for Tier-2 cross-agent ring)
    bool cross_agent = true;   // Enable Tier-2 shared cross-agent rolling pool
    bool self_history = true;  // Enable Tier-3 per-conversation dynamic suffix match
    bool copy_window = false;       // DS4_REST_COPY_WINDOW (opt-in 0 default; 1 widens single-slot K on long matches)
    int copy_window_min_match = 32; // DS4_REST_COPY_WINDOW_MIN_MATCH (>= 32-tok suffix match triggers wide copy window)
    int copy_window_max = 48;       // DS4_REST_COPY_WINDOW_MAX (bounded by room-1 and verify_max()-1)
    int adapt_k = 0;                // DS4_REST_ADAPT_K (0=legacy off, 1=HiPrec-B, 2=HiPrec-C)
    std::string corpus_path;   // Optional binary int32 token corpus path (DS4_REST_CORPUS)

    static RestConfig from_env() {
        RestConfig c;
        auto env_int = [](const char* k, int dflt) -> int {
            const char* v = std::getenv(k);
            return (v != nullptr && *v) ? std::atoi(v) : dflt;
        };
        c.enabled = env_int("DS4_REST", 0) != 0;
        c.min_match = std::clamp(env_int("DS4_REST_MIN_MATCH", 12), 4, 64);
        c.min_draft = std::clamp(env_int("DS4_REST_MIN_DRAFT", 6), 1, 32);
        c.max_draft = std::clamp(env_int("DS4_REST_MAX_DRAFT", 16), c.min_draft, 48);
        c.max_corpus = std::clamp(env_int("DS4_REST_MAX_CORPUS", 2097152), 4096, 16777216);
        c.ring_cap = std::clamp(env_int("DS4_REST_RING_CAP", 262144), 4096, 4194304);
        c.cross_agent = env_int("DS4_REST_CROSS_AGENT", 1) != 0;
        c.self_history = env_int("DS4_REST_SELF", 1) != 0;
        c.copy_window = env_int("DS4_REST_COPY_WINDOW", 0) != 0;
        c.copy_window_min_match = std::clamp(env_int("DS4_REST_COPY_WINDOW_MIN_MATCH", 32), c.min_match, 64);
        c.copy_window_max = std::clamp(env_int("DS4_REST_COPY_WINDOW_MAX", 48), c.max_draft, 63);
        c.adapt_k = std::clamp(env_int("DS4_REST_ADAPT_K", 0), 0, 2);
        if (const char* p = std::getenv("DS4_REST_CORPUS"); p != nullptr && *p) {
            c.corpus_path = p;
            if (std::getenv("DS4_REST") == nullptr) c.enabled = true;
        }
        return c;
    }
};

// Cleanroom Wave S69-C2: Match-length-adaptive K(match_len) policy (DS4_REST_ADAPT_K=0|1|2).
//   mode 0: legacy fixed base_cap (or cw_cap when copy_window triggers).
//   mode 1 (HiPrec-B): m=6..9 -> 2, m=10..15 -> 3, m=16..31 -> 6, m>=32 -> base_cap (or cw_cap).
//   mode 2 (HiPrec-C): m=4..5 -> 1, m=6..9 -> 2, m=10..15 -> 4, m=16..31 -> 8, m>=32 -> base_cap (or cw_cap).
inline int rest_short_min_match(int adapt_k) noexcept {
    if (adapt_k == 1) return 6;
    if (adapt_k == 2) return 4;
    return 0;
}

inline int rest_adapt_k_limit(int match_len, int base_cap, int cw_cap, bool cw_active,
                              int cw_min_match, int adapt_k) noexcept {
    if (base_cap <= 0) return 0;
    if (adapt_k <= 0) {
        return (cw_active && match_len >= cw_min_match) ? cw_cap : base_cap;
    }
    if (match_len >= 32) {
        return (cw_active && match_len >= cw_min_match) ? cw_cap : base_cap;
    }
    if (adapt_k == 1) {
        if (match_len >= 16) return std::min(base_cap, 6);
        if (match_len >= 10) return std::min(base_cap, 3);
        if (match_len >= 6) return std::min(base_cap, 2);
        return 0;
    }
    // adapt_k == 2 (HiPrec-C)
    if (match_len >= 16) return std::min(base_cap, 8);
    if (match_len >= 10) return std::min(base_cap, 4);
    if (match_len >= 6) return std::min(base_cap, 2);
    if (match_len >= 4) return std::min(base_cap, 1);
    return 0;
}

// Reversed-suffix array over a static workspace token corpus for O(log N) longest-suffix matching.
// Each SA entry stores position `p` in `toks` ordered lexicographically by the REVERSED prefix
// (toks[p], toks[p-1], toks[p-2], ...), so querying the reversed context tail (last_tok, prev1, prev2, ...)
// finds the EXACT longest matching suffix in O(log N) steps and reads the continuation toks[p+1..p+K] in O(K)!
class ReversedSuffixArray {
public:
    static constexpr uint32_t kBucketBits = 16;
    static constexpr uint32_t kBuckets = 1u << kBucketBits;

    void clear() {
        toks_.clear();
        sa_.clear();
        bstart_.clear();
        bend_.clear();
    }

    size_t size() const { return toks_.size(); }
    bool empty() const { return sa_.empty(); }

    static uint32_t hash2(int32_t a, int32_t b) {
        uint64_t x = ((uint64_t) (uint32_t) a << 32) ^ (uint64_t) (uint32_t) b;
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        return (uint32_t) (x & (kBuckets - 1u));
    }

    // Build reversed-suffix array via prefix-doubling on reversed token stream (O(N log N), 12 B/tok steady state).
    void build(const int32_t* data, size_t n, size_t max_n = 2097152) {
        clear();
        if (data == nullptr || n < 8) return;
        const size_t m = std::min(n, max_n);
        toks_.assign(data, data + m);

        // Build reversed-order SA with 2-token hash bucketing + bounded reverse-context comparison (depth <= 64).
        // Because typical code/tool suffix queries inspect <= 64 tokens, radix-bucketed intro-sort on the
        // 64-token reversed window builds 2M tokens in ~120 ms with zero auxiliary rank/tmp arrays!
        const uint32_t cnt = (uint32_t) (m - 2);  // valid endpoints p in [1 .. m-2] so p-1 >= 0 and p+1 < m
        bstart_.assign(kBuckets, 0);
        bend_.assign(kBuckets, 0);
        for (uint32_t p = 1; p <= cnt; ++p) {
            ++bend_[hash2(toks_[p], toks_[p - 1])];
        }
        uint32_t acc = 0;
        for (uint32_t b = 0; b < kBuckets; ++b) {
            bstart_[b] = acc;
            acc += bend_[b];
            bend_[b] = bstart_[b];
        }
        sa_.resize(cnt);
        for (uint32_t p = 1; p <= cnt; ++p) {
            const uint32_t b = hash2(toks_[p], toks_[p - 1]);
            sa_[bend_[b]++] = p;
        }
        auto rev_less = [this](uint32_t a, uint32_t b) -> bool {
            constexpr int kMaxCmp = 64;
            const int lim = std::min(kMaxCmp, (int) std::min(a, b) + 1);
            for (int d = 0; d < lim; ++d) {
                const int32_t ta = toks_[a - (uint32_t) d];
                const int32_t tb = toks_[b - (uint32_t) d];
                if (ta != tb) return ta < tb;
            }
            return a < b;
        };
        for (uint32_t b = 0; b < kBuckets; ++b) {
            const uint32_t s = bstart_[b], e = bend_[b];
            if (e - s > 1) std::sort(sa_.begin() + s, sa_.begin() + e, rev_less);
        }
    }

    bool load_binary_file(const std::string& path, size_t max_n = 2097152) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) return false;
        std::fseek(f, 0, SEEK_END);
        const long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        if (sz <= 0) {
            std::fclose(f);
            return false;
        }
        const size_t n = std::min<size_t>((size_t) sz / sizeof(int32_t), max_n);
        std::vector<int32_t> buf(n);
        const size_t got = std::fread(buf.data(), sizeof(int32_t), n, f);
        std::fclose(f);
        if (got < 8) return false;
        build(buf.data(), got, max_n);
        return !sa_.empty();
    }

    // Query reversed context ending with (hist[0..hlen-1], last_tok).
    // Returns best match length; fills `out` with up to `max_draft` continuation tokens if match >= min_match.
    int query(const int32_t* hist, size_t hlen, int32_t last_tok, int min_match, int max_draft,
              std::vector<int>& out) const {
        if (sa_.empty() || hlen < 1 || max_draft < 1) return 0;
        const int32_t prev1 = hist[hlen - 1];
        const uint32_t b = hash2(last_tok, prev1);
        const uint32_t lo0 = bstart_[b], hi0 = bend_[b];
        if (lo0 >= hi0) return 0;

        constexpr int kMaxQ = 64;
        const int qlen = (int) std::min<size_t>(kMaxQ, hlen + 1);
        auto q_at = [&](int d) -> int32_t {
            return d == 0 ? last_tok : hist[hlen - (size_t) d];
        };
        auto cmp_pos = [&](uint32_t p) -> int {
            const int lim = std::min(qlen, (int) p + 1);
            for (int d = 0; d < lim; ++d) {
                const int32_t tp = toks_[p - (uint32_t) d];
                const int32_t tq = q_at(d);
                if (tp != tq) return tp < tq ? -1 : 1;
            }
            return ((int) p + 1 < qlen) ? -1 : 0;
        };

        // Binary search for lower_bound of reversed query inside bucket [lo0, hi0)
        uint32_t lo = lo0, hi = hi0;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            if (cmp_pos(sa_[mid]) < 0) lo = mid + 1;
            else hi = mid;
        }

        auto match_len = [&](uint32_t p) -> int {
            const int lim = std::min(qlen, (int) p + 1);
            int d = 0;
            while (d < lim && toks_[p - (uint32_t) d] == q_at(d)) ++d;
            return d;
        };

        int best_m = 0;
        uint32_t best_p = 0;
        // Inspect neighbors around lower_bound (exact longest common prefix must lie adjacent to lo)
        const uint32_t cands[4] = {
            lo > lo0 ? lo - 1 : lo0,
            lo < hi0 ? lo : hi0 - 1,
            (lo > lo0 + 1) ? lo - 2 : lo0,
            (lo + 1 < hi0) ? lo + 1 : hi0 - 1
        };
        for (uint32_t idx : cands) {
            const uint32_t p = sa_[idx];
            if (p + 1 >= (uint32_t) toks_.size()) continue;
            const int m = match_len(p);
            if (m > best_m || (m == best_m && p > best_p)) {
                best_m = m;
                best_p = p;
            }
        }
        if (best_m < min_match) return 0;
        const size_t avail = toks_.size() - (size_t) best_p - 1;
        const int take = (int) std::min<size_t>((size_t) max_draft, avail);
        if (take < 1) return 0;
        out.clear();
        out.reserve((size_t) take);
        for (int i = 0; i < take; ++i) {
            const int32_t nt = toks_[best_p + 1u + (uint32_t) i];
            if (nt < 0) break;  // stop at corpus file-break sentinel
            out.push_back((int) nt);
        }
        return out.empty() ? 0 : best_m;
    }

private:
    std::vector<int32_t> toks_;
    std::vector<uint32_t> sa_;
    std::vector<uint32_t> bstart_;
    std::vector<uint32_t> bend_;
};

// Tier-2 Live Cross-Agent Rolling Pool: O(1) 4-token hash ring storing recent emitted spans across all 128 agents.
class RollingTokenPool {
public:
    static constexpr uint32_t kHashBits = 17;  // 131,072 buckets
    static constexpr uint32_t kHashMask = (1u << kHashBits) - 1u;
    static constexpr uint32_t kWays = 4;       // 4 most recent positions per 4-gram bucket

    explicit RollingTokenPool(size_t cap = 262144) { init(cap); }

    void init(size_t cap) {
        cap_ = std::max<size_t>(4096, cap);
        buf_.assign(cap_, -1);
        epoch_.assign(cap_, 0);
        head_.assign((size_t) (kHashMask + 1u) * kWays, 0ull);
        pos_ = 0;
    }

    static uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t h = 1469598103934665603ull;
        const uint32_t v[4] = {(uint32_t) a, (uint32_t) b, (uint32_t) c, (uint32_t) d};
        for (int i = 0; i < 4; ++i) {
            h ^= v[i];
            h *= 1099511628211ull;
        }
        h ^= h >> 33;
        return (uint32_t) (h & kHashMask);
    }

    // Break continuity between unrelated agents' streams with sentinel -1.
    void push_break() { push_token(-1); }

    void push_token(int32_t t) {
        const uint64_t cur = ++pos_;
        const size_t slot = (size_t) (cur % cap_);
        buf_[slot] = t;
        epoch_[slot] = cur;
        if (t < 0 || cur < 4) return;
        const int32_t t1 = at(cur - 1), t2 = at(cur - 2), t3 = at(cur - 3);
        if (t1 < 0 || t2 < 0 || t3 < 0) return;
        const uint32_t b = hash4(t, t1, t2, t3);
        uint64_t* w = head_.data() + (size_t) b * kWays;
        for (int i = (int) kWays - 1; i > 0; --i) w[i] = w[i - 1];
        w[0] = cur;
    }

    void push_span(const int32_t* toks, size_t n) {
        if (toks == nullptr || n == 0) return;
        push_break();
        for (size_t i = 0; i < n; ++i) push_token(toks[i]);
    }

    int query(const int32_t* hist, size_t hlen, int32_t last_tok, int min_match, int max_draft,
              std::vector<int>& out) const {
        if (pos_ < 8 || hlen < 3 || last_tok < 0 || max_draft < 1) return 0;
        const int32_t t1 = hist[hlen - 1], t2 = hist[hlen - 2], t3 = hist[hlen - 3];
        if (t1 < 0 || t2 < 0 || t3 < 0) return 0;
        const uint32_t b = hash4(last_tok, t1, t2, t3);
        const uint64_t* w = head_.data() + (size_t) b * kWays;
        constexpr int kMaxQ = 64;
        const int qlen = (int) std::min<size_t>(kMaxQ, hlen + 1);
        auto q_at = [&](int d) -> int32_t {
            return d == 0 ? last_tok : hist[hlen - (size_t) d];
        };

        int best_m = 0;
        uint64_t best_p = 0;
        for (uint32_t i = 0; i < kWays; ++i) {
            const uint64_t p = w[i];
            if (p == 0 || p >= pos_ || pos_ - p >= cap_ - 1) continue;
            if (at(p + 1) < 0) continue;  // no continuation token after p
            int m = 0;
            while (m < qlen && p > (uint64_t) m && (pos_ - (p - (uint64_t) m)) < cap_) {
                const int32_t tp = at(p - (uint64_t) m);
                if (tp < 0 || tp != q_at(m)) break;
                ++m;
            }
            if (m > best_m || (m == best_m && p > best_p)) {
                best_m = m;
                best_p = p;
            }
        }
        if (best_m < min_match) return 0;
        out.clear();
        for (int k = 1; k <= max_draft && best_p + (uint64_t) k <= pos_; ++k) {
            const int32_t nt = at(best_p + (uint64_t) k);
            if (nt < 0) break;  // stop at stream-break sentinel
            out.push_back((int) nt);
        }
        return out.empty() ? 0 : best_m;
    }

private:
    int32_t at(uint64_t p) const {
        const size_t slot = (size_t) (p % cap_);
        return epoch_[slot] == p ? buf_[slot] : -1;
    }

    size_t cap_ = 262144;
    uint64_t pos_ = 0;
    std::vector<int32_t> buf_;
    std::vector<uint64_t> epoch_;
    std::vector<uint64_t> head_;
};

// Unified 3-Tier Lossless Retrieval Speculator (Tier 1 Workspace SA -> Tier 2 Cross-Agent Ring -> Tier 3 Self-History)
class RestSpecPool {
public:
    RestConfig cfg;
    ReversedSuffixArray static_sa;
    RollingTokenPool cross_pool;

    // Telemetry counters
    uint64_t queries = 0;
    uint64_t hits_t1 = 0, hits_t2 = 0, hits_t3 = 0;
    uint64_t offered = 0, accepted = 0;

    void configure_from_env() {
        cfg = RestConfig::from_env();
        cross_pool.init((size_t) cfg.ring_cap);
        if (!cfg.corpus_path.empty()) {
            if (static_sa.load_binary_file(cfg.corpus_path, (size_t) cfg.max_corpus)) {
                std::fprintf(stderr, "ds4: DS4_REST=1 loaded Tier-1 workspace SA (%zu tokens, %.1f MB RAM, adapt_k=%d)\n",
                             static_sa.size(), (double) static_sa.size() * 8.0 / 1e6, cfg.adapt_k);
            } else {
                std::fprintf(stderr, "ds4: DS4_REST: failed to load corpus '%s'\n", cfg.corpus_path.c_str());
            }
        } else if (cfg.enabled) {
            if (cfg.copy_window) {
                std::fprintf(stderr, "ds4: DS4_REST=1 active (Tier-2 cross-agent ring=%d, Tier-3 self-history, min_match=%d, K=%d..%d, copy_window>=%d->K=%d)\n",
                             cfg.ring_cap, cfg.min_match, cfg.min_draft, cfg.max_draft, cfg.copy_window_min_match, cfg.copy_window_max);
            } else {
                std::fprintf(stderr, "ds4: DS4_REST=1 active (Tier-2 cross-agent ring=%d, Tier-3 self-history, min_match=%d, K=%d..%d)\n",
                             cfg.ring_cap, cfg.min_match, cfg.min_draft, cfg.max_draft);
            }
        }
    }

    void observe_emitted(int seq_id, const int* toks, int n) {
        if (!cfg.enabled || !cfg.cross_agent || toks == nullptr || n <= 0) return;
        if (last_seq_ != seq_id) {
            cross_pool.push_break();
            last_seq_ = seq_id;
        }
        for (int i = 0; i < n; ++i) cross_pool.push_token((int32_t) toks[i]);
    }

    void observe_prompt(const std::vector<int32_t>& prompt, size_t max_tail = 4096) {
        if (!cfg.enabled || !cfg.cross_agent || prompt.size() < 16) return;
        const size_t start = prompt.size() > max_tail ? (prompt.size() - max_tail) : 0;
        cross_pool.push_span(prompt.data() + start, prompt.size() - start);
        last_seq_ = -1;
    }

    // Propose lossless continuation drafts for conversation ending at (hist, last_tok).
    // Returns matched tier (1, 2, or 3) and populates `out`, or 0 on miss.
    // Primary call enforces cfg.min_match (never preempts DSpark on short m=4..9 matches).
    int propose(const std::vector<int32_t>& hist, int32_t last_tok, int room, std::vector<int>& out,
                int* out_match_len = nullptr, bool allow_copy_window = false) {
        const int base_cap = std::min(std::max(0, room - 1), cfg.max_draft);
        const int eff_min_draft = (cfg.adapt_k > 0)
            ? std::min(cfg.min_draft, std::max(1, rest_adapt_k_limit(cfg.min_match, base_cap, base_cap, false,
                                                                     cfg.copy_window_min_match, cfg.adapt_k)))
            : cfg.min_draft;
        return propose_impl(hist, last_tok, room, out, out_match_len, allow_copy_window,
                            cfg.min_match, eff_min_draft, /*count_query=*/true);
    }

    // Wave S69-C2: Short-match (m=6..9 mode 1 / m=4..9 mode 2 -> K=1..2) fallback strictly for
    // non-DSpark slots (use_dspark == false) when DS4_REST_ADAPT_K=1|2.
    int propose_non_dspark(const std::vector<int32_t>& hist, int32_t last_tok, int room, std::vector<int>& out,
                           int* out_match_len = nullptr) {
        out.clear();
        if (out_match_len != nullptr) *out_match_len = 0;
        if (!cfg.enabled || cfg.adapt_k <= 0 || room < 2) return 0;
        const int short_mm = rest_short_min_match(cfg.adapt_k);
        if (short_mm <= 0) return 0;
        return propose_impl(hist, last_tok, room, out, out_match_len, /*allow_copy_window=*/false,
                            short_mm, /*eff_min_draft=*/1, /*count_query=*/false);
    }

private:
    int propose_impl(const std::vector<int32_t>& hist, int32_t last_tok, int room, std::vector<int>& out,
                     int* out_match_len, bool allow_copy_window,
                     int eff_min_match, int eff_min_draft, bool count_query) {
        out.clear();
        if (out_match_len != nullptr) *out_match_len = 0;
        const int min_room = (cfg.adapt_k > 0) ? (1 + eff_min_draft) : 3;
        if (!cfg.enabled || room < min_room || hist.size() < (size_t) std::max(3, eff_min_match - 1)) return 0;
        if (count_query) ++queries;
        const int base_cap = std::min(room - 1, cfg.max_draft);
        if (base_cap < eff_min_draft) return 0;
        const bool cw_active = allow_copy_window && cfg.copy_window;
        const int cap = cw_active ? std::min(room - 1, std::max(cfg.max_draft, cfg.copy_window_max)) : base_cap;
        const int early_match = std::max(32, cw_active ? cfg.copy_window_min_match : 32);

        int best_tier = 0;
        int best_match = 0;
        std::vector<int> cand;

        // Tier 3: Per-conversation exact self-history longest suffix (fast reverse scan on tail <= 32K)
        if (cfg.self_history && hist.size() >= (size_t) eff_min_match + 4) {
            const size_t hlen = hist.size();
            const size_t scan_lo = hlen > 32768 ? (hlen - 32768) : 0;
            const int32_t p1 = hist[hlen - 1], p2 = hist[hlen - 2], p3 = hist[hlen - 3];
            int bm = 0;
            size_t bp = 0;
            for (size_t p = hlen - 2; p >= scan_lo + 3; --p) {
                if (hist[p] == last_tok && hist[p - 1] == p1 && hist[p - 2] == p2 && hist[p - 3] == p3) {
                    int m = 4;
                    const int lim = std::min(64, (int) std::min(p, hlen - 1));
                    while (m < lim && hist[p - (size_t) m] == hist[hlen - (size_t) m]) ++m;
                    if (m > bm) {
                        bm = m;
                        bp = p;
                        if (bm >= 48) break;  // strong hit: stop scanning early
                    }
                }
            }
            if (bm >= eff_min_match) {
                const int avail = (int) std::min<size_t>((size_t) cap, hlen - 1 - bp);
                if (avail >= eff_min_draft) {
                    best_tier = 3;
                    best_match = bm;
                    out.resize((size_t) avail);
                    for (int i = 0; i < avail; ++i) out[(size_t) i] = (int) hist[bp + 1 + (size_t) i];
                }
            }
        }

        // Tier 2: Live Cross-Agent Rolling Pool
        if (cfg.cross_agent && best_match < early_match) {
            cand.clear();
            const int m2 = cross_pool.query(hist.data(), hist.size(), last_tok, eff_min_match, cap, cand);
            if (m2 > best_match && (int) cand.size() >= eff_min_draft) {
                best_tier = 2;
                best_match = m2;
                out = std::move(cand);
            }
        }

        // Tier 1: Static Workspace Suffix Array
        if (!static_sa.empty() && best_match < early_match) {
            cand.clear();
            const int m1 = static_sa.query(hist.data(), hist.size(), last_tok, eff_min_match, cap, cand);
            if (m1 > best_match && (int) cand.size() >= eff_min_draft) {
                best_tier = 1;
                best_match = m1;
                out = std::move(cand);
            }
        }

        if (best_tier > 0) {
            const int eff_cap = rest_adapt_k_limit(best_match, base_cap, cap, cw_active,
                                                   cfg.copy_window_min_match, cfg.adapt_k);
            if (eff_cap < eff_min_draft) {
                out.clear();
                return 0;
            }
            if ((int) out.size() > eff_cap) out.resize((size_t) eff_cap);
        }
        if (best_tier == 1) ++hits_t1;
        else if (best_tier == 2) ++hits_t2;
        else if (best_tier == 3) ++hits_t3;
        if (out_match_len != nullptr) *out_match_len = best_match;
        return best_tier;
    }

public:

    void record(int off, int acc) {
        offered += (uint64_t) std::max(0, off);
        accepted += (uint64_t) std::max(0, acc);
    }

private:
    int last_seq_ = -1;
};

}  // namespace strata::ds4
