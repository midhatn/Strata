// engine/src/dsv41/ds4_pld.hpp - O(1) hash-indexed full-context Prompt-Lookup / Suffix Drafter (DS4_PLD=1).
// Zero VRAM, < 15 us O(1) lookup up to 1M+ context, per-sequence incremental 4-gram/3-gram indexing with safe
// rewind/restore detection and per-sequence adaptive backoff. Compatible with both greedy (T=0) and stochastic (T>0)
// exact lossless speculative verification.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::ds4 {

struct PldConfig {
    bool enabled = false;
    bool try_before_dspark = true;
    int min_match = 4;       // minimum exact suffix length (3..16), default 4 (3-gram fallback when == 3)
    int max_match = 16;      // maximum match length checked backwards for disambiguation
    int max_drafts = 6;      // maximum draft tokens proposed per hit (4..8)
    int min_drafts = 2;      // minimum follow-up tokens required to propose
    int backoff_rounds = 12; // per-sequence backoff rounds on low acceptance
    double min_accept = 0.40;
};

class PldDrafter {
  public:
    static constexpr int kWays = 4;   // 4 most-recent end positions per hash bucket

    struct Bucket {
        int32_t pos[kWays] = {-1, -1, -1, -1};
        void push(int32_t p) {
            if (pos[0] == p) return;
            pos[3] = pos[2];
            pos[2] = pos[1];
            pos[1] = pos[0];
            pos[0] = p;
        }
    };

    struct SeqIndex {
        std::vector<Bucket> tab4;
        std::vector<Bucket> tab3;
        size_t mask4 = 0;
        size_t mask3 = 0;
        size_t indexed_len = 0;
        int32_t sig_last = -1;
        int32_t sig_mid = -1;
        int32_t sig_first = -1;
        int win_off = 0, win_acc = 0, win_rounds = 0;
        int backoff_left = 0;

        void reset() {
            tab4.clear();
            tab3.clear();
            mask4 = 0;
            mask3 = 0;
            indexed_len = 0;
            sig_last = sig_mid = sig_first = -1;
            win_off = win_acc = win_rounds = 0;
            backoff_left = 0;
        }
    };

    PldConfig cfg{};
    long long rounds = 0;
    long long offered = 0;
    long long accepted = 0;

    void configure_from_env(bool suffix_cli_set, bool suffix_cli_val, bool tight_vram, bool has_dspark) {
        bool on = false;
        if (const char* ev = std::getenv("DS4_PLD")) {
            on = std::atoi(ev) != 0;
        } else if (suffix_cli_set) {
            on = suffix_cli_val;
        } else if (const char* ev = std::getenv("DS4_SUFFIX")) {
            on = std::atoi(ev) != 0;
        } else {
            on = tight_vram;
        }
        cfg.enabled = on;
        if (const char* ev = std::getenv("DS4_PLD_MIN"))
            cfg.min_match = std::clamp(std::atoi(ev), 3, 16);
        if (const char* ev = std::getenv("DS4_PLD_MAX_DRAFTS"))
            cfg.max_drafts = std::clamp(std::atoi(ev), 2, 16);
        if (const char* ev = std::getenv("DS4_PLD_BEFORE_DSPARK"))
            cfg.try_before_dspark = std::atoi(ev) != 0;
        cfg.min_accept = has_dspark ? 0.40 : 0.25;
        cfg.backoff_rounds = has_dspark ? 12 : 24;
    }

    void reset_seq(int seq) {
        if (seq >= 0 && (size_t) seq < seqs_.size()) seqs_[(size_t) seq].reset();
    }

    bool propose(int seq, const std::vector<int32_t>& hist, int tok, int room, std::vector<int>& out) {
        out.clear();
        if (!cfg.enabled || room <= 2) return false;
        if (seq < 0) seq = 0;
        if ((size_t) seq >= seqs_.size()) seqs_.resize((size_t) seq + 1);
        SeqIndex& sx = seqs_[(size_t) seq];

        if (sx.backoff_left > 0) {
            --sx.backoff_left;
            return false;
        }

        const int n = (int) hist.size();
        const int min_m = std::max(3, cfg.min_match);
        if (n < min_m + 1) return false;

        ensure_indexed(sx, hist, cfg.min_match <= 3);

        const int cap = std::min(cfg.max_drafts, room - 1);
        if (cap < cfg.min_drafts) return false;

        int best_pos = -1;
        int best_len = 0;

        auto eval_bucket = [&](const Bucket& b, int req_min) {
            for (int w = 0; w < kWays; ++w) {
                const int p = b.pos[w];
                if (p < req_min - 1 || p >= n - cfg.min_drafts) continue;
                if (hist[(size_t) p] != tok) continue;
                int L = 1;
                const int max_l = std::min(cfg.max_match, std::min(p + 1, n));
                while (L < max_l && hist[(size_t) (p - L)] == hist[(size_t) (n - L)]) ++L;
                if (L >= req_min) {
                    if (L > best_len || (L == best_len && p > best_pos)) {
                        best_len = L;
                        best_pos = p;
                    }
                }
            }
        };

        // Primary O(1) 4-gram probe over full 1M-ctx history
        if (n >= 4 && !sx.tab4.empty()) {
            const uint32_t h4 = hash4(hist[(size_t) (n - 3)], hist[(size_t) (n - 2)], hist[(size_t) (n - 1)], tok);
            eval_bucket(sx.tab4[h4 & sx.mask4], std::max(4, min_m));
        }

        // Optional O(1) 3-gram fallback when DS4_PLD_MIN=3 and 4-gram missed
        if (best_pos < 0 && min_m <= 3 && n >= 3 && !sx.tab3.empty()) {
            const uint32_t h3 = hash3(hist[(size_t) (n - 2)], hist[(size_t) (n - 1)], tok);
            eval_bucket(sx.tab3[h3 & sx.mask3], 3);
        }

        if (best_pos < 0) return false;
        const int avail = std::min(cap, n - 1 - best_pos);
        if (avail < cfg.min_drafts) return false;
        out.reserve((size_t) avail);
        for (int j = 0; j < avail; ++j) out.push_back(hist[(size_t) (best_pos + 1 + j)]);
        return true;
    }

    void record(int seq, int off, int acc) {
        ++rounds;
        offered += off;
        accepted += acc;
        if (seq < 0) seq = 0;
        if ((size_t) seq >= seqs_.size()) seqs_.resize((size_t) seq + 1);
        SeqIndex& sx = seqs_[(size_t) seq];
        sx.win_off += off;
        sx.win_acc += acc;
        ++sx.win_rounds;
        if (sx.win_rounds >= 4) {
            if (sx.win_off > 0 && (double) sx.win_acc / (double) sx.win_off < cfg.min_accept)
                sx.backoff_left = cfg.backoff_rounds;
            sx.win_off = sx.win_acc = sx.win_rounds = 0;
        }
    }

  private:
    std::vector<SeqIndex> seqs_;

    static inline uint32_t mix32(uint32_t h) {
        h ^= h >> 16;
        h *= 0x7feb352du;
        h ^= h >> 15;
        h *= 0x846ca68bu;
        h ^= h >> 16;
        return h;
    }

    static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint32_t h = (uint32_t) a * 0x9e3779b1u;
        h = (h ^ ((uint32_t) b * 0x85ebca77u)) * 0xc2b2ae3du;
        h = (h ^ ((uint32_t) c * 0x27d4eb2fu)) * 0x165667b1u;
        h ^= (uint32_t) d;
        return mix32(h);
    }

    static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) {
        uint32_t h = (uint32_t) a * 0x9e3779b1u;
        h = (h ^ ((uint32_t) b * 0x85ebca77u)) * 0xc2b2ae3du;
        h ^= (uint32_t) c;
        return mix32(h);
    }

    static size_t target_buckets(size_t n) {
        size_t cap = 4096;
        while (cap < 524288u && cap * 2u < n) cap <<= 1;
        return cap;
    }

    static void ensure_indexed(SeqIndex& sx, const std::vector<int32_t>& hist, bool need3) {
        const size_t n = hist.size();
        bool stale = (n < sx.indexed_len);
        if (!stale && sx.indexed_len > 0) {
            if (hist[sx.indexed_len - 1] != sx.sig_last ||
                hist[sx.indexed_len / 2] != sx.sig_mid ||
                hist[0] != sx.sig_first) {
                stale = true;
            }
        }
        const size_t want_cap = target_buckets(n);
        const bool need_grow = sx.tab4.empty() || (want_cap > sx.tab4.size()) || (need3 && sx.tab3.empty());
        if (stale || need_grow) {
            sx.tab4.assign(want_cap, Bucket{});
            sx.mask4 = want_cap - 1;
            if (need3) {
                const size_t cap3 = std::min<size_t>(want_cap, 262144u);
                sx.tab3.assign(cap3, Bucket{});
                sx.mask3 = cap3 - 1;
            } else {
                sx.tab3.clear();
                sx.mask3 = 0;
            }
            sx.indexed_len = 0;
        }
        const size_t start = sx.indexed_len;
        if (start < n) {
            const size_t i4_begin = std::max<size_t>(3, start);
            for (size_t i = i4_begin; i < n; ++i) {
                const uint32_t h4 = hash4(hist[i - 3], hist[i - 2], hist[i - 1], hist[i]);
                sx.tab4[h4 & sx.mask4].push((int32_t) i);
            }
            if (need3 && !sx.tab3.empty()) {
                const size_t i3_begin = std::max<size_t>(2, start);
                for (size_t i = i3_begin; i < n; ++i) {
                    const uint32_t h3 = hash3(hist[i - 2], hist[i - 1], hist[i]);
                    sx.tab3[h3 & sx.mask3].push((int32_t) i);
                }
            }
            sx.indexed_len = n;
            sx.sig_first = hist[0];
            sx.sig_mid = hist[n / 2];
            sx.sig_last = hist[n - 1];
        }
    }
};

}   // namespace strata::ds4
