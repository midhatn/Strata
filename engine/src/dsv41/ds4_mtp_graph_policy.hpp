// engine/src/dsv41/ds4_mtp_graph_policy.hpp - Per-sequence, multi-slot & TP=2 CUDA graph eligibility and cache policy for DS4_MTP_GRAPH.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::ds4 {

inline constexpr int kMaxMtpGraphLayers = 8;
inline constexpr int kMaxMultiMtpSeqs = 16;

struct MtpGraphLayerInfo {
    int dev = -1;
    int nm = 1;
    int eg = -1;
    int k_exp = 0;
    bool host_free = false;
    const void* win = nullptr;
};

struct MtpGraphGateInput {
    bool enabled = false;
    bool failed = false;
    int64_t p0 = 0;
    int win = 0;
    int T = 0;
    int T_out = 0;
    int h_off = 0;
    int n_mtp = 0;
    int d_dev = 0;
    int dnm = 1;
    int chain_prefix = 0;
    bool ar_p2p_ok = false;
    bool has_workers = false;
    bool has_dump = false;
    bool prof_window = false;
    std::array<MtpGraphLayerInfo, kMaxMtpGraphLayers> layers{};
};

// Host-free MTP blocks run on d_dev (nm==1) or across an NVLink P2P TP=2 pair (nm==2 with DS4_AR_P2P=1 and
// dynamic device-side sequence pointers) without host mailbox waits, host Engram staging, or stream-sync dumps.
inline bool mtp_graph_eligible(const MtpGraphGateInput& in) {
    if (!in.enabled || in.failed) return false;
    if (in.n_mtp <= 0 || in.n_mtp > kMaxMtpGraphLayers || in.T < 1 || in.T_out < 1 || in.win < 1 || in.p0 < in.win)
        return false;
    if (in.has_dump || in.prof_window) return false;
    if (in.dnm != 1 && !(in.dnm == 2 && in.ar_p2p_ok && in.has_workers)) return false;
    for (int i = 0; i < in.n_mtp; ++i) {
        const MtpGraphLayerInfo& ml = in.layers[(size_t) i];
        if (ml.dev != in.d_dev || ml.nm != in.dnm || ml.eg >= 0 || !ml.host_free || ml.win == nullptr) return false;
    }
    return true;
}

// Every device pointer and shape invariant baked into a captured MTP graph.
// Under --parallel N, seq_bind(s) swaps each MTP block's l.win to sqs[s].win[k], so graphs are cached per slot
// (2 slots per sequence: block-1 and chained block-2) and validated against all baked pointers before replay.
struct MtpGraphKey {
    int slot = 0;
    int T = 0;
    int T_out = 0;
    int h_off = 0;
    int n_mtp = 0;
    int chain_prefix = 0;
    bool async_win = false;
    const void* h = nullptr;
    const void* h2 = nullptr;
    std::array<const void*, kMaxMtpGraphLayers> win{};

    bool operator==(const MtpGraphKey& o) const {
        if (slot != o.slot || T != o.T || T_out != o.T_out || h_off != o.h_off || n_mtp != o.n_mtp ||
            chain_prefix != o.chain_prefix || async_win != o.async_win || h != o.h || h2 != o.h2)
            return false;
        if (n_mtp < 0 || n_mtp > kMaxMtpGraphLayers) return false;
        for (int i = 0; i < n_mtp; ++i)
            if (win[(size_t) i] != o.win[(size_t) i]) return false;
        return true;
    }
    bool operator!=(const MtpGraphKey& o) const { return !(*this == o); }
};

inline MtpGraphKey make_mtp_graph_key(int slot, bool async_win, const void* h, const void* h2,
                                      const MtpGraphGateInput& in) {
    MtpGraphKey key{};
    key.slot = slot < 0 ? 0 : slot;
    key.T = in.T;
    key.T_out = in.T_out;
    key.h_off = in.h_off;
    key.n_mtp = (in.n_mtp >= 0 && in.n_mtp <= kMaxMtpGraphLayers) ? in.n_mtp : 0;
    key.chain_prefix = in.chain_prefix;
    key.async_win = async_win;
    key.h = h;
    key.h2 = h2;
    for (int i = 0; i < key.n_mtp; ++i) key.win[(size_t) i] = in.layers[(size_t) i].win;
    return key;
}

inline int64_t mtp_graph_replay_experts(bool captured_now, int T, const MtpGraphGateInput& in) {
    if (captured_now || T <= 0 || in.n_mtp <= 0 || in.n_mtp > kMaxMtpGraphLayers) return 0;
    int64_t total = 0;
    for (int i = 0; i < in.n_mtp; ++i)
        if (in.layers[(size_t) i].k_exp > 0) total += (int64_t) T * (int64_t) in.layers[(size_t) i].k_exp;
    return total;
}

template <class GraphExec>
class MtpGraphCache {
  public:
    struct Slot {
        MtpGraphKey key{};
        GraphExec exec = nullptr;
        unsigned ar_count = 0;
        uint64_t stamp = 0;
        bool valid = false;
    };

    GraphExec lookup(const MtpGraphKey& key, unsigned* ar_count_out = nullptr) {
        if (key.slot < 0 || (size_t) key.slot >= slots_.size()) return nullptr;
        Slot& s = slots_[(size_t) key.slot];
        if (s.valid && s.exec != nullptr && s.key == key) {
            s.stamp = ++tick_;
            if (ar_count_out != nullptr) *ar_count_out = s.ar_count;
            return s.exec;
        }
        return nullptr;
    }

    // Pre-evict LRU slot before CUDA graph capture/instantiation so tight-VRAM GPUs never spike to (max_live + 1) graphs.
    template <class DestroyFn>
    void evict_for(const MtpGraphKey& key, DestroyFn&& destroy, size_t max_live = 4) {
        if (key.slot < 0 || max_live == 0) return;
        const bool replacing_live = (size_t) key.slot < slots_.size() &&
                                    slots_[(size_t) key.slot].valid && slots_[(size_t) key.slot].exec != nullptr;
        if (replacing_live) {
            Slot& dst = slots_[(size_t) key.slot];
            destroy(dst.exec);
            dst.exec = nullptr;
            dst.valid = false;
            if (live_count_ > 0) --live_count_;
        }
        while (live_count_ >= max_live) {
            size_t victim = slots_.size();
            uint64_t oldest = ~uint64_t{0};
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (slots_[i].valid && slots_[i].exec != nullptr && slots_[i].stamp < oldest) {
                    oldest = slots_[i].stamp;
                    victim = i;
                }
            }
            if (victim >= slots_.size()) break;
            destroy(slots_[victim].exec);
            slots_[victim].exec = nullptr;
            slots_[victim].valid = false;
            if (live_count_ > 0) --live_count_;
        }
    }

    template <class DestroyFn>
    void store(const MtpGraphKey& key, GraphExec exec, DestroyFn&& destroy, unsigned ar_count = 0,
               size_t max_live = 4) {
        if (key.slot < 0) {
            if (exec != nullptr) destroy(exec);
            return;
        }
        if ((size_t) key.slot >= slots_.size()) slots_.resize((size_t) key.slot + 1);
        Slot& dst = slots_[(size_t) key.slot];
        const bool replacing_live = dst.valid && dst.exec != nullptr;
        if (exec != nullptr && max_live > 0 && !replacing_live && live_count_ >= max_live) {
            // Evict least-recently-used live slot so --parallel 128 never leaks CUDA graph memory.
            size_t victim = slots_.size();
            uint64_t oldest = ~uint64_t{0};
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (i == (size_t) key.slot) continue;
                if (slots_[i].valid && slots_[i].exec != nullptr && slots_[i].stamp < oldest) {
                    oldest = slots_[i].stamp;
                    victim = i;
                }
            }
            if (victim < slots_.size()) {
                destroy(slots_[victim].exec);
                slots_[victim].exec = nullptr;
                slots_[victim].valid = false;
                if (live_count_ > 0) --live_count_;
            }
        }
        if (dst.exec != nullptr && dst.exec != exec) {
            destroy(dst.exec);
        }
        dst.key = key;
        dst.exec = exec;
        dst.ar_count = ar_count;
        dst.stamp = ++tick_;
        dst.valid = (exec != nullptr);
        if (dst.valid && !replacing_live) ++live_count_;
        else if (!dst.valid && replacing_live && live_count_ > 0) --live_count_;
    }

    template <class DestroyFn>
    void clear(DestroyFn&& destroy) {
        for (Slot& s : slots_) {
            if (s.exec != nullptr) {
                destroy(s.exec);
                s.exec = nullptr;
            }
            s.valid = false;
        }
        slots_.clear();
        live_count_ = 0;
    }

  private:
    std::vector<Slot> slots_;
    size_t live_count_ = 0;
    uint64_t tick_ = 0;
};

// Multi-conversation batched draft_multi_() CUDA Graph key & small LRU cache (all seqs + every MTP win pointer verified).
struct MultiMtpGraphKey {
    int n = 0;
    int T = 0;
    int n_mtp = 0;
    bool async_win = false;
    const void* h = nullptr;
    const void* h2 = nullptr;
    std::array<int, kMaxMultiMtpSeqs> seqs{};
    std::array<const void*, kMaxMultiMtpSeqs * kMaxMtpGraphLayers> wins{};

    bool operator==(const MultiMtpGraphKey& o) const {
        if (n != o.n || T != o.T || n_mtp != o.n_mtp || async_win != o.async_win || h != o.h || h2 != o.h2)
            return false;
        if (n < 0 || n > kMaxMultiMtpSeqs || n_mtp < 0 || n_mtp > kMaxMtpGraphLayers) return false;
        for (int c = 0; c < n; ++c)
            if (seqs[(size_t) c] != o.seqs[(size_t) c]) return false;
        const int nw = n * n_mtp;
        for (int i = 0; i < nw; ++i)
            if (wins[(size_t) i] != o.wins[(size_t) i]) return false;
        return true;
    }
};

template <class GraphExec>
class MultiMtpGraphCache {
  public:
    static constexpr size_t kMaxEntries = 8;
    static constexpr size_t kDefaultCap = 2;
    struct Entry {
        MultiMtpGraphKey key{};
        GraphExec exec = nullptr;
        unsigned ar_count = 0;
        uint64_t stamp = 0;
        bool valid = false;
    };

    static size_t clamp_cap(size_t max_live) {
        if (max_live < 1) return 1;
        return max_live > kMaxEntries ? kMaxEntries : max_live;
    }

    GraphExec lookup(const MultiMtpGraphKey& key, unsigned* ar_count_out = nullptr) {
        for (Entry& e : entries_) {
            if (e.valid && e.exec != nullptr && e.key == key) {
                e.stamp = ++tick_;
                if (ar_count_out != nullptr) *ar_count_out = e.ar_count;
                return e.exec;
            }
        }
        return nullptr;
    }

    // Pre-evict LRU entries before CUDA graph capture/instantiation so live graphs stay strictly < cap during capture.
    template <class DestroyFn>
    void evict_for(const MultiMtpGraphKey& key, DestroyFn&& destroy, size_t max_live = kDefaultCap) {
        const size_t cap = clamp_cap(max_live);
        for (size_t i = 0; i < kMaxEntries; ++i) {
            if (entries_[i].valid && entries_[i].exec != nullptr && entries_[i].key == key) {
                destroy(entries_[i].exec);
                entries_[i].exec = nullptr;
                entries_[i].valid = false;
                if (live_count_ > 0) --live_count_;
            }
        }
        while (live_count_ >= cap) {
            size_t victim = kMaxEntries;
            uint64_t oldest = ~uint64_t{0};
            for (size_t i = 0; i < kMaxEntries; ++i) {
                if (entries_[i].valid && entries_[i].exec != nullptr && entries_[i].stamp < oldest) {
                    oldest = entries_[i].stamp;
                    victim = i;
                }
            }
            if (victim >= kMaxEntries) break;
            destroy(entries_[victim].exec);
            entries_[victim].exec = nullptr;
            entries_[victim].valid = false;
            if (live_count_ > 0) --live_count_;
        }
    }

    template <class DestroyFn>
    void store(const MultiMtpGraphKey& key, GraphExec exec, DestroyFn&& destroy, unsigned ar_count = 0,
               size_t max_live = kDefaultCap) {
        if (exec == nullptr) return;
        const size_t cap = clamp_cap(max_live);
        size_t slot = kMaxEntries;
        for (size_t i = 0; i < kMaxEntries; ++i) {
            if (entries_[i].valid && entries_[i].key == key) { slot = i; break; }
            if (!entries_[i].valid && slot == kMaxEntries) slot = i;
        }
        const bool replacing_live = (slot < kMaxEntries && entries_[slot].valid && entries_[slot].exec != nullptr);
        while (!replacing_live && live_count_ >= cap) {
            size_t victim = kMaxEntries;
            uint64_t oldest = ~uint64_t{0};
            for (size_t i = 0; i < kMaxEntries; ++i) {
                if (entries_[i].valid && entries_[i].exec != nullptr && entries_[i].stamp < oldest) {
                    oldest = entries_[i].stamp;
                    victim = i;
                }
            }
            if (victim >= kMaxEntries) break;
            destroy(entries_[victim].exec);
            entries_[victim].exec = nullptr;
            entries_[victim].valid = false;
            if (live_count_ > 0) --live_count_;
            if (slot == kMaxEntries || (entries_[slot].valid && entries_[slot].exec != nullptr)) slot = victim;
        }
        if (slot == kMaxEntries) {
            for (size_t i = 0; i < kMaxEntries; ++i) {
                if (!entries_[i].valid) { slot = i; break; }
            }
        }
        Entry& e = entries_[slot];
        const bool slot_was_live = e.valid && e.exec != nullptr;
        if (e.exec != nullptr && e.exec != exec) destroy(e.exec);
        e.key = key;
        e.exec = exec;
        e.ar_count = ar_count;
        e.stamp = ++tick_;
        e.valid = true;
        if (!slot_was_live) ++live_count_;
    }

    template <class DestroyFn>
    void clear(DestroyFn&& destroy) {
        for (Entry& e : entries_) {
            if (e.exec != nullptr) {
                destroy(e.exec);
                e.exec = nullptr;
            }
            e.valid = false;
        }
        live_count_ = 0;
    }

    size_t live_count() const { return live_count_; }

  private:
    std::array<Entry, kMaxEntries> entries_{};
    size_t live_count_ = 0;
    uint64_t tick_ = 0;
};

}   // namespace strata::ds4
