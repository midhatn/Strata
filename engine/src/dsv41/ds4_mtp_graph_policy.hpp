// engine/src/dsv41/ds4_mtp_graph_policy.hpp - Per-sequence & TP=2 CUDA graph eligibility and cache policy for DS4_MTP_GRAPH.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::ds4 {

inline constexpr int kMaxMtpGraphLayers = 8;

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
        bool valid = false;
    };

    GraphExec lookup(const MtpGraphKey& key, unsigned* ar_count_out = nullptr) const {
        if (key.slot < 0 || (size_t) key.slot >= slots_.size()) return nullptr;
        const Slot& s = slots_[(size_t) key.slot];
        if (s.valid && s.exec != nullptr && s.key == key) {
            if (ar_count_out != nullptr) *ar_count_out = s.ar_count;
            return s.exec;
        }
        return nullptr;
    }

    template <class DestroyFn>
    void store(const MtpGraphKey& key, GraphExec exec, DestroyFn&& destroy, unsigned ar_count = 0) {
        if (key.slot < 0) {
            if (exec != nullptr) destroy(exec);
            return;
        }
        if ((size_t) key.slot >= slots_.size()) slots_.resize((size_t) key.slot + 1);
        Slot& s = slots_[(size_t) key.slot];
        if (s.exec != nullptr && s.exec != exec) destroy(s.exec);
        s.key = key;
        s.exec = exec;
        s.ar_count = ar_count;
        s.valid = (exec != nullptr);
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
    }

  private:
    std::vector<Slot> slots_;
};

}   // namespace strata::ds4
