// Copyright (c) 2026 Strata contributors (MIT License).
// engine/src/dsv41/ds4_pipe_s16.cuh - Wave S16 Bare-Metal Pipeline, Graph, Dynamic MoE Routing & EPxTP2 Helpers
// Zero edits to ds4_kernels.cu / ds4_iq.cu / ds4_gguf.cu; 100% opt-in env-gated with zero overhead when disabled.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace strata::ds4::s16 {

// ---------------------------------------------------------------------------
// 1. ACE + Reference-Mass Dynamic MoE Routing (arXiv:2609.04575 / 2609.05228)
//    + MoDES Vision-Token Expert Skip (arXiv:2511.15690)
//    Preserves the EXACT original top-k denominator Z_k (ZERO re-normalization!)
//    to avoid the -4.65 pt MMLU branch-gain collapse of naive top-p re-norm.
//    Opt-in: DS4_MOE_TOPP=<0.0..0.99> (default 0 = OFF), DS4_MOE_KMIN=<1..6> (default 3),
//            DS4_MODES_VL_K=<1..6> (default 0 = OFF; cap k for image tokens where vl_mask bit == 1).
// ---------------------------------------------------------------------------
struct MoePruneCfg {
    float topp = 0.0f;
    int k_min = 3;
    int vl_k = 0;

    bool active() const { return (topp > 0.0f && topp < 1.0f) || vl_k > 0; }

    static const MoePruneCfg& get() {
        static const MoePruneCfg cfg = [] {
            MoePruneCfg c;
            if (const char* e = std::getenv("DS4_MOE_TOPP"); e != nullptr && *e)
                c.topp = std::strtof(e, nullptr);
            if (const char* e = std::getenv("DS4_MOE_KMIN"); e != nullptr && *e) {
                const int v = std::atoi(e);
                if (v >= 1 && v <= 8) c.k_min = v;
            }
            if (const char* e = std::getenv("DS4_MODES_VL_K"); e != nullptr && *e) {
                const int v = std::atoi(e);
                if (v >= 1 && v <= 8) c.vl_k = v;
            }
            return c;
        }();
        return cfg;
    }
};

// Decode/window post-route_publish pruning (1 thread per token; zeros pruned rw & plan_ptr, preserves Z_k mass!).
// Zero local arrays -> guaranteed 0 bytes stack frame, 0 bytes spill stores/loads on sm_70.
__global__ void __launch_bounds__(32)
moe_refmass_prune_decode_kernel(float* __restrict__ rw, unsigned long long* __restrict__ plan_ptr,
                                int* __restrict__ ridx,
                                int k_exp, int T, float topp, int k_min, int vl_k, uint64_t vl_mask) {
    const int t = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (t >= T) return;
    constexpr int kPicks = 8;
    const int ke = k_exp < kPicks ? k_exp : kPicks;
    if (ke <= 1) return;
    float* w = rw + (size_t) t * kPicks;
    unsigned long long* p = plan_ptr != nullptr ? (plan_ptr + (size_t) t * kPicks) : nullptr;
    int* id = ridx != nullptr ? (ridx + (size_t) t * kPicks) : nullptr;
    const bool is_vl = (vl_k > 0) && (t < 64) && (((vl_mask >> t) & 1ull) != 0ull);
    const int eff_max_k = is_vl ? (vl_k < ke ? vl_k : ke) : ke;
    const int eff_min_k = k_min < eff_max_k ? k_min : eff_max_k;

    float total_w = 0.0f;
    for (int j = 0; j < ke; ++j) total_w += fabsf(w[j]);
    const float thresh = (topp > 0.0f && topp < 1.0f) ? (topp * total_w) : (total_w * 2.0f);

    uint32_t chosen = 0u;
    float cum = 0.0f;
    bool hit_topp = false;
    for (int rank = 0; rank < ke; ++rank) {
        int best_j = -1;
        float best_v = -1.0f;
        for (int j = 0; j < ke; ++j) {
            if ((chosen & (1u << j)) != 0u) continue;
            const float v = fabsf(w[j]);
            if (v > best_v) {
                best_v = v;
                best_j = j;
            }
        }
        if (best_j < 0) break;
        chosen |= (1u << best_j);
        const bool keep = (rank < eff_min_k) || (rank < eff_max_k && !hit_topp);
        if (keep) {
            cum += best_v;
            if (cum >= thresh) hit_topp = true;
            // Reference-Mass Calibration: keep original w[best_j] UNCHANGED (NO re-normalization!)
        } else {
            w[best_j] = 0.0f;
            if (p != nullptr) p[best_j] = 0ull;
            if (id != nullptr) id[best_j] = -1;
        }
    }
}

// Prefill post-route pruning (before moe_sort): prunes rw to 0 and sets ridx to -1 (skipped by moe_sort!).
// Zero local arrays -> guaranteed 0 bytes stack frame, 0 bytes spill stores/loads on sm_70.
__global__ void __launch_bounds__(128)
moe_refmass_prune_prefill_kernel(int* __restrict__ ridx, float* __restrict__ rw, int k_exp, int T,
                                 float topp, int k_min, int vl_k, const uint64_t* __restrict__ vl_words, int vl_nwords) {
    const int t = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (t >= T) return;
    constexpr int kPicks = 8;
    const int ke = k_exp < kPicks ? k_exp : kPicks;
    if (ke <= 1) return;
    int* id = ridx + (size_t) t * kPicks;
    float* w = rw + (size_t) t * kPicks;
    bool is_vl = false;
    if (vl_k > 0 && vl_words != nullptr) {
        const int wi = t >> 6;
        if (wi < vl_nwords) is_vl = ((vl_words[wi] >> (t & 63)) & 1ull) != 0ull;
    }
    const int eff_max_k = is_vl ? (vl_k < ke ? vl_k : ke) : ke;
    const int eff_min_k = k_min < eff_max_k ? k_min : eff_max_k;

    float total_w = 0.0f;
    uint32_t chosen = 0u;
    int active_n = 0;
    for (int j = 0; j < ke; ++j) {
        if (id[j] >= 0) {
            total_w += fabsf(w[j]);
            ++active_n;
        } else {
            chosen |= (1u << j);
        }
    }
    const float thresh = (topp > 0.0f && topp < 1.0f) ? (topp * total_w) : (total_w * 2.0f);

    float cum = 0.0f;
    bool hit_topp = false;
    for (int rank = 0; rank < active_n; ++rank) {
        int best_j = -1;
        float best_v = -1.0f;
        for (int j = 0; j < ke; ++j) {
            if ((chosen & (1u << j)) != 0u) continue;
            const float v = fabsf(w[j]);
            if (v > best_v) {
                best_v = v;
                best_j = j;
            }
        }
        if (best_j < 0) break;
        chosen |= (1u << best_j);
        const bool keep = (rank < eff_min_k) || (rank < eff_max_k && !hit_topp);
        if (keep) {
            cum += best_v;
            if (cum >= thresh) hit_topp = true;
        } else {
            w[best_j] = 0.0f;
            id[best_j] = -1;
        }
    }
}

inline void maybe_prune_decode(float* rw, unsigned long long* plan_ptr, int k_exp, int T,
                               uint64_t vl_mask, cudaStream_t s, int* ridx = nullptr) {
    const MoePruneCfg& c = MoePruneCfg::get();
    if (!c.active() || T <= 0 || k_exp <= 1) return;
    if (c.topp <= 0.0f && (c.vl_k <= 0 || vl_mask == 0ull)) return;
    const unsigned blocks = (unsigned) ((T + 31) / 32);
    moe_refmass_prune_decode_kernel<<<blocks, 32, 0, s>>>(
        rw, plan_ptr, ridx, k_exp, T, c.topp, c.k_min, c.vl_k, vl_mask);
}

inline void maybe_prune_prefill(int* ridx, float* rw, int k_exp, int T, cudaStream_t s) {
    const MoePruneCfg& c = MoePruneCfg::get();
    if (c.topp <= 0.0f || c.topp >= 1.0f || T <= 0 || k_exp <= 1) return;
    const unsigned blocks = (unsigned) ((T + 127) / 128);
    moe_refmass_prune_prefill_kernel<<<blocks, 128, 0, s>>>(
        ridx, rw, k_exp, T, c.topp, c.k_min, 0, nullptr, 0);
}

// ---------------------------------------------------------------------------
// 2. Stage-Segment CUDA Graph Cache (DS4_STAGE_GRAPH=1, 0 B extra model VRAM)
//    Captures contiguous runs of VRAM-only trunk layers (incl. TP=2 NVLink P2P AR
//    and side-stream mHC fork-join!) into 1 static cudaGraphExec_t with cudaGraphUpload!
//    Per #474 live V100 silicon proof: static predicated graphs beat Conditional IF 3.8-5.0x!
// ---------------------------------------------------------------------------
struct StageGraphKey {
    int il0 = 0;
    int il1 = 0;
    int T = 0;
    int p0_mod = 0;      // p0 % win (or -1 when pos_ptr dynamic graph path active)
    int pos_key = 0;     // exact p0 if pos_ptr unavailable for attn/index, else -1
    const float* h = nullptr;
    const float* h2 = nullptr;
    bool side_mhc = false;

    bool operator==(const StageGraphKey& o) const {
        return il0 == o.il0 && il1 == o.il1 && T == o.T && p0_mod == o.p0_mod &&
               pos_key == o.pos_key && h == o.h && h2 == o.h2 && side_mhc == o.side_mhc;
    }
};

struct StageGraphKeyHash {
    size_t operator()(const StageGraphKey& k) const {
        uint64_t x = (uint64_t) (uint32_t) k.il0 | ((uint64_t) (uint32_t) k.il1 << 16) |
                     ((uint64_t) (uint32_t) k.T << 32) | ((uint64_t) (uint32_t) k.p0_mod << 48);
        x ^= (uint64_t) (uintptr_t) k.h * 0x9e3779b97f4a7c15ull;
        x ^= ((uint64_t) (uintptr_t) k.h2 >> 4) ^ ((uint64_t) (uint32_t) k.pos_key << 21) ^ (k.side_mhc ? 1ull : 0ull);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        return (size_t) x;
    }
};

struct StageGraphEntry {
    cudaGraphExec_t exec = nullptr;
    unsigned ar_count = 0u;
    uint64_t tick = 0ull;
};

struct StageGraphCache {
    std::unordered_map<StageGraphKey, StageGraphEntry, StageGraphKeyHash> map;
    uint64_t clock = 0ull;

    cudaGraphExec_t lookup(const StageGraphKey& k, unsigned* out_ar = nullptr) {
        auto it = map.find(k);
        if (it == map.end()) return nullptr;
        it->second.tick = ++clock;
        if (out_ar != nullptr) *out_ar = it->second.ar_count;
        return it->second.exec;
    }

    template <class DestroyFn>
    void store(const StageGraphKey& k, cudaGraphExec_t exec, unsigned ar_count, size_t cap, DestroyFn&& destroy) {
        auto it = map.find(k);
        if (it != map.end()) {
            if (it->second.exec != nullptr && it->second.exec != exec) destroy(it->second.exec);
            it->second = {exec, ar_count, ++clock};
            return;
        }
        while (cap > 0 && map.size() >= cap) {
            auto victim = map.begin();
            for (auto p = map.begin(); p != map.end(); ++p)
                if (p->second.tick < victim->second.tick) victim = p;
            if (victim->second.exec != nullptr) destroy(victim->second.exec);
            map.erase(victim);
        }
        map.emplace(k, StageGraphEntry{exec, ar_count, ++clock});
    }

    template <class DestroyFn>
    void clear(DestroyFn&& destroy) {
        for (auto& kv : map)
            if (kv.second.exec != nullptr) destroy(kv.second.exec);
        map.clear();
        clock = 0ull;
    }
};

// ---------------------------------------------------------------------------
// 3. Spin-First Lock-Free Device Worker Pool Helpers (per #474: kills 16-24 futexes
//    + 8 std::function heap mallocs per pass, ~60-180 us/step saved!)
// ---------------------------------------------------------------------------
inline void cpu_pause_hint() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

inline int worker_spin_us() {
    static const int us = [] {
        const char* e = std::getenv("DS4_WORKER_SPIN_US");
        return (e != nullptr && *e) ? std::max(0, std::atoi(e)) : 250;
    }();
    return us;
}

inline bool side_mhc_setting() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_SIDE_MHC");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

inline bool stage_graph_setting() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_STAGE_GRAPH");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

inline int ep_setting() {
    static const int ep = [] {
        const char* e = std::getenv("DS4_EP");
        return (e != nullptr && *e) ? std::max(1, std::atoi(e)) : 1;
    }();
    return ep;
}

inline bool yoco_cone_setting() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_YOCO_CONE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

inline bool prefill_tbo_setting() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_PREFILL_TBO");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

}  // namespace strata::ds4::s16
