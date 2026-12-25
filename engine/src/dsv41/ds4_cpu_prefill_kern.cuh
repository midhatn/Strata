// Copyright (c) 2026 Strata contributors (MIT).
// Wave S9c: Overlapped CPU prefill assist (DS4_PREFILL_CPU_MAX / DS4_PREFILL_CPU_MAX_STAGE)
// helpers, priority mutex, stage state, and sparse FP32 accumulation kernel.
#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "ds4_launch.h"
#endif

namespace strata::ds4 {

/// Parse comma/space/semicolon-separated per-stage non-negative integer thresholds (up to 8 entries).
inline int parse_prefill_stage_csv(const char* csv, int out[8]) {
    for (int i = 0; i < 8; ++i) out[i] = -1;
    if (csv == nullptr || *csv == '\0') return 0;
    int n = 0;
    const char* p = csv;
    while (*p != '\0' && n < 8) {
        char* end = nullptr;
        long x = std::strtol(p, &end, 10);
        if (end == p) break;
        out[n++] = std::max(0, (int) x);
        p = end;
        while (*p == ',' || *p == ' ' || *p == ';') ++p;
    }
    return n;
}

inline int lookup_prefill_stage_val(const int vals[8], int n, int grp, int fallback) {
    if (grp >= 0 && grp < n && vals[grp] >= 0) return vals[grp];
    if (n > 0 && grp >= n) return vals[n - 1];
    return fallback;
}

/// Resolve global light-expert CPU prefill threshold: DS4_PREFILL_CPU_MAX takes precedence over alias DS4_PROMPT_CPU_LIGHT.
inline int parse_prefill_cpu_max_env(const char* primary_val, const char* alias_val) {
    if (primary_val != nullptr && *primary_val != '\0') return std::max(0, std::atoi(primary_val));
    if (alias_val != nullptr && *alias_val != '\0') return std::max(0, std::atoi(alias_val));
    return 0;
}

inline int prefill_cpu_env_max() {
    return parse_prefill_cpu_max_env(std::getenv("DS4_PREFILL_CPU_MAX"), std::getenv("DS4_PROMPT_CPU_LIGHT"));
}

/// Minimum host-resident cold experts a layer must carry before activating CPU prefill D2H (DS4_PREFILL_CPU_MIN_HOST;
/// default 0 honors explicit opt-in on all host-bearing layers; setting e.g. 24 targets only heavy cold-tail stages).
inline int prefill_cpu_env_min_host() {
    const char* v = std::getenv("DS4_PREFILL_CPU_MIN_HOST");
    return v != nullptr ? std::max(0, std::atoi(v)) : 0;
}

/// Dispatch weighted reduction for one touched prefill token row using caller's SIMD reducer
/// (e.g. gg::iq_cpu_reduce_weighted) with zero heap allocations for count <= 32.
template <class ReduceFn>
inline void prefill_cpu_reduce_row(float* dst, const float* yd_base, int dim, const int* row_slot,
                                   const float* row_wt, int a, int b, const ReduceFn& reduce_fn) {
    const int n = b - a;
    if (n <= 0 || dim <= 0) return;
    constexpr int kStack = 32;
    if (n <= kStack) {
        const float* ys[kStack];
        for (int k = 0; k < n; ++k) ys[k] = yd_base + (size_t) row_slot[(size_t) (a + k)] * (size_t) dim;
        reduce_fn(dst, ys, row_wt + a, n, dim);
        return;
    }
    std::vector<const float*> ys((size_t) n);
    for (int k = 0; k < n; ++k) ys[(size_t) k] = yd_base + (size_t) row_slot[(size_t) (a + k)] * (size_t) dim;
    reduce_fn(dst, ys.data(), row_wt + a, n, dim);
}

/// 3-level priority mutex (0 = highest, 2 = lowest) serializing CPU pool bursts across PP stages.
struct PrefillPrioMutex {
    std::mutex mu;
    std::condition_variable cv;
    bool locked = false;
    int waiting[3] = {0, 0, 0};

    void lock(int prio) {
        const int p = prio < 0 ? 0 : (prio > 2 ? 2 : prio);
        std::unique_lock<std::mutex> lk(mu);
        ++waiting[p];
        cv.wait(lk, [&] {
            if (locked) return false;
            for (int q = 0; q < p; ++q)
                if (waiting[q] > 0) return false;
            return true;
        });
        --waiting[p];
        locked = true;
    }

    void unlock() {
        {
            std::lock_guard<std::mutex> lk(mu);
            locked = false;
        }
        cv.notify_all();
    }
};

#if defined(__CUDACC__) || defined(__HIPCC__)
#if !defined(STRATA_METAL)
__global__ void __launch_bounds__(256) cpu_prefill_add_kernel(float* __restrict__ acc, const float* __restrict__ src,
                                                              const int* __restrict__ idx, int n_rows, int dim) {
    const int r = (int) blockIdx.x;
    if (r >= n_rows) return;
    float* __restrict__ dst = acc + (size_t) idx[r] * (size_t) dim;
    const float* __restrict__ s = src + (size_t) r * (size_t) dim;
    for (int d = (int) threadIdx.x; d < dim; d += (int) blockDim.x) dst[d] += s[d];
}

inline void launch_cpu_prefill_add(float* acc, const float* src, const int* idx, int n_rows, int dim, cudaStream_t s) {
    if (n_rows <= 0 || dim <= 0) return;
    strata_ds4_launch(cpu_prefill_add_kernel, (unsigned) n_rows, 256u, 0, s, acc, src, idx, n_rows, dim);
}
#endif
#endif

}  // namespace strata::ds4
