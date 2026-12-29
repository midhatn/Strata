// SPDX-License-Identifier: Apache-2.0
// engine/src/dsv41/ds4_s68_voltasm.hpp - Wave S68 Track D (voltasm-inspired) pure-CPU planners & watchdog helpers:
//   - S68-D1 (DS4_ATTN_SEL_BATCH=1): batched attn_sel + fused multi_put staging + batched multi_get KV row scatter
//   - S68-D2 (DS4_V8_ASYM_SPLIT=1, DS4_V8_UNIFY_MA_SPANS=1): Pair-0 40/24 asymmetric V8 head split + unified cls=1 spans
//   - S68-D3 (DS4_P2P_WATCHDOG_MS=30000): bounded globaltimer + host-mapped abort spin-wait watchdog (0 hot-path ops)
// Zero CUDA header dependency (100% pure-CPU unit testable).
#pragma once

#include "ds4_mla_s20.cuh"
#include "ds4_multi_attn.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define DS4_S68_HD __host__ __device__ __forceinline__
#else
#define DS4_S68_HD inline
#endif

namespace strata::ds4::s68 {

// ---------------------------------------------------------------- Watchdog policy constants (voltasm#46 pattern)
constexpr uint32_t kWdPollMask = 0xfffu;        // poll abort flag + %globaltimer every 4,096 misses (~260 us @ 64 ns)
constexpr uint32_t kWdStatusOk = 0u;
constexpr uint32_t kWdStatusHostAbort = 1u;     // host-initiated unwind (shutdown / destructor / external cancel)
constexpr uint32_t kWdStatusTimeout = 2u;       // GPU %globaltimer timeout sticky abort (drains chained kernels fast)
constexpr int64_t kWdDefaultTimeoutMs = 30000;  // 30 s default: safe for long prefill/CPU-lane, bounds peer wedges
constexpr int64_t kWdMaxTimeoutMs = 3600000;    // 1 hour upper clamp (prevents uint64_t ns overflow)

// ---------------------------------------------------------------- Env flag parsers (default ON, =0 rollback)
inline bool parse_env_default_on(const char* s) noexcept {
    return s == nullptr || s[0] == '\0' || std::atoi(s) != 0;
}

inline int64_t parse_p2p_watchdog_ms(const char* s) noexcept {
    if (s == nullptr || s[0] == '\0') return kWdDefaultTimeoutMs;
    char* end = nullptr;
    const long long v = std::strtoll(s, &end, 0);
    if (end == s) return kWdDefaultTimeoutMs;
    if (v <= 0) return 0;
    return v > kWdMaxTimeoutMs ? kWdMaxTimeoutMs : static_cast<int64_t>(v);
}

inline uint64_t watchdog_timeout_ns(int64_t ms) noexcept {
    if (ms <= 0) return 0ull;
    const int64_t clamped = ms > kWdMaxTimeoutMs ? kWdMaxTimeoutMs : ms;
    return static_cast<uint64_t>(clamped) * 1000000ull;
}

inline bool attn_sel_batch_enabled() {
    static const bool on = parse_env_default_on(std::getenv("DS4_ATTN_SEL_BATCH"));
    return on;
}

inline bool v8_asym_split_enabled() {
    static const bool on = parse_env_default_on(std::getenv("DS4_V8_ASYM_SPLIT"));
    return on;
}

inline bool v8_unify_ma_spans_enabled() {
    static const bool on = parse_env_default_on(std::getenv("DS4_V8_UNIFY_MA_SPANS"));
    return on;
}

inline int64_t p2p_watchdog_ms_setting() {
    static const int64_t ms = parse_p2p_watchdog_ms(std::getenv("DS4_P2P_WATCHDOG_MS"));
    return ms;
}

// ---------------------------------------------------------------- S68-D1: Batched attn_sel / multi_put / multi_get
struct AttnSelBatchPlan {
    bool active = false;
    int nrun = 0;
    int ng_tot = 0;
    int run_ng[kMaRows] = {};
    int run_g_off[kMaRows] = {};
    int row_run[kMaRows] = {};
    int row_pos[kMaRows] = {};
    int64_t row_g_idx[kMaRows] = {};
};

// Plans a single batched pass across all mp.nrun runs in attn_multi():
//   - Compresses all runs in 1 launch (compress_win_runs), packing completed groups contiguously into d.latent[0..ng_tot)
//   - Runs 1 batched mv(i_wk, d.latent, d.ikr, ng_tot, ...) instead of up to 64 M=1 GEMVs
//   - Scatters packed FP4p ik & FP4 ckv rows in 1 launch each (finish_rows_scatter), optionally mirroring d.mstage
// Ordering invariant: output groups j = 0..ng_tot-1 are in exact ascending (run, group) order, matching multi_put/multi_get.
inline AttnSelBatchPlan plan_attn_sel_batch(const MaPlan& mp, int ratio, bool enabled, bool eligible) noexcept {
    AttnSelBatchPlan p{};
    if (!enabled || !eligible || ratio <= 0 || mp.nrun < 2 || mp.nrun > kMaRows || mp.T < 1 || mp.T > kMaRows) {
        return p;
    }
    p.nrun = mp.nrun;
    int ng_tot = 0;
    for (int k = 0; k < mp.nrun; ++k) {
        const MaRun& u = mp.run[k];
        if (u.n < 1 || u.p0 < 0 || u.r0 < 0 || u.r0 + u.n > mp.T) return AttnSelBatchPlan{};
        const int64_t g_first = u.p0 / ratio;
        const int64_t g_end = (u.p0 + u.n) / ratio;
        const int ng = static_cast<int>(std::max<int64_t>(0, g_end - g_first));
        if (ng_tot + ng > kMaRows) return AttnSelBatchPlan{};
        p.run_g_off[k] = ng_tot;
        p.run_ng[k] = ng;
        for (int lg = 0; lg < ng; ++lg) {
            const int j = ng_tot + lg;
            const int64_t g_idx = g_first + lg;
            p.row_run[j] = k;
            p.row_g_idx[j] = g_idx;
            p.row_pos[j] = static_cast<int>(g_idx * static_cast<int64_t>(ratio));
        }
        ng_tot += ng;
    }
    p.ng_tot = ng_tot;
    p.active = true;
    return p;
}

struct KvXferRowsPlan {
    int n_rows = 0;
    int row_seq[kMaRows] = {};
    int64_t row_g_idx[kMaRows] = {};
};

// Plans exact row list for batched multi_put (gather_kv_rows) and multi_get (scatter_kv_rows).
inline KvXferRowsPlan plan_kv_xfer_rows(const int* rseq, const int64_t* rpos, int nrow, int ratio) noexcept {
    KvXferRowsPlan p{};
    if (rseq == nullptr || rpos == nullptr || nrow <= 0 || nrow > kMaRows || ratio <= 0) return p;
    for (int t = 0; t < nrow; ++t) {
        const int64_t pos = rpos[t];
        if (pos < 0) continue;
        if ((pos + 1) / ratio == pos / ratio) continue;
        const int j = p.n_rows++;
        p.row_seq[j] = rseq[t];
        p.row_g_idx[j] = pos / ratio;
    }
    return p;
}

inline bool can_fuse_multi_put_stage(const AttnSelBatchPlan& bp, bool par, int nrow, int mi, bool kv_src, int ratio,
                                     bool remote, bool vmm_slave, bool with_ik, bool ik_staged,
                                     bool pfx_match) noexcept {
    return bp.active && bp.ng_tot > 0 && par && nrow > 0 && mi == 0 && kv_src && ratio > 0 && remote && !vmm_slave &&
           (!with_ik || ik_staged) && pfx_match;
}

// ---------------------------------------------------------------- S68-D2: Asymmetric V8 head split & unified ma_spans
struct V8AsymPart {
    int h_off = 0;
    int n_heads = 0;
    mla_s20::V8DispatchPlan plan{};
};

struct V8AsymPlan {
    int n_parts = 1;
    V8AsymPart parts[2] = {};
    int max_splits = 1;
    int total_hb = 1;
    int total_kv_passes = 1;
};

// Splits non-16-divisible head counts (e.g. Pair-0 asymmetric CUDA0=40 -> h32(32) + h8(8), CUDA1=24 -> h16(16) + h8(8))
// whenever single-CTA h8 small-T decode mode is NOT requested.
// Invariant: Part 0 ALWAYS starts at h_off == 0 (uses unmodified h32/h16 kernels); Part 1 ALWAYS uses h8 at h_off == main_heads.
inline V8AsymPlan plan_v8_asym_split(int heads, int T, int total_max, int sm_cnt, size_t avail_floats, bool has_scratch,
                                     bool has_done_buf, bool h8_dec_on, bool fused_reduce_on,
                                     int64_t ctx_est = mla_s20::kV8DefaultH8MinCtxT1,
                                     int64_t h8_min_ctx_t1 = mla_s20::kV8DefaultH8MinCtxT1,
                                     bool asym_enabled = true) noexcept {
    V8AsymPlan out{};
    const auto base = mla_s20::plan_v8_dispatch(heads, T, total_max, sm_cnt, avail_floats, has_scratch, has_done_buf,
                                                h8_dec_on, fused_reduce_on, ctx_est, h8_min_ctx_t1);
    const bool h8_ctx_ok = (T >= 2) || (ctx_est >= h8_min_ctx_t1);
    const bool want_h8_dec = (T <= 6 && h8_dec_on && h8_ctx_ok);
    const bool can_asym = asym_enabled && heads >= 24 && (heads % 8) == 0 && (heads % 16) != 0 && !want_h8_dec;
    if (!can_asym) {
        out.n_parts = 1;
        out.parts[0] = {0, heads, base};
        out.max_splits = base.n_splits;
        out.total_hb = base.hb;
        out.total_kv_passes = base.hb * base.n_splits;
        return out;
    }

    const int main_heads = (heads / 16) * 16;  // 40 -> 32, 24 -> 16, 56 -> 48
    const int tail_heads = heads - main_heads; // always 8

    // Scratch part_o/part_ml is strided by full `heads`, so cap max_s identically against full_per_s.
    const size_t full_per_s = static_cast<size_t>(std::max(1, T)) * static_cast<size_t>(heads) * (512u + 2u);
    const size_t max_s_full = (has_scratch && full_per_s > 0u) ? (avail_floats / full_per_s) : 0u;
    const size_t avail_main = max_s_full * static_cast<size_t>(std::max(1, T)) * static_cast<size_t>(main_heads) * (512u + 2u);
    const size_t avail_tail = max_s_full * static_cast<size_t>(std::max(1, T)) * static_cast<size_t>(tail_heads) * (512u + 2u);

    const auto p0 = mla_s20::plan_v8_dispatch(main_heads, T, total_max, sm_cnt, avail_main, has_scratch, has_done_buf,
                                              /*h8_dec_on=*/false, fused_reduce_on, ctx_est, h8_min_ctx_t1);
    const auto p1 = mla_s20::plan_v8_dispatch(tail_heads, T, total_max, sm_cnt, avail_tail, has_scratch, has_done_buf,
                                              /*h8_dec_on=*/true, fused_reduce_on, ctx_est, h8_min_ctx_t1);

    out.n_parts = 2;
    out.parts[0] = {0, main_heads, p0};
    out.parts[1] = {main_heads, tail_heads, p1};
    out.max_splits = std::max(p0.n_splits, p1.n_splits);
    out.total_hb = p0.hb + p1.hb;
    out.total_kv_passes = p0.hb * p0.n_splits + p1.hb * p1.n_splits;
    return out;
}

// Prefill (a.gen != 0, S == 1) asymmetric head dispatch planner for sparse_attn().
inline V8AsymPlan plan_v8_asym_prefill(int heads, int T, bool asym_enabled) noexcept {
    V8AsymPlan out{};
    const bool can_asym = asym_enabled && heads >= 24 && (heads % 8) == 0 && (heads % 16) != 0;
    if (!can_asym) {
        mla_s20::V8DispatchPlan p{};
        if ((heads % 32) == 0 && T >= 16) {
            p.variant = 32;
            p.bk = 16;
        } else if ((heads % 16) == 0) {
            p.variant = 16;
            p.bk = 32;
        } else {
            p.variant = 8;
            p.bk = 16;
        }
        p.hb = heads / p.variant;
        p.n_splits = 1;
        p.fused_reduce = false;
        out.n_parts = 1;
        out.parts[0] = {0, heads, p};
        out.max_splits = 1;
        out.total_hb = p.hb;
        out.total_kv_passes = p.hb;
        return out;
    }

    const int main_heads = (heads / 16) * 16;
    const int tail_heads = heads - main_heads;
    mla_s20::V8DispatchPlan p0{};
    if ((main_heads % 32) == 0 && T >= 16) {
        p0.variant = 32;
        p0.bk = 16;
    } else {
        p0.variant = 16;
        p0.bk = 32;
    }
    p0.hb = main_heads / p0.variant;
    p0.n_splits = 1;
    p0.fused_reduce = false;

    mla_s20::V8DispatchPlan p1{};
    p1.variant = 8;
    p1.hb = tail_heads / 8;
    p1.bk = 16;
    p1.n_splits = 1;
    p1.fused_reduce = false;

    out.n_parts = 2;
    out.parts[0] = {0, main_heads, p0};
    out.parts[1] = {main_heads, tail_heads, p1};
    out.max_splits = 1;
    out.total_hb = p0.hb + p1.hb;
    out.total_kv_passes = out.total_hb;
    return out;
}

// Unified ma_spans class selector: attn_v8_split_run ignores `one`, so merging cls=1 and cls=2 avoids span shattering
// in mixed decode (n=1) + spec/verify (n=2..7) multi-conversation steps.
inline int classify_ma_run(int run_n, bool attn_few_ok, bool v8_active, bool unify_enabled) noexcept {
    if (!attn_few_ok) return 0;
    if (v8_active && unify_enabled) return 1;
    return run_n == 1 ? 1 : 2;
}

// ---------------------------------------------------------------- S68-D3: Watchdog pure predicates
DS4_S68_HD bool should_poll_watchdog(uint32_t misses) noexcept {
    return (misses & kWdPollMask) == 0u;
}

DS4_S68_HD bool watchdog_timed_out(uint64_t t0_ns, uint64_t now_ns, uint64_t timeout_ns) noexcept {
    return timeout_ns != 0ull && static_cast<uint64_t>(now_ns - t0_ns) >= timeout_ns;
}

// Pure transition for host/unit tests: preserves kWdStatusHostAbort (1), sets kWdStatusTimeout (2) on expiry.
DS4_S68_HD uint32_t watchdog_step_status(uint32_t cur_abort, uint64_t t0_ns, uint64_t now_ns,
                                         uint64_t timeout_ns) noexcept {
    if (cur_abort != kWdStatusOk) return cur_abort;
    if (watchdog_timed_out(t0_ns, now_ns, timeout_ns)) return kWdStatusTimeout;
    return kWdStatusOk;
}

}  // namespace strata::ds4::s68
