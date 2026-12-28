// Wave S21 Track 7: MemOps-free Copy-Engine + NVLink NV6 stage handoff policy & state machine.
// Zero CUDA Driver API / cuStreamWaitValue32 dependencies; safe with DS4_STREAM_MEMOPS=0.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::ds4::handoff_s21 {

// DS4_HANDOFF_NV6_GET=1 (opt-in, default 0):
// When DS4_STREAM_MEMOPS=0, rank 0 pulls the stage handoff via Copy-Engine cudaMemcpyAsync(H2D)
// and rank 1 pulls directly from rank 0 over NVLink NV6 via cudaMemcpyPeerAsync (0% SM cycles,
// cuts consumer PCIe Gen3 x8 traffic in half, zero cuStreamWaitValue32).
inline bool nv6_get_env_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("DS4_HANDOFF_NV6_GET");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

// DS4_HANDOFF_PUT_ASYNC=1 (opt-in, default 0):
// When DS4_STREAM_MEMOPS=0, stage-exit producer rank 0 performs a fast HBM2 D2D copy (~0.2 ms)
// into a borrowed staging buffer and runs the ~27 ms PCIe D2H copy + hand_flag signal on c.dma_st
// asynchronously while compute stream `s` immediately starts the next chunk.
inline bool put_async_env_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("DS4_HANDOFF_PUT_ASYNC");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

struct HandoffCeConfig {
    bool stream_memops_active = false;
    bool nv6_get_on = false;
    bool put_async_on = false;
    bool has_dma_st = false;
    bool grp_p2p_ok = false;
    bool has_nv6_flags = false;
    int grp_nm = 1;
    size_t put_stage_bytes = 0;
};

// Consumer CE-H2D + NVLink NV6 broadcast eligibility (strictly MemOps=0 path).
inline bool use_ce_nv6_get(const HandoffCeConfig& cfg) noexcept {
    return !cfg.stream_memops_active && cfg.nv6_get_on;
}

// Whether consumer TP=2 group uses NVLink NV6 rank0->rank1 broadcast under CE get.
inline bool use_nv6_broadcast_get(const HandoffCeConfig& cfg) noexcept {
    return use_ce_nv6_get(cfg) && cfg.grp_nm == 2 && cfg.grp_p2p_ok && cfg.has_nv6_flags;
}

// Producer effective ack count for consumer group `next`:
// When consumer runs NV6 broadcast, only rank 0 touches host `a.hand[hidx]` and writes hand_ack[0];
// rank 1 pulls from rank 0 over NVLink and writes c0.nv6_ack instead.
inline int effective_consumer_acks(const HandoffCeConfig& next_cfg) noexcept {
    return use_nv6_broadcast_get(next_cfg) ? 1 : next_cfg.grp_nm;
}

// Wave S29: DS4_HANDOFF_FP16=1 (opt-in, default 0; enabled in launch-wave-s29.sh):
// Packs inter-stage 4-stream mHC FP32 hidden state h[T, hc, dim] into FP16 + per-row FP32 absmax scale
// (1CatRT #2345 mla_mhc_pp_fused.cuh math: max_rel_err < 5e-4, 2.00x less PCIe D2H, cross-socket UPI H2D & NV6 traffic,
// 0 B extra VRAM by reusing borrowed c.put_stage on producer and consumer rank 0).
inline bool handoff_fp16_env_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("DS4_HANDOFF_FP16");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

struct Fp16HandoffLayout {
    size_t n_rows = 0;
    size_t fp16_bytes = 0;
    size_t scale_off = 0;
    size_t scale_bytes = 0;
    size_t total_bytes = 0;
};

inline Fp16HandoffLayout fp16_handoff_layout(int T, int hc, int dim) noexcept {
    Fp16HandoffLayout l{};
    if (T <= 0 || hc <= 0 || dim <= 0) return l;
    l.n_rows = (size_t) T * (size_t) hc;
    l.fp16_bytes = l.n_rows * (size_t) dim * 2u;
    l.scale_off = (l.fp16_bytes + 255u) & ~size_t{255u};
    l.scale_bytes = l.n_rows * sizeof(float);
    l.total_bytes = ((l.scale_off + l.scale_bytes) + 255u) & ~size_t{255u};
    return l;
}

// Symmetric producer/consumer eligibility predicate: guarantees producer & consumer agree 100% on wire format.
inline bool can_use_fp16_handoff(bool env_on, bool stream_memops_active, bool nv6_get_on, bool put_async_on,
                                 bool prod_has_stage, size_t prod_stage_bytes,
                                 bool cons0_has_stage, size_t cons0_stage_bytes,
                                 int T, int hc, int dim, size_t extra_tail_bytes) noexcept {
    if (!env_on || stream_memops_active || !nv6_get_on || !put_async_on) return false;
    if (!prod_has_stage || !cons0_has_stage || T <= 0 || hc <= 0 || dim <= 0 || (dim & 7) != 0) return false;
    const auto lay = fp16_handoff_layout(T, hc, dim);
    return lay.total_bytes > 0u &&
           prod_stage_bytes >= lay.total_bytes + extra_tail_bytes &&
           cons0_stage_bytes >= lay.total_bytes;
}

// Wave S42-A: Direct 2.00x FP16+Async-DMA handoff without NV6 cross-rank synchronization (100% deadlock-free!).
// Producer rank 0 packs into its own c.put_stage and async-D2Hs 83.9 MB on c.dma_st; every consumer rank independently
// CE-H2Ds 83.9 MB into its OWN c.put_stage and unpacks locally into c.h. Zero nv6_flag / nv6_ack hazards!
inline bool can_use_fp16_handoff_direct(bool env_on, bool stream_memops_active, bool nv6_get_on, bool put_async_on,
                                        bool prod_has_stage, size_t prod_stage_bytes,
                                        bool all_cons_have_stage, size_t min_cons_stage_bytes,
                                        int T, int hc, int dim, size_t extra_tail_bytes) noexcept {
    if (!env_on || stream_memops_active || nv6_get_on || !put_async_on) return false;
    if (!prod_has_stage || !all_cons_have_stage || T <= 0 || hc <= 0 || dim <= 0 || (dim & 7) != 0) return false;
    const auto lay = fp16_handoff_layout(T, hc, dim);
    return lay.total_bytes > 0u &&
           prod_stage_bytes >= lay.total_bytes + extra_tail_bytes &&
           min_cons_stage_bytes >= lay.total_bytes;
}

// Staging buffer bytes needed for async put / Wave S42-A direct FP16 handoff on chunk size C.
inline size_t put_stage_need_bytes(bool put_async_on, bool stream_memops_active, bool is_rank0, int n_exits,
                                   size_t hand_bytes_for_C) noexcept {
    if (!put_async_on || stream_memops_active || !is_rank0 || n_exits <= 0 || hand_bytes_for_C == 0u) return 0u;
    return (hand_bytes_for_C + 255u) & ~size_t{255u};
}

// Compact FP16+tail staging buffer bytes (Wave S42-A): allocates ~88 MiB (instead of 172 MiB) on every GPU
// participating in stage entry or exit when DS4_HANDOFF_FP16=1 + DS4_HANDOFF_PUT_ASYNC=1 + DS4_HANDOFF_NV6_GET=0.
inline size_t put_stage_need_bytes_fp16_direct(bool env_on, bool put_async_on, bool nv6_get_on,
                                               bool stream_memops_active, int C, int hc, int dim,
                                               size_t extra_tail_bytes) noexcept {
    if (!env_on || !put_async_on || nv6_get_on || stream_memops_active || C <= 0 || hc <= 0 || dim <= 0) return 0u;
    const auto lay = fp16_handoff_layout(C, hc, dim);
    if (lay.total_bytes == 0u) return 0u;
    return ((lay.total_bytes + extra_tail_bytes) + 255u) & ~size_t{255u};
}

// Whether producer rank 0 can offload this chunk's D2H handoff onto c.dma_st.
inline bool can_use_async_put(const HandoffCeConfig& cfg, size_t payload_bytes) noexcept {
    return !cfg.stream_memops_active && cfg.put_async_on && cfg.has_dma_st && payload_bytes > 0u &&
           cfg.put_stage_bytes >= payload_bytes;
}

// Pure-CPU verification model of the MemOps-free event + flag synchronization protocol.
// Tracks WAR/RAW hazards across:
//   - c.put_stage (written on compute stream `s`, read on `c.dma_st`, fenced by ev_put_a / ev_put_done)
//   - c.hand[hidx] (ping-pong 2-slot host buffer, fenced by hand_flag & hand_ack[0..eff_nnext-1])
//   - rank 0 c.h/pre/topk/cand (written by H2D, read by rank 1 NV6 peer copy, fenced by nv6_flag / nv6_ack)
struct HandoffSyncTracker {
    bool put_stage_in_flight = false;
    bool put_stage_overwritten_hazard = false;
    bool nv6_in_flight = false;
    bool nv6_war_hazard = false;
    uint32_t nv6_seq = 0;
    uint32_t nv6_pending_seq = 0;
    uint32_t nv6_flag_val = 0;
    uint32_t nv6_ack_val = 0;
    uint64_t async_puts = 0;
    uint64_t sync_puts = 0;
    uint64_t ce_gets_r0 = 0;
    uint64_t nv6_gets_r1 = 0;

    // Producer rank 0: wait prior ev_put_done before reusing c.put_stage, copy D2D on `s`, launch D2H on `dma_st`.
    void producer_submit_async_put(bool waited_ev_put_done) noexcept {
        if (put_stage_in_flight && !waited_ev_put_done) {
            put_stage_overwritten_hazard = true;
        }
        put_stage_in_flight = true;
        ++async_puts;
    }

    void producer_complete_dma_put() noexcept {
        put_stage_in_flight = false;
    }

    void producer_submit_sync_put() noexcept {
        ++sync_puts;
    }

    // Consumer rank 0: CE H2D from host handoff buffer, signal nv6_flag = ++nv6_seq if TP=2 NV6 active.
    uint32_t consumer_r0_ce_get(bool nv6_broadcast) noexcept {
        ++ce_gets_r0;
        if (!nv6_broadcast) return 0u;
        ++nv6_seq;
        nv6_flag_val = nv6_seq;
        nv6_pending_seq = nv6_seq;
        nv6_in_flight = true;
        return nv6_seq;
    }

    // Consumer rank 1: wait nv6_flag >= seq, peer-copy over NV6, signal nv6_ack = seq.
    bool consumer_r1_nv6_get(uint32_t seq) noexcept {
        if (nv6_flag_val < seq) return false;
        ++nv6_gets_r1;
        nv6_ack_val = seq;
        nv6_in_flight = false;
        return true;
    }

    // Consumer rank 0 before any in-place write to c.h / c.topk / c.cand (engram_gate, indexer, hc_post, next entry):
    // Must wait nv6_ack >= nv6_pending_seq before overwriting!
    void consumer_r0_wait_nv6_ack() noexcept {
        if (nv6_pending_seq != 0u) {
            if (nv6_ack_val < nv6_pending_seq) {
                nv6_war_hazard = true;
            }
            nv6_pending_seq = 0u;
        }
    }

    void consumer_r0_write_inplace() noexcept {
        if (nv6_pending_seq != 0u || nv6_in_flight) {
            nv6_war_hazard = true;
        }
    }

    bool clean() const noexcept {
        return !put_stage_overwritten_hazard && !nv6_war_hazard && !put_stage_in_flight && nv6_pending_seq == 0u;
    }
};

}   // namespace strata::ds4::handoff_s21
