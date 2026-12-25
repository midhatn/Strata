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

// Staging buffer bytes needed by producer rank 0 for async put overlap on chunk size C.
inline size_t put_stage_need_bytes(bool put_async_on, bool stream_memops_active, bool is_rank0, int n_exits,
                                   size_t hand_bytes_for_C) noexcept {
    if (!put_async_on || stream_memops_active || !is_rank0 || n_exits <= 0 || hand_bytes_for_C == 0u) return 0u;
    return (hand_bytes_for_C + 255u) & ~size_t{255u};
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
