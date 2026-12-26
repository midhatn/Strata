// Copyright (c) 2026 Strata contributors (MIT).
// Wave S22-A: 0-VRAM Block-Major SoA layout helpers & host repack for IQ1_M (56 B) and IQ2_S (82 B).
// Pure C++20 header (zero CUDA dependency) shared by ds4_gguf.cu and CPU parity tests.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::ds4::gguf::bsoa_s22 {

constexpr int kIqTypeIQ2XXS = 16;
constexpr int kIqTypeIQ1S   = 19;
constexpr int kIqTypeIQ2S   = 22;
constexpr int kIqTypeIQ1M   = 29;

constexpr size_t kIq1mBlockBytes = 56u;  // qs[32] + qh[16] + scales[8]
constexpr size_t kIq2sBlockBytes = 82u;  // d[2] + qs[32] + signs[32] + qh[8] + scales[8]

// Opt-out kill-switch for IQ2_S / IQ1_M BSOA (default ON = 1; set DS4_BSOA_IQ2S_IQ1M=0 for instant rollback).
inline bool iq2s_iq1m_env_enabled(const char* raw_env = nullptr) {
    const char* e = (raw_env != nullptr) ? raw_env : std::getenv("DS4_BSOA_IQ2S_IQ1M");
    return (e == nullptr || e[0] == '\0') ? true : (std::atoi(e) != 0);
}

inline bool iq2s_iq1m_enabled() {
    static const bool on = iq2s_iq1m_env_enabled();
    return on;
}

inline bool iq_type_eligible(int ty, bool iq2s_iq1m_on) {
    if (ty == kIqTypeIQ1S || ty == kIqTypeIQ2XXS) return true;
    if (iq2s_iq1m_on && (ty == kIqTypeIQ1M || ty == kIqTypeIQ2S)) return true;
    return false;
}

inline bool iq_role_eligible(int ty, int n, int k, size_t off, bool iq2s_iq1m_on) {
    if (!iq_type_eligible(ty, iq2s_iq1m_on)) return false;
    if ((off & 15u) != 0u || n <= 0 || k <= 0 || (n % 64) != 0 || (k % 256) != 0) return false;
    const size_t nb = (size_t) (k / 256);
    return (((size_t) n * nb) & 7u) == 0u;
}

// Exact 0-VRAM BSOA stream offsets for IQ1_M (56 B/block = 32 B qs + 16 B qh + 8 B sc):
//   soa_qs: [nb * 2][N][16]  at offset 0           (16-byte aligned)
//   soa_qh: [nb][N][16]      at offset total * 32  (16-byte aligned)
//   soa_sc: [nb][N][8]       at offset total * 48  (8-byte aligned; base 16-byte aligned when N%64==0)
inline size_t iq1m_qs_off(size_t ibs, size_t half, size_t n, size_t nr) {
    return ((ibs * 2u + half) * n + nr) * 16u;
}
inline size_t iq1m_qh_off(size_t total, size_t ibs, size_t n, size_t nr) {
    return total * 32u + (ibs * n + nr) * 16u;
}
inline size_t iq1m_sc_off(size_t total, size_t ibs, size_t n, size_t nr) {
    return total * 48u + (ibs * n + nr) * 8u;
}

// Exact 0-VRAM BSOA stream offsets for IQ2_S (82 B/block = 64 B qs+signs + 16 B qh+sc + 2 B d):
//   soa_qs:   [nb * 4][N][16] at offset 0          (16-byte aligned; per ch: {qs[ib0], sg[ib0], qs[ib1], sg[ib1]})
//   soa_qhsc: [nb][N][16]     at offset total * 64 (16-byte aligned; per ch: {qh[ib0], sc[ib0], qh[ib1], sc[ib1]})
//   soa_d:    [nb][N][2]      at offset total * 80 (2-byte aligned; base 16-byte aligned when N%64==0)
inline size_t iq2s_qs_off(size_t ibs, size_t ch, size_t n, size_t nr) {
    return ((ibs * 4u + ch) * n + nr) * 16u;
}
inline size_t iq2s_qhsc_off(size_t total, size_t ibs, size_t n, size_t nr) {
    return total * 64u + (ibs * n + nr) * 16u;
}
inline size_t iq2s_d_off(size_t total, size_t ibs, size_t n, size_t nr) {
    return total * 80u + (ibs * n + nr) * 2u;
}

inline bool repack_iq1m_bsoa_host(const uint8_t* src_aos, uint8_t* dst_soa, int n, int k) {
    if (src_aos == nullptr || dst_soa == nullptr || n <= 0 || k <= 0 || (k % 256) != 0) return false;
    const size_t N = (size_t) n;
    const size_t nb = (size_t) (k / 256);
    const size_t total = N * nb;
    std::vector<uint8_t> tmp;
    if (src_aos == dst_soa) {
        tmp.assign(src_aos, src_aos + total * kIq1mBlockBytes);
        src_aos = tmp.data();
    }
    uint8_t* dst_qs = dst_soa;
    uint8_t* dst_qh = dst_soa + total * 32u;
    uint8_t* dst_sc = dst_soa + total * 48u;
    for (size_t nr = 0; nr < N; ++nr) {
        const uint8_t* row = src_aos + nr * nb * kIq1mBlockBytes;
        for (size_t ibs = 0; ibs < nb; ++ibs) {
            const uint8_t* p = row + ibs * kIq1mBlockBytes;
            const size_t idx = ibs * N + nr;
            std::memcpy(dst_qs + ((ibs * 2u + 0u) * N + nr) * 16u, p,      16);
            std::memcpy(dst_qs + ((ibs * 2u + 1u) * N + nr) * 16u, p + 16, 16);
            std::memcpy(dst_qh + idx * 16u, p + 32, 16);
            std::memcpy(dst_sc + idx * 8u,  p + 48, 8);
        }
    }
    return true;
}

inline bool unpack_iq1m_bsoa_to_aos_host(const uint8_t* src_soa, uint8_t* dst_aos, int n, int k) {
    if (src_soa == nullptr || dst_aos == nullptr || n <= 0 || k <= 0 || (k % 256) != 0) return false;
    const size_t N = (size_t) n;
    const size_t nb = (size_t) (k / 256);
    const size_t total = N * nb;
    std::vector<uint8_t> tmp;
    if (src_soa == dst_aos) {
        tmp.assign(src_soa, src_soa + total * kIq1mBlockBytes);
        src_soa = tmp.data();
    }
    const uint8_t* src_qs = src_soa;
    const uint8_t* src_qh = src_soa + total * 32u;
    const uint8_t* src_sc = src_soa + total * 48u;
    for (size_t nr = 0; nr < N; ++nr) {
        uint8_t* row = dst_aos + nr * nb * kIq1mBlockBytes;
        for (size_t ibs = 0; ibs < nb; ++ibs) {
            uint8_t* p = row + ibs * kIq1mBlockBytes;
            const size_t idx = ibs * N + nr;
            std::memcpy(p,      src_qs + ((ibs * 2u + 0u) * N + nr) * 16u, 16);
            std::memcpy(p + 16, src_qs + ((ibs * 2u + 1u) * N + nr) * 16u, 16);
            std::memcpy(p + 32, src_qh + idx * 16u, 16);
            std::memcpy(p + 48, src_sc + idx * 8u,  8);
        }
    }
    return true;
}

inline bool repack_iq2s_bsoa_host(const uint8_t* src_aos, uint8_t* dst_soa, int n, int k) {
    if (src_aos == nullptr || dst_soa == nullptr || n <= 0 || k <= 0 || (k % 256) != 0) return false;
    const size_t N = (size_t) n;
    const size_t nb = (size_t) (k / 256);
    const size_t total = N * nb;
    std::vector<uint8_t> tmp;
    if (src_aos == dst_soa) {
        tmp.assign(src_aos, src_aos + total * kIq2sBlockBytes);
        src_aos = tmp.data();
    }
    uint8_t* dst_qs   = dst_soa;
    uint8_t* dst_qhsc = dst_soa + total * 64u;
    uint8_t* dst_d    = dst_soa + total * 80u;
    for (size_t nr = 0; nr < N; ++nr) {
        const uint8_t* row = src_aos + nr * nb * kIq2sBlockBytes;
        for (size_t ibs = 0; ibs < nb; ++ibs) {
            const uint8_t* p = row + ibs * kIq2sBlockBytes;
            const size_t idx = ibs * N + nr;
            std::memcpy(dst_d + idx * 2u, p, 2);
            for (size_t ch = 0; ch < 4u; ++ch) {
                uint8_t* qdst = dst_qs + ((ibs * 4u + ch) * N + nr) * 16u;
                std::memcpy(qdst +  0, p +  2 + ch * 8u,     4);
                std::memcpy(qdst +  4, p + 34 + ch * 8u,     4);
                std::memcpy(qdst +  8, p +  2 + ch * 8u + 4, 4);
                std::memcpy(qdst + 12, p + 34 + ch * 8u + 4, 4);
            }
            uint8_t* hdst = dst_qhsc + idx * 16u;
            for (size_t ch = 0; ch < 4u; ++ch) {
                hdst[ch * 4u + 0u] = p[66 + ch * 2u + 0u];
                hdst[ch * 4u + 1u] = p[74 + ch * 2u + 0u];
                hdst[ch * 4u + 2u] = p[66 + ch * 2u + 1u];
                hdst[ch * 4u + 3u] = p[74 + ch * 2u + 1u];
            }
        }
    }
    return true;
}

inline bool unpack_iq2s_bsoa_to_aos_host(const uint8_t* src_soa, uint8_t* dst_aos, int n, int k) {
    if (src_soa == nullptr || dst_aos == nullptr || n <= 0 || k <= 0 || (k % 256) != 0) return false;
    const size_t N = (size_t) n;
    const size_t nb = (size_t) (k / 256);
    const size_t total = N * nb;
    std::vector<uint8_t> tmp;
    if (src_soa == dst_aos) {
        tmp.assign(src_soa, src_soa + total * kIq2sBlockBytes);
        src_soa = tmp.data();
    }
    const uint8_t* src_qs   = src_soa;
    const uint8_t* src_qhsc = src_soa + total * 64u;
    const uint8_t* src_d    = src_soa + total * 80u;
    for (size_t nr = 0; nr < N; ++nr) {
        uint8_t* row = dst_aos + nr * nb * kIq2sBlockBytes;
        for (size_t ibs = 0; ibs < nb; ++ibs) {
            uint8_t* p = row + ibs * kIq2sBlockBytes;
            const size_t idx = ibs * N + nr;
            std::memcpy(p, src_d + idx * 2u, 2);
            for (size_t ch = 0; ch < 4u; ++ch) {
                const uint8_t* qsrc = src_qs + ((ibs * 4u + ch) * N + nr) * 16u;
                std::memcpy(p +  2 + ch * 8u,     qsrc +  0, 4);
                std::memcpy(p + 34 + ch * 8u,     qsrc +  4, 4);
                std::memcpy(p +  2 + ch * 8u + 4, qsrc +  8, 4);
                std::memcpy(p + 34 + ch * 8u + 4, qsrc + 12, 4);
            }
            const uint8_t* hsrc = src_qhsc + idx * 16u;
            for (size_t ch = 0; ch < 4u; ++ch) {
                p[66 + ch * 2u + 0u] = hsrc[ch * 4u + 0u];
                p[74 + ch * 2u + 0u] = hsrc[ch * 4u + 1u];
                p[66 + ch * 2u + 1u] = hsrc[ch * 4u + 2u];
                p[74 + ch * 2u + 1u] = hsrc[ch * 4u + 3u];
            }
        }
    }
    return true;
}

}  // namespace strata::ds4::gguf::bsoa_s22
