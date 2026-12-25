// Strata cleanroom CPU low-bit expert dispatcher for strata-dsv41 (zero ggml-cpu dependency).
// Delegates GGUF block types to ds4_gg_cpu.cpp (strata::quant + ds4_q10_cpu), with bit-exact
// runtime-verified AVX-512 VNNI multi-token acceleration (ds4_iq_vnni.hpp) for
// IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, and IQ2_S on Cascade Lake+ CPUs.
#include "ds4_gguf_cpu.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
#include "ds4_iq_vnni.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace strata::ds4::gguf {

namespace {

constexpr int kTypeIQ2_XXS = 16;
constexpr int kTypeIQ2_XS  = 17;
constexpr int kTypeIQ1_S   = 19;
constexpr int kTypeIQ2_S   = 22;
constexpr int kTypeIQ1_M   = 29;

#if STRATA_DS4_IQ_VNNI_BUILT

struct FastIqCfg {
    bool ok = false;
    int fma = 0;
};

bool env_off(const char* name) {
    const char* v = std::getenv(name);
    if (v != nullptr && std::atoi(v) == 0) return true;
    const char* own = std::getenv("DS4_IQ_OWN");
    return own != nullptr && std::atoi(own) == 0;
}

bool iq1_no_pdep() {
    if (iq_vnni::pdep_slow_cpu()) return true;
    const char* v = std::getenv("DS4_IQ1_PDEP");
    return v != nullptr && std::atoi(v) == 0;
}

bool iq_verbose() {
    static const bool on = std::getenv("DS4_IQ_VERBOSE") != nullptr && std::atoi(std::getenv("DS4_IQ_VERBOSE")) != 0;
    return on;
}

// Deterministic pseudo-random weight buffer with valid finite FP16 scales where applicable.
std::vector<uint8_t> make_check_weights(int type, int rows, int nb, uint32_t seed) {
    size_t bsz = 0;
    switch (type) {
        case kTypeIQ1_S:   bsz = sizeof(block_iq1_s); break;
        case kTypeIQ1_M:   bsz = sizeof(block_iq1_m); break;
        case kTypeIQ2_XXS: bsz = sizeof(block_iq2_xxs); break;
        case kTypeIQ2_XS:  bsz = sizeof(block_iq2_xs); break;
        case kTypeIQ2_S:   bsz = sizeof(block_iq2_s); break;
        default: return {};
    }
    std::mt19937 rng(seed);
    std::vector<uint8_t> w((size_t) rows * (size_t) nb * bsz);
    for (uint8_t& b : w) b = (uint8_t) (rng() & 0xFFu);
    // Ensure FP16 block scales (d at byte 0..1 for IQ1_S, IQ2_XXS, IQ2_S) are well-behaved finite normal values.
    if (type != kTypeIQ1_M) {
        static const uint16_t kScales[8] = {0x3C00u, 0x3800u, 0x3400u, 0x3E00u, 0xBC00u, 0xB800u, 0x3000u, 0x4000u};
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < nb; ++i) {
                uint16_t d = kScales[rng() & 7u];
                std::memcpy(w.data() + ((size_t) r * (size_t) nb + (size_t) i) * bsz, &d, 2);
            }
        }
    }
    return w;
}

template <typename Fn>
bool verify_exact(int type, int rows, int n, Fn&& cand_fn) {
    IqCpu fm{};
    std::string err;
    if (!gg_cpu_fmt(type, type, n, n, fm, err)) return false;
    const int nb = n / QK_K;
    const int nt = 4;
    auto w = make_check_weights(type, rows, nb, 0x12345u + (uint32_t) type);
    if (w.empty()) return false;
    std::mt19937 rng(0x54321u + (uint32_t) type);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> xf((size_t) nt * (size_t) n);
    for (float& v : xf) v = nd(rng);
    std::vector<uint8_t> qa((size_t) nt * fm.h_bytes);
    const void* ap[4];
    for (int t = 0; t < nt; ++t) {
        gg_cpu_quant(fm.d_act, xf.data() + (size_t) t * (size_t) n, n, qa.data() + (size_t) t * fm.h_bytes);
        ap[t] = qa.data() + (size_t) t * fm.h_bytes;
    }
    std::vector<float> ref((size_t) nt * (size_t) rows, 0.0f), got((size_t) nt * (size_t) rows, 0.0f);
    float* rp[4];
    float* gp[4];
    for (int t = 0; t < nt; ++t) {
        rp[t] = ref.data() + (size_t) t * (size_t) rows;
        gp[t] = got.data() + (size_t) t * (size_t) rows;
    }
    gg_cpu_down(fm, w.data(), ap, nt, rp, 0, rows);
    // Test split r0/r1 ranges (0..rows/2 and rows/2..rows) to verify non-zero r0 offset parity as well.
    cand_fn(w.data(), fm.d_row, n, ap, nt, gp, 0, rows / 2);
    cand_fn(w.data(), fm.d_row, n, ap, nt, gp, rows / 2, rows);
    return std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0;
}

const FastIqCfg& fast_iq1s_cfg() {
    static const FastIqCfg cfg = [] {
        FastIqCfg c{};
        if (env_off("DS4_FAST_IQ1S") || !iq_vnni::vnni_cpu_ok()) return c;
        // Prefer fma_mode=1/3 (matches strata::quant bit-for-bit on x86-64 AVX2+FMA), fallback to 0/2.
        static const int kOrder[4] = {1, 3, 0, 2};
        for (int fm : kOrder) {
            if (verify_exact(kTypeIQ1_S, 64, 1024, [fm](const uint8_t* w, size_t rb, int n, const void* const* a, int nt, float* const* o, int r0, int r1) {
                    iq_vnni::iq1s_down(w, rb, n, a, nt, o, r0, r1, fm);
                })) {
                c.ok = true;
                c.fma = fm;
                if (iq_verbose()) std::fprintf(stderr, "ds4: CPU IQ1_S: Cascade Lake AVX-512 VNNI active (fma=%d, bit-exact)\n", fm);
                return c;
            }
        }
        return c;
    }();
    return cfg;
}

const FastIqCfg& fast_iq1m_cfg() {
    static const FastIqCfg cfg = [] {
        FastIqCfg c{};
        if (env_off("DS4_FAST_IQ1M") || iq1_no_pdep() || !iq_vnni::vnni_cpu_ok()) return c;
        for (int fm = 0; fm <= 1; ++fm) {
            if (verify_exact(kTypeIQ1_M, 64, 1024, [fm](const uint8_t* w, size_t rb, int n, const void* const* a, int nt, float* const* o, int r0, int r1) {
                    iq_vnni::iq1m_down(w, rb, n, a, nt, o, r0, r1, fm != 0);
                })) {
                c.ok = true;
                c.fma = fm;
                if (iq_verbose()) std::fprintf(stderr, "ds4: CPU IQ1_M: AVX-512 VNNI+BMI2 active (fma_final=%d, bit-exact)\n", fm);
                return c;
            }
        }
        return c;
    }();
    return cfg;
}

const FastIqCfg& fast_iq2xxs_cfg() {
    static const FastIqCfg cfg = [] {
        FastIqCfg c{};
        if (env_off("DS4_FAST_IQ2XXS") || iq1_no_pdep() || !iq_vnni::vnni_cpu_ok()) return c;
        if (verify_exact(kTypeIQ2_XXS, 64, 1024, [](const uint8_t* w, size_t rb, int n, const void* const* a, int nt, float* const* o, int r0, int r1) {
                iq_vnni::iq2xxs_down(w, rb, n, a, nt, o, r0, r1);
            })) {
            c.ok = true;
            if (iq_verbose()) std::fprintf(stderr, "ds4: CPU IQ2_XXS: Cascade Lake AVX-512 VNNI active (bit-exact)\n");
        }
        return c;
    }();
    return cfg;
}

const FastIqCfg& fast_iq2s_cfg() {
    static const FastIqCfg cfg = [] {
        FastIqCfg c{};
        if (env_off("DS4_FAST_IQ2S") || !iq_vnni::vnni_cpu_ok()) return c;
        if (verify_exact(kTypeIQ2_S, 64, 1024, [](const uint8_t* w, size_t rb, int n, const void* const* a, int nt, float* const* o, int r0, int r1) {
                iq_vnni::iq2s_down(w, rb, n, a, nt, o, r0, r1);
            })) {
            c.ok = true;
            if (iq_verbose()) std::fprintf(stderr, "ds4: CPU IQ2_S: Cascade Lake AVX-512 VNNI active (bit-exact)\n");
        }
        return c;
    }();
    return cfg;
}

const FastIqCfg& fast_iq2xs_cfg() {
    static const FastIqCfg cfg = [] {
        FastIqCfg c{};
        if (env_off("DS4_FAST_IQ2XS") || !iq_vnni::vnni_cpu_ok()) return c;
        for (int fm = 1; fm >= 0; --fm) {
            if (verify_exact(kTypeIQ2_XS, 64, 1024, [fm](const uint8_t* w, size_t rb, int n, const void* const* a, int nt, float* const* o, int r0, int r1) {
                    iq_vnni::iq2xs_down(w, rb, n, a, nt, o, r0, r1, fm != 0);
                })) {
                c.ok = true;
                c.fma = fm;
                if (iq_verbose()) std::fprintf(stderr, "ds4: CPU IQ2_XS: Cascade Lake AVX-512 VNNI active (fma=%d, bit-exact)\n", fm);
                return c;
            }
        }
        return c;
    }();
    return cfg;
}

#endif  // STRATA_DS4_IQ_VNNI_BUILT

}  // namespace

// Trellis CPU stubs (not used by DeepSeek-V4.1-Flash-1214 GGUF quants).
bool tq_cpu_type(int) { return false; }
int tq_cpu_act() { return -1; }
bool tq_cpu_fmt(int, int, int, int, IqCpu&, std::string& err) {
    err = "trellis expert types are not enabled in this cleanroom build";
    return false;
}
void tq_cpu_quant(const float*, int, void*) {}
void tq_cpu_gate_up(const IqCpu&, const uint8_t*, const uint8_t*, const void* const*, int, float* const*, int, int, float) {}
void tq_cpu_down(const IqCpu&, const uint8_t*, const void* const*, int, float* const*, int, int) {}

bool iq_cpu_fmt(int tg, int td, int n_embd, int n_ff, IqCpu& f, std::string& err) {
    if (gg_cpu_type(tg) && gg_cpu_type(td)) return gg_cpu_fmt(tg, td, n_embd, n_ff, f, err);
    err = "unsupported low-bit CPU expert type";
    return false;
}

void iq_cpu_quant(int act, const float* x, int k, void* dst) {
    gg_cpu_quant(act, x, k, dst);
}

void iq_cpu_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float limit) {
#if STRATA_DS4_IQ_VNNI_BUILT
    if (nt > 0 && r0 < r1 && f.n_embd > 0 && (f.n_embd % QK_K) == 0) {
        if (f.tg == kTypeIQ1_S && fast_iq1s_cfg().ok) {
            iq_vnni::iq1s_gate_up(gate, up, f.gu_row, f.n_embd, act, nt, ff, r0, r1, limit, fast_iq1s_cfg().fma);
            return;
        }
        if (f.tg == kTypeIQ1_M && fast_iq1m_cfg().ok) {
            iq_vnni::iq1m_gate_up(gate, up, f.gu_row, f.n_embd, act, nt, ff, r0, r1, limit, fast_iq1m_cfg().fma != 0);
            return;
        }
        if (f.tg == kTypeIQ2_XXS && f.gu_row == (size_t) (f.n_embd / QK_K) * sizeof(block_iq2_xxs) && fast_iq2xxs_cfg().ok) {
            iq_vnni::iq2xxs_gate_up(gate, up, f.gu_row, f.n_embd, act, nt, ff, r0, r1, limit);
            return;
        }
        if (f.tg == kTypeIQ2_XS && f.gu_row == (size_t) (f.n_embd / QK_K) * sizeof(block_iq2_xs) && fast_iq2xs_cfg().ok) {
            iq_vnni::iq2xs_gate_up(gate, up, f.gu_row, f.n_embd, act, nt, ff, r0, r1, limit, fast_iq2xs_cfg().fma != 0);
            return;
        }
        if (f.tg == kTypeIQ2_S && f.gu_row == (size_t) (f.n_embd / QK_K) * sizeof(block_iq2_s) && fast_iq2s_cfg().ok) {
            iq_vnni::iq2s_gate_up(gate, up, f.gu_row, f.n_embd, act, nt, ff, r0, r1, limit);
            return;
        }
    }
#endif
    gg_cpu_gate_up(f, gate, up, act, nt, ff, r0, r1, limit);
}

void iq_cpu_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1) {
#if STRATA_DS4_IQ_VNNI_BUILT
    if (nt > 0 && r0 < r1 && f.n_ff > 0 && (f.n_ff % QK_K) == 0) {
        if (f.td == kTypeIQ1_S && fast_iq1s_cfg().ok) {
            iq_vnni::iq1s_down(down, f.d_row, f.n_ff, hq, nt, out, r0, r1, fast_iq1s_cfg().fma);
            return;
        }
        if (f.td == kTypeIQ1_M && fast_iq1m_cfg().ok) {
            iq_vnni::iq1m_down(down, f.d_row, f.n_ff, hq, nt, out, r0, r1, fast_iq1m_cfg().fma != 0);
            return;
        }
        if (f.td == kTypeIQ2_XXS && f.d_row == (size_t) (f.n_ff / QK_K) * sizeof(block_iq2_xxs) && fast_iq2xxs_cfg().ok) {
            iq_vnni::iq2xxs_down(down, f.d_row, f.n_ff, hq, nt, out, r0, r1);
            return;
        }
        if (f.td == kTypeIQ2_XS && f.d_row == (size_t) (f.n_ff / QK_K) * sizeof(block_iq2_xs) && fast_iq2xs_cfg().ok) {
            iq_vnni::iq2xs_down(down, f.d_row, f.n_ff, hq, nt, out, r0, r1, fast_iq2xs_cfg().fma != 0);
            return;
        }
        if (f.td == kTypeIQ2_S && f.d_row == (size_t) (f.n_ff / QK_K) * sizeof(block_iq2_s) && fast_iq2s_cfg().ok) {
            iq_vnni::iq2s_down(down, f.d_row, f.n_ff, hq, nt, out, r0, r1);
            return;
        }
    }
#endif
    gg_cpu_down(f, down, hq, nt, out, r0, r1);
}

void iq_cpu_reduce_weighted(float* dst, const float* const* ys, const float* ws, int n, int dim) {
    if (dim <= 0) return;
    if (n <= 0) {
        std::memset(dst, 0, (size_t) dim * sizeof(float));
        return;
    }
#if STRATA_DS4_IQ_VNNI_BUILT
    if (iq_vnni::avx512f_cpu_ok()) {
        iq_vnni::reduce_weighted_avx512(dst, ys, ws, n, dim);
        return;
    }
#endif
    for (int e = 0; e < dim; ++e) dst[e] = ws[0] * ys[0][e];
    for (int k = 1; k < n; ++k) {
        const float wk = ws[k];
        const float* yk = ys[k];
        for (int e = 0; e < dim; ++e) dst[e] += wk * yk[e];
    }
}

bool iq_cpu_own_rows(int type) {
#if STRATA_DS4_IQ_VNNI_BUILT
    switch (type) {
        case kTypeIQ1_S:   return fast_iq1s_cfg().ok;
        case kTypeIQ1_M:   return fast_iq1m_cfg().ok;
        case kTypeIQ2_XXS: return fast_iq2xxs_cfg().ok;
        case kTypeIQ2_XS:  return fast_iq2xs_cfg().ok;
        case kTypeIQ2_S:   return fast_iq2s_cfg().ok;
        default: return false;
    }
#else
    (void) type;
    return false;
#endif
}

void iq_cpu_iq1s_rows(bool) {}

}  // namespace strata::ds4::gguf
