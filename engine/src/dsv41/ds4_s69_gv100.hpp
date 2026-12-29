// Cleanroom Wave S69 GV100 (sm_70) policy helpers for strata-dsv41:
//   - S69-J1 (DS4_CUDA_STACK_BYTES): opt-in per-device cudaLimitStackSize reclaim before expert/KV sizing.
//   - S69-H1 (DS4_UNIFORM_CARVEOUT=0|1|2): opt-in uniform MaxShared (96K/32K) carveout for GV100 Law 4.1.
//   - S69-H3 (DS4_HC_MSN_WIDE_MIN_T, DS4_AR2_MAX_BLOCKS): GV100 Law 4.4 CTA widening for hc_msn & ar2 pull-post.
#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace strata::ds4::s69 {

// ---- S69-J1: Opt-in per-device CUDA ABI call stack reclaim (DS4_CUDA_STACK_BYTES, default 0 = untouched) ----

inline constexpr unsigned long long kMinCudaStackBytes = 64ull;
inline constexpr unsigned long long kMaxCudaStackBytes = 65536ull;

// Strict unsigned decimal parser: rejects empty strings, signs, whitespace, suffixes, and uint64 overflow.
inline bool parse_cuda_stack_bytes(std::string_view text, unsigned long long& bytes) {
    if (text.empty()) return false;
    const char* beg = text.data();
    const char* end = beg + text.size();
    unsigned long long v = 0;
    const auto res = std::from_chars(beg, end, v);
    if (res.ec != std::errc{} || res.ptr != end) return false;
    bytes = v;
    return true;
}

struct CudaStackPolicy {
    bool specified = false;
    bool valid = true;
    bool apply = false;
    unsigned long long requested = 0;
    size_t target_bytes = 0;
};

inline CudaStackPolicy parse_cuda_stack_policy(const char* env_val) {
    CudaStackPolicy p{};
    if (env_val == nullptr || env_val[0] == '\0') return p;
    p.specified = true;
    unsigned long long req = 0;
    if (!parse_cuda_stack_bytes(env_val, req)) {
        p.valid = false;
        return p;
    }
    p.requested = req;
    if (req == 0ull) return p;
    p.apply = true;
    p.target_bytes = (size_t) std::min(std::max(req, kMinCudaStackBytes), kMaxCudaStackBytes);
    return p;
}

inline CudaStackPolicy cuda_stack_policy() {
    return parse_cuda_stack_policy(std::getenv("DS4_CUDA_STACK_BYTES"));
}

// ---- S69-H1: GV100 Law 4.1 uniform SMEM/L1 carveout (DS4_UNIFORM_CARVEOUT=0|1|2, default 0 = off) ----

enum class UniformCarveoutMode : int {
    kOff = 0,
    kGlue = 1,
    kGlueAndDense = 2,
};

inline UniformCarveoutMode parse_uniform_carveout_mode(const char* env_val) {
    if (env_val == nullptr || env_val[0] == '\0') return UniformCarveoutMode::kOff;
    int v = 0;
    const std::string_view sv(env_val);
    const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), v);
    if (res.ec != std::errc{} || res.ptr != sv.data() + sv.size() || v <= 0)
        return UniformCarveoutMode::kOff;
    return v == 1 ? UniformCarveoutMode::kGlue : UniformCarveoutMode::kGlueAndDense;
}

inline UniformCarveoutMode uniform_carveout_mode() {
    static const UniformCarveoutMode m = parse_uniform_carveout_mode(std::getenv("DS4_UNIFORM_CARVEOUT"));
    return m;
}

inline const char* uniform_carveout_mode_name(UniformCarveoutMode m) {
    switch (m) {
        case UniformCarveoutMode::kGlue:         return "glue";
        case UniformCarveoutMode::kGlueAndDense: return "glue+dense";
        case UniformCarveoutMode::kOff:
        default:                                 return "off";
    }
}

inline bool carveout_applies_glue(int mode) { return mode >= (int) UniformCarveoutMode::kGlue; }
inline bool carveout_applies_dense(int mode) { return mode >= (int) UniformCarveoutMode::kGlueAndDense; }
inline bool carveout_supported_cc(int cc_major) { return cc_major >= 7; }

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDACC__)
template <typename KernelFn>
inline int set_max_shared_carveout(KernelFn fn) noexcept {
    return cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared) == cudaSuccess
               ? 1
               : 0;
}
#endif

// ---- S69-H3: GV100 Law 4.4 CTA widening for hc_msn_wide & ar2_p2p_pull_post ----

inline constexpr int kDefaultHcMsnWideMinT = 16;
inline constexpr int kHcMsnWideTargetMaxCtas = 80;
inline constexpr int kDefaultAr2PullMaxBlocks = 80;
inline constexpr int kMinAr2PullMaxBlocks = 1;
inline constexpr int kMaxAr2PullMaxBlocks = 256;

inline int parse_hc_msn_wide_min_t(const char* env_val) {
    if (env_val == nullptr || env_val[0] == '\0') return kDefaultHcMsnWideMinT;
    int v = 0;
    const std::string_view sv(env_val);
    const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), v);
    if (res.ec != std::errc{} || res.ptr != sv.data() + sv.size() || v <= 0)
        return kDefaultHcMsnWideMinT;
    return v;
}

inline int hc_msn_wide_min_t() {
    static const int v = parse_hc_msn_wide_min_t(std::getenv("DS4_HC_MSN_WIDE_MIN_T"));
    return v;
}

// Pick the smallest KCOLS in {1, 2, 3, 6} whose total CTA count ((n_mix / KCOLS) + 1) * T fits within a single
// GV100 wave (<= target_max_ctas = 80). For n_mix=24 and T in 1..16 this yields 25..80 CTAs with <= 1 CTA/SM,
// minimal bottleneck-SM columns, and exact Wave S11 KCOLS=6 behavior for T >= 16.
inline int choose_hc_msn_wide_kcols(int T, int n_mix, int target_max_ctas = kHcMsnWideTargetMaxCtas) {
    if (T <= 0 || n_mix != 24 || T >= 16) return 6;
    const int cap = std::max(25, target_max_ctas);
    constexpr int kCandidates[4] = {1, 2, 3, 6};
    for (int kcols : kCandidates) {
        const int nmb = (n_mix + kcols - 1) / kcols;
        if ((nmb + 1) * T <= cap) return kcols;
    }
    return 6;
}

struct HcMsnWidePlan {
    bool use_wide = false;
    int kcols = 6;
    int nmb = 0;
    int grid_x = 0;
    int grid_y = 0;
    int total_ctas = 0;
};

inline HcMsnWidePlan plan_hc_msn_wide(bool wide_on, int min_t, int T, int n_mix, int hc, int dim,
                                      int target_max_ctas = kHcMsnWideTargetMaxCtas) {
    HcMsnWidePlan pl{};
    if (!wide_on || min_t <= 0 || T < min_t || n_mix != 24 || hc != 4 || dim <= 0 || (dim & 3) != 0)
        return pl;
    pl.use_wide = true;
    pl.kcols = choose_hc_msn_wide_kcols(T, n_mix, target_max_ctas);
    pl.nmb = (n_mix + pl.kcols - 1) / pl.kcols;
    pl.grid_x = pl.nmb + 1;
    pl.grid_y = T;
    pl.total_ctas = pl.grid_x * pl.grid_y;
    return pl;
}

inline int parse_ar2_pull_max_blocks(const char* env_val) {
    if (env_val == nullptr || env_val[0] == '\0') return kDefaultAr2PullMaxBlocks;
    int v = 0;
    const std::string_view sv(env_val);
    const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), v);
    if (res.ec != std::errc{} || res.ptr != sv.data() + sv.size() || v <= 0)
        return kDefaultAr2PullMaxBlocks;
    return std::min(std::max(v, kMinAr2PullMaxBlocks), kMaxAr2PullMaxBlocks);
}

inline int ar2_pull_post_max_blocks() {
    static const int v = parse_ar2_pull_max_blocks(std::getenv("DS4_AR2_MAX_BLOCKS"));
    return v;
}

inline int effective_ar2_pull_max_blocks(int explicit_max_blocks, int default_max_blocks) {
    if (explicit_max_blocks > 0) return explicit_max_blocks;
    return std::min(std::max(default_max_blocks, kMinAr2PullMaxBlocks), kMaxAr2PullMaxBlocks);
}

}  // namespace strata::ds4::s69
