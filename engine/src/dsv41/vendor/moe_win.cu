// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/dsv41/vendor/moe_win.cu - the window's expert grouping kernel.
// Extracted from Project Maya's src/kernels/cuda/glm_fast.cu (MIT, see third_party/project-maya/NOTICE.md).
#include "../ds4_launch.h"   // strata_ds4_launch: <<<>>> on CUDA and HIP, a dispatch on Metal
#include "../ds4_s69_gv100.hpp"
#include "strata/dsv41/moe_win.hpp"
#include <cstdio>
#include <cstdlib>

namespace strata::dsv41k::glmf {
namespace {
constexpr int kWinEnt = kMaxWinTokens * 8;

// the entries grouped by expert slot (in order of first appearance), each group's members in entry order (t * 8 + i)
// (the tables in shared memory: as locals they were a 2.6 KB stack a thread, which the driver reserves for every thread
// the device can hold - ~420 MB on a V100 - and a launch failed "out of memory" once the expert pool had the rest)
constexpr int kHash = 1024;   // >= 2 * kWinEnt (load factor <= 0.5)

__global__ void moe_win_group_kernel(const MoeWin w) {
    __shared__ unsigned long long gp[kWinEnt], pp[kWinEnt];
    __shared__ int cnt[kWinEnt], gof[kWinEnt], fill[kWinEnt + 1], htab[kHash];
    const int nent = w.T * 8;
    for (int e = (int) threadIdx.x; e < nent; e += (int) blockDim.x)
        pp[e] = (e & 7) < w.k ? w.plan_ptr[e] : 0ull;
    for (int h = (int) threadIdx.x; h < kHash; h += (int) blockDim.x)
        htab[h] = -1;
    __syncthreads();
    if (threadIdx.x != 0) return;
    int ng = 0;
    for (int e = 0; e < nent; ++e) {
        gof[e] = -1;
        const unsigned long long p = pp[e];
        if (p == 0ull) continue;
        unsigned h = (unsigned) ((p >> 8) ^ (p >> 18)) & (kHash - 1);
        int g;
        for (;;) {
            g = htab[h];
            if (g < 0) {
                g = ng;
                htab[h] = g;
                gp[ng] = p;
                cnt[ng++] = 0;
                break;
            }
            if (gp[g] == p) break;
            h = (h + 1u) & (kHash - 1);
        }
        ++cnt[g];
        gof[e] = g;
    }
    fill[0] = 0;
    for (int g = 0; g < ng; ++g) {
        w.grp_ptr[g] = gp[g];
        w.grp_start[g] = fill[g];
        fill[g + 1] = fill[g] + cnt[g];
    }
    w.grp_start[ng] = fill[ng];
    for (int e = 0; e < nent; ++e)
        if (gof[e] >= 0) w.grp_ent[fill[gof[e]]++] = e;
    *w.n_groups = ng;
}
}  // namespace

void moe_win_group(const MoeWin& w, cudaStream_t s) {
    strata_ds4_launch(moe_win_group_kernel, 1, 32, 0, s, w);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dsv41: moe_win_group: %s\n", cudaGetErrorString(e));
        std::abort();
    }
}

int apply_uniform_carveout(int mode) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && defined(__CUDACC__)
    if (!strata::ds4::s69::carveout_applies_glue(mode)) return 0;
    return strata::ds4::s69::set_max_shared_carveout(moe_win_group_kernel);
#else
    (void) mode;
    return 0;
#endif
}
}  // namespace strata::dsv41k::glmf
