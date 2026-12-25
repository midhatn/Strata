// Copyright (c) 2026 Strata contributors (MIT).
// Wave S16 Silicon Verification & Microbenchmark for:
//   - P0: pack_touched_x_kernel (7-GPU 40 MB -> 0.60 MB D2H, Variant A mapped THP vs Variant B scratch+DMA)
//   - P1: ds4_ar_s16.cuh (Pure-GPU 100%-Graphable Split-8 NV6+Host-SHM AR, 2-kernel Fused HcPost,
//         Dual-Xeon L3-DDIO CPU-Switch WB vs WC out_buf A/B, and 100%-Graphable EP Host-SHM All-to-All).
//
// Usage:
//   --single-gpu          (default) Runs strictly on CUDA device 0 of CUDA_VISIBLE_DEVICES (safe on disjoint slot!).
//   --multi-gpu 4|8       Runs full 4-GPU [0..3] (0-UPI) or 8-GPU [0..7] collective silicon parity & A/B bench
//                         (requires exclusive idle rig!).

#include "ds4_cpu_s16.cuh"
#include "ds4_ar_s16.cuh"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::ds4;
using namespace strata::ds4::ar16;

namespace {

int g_fail = 0;

#define CK(expr)                                                                                      \
    do {                                                                                              \
        cudaError_t _e = (expr);                                                                      \
        if (_e != cudaSuccess) {                                                                      \
            std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s (%s)\n", __FILE__, __LINE__, #expr,           \
                         cudaGetErrorString(_e));                                                     \
            std::exit(2);                                                                             \
        }                                                                                             \
    } while (0)

#define CHECK(cond, msg)                                                                              \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                    \
            ++g_fail;                                                                                 \
        }                                                                                             \
    } while (0)

void host_hc_post_ref(const float* v, const float* res, const float* post, const float* comb,
                      float* out, int T, int dim, int hc) {
    for (int t = 0; t < T; ++t) {
        const float* vv = v + (size_t) t * dim;
        const float* rr = res + (size_t) t * hc * dim;
        float* oo = out + (size_t) t * hc * dim;
        const float* pp = post + (size_t) t * 8;
        const float* cc = comb + (size_t) t * 64;
        for (int kk = 0; kk < hc; ++kk) {
            for (int e = 0; e < dim; ++e) {
                float a = pp[kk] * vv[e];
                for (int j = 0; j < hc; ++j) a = std::fma(cc[j * hc + kk], rr[(size_t) j * dim + e], a);
                oo[(size_t) kk * dim + e] = a;
            }
        }
    }
}

void bench_p0_pack_touched_x(int dev) {
    std::printf("\n=== [P0] pack_touched_x_kernel 7-GPU D2H Silicon A/B (dev=%d) ===\n", dev);
    CK(cudaSetDevice(dev));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    const int T = 2048, D = 5120;
    const size_t full_bytes = (size_t) T * D * sizeof(float);  // 40.0 MiB prefill chunk
    std::vector<float> h_src((size_t) T * D);
    for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = (float) ((int) (i % 1021) - 510) * 0.015625f;

    float* d_x = nullptr;
    float* d_acc = nullptr;
    float* d_scratch = nullptr;
    int* d_idx_dev = nullptr;
    CK(cudaMalloc(&d_x, full_bytes));
    CK(cudaMalloc(&d_acc, full_bytes));
    CK(cudaMalloc(&d_scratch, 256ull * D * sizeof(float)));
    CK(cudaMalloc(&d_idx_dev, 256ull * sizeof(int)));
    CK(cudaMemcpy(d_x, h_src.data(), full_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_acc, h_src.data(), full_bytes, cudaMemcpyHostToDevice));

    // Resolve local NUMA node for realistic WB THP placement
    int numa = 0;
    char bus[64] = {};
    if (cudaDeviceGetPCIBusId(bus, sizeof(bus), dev) == cudaSuccess) {
        const int nn = os::pci_numa_node(bus);
        if (nn >= 0) numa = nn;
    }

    MappedHostBuf h_full_wb, h_packed_wb, h_idx_wb;
    CHECK(h_full_wb.alloc_wb(full_bytes, numa), "alloc_wb full 40 MB");
    CHECK(h_packed_wb.alloc_wb(256ull * D * sizeof(float), numa), "alloc_wb packed");
    CHECK(h_idx_wb.alloc_wb(256ull * sizeof(int), numa), "alloc_wb idx");

    // 1. Baseline: full 40.0 MB D2H cudaMemcpyAsync (S15C behavior)
    for (int i = 0; i < 3; ++i) CK(cudaMemcpyAsync(h_full_wb.h_ptr, d_x, full_bytes, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    const int base_iters = 20;
    const auto tb0 = std::chrono::steady_clock::now();
    for (int i = 0; i < base_iters; ++i) {
        CK(cudaMemcpyAsync(h_full_wb.h_ptr, d_x, full_bytes, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }
    const double base_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tb0).count() / base_iters;
    std::printf("  Baseline S15C Full D2H (2048x5120 = 40.0 MB): %6.3f ms (%.2f GB/s)\n",
                base_ms, (double) full_bytes / (base_ms * 1e6));

    // 2. Sparse-packed Variant A (0 B VRAM mapped posted write) vs Variant B (device scratch + CE DMA)
    const int counts[] = {8, 30, 128};
    for (int nt : counts) {
        int* h_idx = reinterpret_cast<int*>(h_idx_wb.h_ptr);
        for (int r = 0; r < nt; ++r) h_idx[r] = (r * 13 + 5) % T;
        CK(cudaMemcpy(d_idx_dev, h_idx, (size_t) nt * sizeof(int), cudaMemcpyHostToDevice));

        // Parity check Variant A (0 B VRAM mapped THP)
        std::memset(h_packed_wb.h_ptr, 0, (size_t) nt * D * sizeof(float));
        launch_pack_touched_x(d_x, reinterpret_cast<const int*>(h_idx_wb.d_ptr),
                              reinterpret_cast<float*>(h_packed_wb.d_ptr), nt, T, D, st);
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < nt; ++r) {
            const float* ref = h_src.data() + (size_t) h_idx[r] * D;
            const float* got = reinterpret_cast<const float*>(h_packed_wb.h_ptr) + (size_t) r * D;
            CHECK(std::memcmp(ref, got, (size_t) D * sizeof(float)) == 0, "pack_touched_x Variant A 0-ULP");
        }

        // Parity check Variant B (device scratch + CE DMA)
        std::memset(h_packed_wb.h_ptr, 0, (size_t) nt * D * sizeof(float));
        launch_pack_touched_x(d_x, d_idx_dev, d_scratch, nt, T, D, st);
        CK(cudaMemcpyAsync(h_packed_wb.h_ptr, d_scratch, (size_t) nt * D * sizeof(float), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < nt; ++r) {
            const float* ref = h_src.data() + (size_t) h_idx[r] * D;
            const float* got = reinterpret_cast<const float*>(h_packed_wb.h_ptr) + (size_t) r * D;
            CHECK(std::memcmp(ref, got, (size_t) D * sizeof(float)) == 0, "pack_touched_x Variant B 0-ULP");
        }

        // Benchmark Variant A (0 B VRAM mapped THP)
        const int iters = 100;
        for (int i = 0; i < 10; ++i) {
            launch_pack_touched_x(d_x, reinterpret_cast<const int*>(h_idx_wb.d_ptr),
                                  reinterpret_cast<float*>(h_packed_wb.d_ptr), nt, T, D, st);
        }
        CK(cudaStreamSynchronize(st));
        const auto ta0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            launch_pack_touched_x(d_x, reinterpret_cast<const int*>(h_idx_wb.d_ptr),
                                  reinterpret_cast<float*>(h_packed_wb.d_ptr), nt, T, D, st);
            CK(cudaStreamSynchronize(st));
        }
        const double ms_a = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - ta0).count() / iters;

        // Benchmark Variant B (scratch + CE DMA)
        const auto tc0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            launch_pack_touched_x(d_x, d_idx_dev, d_scratch, nt, T, D, st);
            CK(cudaMemcpyAsync(h_packed_wb.h_ptr, d_scratch, (size_t) nt * D * sizeof(float), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
        }
        const double ms_b = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tc0).count() / iters;

        const double mb = (double) nt * D * 4.0 / (1024.0 * 1024.0);
        std::printf("  n_touched=%3d (%.2f MB): VarA(0-VRAM mapped)=%6.3f ms (%5.1fx) | VarB(scratch+DMA)=%6.3f ms (%5.1fx)\n",
                    nt, mb, ms_a, base_ms / ms_a, ms_b, base_ms / ms_b);

        // Wave S17 P0: Benchmark & 0-ULP parity check for scatter_add_touched_out_kernel (1 fused mapped kernel vs 2x H2D + add)
        std::vector<float> h_out_ref(full_bytes / sizeof(float));
        CK(cudaMemcpy(d_acc, h_src.data(), full_bytes, cudaMemcpyHostToDevice));
        const float* h_add = reinterpret_cast<const float*>(h_packed_wb.h_ptr);
        launch_scatter_add_touched_out(d_acc, reinterpret_cast<const float*>(h_packed_wb.d_ptr),
                                       reinterpret_cast<const int*>(h_idx_wb.d_ptr), nt, T, D, st);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(h_out_ref.data(), d_acc, full_bytes, cudaMemcpyDeviceToHost));
        for (int r = 0; r < nt; ++r) {
            const int tok = h_idx[r];
            for (int d = 0; d < D; ++d) {
                const float expect = h_src[(size_t) tok * D + d] + h_add[(size_t) r * D + d];
                if (h_out_ref[(size_t) tok * D + d] != expect) {
                    CHECK(false, "scatter_add_touched_out_kernel 0-ULP exact");
                    break;
                }
            }
        }
        for (int i = 0; i < 10; ++i) {
            launch_scatter_add_touched_out(d_acc, reinterpret_cast<const float*>(h_packed_wb.d_ptr),
                                           reinterpret_cast<const int*>(h_idx_wb.d_ptr), nt, T, D, st);
        }
        CK(cudaStreamSynchronize(st));
        const auto ts0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            launch_scatter_add_touched_out(d_acc, reinterpret_cast<const float*>(h_packed_wb.d_ptr),
                                           reinterpret_cast<const int*>(h_idx_wb.d_ptr), nt, T, D, st);
            CK(cudaStreamSynchronize(st));
        }
        const double ms_sc_mapped = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - ts0).count() / iters;

        const auto td0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            CK(cudaMemcpyAsync(d_idx_dev, h_idx, (size_t) nt * sizeof(int), cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_scratch, h_packed_wb.h_ptr, (size_t) nt * D * sizeof(float), cudaMemcpyHostToDevice, st));
            launch_scatter_add_touched_out(d_acc, d_scratch, d_idx_dev, nt, T, D, st);
            CK(cudaStreamSynchronize(st));
        }
        const double ms_sc_staged = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - td0).count() / iters;
        std::printf("    H2D return n=%3d: MappedFused=%6.3f ms vs 2xH2D+Add=%6.3f ms (%.2fx)\n",
                    nt, ms_sc_mapped, ms_sc_staged, ms_sc_staged / ms_sc_mapped);
    }

    h_full_wb.free();
    h_packed_wb.free();
    h_idx_wb.free();
    CK(cudaFree(d_x));
    CK(cudaFree(d_acc));
    CK(cudaFree(d_scratch));
    CK(cudaFree(d_idx_dev));
    CK(cudaStreamDestroy(st));
}

void test_single_gpu_collective_loopback(int dev) {
    std::printf("\n=== [P1] Single-GPU Collective Kernel, Graph & WB-vs-WC Silicon Check (dev=%d) ===\n", dev);
    CK(cudaSetDevice(dev));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    int numa = 0;
    char bus[64] = {};
    if (cudaDeviceGetPCIBusId(bus, sizeof(bus), dev) == cudaSuccess) {
        const int nn = os::pci_numa_node(bus);
        if (nn >= 0) numa = nn;
    }

    const int n_elems = 5120;   // B=1 dim=5120
    const int tot4 = n_elems >> 2;
    const int n0_4 = tot4 / 2, n1_4 = tot4 - n0_4;
    const size_t max_elems = 327680;   // 1.28 MB FP32
    const size_t slot_stride = (((max_elems / 2u + 4u) * sizeof(float)) + 255u) & ~size_t(255);
    const size_t ring_bytes = (size_t) kRingSlots * slot_stride;
    const size_t flag_bytes = (size_t) kRingSlots * kFlagStrideU32 * sizeof(uint32_t);

    // Allocate device buffers for simulated loopback verification of ALL kernels + CUDA Graph replay!
    float *d_my = nullptr, *d_peer = nullptr, *d_dst0 = nullptr, *d_dst1 = nullptr;
    unsigned *d_nvf = nullptr, *d_agf = nullptr, *d_cnt_s = nullptr, *d_cnt_g = nullptr, *d_seq = nullptr;
    unsigned *d_seq1 = nullptr, *d_cnt_s1 = nullptr;
    A2aPeers* d_a2a_peers = nullptr;
    CK(cudaMalloc(&d_my, max_elems * sizeof(float)));
    CK(cudaMalloc(&d_peer, max_elems * sizeof(float)));
    CK(cudaMalloc(&d_dst0, max_elems * sizeof(float)));
    CK(cudaMalloc(&d_dst1, max_elems * sizeof(float)));
    CK(cudaMalloc(&d_nvf, (size_t) kRingSlots * 32 * sizeof(unsigned)));
    CK(cudaMalloc(&d_agf, (size_t) kRingSlots * 32 * sizeof(unsigned)));
    CK(cudaMalloc(&d_cnt_s, sizeof(unsigned)));
    CK(cudaMalloc(&d_cnt_s1, sizeof(unsigned)));
    CK(cudaMalloc(&d_cnt_g, sizeof(unsigned)));
    CK(cudaMalloc(&d_seq, sizeof(unsigned)));
    CK(cudaMalloc(&d_seq1, sizeof(unsigned)));
    CK(cudaMalloc(&d_a2a_peers, sizeof(A2aPeers)));
    CK(cudaMemset(d_nvf, 0, (size_t) kRingSlots * 32 * sizeof(unsigned)));
    CK(cudaMemset(d_agf, 0, (size_t) kRingSlots * 32 * sizeof(unsigned)));
    CK(cudaMemset(d_cnt_s, 0, sizeof(unsigned)));
    CK(cudaMemset(d_cnt_s1, 0, sizeof(unsigned)));
    CK(cudaMemset(d_cnt_g, 0, sizeof(unsigned)));
    CK(cudaMemset(d_seq, 0, sizeof(unsigned)));
    CK(cudaMemset(d_seq1, 0, sizeof(unsigned)));

    MappedHostBuf in_b[4][2], in_f[4][2], out_wb[2], out_wc[2], out_f[2];
    for (int p = 0; p < 4; ++p)
        for (int r = 0; r < 2; ++r) {
            CHECK(in_b[p][r].alloc_wb(ring_bytes, numa), "loopback alloc in_b");
            CHECK(in_f[p][r].alloc_wb(flag_bytes, numa), "loopback alloc in_f");
        }
    for (int r = 0; r < 2; ++r) {
        CHECK(out_wb[r].alloc_wb(ring_bytes, numa), "loopback alloc out_wb");
        CHECK(out_wc[r].alloc_wc(ring_bytes), "loopback alloc out_wc");
        CHECK(out_f[r].alloc_wb(flag_bytes, numa), "loopback alloc out_f");
    }

    std::vector<float> h_my(n_elems), h_peer(n_elems), h_got0(n_elems), h_got1(n_elems);
    for (int i = 0; i < n_elems; ++i) {
        h_my[i] = (float) ((i % 97) - 48) * 0.03125f;
        h_peer[i] = (float) ((i % 89) - 44) * 0.03125f;
    }
    CK(cudaMemcpy(d_my, h_my.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_peer, h_peer.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice));

    // 1. Test ar_s16_scatter_kernel + ar_s16_gather_split_gpu_kernel<false, 4> + ar_s16_wait_flag_kernel
    //    INSIDE A CAPTURED CUDA GRAPH replayed 100 consecutive times (ZERO host sync, *d_seq advances 1..100)!
    unsigned* d_nvf_alias = d_nvf;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    ar_s16_scatter_kernel<false><<<8u, 256u, 0, st>>>(
        d_my, d_peer, 0, n0_4, d_nvf, d_nvf_alias, d_cnt_s,
        in_b[0][0].d_ptr, slot_stride, reinterpret_cast<unsigned*>(in_f[0][0].d_ptr), d_seq, 0u);
    ar_s16_gather_split_gpu_kernel<false, 4><<<8u, 256u, 0, st>>>(
        in_b[0][0].d_ptr, in_b[0][0].d_ptr, in_b[0][0].d_ptr, in_b[0][0].d_ptr, slot_stride,
        reinterpret_cast<const unsigned*>(in_f[0][0].d_ptr),
        reinterpret_cast<const unsigned*>(in_f[0][0].d_ptr),
        reinterpret_cast<const unsigned*>(in_f[0][0].d_ptr),
        reinterpret_cast<const unsigned*>(in_f[0][0].d_ptr),
        d_dst0, d_dst1, 0, n0_4, d_agf, d_cnt_g, d_seq, 0u);
    ar_s16_wait_flag_kernel<<<1u, 32u, 0, st>>>(d_agf, d_seq, 0u);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

    for (int rep = 0; rep < 100; ++rep) {
        CK(cudaGraphLaunch(gexec, st));
    }
    CK(cudaStreamSynchronize(st));
    unsigned final_seq = 0;
    CK(cudaMemcpy(&final_seq, d_seq, sizeof(unsigned), cudaMemcpyDeviceToHost));
    CHECK(final_seq == 100u, "CUDA Graph 100-replay *d_seq == 100");
    CK(cudaMemcpy(h_got0.data(), d_dst0, (size_t) (n0_4 * 4) * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_got1.data(), d_dst1, (size_t) (n0_4 * 4) * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n0_4 * 4; ++i) {
        const float pair_sum = h_my[i] + h_peer[i];
        const float expect = (pair_sum + pair_sum) + (pair_sum + pair_sum);
        CHECK(h_got0[i] == expect && h_got1[i] == expect, "Graph Split-8 FP32 0-ULP exact");
    }
    CK(cudaGraphExecDestroy(gexec));
    CK(cudaGraphDestroy(graph));

    // 1b. Also exercise FP16 transport path (ar_s16_scatter_kernel<true> + gather_split_gpu<true, 4>) on V100 silicon!
    CK(cudaMemset(d_seq, 0, sizeof(unsigned)));
    CK(cudaMemset(d_nvf, 0, (size_t) kRingSlots * 32 * sizeof(unsigned)));
    CK(cudaMemset(d_agf, 0, (size_t) kRingSlots * 32 * sizeof(unsigned)));
    std::memset(in_f[0][0].h_ptr, 0, flag_bytes);
    ar_s16_scatter_kernel<true><<<8u, 256u, 0, st>>>(
        d_my, d_peer, 0, n0_4, d_nvf, d_nvf_alias, d_cnt_s,
        in_b[0][0].d_ptr, slot_stride, reinterpret_cast<unsigned*>(in_f[0][0].d_ptr), d_seq, 0u);
    ar_s16_gather_split_gpu_kernel<true, 4><<<8u, 256u, 0, st>>>(
        in_b[0][0].d_ptr, in_b[0][0].d_ptr, in_b[0][0].d_ptr, in_b[0][0].d_ptr, slot_stride,
        reinterpret_cast<const unsigned*>(in_f[0][0].d_ptr),
        reinterpret_cast<const unsigned*>(in_f[0][0].d_ptr),
        reinterpret_cast<const unsigned*>(in_f[0][0].d_ptr),
        reinterpret_cast<const unsigned*>(in_f[0][0].d_ptr),
        d_dst0, d_dst1, 0, n0_4, d_agf, d_cnt_g, d_seq, 0u);
    ar_s16_wait_flag_kernel<<<1u, 32u, 0, st>>>(d_agf, d_seq, 0u);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(h_got0.data(), d_dst0, (size_t) (n0_4 * 4) * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n0_4 * 4; ++i) {
        const uint16_t hp1 = cpu_ops::f32_to_fp16_scalar(h_my[i] + h_peer[i]);
        const float fp1 = cpu_ops::fp16_to_f32_scalar(hp1);
        const uint16_t hp2 = cpu_ops::f32_to_fp16_scalar(fp1 + fp1);
        const float fp2 = cpu_ops::fp16_to_f32_scalar(hp2);
        const float expect = cpu_ops::fp16_to_f32_scalar(cpu_ops::f32_to_fp16_scalar(fp2 + fp2));
        CHECK(h_got0[i] == expect, "Split-8 FP16 canonical 0-ULP vs CPU exact");
    }

    // 2. Test Fused HcPost (ar_s16_gather_full_gpu_kernel<false, 2, true> AND ar_s16_gather_full_cpu_kernel<false, true>)
    const int hc = 4;
    std::vector<float> h_res(hc * n_elems), h_post(8, 0.0f), h_comb(64, 0.0f), h_hc_ref(hc * n_elems), h_hc_got(hc * n_elems);
    for (size_t i = 0; i < h_res.size(); ++i) h_res[i] = (float) ((int) (i % 53) - 26) * 0.0625f;
    for (int k = 0; k < 4; ++k) h_post[k] = 0.25f * (float) (k + 1);
    for (int i = 0; i < 16; ++i) h_comb[i] = 0.0625f * (float) ((i % 7) - 3);
    float *d_res = nullptr, *d_post = nullptr, *d_comb = nullptr, *d_hcout = nullptr;
    CK(cudaMalloc(&d_res, h_res.size() * sizeof(float)));
    CK(cudaMalloc(&d_post, 8 * sizeof(float)));
    CK(cudaMalloc(&d_comb, 64 * sizeof(float)));
    CK(cudaMalloc(&d_hcout, h_res.size() * sizeof(float)));
    CK(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_post, h_post.data(), 8 * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_comb, h_comb.data(), 64 * sizeof(float), cudaMemcpyHostToDevice));
    HcPost hp{d_res, d_post, d_comb, n_elems, hc, d_hcout};

    // Seed slot 1 for both halves
    const unsigned seq_hc = 101u;
    const size_t sl_hc = (size_t) (seq_hc & (kRingSlots - 1));
    std::vector<float> h_v_sum(n_elems);
    for (int i = 0; i < n0_4 * 4; ++i) {
        const float v = h_my[i] + h_peer[i];
        reinterpret_cast<float*>(in_b[0][0].h_ptr + sl_hc * slot_stride)[i] = v;
        reinterpret_cast<float*>(in_b[1][0].h_ptr + sl_hc * slot_stride)[i] = v * 0.5f;
        reinterpret_cast<float*>(out_wb[0].h_ptr + sl_hc * slot_stride)[i] = v + v * 0.5f;
        h_v_sum[i] = v + v * 0.5f;
    }
    for (int i = 0; i < n1_4 * 4; ++i) {
        const float v = h_my[n0_4 * 4 + i] + h_peer[n0_4 * 4 + i];
        reinterpret_cast<float*>(in_b[0][1].h_ptr + sl_hc * slot_stride)[i] = v;
        reinterpret_cast<float*>(in_b[1][1].h_ptr + sl_hc * slot_stride)[i] = v * 0.5f;
        reinterpret_cast<float*>(out_wb[1].h_ptr + sl_hc * slot_stride)[i] = v + v * 0.5f;
        h_v_sum[n0_4 * 4 + i] = v + v * 0.5f;
    }
    reinterpret_cast<uint32_t*>(in_f[0][0].h_ptr)[sl_hc * kFlagStrideU32] = seq_hc;
    reinterpret_cast<uint32_t*>(in_f[1][0].h_ptr)[sl_hc * kFlagStrideU32] = seq_hc;
    reinterpret_cast<uint32_t*>(in_f[0][1].h_ptr)[sl_hc * kFlagStrideU32] = seq_hc;
    reinterpret_cast<uint32_t*>(in_f[1][1].h_ptr)[sl_hc * kFlagStrideU32] = seq_hc;
    reinterpret_cast<uint32_t*>(out_f[0].h_ptr)[sl_hc * kFlagStrideU32] = seq_hc;
    reinterpret_cast<uint32_t*>(out_f[1].h_ptr)[sl_hc * kFlagStrideU32] = seq_hc;
    host_hc_post_ref(h_v_sum.data(), h_res.data(), h_post.data(), h_comb.data(), h_hc_ref.data(), 1, n_elems, hc);

    ar_s16_gather_full_gpu_kernel<false, 2, true><<<8u, 256u, 0, st>>>(
        in_b[0][0].d_ptr, in_b[1][0].d_ptr, nullptr, nullptr,
        in_b[0][1].d_ptr, in_b[1][1].d_ptr, nullptr, nullptr, slot_stride,
        reinterpret_cast<const unsigned*>(in_f[0][0].d_ptr), reinterpret_cast<const unsigned*>(in_f[1][0].d_ptr), nullptr, nullptr,
        reinterpret_cast<const unsigned*>(in_f[0][1].d_ptr), reinterpret_cast<const unsigned*>(in_f[1][1].d_ptr), nullptr, nullptr,
        d_dst0, n0_4, n1_4, nullptr, seq_hc, hp);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(h_hc_got.data(), d_hcout, h_res.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(h_hc_ref.data(), h_hc_got.data(), h_res.size() * sizeof(float)) == 0,
          "ar_s16_gather_full_gpu Fused HcPost 0-ULP");

    CK(cudaMemset(d_hcout, 0, h_res.size() * sizeof(float)));
    ar_s16_gather_full_cpu_kernel<false, true><<<8u, 256u, 0, st>>>(
        out_wb[0].d_ptr, out_wb[1].d_ptr, slot_stride,
        reinterpret_cast<const unsigned*>(out_f[0].d_ptr), reinterpret_cast<const unsigned*>(out_f[1].d_ptr),
        d_dst0, n0_4, n1_4, seq_hc, hp);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(h_hc_got.data(), d_hcout, h_res.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(h_hc_ref.data(), h_hc_got.data(), h_res.size() * sizeof(float)) == 0,
          "ar_s16_gather_full_cpu Fused HcPost 0-ULP");

    // 3. Test REAL 2-Rank Cross-Transposition EP All-to-All (put+get for rank 0 & rank 1) inside a 50-replay CUDA Graph!
    CK(cudaMemset(d_seq, 0, sizeof(unsigned)));
    CK(cudaMemset(d_seq1, 0, sizeof(unsigned)));
    CK(cudaMemset(d_cnt_s, 0, sizeof(unsigned)));
    CK(cudaMemset(d_cnt_s1, 0, sizeof(unsigned)));
    std::memset(in_f[2][0].h_ptr, 0, flag_bytes);
    std::memset(in_f[2][1].h_ptr, 0, flag_bytes);
    A2aPeers peers{};
    peers.buf[0] = in_b[2][0].d_ptr;
    peers.seq[0] = reinterpret_cast<const unsigned*>(in_f[2][0].d_ptr);
    peers.buf[1] = in_b[2][1].d_ptr;
    peers.seq[1] = reinterpret_cast<const unsigned*>(in_f[2][1].d_ptr);
    CK(cudaMemcpy(d_a2a_peers, &peers, sizeof(A2aPeers), cudaMemcpyHostToDevice));
    const int chunk_u4 = 64;   // 1024 B (256 floats) per peer
    const int chunk_f = chunk_u4 * 4;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    // Both ranks publish into their own SHM mailboxes, then both ranks pull the transposed peer slice!
    a2a_s16_put_kernel<<<4u, 256u, 0, st>>>(
        reinterpret_cast<const uint8_t*>(d_my), reinterpret_cast<uint8_t*>(d_dst0),
        in_b[2][0].d_ptr, slot_stride, reinterpret_cast<unsigned*>(in_f[2][0].d_ptr), d_cnt_s,
        d_seq, 0u, 0, 2, chunk_u4);
    a2a_s16_put_kernel<<<4u, 256u, 0, st>>>(
        reinterpret_cast<const uint8_t*>(d_peer), reinterpret_cast<uint8_t*>(d_dst1),
        in_b[2][1].d_ptr, slot_stride, reinterpret_cast<unsigned*>(in_f[2][1].d_ptr), d_cnt_s1,
        d_seq1, 0u, 1, 2, chunk_u4);
    a2a_s16_get_kernel<<<4u, 256u, 0, st>>>(
        d_a2a_peers, slot_stride, reinterpret_cast<uint8_t*>(d_dst0), d_seq, 0u, 0, 2, chunk_u4);
    a2a_s16_get_kernel<<<4u, 256u, 0, st>>>(
        d_a2a_peers, slot_stride, reinterpret_cast<uint8_t*>(d_dst1), d_seq1, 0u, 1, 2, chunk_u4);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
    for (int rep = 0; rep < 50; ++rep) CK(cudaGraphLaunch(gexec, st));
    CK(cudaStreamSynchronize(st));
    unsigned final_seq1 = 0;
    CK(cudaMemcpy(&final_seq, d_seq, sizeof(unsigned), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&final_seq1, d_seq1, sizeof(unsigned), cudaMemcpyDeviceToHost));
    CHECK(final_seq == 50u && final_seq1 == 50u, "A2A CUDA Graph 50-replay *d_seq == 50 on both ranks");
    CK(cudaMemcpy(h_got0.data(), d_dst0, (size_t) (2 * chunk_f) * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_got1.data(), d_dst1, (size_t) (2 * chunk_f) * sizeof(float), cudaMemcpyDeviceToHost));
    // Verify exact 2x2 transpose: dst0 = [my[0], peer[0]], dst1 = [my[1], peer[1]]
    CHECK(std::memcmp(h_got0.data(), h_my.data(), (size_t) chunk_f * 4) == 0, "A2A r0 self slice bit-exact");
    CHECK(std::memcmp(h_got0.data() + chunk_f, h_peer.data(), (size_t) chunk_f * 4) == 0, "A2A r0<-r1 slice bit-exact");
    CHECK(std::memcmp(h_got1.data(), h_my.data() + chunk_f, (size_t) chunk_f * 4) == 0, "A2A r1<-r0 slice bit-exact");
    CHECK(std::memcmp(h_got1.data() + chunk_f, h_peer.data() + chunk_f, (size_t) chunk_f * 4) == 0, "A2A r1 self slice bit-exact");
    CK(cudaGraphExecDestroy(gexec));
    CK(cudaGraphDestroy(graph));

    // 1b. Also exercise FP16 transport path (ar_s16_scatter_kernel<true> + gather_split_gpu<true, 4>) on V100 silicon!
    CK(cudaMemset(d_seq, 0, sizeof(unsigned)));
    CK(cudaMemset(d_nvf, 0, (size_t) kRingSlots * 32 * sizeof(unsigned)));
    CK(cudaMemset(d_agf, 0, (size_t) kRingSlots * 32 * sizeof(unsigned)));
    std::memset(in_f[0][0].h_ptr, 0, flag_bytes);
    ar_s16_scatter_kernel<true><<<8u, 256u, 0, st>>>(
        d_my, d_peer, 0, n0_4, d_nvf, d_nvf_alias, d_cnt_s,
        in_b[0][0].d_ptr, slot_stride, reinterpret_cast<unsigned*>(in_f[0][0].d_ptr), d_seq, 0u);
    ar_s16_gather_split_gpu_kernel<true, 4><<<8u, 256u, 0, st>>>(
        in_b[0][0].d_ptr, in_b[0][0].d_ptr, in_b[0][0].d_ptr, in_b[0][0].d_ptr, slot_stride,
        reinterpret_cast<const unsigned*>(in_f[0][0].d_ptr),
        reinterpret_cast<const unsigned*>(in_f[0][0].d_ptr),
        reinterpret_cast<const unsigned*>(in_f[0][0].d_ptr),
        reinterpret_cast<const unsigned*>(in_f[0][0].d_ptr),
        d_dst0, d_dst1, 0, n0_4, d_agf, d_cnt_g, d_seq, 0u);
    ar_s16_wait_flag_kernel<<<1u, 32u, 0, st>>>(d_agf, d_seq, 0u);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(h_got0.data(), d_dst0, (size_t) (n0_4 * 4) * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n0_4 * 4; ++i) {
        const uint16_t hp1 = cpu_ops::f32_to_fp16_scalar(h_my[i] + h_peer[i]);
        const float fp1 = cpu_ops::fp16_to_f32_scalar(hp1);
        const uint16_t hp2 = cpu_ops::f32_to_fp16_scalar(fp1 + fp1);
        const float fp2 = cpu_ops::fp16_to_f32_scalar(hp2);
        const float expect = cpu_ops::fp16_to_f32_scalar(cpu_ops::f32_to_fp16_scalar(fp2 + fp2));
        CHECK(h_got0[i] == expect, "Split-8 FP16 canonical 0-ULP vs CPU exact");
    }

    // 4. Silicon A/B: Split-Buffer WB vs WC `out_buf` GPU PCIe Read Bandwidth/Latency (ar_s16_gather_split_cpu_kernel)
    std::printf("  WB vs WC `out_buf` GPU PCIe Gen3 x8 Read A/B (CPU writes -> GPU reads half-slice):\n");
    const size_t bytes_list[] = {5120, 30720, 163840, 655360};   // half of 10 KB, 60 KB, 320 KB, 1.28 MB
    unsigned seq_ab = 500u;
    for (size_t hb : bytes_list) {
        const int h4 = (int) (hb / 16u);
        const unsigned grid_g = (unsigned) std::max(1, std::min(32, (h4 + 255) / 256));
        const int iters = (hb <= 30720) ? 400 : 120;
        double us_wb = 0.0, us_wc = 0.0;
        for (int is_wc = 0; is_wc <= 1; ++is_wc) {
            MappedHostBuf& buf = is_wc ? out_wc[0] : out_wb[0];
            // Warm CPU write into cache/WC
            std::memset(buf.h_ptr, 0x3f, ring_bytes);
            if (is_wc) cpu_ops::store_fence();
            // Pre-signal all 4 ring slots high so we isolate pure GPU PCIe read + NV6 write latency
            for (int sl = 0; sl < kRingSlots; ++sl)
                reinterpret_cast<uint32_t*>(out_f[0].h_ptr)[sl * kFlagStrideU32] = 0x7fffffffu;
            for (int w = 0; w < 10; ++w) {
                ar_s16_gather_split_cpu_kernel<false><<<grid_g, 256u, 0, st>>>(
                    buf.d_ptr, slot_stride, reinterpret_cast<const unsigned*>(out_f[0].d_ptr),
                    d_dst0, d_dst1, 0, h4, d_agf, d_cnt_g, ++seq_ab);
            }
            CK(cudaStreamSynchronize(st));
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                const unsigned sq = ++seq_ab;
                const size_t sl = (size_t) (sq & (kRingSlots - 1));
                // CPU touches out_buf to reflect fresh L3-dirty (WB) vs WC-streaming (WC) CPU->GPU handoff
                std::memset(buf.h_ptr + sl * slot_stride, 0x3f, hb);
                if (is_wc) cpu_ops::store_fence();
                ar_s16_gather_split_cpu_kernel<false><<<grid_g, 256u, 0, st>>>(
                    buf.d_ptr, slot_stride, reinterpret_cast<const unsigned*>(out_f[0].d_ptr),
                    d_dst0, d_dst1, 0, h4, d_agf, d_cnt_g, sq);
                CK(cudaStreamSynchronize(st));
            }
            const double us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - t0).count() / iters;
            if (is_wc) us_wc = us;
            else us_wb = us;
        }
        std::printf("    half=%7zu B (full=%7zu B): WB=%6.2f us | WC=%6.2f us (WC/WB=%.2fx)\n",
                    hb, hb * 2, us_wb, us_wc, us_wb / us_wc);
    }

    for (int p = 0; p < 4; ++p)
        for (int r = 0; r < 2; ++r) { in_b[p][r].free(); in_f[p][r].free(); }
    for (int r = 0; r < 2; ++r) { out_wb[r].free(); out_wc[r].free(); out_f[r].free(); }
    CK(cudaFree(d_res)); CK(cudaFree(d_post)); CK(cudaFree(d_comb)); CK(cudaFree(d_hcout));
    CK(cudaFree(d_my)); CK(cudaFree(d_peer)); CK(cudaFree(d_dst0)); CK(cudaFree(d_dst1));
    CK(cudaFree(d_nvf)); CK(cudaFree(d_agf)); CK(cudaFree(d_cnt_s)); CK(cudaFree(d_cnt_s1)); CK(cudaFree(d_cnt_g));
    CK(cudaFree(d_seq)); CK(cudaFree(d_seq1)); CK(cudaFree(d_a2a_peers));
    CK(cudaStreamDestroy(st));
}

void bench_multi_gpu(int n_devs) {
    const int n_pairs = n_devs / 2;
    std::printf("\n=== [P1] Full %d-GPU (%d-Pair) NV6 + Host-SHM Collective Silicon Parity & A/B ===\n",
                n_devs, n_pairs);
    int dev_ids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const int sock_cpus[2] = {2, 26};
    const size_t max_elems = 327680;   // 1.28 MB FP32

    cudaStream_t streams[8] = {};
    float *d_src[8] = {}, *d_dst[8] = {};
    for (int i = 0; i < n_devs; ++i) {
        CK(cudaSetDevice(dev_ids[i]));
        CK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
        CK(cudaMalloc(&d_src[i], max_elems * sizeof(float)));
        CK(cudaMalloc(&d_dst[i], max_elems * sizeof(float)));
        std::vector<float> init_v(max_elems, (float) (i + 1) * 0.25f);
        CK(cudaMemcpy(d_src[i], init_v.data(), max_elems * sizeof(float), cudaMemcpyHostToDevice));
    }

    const float expect_sum = (float) (n_devs * (n_devs + 1) / 2) * 0.25f;
    const size_t elems_list[] = {2560, 15360, 81920, 327680};  // 10KB, 60KB, 320KB, 1.28MB FP32

    struct ModeCfg { const char* name; ArShmMode mode; bool wc; bool graph; };
    const ModeCfg cfgs[] = {
        {"PureGPU-Split8-Graph", ArShmMode::kGpuSplit, false, true},
        {"PureGPU-Full-Graph",   ArShmMode::kGpuFull,  false, true},
        {"CpuSwitch-AVX2-WB",    ArShmMode::kCpuSwitch, false, false},
        {"CpuSwitch-AVX2-WC",    ArShmMode::kCpuSwitch, true,  false},
    };

    for (const auto& cfg : cfgs) {
        HostShmAllReduceGroup grp;
        if (!cfg.graph) CHECK(grp.init(n_pairs, dev_ids, max_elems, cfg.mode, sock_cpus, cfg.wc, false), cfg.name);
        std::printf("  Mode %-22s:", cfg.name);
        for (size_t ne : elems_list) {
            const int iters = (ne <= 15360) ? 200 : 80;
            if (cfg.graph) {
                HostShmAllReduceGroup g2;
                CHECK(g2.init(n_pairs, dev_ids, max_elems, cfg.mode, sock_cpus, cfg.wc, false), "g2 init");
                cudaGraph_t gr[8] = {};
                cudaGraphExec_t ge[8] = {};
                for (int i = 0; i < n_devs; ++i) {
                    CK(cudaSetDevice(dev_ids[i]));
                    CK(cudaStreamBeginCapture(streams[i], cudaStreamCaptureModeRelaxed));
                }
                CHECK(g2.allreduce<false>(d_src, d_dst, streams, ne, true), "graph capture AR");
                for (int i = 0; i < n_devs; ++i) {
                    CK(cudaSetDevice(dev_ids[i]));
                    CK(cudaStreamEndCapture(streams[i], &gr[i]));
                    CK(cudaGraphInstantiate(&ge[i], gr[i], nullptr, nullptr, 0));
                }
                for (int w = 0; w < 10; ++w)
                    for (int i = 0; i < n_devs; ++i) { CK(cudaSetDevice(dev_ids[i])); CK(cudaGraphLaunch(ge[i], streams[i])); }
                for (int i = 0; i < n_devs; ++i) { CK(cudaSetDevice(dev_ids[i])); CK(cudaStreamSynchronize(streams[i])); }
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it)
                    for (int i = 0; i < n_devs; ++i) { CK(cudaSetDevice(dev_ids[i])); CK(cudaGraphLaunch(ge[i], streams[i])); }
                for (int i = 0; i < n_devs; ++i) { CK(cudaSetDevice(dev_ids[i])); CK(cudaStreamSynchronize(streams[i])); }
                const double us = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t0).count() / iters;
                std::printf(" %6.1fus", us);
                for (int i = 0; i < n_devs; ++i) {
                    CK(cudaSetDevice(dev_ids[i]));
                    std::vector<float> got(ne);
                    CK(cudaMemcpy(got.data(), d_dst[i], ne * sizeof(float), cudaMemcpyDeviceToHost));
                    CHECK(got[0] == expect_sum && got[ne - 1] == expect_sum, "multi-GPU graph AR 0-ULP");
                    CK(cudaGraphExecDestroy(ge[i]));
                    CK(cudaGraphDestroy(gr[i]));
                }
            } else {
                for (int w = 0; w < 10; ++w) CHECK(grp.allreduce<false>(d_src, d_dst, streams, ne, false), "warmup AR");
                for (int i = 0; i < n_devs; ++i) { CK(cudaSetDevice(dev_ids[i])); CK(cudaStreamSynchronize(streams[i])); }
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it) CHECK(grp.allreduce<false>(d_src, d_dst, streams, ne, false), "bench AR");
                for (int i = 0; i < n_devs; ++i) { CK(cudaSetDevice(dev_ids[i])); CK(cudaStreamSynchronize(streams[i])); }
                const double us = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t0).count() / iters;
                std::printf(" %6.1fus", us);
                for (int i = 0; i < n_devs; ++i) {
                    CK(cudaSetDevice(dev_ids[i]));
                    std::vector<float> got(ne);
                    CK(cudaMemcpy(got.data(), d_dst[i], ne * sizeof(float), cudaMemcpyDeviceToHost));
                    CHECK(got[0] == expect_sum && got[ne - 1] == expect_sum, "multi-GPU eager AR 0-ULP");
                }
            }
        }
        std::printf("\n");
    }

    // EP All-to-All multi-GPU graph check
    HostShmAllToAllGroup a2a;
    CHECK(a2a.init(n_devs, dev_ids, 262144), "a2a init");
    void* a_src[8] = {};
    void* a_dst[8] = {};
    for (int i = 0; i < n_devs; ++i) { a_src[i] = d_src[i]; a_dst[i] = d_dst[i]; }
    CHECK(a2a.all_to_all(a_src, a_dst, streams, 8192, false), "a2a run");
    for (int i = 0; i < n_devs; ++i) { CK(cudaSetDevice(dev_ids[i])); CK(cudaStreamSynchronize(streams[i])); }
    a2a.destroy();

    for (int i = 0; i < n_devs; ++i) {
        CK(cudaSetDevice(dev_ids[i]));
        CK(cudaFree(d_src[i]));
        CK(cudaFree(d_dst[i]));
        CK(cudaStreamDestroy(streams[i]));
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool multi = false;
    int n_devs = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--multi-gpu") == 0 && i + 1 < argc) {
            multi = true;
            n_devs = std::atoi(argv[++i]);
        }
    }
    if (cuda_spin_setting()) {
        int dev0 = 0;
        const bool ok = configure_cuda_spin_device(dev0);
        std::printf("DS4_CUDA_SPIN=1 -> configure_cuda_spin_device(0)=%d\n", ok ? 1 : 0);
    }

    if (!multi) {
        bench_p0_pack_touched_x(0);
        test_single_gpu_collective_loopback(0);
    } else {
        if (n_devs != 4 && n_devs != 8) {
            std::fprintf(stderr, "Usage: --multi-gpu 4|8\n");
            return 2;
        }
        bench_multi_gpu(n_devs);
    }

    if (g_fail == 0) {
        std::printf("\nds4_s16_ar_bench: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "\nds4_s16_ar_bench: %d FAILURE(S)\n", g_fail);
    return 1;
}
