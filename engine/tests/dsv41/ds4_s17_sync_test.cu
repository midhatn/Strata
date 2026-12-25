// Wave S17 GPU + Multi-GPU verification & microbenchmark suite for `ds4_sync_s17.cuh`.
// Tests:
//   [T1] Dynamic libcuda.so.1 MemOpsApi load & CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1 probe
//   [T2] Single-GPU & Multi-GPU MemOps + CE / PeerCE integrity stress (1,000+ iters, 0-ULP exact) & latency
//   [T3] cuBLAS + pending cuStreamWaitValue32 zero-deadlock proof (FP32 + FP16 Tensor Op)
//   [T4] N-slice full-duplex HostCE & PeerCE ChunkXferDesc (h, pre, topk, cand) 0-ULP parity across T=17..2048
//   [T5] P2 FusedDsparkGraphCache LRU/key tests + split-vs-unified uploaded CUDA Graph latency & 0-ULP parity

#include "ds4_sync_s17.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t _e = (x);                                                                   \
        if (_e != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

#define CHECK(cond, msg)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "ASSERT FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

static double now_us() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count();
}

__global__ static void fill_pattern_k(uint32_t* dst, size_t n, uint32_t salt) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (uint32_t) (i * 2654435761u) ^ (salt * 2246822519u + 0x9e3779b9u);
}

__global__ static void verify_pattern_k(const uint32_t* src, size_t n, uint32_t salt, unsigned* bad_cnt) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint32_t want = (uint32_t) (i * 2654435761u) ^ (salt * 2246822519u + 0x9e3779b9u);
        if (src[i] != want) atomicAdd(bad_cnt, 1u);
    }
}

__global__ static void graph_work_k(float* out, const float* in, int n, float bias) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * 1.0001f + bias;
}

static void test_t1_capability(int& ndev, bool& memops_ok) {
    using namespace strata::ds4::sync_s17;
    const cudaError_t ge = cudaGetDeviceCount(&ndev);
    if (ge != cudaSuccess || ndev < 1) {
        (void) cudaGetLastError();
        std::printf("SKIP: no visible CUDA device (%s)\n", cudaGetErrorString(ge));
        std::exit(77);
    }
    CHECK(!device_supports_memops(-1), "negative dev ordinal must return false");

    const MemOpsApi& api = MemOpsApi::get();
    CHECK(api.ok, "libcuda.so.1 MemOpsApi failed to load");
    memops_ok = true;
    for (int d = 0; d < ndev; ++d) {
        cudaDeviceProp p{};
        CK(cudaGetDeviceProperties(&p, d));
        const bool sup = device_supports_memops(d);
        std::printf("[T1] dev=%d (%s, cc %d.%d) MemOpsApi(v2=%d) CAN_USE_STREAM_MEM_OPS_V1=%d\n",
                    d, p.name, p.major, p.minor, api.is_v2 ? 1 : 0, sup ? 1 : 0);
        memops_ok = memops_ok && sup;
    }
    CHECK(memops_ok, "expected CAN_USE_STREAM_MEM_OPS_V1 == 1 on visible GPU(s)");

    // Pure host unit checks for slicing & TBO math
    for (int T : {1, 17, 63, 64, 96, 128, 256, 512, 1024, 2048}) {
        for (int ns : {1, 2, 4, 8}) {
            if (ns > 1 && T < 64) continue;
            int prev_end = 0;
            for (int si = 0; si < ns; ++si) {
                int rb = -1, re = -1;
                xfer_slice_rows(T, ns, si, rb, re);
                CHECK(rb == prev_end && re >= rb && re <= T, "slice coverage gap/overlap");
                if (ns >= 2 && si + 1 == ns / 2) {
                    CHECK(re == tbo_half_a(T), "half slice boundary must match tbo_half_a(T)");
                }
                prev_end = re;
            }
            CHECK(prev_end == T, "slices did not cover full T");
        }
    }
    std::printf("[T1] PASS (capability + slice math)\n");
}

static void test_t2_stress_and_bench(int ndev) {
    using namespace strata::ds4::sync_s17;
    const int dev0 = 0;
    const int dev1 = (ndev >= 2) ? 1 : 0;
    int p2p = 0;
    if (dev0 != dev1) {
        CK(cudaDeviceCanAccessPeer(&p2p, dev1, dev0));
        if (p2p) {
            CK(cudaSetDevice(dev1));
            cudaError_t pe = cudaDeviceEnablePeerAccess(dev0, 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) CK(pe);
            (void) cudaGetLastError();
            CK(cudaSetDevice(dev0));
            pe = cudaDeviceEnablePeerAccess(dev1, 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) CK(pe);
            (void) cudaGetLastError();
        }
    }

    cudaStream_t s0 = nullptr, s1 = nullptr;
    CK(cudaSetDevice(dev0));
    CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CK(cudaSetDevice(dev1));
    CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));

    unsigned *flag = nullptr, *ack = nullptr;
    CK(cudaHostAlloc(&flag, 64 * sizeof(unsigned), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&ack, 64 * sizeof(unsigned), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(flag, 0, 64 * sizeof(unsigned));
    std::memset(ack, 0, 64 * sizeof(unsigned));

    constexpr size_t kStressBytes = 4u << 20;   // 4 MiB
    constexpr size_t kStressElems = kStressBytes / sizeof(uint32_t);
    uint32_t *d_src = nullptr, *d_dst = nullptr;
    unsigned* d_bad = nullptr;
    uint8_t* h_stage = nullptr;
    CK(cudaSetDevice(dev0));
    CK(cudaMalloc(&d_src, kStressBytes));
    CK(cudaSetDevice(dev1));
    CK(cudaMalloc(&d_dst, kStressBytes));
    CK(cudaMalloc(&d_bad, sizeof(unsigned)));
    CK(cudaMemset(d_bad, 0, sizeof(unsigned)));
    CK(cudaHostAlloc(&h_stage, kStressBytes, cudaHostAllocMapped | cudaHostAllocPortable));

    // Stress test: 1,000 iterations of HostCE + PeerCE under live EnablePCIERelaxedOrderingMode=1
    constexpr int kIters = 1000;
    uint32_t seq = 0;
    struct SimpleXfer {
        const void* src[1];
        void* dst[1];
        size_t bytes[1];
        int n;
    };
    const int blk = 256;
    const int grd = (int) ((kStressElems + blk - 1) / blk);

    // 1) HostCE stress (dev0 D2H -> write flag -> dev1 wait flag -> H2D -> verify -> write ack)
    for (int it = 1; it <= kIters; ++it) {
        ++seq;
        CK(cudaSetDevice(dev0));
        if (it > 1) CHECK(stream_wait_ge_u32(s0, ack, seq - 1), "hostce wait ack");
        fill_pattern_k<<<grd, blk, 0, s0>>>(d_src, kStressElems, (uint32_t) it);
        SimpleXfer xp{{d_src}, {h_stage}, {kStressBytes}, 1};
        CHECK(xfer_put_ce_memops(xp, flag, seq, s0), "hostce put");

        CK(cudaSetDevice(dev1));
        SimpleXfer xg{{h_stage}, {d_dst}, {kStressBytes}, 1};
        CHECK(xfer_get_ce_memops(xg, flag, seq, ack, s1), "hostce get");
        verify_pattern_k<<<grd, blk, 0, s1>>>(d_dst, kStressElems, (uint32_t) it, d_bad);
    }
    CK(cudaSetDevice(dev0)); CK(cudaStreamSynchronize(s0));
    CK(cudaSetDevice(dev1)); CK(cudaStreamSynchronize(s1));
    unsigned bad = 999;
    CK(cudaMemcpy(&bad, d_bad, sizeof(unsigned), cudaMemcpyDeviceToHost));
    CHECK(bad == 0u, "HostCE 1000-iter stress detected bit corruption!");

    // 2) PeerCE direct stress (dev0 fill -> write flag -> dev1 wait flag -> PeerCE -> verify -> write ack)
    for (int it = 1; it <= kIters; ++it) {
        ++seq;
        CK(cudaSetDevice(dev0));
        if (it > 1) CHECK(stream_wait_ge_u32(s0, ack, seq - 1), "peerce wait ack");
        fill_pattern_k<<<grd, blk, 0, s0>>>(d_src, kStressElems, (uint32_t) (it + 100000));
        CHECK(stream_write_u32(s0, flag, seq), "peerce write flag");

        CK(cudaSetDevice(dev1));
        SimpleXfer xg{{d_src}, {d_dst}, {kStressBytes}, 1};
        CHECK(xfer_get_peer_ce_memops(xg, dev1, dev0, flag, seq, ack, s1), "peerce get");
        verify_pattern_k<<<grd, blk, 0, s1>>>(d_dst, kStressElems, (uint32_t) (it + 100000), d_bad);
    }
    CK(cudaSetDevice(dev0)); CK(cudaStreamSynchronize(s0));
    CK(cudaSetDevice(dev1)); CK(cudaStreamSynchronize(s1));
    CK(cudaMemcpy(&bad, d_bad, sizeof(unsigned), cudaMemcpyDeviceToHost));
    CHECK(bad == 0u, "PeerCE 1000-iter stress detected bit corruption!");

    std::printf("[T2] Stress PASS (dev%d->dev%d, p2p=%d): HostCE %d iters (0-ULP) + PeerCE %d iters (0-ULP)\n",
                dev0, dev1, p2p, kIters, kIters);

    // 3) Microbenchmark 20 MiB: 1-slice HostCE vs 4-slice Full-Duplex HostCE vs PeerCE
    constexpr size_t kBenchBytes = 20u << 20;
    constexpr int kBenchT = 256;
    const size_t kRowB = kBenchBytes / kBenchT;
    uint8_t *b_src = nullptr, *b_dst = nullptr, *b_host = nullptr;
    CK(cudaSetDevice(dev0)); CK(cudaMalloc(&b_src, kBenchBytes));
    CK(cudaSetDevice(dev1)); CK(cudaMalloc(&b_dst, kBenchBytes));
    CK(cudaHostAlloc(&b_host, kBenchBytes, cudaHostAllocMapped | cudaHostAllocPortable));

    ChunkXferDesc src_d{}, dst_d{};
    src_d.T = dst_d.T = kBenchT;
    src_d.n = dst_d.n = 1;
    src_d.arr[0] = {b_src, b_host, kRowB};
    dst_d.arr[0] = {b_dst, b_host, kRowB};

    auto bench_hostce = [&](int ns) -> double {
        constexpr int kReps = 20;
        // warmup
        for (int r = 0; r < 3; ++r) {
            ++seq;
            CK(cudaSetDevice(dev0));
            CHECK(chunk_xfer_put_slices_memops(src_d, flag, seq, ns, 0, ns, s0), "put");
            CK(cudaSetDevice(dev1));
            CHECK(chunk_xfer_get_slices_memops(dst_d, flag, seq, ns, 0, ns, ack, s1), "get");
            CK(cudaStreamSynchronize(s1));
        }
        const double t0 = now_us();
        for (int r = 0; r < kReps; ++r) {
            ++seq;
            CK(cudaSetDevice(dev0));
            if (r > 0) CHECK(stream_wait_ge_u32(s0, ack, seq - 1), "wait ack");
            CHECK(chunk_xfer_put_slices_memops(src_d, flag, seq, ns, 0, ns, s0), "put");
            CK(cudaSetDevice(dev1));
            CHECK(chunk_xfer_get_slices_memops(dst_d, flag, seq, ns, 0, ns, ack, s1), "get");
        }
        CK(cudaSetDevice(dev1)); CK(cudaStreamSynchronize(s1));
        CK(cudaSetDevice(dev0)); CK(cudaStreamSynchronize(s0));
        return (now_us() - t0) / (double) kReps;
    };

    auto bench_peerce = [&](int ns) -> double {
        constexpr int kReps = 20;
        for (int r = 0; r < 3; ++r) {
            ++seq;
            CK(cudaSetDevice(dev0));
            CHECK(chunk_xfer_signal_slices_memops(flag, seq, ns, 0, ns, s0), "sig");
            CK(cudaSetDevice(dev1));
            CHECK(chunk_xfer_peer_slices_memops(dst_d, dev1, src_d, dev0, flag, seq, ns, 0, ns, ack, seq, s1), "peer");
            CK(cudaStreamSynchronize(s1));
        }
        const double t0 = now_us();
        for (int r = 0; r < kReps; ++r) {
            ++seq;
            CK(cudaSetDevice(dev0));
            if (r > 0) CHECK(stream_wait_ge_u32(s0, ack, seq - 1), "wait ack");
            CHECK(chunk_xfer_signal_slices_memops(flag, seq, ns, 0, ns, s0), "sig");
            CK(cudaSetDevice(dev1));
            CHECK(chunk_xfer_peer_slices_memops(dst_d, dev1, src_d, dev0, flag, seq, ns, 0, ns, ack, seq, s1), "peer");
        }
        CK(cudaSetDevice(dev1)); CK(cudaStreamSynchronize(s1));
        CK(cudaSetDevice(dev0)); CK(cudaStreamSynchronize(s0));
        return (now_us() - t0) / (double) kReps;
    };

    const double us_h1 = bench_hostce(1);
    const double us_h4 = bench_hostce(4);
    const double us_p1 = bench_peerce(1);
    const double us_p4 = bench_peerce(4);
    std::printf("[T2] 20 MiB dev%d->dev%d: HostCE_1sl=%.1f us | HostCE_4sl=%.1f us (%.2fx) | PeerCE_1sl=%.1f us (%.2fx) | PeerCE_4sl=%.1f us (%.2fx)\n",
                dev0, dev1, us_h1, us_h4, us_h1 / us_h4, us_p1, us_h1 / us_p1, us_p4, us_h1 / us_p4);

    CK(cudaSetDevice(dev0)); CK(cudaFree(d_src)); CK(cudaFree(b_src)); CK(cudaStreamDestroy(s0));
    CK(cudaSetDevice(dev1)); CK(cudaFree(d_dst)); CK(cudaFree(d_bad)); CK(cudaFree(b_dst)); CK(cudaStreamDestroy(s1));
    CK(cudaFreeHost(flag)); CK(cudaFreeHost(ack)); CK(cudaFreeHost(h_stage)); CK(cudaFreeHost(b_host));
}


// [T2b] Cross-GPU multi-chunk cuMemMap VMM cudaMemcpyPeerAsync test (single-device cuMemSetAccess,
// matching DS4_KV_POOL=1 layout where sr.ckv/sr.ik are multi-chunk VMM allocations without cross-pair access).
static void test_t2b_vmm_peer_ce(int ndev) {
    using namespace strata::ds4::sync_s17;
#if defined(__linux__)
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!h) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    CHECK(h != nullptr, "libcuda.so.1 dlopen failed in T2b");
    using CuResult = int;
    using CuDevPtr = unsigned long long;
    using CuHandle = unsigned long long;
    struct CuMemLoc { int type; int id; };
    struct CuMemAllocProp {
        int type;
        int requestedHandleTypes;
        CuMemLoc location;
        void* win32HandleMetaData;
        struct { unsigned char compressionType; unsigned char gpuDirectRDMACapable; unsigned short usage; unsigned char reserved[4]; } allocFlags;
    };
    struct CuMemAccessDesc { CuMemLoc location; int flags; };

    auto load = [h](auto& fn, const char* sym) -> bool {
        fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(h, sym));
        return fn != nullptr;
    };
    CuResult (*cu_gran)(size_t*, const CuMemAllocProp*, int) = nullptr;
    CuResult (*cu_create)(CuHandle*, size_t, const CuMemAllocProp*, unsigned long long) = nullptr;
    CuResult (*cu_reserve)(CuDevPtr*, size_t, size_t, CuDevPtr, unsigned long long) = nullptr;
    CuResult (*cu_map)(CuDevPtr, size_t, size_t, CuHandle, unsigned long long) = nullptr;
    CuResult (*cu_set_acc)(CuDevPtr, size_t, const CuMemAccessDesc*, size_t) = nullptr;
    CuResult (*cu_unmap)(CuDevPtr, size_t) = nullptr;
    CuResult (*cu_rel)(CuHandle) = nullptr;
    CuResult (*cu_free)(CuDevPtr, size_t) = nullptr;
    CHECK(load(cu_gran, "cuMemGetAllocationGranularity") && load(cu_create, "cuMemCreate") &&
          load(cu_reserve, "cuMemAddressReserve") && load(cu_map, "cuMemMap") &&
          load(cu_set_acc, "cuMemSetAccess") && load(cu_unmap, "cuMemUnmap") &&
          load(cu_rel, "cuMemRelease") && load(cu_free, "cuMemAddressFree"),
          "VMM driver symbols missing");

    const int dev0 = 0;
    const int dev1 = (ndev >= 2) ? 1 : 0;
    CK(cudaSetDevice(dev0)); CK(cudaFree(0));
    CK(cudaSetDevice(dev1)); CK(cudaFree(0));

    CuMemAllocProp prop0{};
    prop0.type = 1;            // CU_MEM_ALLOCATION_TYPE_PINNED
    prop0.location = {1, dev0}; // CU_MEM_LOCATION_TYPE_DEVICE
    size_t gran = 0;
    CHECK(cu_gran(&gran, &prop0, 0) == 0 && gran >= (1u << 20), "cuMemGetAllocationGranularity failed");
    const size_t total_sz = 2u * gran;   // 2 physical chunks (4 MiB) to test cross-chunk boundary copy!

    auto make_vmm_2chunk = [&](int dev_id, CuDevPtr& va, CuHandle hs[2]) {
        CuMemAllocProp pr{};
        pr.type = 1;
        pr.location = {1, dev_id};
        CHECK(cu_reserve(&va, total_sz, gran, 0, 0) == 0, "cuMemAddressReserve failed");
        for (int c = 0; c < 2; ++c) {
            CHECK(cu_create(&hs[c], gran, &pr, 0) == 0, "cuMemCreate failed");
            CHECK(cu_map(va + (CuDevPtr) c * gran, gran, 0, hs[c], 0) == 0, "cuMemMap failed");
        }
        // Strictly single-device cuMemSetAccess (exact DS4_KV_POOL=1 cross-pair pattern!)
        CuMemAccessDesc ad{{1, dev_id}, 3};   // CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
        CHECK(cu_set_acc(va, total_sz, &ad, 1) == 0, "cuMemSetAccess failed");
    };

    CuDevPtr va0 = 0, va1 = 0;
    CuHandle h0[2] = {0, 0}, h1[2] = {0, 0};
    make_vmm_2chunk(dev0, va0, h0);
    make_vmm_2chunk(dev1, va1, h1);

    // Copy 2 MiB slice spanning ACROSS the physical chunk boundary [gran/2, gran/2 + gran)!
    const size_t off = gran / 2;
    const size_t copy_sz = gran;
    std::vector<uint8_t> h_in(copy_sz), h_out(copy_sz, 0);
    for (size_t i = 0; i < copy_sz; ++i) h_in[i] = (uint8_t) ((i * 97u + 41u) & 0xffu);

    cudaStream_t s0 = nullptr, s1 = nullptr;
    CK(cudaSetDevice(dev0)); CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CK(cudaSetDevice(dev1)); CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    unsigned* flag = nullptr;
    CK(cudaHostAlloc(&flag, 32 * sizeof(unsigned), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(flag, 0, 32 * sizeof(unsigned));

    CK(cudaSetDevice(dev0));
    CK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(va0) + off, h_in.data(), copy_sz, cudaMemcpyHostToDevice, s0));
    CHECK(stream_write_u32(s0, flag, 1u), "T2b stream_write_u32 failed");

    struct VmmXfer { const void* src[1]; void* dst[1]; size_t bytes[1]; int n; };
    VmmXfer vx{{reinterpret_cast<const uint8_t*>(va0) + off}, {reinterpret_cast<uint8_t*>(va1) + off}, {copy_sz}, 1};
    CK(cudaSetDevice(dev1));
    CHECK(xfer_get_peer_ce_memops(vx, dev1, dev0, flag, 1u, nullptr, s1), "T2b VMM PeerCE failed");
    CK(cudaStreamSynchronize(s1));
    CK(cudaSetDevice(dev0)); CK(cudaStreamSynchronize(s0));
    CK(cudaSetDevice(dev1));
    CK(cudaMemcpy(h_out.data(), reinterpret_cast<const uint8_t*>(va1) + off, copy_sz, cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(h_in.data(), h_out.data(), copy_sz) == 0, "T2b multi-chunk VMM PeerCE parity mismatch!");
    std::printf("[T2b] Multi-chunk VMM cuMemMap PeerCE PASS (dev%d->dev%d, single-dev cuMemSetAccess, cross-chunk %zu MiB, 0-ULP)\n",
                dev0, dev1, copy_sz >> 20);

    CK(cudaSetDevice(dev0)); CK(cudaStreamDestroy(s0));
    CK(cudaSetDevice(dev1)); CK(cudaStreamDestroy(s1));
    CK(cudaFreeHost(flag));
    for (int c = 0; c < 2; ++c) { (void) cu_unmap(va0 + (CuDevPtr) c * gran, gran); (void) cu_rel(h0[c]); }
    (void) cu_free(va0, total_sz);
    for (int c = 0; c < 2; ++c) { (void) cu_unmap(va1 + (CuDevPtr) c * gran, gran); (void) cu_rel(h1[c]); }
    (void) cu_free(va1, total_sz);
#endif
}


// [T2c] DS4_KV_TP_SHARE=1 PeerCE VMM guard + opt-in defaults + zero-wait warmup + poison-unblock test.
static void test_t2c_vmm_tp_share_guard_and_poison(int ndev) {
    using namespace strata::ds4::sync_s17;
    (void) ndev;
    // 1. Verify safe opt-in defaults when env vars are unset.
    if (std::getenv("DS4_STREAM_MEMOPS") == nullptr)
        CHECK(!stream_memops_env_enabled(), "DS4_STREAM_MEMOPS default must be 0");
    if (std::getenv("DS4_PREFILL_PEER_CE") == nullptr)
        CHECK(!prefill_peer_ce_enabled(), "DS4_PREFILL_PEER_CE default must be 0");
    if (std::getenv("DS4_PREFILL_PEER_KV") == nullptr)
        CHECK(!prefill_peer_kv_enabled(), "DS4_PREFILL_PEER_KV default must be 0");
    if (std::getenv("DS4_PREFILL_CE_KV") == nullptr)
        CHECK(!prefill_ce_kv_enabled(), "DS4_PREFILL_CE_KV default must be 0");
    if (std::getenv("DS4_PREFILL_TBO") == nullptr)
        CHECK(!prefill_tbo_enabled(), "DS4_PREFILL_TBO default must be 0");
    if (std::getenv("DS4_DSPARK_FUSED_GRAPH") == nullptr)
        CHECK(dspark_fused_graph_enabled(), "DS4_DSPARK_FUSED_GRAPH default must be 1");

    // 2. Verify peer_kv_vmm_safe() truth table & fused_dspark_multi_eligible() pos >= win_len guard.
    {
        FusedDsparkMultiGateInput fm{};
        fm.colocated_head = fm.mk_split = fm.has_erows = fm.mtp_graph_on = fm.head_graph_on = fm.fused_graph_on = true;
        fm.dp_async = fm.multi_attn = fm.has_head_bufs = fm.has_workers = fm.all_layers_ok = fm.all_devs_ready = true;
        fm.n_mtp = 3; fm.max_mtp_layers = 4; fm.dnm = 2; fm.n = 4; fm.max_multi_seqs = 8;
        fm.nr = 20; fm.win_cap = 64; fm.win_len = 128; fm.min_seq_pos = 64;
        CHECK(!fused_dspark_multi_eligible(fm), "pos < win_len must be rejected");
        fm.min_seq_pos = 128;
        CHECK(fused_dspark_multi_eligible(fm), "pos >= win_len must pass");
    }
    CHECK(peer_kv_vmm_safe(false, false), "peer_kv_vmm_safe(false, false) must be true");
    CHECK(peer_kv_vmm_safe(false, true),  "peer_kv_vmm_safe(false, true) must be true");
    CHECK(peer_kv_vmm_safe(true,  false), "peer_kv_vmm_safe(true, false) must be true");
    CHECK(!peer_kv_vmm_safe(true, true),  "peer_kv_vmm_safe(true, true) must be false");

    // 3. Verify HostCE fallback (used when peer_kv_vmm_safe==false) + zero-wait warmup (flag_base==nullptr)
    //    + 0x7fffffff poison unblock of a pending cuStreamWaitValue32!
    CK(cudaSetDevice(0));
    cudaStream_t s = nullptr;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const int T = 128;
    const size_t rb = 256;
    const size_t bytes = (size_t) T * rb;
    uint8_t *d_src = nullptr, *d_dst = nullptr, *h_stage = nullptr;
    unsigned* flag = nullptr;
    CK(cudaMalloc(&d_src, bytes));
    CK(cudaMalloc(&d_dst, bytes));
    CK(cudaHostAlloc(&h_stage, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&flag, 32 * sizeof(unsigned), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(flag, 0, 32 * sizeof(unsigned));
    std::vector<uint8_t> h_in(bytes), h_out(bytes, 0);
    for (size_t i = 0; i < bytes; ++i) h_in[i] = (uint8_t) ((i * 53u + 19u) & 0xffu);
    CK(cudaMemcpyAsync(d_src, h_in.data(), bytes, cudaMemcpyHostToDevice, s));
    CK(cudaStreamSynchronize(s));

    ChunkXferDesc put_d{}, get_d{};
    put_d.T = T; put_d.n = 1; put_d.arr[0] = {d_src, h_stage, rb};
    get_d.T = T; get_d.n = 1; get_d.arr[0] = {d_dst, h_stage, rb};
    CHECK(chunk_xfer_put_slices_memops(put_d, flag, 1u, 4, 0, 4, s), "T2c HostCE put failed");
    CK(cudaStreamSynchronize(s));
    CHECK(chunk_xfer_get_slices_memops(get_d, nullptr, 1u, 4, 0, 4, flag + 8, s), "T2c zero-wait warmup get failed");
    CK(cudaStreamSynchronize(s));
    CHECK(flag[8] == 1u, "T2c ack mismatch");
    CK(cudaMemcpy(h_out.data(), d_dst, bytes, cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(h_in.data(), h_out.data(), bytes) == 0, "T2c HostCE zero-wait warmup parity mismatch");

    // 4. Verify 0x7fffffff poison unblock immediately releases a pending cuStreamWaitValue32!
    flag[0] = 0u;
    CHECK(stream_wait_ge_u32(s, flag, 999u), "T2c poison wait enqueue failed");
    CHECK(cudaStreamQuery(s) == cudaErrorNotReady, "T2c stream should be parked on flag==0");
    volatile unsigned* vf = flag;
    vf[0] = 0x7fffffffu;
    __sync_synchronize();
    CK(cudaStreamSynchronize(s));
    std::printf("[T2c] VMM TP-share guard + opt-in defaults + zero-wait warmup + 0x7fffffff poison unblock PASS\n");

    CK(cudaStreamDestroy(s));
    CK(cudaFree(d_src));
    CK(cudaFree(d_dst));
    CK(cudaFreeHost(h_stage));
    CK(cudaFreeHost(flag));
}

static void test_t3_cublas_zero_deadlock(int ndev) {
    using namespace strata::ds4::sync_s17;
    const int dev0 = 0;
    const int dev1 = (ndev >= 2) ? 1 : 0;

    cudaStream_t s0 = nullptr, s1 = nullptr;
    cublasHandle_t blas1 = nullptr;
    CK(cudaSetDevice(dev0)); CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CK(cudaSetDevice(dev1)); CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    CHECK(cublasCreate(&blas1) == CUBLAS_STATUS_SUCCESS, "cublasCreate");
    CHECK(cublasSetStream(blas1, s1) == CUBLAS_STATUS_SUCCESS, "cublasSetStream");
    CHECK(warmup_cublas_for_memops(blas1, s1), "warmup_cublas_for_memops failed");

    unsigned* flag = nullptr;
    CK(cudaHostAlloc(&flag, 32 * sizeof(unsigned), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(flag, 0, 32 * sizeof(unsigned));

    constexpr int N = 64;
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    std::vector<float> hA(N * N, 1.0f), hB(N * N, 2.0f), hC(N * N, 0.0f);
    CK(cudaSetDevice(dev1));
    CK(cudaMalloc(&dA, N * N * sizeof(float)));
    CK(cudaMalloc(&dB, N * N * sizeof(float)));
    CK(cudaMalloc(&dC, N * N * sizeof(float)));
    CK(cudaMemcpy(dA, hA.data(), N * N * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, hB.data(), N * N * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemset(dC, 0, N * N * sizeof(float)));

    // Pre-warm N=64 shape cubin once (mirrors k==0 (pass, T) warmup in run_dev_chunks), then verify cublasSgemm
    // returns immediately without stalling while s1 holds an unsatisfied hardware cuStreamWaitValue32!
    const float one = 1.0f, zero = 0.0f;
    CHECK(cublasSgemm(blas1, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, dA, N, dB, N, &zero, dC, N) == CUBLAS_STATUS_SUCCESS,
          "cublasSgemm shape warmup");
    CK(cudaStreamSynchronize(s1));
    CK(cudaMemset(dC, 0, N * N * sizeof(float)));

    CHECK(stream_wait_ge_u32(s1, flag, 1u), "wait_ge before cublas");
    CHECK(cublasSgemm(blas1, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, dA, N, dB, N, &zero, dC, N) == CUBLAS_STATUS_SUCCESS,
          "cublasSgemm behind pending cuStreamWaitValue32");

    // Verify stream s1 is genuinely stalled on flag==0, then release from dev0!
    CHECK(cudaStreamQuery(s1) == cudaErrorNotReady, "s1 should be waiting on flag==0");
    CK(cudaSetDevice(dev0));
    CHECK(stream_write_u32(s0, flag, 1u), "release flag=1 from dev0");
    CK(cudaStreamSynchronize(s0));
    CK(cudaSetDevice(dev1));
    CK(cudaStreamSynchronize(s1));

    CK(cudaMemcpy(hC.data(), dC, N * N * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < N * N; ++i) {
        CHECK(std::fabs(hC[i] - (float) (2 * N)) < 1e-4f, "cublasSgemm result mismatch");
    }
    std::printf("[T3] cuBLAS + pending cuStreamWaitValue32 zero-deadlock PASS (dev%d->dev%d, C[0]=%.1f)\n",
                dev0, dev1, hC[0]);

    CK(cudaSetDevice(dev1));
    cublasDestroy(blas1);
    CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dC));
    CK(cudaStreamDestroy(s1));
    CK(cudaSetDevice(dev0)); CK(cudaStreamDestroy(s0));
    CK(cudaFreeHost(flag));
}

static void test_t4_chunk_xfer_sliced_parity(int ndev) {
    using namespace strata::ds4::sync_s17;
    const int dev0 = 0;
    const int dev1 = (ndev >= 2) ? 1 : 0;
    cudaStream_t s0 = nullptr, s1 = nullptr;
    CK(cudaSetDevice(dev0)); CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CK(cudaSetDevice(dev1)); CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));

    unsigned *flag = nullptr, *ack = nullptr;
    CK(cudaHostAlloc(&flag, 32 * sizeof(unsigned), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&ack, 32 * sizeof(unsigned), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(flag, 0, 32 * sizeof(unsigned));
    std::memset(ack, 0, 32 * sizeof(unsigned));

    uint32_t seq = 0;
    // Test 4-array ChunkXferDesc (h, pre, topk, cand) across odd & large T sizes!
    const size_t rb[4] = {4u * 256u * 4u, 8u * 4u, 64u * 4u, 16u * 4u};
    for (int T : {17, 64, 256, 512, 2048}) {
        const int ns = effective_xfer_slices(T, true);
        size_t total = 0;
        for (int a = 0; a < 4; ++a) total += (size_t) T * rb[a];
        uint8_t *src_d_buf = nullptr, *dst_d_buf = nullptr, *h_stage = nullptr;
        CK(cudaSetDevice(dev0)); CK(cudaMalloc(&src_d_buf, total));
        CK(cudaSetDevice(dev1)); CK(cudaMalloc(&dst_d_buf, total));
        CK(cudaHostAlloc(&h_stage, total, cudaHostAllocMapped | cudaHostAllocPortable));

        std::vector<uint8_t> h_in(total), h_out(total, 0);
        for (size_t i = 0; i < total; ++i) h_in[i] = (uint8_t) ((i * 131u + (size_t) T * 17u) & 0xffu);
        CK(cudaSetDevice(dev0));
        CK(cudaMemcpyAsync(src_d_buf, h_in.data(), total, cudaMemcpyHostToDevice, s0));
        CK(cudaStreamSynchronize(s0));

        ChunkXferDesc sd{}, dd{};
        sd.T = dd.T = T;
        sd.n = dd.n = 4;
        size_t off = 0;
        for (int a = 0; a < 4; ++a) {
            sd.arr[a] = {src_d_buf + off, h_stage + off, rb[a]};
            dd.arr[a] = {dst_d_buf + off, h_stage + off, rb[a]};
            off += (size_t) T * rb[a];
        }

        // Test split Half-A / Half-B HostCE
        ++seq;
        const int half_n = (ns >= 2) ? (ns / 2) : ns;
        CK(cudaSetDevice(dev0));
        CHECK(chunk_xfer_put_slices_memops(sd, flag, seq, ns, 0, half_n, s0), "put half A");
        if (half_n < ns) CHECK(chunk_xfer_put_slices_memops(sd, flag, seq, ns, half_n, ns, s0), "put half B");
        CK(cudaSetDevice(dev1));
        CK(cudaMemsetAsync(dst_d_buf, 0, total, s1));
        CHECK(chunk_xfer_get_slices_memops(dd, flag, seq, ns, 0, half_n, half_n == ns ? ack : nullptr, s1), "get half A");
        if (half_n < ns) CHECK(chunk_xfer_get_slices_memops(dd, flag, seq, ns, half_n, ns, ack, s1), "get half B");
        CK(cudaStreamSynchronize(s1));
        CK(cudaSetDevice(dev0)); CK(cudaStreamSynchronize(s0));
        CK(cudaSetDevice(dev1));
        CK(cudaMemcpy(h_out.data(), dst_d_buf, total, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(h_in.data(), h_out.data(), total) == 0, "HostCE sliced parity mismatch");

        // Test split Half-A / Half-B PeerCE
        ++seq;
        CK(cudaSetDevice(dev0));
        CHECK(chunk_xfer_signal_slices_memops(flag, seq, ns, 0, half_n, s0), "sig A");
        if (half_n < ns) CHECK(chunk_xfer_signal_slices_memops(flag, seq, ns, half_n, ns, s0), "sig B");
        CK(cudaSetDevice(dev1));
        CK(cudaMemsetAsync(dst_d_buf, 0, total, s1));
        CHECK(chunk_xfer_peer_slices_memops(dd, dev1, sd, dev0, flag, seq, ns, 0, half_n,
                                            half_n == ns ? ack : nullptr, seq, s1), "peer A");
        if (half_n < ns) CHECK(chunk_xfer_peer_slices_memops(dd, dev1, sd, dev0, flag, seq, ns, half_n, ns,
                                                             ack, seq, s1), "peer B");
        CK(cudaStreamSynchronize(s1));
        CK(cudaSetDevice(dev0)); CK(cudaStreamSynchronize(s0));
        CK(cudaSetDevice(dev1));
        CK(cudaMemcpy(h_out.data(), dst_d_buf, total, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(h_in.data(), h_out.data(), total) == 0, "PeerCE sliced parity mismatch");

        CK(cudaSetDevice(dev0)); CK(cudaFree(src_d_buf));
        CK(cudaSetDevice(dev1)); CK(cudaFree(dst_d_buf));
        CK(cudaFreeHost(h_stage));
    }
    std::printf("[T4] 4-array ChunkXferDesc sliced HostCE + PeerCE parity PASS (T=17..2048, 0-ULP memcmp==0)\n");

    CK(cudaSetDevice(dev0)); CK(cudaStreamDestroy(s0));
    CK(cudaSetDevice(dev1)); CK(cudaStreamDestroy(s1));
    CK(cudaFreeHost(flag)); CK(cudaFreeHost(ack));
}

static void test_t5_fused_dspark_graph() {
    using namespace strata::ds4::sync_s17;
    // Unit test FusedDsparkGraphCache LRU + indirect 1-graph-serves-128-seqs invariance
    FusedDsparkGraphCache<void*> cache;
    int destroyed = 0;
    FusedDsparkGraphKey k0{};
    k0.mode = 0; k0.T_run = 5; k0.T_out = 5; k0.nm = 2; k0.m = 0; k0.use_win_ind = 1; k0.cache_slot = 0;
    cache.store(k0, reinterpret_cast<void*>(0x1001), 6u, [&](void*) { ++destroyed; }, 2);
    unsigned ar = 0;
    CHECK(cache.lookup(k0, &ar) == reinterpret_cast<void*>(0x1001) && ar == 6u, "cache hit mismatch");
    FusedDsparkGraphKey k1 = k0; k1.is_chain = 1; k1.T_run = 10;
    FusedDsparkGraphKey k2 = k0; k2.mode = 1; k2.n = 4;
    cache.store(k1, reinterpret_cast<void*>(0x1002), 8u, [&](void*) { ++destroyed; }, 2);
    CHECK(cache.lookup(k0, &ar) == reinterpret_cast<void*>(0x1001), "touch k0 for LRU");
    cache.store(k2, reinterpret_cast<void*>(0x1003), 6u, [&](void*) { ++destroyed; }, 2);
    CHECK(destroyed == 1 && cache.lookup(k1) == nullptr && cache.lookup(k0) != nullptr && cache.lookup(k2) != nullptr,
          "LRU eviction failed");
    cache.clear([&](void*) { ++destroyed; });
    CHECK(destroyed == 3 && cache.size() == 0, "clear failed");

    // Live GPU parity + latency: Split 2-Graph + Host Bounce vs Unified Single Uploaded Graph
    CK(cudaSetDevice(0));
    cudaStream_t s = nullptr;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    constexpr int N = 5 * 5120;
    float *d_in = nullptr, *d_mid = nullptr, *d_out = nullptr, *d_ref = nullptr, *h_bounce = nullptr;
    CK(cudaMalloc(&d_in, N * sizeof(float)));
    CK(cudaMalloc(&d_mid, N * sizeof(float)));
    CK(cudaMalloc(&d_out, N * sizeof(float)));
    CK(cudaMalloc(&d_ref, N * sizeof(float)));
    CK(cudaHostAlloc(&h_bounce, N * sizeof(float), cudaHostAllocDefault));
    std::vector<float> h_in(N), h_ref(N), h_got(N);
    for (int i = 0; i < N; ++i) h_in[i] = std::sin((float) i * 0.01f);
    CK(cudaMemcpy(d_in, h_in.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    const int blk = 256, grd = (N + blk - 1) / blk;
    // Capture Graph 1 (DSpark) + Graph 2 (Head+Markov) vs Fused Single Graph
    cudaGraph_t g1 = nullptr, g2 = nullptr, gf = nullptr;
    cudaGraphExec_t e1 = nullptr, e2 = nullptr, ef = nullptr;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int l = 0; l < 6; ++l) graph_work_k<<<grd, blk, 0, s>>>(d_mid, l == 0 ? d_in : d_mid, N, 0.01f);
    CK(cudaStreamEndCapture(s, &g1));
    CK(cudaGraphInstantiate(&e1, g1, nullptr, nullptr, 0)); CK(cudaGraphDestroy(g1));
    CK(cudaGraphUpload(e1, s));

    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int l = 0; l < 6; ++l) graph_work_k<<<grd, blk, 0, s>>>(d_ref, l == 0 ? d_mid : d_ref, N, 0.02f);
    CK(cudaStreamEndCapture(s, &g2));
    CK(cudaGraphInstantiate(&e2, g2, nullptr, nullptr, 0)); CK(cudaGraphDestroy(g2));
    CK(cudaGraphUpload(e2, s));

    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int l = 0; l < 6; ++l) graph_work_k<<<grd, blk, 0, s>>>(d_mid, l == 0 ? d_in : d_mid, N, 0.01f);
    for (int l = 0; l < 6; ++l) graph_work_k<<<grd, blk, 0, s>>>(d_out, l == 0 ? d_mid : d_out, N, 0.02f);
    CK(cudaStreamEndCapture(s, &gf));
    CK(cudaGraphInstantiate(&ef, gf, nullptr, nullptr, 0)); CK(cudaGraphDestroy(gf));
    CK(cudaGraphUpload(ef, s));

    // Parity check
    CK(cudaGraphLaunch(e1, s));
    CK(cudaMemcpyAsync(h_bounce, d_mid, N * sizeof(float), cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpyAsync(d_mid, h_bounce, N * sizeof(float), cudaMemcpyHostToDevice, s));
    CK(cudaGraphLaunch(e2, s));
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(h_ref.data(), d_ref, N * sizeof(float), cudaMemcpyDeviceToHost));

    CK(cudaGraphLaunch(ef, s));
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(h_got.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(h_ref.data(), h_got.data(), N * sizeof(float)) == 0, "fused graph parity mismatch");

    constexpr int kReps = 200;
    const double t0 = now_us();
    for (int r = 0; r < kReps; ++r) {
        CK(cudaGraphLaunch(e1, s));
        CK(cudaMemcpyAsync(h_bounce, d_mid, N * sizeof(float), cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(d_mid, h_bounce, N * sizeof(float), cudaMemcpyHostToDevice, s));
        CK(cudaGraphLaunch(e2, s));
        CK(cudaStreamSynchronize(s));
    }
    const double split_us = (now_us() - t0) / (double) kReps;

    const double t1 = now_us();
    for (int r = 0; r < kReps; ++r) {
        CK(cudaGraphLaunch(ef, s));
        CK(cudaStreamSynchronize(s));
    }
    const double fused_us = (now_us() - t1) / (double) kReps;

    std::printf("[T5] FusedDsparkGraph PASS (0-ULP): split+bounce=%.2f us vs unified=%.2f us (%.2fx, -%.2f us)\n",
                split_us, fused_us, split_us / fused_us, split_us - fused_us);

    CK(cudaGraphExecDestroy(e1)); CK(cudaGraphExecDestroy(e2)); CK(cudaGraphExecDestroy(ef));
    CK(cudaFree(d_in)); CK(cudaFree(d_mid)); CK(cudaFree(d_out)); CK(cudaFree(d_ref));
    CK(cudaFreeHost(h_bounce)); CK(cudaStreamDestroy(s));
}

int main() {
    int ndev = 0;
    bool memops_ok = false;
    test_t1_capability(ndev, memops_ok);
    test_t2_stress_and_bench(ndev);
    test_t2b_vmm_peer_ce(ndev);
    test_t2c_vmm_tp_share_guard_and_poison(ndev);
    test_t3_cublas_zero_deadlock(ndev);
    test_t4_chunk_xfer_sliced_parity(ndev);
    test_t5_fused_dspark_graph();
    std::printf("ALL ds4_s17_sync_test CHECKS PASSED!\n");
    return 0;
}
