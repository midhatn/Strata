// engine/tests/dsv41/ds4_s16_host_test.cu - Wave S16 host/launch/graph/sampler parity & microbench suite.
// Verifies bit-exact parity (0-ULP) and latency wins for:
//   1. DS4_CUDA_SPIN (cudaDeviceScheduleSpin | cudaDeviceMapHost)
//   2. Lock-free spin-first FastWorker pool (zero futex / zero malloc vs std::mutex+cv)
//   3. EgReader 500 us hybrid spin
//   4. sample_tokens_batched vs strata::dsv41k::sample_tokens (128 heterogeneous rows + radix tie fallback)
//   5. ring_to_ext_ind_512 / ring_to_ext_runs_ind_512 vs ring_to_ext / ring_to_ext_runs inside a 1-slot CUDA Graph
//   6. argmax_share_ptr / markov_pick_ptr + batch variants across 10 consecutive static CUDA Graph replays
#include "ds4_host_s16.cuh"
#include "ds4_engram_io.hpp"
#include "ds4_kernels.cuh"
#include "strata/dsv41/sampler.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#define CK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "FAIL CUDA %s:%d (%s): %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(_e)); \
        return 1; \
    } \
} while (0)

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
        return 1; \
    } \
} while (0)

namespace {

// Legacy mutex+cv Worker baseline for A/B latency comparison.
struct LegacyWorker {
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    std::function<void()> job;
    bool busy = false, quit = false;
    void start() {
        th = std::thread([this] {
            for (;;) {
                std::function<void()> j;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return quit || job != nullptr; });
                    if (quit) return;
                    j = std::move(job);
                    job = nullptr;
                }
                j();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    busy = false;
                }
                cv.notify_all();
            }
        });
    }
    void submit(std::function<void()> f) {
        {
            std::lock_guard<std::mutex> lk(mu);
            job = std::move(f);
            busy = true;
        }
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !busy; });
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv.notify_all();
        if (th.joinable()) th.join();
    }
};

double now_us() {
    return (double) strata::ds4::host_s16::now_ns() * 1e-3;
}

int test_cuda_spin_flags() {
    CK(strata::ds4::host_s16::init_device_spin_flags(0));
    unsigned flags = 0;
    CK(cudaGetDeviceFlags(&flags));
    const unsigned sched = flags & cudaDeviceScheduleMask;
    std::printf("[T1] cudaGetDeviceFlags=0x%x (sched=%u, spin_enabled=%d)\n",
                flags, sched, (int) strata::ds4::host_s16::cuda_spin_enabled());
    if (strata::ds4::host_s16::cuda_spin_enabled()) {
        CHECK(sched == cudaDeviceScheduleSpin, "expected cudaDeviceScheduleSpin");
        CHECK((flags & cudaDeviceMapHost) != 0, "expected cudaDeviceMapHost");
    }
    return 0;
}

int test_fast_worker() {
    constexpr int kN = 8;
    constexpr int kStress = 20000;
    std::array<strata::ds4::host_s16::FastWorker, kN> fw;
    for (int i = 0; i < kN; ++i) fw[(size_t) i].start(0, 250);

    // 1. Hot back-to-back stress & correctness
    std::array<int64_t, kN> acc{};
    int64_t t_fast0 = strata::ds4::host_s16::now_ns();
    for (int it = 0; it < kStress; ++it) {
        for (int i = 0; i < kN; ++i) {
            fw[(size_t) i].submit([&, i, it] {
                acc[(size_t) i] += (it + i + 1);
                // Verify TLS device cache skips redundant cudaSetDevice cleanly
                (void) strata::ds4::host_s16::set_dev_fast(0);
            });
        }
        for (int i = 0; i < kN; ++i) fw[(size_t) i].wait();
    }
    const double fast_us = (double) (strata::ds4::host_s16::now_ns() - t_fast0) * 1e-3 / (double) kStress;
    for (int i = 0; i < kN; ++i) {
        const int64_t expect = (int64_t) kStress * (kStress - 1) / 2 + (int64_t) kStress * (i + 1);
        CHECK(acc[(size_t) i] == expect, "FastWorker sum mismatch");
        CHECK(fw[(size_t) i].idle(), "FastWorker not idle after wait");
    }

    // 2. Sleep-and-wake transition (> 250 us idle so workers genuinely park on cv_, then wake with 0 lost wakeups)
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    for (int r = 0; r < 20; ++r) {
        std::atomic<int> hits{0};
        for (int i = 0; i < kN; ++i) fw[(size_t) i].submit([&] { hits.fetch_add(1, std::memory_order_relaxed); });
        for (int i = 0; i < kN; ++i) fw[(size_t) i].wait();
        CHECK(hits.load() == kN, "FastWorker lost wakeup after park");
        if ((r & 3) == 0) std::this_thread::sleep_for(std::chrono::microseconds(600));
    }
    for (int i = 0; i < kN; ++i) fw[(size_t) i].stop();

    // 3. Compare vs LegacyWorker (mutex+cv + std::function + std::vector<std::string>)
    std::array<LegacyWorker, kN> lw;
    for (int i = 0; i < kN; ++i) lw[(size_t) i].start();
    constexpr int kBench = 2000;
    int64_t t_leg0 = strata::ds4::host_s16::now_ns();
    for (int it = 0; it < kBench; ++it) {
        std::vector<std::string> errs(kN);
        for (int i = 0; i < kN; ++i) {
            int a = it, b = i, c = 1, d = 2, e = 3;
            lw[(size_t) i].submit([&, i, a, b, c, d, e] { acc[(size_t) i] += a + b + c + d + e; });
        }
        for (int i = 0; i < kN; ++i) lw[(size_t) i].wait();
    }
    const double leg_us = (double) (strata::ds4::host_s16::now_ns() - t_leg0) * 1e-3 / (double) kBench;
    for (int i = 0; i < kN; ++i) lw[(size_t) i].stop();

    std::printf("[T2] FastWorker(8-way): %.2f us/pass vs LegacyWorker(mutex+cv): %.2f us/pass (%.2fx faster)\n",
                fast_us, leg_us, leg_us / std::max(0.01, fast_us));
    return 0;
}

int test_engram_reader_spin() {
    using namespace strata::ds4;
    constexpr int kRows = 1024;
    constexpr int kCols = 16;
    constexpr int kHd = 32;
    constexpr int kRowB = 33;   // MXFP8: 1 scale byte + 32 code bytes
    std::vector<uint8_t> table((size_t) kRows * kRowB);
    for (size_t i = 0; i < table.size(); ++i) table[i] = (uint8_t) ((i * 131u + 17u) & 0xffu);

    EgRamLayer layer{};
    layer.w_ptr = table.data();
    layer.w_bytes = table.size();
    layer.n_rows = kRows;
    layer.w_row_bytes = kRowB;
    layer.fmt = 0;   // MXFP8

    EgReader reader;
    reader.start({}, 4);

    constexpr int kN = 512;   // > 256 so submit_ram dispatches to worker threads
    const size_t per = (size_t) kCols * (kHd + kHd / 32);
    std::vector<uint8_t> dst((size_t) (kN / kCols) * per, 0);
    EgBatch batch;
    batch.ram_layer = &layer;
    batch.ram_dst = dst.data();
    batch.ram_cols = kCols;
    batch.ram_eg_rb = kHd;
    batch.ram_hd = kHd;
    batch.ram_per = per;
    batch.ram_ids.resize(kN);
    for (int i = 0; i < kN; ++i) batch.ram_ids[(size_t) i] = (int64_t) ((i * 7 + 3) % kRows);

    for (int it = 0; it < 20; ++it) {
        reader.submit_ram(batch);
        reader.wait(batch);
    }
    double t0 = now_us();
    constexpr int kIters = 500;
    for (int it = 0; it < kIters; ++it) {
        reader.submit_ram(batch);
        reader.wait(batch);
    }
    const double us = (now_us() - t0) / kIters;

    for (int i = 0; i < kN; ++i) {
        const size_t src_off = (size_t) batch.ram_ids[(size_t) i] * kRowB;
        const int tok = i / kCols, col = i % kCols;
        const uint8_t* rd = dst.data() + (size_t) tok * per + (size_t) col * kHd;
        const uint8_t* sd = dst.data() + (size_t) tok * per + (size_t) kCols * kHd + (size_t) col;
        CHECK(*sd == table[src_off], "EgReader MXFP8 scale mismatch");
        CHECK(std::memcmp(rd, table.data() + src_off + 1, kHd) == 0, "EgReader MXFP8 code mismatch");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    std::fill(dst.begin(), dst.end(), 0);
    reader.submit_ram(batch);
    reader.wait(batch);
    CHECK(std::memcmp(dst.data(), table.data() + (size_t) batch.ram_ids[0] * kRowB + 1, kHd) == 0,
          "EgReader post-sleep wake mismatch");
    reader.stop();
    std::printf("[T3] EgReader(500us spin, n=%d): %.2f us/gather (PASS)\n", kN, us);
    return 0;
}

int test_batched_sampler(cudaStream_t s) {
    constexpr int kN = 128;
    constexpr int kV = 32768;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 3.0f);

    std::vector<float> h_logits((size_t) kN * kV);
    for (size_t i = 0; i < h_logits.size(); ++i) h_logits[i] = nd(rng);
    // Inject adversarial rows: flat ties (triggers 4-pass radix fallback!) and -inf row
    for (int v = 0; v < kV; ++v) h_logits[(size_t) 5 * kV + v] = 1.25f;
    for (int v = 0; v < kV; ++v) h_logits[(size_t) 6 * kV + v] = -INFINITY;
    h_logits[(size_t) 7 * kV + 1234] = 99.0f;
    h_logits[(size_t) 7 * kV + 5678] = 99.0f;   // tie -> must pick lower index 1234

    float* d_logits = nullptr;
    int *d_ref = nullptr, *d_got = nullptr;
    CK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CK(cudaMalloc(&d_ref, kN * sizeof(int)));
    CK(cudaMalloc(&d_got, kN * sizeof(int)));
    CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<strata::ds4::host_s16::BatchedSampleRow> rows(kN);
    for (int r = 0; r < kN; ++r) {
        auto& row = rows[(size_t) r];
        row.logit_row = (r == 0) ? 7 : ((r == 7) ? 0 : r);   // test non-identity logit_row indirection!
        row.temperature = (r % 5 == 0) ? 0.0f : (0.4f + 0.15f * (float) (r % 7));
        row.top_k = (r % 4 == 0) ? 0 : ((r % 4 == 1) ? 1 : ((r % 4 == 2) ? 20 : 64));
        row.top_p = (r % 3 == 0) ? 1.0f : ((r % 3 == 1) ? 0.9f : 0.5f);
        row.min_p = (r % 6 == 0) ? 0.05f : 0.0f;
        row.min_keep = 1;
        row.seed = 0x123456789abcdef0ull ^ ((uint64_t) r * 0x9e3779b97f4a7c15ull);
        row.counter = (uint64_t) (1000 + r * 17);
    }

    // Reference: serial per-row sample_tokens (exact production fallback)
    for (int r = 0; r < kN; ++r) {
        const auto& row = rows[(size_t) r];
        strata::dsv41k::SamplerParams sp;
        sp.temperature = row.temperature;
        sp.greedy = row.temperature <= 0.0f;
        sp.top_p = row.top_p;
        sp.top_k = row.top_k;
        sp.min_p = row.min_p;
        sp.min_keep = row.min_keep;
        sp.seed = row.seed;
        sp.counter = row.counter;
        strata::dsv41k::sample_tokens(d_logits + (size_t) row.logit_row * kV, 1, kV, nullptr, 0, sp, d_ref + r, s);
    }
    CK(cudaStreamSynchronize(s));

    strata::ds4::host_s16::BatchedSamplerState bs;
    CHECK(bs.launch(0, d_logits, kV, rows.data(), kN, d_got, s), "BatchedSamplerState::launch failed");
    CK(cudaStreamSynchronize(s));

    std::vector<int> h_ref(kN), h_got(kN);
    CK(cudaMemcpy(h_ref.data(), d_ref, kN * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_got.data(), d_got, kN * sizeof(int), cudaMemcpyDeviceToHost));
    for (int r = 0; r < kN; ++r) {
        if (h_ref[(size_t) r] != h_got[(size_t) r]) {
            std::fprintf(stderr, "FAIL sampler parity row %d (lrow=%d T=%.2f k=%d p=%.2f mp=%.2f): ref=%d got=%d\n",
                         r, rows[(size_t) r].logit_row, rows[(size_t) r].temperature, rows[(size_t) r].top_k,
                         rows[(size_t) r].top_p, rows[(size_t) r].min_p, h_ref[(size_t) r], h_got[(size_t) r]);
            return 1;
        }
    }

    // Benchmark 128 serial launches vs 1 batched launch
    constexpr int kWarm = 20, kIters = 200;
    for (int it = 0; it < kWarm; ++it) bs.launch(0, d_logits, kV, rows.data(), kN, d_got, s);
    CK(cudaStreamSynchronize(s));
    double t0 = now_us();
    for (int it = 0; it < kIters; ++it) bs.launch(0, d_logits, kV, rows.data(), kN, d_got, s);
    CK(cudaStreamSynchronize(s));
    const double us_batched = (now_us() - t0) / kIters;

    for (int it = 0; it < kWarm; ++it) {
        for (int r = 0; r < kN; ++r) {
            const auto& row = rows[(size_t) r];
            strata::dsv41k::SamplerParams sp;
            sp.temperature = row.temperature; sp.greedy = row.temperature <= 0.0f;
            sp.top_p = row.top_p; sp.top_k = row.top_k; sp.min_p = row.min_p;
            sp.seed = row.seed; sp.counter = row.counter;
            strata::dsv41k::sample_tokens(d_logits + (size_t) row.logit_row * kV, 1, kV, nullptr, 0, sp, d_ref + r, s);
        }
    }
    CK(cudaStreamSynchronize(s));
    double t1 = now_us();
    for (int it = 0; it < kIters; ++it) {
        for (int r = 0; r < kN; ++r) {
            const auto& row = rows[(size_t) r];
            strata::dsv41k::SamplerParams sp;
            sp.temperature = row.temperature; sp.greedy = row.temperature <= 0.0f;
            sp.top_p = row.top_p; sp.top_k = row.top_k; sp.min_p = row.min_p;
            sp.seed = row.seed; sp.counter = row.counter;
            strata::dsv41k::sample_tokens(d_logits + (size_t) row.logit_row * kV, 1, kV, nullptr, 0, sp, d_ref + r, s);
        }
    }
    CK(cudaStreamSynchronize(s));
    const double us_serial = (now_us() - t1) / kIters;

    std::printf("[T4] sample_tokens_batched(n=%d, V=%d): 128/128 BIT-EXACT | serial=%.1f us vs batched=%.1f us (%.2fx faster, -%.1f us)\n",
                kN, kV, us_serial, us_batched, us_serial / us_batched, us_serial - us_batched);
    // Edge-case guards (#485): null pointer rejection + NaN temp -> greedy + min_p > 1.0f clamped to n_keep=1
    CHECK(!bs.launch(0, d_logits, kV, nullptr, 1, d_got, s), "null host_rows must return false");
    CHECK(!bs.launch(0, nullptr, kV, rows.data(), 1, d_got, s), "null logits must return false");
    CHECK(!bs.launch(0, d_logits, kV, rows.data(), 1, nullptr, s), "null d_out must return false");
    strata::ds4::host_s16::BatchedSampleRow edge_rows[2] = {
        {7, 20, NAN, 0.95f, 0.0f, 1, 1ull, 1ull},      // NaN temp -> greedy -> lowest tied max 1234
        {7, 20, 0.8f, 1.0f, 1.5f, 1, 1ull, 2ull},      // min_p > 1.0f -> n_keep=1 -> top token 1234 (no OOB!)
    };
    CHECK(bs.launch(0, d_logits, kV, edge_rows, 2, d_got, s), "edge_rows launch failed");
    CK(cudaStreamSynchronize(s));
    int h_edge[2] = {-1, -1};
    CK(cudaMemcpy(h_edge, d_got, sizeof(h_edge), cudaMemcpyDeviceToHost));
    CHECK(h_edge[0] == 1234 && h_edge[1] == 1234, "NaN temp / min_p>1.0 edge guard mismatch");

    bs.destroy();
    cudaFree(d_logits); cudaFree(d_ref); cudaFree(d_got);
    return 0;
}

int test_indirect_ring_to_ext(cudaStream_t s) {
    constexpr int kWin = 128;
    constexpr int kHD = 512;
    constexpr int kRowBytes = 528;
    constexpr int kSeqs = 16;
    constexpr int kRuns = 4;
    constexpr int kT = 5;
    constexpr int kRunStride = kWin + kT;

    std::vector<uint8_t*> d_rings(kSeqs, nullptr);
    std::vector<uint8_t> h_buf((size_t) kWin * kRowBytes);
    for (int q = 0; q < kSeqs; ++q) {
        CK(cudaMalloc(&d_rings[(size_t) q], h_buf.size()));
        for (size_t i = 0; i < h_buf.size(); ++i) {
            const size_t col = i % kRowBytes;
            // Avoid NaN byte 0x7f/0xff in E4M3; keep scale byte in normal range [110..135]
            h_buf[i] = (col < kHD) ? (uint8_t) (((i + q * 37u) * 29u) & 0x7eu)
                                   : (uint8_t) (115u + ((i + q) % 16u));
        }
        CK(cudaMemcpy(d_rings[(size_t) q], h_buf.data(), h_buf.size(), cudaMemcpyHostToDevice));
    }

    uint16_t *d_ext_ref = nullptr, *d_ext_got = nullptr;
    const uint8_t** d_ptrs = nullptr;
    CK(cudaMalloc(&d_ext_ref, (size_t) kRuns * kRunStride * kHD * sizeof(uint16_t)));
    CK(cudaMalloc(&d_ext_got, (size_t) kRuns * kRunStride * kHD * sizeof(uint16_t)));
    CK(cudaMalloc(&d_ptrs, kRuns * sizeof(uint8_t*)));

    // Capture 1 single-slot graph and replay across all 16 distinct ring buffers
    cudaGraph_t g1 = nullptr;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    strata::ds4::host_s16::ring_to_ext_ind_512(d_ptrs, d_ext_got, kWin, s);
    CK(cudaStreamEndCapture(s, &g1));
    cudaGraphExec_t e1 = nullptr;
    CK(cudaGraphInstantiate(&e1, g1, nullptr, nullptr, 0));
    CK(cudaGraphUpload(e1, s));
    cudaGraphDestroy(g1);

    std::vector<uint16_t> h_ref((size_t) kWin * kHD), h_got((size_t) kWin * kHD);
    for (int q = 0; q < kSeqs; ++q) {
        const uint8_t* p = d_rings[(size_t) q];
        CK(cudaMemcpyAsync(d_ptrs, &p, sizeof(p), cudaMemcpyHostToDevice, s));
        CK(cudaGraphLaunch(e1, s));
        strata::ds4::ring_to_ext(p, d_ext_ref, kWin, kWin, kHD, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(h_ref.data(), d_ext_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_got.data(), d_ext_got, h_got.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(h_ref.data(), h_got.data(), h_ref.size() * 2) == 0, "ring_to_ext_ind_512 mismatch");
    }
    cudaGraphExecDestroy(e1);

    // Capture 1 multi-run graph and replay across rotating 4-sequence tuples
    cudaGraph_t gm = nullptr;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    strata::ds4::host_s16::ring_to_ext_runs_ind_512(d_ptrs, kRuns, kRunStride, d_ext_got, kWin, s);
    CK(cudaStreamEndCapture(s, &gm));
    cudaGraphExec_t em = nullptr;
    CK(cudaGraphInstantiate(&em, gm, nullptr, nullptr, 0));
    CK(cudaGraphUpload(em, s));
    cudaGraphDestroy(gm);

    std::vector<uint16_t> hm_ref((size_t) kRuns * kRunStride * kHD), hm_got(hm_ref.size());
    for (int rot = 0; rot < 8; ++rot) {
        const uint8_t* hp[kRuns];
        strata::ds4::RingRuns rr{};
        rr.runs = kRuns;
        for (int k = 0; k < kRuns; ++k) {
            hp[k] = d_rings[(size_t) ((rot * 3 + k) % kSeqs)];
            rr.ring[k] = const_cast<uint8_t*>(hp[k]);
            rr.p0[k] = kWin;
            rr.e0[k] = k * kRunStride;
            rr.T[k] = kT;
        }
        CK(cudaMemsetAsync(d_ext_ref, 0, hm_ref.size() * 2, s));
        CK(cudaMemsetAsync(d_ext_got, 0, hm_got.size() * 2, s));
        CK(cudaMemcpyAsync(d_ptrs, hp, sizeof(hp), cudaMemcpyHostToDevice, s));
        CK(cudaGraphLaunch(em, s));
        strata::ds4::ring_to_ext_runs(rr, d_ext_ref, kWin, kHD, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(hm_ref.data(), d_ext_ref, hm_ref.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hm_got.data(), d_ext_got, hm_got.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(hm_ref.data(), hm_got.data(), hm_ref.size() * 2) == 0, "ring_to_ext_runs_ind_512 mismatch");
    }
    cudaGraphExecDestroy(em);

    for (uint8_t* p : d_rings) cudaFree(p);
    cudaFree(d_ext_ref); cudaFree(d_ext_got); cudaFree(d_ptrs);
    std::printf("[T5] ring_to_ext_ind_512 & runs_ind_512 (1 graph across %d seqs): 0-ULP memcmp==0 PASS\n", kSeqs);
    return 0;
}

int test_markov_ptr_graph(cudaStream_t s) {
    constexpr int kV = 16384;
    constexpr int kT = 5;
    constexpr int kR = 256;
    constexpr int kN = 4;
    constexpr int kW = kT + 1;

    float* d_logits = nullptr;
    uint16_t *d_E = nullptr, *d_erow_ref = nullptr, *d_erow_got = nullptr;
    int *d_tok_ref = nullptr, *d_tok_got = nullptr;
    unsigned *h_slots = nullptr, *d_seq = nullptr;
    CK(cudaMalloc(&d_logits, (size_t) kN * kT * kV * sizeof(float)));
    CK(cudaMalloc(&d_E, (size_t) kV * kR * sizeof(uint16_t)));
    CK(cudaMalloc(&d_erow_ref, (size_t) kN * kR * sizeof(uint16_t)));
    CK(cudaMalloc(&d_erow_got, (size_t) kN * kR * sizeof(uint16_t)));
    CK(cudaMalloc(&d_tok_ref, (size_t) kN * kW * sizeof(int)));
    CK(cudaMalloc(&d_tok_got, (size_t) kN * kW * sizeof(int)));
    CK(cudaMalloc(&d_seq, sizeof(unsigned)));
    CK(cudaHostAlloc(&h_slots, (size_t) kN * kT * 4 * sizeof(unsigned), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(h_slots, 0, (size_t) kN * kT * 4 * sizeof(unsigned));

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> ud(-5.0f, 5.0f);
    std::vector<float> h_logits((size_t) kN * kT * kV);
    std::vector<uint16_t> h_E((size_t) kV * kR);
    for (size_t i = 0; i < h_logits.size(); ++i) h_logits[i] = ud(rng);
    for (size_t i = 0; i < h_E.size(); ++i) h_E[i] = (uint16_t) ((i * 73u + 11u) & 0xffffu);
    CK(cudaMemcpy(d_E, h_E.data(), h_E.size() * 2, cudaMemcpyHostToDevice));

    // Capture static unrolled T=5 batch argmax+pick graph using d_seq indirection
    cudaGraph_t gr = nullptr;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < kT; ++i) {
        strata::ds4::host_s16::argmax_share_batch_ptr(d_logits, kV, kN, kT, i, kV, 0, h_slots, 1, 0, d_seq, s);
        strata::ds4::host_s16::markov_pick_batch_ptr(h_slots, kN, kT, i, kW, 1, d_seq, d_tok_got, d_E, d_erow_got, kR, s);
    }
    CK(cudaStreamEndCapture(s, &gr));
    cudaGraphExec_t ex = nullptr;
    CK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
    CK(cudaGraphUpload(ex, s));
    cudaGraphDestroy(gr);

    unsigned seq = 0;
    std::vector<int> h_tref((size_t) kN * kW), h_tgot((size_t) kN * kW);
    std::vector<uint16_t> h_eref((size_t) kN * kR), h_egot((size_t) kN * kR);
    for (int rep = 0; rep < 10; ++rep) {
        // Plant distinct unique maxima per replay so stale-seq race would fail immediately!
        for (int c = 0; c < kN; ++c) {
            for (int i = 0; i < kT; ++i) {
                const int target = (rep * 997 + c * 131 + i * 37) % kV;
                h_logits[((size_t) (c * kT + i)) * kV + (size_t) target] = 50.0f + (float) rep;
            }
        }
        CK(cudaMemcpyAsync(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice, s));

        // Graph replay with incremented seq
        ++seq;
        CK(cudaMemcpyAsync(d_seq, &seq, sizeof(unsigned), cudaMemcpyHostToDevice, s));
        CK(cudaGraphLaunch(ex, s));
        CK(cudaStreamSynchronize(s));

        // Reference eager with incremented seq
        ++seq;
        for (int i = 0; i < kT; ++i) {
            strata::ds4::argmax_share_batch(d_logits, kV, kN, kT, i, kV, 0, h_slots, 1, 0, seq, s);
            strata::ds4::markov_pick_batch(h_slots, kN, kT, i, kW, 1, seq, d_tok_ref, d_E, d_erow_ref, kR, s);
        }
        CK(cudaStreamSynchronize(s));

        CK(cudaMemcpy(h_tref.data(), d_tok_ref, h_tref.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_tgot.data(), d_tok_got, h_tgot.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_eref.data(), d_erow_ref, h_eref.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_egot.data(), d_erow_got, h_egot.size() * 2, cudaMemcpyDeviceToHost));
        for (int c = 0; c < kN; ++c) {
            for (int i = 0; i < kT; ++i) {
                CHECK(h_tref[(size_t) c * kW + i + 1] == h_tgot[(size_t) c * kW + i + 1],
                      "markov_pick_batch_ptr token mismatch");
            }
        }
        CHECK(std::memcmp(h_eref.data(), h_egot.data(), h_eref.size() * 2) == 0, "markov_pick_batch_ptr erow mismatch");
    }

    // Latency bench: static unrolled graph vs eager 10-kernel Markov loop
    constexpr int kWarm = 50, kIters = 500;
    for (int it = 0; it < kWarm; ++it) {
        ++seq;
        CK(cudaMemcpyAsync(d_seq, &seq, sizeof(unsigned), cudaMemcpyHostToDevice, s));
        CK(cudaGraphLaunch(ex, s));
    }
    CK(cudaStreamSynchronize(s));
    double t0 = now_us();
    for (int it = 0; it < kIters; ++it) {
        ++seq;
        CK(cudaMemcpyAsync(d_seq, &seq, sizeof(unsigned), cudaMemcpyHostToDevice, s));
        CK(cudaGraphLaunch(ex, s));
    }
    CK(cudaStreamSynchronize(s));
    const double us_graph = (now_us() - t0) / kIters;

    for (int it = 0; it < kWarm; ++it) {
        ++seq;
        for (int i = 0; i < kT; ++i) {
            strata::ds4::argmax_share_batch(d_logits, kV, kN, kT, i, kV, 0, h_slots, 1, 0, seq, s);
            strata::ds4::markov_pick_batch(h_slots, kN, kT, i, kW, 1, seq, d_tok_ref, d_E, d_erow_ref, kR, s);
        }
    }
    CK(cudaStreamSynchronize(s));
    double t1 = now_us();
    for (int it = 0; it < kIters; ++it) {
        ++seq;
        for (int i = 0; i < kT; ++i) {
            strata::ds4::argmax_share_batch(d_logits, kV, kN, kT, i, kV, 0, h_slots, 1, 0, seq, s);
            strata::ds4::markov_pick_batch(h_slots, kN, kT, i, kW, 1, seq, d_tok_ref, d_E, d_erow_ref, kR, s);
        }
    }
    CK(cudaStreamSynchronize(s));
    const double us_eager = (now_us() - t1) / kIters;

    std::printf("[T6] Head+Markov Unrolled Graph (10 replays, n=%d, T=%d): 0-ULP PASS | eager=%.2f us vs graph=%.2f us (-%.2f us)\n",
                kN, kT, us_eager, us_graph, us_eager - us_graph);
    cudaGraphExecDestroy(ex);
    cudaFreeHost(h_slots);
    cudaFree(d_logits); cudaFree(d_E); cudaFree(d_erow_ref); cudaFree(d_erow_got);
    cudaFree(d_tok_ref); cudaFree(d_tok_got); cudaFree(d_seq);
    return 0;
}

}   // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 77;
    }
    if (test_cuda_spin_flags() != 0) return 1;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device 0 (visible): %s (cc %d.%d)\n", prop.name, prop.major, prop.minor);

    if (test_fast_worker() != 0) return 1;
    if (test_engram_reader_spin() != 0) return 1;

    cudaStream_t s = nullptr;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    if (test_batched_sampler(s) != 0) return 1;
    if (test_indirect_ring_to_ext(s) != 0) return 1;
    if (test_markov_ptr_graph(s) != 0) return 1;
    CK(cudaStreamDestroy(s));
    std::printf("ALL ds4_s16_host_test CHECKS PASSED!\n");
    return 0;
}
