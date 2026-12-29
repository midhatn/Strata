// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_gguf.cuh - a GGUF's weights on the device for maya-ds4 (unsloth's DeepSeek-V4.1-Flash-1017 GGUFs,
// tools/ds4/pack_gguf.py): the dense matrices in BF16 and the routed experts in MXFP4.  They stand in for
// strata::dsv41k::exl3's matrices and experts (an x3::Mat with fmt kFmtBF16, an x3::ExpertLayout with fmt kFmtMXFP4)
// with the same arguments and the same results' layout, so the engine's paths (decode, verify windows, chunked prompts,
// tensor parallel) take either format.
//
// MXFP4 is ggml's block_mxfp4: 32 values in 17 bytes, an E8M0 scale e then 16 bytes of E2M1 codes - value j of the
// block in byte j's low nibble (j < 16) or byte j - 16's high nibble, worth kvalues[code] * 2^(e - 128) with kvalues
// {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12} (the E2M1 values doubled).  A matrix is [out][in / 32] blocks
// (row r = output r), as the GGUF stores it, so an expert's blob is its gate, up and down matrices one after another.
// Every product is an F32 sum of exactly dequantised weights times F32 activations, and a window's entry gets the bits
// the token path gives it (the same kernel, the same order).
#pragma once

#include "strata/dsv41/exl3.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace strata::ds4::gguf {

namespace x3 = strata::dsv41k::exl3;

constexpr int kFmtBF16 = 1;    // x3::Mat::fmt
constexpr int kFmtMXFP4 = 2;   // x3::ExpertLayout::fmt (and an expert's matrix as an x3::Mat)
constexpr int kFmtQ8_0 = 3;    // x3::Mat::fmt: ggml's Q8_0, an FP16 scale and 32 int8 in 34 bytes (UD-Q4_K_XL's dense)
constexpr int kFmtGG = 4;      // x3::Mat::fmt: ggml's low-bit block type m.K (ds4_iq.cuh's: IQ2_XXS ..
                               // Q4_K), [n][k / 256]
constexpr int kMxBlock = 32, kMxBytes = 17, kQ8Bytes = 34;
constexpr int kTypeMXFP4 = 39;   // ggml's type id

/// Bytes of an MXFP4 row of k values (k % 32 == 0), and of a matrix of n such rows.
__host__ __device__ inline size_t mx_row_bytes(int64_t k) { return (size_t) (k / kMxBlock) * kMxBytes; }
__host__ __device__ inline size_t mx_bytes(int64_t n, int64_t k) { return (size_t) n * mx_row_bytes(k); }
__host__ __device__ inline size_t q8_row_bytes(int64_t k) { return (size_t) (k / 32) * kQ8Bytes; }

/// A GGUF expert layer (x3::ExpertLayout::fmt kFmtMXFP4: block-quantized experts read in place) keeps each role's ggml
/// type in lay.K[r] (r: gate, up, down; 0 = MXFP4): MXFP4 takes these kernels, the low-bit types ds4_iq.cuh's
/// (gate and up of one type).  Roles of one layer may differ (down of another type); MXFP4 and a low-bit type do not
/// mix.
inline int expert_type(const x3::ExpertLayout& l, int r) { return l.K[r] == 0 ? kTypeMXFP4 : l.K[r]; }
inline bool mx_experts(const x3::ExpertLayout& l) {
    return expert_type(l, 0) == kTypeMXFP4 && expert_type(l, 1) == kTypeMXFP4 && expert_type(l, 2) == kTypeMXFP4;
}
/// Bytes of a row of k values of an expert type (0: not one the device kernels take, or k not whole blocks).
size_t type_row_bytes(int type, int64_t k);
/// Values a block of an expert type (32: MXFP4, 256: the low-bit ones; 0: neither).
int type_block(int type);
/// The type's name (ggml's), "?" when unknown.
const char* type_name(int type);
/// Whether the device kernels take this type (MXFP4 is its own path; the i-quants and K-quants ds4_iq.cu instantiates).
/// A false here with a layout known to type_row_bytes() means the CPU lane reads it and it must not enter the VRAM tier.
bool type_on_device(int type);
/// Whether the *chunk* path's expert tile GEMM (ds4_mm.metal on Metal) takes this type.  IQ1_M has a matvec kernel on
/// Metal but no tile kernel there, so a prompt in chunks would stream it to the GPU and stop; false here means the
/// prompts must run in windows instead (ds4_model.cu switches, and says so).
bool type_on_chunk(int type);

/// The per-stream scratch of the MXFP4 experts on the current device (once per stream, as x3::prepare).
bool prepare(cudaStream_t s);

/// x3::mv's contract for GGUF matrices (F32 activations): each job's m->fmt kFmtBF16 (raw = BF16 [n][ld], ld values a
/// row), kFmtMXFP4 (raw = MXFP4 [n][k / 32] blocks, ld bytes a row; 0: mx_row_bytes(k)) - an expert's matrix in VRAM -
/// or kFmtQ8_0 (raw = Q8_0 [n][k / 32] blocks, ld bytes a row; 0: q8_row_bytes(k)).
bool mv(const x3::MvJob* jobs, int n, cudaStream_t s);
/// Fused Q5_K shared-expert gate+up+SwiGLU (returns false to fall back to separate mv + swiglu).
bool mv_swiglu(const x3::Mat& w1, const x3::Mat& w3, const float* x, int ncol, size_t x_cs,
               float limit, float* out, size_t out_cs, cudaStream_t s);
/// The columns [c0, c0 + nc) of such a matrix: its rows c0 .. c0 + nc - 1, a contiguous range.
x3::Mat view(const x3::Mat& m, int c0, int nc);
/// x3::reconstruct_rows' layout from a BF16 or Q8_0 matrix: dst[r][c] = W[c][r] (n rows of k values), F16 or BF16
/// bits (a Q8_0 weight rounded to them).
void rows(const x3::Mat& m, uint16_t* dst, bool bf16, cudaStream_t s);

/// x3::moe_gate_up / moe_down / win_experts / set_gate_up / set_down for a GGUF's experts (lay.fmt == kFmtMXFP4; the
/// roles' types in lay.K, see expert_type).
void moe_gate_up(const x3::MoeArgs& a, const float* x, float* h, cudaStream_t s);
void moe_down(const x3::MoeArgs& a, const float* h, const float* sh_out, float* out, cudaStream_t s);
bool win_experts(const x3::WinArgs& a, cudaStream_t s);
void set_gate_up(const x3::SetArgs& a, const float* x, int ldx, const int* row_idx, uint16_t* h16, int ldh,
                 cudaStream_t s, const int* h_bounds = nullptr);
void set_down(const x3::SetArgs& a, const uint16_t* h16, int ldh, float* y, int ldy, cudaStream_t s,
              const int* h_bounds = nullptr);

/// (tests) rows of k values (k % 256 == 0, rows k apart) rounded as the CPU lane rounds a low-bit expert's activations
/// (ggml's Q8_K): q[r][k] int8 and d[r][k / 32] (each 256's scale in its eight 32-blocks) - what the low-bit experts'
/// kernels take (unless DS4_IQ_Q8K=0)
void act_q8k(const float* x, int rows, int k, int8_t* q, float* d, cudaStream_t s);

/// Bit flags carried in x3::ExpertLayout::cb (unused for kFmtMXFP4; EXL3 uses bits 0..3) marking
/// expert roles stored in 0-VRAM Block-Major [nb][N] SoA layout:
///   - MXFP4 (17 B/32w): qs[nb][N][16] + e[nb][N] (exact same byte count as AoS).
///   - IQ1_S (50 B/256w): qs[2*nb][N][16] + qh[nb][N][16] + d[nb][N] (exact same byte count).
///   - IQ1_M (56 B/256w): qs[2*nb][N][16] + qh[nb][N][16] + sc[nb][N][8] (exact same byte count).
///   - IQ2_XXS (66 B/256w): qs[4*nb][N][16] + d[nb][N] (exact same byte count).
///   - IQ2_S (82 B/256w): qs_sg[4*nb][N][16] + qhsc[nb][N][16] + d[nb][N] (exact same byte count).
/// Default cb == 2 has (cb & kBsoaMask) == 0, preserving 100% AoS backward compatibility.
constexpr int kBsoaRole0 = 0x100;   // gate
constexpr int kBsoaRole1 = 0x200;   // up
constexpr int kBsoaRole2 = 0x400;   // down
constexpr int kBsoaMask  = 0x700;

inline int bsoa_role_mask(const x3::ExpertLayout& l) { return (l.cb & kBsoaMask) >> 8; }
inline bool is_bsoa_role(const x3::ExpertLayout& l, int r) { return ((l.cb >> (8 + r)) & 1) != 0; }
inline void set_bsoa_role(x3::ExpertLayout& l, int r) { l.cb |= (kBsoaRole0 << r); }
inline void set_bsoa_mask(x3::ExpertLayout& l, int mask) { l.cb = (l.cb & ~kBsoaMask) | ((mask & 7) << 8); }
inline void clear_bsoa(x3::ExpertLayout& l) { l.cb &= ~kBsoaMask; }

/// Whether 0-VRAM Block-Major SoA kernels are enabled on the current device (DS4_BSOA=0 disables;
/// default ON on CUDA sm_70..75, OFF on other architectures/backends).
bool bsoa_enabled();
/// Returns the 3-bit role mask (bit r = role r eligible) for an expert blob of dimensions (n_embd, n_ff).
/// Requires DS4_BSOA!=0, supported device, 16-byte aligned role offsets/blob_bytes, and eligible types
/// (MXFP4, IQ1_S, IQ1_M, IQ2_XXS, IQ2_S); gate and up are enabled together as a pair (bits 0|1).
int bsoa_eligible_mask(const x3::ExpertLayout& l, int n_embd, int n_ff, size_t blob_bytes);

/// Host-side 0-VRAM Block-Major [nb][N] SoA repack (thread-safe, zero GPU memory).
bool repack_soa_mxfp4_host(const uint8_t* src_aos, uint8_t* dst_soa, int n, int k);
bool repack_soa_iq_host(int type, const uint8_t* src_aos, uint8_t* dst_soa, int n, int k);
/// Repacks roles marked by bsoa_role_mask(l) from AoS src_blob into dst_blob (copies unmarked roles verbatim).
bool repack_expert_soa_host(const x3::ExpertLayout& l, int n_embd, int n_ff,
                            const uint8_t* src_blob, uint8_t* dst_blob);
/// Device-side in-place Block-Major [nb][N] SoA repack on copy stream cs for dynamically streamed expert slots
/// (lazily allocates a single ~3.2 MiB scratch buffer per stream only when called; 0 B VRAM if unused).
bool repack_expert_soa_device(const x3::ExpertLayout& l, int n_embd, int n_ff,
                              uint8_t* dst_blob, cudaStream_t cs);

/// Launch failures of these kernels since the process started (each is also printed).
int launch_errors();
int apply_uniform_carveout(int mode);

}  // namespace strata::ds4::gguf
