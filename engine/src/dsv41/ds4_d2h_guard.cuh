// Cleanroom pageable-D2H allocator-lock deadlock guard for CUDA multi-GPU / TP execution.
// When a host destination buffer is unregistered (pageable) memory and the stream is not capturing
// a CUDA graph, drains the stream outside the driver via cudaStreamQuery before issuing D2H copy.
// Pinned buffers and CUDA Graph capture bypass the poll with zero extra synchronization.
#pragma once

#include <chrono>
#include <cstddef>
#include <thread>

#if !defined(STRATA_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL)
#include <cuda_runtime.h>
#endif

namespace strata::ds4 {

// Returns true when `dst_host` is ordinary (unregistered / pageable) host memory on CUDA.
inline bool d2h_ptr_is_pageable(const void* dst_host) {
#if !defined(STRATA_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL)
    if (dst_host == nullptr) return false;
    cudaPointerAttributes attr{};
    const cudaError_t ae = cudaPointerGetAttributes(&attr, dst_host);
    if (ae != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    return attr.type == cudaMemoryTypeUnregistered;
#else
    (void) dst_host;
    return false;
#endif
}

// Polls `s` to completion outside the driver (yield for 20 ms, then 50 us backoff) unless `s` is
// currently capturing a CUDA graph. Prevents NVIDIA driver allocator-lock inversion when a TP peer
// allocates while another rank waits on a pageable D2H copy.
inline cudaError_t wait_stream_outside_driver(cudaStream_t s) {
#if !defined(STRATA_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL)
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaError_t err = cudaStreamIsCapturing(s, &cap);
    if (err != cudaSuccess || cap != cudaStreamCaptureStatusNone) return err;
    const auto t0 = std::chrono::steady_clock::now();
    while ((err = cudaStreamQuery(s)) == cudaErrorNotReady) {
        if (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(20)) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    return err;
#else
    (void) s;
    return cudaSuccess;
#endif
}

// Safe D2H cudaMemcpyAsync wrapper: drains `s` outside the driver when `dst_host` is pageable.
inline cudaError_t safe_d2h_async(void* dst_host, const void* src_dev, size_t nbytes, cudaStream_t s) {
    if (nbytes == 0) return cudaSuccess;
    if (d2h_ptr_is_pageable(dst_host)) {
        const cudaError_t we = wait_stream_outside_driver(s);
        if (we != cudaSuccess) return we;
    }
    return cudaMemcpyAsync(dst_host, src_dev, nbytes, cudaMemcpyDeviceToHost, s);
}

// Safe D2H cudaMemcpy2DAsync wrapper for strided pageable buffers.
inline cudaError_t safe_d2h_2d_async(void* dst_host, size_t dpitch, const void* src_dev, size_t spitch,
                                     size_t width, size_t height, cudaStream_t s) {
    if (width == 0 || height == 0) return cudaSuccess;
    if (d2h_ptr_is_pageable(dst_host)) {
        const cudaError_t we = wait_stream_outside_driver(s);
        if (we != cudaSuccess) return we;
    }
    return cudaMemcpy2DAsync(dst_host, dpitch, src_dev, spitch, width, height, cudaMemcpyDeviceToHost, s);
}

}  // namespace strata::ds4
