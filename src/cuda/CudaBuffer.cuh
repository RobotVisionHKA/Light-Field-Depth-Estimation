// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#ifndef CUDA_BUFFER_CUH
#define CUDA_BUFFER_CUH

#include <cuda_runtime.h>
#include <cstddef>
#include <utility>
#include <vector>

#include "cuda_common.cuh"
#include "DeviceMemoryPool.cuh"

//
// CudaBuffer<T> — a thin RAII wrapper around a linear `cudaMalloc`/`cudaFree`
// device allocation of `count` elements of trivially-copyable T.
//
// This is the workhorse for GPU-native Struct-of-Arrays layouts (one CudaBuffer per
// field). It deliberately stays minimal: ownership, sizing, and host<->device
// copies. It is move-only (no accidental double-free); copies are explicit via
// upload()/download().
//
// All CUDA calls are checked with gpuErrchk. T must be trivially copyable.
//
template <typename T>
class CudaBuffer {
public:
    CudaBuffer() = default;

    explicit CudaBuffer(std::size_t count) { allocate(count); }

    ~CudaBuffer() { release(); }

    // move-only
    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;

    CudaBuffer(CudaBuffer&& other) noexcept
        : d_ptr_(other.d_ptr_), count_(other.count_) {
        other.d_ptr_ = nullptr;
        other.count_ = 0;
    }

    CudaBuffer& operator=(CudaBuffer&& other) noexcept {
        if (this != &other) {
            release();
            d_ptr_ = other.d_ptr_;
            count_ = other.count_;
            other.d_ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    /** @brief (Re)allocate to hold `count` elements. Frees any prior allocation. */
    void allocate(std::size_t count) {
        if (count_ == count && d_ptr_ != nullptr) {
            return;
        }
        release();
        if (count > 0) {
            d_ptr_ = static_cast<T*>(DeviceMemoryPool::instance().allocate(count * sizeof(T)));
        }
        count_ = count;
    }

    /** @brief Return the allocation to the device-memory pool (idempotent). */
    void release() {
        if (d_ptr_ != nullptr) {
            DeviceMemoryPool::instance().deallocate(d_ptr_, count_ * sizeof(T));
            d_ptr_ = nullptr;
        }
        count_ = 0;
    }

    /** @brief Copy `count()` elements from host pointer to device (host must hold >= count() elements). */
    void upload(const T* host_src) {
        gpuErrchk(cudaMemcpy(d_ptr_, host_src, count_ * sizeof(T), cudaMemcpyHostToDevice));
    }

    void upload(const std::vector<T>& host_src) {
        allocate(host_src.size());
        upload(host_src.data());
    }

    /** @brief Copy `count()` elements from device to host pointer (host must hold >= count() elements). */
    void download(T* host_dst) const {
        gpuErrchk(cudaMemcpy(host_dst, d_ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
    }

    std::vector<T> download() const {
        std::vector<T> out(count_);
        if (count_ > 0) {
            download(out.data());
        }
        return out;
    }

    /** @brief Set every byte of the buffer to `value` (e.g. 0 to zero-initialize). */
    void memset(int value) {
        gpuErrchk(cudaMemset(d_ptr_, value, count_ * sizeof(T)));
    }

    T* data() { return d_ptr_; }
    const T* data() const { return d_ptr_; }
    std::size_t count() const { return count_; }
    std::size_t bytes() const { return count_ * sizeof(T); }
    bool empty() const { return count_ == 0; }

private:
    T* d_ptr_ = nullptr;
    std::size_t count_ = 0;
};

#endif // CUDA_BUFFER_CUH
