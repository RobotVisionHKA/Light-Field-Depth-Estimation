// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#ifndef DEVICE_MEMORY_POOL_CUH
#define DEVICE_MEMORY_POOL_CUH

#include <cstddef>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "cuda_common.cuh"

//
// Caching device-memory pool (a simple "caching allocator", like cub::CachingDeviceAllocator
// or RMM's pool). The pipeline requests the SAME handful of buffer sizes every image, so
// instead of paying a synchronous cudaMalloc/cudaFree (~tens of µs each, with occasional
// multi-hundred-ms driver stalls) ~90 times per frame, we recycle freed blocks in a free list
// keyed by exact byte size. After the first image every allocation is a cheap free-list pop —
// no driver call, no device sync.
//
// Multi-GPU: a pooled pointer is only valid in the context of the device it was allocated on
// (cudaMemset / a kernel on a foreign-device pointer fails with "invalid argument"). So the
// free list is keyed by (device, bytes) and each live block's device is tracked, so a block is
// only ever recycled on its own device. This lets a process run the estimator on several
// devices (or switch devices at runtime) without cross-device pointer reuse.
//
// Correctness: callers always memset / fully overwrite (copyFrom / prefix-scan) a buffer before
// reading it, so recycled (stale) contents never leak into results.
//
// Lifetime: recycled blocks are intentionally never cudaFree'd — they are reclaimed by the OS at
// process exit. Calling cudaFree during static destruction (after the CUDA context is torn down)
// is error-prone, and this is a batch tool, so leaking the bounded working set at exit is fine.
//
class DeviceMemoryPool {
public:
    static DeviceMemoryPool& instance() {
        static DeviceMemoryPool pool;
        return pool;
    }

    /** @brief Return a device block of exactly `bytes` on the CURRENT device (recycled if a
     *         block for that device is free, else cudaMalloc). */
    void* allocate(std::size_t bytes) {
        if (bytes == 0) return nullptr;
        int device = 0;
        gpuErrchk(cudaGetDevice(&device));
        std::lock_guard<std::mutex> lock(mutex_);
        auto& bin = free_[{device, bytes}];
        if (!bin.empty()) {
            void* p = bin.back();
            bin.pop_back();
            return p;
        }
        void* p = nullptr;
        gpuErrchk(cudaMalloc(&p, bytes));  // allocated on the current device
        blockDevice_[p] = device;
        return p;
    }

    /** @brief Return a block to ITS device's free list (does not cudaFree — recycled). The
     *         deallocating thread's current device may differ from the block's, so the block's
     *         device is looked up rather than queried. */
    void deallocate(void* ptr, std::size_t bytes) {
        if (ptr == nullptr || bytes == 0) return;
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = blockDevice_.find(ptr);
        const int device = (it != blockDevice_.end()) ? it->second : 0;
        free_[{device, bytes}].push_back(ptr);
    }

private:
    DeviceMemoryPool() = default;
    std::mutex mutex_;  // allocations are main-thread-only, but cheap insurance
    // Free blocks keyed by (device ordinal, exact byte size).
    std::map<std::pair<int, std::size_t>, std::vector<void*>> free_;
    // Device each live block was allocated on, so deallocate() returns it to the right bin.
    std::unordered_map<void*, int> blockDevice_;
};

#endif  // DEVICE_MEMORY_POOL_CUH
