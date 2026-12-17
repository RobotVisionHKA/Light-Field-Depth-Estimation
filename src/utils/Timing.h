// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#pragma once
//
// Lightweight timing facility for profiling the depth pipeline. Accumulates per-named-stage
// elapsed milliseconds (count / total / min / max) and prints an aggregate table.
//
// Two clocks:
//  - Host/disk stages: std::chrono::steady_clock (ScopedCpuTimer).
//  - GPU stages: CUDA events (ScopedGpuTimer) for accurate device timing.
//
// Usage:
//   StageTimer T;
//   { ScopedCpuTimer t(T, "load"); ... }
//   { ScopedGpuTimer t(T, "rawDepth"); launchKernel(...); }   // records events on the stream
//   T.report();
//
// Header-only; the GPU path includes <cuda_runtime.h>. Not thread-safe (single-thread driver loop).
//
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include <cuda_runtime.h>

class StageTimer {
public:
    // Thread-safe: the driver may record save stages from a background saver thread while the
    // main thread records load/estimate stages concurrently.
    void add(const std::string& stage, double ms) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& s = stats_[stage];
        if (s.count == 0) {
            s.order = static_cast<int>(stats_.size()) - 1;
            s.minMs = s.maxMs = ms;
        } else {
            s.minMs = std::min(s.minMs, ms);
            s.maxMs = std::max(s.maxMs, ms);
        }
        s.totalMs += ms;
        s.count++;
    }

    /** @brief Print an aggregate table: per stage count, total, mean, min, max (ms). */
    void report(const char* title = "Timing (ms)") const {
        // preserve first-seen order
        std::vector<std::pair<std::string, Stat>> rows(stats_.begin(), stats_.end());
        std::sort(rows.begin(), rows.end(),
                  [](const auto& a, const auto& b) { return a.second.order < b.second.order; });
        printf("\n==================== %s ====================\n", title);
        printf("%-16s %7s %12s %10s %10s %10s\n", "stage", "count", "total", "mean", "min", "max");
        double grandTotal = 0;
        for (const auto& [name, s] : rows) {
            const double mean = s.count ? s.totalMs / s.count : 0.0;
            printf("%-16s %7d %12.1f %10.3f %10.3f %10.3f\n", name.c_str(), s.count, s.totalMs, mean,
                   s.minMs, s.maxMs);
            grandTotal += s.totalMs;
        }
        printf("%-16s %7s %12.1f\n", "TOTAL", "", grandTotal);
        printf("=====================================================================\n");
    }

    int count(const std::string& stage) const {
        auto it = stats_.find(stage);
        return it == stats_.end() ? 0 : it->second.count;
    }

private:
    struct Stat {
        double totalMs = 0, minMs = 0, maxMs = 0;
        int count = 0;
        int order = 0;
    };
    std::map<std::string, Stat> stats_;
    std::mutex mutex_;
};

/** @brief Times a host-code scope with steady_clock and records it into a StageTimer. */
class ScopedCpuTimer {
public:
    ScopedCpuTimer(StageTimer& t, std::string stage)
        : timer_(t), stage_(std::move(stage)), start_(std::chrono::steady_clock::now()) {}
    ~ScopedCpuTimer() {
        const auto end = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(end - start_).count();
        timer_.add(stage_, ms);
    }

private:
    StageTimer& timer_;
    std::string stage_;
    std::chrono::steady_clock::time_point start_;
};

/**
 * @brief Times a GPU scope with CUDA events. Records a start event on construction and a stop
 * event on destruction, synchronizes the stop event, and adds the elapsed device time.
 * (The pipeline already synchronizes per stage, so the added sync here is not extra overhead.)
 */
class ScopedGpuTimer {
public:
    ScopedGpuTimer(StageTimer& t, std::string stage, cudaStream_t stream = nullptr)
        : timer_(t), stage_(std::move(stage)), stream_(stream) {
        cudaEventCreate(&start_);
        cudaEventCreate(&stop_);
        cudaEventRecord(start_, stream_);
    }
    ~ScopedGpuTimer() {
        cudaEventRecord(stop_, stream_);
        cudaEventSynchronize(stop_);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start_, stop_);
        timer_.add(stage_, ms);
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

private:
    StageTimer& timer_;
    std::string stage_;
    cudaStream_t stream_;
    cudaEvent_t start_{}, stop_{};
};
