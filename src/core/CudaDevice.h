// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#pragma once
//
// CUDA-free device enumeration. Deliberately includes no CUDA headers so plain C++
// consumers (e.g. a GUI panel that only forward-declares the estimator) can list the
// available GPUs to offer a device-selection control. The implementation lives in
// CudaDevice.cu.
//
#include <cstddef>
#include <string>
#include <vector>

namespace cde {

/// One visible CUDA device.
struct CudaDeviceInfo {
    int index = -1;             ///< Device ordinal to pass as LfDepthEstimation's cudaDevice.
    std::string name;           ///< Human-readable name (e.g. "NVIDIA RTX A5000").
    std::size_t totalMemBytes = 0;  ///< Total global memory.
};

/// Enumerate the visible CUDA devices. Returns an empty vector if the driver is missing
/// or no device is present (safe to call on a CPU-only host). Ordinals are dense 0..N-1.
std::vector<CudaDeviceInfo> listCudaDevices();

/// Number of visible CUDA devices (0 if none / no driver).
int cudaDeviceCount();

}  // namespace cde
