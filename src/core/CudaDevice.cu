// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "core/CudaDevice.h"

#include <cuda_runtime.h>

namespace cde {

int cudaDeviceCount() {
    int count = 0;
    // cudaGetDeviceCount errors (rather than returning 0) when there is no driver; treat
    // any failure as "no devices" so callers on CPU-only hosts get an empty list.
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}

std::vector<CudaDeviceInfo> listCudaDevices() {
    std::vector<CudaDeviceInfo> devices;
    const int count = cudaDeviceCount();
    devices.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) continue;
        CudaDeviceInfo info;
        info.index = i;
        info.name = prop.name;
        info.totalMemBytes = prop.totalGlobalMem;
        devices.push_back(std::move(info));
    }
    return devices;
}

}  // namespace cde
