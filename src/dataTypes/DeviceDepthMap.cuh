// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#ifndef DEVICE_DEPTH_MAP_CUH
#define DEVICE_DEPTH_MAP_CUH

#include <vector>

#include "Settings/SettingsConstants.h"  // DEPTH_IM_RES_DIV (default resolution divider)
#include "cuda/CudaBuffer.cuh"

//
// GPU-native (Struct-of-Arrays) per-pixel depth-hypothesis map. This is the device
// counterpart of the CPU reference's `DepthPixelHypothesis[]` (AoS): each field is a
// separate coalesced device buffer. Per the architecture notes, device compute uses
// SoA; the host AoS PixelData/DepthMap (host interchange) is only for staging
// and CPU-dump comparison.
//
// Field set mirrors DepthPixelHypothesis (CPU) / PixelData:
//   isValid, blacklisted, validity_counter, observation_counter,
//   invVirtualDepth, invVirtualDepthVar,
//   invVirtualDepth_smoothed, invVirtualDepthVar_smoothed, longestBaseLine
//

/** @brief POD view of the SoA buffers, passed by value into kernels. */
struct DepthMapDeviceData {
    unsigned char* isValid = nullptr;
    int* blacklisted = nullptr;
    int* validity_counter = nullptr;
    int* observation_counter = nullptr;
    float* invVirtualDepth = nullptr;
    float* invVirtualDepthVar = nullptr;
    float* invVirtualDepth_smoothed = nullptr;
    float* invVirtualDepthVar_smoothed = nullptr;
    float* longestBaseLine = nullptr;
    int width = 0;
    int height = 0;
    // Resolution divider raw sensor image -> this map (out = raw/resDiv per dimension). Only
    // meaningful on the CP map; kernels that need it read it off the CP view. Defaults to the
    // CPU reference value so standalone (test) maps stay at CPU parity.
    float resDiv = DEPTH_IM_RES_DIV;
};

class DeviceDepthMap {
public:
    DeviceDepthMap() = default;

    DeviceDepthMap(int width, int height, float resDiv = DEPTH_IM_RES_DIV) {
        allocate(width, height, resDiv);
    }

    void allocate(int width, int height, float resDiv = DEPTH_IM_RES_DIV) {
        width_ = width;
        height_ = height;
        resDiv_ = resDiv;
        const std::size_t n = static_cast<std::size_t>(width) * height;
        isValid_.allocate(n);
        blacklisted_.allocate(n);
        validity_counter_.allocate(n);
        observation_counter_.allocate(n);
        invVirtualDepth_.allocate(n);
        invVirtualDepthVar_.allocate(n);
        invVirtualDepth_smoothed_.allocate(n);
        invVirtualDepthVar_smoothed_.allocate(n);
        longestBaseLine_.allocate(n);
        // Zero-initialize so unwritten fields are deterministic (the CPU leaves them
        // indeterminate from new[]; only isValid/blacklisted/validity_counter are
        // meaningfully reset there).
        zeroAll();
    }

    /** @brief Device-to-device copy of all fields from src (must match dimensions). Snapshot. */
    void copyFrom(const DeviceDepthMap& src) {
        const std::size_t bytesU8 = static_cast<std::size_t>(width_) * height_ * sizeof(unsigned char);
        const std::size_t bytesI = static_cast<std::size_t>(width_) * height_ * sizeof(int);
        const std::size_t bytesF = static_cast<std::size_t>(width_) * height_ * sizeof(float);
        gpuErrchk(cudaMemcpy(isValid_.data(), src.isValid_.data(), bytesU8, cudaMemcpyDeviceToDevice));
        gpuErrchk(cudaMemcpy(blacklisted_.data(), src.blacklisted_.data(), bytesI, cudaMemcpyDeviceToDevice));
        gpuErrchk(cudaMemcpy(validity_counter_.data(), src.validity_counter_.data(), bytesI, cudaMemcpyDeviceToDevice));
        gpuErrchk(cudaMemcpy(observation_counter_.data(), src.observation_counter_.data(), bytesI, cudaMemcpyDeviceToDevice));
        gpuErrchk(cudaMemcpy(invVirtualDepth_.data(), src.invVirtualDepth_.data(), bytesF, cudaMemcpyDeviceToDevice));
        gpuErrchk(cudaMemcpy(invVirtualDepthVar_.data(), src.invVirtualDepthVar_.data(), bytesF, cudaMemcpyDeviceToDevice));
        gpuErrchk(cudaMemcpy(invVirtualDepth_smoothed_.data(), src.invVirtualDepth_smoothed_.data(), bytesF, cudaMemcpyDeviceToDevice));
        gpuErrchk(cudaMemcpy(invVirtualDepthVar_smoothed_.data(), src.invVirtualDepthVar_smoothed_.data(), bytesF, cudaMemcpyDeviceToDevice));
        gpuErrchk(cudaMemcpy(longestBaseLine_.data(), src.longestBaseLine_.data(), bytesF, cudaMemcpyDeviceToDevice));
    }

    void zeroAll() {
        isValid_.memset(0);
        blacklisted_.memset(0);
        validity_counter_.memset(0);
        observation_counter_.memset(0);
        invVirtualDepth_.memset(0);
        invVirtualDepthVar_.memset(0);
        invVirtualDepth_smoothed_.memset(0);
        invVirtualDepthVar_smoothed_.memset(0);
        longestBaseLine_.memset(0);
    }

    DepthMapDeviceData view() {
        DepthMapDeviceData d;
        d.isValid = isValid_.data();
        d.blacklisted = blacklisted_.data();
        d.validity_counter = validity_counter_.data();
        d.observation_counter = observation_counter_.data();
        d.invVirtualDepth = invVirtualDepth_.data();
        d.invVirtualDepthVar = invVirtualDepthVar_.data();
        d.invVirtualDepth_smoothed = invVirtualDepth_smoothed_.data();
        d.invVirtualDepthVar_smoothed = invVirtualDepthVar_smoothed_.data();
        d.longestBaseLine = longestBaseLine_.data();
        d.width = width_;
        d.height = height_;
        d.resDiv = resDiv_;
        return d;
    }

    std::vector<unsigned char> downloadIsValid() const { return isValid_.download(); }
    std::vector<int> downloadValidityCounter() const { return validity_counter_.download(); }
    std::vector<int> downloadBlacklisted() const { return blacklisted_.download(); }
    std::vector<float> downloadInvVirtualDepth() const { return invVirtualDepth_.download(); }
    std::vector<float> downloadInvVirtualDepthVar() const { return invVirtualDepthVar_.download(); }
    std::vector<float> downloadInvVirtualDepthSmoothed() const { return invVirtualDepth_smoothed_.download(); }
    std::vector<float> downloadInvVirtualDepthVarSmoothed() const { return invVirtualDepthVar_smoothed_.download(); }

    int width() const { return width_; }
    int height() const { return height_; }

private:
    int width_ = 0;
    int height_ = 0;
    float resDiv_ = DEPTH_IM_RES_DIV;
    CudaBuffer<unsigned char> isValid_;
    CudaBuffer<int> blacklisted_;
    CudaBuffer<int> validity_counter_;
    CudaBuffer<int> observation_counter_;
    CudaBuffer<float> invVirtualDepth_;
    CudaBuffer<float> invVirtualDepthVar_;
    CudaBuffer<float> invVirtualDepth_smoothed_;
    CudaBuffer<float> invVirtualDepthVar_smoothed_;
    CudaBuffer<float> longestBaseLine_;
};

#endif  // DEVICE_DEPTH_MAP_CUH
