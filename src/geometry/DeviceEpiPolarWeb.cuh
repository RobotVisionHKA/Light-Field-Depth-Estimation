// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#ifndef DEVICE_EPI_POLAR_WEB_CUH
#define DEVICE_EPI_POLAR_WEB_CUH

#include "cuda/CudaBuffer.cuh"
#include "geometry/EpiPolarWeb.h"

//
// GPU-native (CSR) view of the epipolar-line web. The host EpiPolarWeb builds the
// ragged rings; this uploads the flattened arrays. Stereo kernels iterate rings via
// ringOffsets, shortest baseline first.
//

/** @brief POD view passed by value into kernels (raw device pointers). */
struct EpiPolarWebDeviceData {
    const int* ringOffsets = nullptr;     ///< nRings+1; ring r = [ringOffsets[r], ringOffsets[r+1])
    const float* epx = nullptr;           ///< flat direction x per line (float: halves web bandwidth vs double)
    const float* epy = nullptr;           ///< flat direction y per line
    const float* baseLineDist = nullptr;  ///< flat baseline distance per line
    const float* minVirtualDepth = nullptr;

    // Double copies of the direction and baseline. The camera-model focus synthesis
    // (findVisibleMicroLenses) rounds epiLine*baseLineDist in double on the CPU; a float
    // product can land on the other side of a .5 there.
    const double* epxD = nullptr;
    const double* epyD = nullptr;
    const double* baseLineDistD = nullptr;

    int numRings = 0;
    int numLines = 0;
};

class DeviceEpiPolarWeb {
public:
    explicit DeviceEpiPolarWeb(const EpiPolarWeb& host) {
        numRings_ = host.numRings();
        numLines_ = host.numLines();
        ringOffsets_.upload(host.ringOffsets);
        // Convert double→float on the host before upload; precision is sufficient for pixel-level
        // epipolar directions and baseline distances (all values are O(1) to O(hundreds)).
        auto toFloat = [](const std::vector<double>& v) {
            std::vector<float> f(v.size());
            for (std::size_t i = 0; i < v.size(); ++i) f[i] = static_cast<float>(v[i]);
            return f;
        };
        epx_.upload(toFloat(host.epx));
        epy_.upload(toFloat(host.epy));
        baseLineDist_.upload(toFloat(host.baseLineDist));
        minVirtualDepth_.upload(toFloat(host.minVirtualDepth));
        epxD_.upload(host.epx);
        epyD_.upload(host.epy);
        baseLineDistD_.upload(host.baseLineDist);
    }

    EpiPolarWebDeviceData view() const {
        EpiPolarWebDeviceData d;
        d.ringOffsets = ringOffsets_.data();
        d.epx = epx_.data();
        d.epy = epy_.data();
        d.baseLineDist = baseLineDist_.data();
        d.minVirtualDepth = minVirtualDepth_.data();
        d.epxD = epxD_.data();
        d.epyD = epyD_.data();
        d.baseLineDistD = baseLineDistD_.data();
        d.numRings = numRings_;
        d.numLines = numLines_;
        return d;
    }

    int numRings() const { return numRings_; }
    int numLines() const { return numLines_; }

private:
    int numRings_ = 0;
    int numLines_ = 0;
    CudaBuffer<int> ringOffsets_;
    CudaBuffer<float> epx_;
    CudaBuffer<float> epy_;
    CudaBuffer<float> baseLineDist_;
    CudaBuffer<float> minVirtualDepth_;
    CudaBuffer<double> epxD_;
    CudaBuffer<double> epyD_;
    CudaBuffer<double> baseLineDistD_;
};

#endif  // DEVICE_EPI_POLAR_WEB_CUH
