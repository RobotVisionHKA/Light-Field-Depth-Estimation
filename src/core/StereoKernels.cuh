// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#ifndef STEREO_KERNELS_CUH
#define STEREO_KERNELS_CUH

#include <cuda_runtime.h>

#include "dataTypes/DeviceDepthMap.cuh"
#include "geometry/DeviceEpiPolarWeb.cuh"
#include "geometry/DeviceMicroLensGrid.cuh"

//
// Raw inverse-virtual-depth estimation: the CUDA port of
// LfDepthEstimation::estimateVirtualDepth + observeInverseVirtualDepth(Create/Update)
// + doStereo (no-camera-model path) and doStereo_3_0 (camera model 3.0: epipolar lines
// and baselines from the undistorted lens centers, search range in micro-image
// coordinates, disparity corrected by the image/lens center offsets). One thread per pixel; each pixel's hypothesis is
// computed independently (doStereo reads only read-only image/gradient/grid/epiweb and
// mutates only this pixel's local hypothesis), so no ping-pong or atomics are needed.
//

namespace lfde {

/** @brief Read-only inputs for the stereo estimation kernel. */
struct StereoInputs {
    const float* image = nullptr;
    const float* gradientX = nullptr;
    const float* gradientY = nullptr;
    const float* absGradient2 = nullptr;
    GridDeviceData grid;
    EpiPolarWebDeviceData web;
    bool doSubPixelStereo = true;
    bool allowOnlySubPixelAccuracy = true;
    /// Camera model 3.0 path. Requires grid.imageCenterUndistX/Y and lensCenterUndistX/Y.
    bool model30 = false;
};

/**
 * @brief Estimate the raw inverse-virtual-depth map. Writes `out` (must be reset/
 *        allocated to grid dimensions). Mirrors estimateVirtualDepth().
 * @param maxRings  Cap on epipolar web rings visited per pixel (-1 = all rings). Fewer rings
 *                  = faster but shallower depth for far/textured pixels. See settings.max_stereo_rings.
 */
void launchEstimateVirtualDepth(const StereoInputs& in, const DepthMapDeviceData& out,
                                int maxRings = -1, cudaStream_t stream = nullptr);

}  // namespace lfde

#endif  // STEREO_KERNELS_CUH
