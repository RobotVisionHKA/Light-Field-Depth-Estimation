// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#ifndef RAW_FILTER_KERNELS_CUH
#define RAW_FILTER_KERNELS_CUH

#include <cuda_runtime.h>

#include "dataTypes/DeviceDepthMap.cuh"

//
// Raw-image depth-map filtering: the CUDA port of
//   removeOutliersDepthMapRaw -> fillHolesDepthMapRaw -> setDepthMapSmoothedRaw.
//
// Each stage reads from a snapshot of the map (the CPU uses otherDepthMapRaw) and
// writes the live map, so callers pass separate snapshot/live views where needed.
//

namespace lfde {

/**
 * @brief Neighborhood variance-weighted outlier rejection. Reads `snapshot`, writes
 *        `live.isValid` only. Mirrors removeOutliersDepthMapRaw.
 */
void launchRemoveOutliersRaw(const DepthMapDeviceData& snapshot, const DepthMapDeviceData& live,
                             cudaStream_t stream = nullptr);

/**
 * @brief Build the 2D validity-counter integral image (row cumsum then column cumsum)
 *        over valid pixels of `dm`. `integral` must hold width*height ints.
 *        Mirrors buildRegIntegralBufferRaw.
 */
void launchBuildValidityIntegralRaw(const DepthMapDeviceData& dm, int* integral,
                                    cudaStream_t stream = nullptr);

/**
 * @brief Fill holes (invalid valid-pixel locations with enough gradient and neighborhood
 *        validity) using an inverse-variance-weighted neighborhood mean. Reads `snapshot`
 *        and `integral`, writes filled hypotheses to `live`. Mirrors fillHolesDepthMapRaw.
 */
void launchFillHolesRaw(const DepthMapDeviceData& snapshot, const DepthMapDeviceData& live,
                        const int* integral, const unsigned char* validPixel,
                        const float* absGradient2, cudaStream_t stream = nullptr);

/**
 * @brief Copy invVirtualDepth(Var) -> *_smoothed for valid pixels. Mirrors
 *        setDepthMapSmoothedRaw.
 */
void launchSetSmoothedRaw(const DepthMapDeviceData& dm, cudaStream_t stream = nullptr);

}  // namespace lfde

#endif  // RAW_FILTER_KERNELS_CUH
