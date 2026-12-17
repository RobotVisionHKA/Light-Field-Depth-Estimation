// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#ifndef CP_FILTER_KERNELS_CUH
#define CP_FILTER_KERNELS_CUH

#include <cuda_runtime.h>

#include "Settings/SettingsConstants.h"  // OUTLIER_*_FAC defaults
#include "dataTypes/DeviceDepthMap.cuh"

//
// Central-perspective depth-map filtering: CUDA port of
//   removeOutliersDepthMapCp -> fillHolesDepthMapCp -> regularizeDepthMapCp -> fillDepthMapCp.
//
// Each stage reads a snapshot of the map and writes the live map (the CPU uses
// otherDepthMapCp); these launch wrappers create the snapshot internally so callers just
// chain them on the live DeviceDepthMap.
//
// NOTE: the CPU removeOutliersDepthMapCp neighborhood pass has a bug — its inner-y loop
// bound is `widthOut` instead of `heightOut`, causing out-of-bounds reads on the bottom
// ~radius rows (garbage-dependent). This port uses the correct `heightOut` bound; those
// bottom-edge pixels may differ from the CPU dump (absorbed by the test's mismatch budget).
//

namespace lfde {

/**
 * @brief CP outlier removal: a variance test then a dynamic-radius neighborhood test.
 *        varianceRemovalFac gates the variance test (invalidate when var > fac * depth^4),
 *        removalFac the neighborhood test (invalidate when (d - mean)^2 > fac * varMean).
 *        Both default to the CPU reference value 4; larger = more permissive (fewer drops).
 */
void launchRemoveOutliersCp(const DepthMapDeviceData& live,
                            float varianceRemovalFac = OUTLIER_VARIANCE_REMOVAL_FAC,
                            float removalFac = OUTLIER_REMOVAL_FAC,
                            cudaStream_t stream = nullptr);

/** @brief CP hole filling (radius HOLE_FILL_RADIUS_CP, integral-image gated). */
void launchFillHolesCp(const DepthMapDeviceData& live, cudaStream_t stream = nullptr);

/** @brief CP regularization: consensus-weighted Gaussian smoothing into the *_smoothed fields. */
void launchRegularizeCp(const DepthMapDeviceData& live, cudaStream_t stream = nullptr);

/**
 * @brief Final dense hole fill for synthesis: 1/r^2-weighted average over a (2*radius+1)^2 window
 *        into *_smoothed. radius 35 matches the CPU no-model value (exact parity); a smaller radius
 *        is ~O(radius^2) cheaper but leaves larger holes unfilled (focus renders those at the default
 *        depth). Default 35 keeps the test fixtures at CPU parity; the driver lowers it for throughput.
 */
void launchFillDepthMapCp(const DepthMapDeviceData& live, int radius = 35,
                          cudaStream_t stream = nullptr);

/**
 * @brief Optional post-fill smoothing: (2*radius+1)^2 median then mean on *_smoothed.
 *        radius 5 = the CPU reference 11x11 window. Supported range [1, 10] (the median's
 *        per-thread sort buffer is compile-time sized); out-of-range values are clamped.
 */
void launchSmoothFilledDepthMap(const DepthMapDeviceData& live, int radius = 5,
                                cudaStream_t stream = nullptr);

}  // namespace lfde

#endif  // CP_FILTER_KERNELS_CUH
