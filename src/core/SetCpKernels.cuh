// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#ifndef SET_CP_KERNELS_CUH
#define SET_CP_KERNELS_CUH

#include <cuda_runtime.h>

#include "dataTypes/DeviceDepthMap.cuh"
#include "geometry/DeviceCameraModel.cuh"
#include "geometry/DeviceMicroLensGrid.cuh"

//
// Central-perspective projection: CUDA port of setDepthMapCp_withoutModel and,
// with a camera model, setDepthMapCp_withModel_3_0 (undistorting projection through the
// per-lens image/lens centers, optionally onto the plane position_projection_plane*B).
// Each valid raw pixel projects (depth-dependent) to a 2x-downsampled CP location and is
// Kalman-merged with whatever already landed there.
//
// The CPU merges sequentially in raw-index order, but the merge is exactly
// inverse-variance fusion, which is associative/commutative -> order-independent for the
// fused mean and variance (validity/observation counters are plain sums). So we implement
// it as a lock-free atomic SCATTER: accumulate sum(1/var) and sum(idepth/var) per CP pixel,
// then finalize. longestBaseLine is order-dependent (the CPU keeps the first/lowest-raw-idx
// contributor), reproduced with an atomicMin on raw index + a winner pass.
//

namespace lfde {

/**
 * @brief Project + merge the raw depth map (src, width x height) into the central-
 *        perspective depth map (dst, widthOut x heightOut, must be reset/blank). `grid`
 *        is the raw-sized microlens grid (centers via mapMlId).
 */
void launchSetDepthMapCp(const DepthMapDeviceData& src, const DepthMapDeviceData& dst,
                         const GridDeviceData& grid, cudaStream_t stream = nullptr);

/**
 * @brief As above, with a camera model (model.enabled selects the model-3.0 projection; the
 *        grid must then carry the undistorted lens centers).
 *
 * The CPU also invalidates raw pixels whose depth is outside [0, 0.5] or that project out
 * of the CP image. Nothing downstream reads the raw map after this stage, so the raw map is
 * left untouched here; those pixels simply do not contribute, as on the CPU.
 */
void launchSetDepthMapCp(const DepthMapDeviceData& src, const DepthMapDeviceData& dst,
                         const GridDeviceData& grid, const CameraModelDeviceData& model,
                         cudaStream_t stream = nullptr);

}  // namespace lfde

#endif  // SET_CP_KERNELS_CUH
