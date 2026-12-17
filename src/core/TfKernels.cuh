// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#ifndef TF_KERNELS_CUH
#define TF_KERNELS_CUH

#include <cuda_runtime.h>

#include "dataTypes/DeviceDepthMap.cuh"
#include "geometry/DeviceEpiPolarWeb.cuh"
#include "geometry/DeviceMicroLensGrid.cuh"

//
// Totally-focused image synthesis: CUDA port of
// setTotallyFocusedImage_withoutModel. One thread per output (central-perspective) pixel;
// it picks the depth, collects the in-focus microlenses around the upsampled location by
// walking the epipolar web, and blends their interpolated samples into an 8-bit intensity.
//

namespace lfde {

/**
 * @brief Synthesize the totally-focused grayscale image (widthOut x heightOut, uint8) from
 *        the filtered CP depth map, the raw intensity image, the microlens grid and the
 *        epipolar web. `out` must hold widthOut*heightOut bytes (zero-initialized).
 *
 * @param cp     filtered central-perspective depth map (uses invVirtualDepth_smoothed)
 * @param grid   raw-sized microlens grid (centers, lens types, validity radii, mapNextMlId)
 * @param web    epipolar web (fed doubled to match the CPU's actual run)
 * @param image  raw intensity image (float, width x height)
 * @param out    device uint8 output buffer (widthOut*heightOut)
 */
void launchSetTotallyFocusedImage(const DepthMapDeviceData& cp, const GridDeviceData& grid,
                                  const EpiPolarWebDeviceData& web, const float* image,
                                  unsigned char* out, cudaStream_t stream = nullptr);

/**
 * @brief Synthesize the totally-focused color image (widthOut x heightOut, uchar3 BGR) by
 *        applying the same epipolar lens-blending as the grayscale version to each color channel
 *        independently. `colorImage` must be a float3 BGR buffer (width x height). `out` must
 *        hold widthOut*heightOut uchar3 elements (zero-initialized).
 */
void launchSetTotallyFocusedImageColor(const DepthMapDeviceData& cp, const GridDeviceData& grid,
                                       const EpiPolarWebDeviceData& web, const float3* colorImage,
                                       uchar3* out, cudaStream_t stream = nullptr);

}  // namespace lfde

#endif  // TF_KERNELS_CUH
