// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#ifndef TF_MODEL_KERNELS_CUH
#define TF_MODEL_KERNELS_CUH

#include <cuda_runtime.h>

#include "dataTypes/DeviceDepthMap.cuh"
#include "geometry/DeviceCameraModel.cuh"
#include "geometry/DeviceEpiPolarWeb.cuh"
#include "geometry/DeviceMicroLensGrid.cuh"

//
// Totally-focused image synthesis with a camera model: CUDA port of
// setTotallyFocusedImage_withModel_3_0_bis + PlenopticModel::findVisibleMicroLenses
// (useOnlyFocused = findMultipleMl = ignoreMlBoarder = true, as that caller passes them).
//
// One thread per CP pixel. The virtual-image point (optionally moved from the projection
// plane back to its own depth) is projected through the main lens onto the sensor,
// distorted with the model's radial/tangential terms, and the lenses that see it are
// collected by walking the epipolar web around the nearest lens -- ring by ring, stopping at
// the first ring that contributes no lens, capped at MAX_NUM_MICRO_LENSES_PER_3DPOINT.
// Their samples are accumulated in the CPU's push order, so the float sums round the same.
//

namespace lfde {

/** @brief Grayscale focus image (widthOut x heightOut, uint8). `out` must be zeroed. */
void launchSetTotallyFocusedImageModel(const DepthMapDeviceData& cp, const GridDeviceData& grid,
                                       const EpiPolarWebDeviceData& web,
                                       const CameraModelDeviceData& model, const float* image,
                                       unsigned char* out, cudaStream_t stream = nullptr);

/** @brief Colour focus image (uchar3 BGR), each channel blended like the grayscale one. */
void launchSetTotallyFocusedImageColorModel(const DepthMapDeviceData& cp,
                                            const GridDeviceData& grid,
                                            const EpiPolarWebDeviceData& web,
                                            const CameraModelDeviceData& model,
                                            const float3* colorImage, uchar3* out,
                                            cudaStream_t stream = nullptr);

}  // namespace lfde

#endif  // TF_MODEL_KERNELS_CUH
