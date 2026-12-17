// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#ifndef LF_DEPTH_ESTIMATION_KERNELS_CUH
#define LF_DEPTH_ESTIMATION_KERNELS_CUH

#include <cuda_runtime.h>

#include "dataTypes/DeviceDepthMap.cuh"

//
// Device kernels for the light-field depth-estimation pipeline, plus host-callable
// launch wrappers. This translation unit is deliberately free of OpenCV / host I/O
// so it can be linked into tests in isolation.
//
// Provides the intensity gradient and the depth-map reset.
// Subsequent phases (stereo, filtering, projection, synthesis) add their kernels here,
// mirroring the CPU reference's function decomposition.
//

namespace lfde {

/**
 * @brief Compute the intensity gradient, mirroring the CPU reference exactly.
 *
 * For each interior pixel (1 <= x <= width-2, 1 <= y <= height-2), with idx = x + y*width:
 *   gradientX[idx]     = 0.5 * (image[idx+1]     - image[idx-1])
 *   gradientY[idx]     = 0.5 * (image[idx+width] - image[idx-width])
 *   absGradient_2[idx] = gradientX^2 + gradientY^2
 *
 * Border pixels are NOT written by this launch; callers should zero the output
 * buffers beforehand so the border is deterministic (the CPU leaves its border
 * indeterminate, so verification compares the interior only).
 *
 * @param d_image        device intensity buffer (float, width*height, row-major)
 * @param d_gradientX    device output (float, width*height)
 * @param d_gradientY    device output (float, width*height)
 * @param d_absGradient2 device output (float, width*height)
 * @param width, height  image dimensions
 * @param stream         optional CUDA stream
 */
void launchComputeGradient(const float* d_image, float* d_gradientX, float* d_gradientY,
                           float* d_absGradient2, int width, int height,
                           cudaStream_t stream = nullptr);

/**
 * @brief Convert an 8-bit grayscale image to float on the device (d_out[i] = (float)d_in[i]).
 *        Replaces the single-threaded host uchar->float loop in loadImage.
 */
void launchConvertU8ToFloat(const unsigned char* d_in, float* d_out, int n,
                            cudaStream_t stream = nullptr);

/**
 * @brief Convert a packed BGR8 image (uchar3, n pixels) to float3 on the device.
 *        d_out[i] = make_float3(d_in[i].x, d_in[i].y, d_in[i].z).
 */
void launchConvertBgr8ToFloat3(const uchar3* d_in, float3* d_out, int n,
                               cudaStream_t stream = nullptr);

/**
 * @brief Invalidate every pixel of a depth map, mirroring the CPU resetDepthMaps()
 *        (sets isValid=0, blacklisted=0, validity_counter=0; other fields untouched).
 */
void launchResetDepthMap(const DepthMapDeviceData& dm, cudaStream_t stream = nullptr);

}  // namespace lfde

#endif // LF_DEPTH_ESTIMATION_KERNELS_CUH
