// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "LfDepthEstimationKernels.cuh"

#include "cuda/cuda_common.cuh"

namespace lfde {

namespace {

// 16x16 = 256 threads/block: a conventional starting point for 2D image kernels.
// Memory-bound and not yet profiled, so this is a reasonable default, not a tuned value.
constexpr int kBlockX = 16;
constexpr int kBlockY = 16;

/**
 * @brief One thread per pixel; computes the central-difference gradient on the
 *        interior. Mirrors LfDepthEstimation<T>::calculateGradient() in the CPU
 *        reference (central difference, interior only, border untouched).
 */
__global__ void computeGradientKernel(const float* __restrict__ image,
                                      float* __restrict__ gradientX,
                                      float* __restrict__ gradientY,
                                      float* __restrict__ absGradient2,
                                      int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Interior only: x in [1, width-2], y in [1, height-2].
    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        return;
    }

    const int idx = x + y * width;
    const float gx = 0.5f * (image[idx + 1] - image[idx - 1]);
    const float gy = 0.5f * (image[idx + width] - image[idx - width]);

    gradientX[idx] = gx;
    gradientY[idx] = gy;
    absGradient2[idx] = gx * gx + gy * gy;
}

}  // namespace

/**
 * @brief One thread per pixel; invalidate the hypothesis. Mirrors the CPU
 *        resetDepthMaps() (isValid=0, blacklisted=0, validity_counter=0).
 */
__global__ void resetDepthMapKernel(unsigned char* __restrict__ isValid,
                                    int* __restrict__ blacklisted,
                                    int* __restrict__ validity_counter, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    isValid[i] = 0;
    blacklisted[i] = 0;
    validity_counter[i] = 0;
}

void launchComputeGradient(const float* d_image, float* d_gradientX, float* d_gradientY,
                           float* d_absGradient2, int width, int height, cudaStream_t stream) {
    if (width <= 0 || height <= 0) {
        return;
    }
    const dim3 block(kBlockX, kBlockY);
    const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    computeGradientKernel<<<grid, block, 0, stream>>>(d_image, d_gradientX, d_gradientY,
                                                      d_absGradient2, width, height);
    gpuErrchk(cudaPeekAtLastError());
}

__global__ void convertU8ToFloatKernel(const unsigned char* __restrict__ in, float* __restrict__ out,
                                       int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (float)in[i];
}

void launchConvertU8ToFloat(const unsigned char* d_in, float* d_out, int n, cudaStream_t stream) {
    if (n <= 0) return;
    constexpr int kThreads = 256;
    convertU8ToFloatKernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(d_in, d_out, n);
    gpuErrchk(cudaPeekAtLastError());
}

__global__ void convertBgr8ToFloat3Kernel(const uchar3* __restrict__ in, float3* __restrict__ out,
                                          int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = make_float3((float)in[i].x, (float)in[i].y, (float)in[i].z);
}

void launchConvertBgr8ToFloat3(const uchar3* d_in, float3* d_out, int n, cudaStream_t stream) {
    if (n <= 0) return;
    constexpr int kThreads = 256;
    convertBgr8ToFloat3Kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(d_in, d_out, n);
    gpuErrchk(cudaPeekAtLastError());
}

void launchResetDepthMap(const DepthMapDeviceData& dm, cudaStream_t stream) {
    const int n = dm.width * dm.height;
    if (n <= 0) return;
    constexpr int kThreads = 256;
    const int blocks = (n + kThreads - 1) / kThreads;
    resetDepthMapKernel<<<blocks, kThreads, 0, stream>>>(dm.isValid, dm.blacklisted,
                                                         dm.validity_counter, n);
    gpuErrchk(cudaPeekAtLastError());
}

}  // namespace lfde
