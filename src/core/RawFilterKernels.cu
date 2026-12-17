// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "RawFilterKernels.cuh"

#include "Settings/SettingsConstants.h"
#include "cuda/cuda_common.cuh"

namespace lfde {
namespace {

constexpr int kBlockX = 16;
constexpr int kBlockY = 16;

// --- removeOutliersDepthMapRaw -------------------------------------------------------

__global__ void removeOutliersRawKernel(const unsigned char* __restrict__ snapValid,
                                        const float* __restrict__ ivd,
                                        const float* __restrict__ var,
                                        unsigned char* __restrict__ outValid, int width,
                                        int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const int idx = x + width * y;
    if (!snapValid[idx]) return;  // CPU leaves invalid pixels untouched

    const int outlierRad = OUTLIER_RADIUS_RAW;
    int validCount = 0;
    // The center pixel is pre-subtracted here and re-added inside the loop, so it nets
    // to zero in the sums while still counting toward validCount (matches the CPU).
    float sumIvar = -1.0f / var[idx];
    float sumD = ivd[idx] * sumIvar;

    for (int dx = -outlierRad; dx <= outlierRad; dx++) {
        if (x + dx < 0) continue;
        if (x + dx >= width) break;
        for (int dy = -outlierRad; dy <= outlierRad; dy++) {
            if (y + dy < 0) continue;
            if (y + dy >= height) break;
            const int sIdx = idx + dx + dy * width;
            if (snapValid[sIdx]) {
                const float ivar = 1.0f / var[sIdx];
                sumD += ivd[sIdx] * ivar;
                sumIvar += ivar;
                validCount++;
            }
        }
    }

    const float dMean = sumD / sumIvar;
    const float varMean = (float)(validCount - 1) / sumIvar;

    if (validCount <= 1) {
        outValid[idx] = 0;
    } else {
        const float diff = dMean - ivd[idx];
        if (diff * diff > OUTLIER_REMOVAL_FAC * varMean) outValid[idx] = 0;
    }
}

// --- buildRegIntegralBufferRaw -------------------------------------------------------

// One thread per row: inclusive prefix sum of (isValid ? validity_counter : 0) along x.
__global__ void integralRowScanKernel(const unsigned char* __restrict__ isValid,
                                      const int* __restrict__ validityCounter,
                                      int* __restrict__ integral, int width, int height) {
    const int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= height) return;
    int sum = 0;
    const int base = y * width;
    for (int x = 0; x < width; x++) {
        const int i = base + x;
        if (isValid[i]) sum += validityCounter[i];
        integral[i] = sum;
    }
}

// One thread per column: accumulate down the rows (integral[i] += integral[i-width]).
__global__ void integralColScanKernel(int* __restrict__ integral, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;
    for (int y = 1; y < height; y++) {
        const int i = x + y * width;
        integral[i] += integral[i - width];
    }
}

// --- fillHolesDepthMapRaw ------------------------------------------------------------

__global__ void fillHolesRawKernel(const unsigned char* __restrict__ snapValid,
                                   const int* __restrict__ snapBlacklisted,
                                   const float* __restrict__ snapIvd,
                                   const float* __restrict__ snapVar,
                                   const int* __restrict__ integral,
                                   const unsigned char* __restrict__ validPixel,
                                   const float* __restrict__ absGrad2,
                                   unsigned char* __restrict__ outValid,
                                   int* __restrict__ outBlacklisted,
                                   int* __restrict__ outValidityCounter,
                                   int* __restrict__ outObservationCounter,
                                   float* __restrict__ outIvd, float* __restrict__ outVar,
                                   float* __restrict__ outIvdSmoothed,
                                   float* __restrict__ outVarSmoothed,
                                   float* __restrict__ outLongestBaseLine, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 3 || x >= width - 3 || y < 3 || y >= height - 3) return;
    const int idx = x + y * width;

    if (!validPixel[idx]) return;
    if (snapValid[idx]) return;
    if (absGrad2[idx] < MIN_ABS_GRAD_2_DECREASE) return;

    const int* io = integral + idx;
    const int val = io[2 + 2 * width] - io[2 - 3 * width] - io[-3 + 2 * width] + io[-3 - 3 * width];

    if ((snapBlacklisted[idx] >= MIN_BLACKLIST && val > VAL_SUM_MIN_FOR_CREATE) ||
        val > VAL_SUM_MIN_FOR_UNBLACKLIST) {
        float sumIdepthObs = 0, sumIVarObs = 0;
        for (int dy = -2; dy <= 2; dy++) {
            for (int dx = -2; dx <= 2; dx++) {
                const int sIdx = idx + dx + dy * width;
                if (!snapValid[sIdx]) continue;
                sumIdepthObs += snapIvd[sIdx] / snapVar[sIdx];
                sumIVarObs += 1.0f / snapVar[sIdx];
            }
        }
        float idepthObs = sumIdepthObs / sumIVarObs;
        idepthObs = UNZERO(idepthObs);

        outValid[idx] = 1;
        outBlacklisted[idx] = 0;
        outValidityCounter[idx] = 0;
        outObservationCounter[idx] = 0;
        outIvd[idx] = idepthObs;
        outVar[idx] = VAR_RANDOM_INIT_INITIAL;
        outIvdSmoothed[idx] = -1;
        outVarSmoothed[idx] = -1;
        outLongestBaseLine[idx] = -1;
    }
}

// --- setDepthMapSmoothedRaw ----------------------------------------------------------

__global__ void setSmoothedRawKernel(const unsigned char* __restrict__ isValid,
                                     const float* __restrict__ ivd, const float* __restrict__ var,
                                     float* __restrict__ ivdSmoothed,
                                     float* __restrict__ varSmoothed, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (isValid[i]) {
        ivdSmoothed[i] = ivd[i];
        varSmoothed[i] = var[i];
    }
}

dim3 grid2d(int width, int height) {
    return dim3((width + kBlockX - 1) / kBlockX, (height + kBlockY - 1) / kBlockY);
}

}  // namespace

void launchRemoveOutliersRaw(const DepthMapDeviceData& snapshot, const DepthMapDeviceData& live,
                             cudaStream_t stream) {
    const int w = live.width, h = live.height;
    if (w <= 0 || h <= 0) return;
    removeOutliersRawKernel<<<grid2d(w, h), dim3(kBlockX, kBlockY), 0, stream>>>(
        snapshot.isValid, snapshot.invVirtualDepth, snapshot.invVirtualDepthVar, live.isValid, w, h);
    gpuErrchk(cudaPeekAtLastError());
}

void launchBuildValidityIntegralRaw(const DepthMapDeviceData& dm, int* integral,
                                    cudaStream_t stream) {
    const int w = dm.width, h = dm.height;
    if (w <= 0 || h <= 0) return;
    constexpr int kT = 128;
    integralRowScanKernel<<<(h + kT - 1) / kT, kT, 0, stream>>>(dm.isValid, dm.validity_counter,
                                                                integral, w, h);
    gpuErrchk(cudaPeekAtLastError());
    integralColScanKernel<<<(w + kT - 1) / kT, kT, 0, stream>>>(integral, w, h);
    gpuErrchk(cudaPeekAtLastError());
}

void launchFillHolesRaw(const DepthMapDeviceData& snapshot, const DepthMapDeviceData& live,
                        const int* integral, const unsigned char* validPixel,
                        const float* absGradient2, cudaStream_t stream) {
    const int w = live.width, h = live.height;
    if (w <= 0 || h <= 0) return;
    fillHolesRawKernel<<<grid2d(w, h), dim3(kBlockX, kBlockY), 0, stream>>>(
        snapshot.isValid, snapshot.blacklisted, snapshot.invVirtualDepth, snapshot.invVirtualDepthVar,
        integral, validPixel, absGradient2, live.isValid, live.blacklisted, live.validity_counter,
        live.observation_counter, live.invVirtualDepth, live.invVirtualDepthVar,
        live.invVirtualDepth_smoothed, live.invVirtualDepthVar_smoothed, live.longestBaseLine, w, h);
    gpuErrchk(cudaPeekAtLastError());
}

void launchSetSmoothedRaw(const DepthMapDeviceData& dm, cudaStream_t stream) {
    const int n = dm.width * dm.height;
    if (n <= 0) return;
    constexpr int kT = 256;
    setSmoothedRawKernel<<<(n + kT - 1) / kT, kT, 0, stream>>>(
        dm.isValid, dm.invVirtualDepth, dm.invVirtualDepthVar, dm.invVirtualDepth_smoothed,
        dm.invVirtualDepthVar_smoothed, n);
    gpuErrchk(cudaPeekAtLastError());
}

}  // namespace lfde
