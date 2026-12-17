// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "CpFilterKernels.cuh"

#include "Settings/SettingsConstants.h"
#include "cuda/CudaBuffer.cuh"
#include "cuda/cuda_common.cuh"
#include "core/RawFilterKernels.cuh"  // launchBuildValidityIntegralRaw (works on any map)

namespace lfde {
namespace {

constexpr int kBlockX = 16;
constexpr int kBlockY = 16;

dim3 grid2d(int w, int h) { return dim3((w + kBlockX - 1) / kBlockX, (h + kBlockY - 1) / kBlockY); }

// --- removeOutliersDepthMapCp --------------------------------------------------------

// Pass A (in-place): invalidate pixels whose variance is large relative to depth^4.
__global__ void cpVarianceOutlierKernel(unsigned char* __restrict__ isValid,
                                        const float* __restrict__ ivd,
                                        const float* __restrict__ var, int n,
                                        float varianceRemovalFac) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (!isValid[i]) return;
    const float d = ivd[i];
    if (var[i] > varianceRemovalFac * d * d * d * d) isValid[i] = 0;
}

// Pass B (read snapshot, write live.isValid): dynamic-radius neighborhood outlier test.
__global__ void cpNeighborhoodOutlierKernel(const unsigned char* __restrict__ snapValid,
                                           const float* __restrict__ snapIvd,
                                           const float* __restrict__ snapVar,
                                           unsigned char* __restrict__ outValid, int width,
                                           int height, float resDiv, float removalFac) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const int idx = x + width * y;
    if (!snapValid[idx]) return;

    const int outlierRad = (int)(1.0f / snapIvd[idx] / resDiv) + 1;
    int validCount = 0, totalCount = 0;
    float sumIvar = -1.0f / snapVar[idx];
    float sumD = snapIvd[idx] * sumIvar;

    for (int dx = -outlierRad; dx <= outlierRad; dx++) {
        if (x + dx < 0) continue;
        if (x + dx >= width) break;
        for (int dy = -outlierRad; dy <= outlierRad; dy++) {
            if (y + dy < 0) continue;
            if (y + dy >= height) break;  // CPU bug uses width here; we use height (safe)
            const int sIdx = idx + dx + dy * width;
            if (snapValid[sIdx]) {
                const float ivar = 1.0f / snapVar[sIdx];
                sumD += snapIvd[sIdx] * ivar;
                sumIvar += ivar;
                validCount++;
            }
            totalCount++;
        }
    }

    const float dMean = sumD / sumIvar;
    const float varMean = (float)(validCount - 1) / sumIvar;
    if (validCount <= totalCount * 0.1f) {
        outValid[idx] = 0;
    } else {
        const float diff = dMean - snapIvd[idx];
        if (diff * diff > removalFac * varMean) outValid[idx] = 0;
    }
}

// --- fillHolesDepthMapCp -------------------------------------------------------------

__global__ void fillHolesCpKernel(const unsigned char* __restrict__ snapValid,
                                  const int* __restrict__ snapBlacklisted,
                                  const float* __restrict__ snapIvd,
                                  const float* __restrict__ snapVar,
                                  const int* __restrict__ integral,
                                  unsigned char* __restrict__ outValid,
                                  int* __restrict__ outBlacklisted,
                                  int* __restrict__ outValidityCounter,
                                  int* __restrict__ outObservationCounter,
                                  float* __restrict__ outIvd, float* __restrict__ outVar,
                                  float* __restrict__ outIvdSm, float* __restrict__ outVarSm,
                                  float* __restrict__ outLongestBL, int width, int height) {
    const int R = HOLE_FILL_RADIUS_CP;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < R + 1 || x >= width - R || y < R + 1 || y >= height - R) return;
    const int idx = x + y * width;
    if (snapValid[idx]) return;

    const int* io = integral + idx;
    const int val = io[R + R * width] - io[R - (R + 1) * width] - io[-(R + 1) + R * width] +
                    io[-(R + 1) - (R + 1) * width];

    if ((snapBlacklisted[idx] >= MIN_BLACKLIST && val > VAL_SUM_MIN_FOR_CREATE * R) ||
        val > VAL_SUM_MIN_FOR_UNBLACKLIST * R) {
        float sumIdepthObs = 0, sumIVarObs = 0;
        for (int dy = -R; dy <= R; dy++) {
            for (int dx = -R; dx <= R; dx++) {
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
        outIvdSm[idx] = -1;
        outVarSm[idx] = -1;
        outLongestBL[idx] = -1;
    }
}

// --- regularizeDepthMapCp ------------------------------------------------------------

__global__ void regularizeCpKernel(const unsigned char* __restrict__ snapValid,
                                   const float* __restrict__ snapIvd,
                                   const float* __restrict__ snapVar,
                                   const int* __restrict__ snapValidity,
                                   unsigned char* __restrict__ outValid,
                                   int* __restrict__ outBlacklisted,
                                   float* __restrict__ outIvdSm, float* __restrict__ outVarSm,
                                   int width, int height, float resDiv) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const int idx = x + width * y;
    if (!snapValid[idx]) return;

    const float centerIvd = snapIvd[idx];
    const int regularize_radius = (int)(1.0f / centerIvd * 2.0f / resDiv) + 1;
    const float sigma_2 = 1.0f / (9.0f * centerIvd * centerIvd);

    int numSameDepth = 0, numDiffDepth = 0;
    float sumSame = 0, val_sumSame = 0, sumIvarSame = 0, wSame = 0;
    float sumDiff = 0, val_sumDiff = 0, sumIvarDiff = 0, wDiff = 0;

    for (int dx = -regularize_radius; dx <= regularize_radius; dx++) {
        if (x + dx < 0) continue;
        if (x + dx >= width) break;
        for (int dy = -regularize_radius; dy <= regularize_radius; dy++) {
            if (y + dy < 0) continue;
            if (y + dy >= height) break;
            const int sIdx = idx + dx + dy * width;
            if (!snapValid[sIdx]) continue;

            const float w = expf(-(dx * dx + dy * dy) / (2.0f * sigma_2));
            const float diff = snapIvd[sIdx] - centerIvd;
            if (diff * diff > snapVar[sIdx] + snapVar[idx]) {
                val_sumDiff += snapValidity[sIdx];
                const float ivar = w / snapVar[sIdx];
                sumDiff += snapIvd[sIdx] * ivar;
                sumIvarDiff += ivar;
                wDiff += w;
                numDiffDepth++;
            } else {
                val_sumSame += snapValidity[sIdx];
                const float ivar = w / snapVar[sIdx];
                sumSame += snapIvd[sIdx] * ivar;
                sumIvarSame += ivar;
                wSame += w;
                numSameDepth++;
            }
        }
    }

    float val_sum, sum, sumIvar, w;
    if (numSameDepth >= numDiffDepth) {
        val_sum = val_sumSame;
        sum = sumSame;
        sumIvar = sumIvarSame;
        w = wSame;
    } else {
        val_sum = val_sumDiff;
        sum = sumDiff;
        sumIvar = sumIvarDiff;
        w = wDiff;
    }

    if (val_sum < VAL_SUM_MIN_FOR_KEEP) {
        outValid[idx] = 0;
        outBlacklisted[idx]--;
        return;
    }

    sum = sum / sumIvar;
    sum = UNZERO(sum);
    outIvdSm[idx] = sum;
    outVarSm[idx] = w / sumIvar;
}

// --- fillDepthMapCp ------------------------------------------------------------------

// fillDepthMapCp scans a (2*rad+1)^2 window around each hole pixel. The radius is tunable (the CPU's
// no-model value is 35; a smaller radius is much cheaper — cost is ~O(rad^2) — at the price of leaving
// larger holes unfilled, which the focus synthesis then renders at the default depth). The per-hole
// scan is dominated by the snapValid byte-reads, so we tile snapValid into *dynamic* shared memory:
// each 16x16 block cooperatively loads its (16+2*rad)x(16+2*rad) uint8 halo once, then every thread's
// validity checks hit shared instead of L2. ivd/var are read from global only for the (sparser) valid
// neighbours.
//
// Equivalence to the CPU loop (at matching radius): the CPU `break`s at the +x/+y image edge; here the
// halo encodes out-of-bounds as invalid (0), so those neighbours are skipped via the `if(!valid)
// continue` path — identical accumulation. Loop order (dx outer, dy inner) is preserved for float-sum
// fidelity. Shared-memory size is tile*tile bytes (rad 35 -> 86*86 = 7.4 KB; well under 48 KB).

__global__ void fillDepthMapCpKernel(const unsigned char* __restrict__ snapValid,
                                     const float* __restrict__ snapIvdSm,
                                     const float* __restrict__ snapVarSm,
                                     unsigned char* __restrict__ outValid,
                                     float* __restrict__ outIvdSm, float* __restrict__ outVarSm,
                                     int width, int height, int rad) {
    extern __shared__ unsigned char sValid[];  // (blockDim.x + 2*rad)^2 bytes (square block)
    const int tile = blockDim.x + 2 * rad;

    const int blockX0 = blockIdx.x * blockDim.x;
    const int blockY0 = blockIdx.y * blockDim.y;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nThreads = blockDim.x * blockDim.y;
    for (int t = tid; t < tile * tile; t += nThreads) {
        const int ti = t % tile;
        const int tj = t / tile;
        const int gx = blockX0 - rad + ti;
        const int gy = blockY0 - rad + tj;
        unsigned char v = 0;
        if (gx >= 0 && gx < width && gy >= 0 && gy < height) v = snapValid[gx + gy * width];
        sValid[t] = v;
    }
    __syncthreads();

    const int x = blockX0 + threadIdx.x;
    const int y = blockY0 + threadIdx.y;
    if (x >= width || y >= height) return;
    const int idx = x + y * width;
    const int ctx = threadIdx.x + rad;  // this pixel's location within the tile
    const int cty = threadIdx.y + rad;
    if (sValid[cty * tile + ctx]) return;  // not a hole

    float sumIdepthObs = 0, sumIVarObs = 0;
    for (int dx = -rad; dx <= rad; dx++) {
        for (int dy = -rad; dy <= rad; dy++) {
            if (!sValid[(cty + dy) * tile + (ctx + dx)]) continue;  // OOB encoded as 0
            const float w = 1.0f / (dx * dx + dy * dy);  // dx,dy never both 0 (center is a hole)
            const int sIdx = idx + dx + dy * width;
            const float wInvVar = w / snapVarSm[sIdx];  // one reciprocal instead of two divides
            sumIdepthObs += snapIvdSm[sIdx] * wInvVar;
            sumIVarObs += wInvVar;
        }
    }
    if (sumIVarObs > 0) {
        outValid[idx] = 1;
        outVarSm[idx] = -1;
        outIvdSm[idx] = sumIdepthObs / sumIVarObs;
    }
}

// Same scan without the shared-memory tile: snapValid is read from global (L2) with an explicit
// bounds check. Used when the halo of a large radius (the camera-model radius 150 -> 316^2 B) does
// not fit the device's shared memory. Identical accumulation order and result.
__global__ void fillDepthMapCpGlobalKernel(const unsigned char* __restrict__ snapValid,
                                           const float* __restrict__ snapIvdSm,
                                           const float* __restrict__ snapVarSm,
                                           unsigned char* __restrict__ outValid,
                                           float* __restrict__ outIvdSm,
                                           float* __restrict__ outVarSm, int width, int height,
                                           int rad) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const int idx = x + y * width;
    if (snapValid[idx]) return;  // not a hole

    float sumIdepthObs = 0, sumIVarObs = 0;
    for (int dx = -rad; dx <= rad; dx++) {
        if (x + dx < 0 || x + dx >= width) continue;
        for (int dy = -rad; dy <= rad; dy++) {
            if (y + dy < 0 || y + dy >= height) continue;
            const int sIdx = idx + dx + dy * width;
            if (!snapValid[sIdx]) continue;
            const float w = 1.0f / (dx * dx + dy * dy);
            const float wInvVar = w / snapVarSm[sIdx];
            sumIdepthObs += snapIvdSm[sIdx] * wInvVar;
            sumIVarObs += wInvVar;
        }
    }
    if (sumIVarObs > 0) {
        outValid[idx] = 1;
        outVarSm[idx] = -1;
        outIvdSm[idx] = sumIdepthObs / sumIVarObs;
    }
}

// --- smoothFilledDepthMap (median then mean, (2r+1)x(2r+1) on *_smoothed) ------------

constexpr int kMaxSmoothRad = 10;  // largest supported radius (bounds the median sort buffer)

// NOTE: smoothFilledDepthMap is dominated by the per-pixel insertion sort of the median pass
// (the gather is cheap), so shared-memory tiling of the window does NOT help — it was
// measured ~18% SLOWER (extra __syncthreads + lower occupancy, with the sort unchanged), so the
// straightforward gather kernels below are kept. A real speedup would need a different median
// (e.g. rank-select over the window without the per-thread local array); deferred since this stage
// is off by default (see store/smooth flag in the driver) and uncovered by the test fixtures.
// The radius is a template parameter so the per-thread sort buffer stays exactly sized (the
// default 5 keeps the reference 11x11 footprint); launchSmoothFilledDepthMap dispatches.
template <int R>
__global__ void medianSmoothKernel(const unsigned char* __restrict__ snapValid,
                                   const float* __restrict__ snapIvdSm,
                                   const unsigned char* __restrict__ liveValid,
                                   float* __restrict__ outIvdSm, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const int idx = x + y * width;
    if (!liveValid[idx]) return;

    float v[(2 * R + 1) * (2 * R + 1)] = {0};
    int numValues = 0;
    for (int dx = -R; dx <= R; dx++) {
        if (x + dx < 0) continue;
        if (x + dx >= width) break;
        for (int dy = -R; dy <= R; dy++) {
            if (y + dy < 0) continue;
            if (y + dy >= height) break;
            const int sIdx = idx + dx + dy * width;
            if (!snapValid[sIdx]) continue;
            v[numValues++] = snapIvdSm[sIdx];
        }
    }
    if (numValues > 1) {
        // insertion sort (<=121 elements)
        for (int i = 1; i < numValues; i++) {
            float key = v[i];
            int j = i - 1;
            while (j >= 0 && v[j] > key) { v[j + 1] = v[j]; j--; }
            v[j + 1] = key;
        }
        // index quirk reproduced verbatim from the CPU reference
        if (numValues % 2 == 1)
            outIvdSm[idx] = v[numValues / 2 + 1];
        else
            outIvdSm[idx] = 0.5f * (v[numValues / 2] + v[numValues / 2 + 1]);
    }
}

__global__ void meanSmoothKernel(const unsigned char* __restrict__ snapValid,
                                 const float* __restrict__ snapIvdSm,
                                 const unsigned char* __restrict__ liveValid,
                                 float* __restrict__ outIvdSm, int width, int height, int rad) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const int idx = x + y * width;
    if (!liveValid[idx]) return;

    int numValues = 0;
    float sumValues = 0;
    for (int dx = -rad; dx <= rad; dx++) {
        if (x + dx < 0) continue;
        if (x + dx >= width) break;
        for (int dy = -rad; dy <= rad; dy++) {
            if (y + dy < 0) continue;
            if (y + dy >= height) break;
            const int sIdx = idx + dx + dy * width;
            if (!snapValid[sIdx]) continue;
            numValues++;
            sumValues += snapIvdSm[sIdx];
        }
    }
    if (numValues > 1) outIvdSm[idx] = sumValues / numValues;
}

// Dispatch the templated median kernel for a runtime radius (1..kMaxSmoothRad).
void runMedianSmooth(int radius, dim3 gridDim, dim3 block, cudaStream_t stream,
                     const unsigned char* snapValid, const float* snapIvdSm,
                     const unsigned char* liveValid, float* outIvdSm, int width, int height) {
    switch (radius) {
        case 1: medianSmoothKernel<1><<<gridDim, block, 0, stream>>>(snapValid, snapIvdSm, liveValid, outIvdSm, width, height); break;
        case 2: medianSmoothKernel<2><<<gridDim, block, 0, stream>>>(snapValid, snapIvdSm, liveValid, outIvdSm, width, height); break;
        case 3: medianSmoothKernel<3><<<gridDim, block, 0, stream>>>(snapValid, snapIvdSm, liveValid, outIvdSm, width, height); break;
        case 4: medianSmoothKernel<4><<<gridDim, block, 0, stream>>>(snapValid, snapIvdSm, liveValid, outIvdSm, width, height); break;
        case 5: medianSmoothKernel<5><<<gridDim, block, 0, stream>>>(snapValid, snapIvdSm, liveValid, outIvdSm, width, height); break;
        case 6: medianSmoothKernel<6><<<gridDim, block, 0, stream>>>(snapValid, snapIvdSm, liveValid, outIvdSm, width, height); break;
        case 7: medianSmoothKernel<7><<<gridDim, block, 0, stream>>>(snapValid, snapIvdSm, liveValid, outIvdSm, width, height); break;
        case 8: medianSmoothKernel<8><<<gridDim, block, 0, stream>>>(snapValid, snapIvdSm, liveValid, outIvdSm, width, height); break;
        case 9: medianSmoothKernel<9><<<gridDim, block, 0, stream>>>(snapValid, snapIvdSm, liveValid, outIvdSm, width, height); break;
        case 10: medianSmoothKernel<10><<<gridDim, block, 0, stream>>>(snapValid, snapIvdSm, liveValid, outIvdSm, width, height); break;
    }
}

// snapshot helpers
template <typename T>
CudaBuffer<T> snapshot(const T* src, std::size_t n) {
    CudaBuffer<T> b(n);
    gpuErrchk(cudaMemcpy(b.data(), src, n * sizeof(T), cudaMemcpyDeviceToDevice));
    return b;
}

}  // namespace

void launchRemoveOutliersCp(const DepthMapDeviceData& live, float varianceRemovalFac,
                            float removalFac, cudaStream_t stream) {
    const int w = live.width, h = live.height;
    const std::size_t n = static_cast<std::size_t>(w) * h;
    if (n == 0) return;

    cpVarianceOutlierKernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        live.isValid, live.invVirtualDepth, live.invVirtualDepthVar, (int)n, varianceRemovalFac);
    gpuErrchk(cudaPeekAtLastError());

    auto sV = snapshot(live.isValid, n);
    auto sIvd = snapshot(live.invVirtualDepth, n);
    auto sVar = snapshot(live.invVirtualDepthVar, n);
    cpNeighborhoodOutlierKernel<<<grid2d(w, h), dim3(kBlockX, kBlockY), 0, stream>>>(
        sV.data(), sIvd.data(), sVar.data(), live.isValid, w, h, live.resDiv, removalFac);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaStreamSynchronize(stream));
}

void launchFillHolesCp(const DepthMapDeviceData& live, cudaStream_t stream) {
    const int w = live.width, h = live.height;
    const std::size_t n = static_cast<std::size_t>(w) * h;
    if (n == 0) return;

    CudaBuffer<int> integral(n);
    launchBuildValidityIntegralRaw(live, integral.data(), stream);

    auto sV = snapshot(live.isValid, n);
    auto sBl = snapshot(live.blacklisted, n);
    auto sIvd = snapshot(live.invVirtualDepth, n);
    auto sVar = snapshot(live.invVirtualDepthVar, n);
    fillHolesCpKernel<<<grid2d(w, h), dim3(kBlockX, kBlockY), 0, stream>>>(
        sV.data(), sBl.data(), sIvd.data(), sVar.data(), integral.data(), live.isValid,
        live.blacklisted, live.validity_counter, live.observation_counter, live.invVirtualDepth,
        live.invVirtualDepthVar, live.invVirtualDepth_smoothed, live.invVirtualDepthVar_smoothed,
        live.longestBaseLine, w, h);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaStreamSynchronize(stream));
}

void launchRegularizeCp(const DepthMapDeviceData& live, cudaStream_t stream) {
    const int w = live.width, h = live.height;
    const std::size_t n = static_cast<std::size_t>(w) * h;
    if (n == 0) return;

    auto sV = snapshot(live.isValid, n);
    auto sIvd = snapshot(live.invVirtualDepth, n);
    auto sVar = snapshot(live.invVirtualDepthVar, n);
    auto sVal = snapshot(live.validity_counter, n);
    regularizeCpKernel<<<grid2d(w, h), dim3(kBlockX, kBlockY), 0, stream>>>(
        sV.data(), sIvd.data(), sVar.data(), sVal.data(), live.isValid, live.blacklisted,
        live.invVirtualDepth_smoothed, live.invVirtualDepthVar_smoothed, w, h, live.resDiv);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaStreamSynchronize(stream));
}

void launchSmoothFilledDepthMap(const DepthMapDeviceData& live, int radius, cudaStream_t stream) {
    const int w = live.width, h = live.height;
    const std::size_t n = static_cast<std::size_t>(w) * h;
    if (n == 0) return;
    if (radius < 1 || radius > kMaxSmoothRad) {
        const int clamped = radius < 1 ? 1 : kMaxSmoothRad;
        fprintf(stderr, "launchSmoothFilledDepthMap: radius %d out of range [1, %d]; using %d.\n",
                radius, kMaxSmoothRad, clamped);
        radius = clamped;
    }

    auto sV1 = snapshot(live.isValid, n);
    auto sSm1 = snapshot(live.invVirtualDepth_smoothed, n);
    runMedianSmooth(radius, grid2d(w, h), dim3(kBlockX, kBlockY), stream, sV1.data(), sSm1.data(),
                    live.isValid, live.invVirtualDepth_smoothed, w, h);
    gpuErrchk(cudaPeekAtLastError());

    auto sV2 = snapshot(live.isValid, n);
    auto sSm2 = snapshot(live.invVirtualDepth_smoothed, n);
    meanSmoothKernel<<<grid2d(w, h), dim3(kBlockX, kBlockY), 0, stream>>>(
        sV2.data(), sSm2.data(), live.isValid, live.invVirtualDepth_smoothed, w, h, radius);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaStreamSynchronize(stream));
}

void launchFillDepthMapCp(const DepthMapDeviceData& live, int radius, cudaStream_t stream) {
    const int w = live.width, h = live.height;
    const std::size_t n = static_cast<std::size_t>(w) * h;
    if (n == 0 || radius < 1) return;

    // Tile snapValid into dynamic shared memory; the halo is (16 + 2*radius)^2 bytes (square blocks).
    // radius 35 -> 86*86 = 7.4 KB. Above the 48 KB default the kernel opts in to the device's
    // larger per-block limit (radius 150, the camera-model value: 316^2 = 97.5 KB, fits the 99 KB
    // of sm_86); when even that is too small the global-memory variant runs. The radius is never
    // reduced: an earlier clamp to 102 silently left the camera-model holes unfilled.
    auto sV = snapshot(live.isValid, n);
    auto sIvdSm = snapshot(live.invVirtualDepth_smoothed, n);
    auto sVarSm = snapshot(live.invVirtualDepthVar_smoothed, n);
    const std::size_t sh = static_cast<std::size_t>(kBlockX + 2 * radius) * (kBlockY + 2 * radius);
    bool useShared = sh <= 48u * 1024u;
    if (!useShared) {
        int dev = 0, optin = 0;
        gpuErrchk(cudaGetDevice(&dev));
        gpuErrchk(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        if (sh <= static_cast<std::size_t>(optin)) {
            gpuErrchk(cudaFuncSetAttribute(fillDepthMapCpKernel,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(sh)));
            useShared = true;
        }
    }
    if (useShared)
        fillDepthMapCpKernel<<<grid2d(w, h), dim3(kBlockX, kBlockY), sh, stream>>>(
            sV.data(), sIvdSm.data(), sVarSm.data(), live.isValid, live.invVirtualDepth_smoothed,
            live.invVirtualDepthVar_smoothed, w, h, radius);
    else
        fillDepthMapCpGlobalKernel<<<grid2d(w, h), dim3(kBlockX, kBlockY), 0, stream>>>(
            sV.data(), sIvdSm.data(), sVarSm.data(), live.isValid, live.invVirtualDepth_smoothed,
            live.invVirtualDepthVar_smoothed, w, h, radius);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaStreamSynchronize(stream));
}

}  // namespace lfde
