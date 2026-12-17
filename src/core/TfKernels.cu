// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "TfKernels.cuh"

#include "Settings/SettingsConstants.h"
#include "cuda/cuda_common.cuh"

namespace lfde {
namespace {

constexpr int kBlockX = 16;
constexpr int kBlockY = 16;

__device__ inline float getInterpolatedElement(const float* mat, float x, float y, int width) {
    const int ix = (int)x;
    const int iy = (int)y;
    const float dx = x - ix;
    const float dy = y - iy;
    const float dxdy = dx * dy;
    const float* bp = mat + ix + iy * width;
    return dxdy * bp[1 + width] + (dy - dxdy) * bp[width] + (dx - dxdy) * bp[1] +
           (1 - dx - dy + dxdy) * bp[0];
}

// Accumulate one candidate microlens' contribution to the focus blend. Mirrors the inner
// body of the CPU microLenses loop (margin + inner-validity sums).
__device__ inline void accumulate(float centerX, float centerY, float xUps, float yUps,
                                  float idepth, const float* image, int width, int height,
                                  float lensVR2, float innerVR2, float& intensity, float& nObs,
                                  float& intensityMargin, float& nObsMargin) {
    const float xR = (xUps - centerX) * idepth + centerX;
    const float yR = (yUps - centerY) * idepth + centerY;
    if (xR <= 0 || xR >= width - 1 || yR <= 0 || yR >= height - 1) return;

    const float dcx = xR - centerX;
    const float dcy = yR - centerY;
    const float distToCenter_2 = dcx * dcx + dcy * dcy;
    if (distToCenter_2 > lensVR2) return;

    const float i = getInterpolatedElement(image, xR, yR, width);
    intensityMargin += i;
    nObsMargin++;

    if (distToCenter_2 > innerVR2) return;
    intensity += i;
    nObs++;
}

__global__ void totallyFocusedKernel(DepthMapDeviceData cp, GridDeviceData grid,
                                     EpiPolarWebDeviceData web, const float* __restrict__ image,
                                     unsigned char* __restrict__ out) {
    const int widthOut = cp.width, heightOut = cp.height;
    const int width = grid.width, height = grid.height;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= widthOut || y >= heightOut) return;
    const int idxOut = x + widthOut * y;

    float idepth = DEFAULT_INV_VIRTUAL_DEPTH;
    if (cp.isValid[idxOut]) idepth = cp.invVirtualDepth_smoothed[idxOut];
    if (idepth > MAX_INV_VIRTUAL_DEPTH) idepth = MAX_INV_VIRTUAL_DEPTH;
    if (idepth < MIN_INV_VIRTUAL_DEPTH) idepth = MIN_INV_VIRTUAL_DEPTH;

    bool lensTypeValid[3];
    for (int i = 0; i < 3; i++)
        lensTypeValid[i] = (grid.lensTypeVDepthMax[i] >= 1.0f / idepth) &&
                           (grid.lensTypeVDepthMin[i] <= 1.0f / idepth);

    float radius = grid.lensDiameter * 0.5f / idepth;
    if (radius > grid.lensDiameter * 3.0f) radius = grid.lensDiameter * 3.0f;
    const float radius_2 = radius * radius;

    const float xUps = cp.resDiv * (x + 0.5f) - 0.5f;
    const float yUps = cp.resDiv * (y + 0.5f) - 0.5f;
    int xUps_int = (int)(xUps + 0.5f);
    if (xUps_int >= width) xUps_int = width - 1;
    int yUps_int = (int)(yUps + 0.5f);
    if (yUps_int >= height) yUps_int = height - 1;
    const int idxUps = xUps_int + width * yUps_int;

    const int nextMlId = grid.mapNextMlId[idxUps];
    if (nextMlId < 0) return;  // CPU dereferences a null pointer here ("error."); treat as skip
    const float cnx = grid.lensCenterX[nextMlId];
    const float cny = grid.lensCenterY[nextMlId];

    const float dnx = cnx - xUps, dny = cny - yUps;
    if (dnx * dnx + dny * dny > radius_2) return;  // leaves out = 0 (init), matching CPU continue

    const float innerVR2 =
        (grid.lensValidityRadius - 2.5f) * (grid.lensValidityRadius - 2.5f);
    const float lensVR2 = grid.lensValidityRadius_2;

    float intensity = 0, nObs = 0, intensityMargin = 0, nObsMargin = 0;

    // candidate 0: the nearest microlens
    if (lensTypeValid[grid.lensType[nextMlId]])
        accumulate(cnx, cny, xUps, yUps, idepth, image, width, height, lensVR2, innerVR2, intensity,
                   nObs, intensityMargin, nObsMargin);

    // candidates from the epipolar web (both directions per line), shortest baseline first
    for (int r = 0; r < web.numRings; r++) {
        const int s = web.ringOffsets[r];
        const int e = web.ringOffsets[r + 1];
        if ((float)web.baseLineDist[s] > radius) break;
        for (int li = s; li < e; li++) {
            const float bld = (float)web.baseLineDist[li];
            const float ex = (float)web.epx[li];
            const float ey = (float)web.epy[li];
            for (int dir = 0; dir < 2; dir++) {
                const float epx = dir == 0 ? ex : -ex;
                const float epy = dir == 0 ? ey : -ey;
                const float cx = cnx + bld * epx;
                const float cy = cny + bld * epy;
                const float dcx = cx - xUps, dcy = cy - yUps;
                if (dcx * dcx + dcy * dcy > radius_2) continue;

                int cxi = (int)(cx + 0.5f);
                int cyi = (int)(cy + 0.5f);
                if (cxi < 0) cxi = 0;
                if (cxi >= width) cxi = width - 1;
                if (cyi < 0) cyi = 0;
                if (cyi >= height) cyi = height - 1;
                const int idxMl = cxi + cyi * width;
                const int mlId = grid.mapMlId[idxMl];
                if (mlId < 0) continue;  // CPU mapMlPointer == NULL
                if (lensTypeValid[grid.lensType[mlId]])
                    accumulate(grid.lensCenterX[mlId], grid.lensCenterY[mlId], xUps, yUps, idepth,
                               image, width, height, lensVR2, innerVR2, intensity, nObs,
                               intensityMargin, nObsMargin);
            }
        }
    }

    if (nObs > 0)
        out[idxOut] = (unsigned char)(intensity / nObs);
    else if (nObsMargin > 0)
        out[idxOut] = (unsigned char)(intensityMargin / nObsMargin);
    else
        out[idxOut] = (unsigned char)image[idxUps];
}

__device__ inline float3 getInterpolatedElement3(const float3* mat, float x, float y, int width) {
    const int ix = (int)x;
    const int iy = (int)y;
    const float dx = x - ix;
    const float dy = y - iy;
    const float dxdy = dx * dy;
    const float3* bp = mat + ix + iy * width;
    return make_float3(
        dxdy * bp[1 + width].x + (dy - dxdy) * bp[width].x + (dx - dxdy) * bp[1].x + (1 - dx - dy + dxdy) * bp[0].x,
        dxdy * bp[1 + width].y + (dy - dxdy) * bp[width].y + (dx - dxdy) * bp[1].y + (1 - dx - dy + dxdy) * bp[0].y,
        dxdy * bp[1 + width].z + (dy - dxdy) * bp[width].z + (dx - dxdy) * bp[1].z + (1 - dx - dy + dxdy) * bp[0].z);
}

__device__ inline void accumulateColor(float centerX, float centerY, float xUps, float yUps,
                                       float idepth, const float3* image, int width, int height,
                                       float lensVR2, float innerVR2,
                                       float3& intensity, float& nObs,
                                       float3& intensityMargin, float& nObsMargin) {
    const float xR = (xUps - centerX) * idepth + centerX;
    const float yR = (yUps - centerY) * idepth + centerY;
    if (xR <= 0 || xR >= width - 1 || yR <= 0 || yR >= height - 1) return;

    const float dcx = xR - centerX;
    const float dcy = yR - centerY;
    const float distToCenter_2 = dcx * dcx + dcy * dcy;
    if (distToCenter_2 > lensVR2) return;

    const float3 c = getInterpolatedElement3(image, xR, yR, width);
    intensityMargin.x += c.x; intensityMargin.y += c.y; intensityMargin.z += c.z;
    nObsMargin++;

    if (distToCenter_2 > innerVR2) return;
    intensity.x += c.x; intensity.y += c.y; intensity.z += c.z;
    nObs++;
}

__global__ void totallyFocusedColorKernel(DepthMapDeviceData cp, GridDeviceData grid,
                                          EpiPolarWebDeviceData web,
                                          const float3* __restrict__ image,
                                          uchar3* __restrict__ out) {
    const int widthOut = cp.width, heightOut = cp.height;
    const int width = grid.width, height = grid.height;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= widthOut || y >= heightOut) return;
    const int idxOut = x + widthOut * y;

    float idepth = DEFAULT_INV_VIRTUAL_DEPTH;
    if (cp.isValid[idxOut]) idepth = cp.invVirtualDepth_smoothed[idxOut];
    if (idepth > MAX_INV_VIRTUAL_DEPTH) idepth = MAX_INV_VIRTUAL_DEPTH;
    if (idepth < MIN_INV_VIRTUAL_DEPTH) idepth = MIN_INV_VIRTUAL_DEPTH;

    bool lensTypeValid[3];
    for (int i = 0; i < 3; i++)
        lensTypeValid[i] = (grid.lensTypeVDepthMax[i] >= 1.0f / idepth) &&
                           (grid.lensTypeVDepthMin[i] <= 1.0f / idepth);

    float radius = grid.lensDiameter * 0.5f / idepth;
    if (radius > grid.lensDiameter * 3.0f) radius = grid.lensDiameter * 3.0f;
    const float radius_2 = radius * radius;

    const float xUps = cp.resDiv * (x + 0.5f) - 0.5f;
    const float yUps = cp.resDiv * (y + 0.5f) - 0.5f;
    int xUps_int = (int)(xUps + 0.5f);
    if (xUps_int >= width) xUps_int = width - 1;
    int yUps_int = (int)(yUps + 0.5f);
    if (yUps_int >= height) yUps_int = height - 1;
    const int idxUps = xUps_int + width * yUps_int;

    const int nextMlId = grid.mapNextMlId[idxUps];
    if (nextMlId < 0) return;
    const float cnx = grid.lensCenterX[nextMlId];
    const float cny = grid.lensCenterY[nextMlId];

    const float dnx = cnx - xUps, dny = cny - yUps;
    if (dnx * dnx + dny * dny > radius_2) return;

    const float innerVR2 =
        (grid.lensValidityRadius - 2.5f) * (grid.lensValidityRadius - 2.5f);
    const float lensVR2 = grid.lensValidityRadius_2;

    float3 intensity = make_float3(0, 0, 0), intensityMargin = make_float3(0, 0, 0);
    float nObs = 0, nObsMargin = 0;

    if (lensTypeValid[grid.lensType[nextMlId]])
        accumulateColor(cnx, cny, xUps, yUps, idepth, image, width, height, lensVR2, innerVR2,
                        intensity, nObs, intensityMargin, nObsMargin);

    for (int r = 0; r < web.numRings; r++) {
        const int s = web.ringOffsets[r];
        const int e = web.ringOffsets[r + 1];
        if ((float)web.baseLineDist[s] > radius) break;
        for (int li = s; li < e; li++) {
            const float bld = (float)web.baseLineDist[li];
            const float ex = (float)web.epx[li];
            const float ey = (float)web.epy[li];
            for (int dir = 0; dir < 2; dir++) {
                const float epx = dir == 0 ? ex : -ex;
                const float epy = dir == 0 ? ey : -ey;
                const float cx = cnx + bld * epx;
                const float cy = cny + bld * epy;
                const float dcx = cx - xUps, dcy = cy - yUps;
                if (dcx * dcx + dcy * dcy > radius_2) continue;

                int cxi = (int)(cx + 0.5f);
                int cyi = (int)(cy + 0.5f);
                if (cxi < 0) cxi = 0;
                if (cxi >= width) cxi = width - 1;
                if (cyi < 0) cyi = 0;
                if (cyi >= height) cyi = height - 1;
                const int idxMl = cxi + cyi * width;
                const int mlId = grid.mapMlId[idxMl];
                if (mlId < 0) continue;
                if (lensTypeValid[grid.lensType[mlId]])
                    accumulateColor(grid.lensCenterX[mlId], grid.lensCenterY[mlId], xUps, yUps,
                                    idepth, image, width, height, lensVR2, innerVR2,
                                    intensity, nObs, intensityMargin, nObsMargin);
            }
        }
    }

    float3 result;
    if (nObs > 0)
        result = make_float3(intensity.x / nObs, intensity.y / nObs, intensity.z / nObs);
    else if (nObsMargin > 0)
        result = make_float3(intensityMargin.x / nObsMargin, intensityMargin.y / nObsMargin,
                             intensityMargin.z / nObsMargin);
    else
        result = make_float3(image[idxUps].x, image[idxUps].y, image[idxUps].z);

    out[idxOut] = make_uchar3((unsigned char)result.x, (unsigned char)result.y,
                              (unsigned char)result.z);
}

}  // namespace

void launchSetTotallyFocusedImage(const DepthMapDeviceData& cp, const GridDeviceData& grid,
                                  const EpiPolarWebDeviceData& web, const float* image,
                                  unsigned char* out, cudaStream_t stream) {
    const int widthOut = cp.width, heightOut = cp.height;
    if (widthOut <= 0 || heightOut <= 0) return;
    const dim3 block(kBlockX, kBlockY);
    const dim3 gridDim((widthOut + block.x - 1) / block.x, (heightOut + block.y - 1) / block.y);
    totallyFocusedKernel<<<gridDim, block, 0, stream>>>(cp, grid, web, image, out);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaStreamSynchronize(stream));
}

void launchSetTotallyFocusedImageColor(const DepthMapDeviceData& cp, const GridDeviceData& grid,
                                       const EpiPolarWebDeviceData& web, const float3* colorImage,
                                       uchar3* out, cudaStream_t stream) {
    const int widthOut = cp.width, heightOut = cp.height;
    if (widthOut <= 0 || heightOut <= 0) return;
    const dim3 block(kBlockX, kBlockY);
    const dim3 gridDim((widthOut + block.x - 1) / block.x, (heightOut + block.y - 1) / block.y);
    totallyFocusedColorKernel<<<gridDim, block, 0, stream>>>(cp, grid, web, colorImage, out);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaStreamSynchronize(stream));
}

}  // namespace lfde
