// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "TfModelKernels.cuh"

#include "Settings/SettingsConstants.h"
#include "cuda/cuda_common.cuh"

namespace lfde {
namespace {

constexpr int kBlockX = 16;
constexpr int kBlockY = 16;

// ---- pixel-type traits: the grayscale and colour kernels share one body ----
struct Gray {
    using In = float;
    using Out = unsigned char;
    using Acc = float;
    __device__ static Acc zero() { return 0.0f; }
    __device__ static Acc sample(const In* m, float x, float y, int w) {
        const int ix = (int)x, iy = (int)y;
        const float dx = x - ix, dy = y - iy, dxdy = dx * dy;
        const In* bp = m + ix + iy * w;
        return dxdy * bp[1 + w] + (dy - dxdy) * bp[w] + (dx - dxdy) * bp[1] +
               (1 - dx - dy + dxdy) * bp[0];
    }
    __device__ static void add(Acc& a, const Acc& b) { a += b; }
    __device__ static Out finish(const Acc& a, float n) { return (unsigned char)(a / n); }
    __device__ static Out raw(const In& v) { return (unsigned char)v; }
};

struct Color {
    using In = float3;
    using Out = uchar3;
    using Acc = float3;
    __device__ static Acc zero() { return make_float3(0, 0, 0); }
    __device__ static float lerp(float a00, float a10, float a01, float a11, float dx, float dy) {
        const float dxdy = dx * dy;
        return dxdy * a11 + (dy - dxdy) * a01 + (dx - dxdy) * a10 + (1 - dx - dy + dxdy) * a00;
    }
    __device__ static Acc sample(const In* m, float x, float y, int w) {
        const int ix = (int)x, iy = (int)y;
        const float dx = x - ix, dy = y - iy;
        const In* bp = m + ix + iy * w;
        return make_float3(lerp(bp[0].x, bp[1].x, bp[w].x, bp[1 + w].x, dx, dy),
                           lerp(bp[0].y, bp[1].y, bp[w].y, bp[1 + w].y, dx, dy),
                           lerp(bp[0].z, bp[1].z, bp[w].z, bp[1 + w].z, dx, dy));
    }
    __device__ static void add(Acc& a, const Acc& b) { a.x += b.x; a.y += b.y; a.z += b.z; }
    __device__ static Out finish(const Acc& a, float n) {
        return make_uchar3((unsigned char)(a.x / n), (unsigned char)(a.y / n),
                           (unsigned char)(a.z / n));
    }
    __device__ static Out raw(const In& v) {
        return make_uchar3((unsigned char)v.x, (unsigned char)v.y, (unsigned char)v.z);
    }
};

// PlenopticModel::DistortVirtualImagePoint, modelVersion 30 branch (float locals, double
// coefficients -- each polynomial is evaluated in double and narrowed on assignment).
__device__ inline void distortVirtualImagePoint30(const CameraModelDeviceData& m, float& x,
                                                  float& y) {
    const float xv = (float)((x - m.principalPointX) * m.pixelSize_mm);
    const float yv = (float)((y - m.principalPointY) * m.pixelSize_mm);
    const float r_2 = xv * xv + yv * yv;
    const float r_4 = r_2 * r_2;
    const float r_6 = r_4 * r_2;
    const float delta_rad =
        (float)(m.radialDist_mm[0] * r_2 + m.radialDist_mm[1] * r_4 + m.radialDist_mm[2] * r_6);
    const float delta_x_rad = delta_rad * xv;
    const float delta_y_rad = delta_rad * yv;
    const float delta_x_tan =
        (float)(m.tangentDist_mm[0] * (r_2 + 2 * xv * xv) + 2 * m.tangentDist_mm[1] * xv * yv);
    const float delta_y_tan =
        (float)(m.tangentDist_mm[1] * (r_2 + 2 * yv * yv) + 2 * m.tangentDist_mm[0] * xv * yv);
    const float xv_dist = xv + delta_x_rad + delta_x_tan;
    const float yv_dist = yv + delta_y_rad + delta_y_tan;
    x = (float)(xv_dist / m.pixelSize_mm + m.principalPointX);
    y = (float)(yv_dist / m.pixelSize_mm + m.principalPointY);
}

// One visible lens's contribution (the body of the CPU's microLenses loop).
template <class P>
__device__ inline void accumulate(const GridDeviceData& g, int mlId, float xUps, float yUps,
                                  float idepth, const typename P::In* image, float innerVR2,
                                  typename P::Acc& intensity, float& nObs,
                                  typename P::Acc& intensityMargin, float& nObsMargin) {
    const float centerX = g.lensCenterX[mlId];
    const float centerY = g.lensCenterY[mlId];
    const float cx_image = g.imageCenterUndistX[mlId];
    const float cy_image = g.imageCenterUndistY[mlId];
    const float cx_ml = g.lensCenterUndistX[mlId];
    const float cy_ml = g.lensCenterUndistY[mlId];

    const float xR = (xUps - cx_ml) * idepth + cx_ml - cx_image + centerX;
    const float yR = (yUps - cy_ml) * idepth + cy_ml - cy_image + centerY;
    if ((xR <= 0) || (xR >= g.width - 1) || (yR <= 0) || (yR >= g.height - 1)) return;

    const float dcx = xR - centerX;
    const float dcy = yR - centerY;
    const float distToCenter_2 = dcx * dcx + dcy * dcy;
    if (distToCenter_2 > g.lensValidityRadius_2) return;

    const typename P::Acc s = P::sample(image, xR, yR, g.width);
    P::add(intensityMargin, s);
    nObsMargin++;
    if (distToCenter_2 > innerVR2) return;
    P::add(intensity, s);
    nObs++;
}

template <class P>
__global__ void totallyFocusedModelKernel(DepthMapDeviceData cp, GridDeviceData g,
                                          EpiPolarWebDeviceData web, CameraModelDeviceData m,
                                          const typename P::In* __restrict__ image,
                                          typename P::Out* __restrict__ out) {
    const int widthOut = cp.width, heightOut = cp.height;
    const int width = g.width, height = g.height;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= widthOut || y >= heightOut) return;
    const int idxOut = x + widthOut * y;

    float idepth = DEFAULT_INV_VIRTUAL_DEPTH;
    if (cp.isValid[idxOut]) idepth = cp.invVirtualDepth_smoothed[idxOut];
    if (idepth > MAX_INV_VIRTUAL_DEPTH) idepth = MAX_INV_VIRTUAL_DEPTH;
    if (idepth < MIN_INV_VIRTUAL_DEPTH) idepth = MIN_INV_VIRTUAL_DEPTH;

    float radius = g.lensDiameter * 0.5f / idepth;
    if (radius > g.lensDiameter * 3.0f) radius = g.lensDiameter * 3.0f;
    const float radius_2 = radius * radius;

    const float cx_cp = (float)m.principalPointX;
    const float cy_cp = (float)m.principalPointY;
    const float sPixel = (float)m.pixelSize_mm;

    float x_temp, y_temp;
    if (m.useProj) {
        const double zp = m.posProjPlane * m.B_mm + m.bL0_mm;
        const double zv = (1 / idepth) * m.B_mm + m.bL0_mm;
        x_temp = (float)((x - cx_cp) / zp * zv + cx_cp);
        y_temp = (float)((y - cy_cp) / zp * zv + cy_cp);
    } else {
        x_temp = x;
        y_temp = y;
    }

    const float Xv0 = ((float)x_temp - cx_cp) * sPixel;
    const float Xv1 = ((float)y_temp - cy_cp) * sPixel;

    const float xUps = ((float)x_temp + 0.5f) * cp.resDiv - 0.5f;
    const float yUps = ((float)y_temp + 0.5f) * cp.resDiv - 0.5f;

    int xUps_int = (int)(xUps + 0.5f);
    if (xUps_int < 0) xUps_int = 0;
    if (xUps_int >= width) xUps_int = width - 1;
    int yUps_int = (int)(yUps + 0.5f);
    if (yUps_int < 0) yUps_int = 0;
    if (yUps_int >= height) yUps_int = height - 1;
    const int idxUps = xUps_int + width * yUps_int;

    const int nextMl = g.mapNextMlId[idxUps];
    if (nextMl < 0) return;  // CPU prints "error." and dereferences NULL; treat as skip
    const float dnx = g.lensCenterX[nextMl] - xUps;
    const float dny = g.lensCenterY[nextMl] - yUps;
    if (dnx * dnx + dny * dny > radius_2) return;  // leaves out = 0, as the CPU's continue

    typename P::Acc intensity = P::zero(), intensityMargin = P::zero();
    float nObs = 0, nObsMargin = 0;
    const float innerVR2 = (g.lensValidityRadius - 2.5f) * (g.lensValidityRadius - 2.5f);

    // ---------------- findVisibleMicroLenses ----------------
    do {
        const float invVdepth = idepth;
        float x_sensor, y_sensor;
        if (m.mlCenterAdjustment) {
            x_sensor = (float)(Xv0 * (m.B_mm + m.bL0_mm) / (m.B_mm / invVdepth + m.bL0_mm) /
                                   m.pixelSize_mm + m.principalPointX);
            y_sensor = (float)(Xv1 * (m.B_mm + m.bL0_mm) / (m.B_mm / invVdepth + m.bL0_mm) /
                                   m.pixelSize_mm + m.principalPointY);
        } else {
            x_sensor = (float)(Xv0 / m.pixelSize_mm + m.principalPointX);
            y_sensor = (float)(Xv1 / m.pixelSize_mm + m.principalPointY);
        }
        distortVirtualImagePoint30(m, x_sensor, y_sensor);
        const int x_sensor_int = (int)((x_sensor + 0.5f) * (float)m.scaleCpToRaw);
        const int y_sensor_int = (int)((y_sensor + 0.5f) * (float)m.scaleCpToRaw);
        if (!(x_sensor > 1 && y_sensor > 1 && x_sensor < m.imSizeX - 2 && y_sensor < m.imSizeY - 2))
            break;
        const int idx_sensor = x_sensor_int + y_sensor_int * width;

        float x_pixel = (float)(Xv0 / m.pixelSize_mm + m.principalPointX);
        float y_pixel = (float)(Xv1 / m.pixelSize_mm + m.principalPointY);
        x_pixel = (x_pixel + 0.5f) * (float)m.scaleCpToRaw - 0.5f;
        y_pixel = (y_pixel + 0.5f) * (float)m.scaleCpToRaw - 0.5f;

        const int ml = g.mapNextMlId[idx_sensor];
        if (ml < 0) break;

        bool lensTypeValid[3];
        for (int i = 0; i < 3; i++)
            lensTypeValid[i] = (g.lensTypeVDepthMax[i] > 1.0f / invVdepth) &&
                               (g.lensTypeVDepthMin[i] <= 1.0f / invVdepth);

        const float mlRadius = g.lensDiameter / 2.0f;  // ignoreMlBoarder
        float R_2 = mlRadius * (1.0f / invVdepth);
        R_2 *= R_2;

        int numMl = 0;
        {
            const float lx = g.lensCenterUndistX[ml], ly = g.lensCenterUndistY[ml];
            const float sx = lx + (g.imageCenterUndistX[ml] - lx) / invVdepth - x_pixel;
            const float sy = ly + (g.imageCenterUndistY[ml] - ly) / invVdepth - y_pixel;
            if (lensTypeValid[g.lensType[ml]] && (sx * sx + sy * sy < R_2)) {
                accumulate<P>(g, ml, xUps, yUps, idepth, image, innerVR2, intensity, nObs,
                              intensityMargin, nObsMargin);
                numMl++;
            }
        }

        const int nRaw = width * height;
        for (int r = 0; r < web.numRings; r++) {
            bool foundMl = false;
            for (int li = web.ringOffsets[r]; li < web.ringOffsets[r + 1]; li++) {
                const int idxTmp = idx_sensor + (int)(web.epxD[li] * web.baseLineDistD[li] + 0.5f) +
                                   width * (int)(web.epyD[li] * web.baseLineDistD[li] + 0.5f);
                if (idxTmp < 0 || idxTmp >= nRaw) continue;
                const int mlTmp = g.mapNextMlId[idxTmp];
                if (mlTmp < 0) continue;

                const float lx = g.lensCenterUndistX[mlTmp], ly = g.lensCenterUndistY[mlTmp];
                const float sx = lx + (g.imageCenterUndistX[mlTmp] - lx) / invVdepth - x_pixel;
                const float sy = ly + (g.imageCenterUndistY[mlTmp] - ly) / invVdepth - y_pixel;
                if (sx * sx + sy * sy >= R_2) continue;

                foundMl = true;
                if (lensTypeValid[g.lensType[mlTmp]]) {
                    accumulate<P>(g, mlTmp, xUps, yUps, idepth, image, innerVR2, intensity,
                                  nObs, intensityMargin, nObsMargin);
                    numMl++;
                }
                if (numMl >= MAX_NUM_MICRO_LENSES_PER_3DPOINT) {
                    foundMl = false;
                    break;
                }
            }
            if (!foundMl) break;
        }
    } while (false);

    if (nObs > 0)
        out[idxOut] = P::finish(intensity, nObs);
    else if (nObsMargin > 0)
        out[idxOut] = P::finish(intensityMargin, nObsMargin);
    else
        out[idxOut] = P::raw(image[idxUps]);
}

template <class P>
void launch(const DepthMapDeviceData& cp, const GridDeviceData& grid,
            const EpiPolarWebDeviceData& web, const CameraModelDeviceData& model,
            const typename P::In* image, typename P::Out* out, cudaStream_t stream) {
    const int widthOut = cp.width, heightOut = cp.height;
    if (widthOut <= 0 || heightOut <= 0) return;
    const dim3 block(kBlockX, kBlockY);
    const dim3 gridDim((widthOut + block.x - 1) / block.x, (heightOut + block.y - 1) / block.y);
    totallyFocusedModelKernel<P><<<gridDim, block, 0, stream>>>(cp, grid, web, model, image, out);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaStreamSynchronize(stream));
}

}  // namespace

void launchSetTotallyFocusedImageModel(const DepthMapDeviceData& cp, const GridDeviceData& grid,
                                       const EpiPolarWebDeviceData& web,
                                       const CameraModelDeviceData& model, const float* image,
                                       unsigned char* out, cudaStream_t stream) {
    launch<Gray>(cp, grid, web, model, image, out, stream);
}

void launchSetTotallyFocusedImageColorModel(const DepthMapDeviceData& cp,
                                            const GridDeviceData& grid,
                                            const EpiPolarWebDeviceData& web,
                                            const CameraModelDeviceData& model,
                                            const float3* colorImage, uchar3* out,
                                            cudaStream_t stream) {
    launch<Color>(cp, grid, web, model, colorImage, out, stream);
}

}  // namespace lfde
