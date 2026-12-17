// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "SetCpKernels.cuh"

#include "Settings/SettingsConstants.h"
#include "cuda/CudaBuffer.cuh"
#include "cuda/cuda_common.cuh"

namespace lfde {
namespace {

constexpr int kBlockX = 16;
constexpr int kBlockY = 16;

// Scatter accumulators, one per CP pixel.
struct CpAccum {
    float* sumIvar;       // sum of 1/var_smoothed
    float* sumVdivVar;    // sum of idepth_smoothed/var_smoothed
    int* sumValidity;     // sum of validity_counter
    int* sumObservation;  // sum of observation_counter
    int* winnerRawIdx;    // lowest raw index that hit this CP pixel (atomicMin)
};

// Raw pixel -> CP cell. Returns false if the pixel does not land in the CP image (or, with
// a model, has an inverse virtual depth outside [0, 0.5]).
template <bool kModel>
__device__ inline bool projectToCp(const DepthMapDeviceData& src, const GridDeviceData& grid,
                                   const CameraModelDeviceData& model, int x, int y, int idx,
                                   int widthOut, int heightOut, float resDiv, int& idx_new) {
    const int mlId = grid.mapMlId[idx];
    const float cx = grid.lensCenterX[mlId];
    const float cy = grid.lensCenterY[mlId];
    const float sm = src.invVirtualDepth_smoothed[idx];
    int x_new_int, y_new_int;
    if constexpr (kModel) {
        // setDepthMapCp_withModel_3_0. bL0, B and the principal point are double on the CPU,
        // so the projection expression is evaluated in double and narrowed on assignment.
        if (sm > 0.5f || sm < 0.0f) return false;
        float x_new = ((float)x - cx + grid.imageCenterUndistX[mlId] - grid.lensCenterUndistX[mlId]) / sm +
                      grid.lensCenterUndistX[mlId];
        float y_new = ((float)y - cy + grid.imageCenterUndistY[mlId] - grid.lensCenterUndistY[mlId]) / sm +
                      grid.lensCenterUndistY[mlId];
        if (model.useProj) {
            const float cx_cp = (float)model.principalPointX;
            const float cy_cp = (float)model.principalPointY;
            const double zv = (1 / sm) * model.B_mm + model.bL0_mm;
            const double zp = model.posProjPlane * model.B_mm + model.bL0_mm;
            x_new = (float)((x_new - cx_cp) / zv * zp + cx_cp);
            y_new = (float)((y_new - cy_cp) / zv * zp + cy_cp);
        }
        const float scaling_cp_to_raw = (float)model.scaleCpToRaw;
        x_new_int = (int)((x_new + 0.5f) / scaling_cp_to_raw);
        y_new_int = (int)((y_new + 0.5f) / scaling_cp_to_raw);
    } else {
        const float x_new = cx + (((float)x) - cx) / sm;
        const float y_new = cy + (((float)y) - cy) / sm;
        x_new_int = (int)(x_new + 0.5f);
        y_new_int = (int)(y_new + 0.5f);
        x_new_int = (int)(x_new_int / resDiv);
        y_new_int = (int)(y_new_int / resDiv);
    }
    if (x_new_int < 0 || x_new_int >= widthOut || y_new_int < 0 || y_new_int >= heightOut)
        return false;
    idx_new = x_new_int + widthOut * y_new_int;
    return true;
}

// Pass 1: each valid raw pixel projects to a CP pixel and atomically accumulates.
// targetIdx has been eliminated: the winner pass recomputes the CP coordinate cheaply.
// Invalid pixels exit immediately (no writes at all). scatterKernel only touches global
// memory for pixels that both pass the validity check and project in-bounds.
template <bool kModel>
__global__ void scatterKernel(DepthMapDeviceData src, GridDeviceData grid,
                              CameraModelDeviceData model, int widthOut, int heightOut,
                              float resDiv, CpAccum acc) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int width = grid.width, height = grid.height;
    if (x >= width || y >= height) return;
    const int idx = x + width * y;
    if (!src.isValid[idx]) return;

    int idx_new;
    if (!projectToCp<kModel>(src, grid, model, x, y, idx, widthOut, heightOut, resDiv, idx_new))
        return;

    const float ivar = 1.0f / src.invVirtualDepthVar_smoothed[idx];
    atomicAdd(&acc.sumIvar[idx_new], ivar);
    atomicAdd(&acc.sumVdivVar[idx_new], src.invVirtualDepth_smoothed[idx] * ivar);
    atomicAdd(&acc.sumValidity[idx_new], src.validity_counter[idx]);
    atomicAdd(&acc.sumObservation[idx_new], src.observation_counter[idx]);
    atomicMin(&acc.winnerRawIdx[idx_new], idx);
}

// Pass 2: the lowest-raw-idx contributor writes longestBaseLine (matches the CPU, which
// keeps the first contributor's value).
// The targetIdx buffer is eliminated: the CP coordinate is recomputed here from the same
// depth + grid data as pass 1 (a few FLOPs) rather than reading from a 130 MB buffer.
// Invalid pixels exit immediately to avoid the grid/depth reads (~75-92% of threads).
template <bool kModel>
__global__ void winnerLongestBaseLineKernel(DepthMapDeviceData src, GridDeviceData grid,
                                            CameraModelDeviceData model, int widthOut,
                                            int heightOut, float resDiv,
                                            const int* __restrict__ winnerRawIdx,
                                            float* __restrict__ dstLongestBaseLine, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    if (!src.isValid[idx]) return;  // skip invalid raw pixels before any expensive reads

    const int x = idx % grid.width;
    const int y = idx / grid.width;
    int t;
    if (!projectToCp<kModel>(src, grid, model, x, y, idx, widthOut, heightOut, resDiv, t)) return;
    if (winnerRawIdx[t] == idx) dstLongestBaseLine[t] = src.longestBaseLine[idx];
}

// Pass 3: finalize each CP pixel from its accumulators (inverse-variance fusion).
__global__ void finalizeKernel(DepthMapDeviceData dst, CpAccum acc, int nOut) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nOut) return;
    const float sIvar = acc.sumIvar[j];
    if (!(sIvar > 0.0f)) return;  // no contributor

    const float var = 1.0f / sIvar;
    const float ivd = acc.sumVdivVar[j] * var;  // reuse reciprocal; avoids a second division
    dst.isValid[j] = 1;
    dst.invVirtualDepth[j] = ivd;
    dst.invVirtualDepthVar[j] = var;
    dst.invVirtualDepth_smoothed[j] = ivd;
    dst.invVirtualDepthVar_smoothed[j] = var;
    dst.validity_counter[j] = acc.sumValidity[j];
    dst.observation_counter[j] = acc.sumObservation[j];
    // dst.blacklisted stays 0 (reset); dst.longestBaseLine set by the winner pass.
}

}  // namespace

void launchSetDepthMapCp(const DepthMapDeviceData& src, const DepthMapDeviceData& dst,
                         const GridDeviceData& grid, cudaStream_t stream) {
    launchSetDepthMapCp(src, dst, grid, CameraModelDeviceData{}, stream);
}

void launchSetDepthMapCp(const DepthMapDeviceData& src, const DepthMapDeviceData& dst,
                         const GridDeviceData& grid, const CameraModelDeviceData& model,
                         cudaStream_t stream) {
    const int width = grid.width, height = grid.height;
    const int widthOut = dst.width, heightOut = dst.height;
    if (width <= 0 || height <= 0 || widthOut <= 0 || heightOut <= 0) return;

    const std::size_t nRaw = static_cast<std::size_t>(width) * height;
    const std::size_t nOut = static_cast<std::size_t>(widthOut) * heightOut;

    CudaBuffer<float> sumIvar(nOut), sumVdivVar(nOut);
    CudaBuffer<int> sumValidity(nOut), sumObservation(nOut), winnerRawIdx(nOut);
    // targetIdx (130 MB, 32.5 M ints) eliminated: the winner pass recomputes the raw→CP
    // coordinate on the fly. scatterKernel no longer writes targetIdx at all.
    sumIvar.memset(0);
    sumVdivVar.memset(0);
    sumValidity.memset(0);
    sumObservation.memset(0);
    winnerRawIdx.memset(0x7f);  // large sentinel (~2.1e9 > any raw index)

    CpAccum acc;
    acc.sumIvar = sumIvar.data();
    acc.sumVdivVar = sumVdivVar.data();
    acc.sumValidity = sumValidity.data();
    acc.sumObservation = sumObservation.data();
    acc.winnerRawIdx = winnerRawIdx.data();

    const dim3 block(kBlockX, kBlockY);
    const dim3 gridDim((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    if (model.enabled)
        scatterKernel<true><<<gridDim, block, 0, stream>>>(src, grid, model, widthOut, heightOut,
                                                           dst.resDiv, acc);
    else
        scatterKernel<false><<<gridDim, block, 0, stream>>>(src, grid, model, widthOut, heightOut,
                                                            dst.resDiv, acc);
    gpuErrchk(cudaPeekAtLastError());

    constexpr int kT = 256;
    const int nBlocks = (int)((nRaw + kT - 1) / kT);
    if (model.enabled)
        winnerLongestBaseLineKernel<true><<<nBlocks, kT, 0, stream>>>(
            src, grid, model, widthOut, heightOut, dst.resDiv, winnerRawIdx.data(),
            dst.longestBaseLine, (int)nRaw);
    else
        winnerLongestBaseLineKernel<false><<<nBlocks, kT, 0, stream>>>(
            src, grid, model, widthOut, heightOut, dst.resDiv, winnerRawIdx.data(),
            dst.longestBaseLine, (int)nRaw);
    gpuErrchk(cudaPeekAtLastError());

    finalizeKernel<<<(int)((nOut + kT - 1) / kT), kT, 0, stream>>>(dst, acc, (int)nOut);
    gpuErrchk(cudaPeekAtLastError());
    // sync so the local scratch buffers stay alive until the kernels complete
    gpuErrchk(cudaStreamSynchronize(stream));
}

}  // namespace lfde
