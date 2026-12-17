// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "PushPullKernels.cuh"

#include <vector>

#include "cuda/CudaBuffer.cuh"
#include "cuda/cuda_common.cuh"

namespace lfde {
namespace {

constexpr int kBlockX = 16;
constexpr int kBlockY = 16;
inline dim3 grid2d(int w, int h) {
    return dim3((w + kBlockX - 1) / kBlockX, (h + kBlockY - 1) / kBlockY);
}

// value = invVirtualDepth_smoothed, weight = isValid ? 1 : 0 (pyramid level 0).
__global__ void ppInitKernel(const unsigned char* __restrict__ isValid,
                             const float* __restrict__ ivdSm, float* __restrict__ val,
                             float* __restrict__ wgt, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const bool v = isValid[i] != 0;
    val[i] = v ? ivdSm[i] : 0.0f;
    wgt[i] = v ? 1.0f : 0.0f;
}

// PULL: weighted 2x2 reduction fine -> coarse. weight saturates at 1 so coverage grows toward the
// apex (any valid descendant -> coarse weight 1), guaranteeing the coarsest level is filled.
__global__ void ppPullKernel(const float* __restrict__ valF, const float* __restrict__ wF, int wf,
                             int hf, float* __restrict__ valC, float* __restrict__ wC, int wc,
                             int hc) {
    const int cx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= wc || cy >= hc) return;
    float sw = 0.0f, sv = 0.0f;
#pragma unroll
    for (int dy = 0; dy < 2; ++dy)
#pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            const int fx = 2 * cx + dx, fy = 2 * cy + dy;
            if (fx < wf && fy < hf) {
                const float w = wF[fx + fy * wf];
                sw += w;
                sv += w * valF[fx + fy * wf];
            }
        }
    const int ci = cx + cy * wc;
    valC[ci] = sw > 0.0f ? sv / sw : 0.0f;
    wC[ci] = fminf(sw, 1.0f);
}

__device__ inline float ppBilinear(const float* __restrict__ m, int w, int h, float x, float y) {
    x = fminf(fmaxf(x, 0.0f), w - 1.0f);
    y = fminf(fmaxf(y, 0.0f), h - 1.0f);
    const int x0 = (int)x, y0 = (int)y;
    const int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    const float ax = x - x0, ay = y - y0;
    const float v00 = m[x0 + y0 * w], v10 = m[x1 + y0 * w];
    const float v01 = m[x0 + y1 * w], v11 = m[x1 + y1 * w];
    return (1 - ax) * (1 - ay) * v00 + ax * (1 - ay) * v10 + (1 - ax) * ay * v01 + ax * ay * v11;
}

// PUSH: blend the upsampled coarse value into holes at the fine level (in place on valF). Valid
// pixels (weight 1) keep their value; holes (weight 0) take the coarse interpolation.
__global__ void ppPushKernel(const float* __restrict__ valC, int wc, int hc, float* __restrict__ valF,
                             const float* __restrict__ wF, int wf, int hf) {
    const int fx = blockIdx.x * blockDim.x + threadIdx.x;
    const int fy = blockIdx.y * blockDim.y + threadIdx.y;
    if (fx >= wf || fy >= hf) return;
    const int fi = fx + fy * wf;
    const float w = wF[fi];
    if (w >= 1.0f) return;  // fully valid -> keep
    // fine pixel center (fx+0.5) in coarse coordinates, minus 0.5 for coarse pixel centers
    const float u = (fx + 0.5f) * 0.5f - 0.5f;
    const float v = (fy + 0.5f) * 0.5f - 0.5f;
    const float up = ppBilinear(valC, wc, hc, u, v);
    valF[fi] = w * valF[fi] + (1.0f - w) * up;
}

// Writeback: fill only originally-hole pixels (weight 0), mirroring fillDepthMapCp's convention
// (isValid=1, invVirtualDepth_smoothed=filled, invVirtualDepthVar_smoothed=-1). Valid pixels kept.
__global__ void ppWritebackKernel(const float* __restrict__ val0, const float* __restrict__ w0,
                                  unsigned char* __restrict__ isValid, float* __restrict__ ivdSm,
                                  float* __restrict__ varSm, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (w0[i] == 0.0f) {
        isValid[i] = 1;
        ivdSm[i] = val0[i];
        varSm[i] = -1.0f;
    }
}

}  // namespace

void launchPushPullFill(const DepthMapDeviceData& cp, cudaStream_t stream) {
    const int w = cp.width, h = cp.height;
    const std::size_t n = static_cast<std::size_t>(w) * h;
    if (n == 0) return;

    // Pyramid level dimensions: halve (ceil) down to 1x1.
    std::vector<int> lw{w}, lh{h};
    while (lw.back() > 1 || lh.back() > 1) {
        lw.push_back((lw.back() + 1) / 2);
        lh.push_back((lh.back() + 1) / 2);
    }
    const int L = static_cast<int>(lw.size());

    // value + weight buffers per level (pooled; released at scope exit, reused across frames).
    std::vector<CudaBuffer<float>> val(L), wgt(L);
    for (int l = 0; l < L; ++l) {
        val[l].allocate(static_cast<std::size_t>(lw[l]) * lh[l]);
        wgt[l].allocate(static_cast<std::size_t>(lw[l]) * lh[l]);
    }

    constexpr int kThreads = 256;
    const int blocks1d = static_cast<int>((n + kThreads - 1) / kThreads);
    const dim3 block(kBlockX, kBlockY);

    ppInitKernel<<<blocks1d, kThreads, 0, stream>>>(cp.isValid, cp.invVirtualDepth_smoothed,
                                                    val[0].data(), wgt[0].data(),
                                                    static_cast<int>(n));
    for (int l = 0; l < L - 1; ++l)
        ppPullKernel<<<grid2d(lw[l + 1], lh[l + 1]), block, 0, stream>>>(
            val[l].data(), wgt[l].data(), lw[l], lh[l], val[l + 1].data(), wgt[l + 1].data(),
            lw[l + 1], lh[l + 1]);
    for (int l = L - 2; l >= 0; --l)
        ppPushKernel<<<grid2d(lw[l], lh[l]), block, 0, stream>>>(val[l + 1].data(), lw[l + 1],
                                                                 lh[l + 1], val[l].data(),
                                                                 wgt[l].data(), lw[l], lh[l]);
    ppWritebackKernel<<<blocks1d, kThreads, 0, stream>>>(val[0].data(), wgt[0].data(), cp.isValid,
                                                         cp.invVirtualDepth_smoothed,
                                                         cp.invVirtualDepthVar_smoothed,
                                                         static_cast<int>(n));
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaStreamSynchronize(stream));
}

}  // namespace lfde
