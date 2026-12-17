// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#ifndef PUSH_PULL_KERNELS_CUH
#define PUSH_PULL_KERNELS_CUH

#include <cuda_runtime.h>

#include "dataTypes/DeviceDepthMap.cuh"

//
// Push-pull (pull-push) pyramid hole fill for the central-perspective depth map, an alternative to
// the radius-scan fillDepthMapCp. It gives COMPLETE coverage (every pixel gets a depth) at O(N) cost,
// which the radius scan cannot: the radius-35 scan leaves ~40% of the map unfilled (the interiors of
// large homogeneous regions, where no valid depth exists within 35 px), so those pixels fall back to
// the global default depth in the totally-focused synthesis and produce artifacts.
//
// Algorithm (Gortler/Kraus pull-push):
//   - level 0: value = invVirtualDepth_smoothed, weight = isValid ? 1 : 0
//   - PULL:  coarsen by weighted 2x2 reduction (value = sum(w*v)/sum(w), weight = min(sum(w),1))
//   - PUSH:  refine coarse->fine, blending the bilinearly-upsampled coarse value into holes
//            (v = w*v + (1-w)*upsample(coarse)); valid pixels (w==1) are kept exactly.
//   - writeback: only pixels that were holes (weight 0) get isValid=1, the filled depth, var=-1
//     (matching fillDepthMapCp's convention); originally-valid pixels are untouched.
// Deterministic (no atomics).
//

namespace lfde {

/** @brief Fill all holes in the CP depth map's *_smoothed fields via a push-pull pyramid. */
void launchPushPullFill(const DepthMapDeviceData& cp, cudaStream_t stream = nullptr);

}  // namespace lfde

#endif  // PUSH_PULL_KERNELS_CUH
