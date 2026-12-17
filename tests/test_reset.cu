// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
//
// Verification: the depth-map reset kernel must invalidate every pixel,
// mirroring the CPU resetDepthMaps() (isValid=0, blacklisted=0, validity_counter=0).
// Deterministic, so no CPU dump is needed: we dirty the buffers, reset, and check.
//

#include <gtest/gtest.h>

#include <cuda_runtime.h>
#include <vector>

#include "dataTypes/DeviceDepthMap.cuh"
#include "core/LfDepthEstimationKernels.cuh"

TEST(DepthMapReset, InvalidatesAllPixels) {
    const int width = 197;  // deliberately not a multiple of the block size
    const int height = 131;
    const int n = width * height;

    DeviceDepthMap dm(width, height);
    DepthMapDeviceData v = dm.view();

    // Dirty the reset-relevant fields with non-zero bytes.
    ASSERT_EQ(cudaMemset(v.isValid, 0x01, n * sizeof(unsigned char)), cudaSuccess);
    ASSERT_EQ(cudaMemset(v.blacklisted, 0x7f, n * sizeof(int)), cudaSuccess);
    ASSERT_EQ(cudaMemset(v.validity_counter, 0x7f, n * sizeof(int)), cudaSuccess);

    lfde::launchResetDepthMap(v);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::vector<unsigned char> isValid = dm.downloadIsValid();
    const std::vector<int> blacklisted = dm.downloadBlacklisted();
    const std::vector<int> validity = dm.downloadValidityCounter();

    ASSERT_EQ((int)isValid.size(), n);
    std::size_t bad = 0;
    for (int i = 0; i < n; ++i) {
        if (isValid[i] != 0 || blacklisted[i] != 0 || validity[i] != 0) ++bad;
    }
    EXPECT_EQ(bad, 0u) << bad << " pixels not invalidated by reset";
}
