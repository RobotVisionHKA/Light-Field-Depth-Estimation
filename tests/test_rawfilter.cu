// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
//
// Verification: raw-image filtering (removeOutliersDepthMapRaw ->
// fillHolesDepthMapRaw -> setDepthMapSmoothedRaw) on the device, chained on top of the
// stereo kernel, vs the CPU reference's raw-filtered depth map. Ground truth
// is a real CPU dump produced with CDE_DUMP_STAGE=rawfiltered. Skips if absent.
//
// As in the stereo test, the kernel is fed the CPU's (UB-)doubled epipolar web so the
// comparison is apples-to-apples. Float/branch effects affect a small minority of
// pixels, so we use agreement budgets.
//

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "utils/DumpBuffer.h"
#include "geometry/MicroLensGrid.h"
#include "geometry/EpiPolarWeb.h"
#include "geometry/DeviceMicroLensGrid.cuh"
#include "geometry/DeviceEpiPolarWeb.cuh"
#include "dataTypes/DeviceDepthMap.cuh"
#include "core/StereoKernels.cuh"
#include "core/RawFilterKernels.cuh"

#ifndef CDE_FIXTURE_DIR
#define CDE_FIXTURE_DIR "."
#endif
#ifndef CDE_CALIB_XML
#define CDE_CALIB_XML ""
#endif

namespace {
std::string fixture(const std::string& name) { return std::string(CDE_FIXTURE_DIR) + "/" + name; }

bool ready() {
    if (std::string(CDE_CALIB_XML).empty() || !std::filesystem::exists(CDE_CALIB_XML)) return false;
    for (const char* f : {"image.dmp", "gradientX.dmp", "gradientY.dmp", "absGradient_2.dmp",
                          "rawf_isValid.dmp", "rawf_invVirtualDepth.dmp",
                          "rawf_invVirtualDepthSmoothed.dmp"}) {
        if (!std::filesystem::exists(fixture(f))) return false;
    }
    return true;
}
}  // namespace

TEST(RawFilter, MatchesCpuReference) {
    if (!ready()) {
        GTEST_SKIP() << "Calibration XML or raw-filtered dumps not found; regenerate with "
                        "CDE_DUMP_STAGE=rawfiltered (see tests/fixtures/README.md).";
    }

    dump::Header h;
    const std::vector<float> image = dump::readBuffer<float>(fixture("image.dmp"), h);
    const int width = h.width, height = h.height;
    const std::vector<float> gradX = dump::readBuffer<float>(fixture("gradientX.dmp"));
    const std::vector<float> gradY = dump::readBuffer<float>(fixture("gradientY.dmp"));
    const std::vector<float> absG2 = dump::readBuffer<float>(fixture("absGradient_2.dmp"));

    const std::vector<unsigned char> refValid = dump::readBuffer<unsigned char>(fixture("rawf_isValid.dmp"));
    const std::vector<float> refIvd = dump::readBuffer<float>(fixture("rawf_invVirtualDepth.dmp"));
    const std::vector<float> refIvdSm = dump::readBuffer<float>(fixture("rawf_invVirtualDepthSmoothed.dmp"));

    // Geometry + doubled web (matching the CPU).
    MicroLensGrid grid;
    ASSERT_TRUE(grid.readInGrid(CDE_CALIB_XML, width, height));
    grid.defineMlMaps();
    DeviceMicroLensGrid dgrid(grid);
    EpiPolarWeb web;
    web.build(grid.lensDiameter, grid.rotation, grid.isRotationOnGrid(), /*useModel_3_0=*/true);
    DeviceEpiPolarWeb dweb(web);

    CudaBuffer<float> dImg, dGx, dGy, dAg2;
    dImg.upload(image);
    dGx.upload(gradX);
    dGy.upload(gradY);
    dAg2.upload(absG2);

    // Raw depth.
    DeviceDepthMap dm(width, height);
    lfde::StereoInputs in;
    in.image = dImg.data();
    in.gradientX = dGx.data();
    in.gradientY = dGy.data();
    in.absGradient2 = dAg2.data();
    in.grid = dgrid.view();
    in.web = dweb.view();
    lfde::launchEstimateVirtualDepth(in, dm.view());

    // Raw filtering.
    DeviceDepthMap snap(width, height);
    snap.copyFrom(dm);
    lfde::launchRemoveOutliersRaw(snap.view(), dm.view());  // reads snap, writes dm.isValid

    CudaBuffer<int> integral(static_cast<std::size_t>(width) * height);
    lfde::launchBuildValidityIntegralRaw(dm.view(), integral.data());

    DeviceDepthMap snap2(width, height);
    snap2.copyFrom(dm);  // post-outlier-removal snapshot
    lfde::launchFillHolesRaw(snap2.view(), dm.view(), integral.data(),
                             dgrid.view().mapValidMlPixel, dAg2.data());

    lfde::launchSetSmoothedRaw(dm.view());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::vector<unsigned char> gpuValid = dm.downloadIsValid();
    const std::vector<float> gpuIvd = dm.downloadInvVirtualDepth();
    const std::vector<float> gpuIvdSm = dm.downloadInvVirtualDepthSmoothed();

    // agreement statistics
    const std::size_t n = refValid.size();
    std::size_t cpuValid = 0, gpuValidCnt = 0, disagree = 0, bothValid = 0, depthClose = 0,
                smClose = 0;
    const double relTol = 5e-2;
    for (std::size_t i = 0; i < n; ++i) {
        const bool cv = refValid[i] != 0, gv = gpuValid[i] != 0;
        cpuValid += cv;
        gpuValidCnt += gv;
        if (cv != gv) ++disagree;
        if (cv && gv) {
            ++bothValid;
            if (std::abs((double)gpuIvd[i] - refIvd[i]) / std::max(1e-6, std::abs((double)refIvd[i])) < relTol)
                ++depthClose;
            if (std::abs((double)gpuIvdSm[i] - refIvdSm[i]) / std::max(1e-6, std::abs((double)refIvdSm[i])) < relTol)
                ++smClose;
        }
    }
    printf("[rawfilter] cpuValid=%zu gpuValid=%zu disagree=%zu bothValid=%zu depthClose=%zu smClose=%zu\n",
           cpuValid, gpuValidCnt, disagree, bothValid, depthClose, smClose);
    const double validAgree = cpuValid > 0 ? 1.0 - (double)disagree / (double)cpuValid : 1.0;
    const double depthCloseFrac = bothValid > 0 ? (double)depthClose / (double)bothValid : 1.0;
    const double smCloseFrac = bothValid > 0 ? (double)smClose / (double)bothValid : 1.0;
    printf("[rawfilter] validAgree=%.4f depthClose=%.4f smClose=%.4f\n", validAgree, depthCloseFrac,
           smCloseFrac);

    EXPECT_GT(cpuValid, 0u);
    EXPECT_GT(validAgree, 0.99) << "validity agreement too low after raw filtering";
    EXPECT_GT(depthCloseFrac, 0.99) << "inverse-depth agreement too low after raw filtering";
    EXPECT_GT(smCloseFrac, 0.99) << "smoothed inverse-depth agreement too low";
}
