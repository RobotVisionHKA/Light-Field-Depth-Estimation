// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
//
// Verification (and full end-to-end): totally-focused image synthesis on the
// device, chained on top of the ENTIRE pipeline (stereo -> raw filter -> projection ->
// CP filter -> synthesis), vs the CPU reference's focused image. Ground truth: CPU dump
// with CDE_DUMP_STAGE=tf. Skips if absent.
//
// The output is an 8-bit intensity, the end of a long float chain, so we compare with a
// small per-pixel tolerance and an agreement budget.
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
#include "core/SetCpKernels.cuh"
#include "core/CpFilterKernels.cuh"
#include "core/TfKernels.cuh"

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
                          "tf_focus.dmp"}) {
        if (!std::filesystem::exists(fixture(f))) return false;
    }
    return true;
}
}  // namespace

TEST(TotallyFocused, MatchesCpuReferenceEndToEnd) {
    if (!ready()) {
        GTEST_SKIP() << "Calibration XML or tf dump not found; regenerate with "
                        "CDE_DUMP_STAGE=tf (see tests/fixtures/README.md).";
    }

    dump::Header h;
    const std::vector<float> image = dump::readBuffer<float>(fixture("image.dmp"), h);
    const int width = h.width, height = h.height;
    const std::vector<float> gradX = dump::readBuffer<float>(fixture("gradientX.dmp"));
    const std::vector<float> gradY = dump::readBuffer<float>(fixture("gradientY.dmp"));
    const std::vector<float> absG2 = dump::readBuffer<float>(fixture("absGradient_2.dmp"));

    dump::Header hf;
    const std::vector<unsigned char> refFocus = dump::readBuffer<unsigned char>(fixture("tf_focus.dmp"), hf);
    const int widthOut = hf.width, heightOut = hf.height;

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

    // Full pipeline: 3c -> 4 -> 5 -> 6.
    DeviceDepthMap dm(width, height);
    lfde::StereoInputs in;
    in.image = dImg.data();
    in.gradientX = dGx.data();
    in.gradientY = dGy.data();
    in.absGradient2 = dAg2.data();
    in.grid = dgrid.view();
    in.web = dweb.view();
    lfde::launchEstimateVirtualDepth(in, dm.view());
    {
        DeviceDepthMap snap(width, height);
        snap.copyFrom(dm);
        lfde::launchRemoveOutliersRaw(snap.view(), dm.view());
        CudaBuffer<int> integral(static_cast<std::size_t>(width) * height);
        lfde::launchBuildValidityIntegralRaw(dm.view(), integral.data());
        DeviceDepthMap snap2(width, height);
        snap2.copyFrom(dm);
        lfde::launchFillHolesRaw(snap2.view(), dm.view(), integral.data(),
                                 dgrid.view().mapValidMlPixel, dAg2.data());
        lfde::launchSetSmoothedRaw(dm.view());
    }
    DeviceDepthMap cp(widthOut, heightOut);
    lfde::launchSetDepthMapCp(dm.view(), cp.view(), dgrid.view());
    lfde::launchRemoveOutliersCp(cp.view());
    lfde::launchFillHolesCp(cp.view());
    lfde::launchRegularizeCp(cp.view());
    lfde::launchFillDepthMapCp(cp.view());

    // Synthesis.
    CudaBuffer<unsigned char> dFocus(static_cast<std::size_t>(widthOut) * heightOut);
    dFocus.memset(0);
    lfde::launchSetTotallyFocusedImage(cp.view(), dgrid.view(), dweb.view(), dImg.data(),
                                       dFocus.data());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const std::vector<unsigned char> gpuFocus = dFocus.download();

    ASSERT_EQ(gpuFocus.size(), refFocus.size());
    const std::size_t n = refFocus.size();
    std::size_t exact = 0, within2 = 0;
    double sumAbsDiff = 0;
    int maxDiff = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const int d = std::abs((int)gpuFocus[i] - (int)refFocus[i]);
        if (d == 0) ++exact;
        if (d <= 2) ++within2;
        sumAbsDiff += d;
        if (d > maxDiff) maxDiff = d;
    }
    const double exactFrac = (double)exact / (double)n;
    const double within2Frac = (double)within2 / (double)n;
    printf("[tf] n=%zu exact=%.4f within2=%.4f meanAbsDiff=%.4f maxDiff=%d\n", n, exactFrac,
           within2Frac, sumAbsDiff / n, maxDiff);

    // End of a long float chain feeding an 8-bit intensity: the bulk must match within a
    // couple of levels; a small minority diverge (branch/FP divergence upstream).
    EXPECT_GT(within2Frac, 0.97) << "focused-image agreement (|diff|<=2) too low";
    EXPECT_GT(exactFrac, 0.80) << "focused-image exact agreement too low";
}
