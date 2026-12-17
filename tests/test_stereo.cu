// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
//
// Verification: the CUDA estimateVirtualDepth/doStereo kernel vs the CPU
// reference's raw inverse-virtual-depth map. Ground truth is a real CPU dump produced
// with CDE_DUMP_STAGE=rawdepth; see tests/fixtures/README.md. Skips if absent.
//
// IMPORTANT: the CPU dump was computed with the UB-doubled epipolar web (see the
// cpu-usemodel-ub note). To compare the stereo KERNEL apples-to-apples we feed it the
// same web the CPU used, i.e. build EpiPolarWeb with useModel_3_0=true.
//
// Float-heavy with branch thresholds, so CPU (x86/FMA) and CUDA diverge on a minority
// of pixels (a different match wins near a threshold). We therefore use agreement
// budgets, not bit-exactness.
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
                          "raw_isValid.dmp", "raw_invVirtualDepth.dmp"}) {
        if (!std::filesystem::exists(fixture(f))) return false;
    }
    return true;
}
}  // namespace

TEST(StereoEstimate, MatchesCpuReference) {
    if (!ready()) {
        GTEST_SKIP() << "Calibration XML or raw-depth dumps not found; regenerate with "
                        "CDE_DUMP_STAGE=rawdepth (see tests/fixtures/README.md).";
    }

    dump::Header h;
    const std::vector<float> image = dump::readBuffer<float>(fixture("image.dmp"), h);
    const int width = h.width, height = h.height;
    const std::vector<float> gradX = dump::readBuffer<float>(fixture("gradientX.dmp"));
    const std::vector<float> gradY = dump::readBuffer<float>(fixture("gradientY.dmp"));
    const std::vector<float> absG2 = dump::readBuffer<float>(fixture("absGradient_2.dmp"));

    const std::vector<unsigned char> refValid = dump::readBuffer<unsigned char>(fixture("raw_isValid.dmp"));
    const std::vector<float> refIvd = dump::readBuffer<float>(fixture("raw_invVirtualDepth.dmp"));

    // Geometry + epipolar web (doubled, matching the CPU's actual computation).
    MicroLensGrid grid;
    ASSERT_TRUE(grid.readInGrid(CDE_CALIB_XML, width, height));
    grid.defineMlMaps();
    DeviceMicroLensGrid dgrid(grid);

    EpiPolarWeb web;
    web.build(grid.lensDiameter, grid.rotation, grid.isRotationOnGrid(), /*useModel_3_0=*/true);
    DeviceEpiPolarWeb dweb(web);

    // Upload image + gradients.
    CudaBuffer<float> dImg, dGx, dGy, dAg2;
    dImg.upload(image);
    dGx.upload(gradX);
    dGy.upload(gradY);
    dAg2.upload(absG2);

    DeviceDepthMap out(width, height);  // zero-initialized

    lfde::StereoInputs in;
    in.image = dImg.data();
    in.gradientX = dGx.data();
    in.gradientY = dGy.data();
    in.absGradient2 = dAg2.data();
    in.grid = dgrid.view();
    in.web = dweb.view();
    in.doSubPixelStereo = true;
    in.allowOnlySubPixelAccuracy = true;

    lfde::launchEstimateVirtualDepth(in, out.view());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::vector<unsigned char> gpuValid = out.downloadIsValid();
    DepthMapDeviceData v = out.view();
    std::vector<float> gpuIvd(static_cast<std::size_t>(width) * height);
    ASSERT_EQ(cudaMemcpy(gpuIvd.data(), v.invVirtualDepth, gpuIvd.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    // ---- agreement statistics ----
    const std::size_t n = refValid.size();
    std::size_t cpuValidCnt = 0, gpuValidCnt = 0, bothValid = 0, validDisagree = 0;
    std::size_t depthClose = 0;
    const double relTol = 5e-2;  // 5% relative inverse-depth tolerance
    for (std::size_t i = 0; i < n; ++i) {
        const bool cv = refValid[i] != 0;
        const bool gv = gpuValid[i] != 0;
        cpuValidCnt += cv;
        gpuValidCnt += gv;
        if (cv != gv) ++validDisagree;
        if (cv && gv) {
            ++bothValid;
            const double a = gpuIvd[i], b = refIvd[i];
            const double rel = std::abs(a - b) / std::max(1e-6, std::abs(b));
            if (rel < relTol) ++depthClose;
        }
    }

    printf("[stereo] cpuValid=%zu gpuValid=%zu bothValid=%zu disagree=%zu depthClose=%zu\n",
           cpuValidCnt, gpuValidCnt, bothValid, validDisagree, depthClose);
    const double validAgreeFrac =
        cpuValidCnt > 0 ? 1.0 - (double)validDisagree / (double)cpuValidCnt : 1.0;
    const double depthCloseFrac = bothValid > 0 ? (double)depthClose / (double)bothValid : 1.0;
    printf("[stereo] valid-agreement=%.4f depth-close=%.4f\n", validAgreeFrac, depthCloseFrac);

    // Budgets calibrated from the observed match (validity bit-identical; ~17/465k
    // pixels diverge in depth from FP/branch effects at thresholds). Tight enough to
    // catch a real regression, with margin for floating-point platform differences.
    EXPECT_GT(cpuValidCnt, 0u);
    EXPECT_GT(validAgreeFrac, 0.999) << "validity agreement too low";
    EXPECT_GT(depthCloseFrac, 0.999) << "inverse-depth agreement (where both valid) too low";
}
