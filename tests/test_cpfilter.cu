// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
//
// Verification: central-perspective filtering (removeOutliersDepthMapCp ->
// fillHolesDepthMapCp -> regularizeDepthMapCp -> fillDepthMapCp) on the device, chained
// on top of stereo (3c) + raw filtering (4) + projection (5), vs the CPU reference's
// CP-filtered depth map. Ground truth: CPU dump with CDE_DUMP_STAGE=cpfiltered. Skips if
// absent. Budgets account for float/branch divergence propagated through the pipeline and
// the documented CPU widthOut/heightOut bug in removeOutliersDepthMapCp.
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
                          "cpf_isValid.dmp", "cpf_invVirtualDepthSmoothed.dmp"}) {
        if (!std::filesystem::exists(fixture(f))) return false;
    }
    return true;
}
}  // namespace

TEST(CpFilter, MatchesCpuReference) {
    if (!ready()) {
        GTEST_SKIP() << "Calibration XML or CP-filtered dumps not found; regenerate with "
                        "CDE_DUMP_STAGE=cpfiltered (see tests/fixtures/README.md).";
    }

    dump::Header h;
    const std::vector<float> image = dump::readBuffer<float>(fixture("image.dmp"), h);
    const int width = h.width, height = h.height;
    const std::vector<float> gradX = dump::readBuffer<float>(fixture("gradientX.dmp"));
    const std::vector<float> gradY = dump::readBuffer<float>(fixture("gradientY.dmp"));
    const std::vector<float> absG2 = dump::readBuffer<float>(fixture("absGradient_2.dmp"));

    dump::Header hc;
    const std::vector<unsigned char> refValid = dump::readBuffer<unsigned char>(fixture("cpf_isValid.dmp"), hc);
    const int widthOut = hc.width, heightOut = hc.height;
    const std::vector<float> refIvdSm = dump::readBuffer<float>(fixture("cpf_invVirtualDepthSmoothed.dmp"));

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

    // Phases 3c + 4.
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

    // Central-perspective projection + filtering.
    DeviceDepthMap cp(widthOut, heightOut);
    lfde::launchSetDepthMapCp(dm.view(), cp.view(), dgrid.view());
    lfde::launchRemoveOutliersCp(cp.view());
    lfde::launchFillHolesCp(cp.view());
    lfde::launchRegularizeCp(cp.view());
    lfde::launchFillDepthMapCp(cp.view());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::vector<unsigned char> gpuValid = cp.downloadIsValid();
    const std::vector<float> gpuIvdSm = cp.downloadInvVirtualDepthSmoothed();

    const std::size_t n = refValid.size();
    std::size_t cpuValid = 0, gpuValidCnt = 0, disagree = 0, bothValid = 0, smClose = 0;
    const double relTol = 5e-2;
    for (std::size_t i = 0; i < n; ++i) {
        const bool cv = refValid[i] != 0, gv = gpuValid[i] != 0;
        cpuValid += cv;
        gpuValidCnt += gv;
        if (cv != gv) ++disagree;
        if (cv && gv) {
            ++bothValid;
            if (std::abs((double)gpuIvdSm[i] - refIvdSm[i]) / std::max(1e-6, std::abs((double)refIvdSm[i])) < relTol)
                ++smClose;
        }
    }
    printf("[cpfilter] cpuValid=%zu gpuValid=%zu disagree=%zu bothValid=%zu smClose=%zu\n", cpuValid,
           gpuValidCnt, disagree, bothValid, smClose);
    const double validAgree = cpuValid > 0 ? 1.0 - (double)disagree / (double)cpuValid : 1.0;
    const double smCloseFrac = bothValid > 0 ? (double)smClose / (double)bothValid : 1.0;
    printf("[cpfilter] validAgree=%.4f smClose=%.4f\n", validAgree, smCloseFrac);

    EXPECT_GT(cpuValid, 0u);
    // Slightly looser than earlier stages: dense fill (radius 35) + the CPU's documented
    // bottom-edge OOB bug add a few more divergent pixels, but the bulk must agree.
    EXPECT_GT(validAgree, 0.98) << "CP-filtered validity agreement too low";
    EXPECT_GT(smCloseFrac, 0.98) << "CP-filtered smoothed-depth agreement too low";
}
