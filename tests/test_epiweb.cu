// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
//
// Verification: the ported EpiPolarWeb must reproduce the CPU reference's
// epipolar-line web (CSR-flattened) and the device upload must round-trip it. Ground
// truth is a real CPU dump; see tests/fixtures/README.md. Skips if absent.
//

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include "utils/DumpBuffer.h"
#include "geometry/MicroLensGrid.h"
#include "geometry/EpiPolarWeb.h"
#include "geometry/DeviceEpiPolarWeb.cuh"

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
    for (const char* f : {"epiweb_ringOffsets.dmp", "epiweb_epx.dmp", "epiweb_epy.dmp",
                          "epiweb_baseLineDist.dmp"}) {
        if (!std::filesystem::exists(fixture(f))) return false;
    }
    return true;
}
}  // namespace

TEST(EpiPolarWeb, MatchesCpuReference) {
    if (!ready()) {
        GTEST_SKIP() << "Calibration XML or epiweb dumps not found; regenerate with "
                        "tests/fixtures/regenerate.sh.";
    }

    const std::vector<int> refRingOffsets = dump::readBuffer<int>(fixture("epiweb_ringOffsets.dmp"));
    const std::vector<double> refEpx = dump::readBuffer<double>(fixture("epiweb_epx.dmp"));
    const std::vector<double> refEpy = dump::readBuffer<double>(fixture("epiweb_epy.dmp"));
    const std::vector<double> refBld = dump::readBuffer<double>(fixture("epiweb_baseLineDist.dmp"));

    // The web depends only on grid lensDiameter/rotation; build the grid to get them.
    // (Image dimensions only affect grid maps, not the web; any valid size works.)
    MicroLensGrid grid;
    ASSERT_TRUE(grid.readInGrid(CDE_CALIB_XML, 4016, 2688));

    EpiPolarWeb web;
    web.build(grid.lensDiameter, grid.rotation, grid.isRotationOnGrid(), /*useModel_3_0=*/false);

    // NOTE on the CPU reference: defineEpiPolarLines() reads the member useModel_3_0
    // BEFORE it is assigned (LfDepthEstimation.cpp:190 vs :200), i.e. uninitialized
    // (UB). In the dumped run it evaluated truthy, so the model-3.0 inverse-line
    // doubling block ran and the CPU web has exactly 2x the intended lines: each
    // intended line L plus its exact negation -L. The inverse lines are meant only for
    // the plenoptic 3.0 model; with no camera model the intended web is the non-doubled
    // set, which is what this port generates (useModel_3_0=false).
    //
    // So we verify the line SET (not ring grouping, which is FP-fragile): the port's
    // lines, together with their negations, must reproduce the CPU's doubled set.
    ASSERT_EQ((int)refEpx.size() % 2, 0);
    EXPECT_EQ(web.numLines() * 2, (int)refEpx.size())
        << "port should generate half the CPU's (UB-)doubled line count";

    // Set membership with tolerance (positional comparison is fragile because near-equal
    // baselines across rings sort differently after ~1e-7 FMA shifts). Each port line and
    // its negation must be present in the CPU set. Directions are unit vectors distinct by
    // >1e-3 within a baseline band, so the tolerances below cannot cause false matches.
    const double bldTol = 1e-2;  // baselines up to ~1167; relative FMA drift well under this
    const double dirTol = 1e-4;
    auto inCpu = [&](double bld, double ex, double ey) {
        for (std::size_t j = 0; j < refBld.size(); ++j) {
            if (std::abs(refBld[j] - bld) < bldTol && std::abs(refEpx[j] - ex) < dirTol &&
                std::abs(refEpy[j] - ey) < dirTol)
                return true;
        }
        return false;
    };

    int missing = 0;
    for (int i = 0; i < web.numLines(); ++i) {
        if (!inCpu(web.baseLineDist[i], web.epx[i], web.epy[i]) ||
            !inCpu(web.baseLineDist[i], -web.epx[i], -web.epy[i])) {
            ++missing;
        }
    }
    EXPECT_EQ(missing, 0) << missing << " of " << web.numLines()
                          << " port lines (or their negations) not found in the CPU set";

    // Device CSR upload must round-trip the structure.
    DeviceEpiPolarWeb dweb(web);
    EXPECT_EQ(dweb.numRings(), web.numRings());
    EXPECT_EQ(dweb.numLines(), web.numLines());
}
