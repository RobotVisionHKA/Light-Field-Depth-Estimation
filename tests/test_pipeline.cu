// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
//
// End-to-end test through the host orchestrator API. Exercises the consolidated
// LfDepthEstimation::estimate() (gradient -> stereo -> raw filter -> projection -> CP
// filter -> synthesis) rather than orchestrating the launches by hand, and compares the
// resulting totally-focused image to the CPU dump. Skips if fixtures/calibration absent.
//

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "utils/DumpBuffer.h"
#include "core/LfDepthEstimation.h"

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
    for (const char* f : {"image.dmp", "tf_focus.dmp"}) {
        if (!std::filesystem::exists(fixture(f))) return false;
    }
    return true;
}
}  // namespace

TEST(Pipeline, EndToEndThroughOrchestrator) {
    if (!ready()) {
        GTEST_SKIP() << "Calibration XML or fixtures not found; regenerate with "
                        "CDE_DUMP_STAGE=tf (see tests/fixtures/README.md).";
    }

    dump::Header h;
    const std::vector<float> image = dump::readBuffer<float>(fixture("image.dmp"), h);
    const int width = h.width, height = h.height;

    dump::Header hf;
    const std::vector<unsigned char> refFocus = dump::readBuffer<unsigned char>(fixture("tf_focus.dmp"), hf);

    LfDepthEstimation est(width, height);
    ASSERT_TRUE(est.setGeometry(CDE_CALIB_XML));  // doubled web by default (matches CPU)
    est.uploadImageFloat(image);
    est.computeGradient();
    ASSERT_TRUE(est.estimate());

    ASSERT_EQ(est.widthOut(), hf.width);
    ASSERT_EQ(est.heightOut(), hf.height);

    const std::vector<unsigned char> gpuFocus = est.focusImage();
    ASSERT_EQ(gpuFocus.size(), refFocus.size());

    const std::size_t n = refFocus.size();
    std::size_t exact = 0, within2 = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const int d = std::abs((int)gpuFocus[i] - (int)refFocus[i]);
        if (d == 0) ++exact;
        if (d <= 2) ++within2;
    }
    const double exactFrac = (double)exact / (double)n;
    const double within2Frac = (double)within2 / (double)n;
    printf("[pipeline] exact=%.4f within2=%.4f\n", exactFrac, within2Frac);

    EXPECT_GT(within2Frac, 0.97) << "end-to-end focused-image agreement too low";
    EXPECT_GT(exactFrac, 0.80) << "end-to-end exact agreement too low";
}
