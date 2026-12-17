// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
// RawPreprocess (demosaic + flat-field) and loadDepthSettingsFile.
#include <gtest/gtest.h>

#include <cstdio>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <string>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "core/RawPreprocess.h"
#include "Settings/SettingsFile.h"

namespace fs = std::filesystem;

namespace {

// Uniform-colour scene as a BayerRG8 mosaic: red at (0,0), blue at (1,1).
cv::Mat mosaicRG(int w, int h, uchar r, uchar g, uchar b) {
    cv::Mat m(h, w, CV_8UC1);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            m.at<uchar>(y, x) = (y % 2 == 0) ? (x % 2 == 0 ? r : g) : (x % 2 == 0 ? g : b);
    return m;
}

fs::path tempDir() {
    fs::path d = fs::temp_directory_path() / ("cde_rawpre_" + std::to_string(::getpid()));
    fs::create_directories(d);
    return d;
}

}  // namespace

TEST(RawPreprocess, DemosaicsRGToBGR) {
    RawPreprocess pre("RG", "");
    ASSERT_TRUE(pre.demosaics());
    cv::Mat bgr;
    pre.apply(mosaicRG(16, 16, 200, 100, 50), bgr);
    ASSERT_EQ(bgr.type(), CV_8UC3);
    const cv::Vec3b c = bgr.at<cv::Vec3b>(8, 8);  // interior: no border effects
    EXPECT_EQ(c[0], 50);   // B
    EXPECT_EQ(c[1], 100);  // G
    EXPECT_EQ(c[2], 200);  // R
}

// RVF's RAW8 input names the pattern per frame: it overrides the constructor's "none".
TEST(RawPreprocess, PerFramePatternDemosaics) {
    RawPreprocess pre("none", "");
    ASSERT_FALSE(pre.demosaics());
    cv::Mat bgr;
    pre.apply(mosaicRG(16, 16, 200, 100, 50), bgr, RawPreprocess::cfaToOpenCv("RG"));
    const cv::Vec3b c = bgr.at<cv::Vec3b>(8, 8);
    EXPECT_EQ(c[0], 50);
    EXPECT_EQ(c[1], 100);
    EXPECT_EQ(c[2], 200);
    // "none" (a Mono8 stream): replicated grey, no demosaic.
    pre.apply(cv::Mat(4, 4, CV_8UC1, cv::Scalar(77)), bgr, RawPreprocess::cfaToOpenCv("none"));
    EXPECT_EQ(bgr.at<cv::Vec3b>(1, 1), cv::Vec3b(77, 77, 77));
}

TEST(RawPreprocess, PatternNames) {
    EXPECT_EQ(RawPreprocess::cfaToOpenCv("none"), -1);
    EXPECT_EQ(RawPreprocess::cfaToOpenCv("RG"), cv::COLOR_BayerBG2BGR);
    EXPECT_EQ(RawPreprocess::cfaToOpenCv("BG"), cv::COLOR_BayerRG2BGR);
    EXPECT_THROW(RawPreprocess::cfaToOpenCv("RGGB"), std::invalid_argument);
}

// The gain is target_c / W_c with target_c the brightest lit value of the channel: the
// vignetting is lifted, the exposure and the colour cast of the frame stay as they are.
TEST(RawPreprocess, FlatFieldLiftsVignettingAndKeepsExposure) {
    const fs::path dir = tempDir();
    // White image: a warm cast (B 100, G 150, R 200), one pixel vignetted to half of it and
    // one dark pixel (gap between micro images).
    cv::Mat white(8, 8, CV_8UC3, cv::Scalar(100, 150, 200));
    white.at<cv::Vec3b>(2, 2) = cv::Vec3b(50, 75, 100);
    white.at<cv::Vec3b>(3, 3) = cv::Vec3b(1, 1, 1);
    const std::string whitePath = (dir / "white.png").string();
    ASSERT_TRUE(cv::imwrite(whitePath, white));

    RawPreprocess pre("none", whitePath);
    ASSERT_FALSE(pre.demosaics());
    ASSERT_TRUE(pre.flatFields());
    cv::Mat out;
    // The white surface itself comes out flat at its brightest value, not at full scale.
    pre.apply(white, out);
    EXPECT_EQ(out.at<cv::Vec3b>(0, 0), cv::Vec3b(100, 150, 200));  // brightest: gain 1
    EXPECT_EQ(out.at<cv::Vec3b>(2, 2), cv::Vec3b(100, 150, 200));  // vignetted: gain 2
    EXPECT_EQ(out.at<cv::Vec3b>(3, 3), cv::Vec3b(1, 1, 1));        // unlit: left as it is
    // A frame at half the exposure stays at half the exposure.
    cv::Mat half;
    white.convertTo(half, CV_8UC3, 0.5);
    pre.apply(half, out);
    EXPECT_EQ(out.at<cv::Vec3b>(0, 0), cv::Vec3b(50, 75, 100));
    const cv::Vec3b c = out.at<cv::Vec3b>(2, 2);
    EXPECT_NEAR(c[0], 50, 2);  // 8-bit rounding of the halved input, doubled by the gain
    EXPECT_NEAR(c[1], 75, 2);
    EXPECT_NEAR(c[2], 100, 2);

    cv::Mat wrongSize(4, 4, CV_8UC3, cv::Scalar::all(10));
    EXPECT_THROW(pre.apply(wrongSize, out), std::runtime_error);
    fs::remove_all(dir);
}

TEST(SettingsFile, ReadsInputKeysAndDefaults) {
    const fs::path dir = tempDir();
    const fs::path yaml = dir / "s.yaml";
    std::ofstream(yaml) << "input:\n"
                           "   micro_lens_calibration_file_path: /a/mla.xml\n"
                           "   raw_processed_images_path: /a/raw\n"
                           "   bayer_pattern: RG\n"
                           "   flat_field_image_path: white.png\n"
                           "camera_model:\n"
                           "   use_camera_model: false\n"
                           "settings:\n"
                           "   fill_method: radius\n"
                           "   depth_image_resolution_divider: 1\n";
    const DepthSettingsFile s = loadDepthSettingsFile(yaml.string());
    EXPECT_EQ(s.calibXml, "/a/mla.xml");
    EXPECT_EQ(s.imagePath, "/a/raw");
    EXPECT_EQ(s.bayerPattern, "RG");
    EXPECT_EQ(s.flatFieldImage, (dir / "white.png").string());  // relative to the file
    EXPECT_EQ(s.fillMethod, FillMethod::Radius);
    EXPECT_FLOAT_EQ(s.resDiv, 1.0f);
    EXPECT_EQ(s.fillRadius, 17);     // default without a camera model
    EXPECT_EQ(s.maxRings, -1);       // default
    EXPECT_FALSE(s.useCameraModel);

    EXPECT_THROW(loadDepthSettingsFile((dir / "missing.yaml").string()), std::runtime_error);
    fs::remove_all(dir);
}
