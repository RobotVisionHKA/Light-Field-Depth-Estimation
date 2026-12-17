// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
// Smoke test for calling CudaDepthEstimation from an external program.
//
// Always: constructs the estimator, uploads a synthetic ramp image, runs the gradient
// kernel on the device, and checks the result — this proves the installed headers,
// host link, and RDC device link all work from a plain C++ consumer.
//
// Optionally: pass <calibration.xml> <image> to also run the full estimate() pipeline
// on a real plenoptic image.
#include <algorithm>
#include <cmath>
#include <cstdio>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "core/LfDepthEstimation.h"

int main(int argc, char** argv) {
    const int width = 256;
    const int height = 192;
    LfDepthEstimation estimator(width, height);

    // Horizontal ramp I(x,y) = x: the central-difference kernel must produce
    // gradientX == 1 and gradientY == 0 everywhere in the interior.
    cv::Mat ramp(height, width, CV_8UC1);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            ramp.at<unsigned char>(y, x) = static_cast<unsigned char>(x);

    if (!estimator.loadImage(ramp)) {
        std::fprintf(stderr, "FAIL: loadImage rejected the ramp image\n");
        return 1;
    }
    estimator.computeGradient();

    const std::vector<float> gx = estimator.gradientX();
    const std::vector<float> gy = estimator.gradientY();
    const int center = width / 2 + (height / 2) * width;
    if (std::fabs(gx[center] - 1.0f) > 1e-5f || std::fabs(gy[center]) > 1e-5f) {
        std::fprintf(stderr, "FAIL: gradient at center = (%f, %f), expected (1, 0)\n",
                     gx[center], gy[center]);
        return 1;
    }
    std::printf("gradient kernel OK (gx=%.3f, gy=%.3f)\n", gx[center], gy[center]);

    if (argc == 3) {
        const cv::Mat image = cv::imread(argv[2], cv::IMREAD_GRAYSCALE);
        if (image.empty()) {
            std::fprintf(stderr, "FAIL: could not read image %s\n", argv[2]);
            return 1;
        }
        LfDepthEstimation full(image.cols, image.rows);
        if (!full.setGeometry(argv[1])) {
            std::fprintf(stderr, "FAIL: setGeometry(%s)\n", argv[1]);
            return 1;
        }
        if (!full.loadImage(image)) {
            std::fprintf(stderr, "FAIL: loadImage(%s)\n", argv[2]);
            return 1;
        }
        full.computeGradient();
        if (!full.estimate()) {
            std::fprintf(stderr, "FAIL: estimate()\n");
            return 1;
        }
        const std::vector<unsigned char> valid = full.cpIsValid();
        const std::size_t nValid = std::count_if(valid.begin(), valid.end(),
                                                 [](unsigned char v) { return v != 0; });
        if (nValid == 0) {
            std::fprintf(stderr, "FAIL: estimate() produced no valid CP pixels\n");
            return 1;
        }
        std::printf("full pipeline OK (%zu / %zu valid CP pixels, %dx%d out)\n",
                    nValid, valid.size(), full.widthOut(), full.heightOut());
    }

    std::printf("PASS\n");
    return 0;
}
