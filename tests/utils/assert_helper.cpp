// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel

# pragma once

#include <fstream>
#include <vector>
#include <iterator>
#include <filesystem>
#include <iostream>
#include <cmath>
#include <cstddef>

/**
 * @brief Result of comparing two arrays element-wise within a tolerance.
 */
struct ArrayCompareResult {
    double maxAbsDiff = 0.0;   ///< largest |a-b| seen
    std::size_t numCompared = 0; ///< number of elements compared
    std::size_t numOverTol = 0;  ///< how many exceeded the tolerance
    bool allWithinTol() const { return numOverTol == 0; }
};

/**
 * @brief Compare the INTERIOR (excluding a `border`-pixel frame) of two row-major
 *        WxH float images within absolute+relative tolerance.
 *
 * The interior-only comparison matches the CPU reference's gradient, which writes
 * only interior pixels and leaves the 1-pixel border indeterminate.
 *
 * @param a,b      images to compare (size >= width*height)
 * @param width,height image dimensions
 * @param border   number of border pixels to skip on each side (e.g. 1 for gradient)
 * @param absEps,relEps tolerances; an element passes if |a-b| <= absEps + relEps*|b|
 */
inline ArrayCompareResult compareArrayInterior(const float* a, const float* b, int width,
                                               int height, int border, double absEps,
                                               double relEps) {
    ArrayCompareResult r;
    for (int y = border; y < height - border; ++y) {
        for (int x = border; x < width - border; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * width + x;
            const double diff = std::abs(static_cast<double>(a[idx]) - static_cast<double>(b[idx]));
            const double tol = absEps + relEps * std::abs(static_cast<double>(b[idx]));
            r.maxAbsDiff = std::max(r.maxAbsDiff, diff);
            ++r.numCompared;
            if (diff > tol) ++r.numOverTol;
        }
    }
    return r;
}

bool compareFiles(const std::string& file1, const std::string& file2) {
    std::ifstream f1(file1, std::ios::binary);
    std::ifstream f2(file2, std::ios::binary);

    if (!f1 || !f2) {
        std::cerr << "Error opening files: " << file1 << " or " << file2 << std::endl;
        return false;
    }

    std::vector<char> buffer1((std::istreambuf_iterator<char>(f1)), std::istreambuf_iterator<char>());
    std::vector<char> buffer2((std::istreambuf_iterator<char>(f2)), std::istreambuf_iterator<char>());

    return buffer1 == buffer2;
}