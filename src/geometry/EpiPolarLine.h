// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#pragma once
//
// A single epipolar line direction + baseline, mirrored from the CPU reference
// (LfDepthEstimation/src/EpiPolarLine.{h,cpp}). Header-only host value type.
//
// The direction is normalized on construction (matching the CPU), and add() combines
// two lines as baseline-weighted vectors then renormalizes. Uses double throughout,
// exactly as the CPU.
//
#include <cmath>

struct EpiPolarLine {
    double epiLine[2];      ///< unit direction (x, y)
    double baseLineDist;    ///< baseline distance (pixels)
    double minVirtualDepth; ///< minimum virtual depth along this line

    EpiPolarLine() : epiLine{0.0, 0.0}, baseLineDist(0.0), minVirtualDepth(0.0) {}

    EpiPolarLine(double eplX, double eplY, double baseLineDist, float minVirtualDepth)
        : baseLineDist(baseLineDist), minVirtualDepth(minVirtualDepth) {
        epiLine[0] = eplX;
        epiLine[1] = eplY;
        const double vecLength_2 = epiLine[0] * epiLine[0] + epiLine[1] * epiLine[1];
        if (vecLength_2 != 1.0f) {
            const double vecLength = std::sqrt(vecLength_2);
            epiLine[0] /= vecLength;
            epiLine[1] /= vecLength;
        }
    }

    /** @brief Baseline-weighted vector sum of two lines, renormalized. */
    EpiPolarLine add(const EpiPolarLine& other) const {
        const double x_new = epiLine[0] * baseLineDist + other.epiLine[0] * other.baseLineDist;
        const double y_new = epiLine[1] * baseLineDist + other.epiLine[1] * other.baseLineDist;
        const double baseLineDist_new = std::sqrt(x_new * x_new + y_new * y_new);
        return EpiPolarLine(x_new, y_new, baseLineDist_new, 2.0f);
    }
};
