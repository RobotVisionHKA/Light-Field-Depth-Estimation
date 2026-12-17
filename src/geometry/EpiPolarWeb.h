// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#pragma once
//
// Builds the epipolar-line "web" used by stereo matching: rings of EpiPolarLines
// sorted ascending by baseline distance. Host port of
// LfDepthEstimation::defineEpiPolarLines() (LfDepthEstimation.cpp), driven by the
// microlens grid geometry.
//
// The ragged web (rings of varying size) is flattened to a CSR-style layout for the
// device: a flat array of lines plus per-ring offsets. Stereo traverses rings
// shortest-baseline first, which the offsets preserve.
//
#include <vector>

#include "EpiPolarLine.h"

class EpiPolarWeb {
public:
    /**
     * @brief Build the sorted ring web.
     * @param lensDiameter   microlens diameter (pixels)
     * @param rotation       grid rotation (radians)
     * @param rotationOnGrid  whether epipolar directions are rotated with the grid
     * @param useModel_3_0   if true, also append inverse epipolar lines per ring
     */
    void build(float lensDiameter, double rotation, bool rotationOnGrid, bool useModel_3_0 = false);

    /// rings[r] = the epipolar lines at the r-th (ascending) baseline distance.
    std::vector<std::vector<EpiPolarLine>> rings;

    // ---- CSR flattening (filled by flatten(), valid after build()) ----
    std::vector<int> ringOffsets;       ///< size nRings+1; ring r spans [ringOffsets[r], ringOffsets[r+1])
    std::vector<double> epx;            ///< flat direction x per line
    std::vector<double> epy;            ///< flat direction y per line
    std::vector<double> baseLineDist;   ///< flat baseline distance per line
    std::vector<double> minVirtualDepth;///< flat min virtual depth per line

    int numRings() const { return static_cast<int>(rings.size()); }
    int numLines() const { return static_cast<int>(epx.size()); }

private:
    void flatten();
};
