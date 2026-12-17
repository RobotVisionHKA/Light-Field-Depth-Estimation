// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#pragma once
//
// A single microlens of the plenoptic sensor grid. Host-side value type, mirrored
// from the CPU reference (LfDepthEstimation/src/MicroLens.h).
//
// NOTE: the CPU MicroLens also carries Eigen projection members
// (image_center_undist, lens_center_undist, lens_center_proj) used only by the
// camera-model / central-perspective-projection paths. They are intentionally
// omitted here and will be added when that phase is ported (avoids an Eigen
// dependency before it is needed). createGrid()/defineMlMaps() use only the fields
// below.
//
class MicroLens {
public:
    MicroLens(unsigned int idx, unsigned int lensType, float centerX, float centerY)
        : idx(idx), lensType(lensType), centerX(centerX), centerY(centerY) {}

    unsigned int idx;
    unsigned int lensType;
    float centerX;
    float centerY;
};
