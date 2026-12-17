// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#pragma once
//
// Plenoptic microlens grid geometry, mirrored from the CPU reference
// (LfDepthEstimation/src/MicroLensGrid.{h,cpp}). HOST code: it parses the XML
// calibration, builds the hexagonal lens grid, and rasterizes per-pixel lookup maps.
// The maps are then flattened to device buffers (see DeviceMicroLensGrid).
//
// Modernization vs the CPU original:
//  - std::vector instead of raw new[]/delete[] (RAII).
//  - The per-pixel lens lookup uses integer lens ids (mapMlId / mapNextMlId) rather
//    than MicroLens* pointers, so the maps flatten directly to device arrays.
//  - Debug/visualization helpers (debugPlotMlGrid/Type, alignImageToGrid) are omitted
//    for now; port them later if needed. The XML parse and grid math are verbatim.
//
#include <string>
#include <vector>

#include "MicroLens.h"

struct LensTypeStruct {
    float offset[2];
    float vDepthMin;
    float vDepthMax;
};

class MicroLensGrid {
public:
    MicroLensGrid() = default;

    /** @brief Parse the XML calibration and build the lens grid. */
    bool readInGrid(const std::string& sMicroLensGridDataPath, int rawImWidth, int rawImHeight,
                    bool doRotationOnGrid = true);

    /** @brief Rasterize per-pixel lookup maps (mapMlId/Type/ValidMlPixel/NextMlId). */
    void defineMlMaps();

    bool isRotationOnGrid() const { return rotationOnGrid; }

    // ---- calibration / geometry (read from XML) ----
    bool validGridData = false;

    int width = 0;
    int height = 0;
    float imCenter[2] = {0, 0};

    float offset[2] = {0, 0};        ///< grid offset from image center (pixels)
    float offsetOpenCV[2] = {0, 0};  ///< offset in OpenCV image coordinates
    float lensDiameter = 0;          ///< microlens diameter (pixels)
    float rotation = 0;              ///< grid rotation angle (radians)
    float lensBorder = 0;            ///< border around microlens (pixels)
    float lensValidityRadius = 0;    ///< valid-pixel radius around lens center (pixels)
    float lensValidityRadius_2 = 0;  ///< squared validity radius
    float totalCoveringPlane = 0;    ///< distance of total covering plane (virtual depths)
    float lensBaseX[2] = {0, 0};     ///< grid base vectors (in lens diameters)
    float lensBaseY[2] = {0, 0};
    float subGridBase[2] = {0, 0};
    LensTypeStruct lensType[3] = {};

    int nMicroLenses = 0;
    std::vector<MicroLens> mlLensList;

    // ---- per-pixel lookup maps (row-major, width*height) ----
    std::vector<int> mapMlId;             ///< id of covering lens, or -1
    std::vector<int> mapMlType;           ///< lens type (0/1/2) of covering lens, or -1
    std::vector<unsigned char> mapValidMlPixel;  ///< 1 if pixel is within a lens validity radius
    std::vector<int> mapNextMlId;         ///< id of nearest lens (covering, or nearest for gaps)

private:
    void createGrid(bool doRotationOnGrid);

    bool rotationOnGrid = true;
};
