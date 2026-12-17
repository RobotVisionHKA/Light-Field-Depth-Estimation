// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#define _USE_MATH_DEFINES

#include "MicroLensGrid.h"

#include <cmath>
#include <cstdio>

#include <pugixml.hpp>

#include "Settings/Settings.h"  // ML_BOARDER, enablePrintDebugInfo

bool MicroLensGrid::readInGrid(const std::string& sMicroLensGridDataPath, int rawImWidth,
                               int rawImHeight, bool doRotationOnGrid) {
    if (enablePrintDebugInfo) printf("Read in micro lens grid...\n");

    width = rawImWidth;
    height = rawImHeight;
    imCenter[0] = ((float)width) / 2.0f - 0.5f;
    // The image center for y should be defined the same way as x, but per the CPU
    // reference it otherwise does not match the Raytrix software.
    imCenter[1] = ((float)height) / 2.0f - 0.5f;

    this->rotationOnGrid = doRotationOnGrid;

    pugi::xml_document doc;
    if (!doc.load_file(sMicroLensGridDataPath.c_str())) {
        printf("Could not open %s.\n", sMicroLensGridDataPath.c_str());
        return false;
    }

    pugi::xml_node rayCalibData = doc.child("RayCalibData");
    if (!rayCalibData) {
        printf("Xml-file has no node named RayCalibData.\n");
        return false;
    }

    // grid offset
    pugi::xml_node offsetNode = rayCalibData.child("offset");
    offset[0] = offsetNode.child("x").text().as_float();
    offset[1] = offsetNode.child("y").text().as_float();

    // micro lens diameter
    lensDiameter = rayCalibData.child("diameter").text().as_float();

    // rotation angle
    rotation = rayCalibData.child("rotation").text().as_float();

    // lens border (from settings, not the XML)
    lensBorder = ML_BOARDER;

    lensValidityRadius = lensDiameter * 0.5f - lensBorder;
    lensValidityRadius_2 = lensValidityRadius * lensValidityRadius;

    // total covering plane
    totalCoveringPlane = rayCalibData.child("tcp").text().as_float();

    // grid base vectors
    pugi::xml_node lensBaseXNode = rayCalibData.child("lens_base_x");
    lensBaseX[0] = lensBaseXNode.child("x").text().as_float();
    lensBaseX[1] = lensBaseXNode.child("y").text().as_float();

    pugi::xml_node lensBaseYNode = rayCalibData.child("lens_base_y");
    lensBaseY[0] = lensBaseYNode.child("x").text().as_float();
    lensBaseY[1] = lensBaseYNode.child("y").text().as_float();

    pugi::xml_node subGridNode = rayCalibData.child("sub_grid_base");
    subGridBase[0] = subGridNode.child("x").text().as_float();
    subGridBase[1] = subGridNode.child("y").text().as_float();

    // lens types
    pugi::xml_node lensTypeNode = rayCalibData.child("lens_type");
    for (int i = 0; i < 3; i++) {
        int id = lensTypeNode.attribute("id").as_int();
        pugi::xml_node offsetN = lensTypeNode.child("offset");
        lensType[id].offset[0] = offsetN.child("x").text().as_float();
        lensType[id].offset[1] = offsetN.child("y").text().as_float();

        pugi::xml_node depthRangeN = lensTypeNode.child("depth_range");
        lensType[id].vDepthMin = depthRangeN.child("min").text().as_float();
        lensType[id].vDepthMax = depthRangeN.child("max").text().as_float();

        lensTypeNode = lensTypeNode.next_sibling("lens_type");
    }

    // grid offset in OpenCV coordinates
    offsetOpenCV[0] = offset[0] + imCenter[0];
    offsetOpenCV[1] = -offset[1] + imCenter[1];

    validGridData = true;

    createGrid(this->rotationOnGrid);

    if (enablePrintDebugInfo) printf("done.\n");
    return true;
}

void MicroLensGrid::createGrid(bool doRotationOnGrid) {
    // We allow micro lens centers to lie outside the sensor region.
    float xImMin = -imCenter[0] - offset[0] - lensDiameter / 2.0f;
    float xImMax = imCenter[0] - offset[0] + lensDiameter / 2.0f;

    float yImMin = -imCenter[1] - offset[1] - lensDiameter / 2.0f;
    float yImMax = imCenter[1] - offset[1] + lensDiameter / 2.0f;

    // lens grid margins
    int xLensMinGrid1 = ceil(xImMin / lensDiameter);
    int xLensMaxGrid1 = xImMax / lensDiameter;

    int yLensMinGrid1 = ceil(yImMin / (2.0f * lensBaseY[1] * lensDiameter));
    int yLensMaxGrid1 = yImMax / (2.0f * lensBaseY[1] * lensDiameter);

    int xLensMinGrid2 = ceil(xImMin / lensDiameter - lensBaseY[0] - 1.0f);
    int xLensMaxGrid2 = xImMax / lensDiameter - lensBaseY[0] - 1.0f;

    int yLensMinGrid2 = ceil(yImMin / (2.0f * lensBaseY[1] * lensDiameter) - 0.5f);
    int yLensMaxGrid2 = yImMax / (2.0f * lensBaseY[1] * lensDiameter) - 0.5f;

    nMicroLenses = (xLensMaxGrid1 - xLensMinGrid1 + 1) * (yLensMaxGrid1 - yLensMinGrid1 + 1);
    nMicroLenses += (xLensMaxGrid2 - xLensMinGrid2 + 1) * (yLensMaxGrid2 - yLensMinGrid2 + 1);

    mlLensList.clear();
    mlLensList.reserve(nMicroLenses);

    int lensTypeVal;
    float centerX, centerY;
    float centerXTmp = 0, centerYTmp = 0;
    float cosAlpha = 0, sinAlpha = 0;

    if (doRotationOnGrid) {
        cosAlpha = cos(this->rotation);
        sinAlpha = sin(this->rotation);
    }

    for (int x = xLensMinGrid1; x <= xLensMaxGrid1; x++) {
        lensTypeVal = x % 3;
        if (lensTypeVal < 0) lensTypeVal += 3;

        if (doRotationOnGrid) centerXTmp = (float)x * lensDiameter;
        else centerX = offsetOpenCV[0] + (float)x * lensDiameter;

        for (int y = yLensMinGrid1; y <= yLensMaxGrid1; y++) {
            if (doRotationOnGrid) {
                centerYTmp = (float)y * lensDiameter * 2.0f * lensBaseY[1];
                centerX = offsetOpenCV[0] + (centerXTmp * cosAlpha - centerYTmp * sinAlpha);
                centerY = offsetOpenCV[1] - (centerXTmp * sinAlpha + centerYTmp * cosAlpha);
            } else {
                centerY = offsetOpenCV[1] - (float)y * lensDiameter * 2.0f * lensBaseY[1];
            }
            mlLensList.emplace_back((unsigned int)mlLensList.size(), (unsigned int)lensTypeVal,
                                    centerX, centerY);
        }
    }

    for (int x = xLensMinGrid2; x <= xLensMaxGrid2; x++) {
        lensTypeVal = x % 3;
        if (lensTypeVal < 0) lensTypeVal += 3;

        if (doRotationOnGrid) centerXTmp = ((float)x + 1.0f + lensBaseY[0]) * lensDiameter;
        else centerX = offsetOpenCV[0] + ((float)x + 1.0f + lensBaseY[0]) * lensDiameter;

        for (int y = yLensMinGrid2; y <= yLensMaxGrid2; y++) {
            if (doRotationOnGrid) {
                centerYTmp = (((float)y * 2.0f + 1.0f) * lensBaseY[1]) * lensDiameter;
                centerX = offsetOpenCV[0] + (centerXTmp * cosAlpha - centerYTmp * sinAlpha);
                centerY = offsetOpenCV[1] - (centerXTmp * sinAlpha + centerYTmp * cosAlpha);
            } else {
                centerY = offsetOpenCV[1] - (((float)y * 2.0f + 1.0f) * lensBaseY[1]) * lensDiameter;
            }
            mlLensList.emplace_back((unsigned int)mlLensList.size(), (unsigned int)lensTypeVal,
                                    centerX, centerY);
        }
    }
}

void MicroLensGrid::defineMlMaps() {
    const int n = width * height;
    mapMlId.assign(n, -1);
    mapMlType.assign(n, -1);
    mapValidMlPixel.assign(n, 0);
    mapNextMlId.assign(n, -1);

    // First pass: mark pixels within each lens' validity radius.
    for (std::size_t i = 0; i < mlLensList.size(); i++) {
        const double centerX = mlLensList[i].centerX;
        const double centerY = mlLensList[i].centerY;
        const int lensTypeVal = (int)mlLensList[i].lensType;

        for (int y = (int)ceil(centerY - lensValidityRadius); y <= centerY + lensValidityRadius; y++) {
            if (y < 0 || y >= height) continue;
            const double y_2 = (y - centerY) * (y - centerY);
            for (int x = (int)ceil(centerX - sqrt(lensValidityRadius_2 - y_2));
                 (x - centerX) * (x - centerX) <= lensValidityRadius_2 - y_2; x++) {
                if (x < 0 || x >= width) continue;
                const int idx = x + y * width;
                mapMlId[idx] = (int)i;
                mapMlType[idx] = lensTypeVal;
                mapValidMlPixel[idx] = 1;
                mapNextMlId[idx] = (int)i;
            }
        }
    }

    // Second pass: for pixels not under any lens, find the nearest lens center by
    // expanding-ring search over neighbours that ARE under a lens (mirrors the CPU
    // mapNextMl computation, pointer arithmetic replaced by integer ids).
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            const int idx = x + y * width;
            if (mapNextMlId[idx] != -1) continue;

            float dist_2 = -1;
            for (int d = 1;; d++) {
                for (int dx = -d; dx <= d; dx++) {
                    if (x + dx < 0) continue;
                    if (x + dx >= width) break;
                    for (int dy = -d; dy <= d; dy++) {
                        if (dx != -d && dx != d && dy != -d && dy != d) continue;  // ring only
                        if (y + dy < 0) continue;
                        if (y + dy >= height) break;

                        const int nIdx = idx + dx + dy * width;
                        const int nLens = mapMlId[nIdx];
                        if (nLens != -1) {
                            const float cx = mlLensList[nLens].centerX;
                            const float cy = mlLensList[nLens].centerY;
                            const float d2 = (cx - x) * (cx - x) + (cy - y) * (cy - y);
                            if (d2 < dist_2 || dist_2 < 0) {
                                mapNextMlId[idx] = nLens;
                                dist_2 = d2;
                            }
                        }
                    }
                }
                if (mapNextMlId[idx] != -1) break;
            }
        }
    }
}
