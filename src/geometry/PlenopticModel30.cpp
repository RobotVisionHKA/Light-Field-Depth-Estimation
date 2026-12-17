// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "PlenopticModel30.h"

#include <cstdio>
#include <cstring>

#include <pugixml.hpp>

#include "MicroLensGrid.h"

namespace {
// boost::lexical_cast<double> in the CPU; strtod gives the same double for these fields.
bool readDouble(const pugi::xml_node& node, double& out) {
    if (node.empty()) return false;
    out = node.text().as_double();
    return true;
}
}  // namespace

bool PlenopticModel30::readModel(const std::string& path) {
    valid = false;
    pugi::xml_document doc;
    if (doc.load_file(path.c_str()).status != pugi::status_ok) {
        printf("PlenopticModel30: cannot read %s\n", path.c_str());
        return false;
    }
    const pugi::xml_node root = doc.child("Root");
    const pugi::xml_node model = root.child("CalibrationModel");
    if (model.empty() || std::strcmp(model.child_value(), "Plenoptic") != 0) {
        printf("PlenopticModel30: %s is not a Plenoptic camera model\n", path.c_str());
        return false;
    }
    // CPU: int vers = attribute("version").as_float()*10;
    const int vers = (int)(model.attribute("version").as_float() * 10);
    if (vers != 30) {
        printf("PlenopticModel30: %s has model version %.1f; only 3.0 is ported to the GPU "
               "(tag it <CalibrationModel version=\"3.0\">Plenoptic</CalibrationModel>)\n",
               path.c_str(), vers / 10.0);
        return false;
    }

    double v;
    const pugi::xml_node imSize = root.child("ImageSize");
    if (!readDouble(imSize.child("Width"), v) || !(v > 0)) return false;
    imSize_pixel[0] = (int)(unsigned)v;
    if (!readDouble(imSize.child("Height"), v) || !(v > 0)) return false;
    imSize_pixel[1] = (int)(unsigned)v;

    if (!readDouble(root.child("PixelSize"), v) || !(v > 0)) return false;
    pixelSize_mm = v;

    const pugi::xml_node pp = root.child("PrincipalPoint");
    if (!readDouble(pp.child("x"), principalPoint_pixel[0])) return false;
    if (!readDouble(pp.child("y"), principalPoint_pixel[1])) return false;

    if (!readDouble(root.child("FocalLength"), v) || !(v > 0)) return false;
    focalLengthPixel_mm = v;
    if (!readDouble(root.child("MainLensMlaDistance"), v) || !(v > 0)) return false;
    bL0_mm = v;
    if (!readDouble(root.child("SensorMlaDistance"), v) || !(v > 0)) return false;
    B_mm = v;

    // Radial: A0, A1, A2 in order; a missing later term is zero (as the CPU sets it).
    const pugi::xml_node rad = root.child("RadialDistortion");
    radialDist_mm[0] = radialDist_mm[1] = radialDist_mm[2] = 0;
    if (readDouble(rad.child("A0"), radialDist_mm[0]))
        if (readDouble(rad.child("A1"), radialDist_mm[1]))
            readDouble(rad.child("A2"), radialDist_mm[2]);

    // Tangential: optional as a block, but B0 and B1 both required when present. (The CPU
    // leaves the coefficients uninitialised when the block is absent; zero is the sane read.)
    tangentDist_mm[0] = tangentDist_mm[1] = 0;
    const pugi::xml_node tan = root.child("TangentialDistortion");
    if (!tan.empty()) {
        if (!readDouble(tan.child("B0"), tangentDist_mm[0])) return false;
        if (!readDouble(tan.child("B1"), tangentDist_mm[1])) return false;
    }

    const pugi::xml_node adj = root.child("MicroLensCenterAdjustment");
    mlCenterAdjustment = !adj.empty() && std::strcmp(adj.child_value(), "true") == 0;

    valid = true;
    return true;
}

void PlenopticModel30::setMlGrid(const MicroLensGrid& grid) {
    const int scale_width = grid.width / imSize_pixel[0];
    const int scale_height = grid.height / imSize_pixel[1];
    scaleCpToRaw = scale_width >= scale_height ? scale_width : scale_height;

    // --- undistMicroLenses (PlenopticModel.cpp), float/double exactly as the CPU:
    // c_raw is an Eigen::Vector2f, sPixel a double that Eigen narrows to float when it
    // scales a Vector2f; the fixed-point iteration runs its polynomial in double and stores
    // back into the float vector.
    const double* a = radialDist_mm;
    const double* b = tangentDist_mm;
    const float c_raw0 = (float)((principalPoint_pixel[0] + 0.5f) * scaleCpToRaw - 0.5f);
    const float c_raw1 = (float)((principalPoint_pixel[1] + 0.5f) * scaleCpToRaw - 0.5f);
    const double sPixel = pixelSize_mm / scaleCpToRaw;
    const float sPixelF = (float)sPixel;
    const double bL0 = bL0_mm;
    const double B = B_mm;

    const std::size_t n = grid.mlLensList.size();
    imageCenterUndistX.resize(n);
    imageCenterUndistY.resize(n);
    lensCenterUndistX.resize(n);
    lensCenterUndistY.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const MicroLens& ml = grid.mlLensList[i];
        float cu0 = (ml.centerX - c_raw0) * sPixelF;
        float cu1 = (ml.centerY - c_raw1) * sPixelF;
        const float cd0 = cu0, cd1 = cu1;
        for (int it = 0; it < 10; it++) {
            const double r_2 = (double)(cu0 * cu0 + cu1 * cu1);
            const double r_4 = r_2 * r_2;
            const double r_6 = r_4 * r_2;
            const double delta_rad = a[0] * r_2 + a[1] * r_4 + a[2] * r_6;
            const double delta_x_rad = delta_rad * cu0;
            const double delta_y_rad = delta_rad * cu1;
            const double delta_x_tan = b[0] * (r_2 + 2 * cu0 * cu0) + 2 * b[1] * cu0 * cu1;
            const double delta_y_tan = b[1] * (r_2 + 2 * cu1 * cu1) + 2 * b[0] * cu0 * cu1;
            cu0 = (float)(cd0 - delta_x_rad - delta_x_tan);
            cu1 = (float)(cd1 - delta_y_rad - delta_y_tan);
        }
        imageCenterUndistX[i] = cu0 / sPixelF + c_raw0;
        imageCenterUndistY[i] = cu1 / sPixelF + c_raw1;
        if (mlCenterAdjustment) {
            const float bL0F = (float)bL0, bL0BF = (float)(bL0 + B);
            lensCenterUndistX[i] = cu0 / sPixelF * bL0F / bL0BF + c_raw0;
            lensCenterUndistY[i] = cu1 / sPixelF * bL0F / bL0BF + c_raw1;
        } else {
            lensCenterUndistX[i] = imageCenterUndistX[i];
            lensCenterUndistY[i] = imageCenterUndistY[i];
        }
    }
}

bool PlenopticModel30::buildUndistortMaps(const MicroLensGrid& grid, std::vector<float>& mapX,
                                          std::vector<float>& mapY) const {
    mapX.clear();
    mapY.clear();
    if (!mlCenterAdjustment) return false;  // CPU: rawImageIn.copyTo(rawImageOut)

    const int w = grid.width;
    const int h = grid.height;
    const float c_raw0 = (float)((principalPoint_pixel[0] + 0.5f) * scaleCpToRaw - 0.5f);
    const float c_raw1 = (float)((principalPoint_pixel[1] + 0.5f) * scaleCpToRaw - 0.5f);
    const float sPixel = (float)(pixelSize_mm / scaleCpToRaw);
    const float ml_rad_2 = grid.lensDiameter * grid.lensDiameter / 4.0f;

    mapX.assign(static_cast<std::size_t>(w) * h, 0.0f);
    mapY.assign(static_cast<std::size_t>(w) * h, 0.0f);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            const std::size_t o = static_cast<std::size_t>(x) + static_cast<std::size_t>(w) * y;
            const int id = grid.mapNextMlId[o];
            if (id < 0) {
                mapX[o] = -1;
                mapY[o] = -1;
                continue;
            }
            const MicroLens& ml = grid.mlLensList[id];
            const float xi = (float)x - ml.centerX;
            const float yi = (float)y - ml.centerY;

            const float x_u = xi + imageCenterUndistX[id];
            const float y_u = yi + imageCenterUndistY[id];
            float dist_2 = xi * xi + yi * yi;
            if (dist_2 > ml_rad_2) {
                mapX[o] = x;
                mapY[o] = y;
                continue;
            }

            const float x_undist = (x_u - c_raw0) * sPixel;
            const float y_undist = (y_u - c_raw1) * sPixel;

            const float r_2 = x_undist * x_undist + y_undist * y_undist;
            const float r_4 = r_2 * r_2;
            const float r_6 = r_4 * r_2;

            const float delta_rad = radialDist_mm[0] * r_2 + radialDist_mm[1] * r_4 +
                                    radialDist_mm[2] * r_6;
            const float delta_x_rad = delta_rad * x_undist;
            const float delta_y_rad = delta_rad * y_undist;

            const float delta_x_tan = tangentDist_mm[0] * (r_2 + 2 * x_undist * x_undist) +
                                      2 * tangentDist_mm[1] * x_undist * y_undist;
            const float delta_y_tan = tangentDist_mm[1] * (r_2 + 2 * y_undist * y_undist) +
                                      2 * tangentDist_mm[0] * x_undist * y_undist;

            float x_dist = x_undist + delta_x_rad + delta_x_tan;
            float y_dist = y_undist + delta_y_rad + delta_y_tan;

            x_dist = x_dist / sPixel + c_raw0;
            y_dist = y_dist / sPixel + c_raw1;

            dist_2 = (x_dist - ml.centerX) * (x_dist - ml.centerX) +
                     (y_dist - ml.centerY) * (y_dist - ml.centerY);
            if (dist_2 > ml_rad_2) {
                mapX[o] = x;
                mapY[o] = y;
                continue;
            }
            mapX[o] = x_dist;
            mapY[o] = y_dist;
        }
    return true;
}
