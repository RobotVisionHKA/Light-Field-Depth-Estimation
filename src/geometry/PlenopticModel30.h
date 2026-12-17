// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#pragma once
//
// Plenoptic camera model, version 3.0 — host port of the parts of the CPU reference's
// PlenopticModel (LfDepthEstimation/src/cameraModels/PlenopticModel.{h,cpp}) that the
// depth pipeline uses when a camera model is given:
//
//   readModel_v3_0       parse a CameraModel.xml tagged
//                        <CalibrationModel version="3.0">Plenoptic</CalibrationModel>
//   setMlGrid            scaleCpToRaw + undistMicroLenses (per-lens undistorted centers)
//   undistortRawImage    the per-pixel remap table (the remap itself runs in core/, which
//                        owns OpenCV; this library stays OpenCV-free)
//
// Only version 3.0 is ported. The CPU's 1.0 / 2.0 readers and their *_withModel pipeline
// branches are not: readModel() rejects any other version, exactly where the CPU would
// fall back to a different code path.
//
// Arithmetic mirrors the CPU statement by statement, including its float/double mix
// (distortion coefficients, bL0 and B are double; coordinates are float), so the
// undistorted centers and the remap table match the CPU dumps bit for bit.
//
#include <string>
#include <vector>

class MicroLensGrid;

class PlenopticModel30 {
public:
    /**
     * @brief Parse a version-3.0 plenoptic camera model.
     * @return false if the file cannot be read, is not a Plenoptic model, is not version 3.0,
     *         or misses a required field (the CPU's bValidData == false).
     */
    bool readModel(const std::string& path);

    /**
     * @brief Bind to a raw-image microlens grid: derive scaleCpToRaw from the raw vs model
     *        image size and compute the undistorted image / lens centers of every lens.
     *        Mirrors PlenopticModel::setMlGrid + undistMicroLenses.
     */
    void setMlGrid(const MicroLensGrid& grid);

    /**
     * @brief Build the raw-image undistortion remap table (width*height, row-major), as
     *        PlenopticModel::undistortRawImage does before its cv::remap. With
     *        MicroLensCenterAdjustment off the CPU copies the image unchanged; then this
     *        returns false and leaves the maps empty.
     */
    bool buildUndistortMaps(const MicroLensGrid& grid, std::vector<float>& mapX,
                            std::vector<float>& mapY) const;

    // ---- model parameters (names follow the CPU) ----
    bool valid = false;
    int imSize_pixel[2] = {0, 0};
    double pixelSize_mm = 0;
    double principalPoint_pixel[2] = {0, 0};
    double focalLengthPixel_mm = 0;
    double bL0_mm = 0;
    double B_mm = 0;
    double radialDist_mm[3] = {0, 0, 0};
    double tangentDist_mm[2] = {0, 0};
    bool mlCenterAdjustment = false;

    /// raw pixels per model pixel (the model is written on the half-resolution raster).
    int scaleCpToRaw = -1;

    // ---- per-lens undistorted centers, indexed like MicroLensGrid::mlLensList ----
    std::vector<float> imageCenterUndistX, imageCenterUndistY;
    std::vector<float> lensCenterUndistX, lensCenterUndistY;
};
