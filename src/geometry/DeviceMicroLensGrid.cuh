// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#ifndef DEVICE_MICRO_LENS_GRID_CUH
#define DEVICE_MICRO_LENS_GRID_CUH

#include <vector>

#include "cuda/CudaBuffer.cuh"
#include "geometry/MicroLensGrid.h"

//
// GPU-native (flat / Struct-of-Arrays) view of the microlens grid geometry. The host
// MicroLensGrid builds the maps; DeviceMicroLensGrid uploads them to device buffers
// for use in kernels. This is the geometry counterpart of the host AoS -> device SoA
// bridge described in the architecture notes.
//

/** @brief Plain-old-data view passed by value into kernels (raw device pointers). */
struct GridDeviceData {
    const int* mapMlId = nullptr;                 ///< covering lens id per pixel, or -1
    const int* mapMlType = nullptr;               ///< covering lens type per pixel, or -1
    const unsigned char* mapValidMlPixel = nullptr;  ///< 1 if pixel is within a lens validity radius
    const int* mapNextMlId = nullptr;             ///< nearest lens id per pixel

    const float* lensCenterX = nullptr;           ///< per-lens center x (nMicroLenses)
    const float* lensCenterY = nullptr;           ///< per-lens center y
    const int* lensType = nullptr;                ///< per-lens type

    // Camera model 3.0 only (nullptr otherwise): per-lens undistorted centers, see
    // PlenopticModel30::setMlGrid. Indexed by lens id like lensCenterX/Y.
    const float* imageCenterUndistX = nullptr;
    const float* imageCenterUndistY = nullptr;
    const float* lensCenterUndistX = nullptr;
    const float* lensCenterUndistY = nullptr;

    float lensValidityRadius_2 = 0.0f;  ///< squared lens validity radius (for stereo search trimming)
    float lensDiameter = 0.0f;          ///< microlens diameter (pixels)
    float lensValidityRadius = 0.0f;    ///< valid-pixel radius around lens center (pixels)
    float lensTypeVDepthMin[3] = {0, 0, 0};  ///< per-lens-type virtual-depth range (focus synthesis)
    float lensTypeVDepthMax[3] = {0, 0, 0};

    int width = 0;
    int height = 0;
    int nMicroLenses = 0;
};

class DeviceMicroLensGrid {
public:
    /** @brief Upload the host grid's maps and per-lens arrays to device buffers. */
    explicit DeviceMicroLensGrid(const MicroLensGrid& host) {
        width_ = host.width;
        height_ = host.height;
        nMicroLenses_ = host.nMicroLenses;
        lensValidityRadius_2_ = host.lensValidityRadius_2;
        lensDiameter_ = host.lensDiameter;
        lensValidityRadius_ = host.lensValidityRadius;
        for (int i = 0; i < 3; ++i) {
            lensTypeVDepthMin_[i] = host.lensType[i].vDepthMin;
            lensTypeVDepthMax_[i] = host.lensType[i].vDepthMax;
        }

        mapMlId_.upload(host.mapMlId);
        mapMlType_.upload(host.mapMlType);
        mapValidMlPixel_.upload(host.mapValidMlPixel);
        mapNextMlId_.upload(host.mapNextMlId);

        std::vector<float> cx(host.mlLensList.size());
        std::vector<float> cy(host.mlLensList.size());
        std::vector<int> lt(host.mlLensList.size());
        for (std::size_t i = 0; i < host.mlLensList.size(); ++i) {
            cx[i] = host.mlLensList[i].centerX;
            cy[i] = host.mlLensList[i].centerY;
            lt[i] = (int)host.mlLensList[i].lensType;
        }
        lensCenterX_.upload(cx);
        lensCenterY_.upload(cy);
        lensType_.upload(lt);
    }

    /** @brief Upload the per-lens undistorted centers of a camera model (model 3.0 path). */
    void setUndistortedCenters(const std::vector<float>& imageX, const std::vector<float>& imageY,
                               const std::vector<float>& lensX, const std::vector<float>& lensY) {
        imageCenterUndistX_.upload(imageX);
        imageCenterUndistY_.upload(imageY);
        lensCenterUndistX_.upload(lensX);
        lensCenterUndistY_.upload(lensY);
        hasUndistortedCenters_ = true;
    }
    bool hasUndistortedCenters() const { return hasUndistortedCenters_; }

    /** @brief POD view for passing to kernels. */
    GridDeviceData view() const {
        GridDeviceData d;
        d.mapMlId = mapMlId_.data();
        d.mapMlType = mapMlType_.data();
        d.mapValidMlPixel = mapValidMlPixel_.data();
        d.mapNextMlId = mapNextMlId_.data();
        d.lensCenterX = lensCenterX_.data();
        d.lensCenterY = lensCenterY_.data();
        d.lensType = lensType_.data();
        if (hasUndistortedCenters_) {
            d.imageCenterUndistX = imageCenterUndistX_.data();
            d.imageCenterUndistY = imageCenterUndistY_.data();
            d.lensCenterUndistX = lensCenterUndistX_.data();
            d.lensCenterUndistY = lensCenterUndistY_.data();
        }
        d.lensValidityRadius_2 = lensValidityRadius_2_;
        d.lensDiameter = lensDiameter_;
        d.lensValidityRadius = lensValidityRadius_;
        for (int i = 0; i < 3; ++i) {
            d.lensTypeVDepthMin[i] = lensTypeVDepthMin_[i];
            d.lensTypeVDepthMax[i] = lensTypeVDepthMax_[i];
        }
        d.width = width_;
        d.height = height_;
        d.nMicroLenses = nMicroLenses_;
        return d;
    }

    // download helpers (for verification round-trips)
    std::vector<int> downloadMapMlId() const { return mapMlId_.download(); }
    std::vector<int> downloadMapMlType() const { return mapMlType_.download(); }
    std::vector<unsigned char> downloadMapValidMlPixel() const { return mapValidMlPixel_.download(); }
    std::vector<int> downloadMapNextMlId() const { return mapNextMlId_.download(); }

    int width() const { return width_; }
    int height() const { return height_; }
    int nMicroLenses() const { return nMicroLenses_; }

private:
    int width_ = 0;
    int height_ = 0;
    int nMicroLenses_ = 0;
    float lensValidityRadius_2_ = 0.0f;
    float lensDiameter_ = 0.0f;
    float lensValidityRadius_ = 0.0f;
    float lensTypeVDepthMin_[3] = {0, 0, 0};
    float lensTypeVDepthMax_[3] = {0, 0, 0};

    CudaBuffer<int> mapMlId_;
    CudaBuffer<int> mapMlType_;
    CudaBuffer<unsigned char> mapValidMlPixel_;
    CudaBuffer<int> mapNextMlId_;
    CudaBuffer<float> lensCenterX_;
    CudaBuffer<float> lensCenterY_;
    CudaBuffer<int> lensType_;
    CudaBuffer<float> imageCenterUndistX_;
    CudaBuffer<float> imageCenterUndistY_;
    CudaBuffer<float> lensCenterUndistX_;
    CudaBuffer<float> lensCenterUndistY_;
    bool hasUndistortedCenters_ = false;
};

#endif  // DEVICE_MICRO_LENS_GRID_CUH
