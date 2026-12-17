// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "LfDepthEstimation.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <optional>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "core/LfDepthEstimationKernels.cuh"
#include "core/StereoKernels.cuh"
#include "core/RawFilterKernels.cuh"
#include "core/SetCpKernels.cuh"
#include "core/CpFilterKernels.cuh"
#include "core/PushPullKernels.cuh"
#include "core/TfKernels.cuh"
#include "core/TfModelKernels.cuh"

namespace {
// Resolve + activate the requested CUDA device on the CONSTRUCTING thread so the device
// buffers in the initializer list below allocate on it. -1 leaves the current default device
// untouched (original single-GPU behaviour). An out-of-range index (or no driver) warns and
// falls back to device 0 / no-op. Returns the resolved device (-1 if left at the default).
int selectDevice(int requested) {
    if (requested < 0) return -1;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cerr << "LfDepthEstimation: no CUDA device available; ignoring device request "
                  << requested << "." << std::endl;
        return -1;
    }
    if (requested >= count) {
        std::cerr << "LfDepthEstimation: CUDA device " << requested << " out of range (have "
                  << count << "); using device 0." << std::endl;
        requested = 0;
    }
    gpuErrchk(cudaSetDevice(requested));
    return requested;
}
}  // namespace

LfDepthEstimation::LfDepthEstimation(int width, int height, int cudaDevice)
    : width_(width),
      height_(height),
      // Runs before the buffers below (member init order) so they allocate on the chosen GPU.
      cudaDevice_(selectDevice(cudaDevice)),
      d_imageU8_(static_cast<std::size_t>(width) * height),
      d_image_(static_cast<std::size_t>(width) * height),
      d_imageColorU8_(static_cast<std::size_t>(width) * height),
      d_imageColor_(static_cast<std::size_t>(width) * height),
      d_gradientX_(static_cast<std::size_t>(width) * height),
      d_gradientY_(static_cast<std::size_t>(width) * height),
      d_absGradient2_(static_cast<std::size_t>(width) * height) {}

void LfDepthEstimation::bindDevice() const {
    if (cudaDevice_ >= 0) gpuErrchk(cudaSetDevice(cudaDevice_));
}

void LfDepthEstimation::setResolutionDivider(float divider) {
    if (hasGeometry_) {
        std::cerr << "LfDepthEstimation::setResolutionDivider: called after setGeometry(); "
                     "ignored (the output buffers are already sized)." << std::endl;
        return;
    }
    if (divider < 1.0f) {
        std::cerr << "LfDepthEstimation::setResolutionDivider: divider " << divider
                  << " < 1; clamping to 1." << std::endl;
        divider = 1.0f;
    }
    resDiv_ = divider;
}

bool LfDepthEstimation::setGeometry(const std::string& calibXml, bool doubleWeb) {
    bindDevice();
    if (!grid_.readInGrid(calibXml, width_, height_)) {
        std::cerr << "LfDepthEstimation::setGeometry: failed to read calibration " << calibXml
                  << std::endl;
        return false;
    }
    grid_.defineMlMaps();

    // CP dimensions: raw / resolution divider, rounded up. At the default divider 2 this is
    // exactly the CPU's (width/DEPTH_IM_RES_DIV, +1 if odd).
    widthOut_ = (int)std::ceil(width_ / resDiv_);
    heightOut_ = (int)std::ceil(height_ / resDiv_);

    web_.build(grid_.lensDiameter, grid_.rotation, grid_.isRotationOnGrid(), doubleWeb);

    dGrid_ = std::make_unique<DeviceMicroLensGrid>(grid_);
    dWeb_ = std::make_unique<DeviceEpiPolarWeb>(web_);

    rawMap_.allocate(width_, height_, 1.0f);  // raw map is at full sensor resolution
    cpMap_.allocate(widthOut_, heightOut_, resDiv_);
    focusImage_.allocate(static_cast<std::size_t>(widthOut_) * heightOut_);
    focusImageColor_.allocate(static_cast<std::size_t>(widthOut_) * heightOut_);

    hasGeometry_ = true;
    return true;
}

bool LfDepthEstimation::setCameraModel(const std::string& cameraModelXml,
                                       bool useCentralPerspectiveProjection,
                                       float positionProjectionPlane) {
    bindDevice();
    if (!hasGeometry_) {
        std::cerr << "LfDepthEstimation::setCameraModel: call setGeometry() first." << std::endl;
        return false;
    }
    if (!hostModel_.readModel(cameraModelXml)) return false;
    hostModel_.setMlGrid(grid_);
    if ((float)hostModel_.scaleCpToRaw != resDiv_) {
        // The CPU sizes the CP image with DEPTH_IM_RES_DIV but projects with scaleCpToRaw;
        // they must agree or the depth map lands in the wrong cells.
        std::cerr << "LfDepthEstimation::setCameraModel: camera model raster is 1/"
                  << hostModel_.scaleCpToRaw << " of the raw image but the resolution divider is "
                  << resDiv_ << "." << std::endl;
        return false;
    }
    dGrid_->setUndistortedCenters(hostModel_.imageCenterUndistX, hostModel_.imageCenterUndistY,
                                  hostModel_.lensCenterUndistX, hostModel_.lensCenterUndistY);

    std::vector<float> mapX, mapY;
    undistortRaw_ = hostModel_.buildUndistortMaps(grid_, mapX, mapY);
    if (undistortRaw_) {
        const cv::Mat mx(height_, width_, CV_32F, mapX.data());
        const cv::Mat my(height_, width_, CV_32F, mapY.data());
        // Fixed-point tables: cv::remap with float maps converts them the same way per call
        // (cvRound(x * INTER_TAB_SIZE)), so this is the CPU's result, just cheaper per frame.
        cv::convertMaps(mx, my, undistMap1_, undistMap2_, CV_16SC2, false);
    }

    model_ = CameraModelDeviceData{};
    model_.enabled = true;
    model_.useProj = useCentralPerspectiveProjection;
    model_.posProjPlane = positionProjectionPlane;
    model_.principalPointX = hostModel_.principalPoint_pixel[0];
    model_.principalPointY = hostModel_.principalPoint_pixel[1];
    model_.pixelSize_mm = hostModel_.pixelSize_mm;
    model_.bL0_mm = hostModel_.bL0_mm;
    model_.B_mm = hostModel_.B_mm;
    for (int i = 0; i < 3; ++i) model_.radialDist_mm[i] = hostModel_.radialDist_mm[i];
    for (int i = 0; i < 2; ++i) model_.tangentDist_mm[i] = hostModel_.tangentDist_mm[i];
    model_.mlCenterAdjustment = hostModel_.mlCenterAdjustment;
    model_.scaleCpToRaw = hostModel_.scaleCpToRaw;
    model_.imSizeX = hostModel_.imSize_pixel[0];
    model_.imSizeY = hostModel_.imSize_pixel[1];
    return true;
}

void LfDepthEstimation::undistortRawImage(const cv::Mat& in, cv::Mat& out) const {
    if (!undistortRaw_) {
        in.copyTo(out);
        return;
    }
    cv::remap(in, out, undistMap1_, undistMap2_, cv::INTER_LINEAR);
}

bool LfDepthEstimation::loadImage(const cv::Mat& imageIn, bool alreadyUndistorted) {
    bindDevice();
    cv::Mat undistorted;
    if (model_.enabled && !alreadyUndistorted) undistortRawImage(imageIn, undistorted);
    const cv::Mat& image = undistorted.empty() ? imageIn : undistorted;
    if (image.cols != width_ || image.rows != height_) {
        std::cerr << "LfDepthEstimation::loadImage: image has wrong dimensions ("
                  << image.cols << "x" << image.rows << ", expected " << width_ << "x" << height_
                  << ")." << std::endl;
        return false;
    }
    if (image.channels() != 1 || image.depth() != CV_8U) {
        std::cerr << "LfDepthEstimation::loadImage: only 8-bit single-channel images are supported."
                  << std::endl;
        return false;
    }

    // Upload the raw 8-bit bytes and convert to float on the GPU — far cheaper than a single-threaded
    // host uchar->float loop over a freshly-allocated 43 MB float vector.
    const std::size_t n = static_cast<std::size_t>(width_) * height_;
    d_imageU8_.upload(image.data);  // image is CV_8UC1 & contiguous; d_imageU8_ sized n
    lfde::launchConvertU8ToFloat(d_imageU8_.data(), d_image_.data(), static_cast<int>(n));
    imageLoaded_ = true;
    return true;
}

bool LfDepthEstimation::loadImageColor(const cv::Mat& bgrImageIn, bool alreadyUndistorted) {
    bindDevice();
    cv::Mat undistorted;
    if (model_.enabled && !alreadyUndistorted) undistortRawImage(bgrImageIn, undistorted);
    const cv::Mat& bgrImage = undistorted.empty() ? bgrImageIn : undistorted;
    if (bgrImage.cols != width_ || bgrImage.rows != height_) {
        std::cerr << "LfDepthEstimation::loadImageColor: image has wrong dimensions ("
                  << bgrImage.cols << "x" << bgrImage.rows << ", expected " << width_ << "x"
                  << height_ << ")." << std::endl;
        return false;
    }
    if (bgrImage.channels() != 3 || bgrImage.depth() != CV_8U) {
        std::cerr << "LfDepthEstimation::loadImageColor: requires CV_8UC3 (BGR8)." << std::endl;
        return false;
    }
    const std::size_t n = static_cast<std::size_t>(width_) * height_;
    d_imageColorU8_.upload(reinterpret_cast<const uchar3*>(bgrImage.data));
    lfde::launchConvertBgr8ToFloat3(d_imageColorU8_.data(), d_imageColor_.data(),
                                    static_cast<int>(n));
    colorImageLoaded_ = true;
    return true;
}

void LfDepthEstimation::uploadImageFloat(const std::vector<float>& floatImage) {
    bindDevice();
    d_image_.upload(floatImage);
    imageLoaded_ = true;
}

void LfDepthEstimation::computeGradient() {
    bindDevice();
    if (!imageLoaded_) {
        std::cerr << "LfDepthEstimation::computeGradient: no image loaded." << std::endl;
        return;
    }
    std::optional<ScopedCpuTimer> t;
    if (timer_) t.emplace(*timer_, "gradient");
    d_gradientX_.memset(0);
    d_gradientY_.memset(0);
    d_absGradient2_.memset(0);
    lfde::launchComputeGradient(d_image_.data(), d_gradientX_.data(), d_gradientY_.data(),
                                d_absGradient2_.data(), width_, height_);
    // Sync only this (compute) thread's per-thread default stream, not the whole device — a
    // device-wide sync would stall on the saver thread's in-flight downloads (see the pipeline note).
    gpuErrchk(cudaStreamSynchronize(cudaStreamPerThread));
}

bool LfDepthEstimation::estimate(bool smoothAfterFilling) {
    bindDevice();
    if (!hasGeometry_) {
        std::cerr << "LfDepthEstimation::estimate: geometry not set (call setGeometry)." << std::endl;
        return false;
    }
    if (!imageLoaded_) {
        std::cerr << "LfDepthEstimation::estimate: no image loaded." << std::endl;
        return false;
    }

    // Each phase below synchronizes internally (the launch wrappers call cudaStreamSynchronize),
    // so the wall-clock time of each scoped block captures the true per-phase cost — including the
    // host-side cudaMalloc/cudaFree of per-call scratch, which a CUDA-event timer would miss.
    auto phase = [&](const char* name) -> std::optional<ScopedCpuTimer> {
        if (timer_) return std::optional<ScopedCpuTimer>(std::in_place, *timer_, name);
        return std::nullopt;
    };

    // --- raw inverse-virtual-depth estimation ---
    {
        auto t = phase("rawDepth");
        rawMap_.zeroAll();
        lfde::StereoInputs in;
        in.image = d_image_.data();
        in.gradientX = d_gradientX_.data();
        in.gradientY = d_gradientY_.data();
        in.absGradient2 = d_absGradient2_.data();
        in.grid = dGrid_->view();
        in.web = dWeb_->view();
        in.model30 = model_.enabled;
        lfde::launchEstimateVirtualDepth(in, rawMap_.view(), maxRings_);
        if (timer_) gpuErrchk(cudaStreamSynchronize(cudaStreamPerThread));  // accurate per-phase attribution
    }

    // --- raw filtering: outlier removal + hole fill + smoothed ---
    {
        auto t = phase("rawFilter");
        DeviceDepthMap snap(width_, height_);
        snap.copyFrom(rawMap_);
        lfde::launchRemoveOutliersRaw(snap.view(), rawMap_.view());

        CudaBuffer<int> integral(static_cast<std::size_t>(width_) * height_);
        lfde::launchBuildValidityIntegralRaw(rawMap_.view(), integral.data());

        DeviceDepthMap snap2(width_, height_);
        snap2.copyFrom(rawMap_);
        lfde::launchFillHolesRaw(snap2.view(), rawMap_.view(), integral.data(),
                                 dGrid_->view().mapValidMlPixel, d_absGradient2_.data());
        lfde::launchSetSmoothedRaw(rawMap_.view());
    }

    // --- central-perspective projection ---
    {
        auto t = phase("setCp");
        cpMap_.zeroAll();
        lfde::launchSetDepthMapCp(rawMap_.view(), cpMap_.view(), dGrid_->view(), model_);
    }

    // --- CP filtering ---
    {
        auto t = phase("cpFilter");
        {
            auto s = phase("cp_outlier");
            lfde::launchRemoveOutliersCp(cpMap_.view(), outlierVarianceRemovalFac_,
                                         outlierRemovalFac_);
        }
        { auto s = phase("cp_fillHoles"); lfde::launchFillHolesCp(cpMap_.view()); }
        { auto s = phase("cp_regularize"); lfde::launchRegularizeCp(cpMap_.view()); }
        {
            auto s = phase("cp_fillDepth");
            for (int i = 0; i < fillIterations_ && fillMethod_ != FillMethod::None; ++i) {
                switch (fillMethod_) {
                    case FillMethod::PushPull: lfde::launchPushPullFill(cpMap_.view()); break;
                    case FillMethod::Radius:
                        if (fillRadius_ >= 1) lfde::launchFillDepthMapCp(cpMap_.view(), fillRadius_);
                        break;
                    case FillMethod::None: break;
                }
            }
        }
        if (smoothAfterFilling) {
            auto s = phase("cp_smooth");
            lfde::launchSmoothFilledDepthMap(cpMap_.view(), smoothRadius_);
        }
    }

    // --- totally-focused image synthesis ---
    {
        auto t = phase("synthesis");
        focusImage_.memset(0);
        if (model_.enabled)
            lfde::launchSetTotallyFocusedImageModel(cpMap_.view(), dGrid_->view(), dWeb_->view(),
                                                    model_, d_image_.data(), focusImage_.data());
        else
            lfde::launchSetTotallyFocusedImage(cpMap_.view(), dGrid_->view(), dWeb_->view(),
                                               d_image_.data(), focusImage_.data());
        if (colorImageLoaded_) {
            focusImageColor_.memset(0);
            if (model_.enabled)
                lfde::launchSetTotallyFocusedImageColorModel(cpMap_.view(), dGrid_->view(),
                                                             dWeb_->view(), model_,
                                                             d_imageColor_.data(),
                                                             focusImageColor_.data());
            else
                lfde::launchSetTotallyFocusedImageColor(cpMap_.view(), dGrid_->view(),
                                                        dWeb_->view(), d_imageColor_.data(),
                                                        focusImageColor_.data());
        }
    }
    // Per-thread sync: estimate() returns only once this thread's stream is idle, so the slot's
    // cpMap_/focusImage_ are fully written and safe for the saver thread to download.
    gpuErrchk(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

void LfDepthEstimation::downloadResults(unsigned char* isValid, float* ivdSmoothed,
                                        float* varSmoothed, unsigned char* focus) {
    bindDevice();
    const std::size_t nOut = static_cast<std::size_t>(widthOut_) * heightOut_;
    const DepthMapDeviceData cp = cpMap_.view();
    if (isValid)
        gpuErrchk(cudaMemcpyAsync(isValid, cp.isValid, nOut, cudaMemcpyDeviceToHost,
                                  cudaStreamPerThread));
    if (ivdSmoothed)
        gpuErrchk(cudaMemcpyAsync(ivdSmoothed, cp.invVirtualDepth_smoothed, nOut * sizeof(float),
                                  cudaMemcpyDeviceToHost, cudaStreamPerThread));
    if (varSmoothed)
        gpuErrchk(cudaMemcpyAsync(varSmoothed, cp.invVirtualDepthVar_smoothed, nOut * sizeof(float),
                                  cudaMemcpyDeviceToHost, cudaStreamPerThread));
    if (focus)
        gpuErrchk(cudaMemcpyAsync(focus, focusImage_.data(), nOut, cudaMemcpyDeviceToHost,
                                  cudaStreamPerThread));
    gpuErrchk(cudaStreamSynchronize(cudaStreamPerThread));
}

void LfDepthEstimation::downloadFocusColor(unsigned char* focusBgr) {
    if (!focusBgr) return;
    bindDevice();
    const std::size_t nOut = static_cast<std::size_t>(widthOut_) * heightOut_;
    gpuErrchk(cudaMemcpyAsync(focusBgr, focusImageColor_.data(), nOut * sizeof(uchar3),
                              cudaMemcpyDeviceToHost, cudaStreamPerThread));
    gpuErrchk(cudaStreamSynchronize(cudaStreamPerThread));
}

bool LfDepthEstimation::saveFocusImage(const std::string& path) const {
    bindDevice();
    if (focusImage_.empty()) {
        std::cerr << "LfDepthEstimation::saveFocusImage: no focus image (run estimate)." << std::endl;
        return false;
    }
    const std::vector<unsigned char> host = focusImage_.download();
    cv::Mat img(heightOut_, widthOut_, CV_8UC1);
    std::memcpy(img.data, host.data(), host.size());
    return cv::imwrite(path, img);
}
