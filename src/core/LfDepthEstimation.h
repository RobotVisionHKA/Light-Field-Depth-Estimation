// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#pragma once
//
// Host-side orchestrator for the CUDA light-field depth-estimation pipeline.
//
// Mirrors the CPU reference (LfDepthEstimation/src/LfDepthEstimation.{h,cpp}) at the
// *algorithm/module level*: same stage decomposition and call sequence. It does NOT
// mirror the CPU memory layout — device compute uses GPU-native Struct-of-Arrays buffers,
// bridged to host AoS only for staging/verification.
//
// End-to-end flow (no camera model):
//   setGeometry(calibXml) -> loadImage()/computeGradient() -> estimate()
//   then access the central-perspective depth map and totally-focused image.
//
// The pipeline is non-templated float (matching the CPU, which casts pixels to float
// immediately); color / 16-bit input is not yet handled.
//
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "Settings/SettingsConstants.h"  // DEPTH_IM_RES_DIV (default resolution divider)
#include "cuda/CudaBuffer.cuh"
#include "dataTypes/DeviceDepthMap.cuh"
#include "geometry/DeviceCameraModel.cuh"
#include "geometry/EpiPolarWeb.h"
#include "geometry/PlenopticModel30.h"
#include "geometry/MicroLensGrid.h"
#include "geometry/DeviceMicroLensGrid.cuh"
#include "geometry/DeviceEpiPolarWeb.cuh"
#include "utils/Timing.h"

/**
 * @brief How to fill depth-map holes before the totally-focused synthesis.
 *  - Radius:   the CPU-parity inverse-distance scan (fillDepthMapCp); leaves large holes unfilled.
 *  - PushPull: a pyramid fill — complete coverage, cheap; smooth/plausible depth in every hole.
 *  - None:     skip the fill (holes render at the default depth in synthesis).
 */
enum class FillMethod { Radius, PushPull, None };

class LfDepthEstimation {
public:
    /**
     * @brief Allocate device buffers for a width x height image.
     * @param cudaDevice which CUDA device runs the estimator. -1 (default) leaves the
     *        calling thread's current default device untouched (the original single-GPU
     *        behaviour); >= 0 selects that device. The estimator binds the device
     *        (cudaSetDevice) before allocating and at the entry of every method that
     *        touches the GPU, so it stays correct even when it is constructed on one
     *        thread and run on others (the RVF worker pool, the CLI saver thread).
     *        An out-of-range index falls back to device 0 with a warning.
     */
    LfDepthEstimation(int width, int height, int cudaDevice = -1);

    /**
     * @brief Build the microlens grid + epipolar web from an XML calibration and allocate
     *        the depth-map / focus buffers. Must be called before estimate().
     * @param doubleWeb append inverse epipolar lines (matches the CPU reference's actual,
     *        UB-driven behaviour; see the cpu-usemodel-ub note). Default true.
     * @return false if the calibration could not be read.
     */
    bool setGeometry(const std::string& calibXml, bool doubleWeb = true);

    /**
     * @brief Enable the camera-model path (CPU useModel_3_0). Call after setGeometry().
     *        Loads a version-3.0 plenoptic camera model, undistorts the lens centers, uploads
     *        them, and prepares the raw-image undistortion remap. Only model version 3.0 is
     *        supported -- the CPU reference's 1.0/2.0 branches are not ported.
     * @param useCentralPerspectiveProjection  project the CP depth map and the focus image
     *        onto the plane at positionProjectionPlane*B (variant "WithModelProjection").
     * @return false if the model cannot be read, is not version 3.0, or its raster does not
     *         match the resolution divider (CP output would be misaligned).
     */
    bool setCameraModel(const std::string& cameraModelXml, bool useCentralPerspectiveProjection,
                        float positionProjectionPlane);
    bool hasCameraModel() const { return model_.enabled; }

    /**
     * @brief Undistort a raw 8-bit image (1 or 3 channels) as the CPU's
     *        PlenopticModel::undistortRawImage does (cv::remap, bilinear, constant border).
     *        Thread-safe (const); lets loader threads undistort off the compute thread.
     *        Without a camera model, or with MicroLensCenterAdjustment off, it copies.
     */
    void undistortRawImage(const cv::Mat& in, cv::Mat& out) const;

    /**
     * @brief Load an 8-bit single-channel image into the device intensity buffer.
     * Mirrors the CPU conversion `image[idx] = (float)image.data[idx]`. With a camera model
     * the image is undistorted first (as the CPU's loadImage does), unless the caller already
     * did so with undistortRawImage() -- then pass alreadyUndistorted = true.
     */
    bool loadImage(const cv::Mat& image, bool alreadyUndistorted = false);

    /**
     * @brief Load a BGR8 (CV_8UC3) image for color totally-focused synthesis. Must be the same
     *        spatial resolution as the grayscale image. Call before estimate(); if not called,
     *        the color synthesis is skipped. Undistorted like loadImage().
     */
    bool loadImageColor(const cv::Mat& bgrImage, bool alreadyUndistorted = false);

    /** @brief Upload a pre-converted float intensity image (width*height). For testing. */
    void uploadImageFloat(const std::vector<float>& floatImage);

    /** @brief Compute the intensity gradient on the device (zeros the border first). */
    void computeGradient();

    /**
     * @brief Run the full depth pipeline on the device: raw depth estimation, raw
     *        filtering, central-perspective projection, CP filtering, and totally-focused
     *        synthesis. Requires setGeometry() and a loaded image (+ computeGradient()).
     * @param smoothAfterFilling apply the post-fill median+mean smoothing (mirrors the CPU
     *        setting of the same name). Default false.
     * @return false if prerequisites are missing.
     */
    bool estimate(bool smoothAfterFilling = false);

    /** @brief Attach a StageTimer to record per-phase wall-clock timings (nullptr = off). */
    void setTimer(StageTimer* timer) { timer_ = timer; }

    /**
     * @brief Set the cp_fillDepth hole-fill radius. 35 = exact CPU no-model parity; smaller is
     *        ~O(radius^2) cheaper but leaves larger holes unfilled (focus renders those at the
     *        default depth). 0 skips the fill entirely. Clamped to >= 0.
     */
    void setFillRadius(int radius) { fillRadius_ = radius < 0 ? 0 : radius; }
    int fillRadius() const { return fillRadius_; }

    /** @brief Select the cp_fillDepth hole-fill method (default Radius for CPU parity). */
    void setFillMethod(FillMethod m) { fillMethod_ = m; }
    FillMethod fillMethod() const { return fillMethod_; }

    /**
     * @brief How many times the cp_fillDepth hole fill runs back-to-back (default 1). Extra
     *        passes let the radius method fill holes whose neighborhood only became valid
     *        through the previous pass; push-pull already reaches every pixel in one pass, so
     *        more iterations are a no-op there. Clamped to >= 1.
     */
    void setFillIterations(int n) { fillIterations_ = n < 1 ? 1 : n; }
    int fillIterations() const { return fillIterations_; }

    /**
     * @brief CP outlier neighborhood-test factor: a pixel is invalidated when its squared
     *        deviation from the neighborhood mean exceeds factor * neighborhood variance.
     *        4 = CPU reference (OUTLIER_REMOVAL_FAC); larger = more permissive. Clamped >= 0.
     */
    void setOutlierRemovalFactor(float f) { outlierRemovalFac_ = f < 0.0f ? 0.0f : f; }
    float outlierRemovalFactor() const { return outlierRemovalFac_; }

    /**
     * @brief CP outlier variance-test factor: a pixel is invalidated when its variance exceeds
     *        factor * depth^4. 4 = CPU reference (OUTLIER_VARIANCE_REMOVAL_FAC); larger = more
     *        permissive. Clamped >= 0.
     */
    void setOutlierVarianceRemovalFactor(float f) {
        outlierVarianceRemovalFac_ = f < 0.0f ? 0.0f : f;
    }
    float outlierVarianceRemovalFactor() const { return outlierVarianceRemovalFac_; }

    /**
     * @brief Radius of the optional post-fill smoothing (median then mean over a
     *        (2*radius+1)^2 window; only runs when estimate(smoothAfterFilling=true)).
     *        5 = CPU reference (11x11). Clamped to the supported range [1, 10].
     */
    void setSmoothRadius(int r) { smoothRadius_ = r < 1 ? 1 : (r > 10 ? 10 : r); }
    int smoothRadius() const { return smoothRadius_; }

    /**
     * @brief Set the raw-image -> output resolution divider: the CP depth map and the
     *        totally-focused image are ceil(width/divider) x ceil(height/divider). 2 (the
     *        DEPTH_IM_RES_DIV default) matches the CPU reference; 1 = full raw resolution
     *        (~4x the CP/TF compute and memory). Values are clamped to >= 1.
     *        Must be called BEFORE setGeometry() — the output buffers are sized there; calls
     *        after setGeometry() are ignored with a warning.
     */
    void setResolutionDivider(float divider);
    float resolutionDivider() const { return resDiv_; }

    /**
     * @brief Cap the number of epipolar web rings visited per pixel during stereo matching.
     * -1 (default) = all rings (full quality). Fewer rings = faster but may leave far-away
     * or weakly-textured pixels without depth. Range: 1–numRings, or -1 for unlimited.
     */
    void setMaxRings(int n) { maxRings_ = n; }
    int maxRings() const { return maxRings_; }

    // ---- accessors (download device buffers to host) ----
    std::vector<float> image() const { bindDevice(); return d_image_.download(); }
    std::vector<float> gradientX() const { bindDevice(); return d_gradientX_.download(); }
    std::vector<float> gradientY() const { bindDevice(); return d_gradientY_.download(); }
    std::vector<float> absGradient2() const { bindDevice(); return d_absGradient2_.download(); }

    /**
     * @brief Async download of the CP results + focus into caller-provided host buffers (each
     *        widthOut*heightOut), on the *calling* thread's per-thread default stream, then sync that
     *        stream. Use page-locked (pinned) destinations so the copy overlaps another thread's
     *        compute (the pipeline's saver runs this while the compute thread works the next frame).
     *        Pass nullptr to skip a field. Safe to call after estimate() returned (the compute thread
     *        synced its own stream, so these buffers are complete).
     */
    void downloadResults(unsigned char* isValid, float* ivdSmoothed, float* varSmoothed,
                         unsigned char* focus);

    /**
     * @brief Async download of the color totally-focused image into a caller-provided host buffer
     *        (widthOut*heightOut*3 bytes, BGR order). Only valid after estimate() when
     *        loadImageColor() was called for this frame. Use pinned memory for best throughput.
     */
    void downloadFocusColor(unsigned char* focusBgr);

    std::vector<unsigned char> cpIsValid() const { bindDevice(); return cpMap_.downloadIsValid(); }
    std::vector<float> cpDepthSmoothed() const { bindDevice(); return cpMap_.downloadInvVirtualDepthSmoothed(); }
    std::vector<float> cpDepthVarSmoothed() const { bindDevice(); return cpMap_.downloadInvVirtualDepthVarSmoothed(); }
    std::vector<int> cpValidityCounter() const { bindDevice(); return cpMap_.downloadValidityCounter(); }
    std::vector<unsigned char> focusImage() const { bindDevice(); return focusImage_.download(); }
    bool colorImageLoaded() const { return colorImageLoaded_; }

    /** @brief Save the synthesized totally-focused image as a grayscale PNG. */
    bool saveFocusImage(const std::string& path) const;

    int width() const { return width_; }
    int height() const { return height_; }
    int widthOut() const { return widthOut_; }
    int heightOut() const { return heightOut_; }
    bool imageLoaded() const { return imageLoaded_; }
    bool hasGeometry() const { return hasGeometry_; }

    /// The CUDA device this estimator is bound to (-1 = current default). Resolved from the
    /// constructor's cudaDevice argument (out-of-range requests fall back to 0).
    int cudaDevice() const { return cudaDevice_; }

private:
    /// Bind cudaDevice_ on the calling thread (no-op if < 0). Called at the entry of every
    /// method that issues device work so the estimator is correct across threads.
    void bindDevice() const;

    int width_ = 0;
    int height_ = 0;
    int widthOut_ = 0;
    int heightOut_ = 0;
    bool imageLoaded_ = false;
    bool hasGeometry_ = false;

    // Resolved CUDA device (-1 = current default). Declared BEFORE the device buffers so it
    // is constructed first (member init order == declaration order) and cudaSetDevice runs
    // before the buffers below allocate — otherwise they would land on the wrong GPU.
    int cudaDevice_ = -1;

    CudaBuffer<unsigned char> d_imageU8_;  // raw 8-bit upload; converted to d_image_ on the GPU
    CudaBuffer<float> d_image_;
    CudaBuffer<uchar3> d_imageColorU8_;   // BGR8 upload staging; converted to d_imageColor_
    CudaBuffer<float3> d_imageColor_;     // float3 BGR working image for color TF synthesis
    CudaBuffer<float> d_gradientX_;
    CudaBuffer<float> d_gradientY_;
    CudaBuffer<float> d_absGradient2_;

    MicroLensGrid grid_;
    PlenopticModel30 hostModel_;
    CameraModelDeviceData model_;  // model_.enabled == false: no camera model
    cv::Mat undistMap1_, undistMap2_;  // fixed-point remap tables (cv::convertMaps)
    bool undistortRaw_ = false;        // model with MicroLensCenterAdjustment
    EpiPolarWeb web_;
    std::unique_ptr<DeviceMicroLensGrid> dGrid_;
    std::unique_ptr<DeviceEpiPolarWeb> dWeb_;

    DeviceDepthMap rawMap_;
    DeviceDepthMap cpMap_;
    CudaBuffer<unsigned char> focusImage_;
    CudaBuffer<uchar3> focusImageColor_;  // color (BGR) totally-focused output (widthOut*heightOut)

    bool colorImageLoaded_ = false;
    StageTimer* timer_ = nullptr;
    int fillRadius_ = 35;
    FillMethod fillMethod_ = FillMethod::Radius;
    int fillIterations_ = 1;
    int maxRings_ = -1;  // -1 = all web rings (full quality)
    float resDiv_ = DEPTH_IM_RES_DIV;  // raw -> CP/TF resolution divider (2 = CPU reference)
    float outlierRemovalFac_ = OUTLIER_REMOVAL_FAC;                  // CP neighborhood test
    float outlierVarianceRemovalFac_ = OUTLIER_VARIANCE_REMOVAL_FAC; // CP variance test
    int smoothRadius_ = 5;  // post-fill median+mean window radius (5 = CPU reference 11x11)
};
