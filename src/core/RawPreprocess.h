// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#pragma once
//
// Host-side preparation of a raw light-field frame before the estimator sees it:
//
//   raw (Bayer, 8 bit) --flat-field correction--> raw --demosaic--> BGR8 [--white image--> BGR8]
//
// - Demosaic: `bayer_pattern` names the colour filter array in GenICam convention (the
//   colours of the first two pixels of the first row: RG = BayerRG8). OpenCV names its
//   conversion codes after the second row, so RG maps to COLOR_BayerBG2BGR etc.
// - Flat-field correction (preferred): RVF's photometric calibration of the camera, a
//   16-bit PNG + .json sidecar (core/FlatFieldCorrection.h, the format RVF's
//   PhotometricCalibrationTask writes and exports to modules as artifact `vignetting`).
//   It is a multiplicative map built from a white-reference stack as target / mean
//   inside the micro-lens discs (target = the brightest valid pixel per Bayer channel)
//   and 1 outside, applied to the raw mosaic before the demosaic. The brightest
//   micro-images keep their level; only the vignetting is lifted.
// - White image (legacy): a BGR white image at raw size (lfmlacalibration's
//   WhiteImageGeneration/artificial_white_image.png), applied per channel after the
//   demosaic with the same semantics: gain_c = max_valid(W_c) / W_c(x) inside the lit
//   area, 1 outside. (Earlier versions used 255 / W_c, which scaled every frame up to
//   the white image's full scale and saturated well-exposed scenes.)
//
// - Raw white image (CPU-pipeline parity): the preprocessing the classic CPU pipeline's
//   inputs were made with (the "DebayeringImageAndVignettingCorrection" Python tool): a
//   raw mosaic white image, or a folder of them averaged, normalised by its global maximum
//   W' = W / max(W) and applied to the raw mosaic as clip(raw / W', 0, 255) truncated to
//   8 bit, before the demosaic. No per-channel target and no mask, so frames are scaled up
//   by max(W) / W everywhere (bit-exact to the tool's output; see setRawWhiteImage).
//
// Without a Bayer pattern the input must already be BGR8 (or MONO8, which is replicated);
// without a flat-field image the frame passes through demosaiced only.
//
// Resampling (optional, after all of the above): crop to a region, then a k x k area mean
// (cv::INTER_AREA at an integer factor). Not for the depth estimation, whose MLA
// calibration describes the full raw raster: the CLI applies it to the preprocessed images
// it stores (saving.store_preprocessed_images).
//

#include <string>

#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>

class RawPreprocess {
public:
    /**
     * @param bayerPattern  none | RG | GR | GB | BG (GenICam). Throws std::invalid_argument
     *                      on anything else.
     * @param flatFieldImage path of the white image (empty = none). Throws
     *                      std::runtime_error when it cannot be read.
     * @param flatFieldCorrection path of an RVF flat-field correction PNG (its .json sidecar
     *                      beside it; empty = none). Applied to the raw mosaic, so it needs
     *                      a Bayer pattern or a MONO8 input. Throws std::runtime_error when
     *                      it cannot be loaded.
     */
    RawPreprocess(const std::string& bayerPattern, const std::string& flatFieldImage,
                  const std::string& flatFieldCorrection = std::string());

    bool demosaics() const { return cfaCode_ >= 0; }
    bool flatFields() const { return !gain_.empty() || !map_.empty() || !rawWhite_.empty(); }
    /** A correction on the raw mosaic is set: frames must be the raw mosaic (CV_8UC1). */
    bool correctsRaw() const { return !map_.empty() || !rawWhite_.empty(); }
    /**
     * Raw white image with the CPU pipeline's Python-tool semantics (see the file comment):
     * @p path is one image or a folder whose .png/.bmp files are averaged. Read as grey
     * (IMREAD_GRAYSCALE, like the tool). Excludes the RVF flat-field correction. Throws
     * std::runtime_error when nothing can be read or a correction is already set.
     */
    void setRawWhiteImage(const std::string& path);

    /**
     * Raw frame -> BGR8 (CV_8UC3). With a Bayer pattern `in` must be CV_8UC1 (the mosaic);
     * without one CV_8UC3 (BGR) or CV_8UC1. Throws std::runtime_error when the frame size
     * does not match the white image.
     */
    void apply(const cv::Mat& in, cv::Mat& outBgr) const { apply(in, outBgr, cfaCode_); }

    /**
     * As above with the demosaic code given per frame (cfaToOpenCv of the frame's own
     * pattern, -1 = none) instead of the constructor's — for hosts that deliver the
     * pattern with each frame (RVF's RAW8 input).
     */
    void apply(const cv::Mat& in, cv::Mat& outBgr, int cfaCode) const;

    /**
     * Resampling for resample(): @p crop in raw pixels (empty = whole frame), then @p scale
     * (k x k area mean, 1 = none). Throws std::invalid_argument on a negative region or a
     * scale below 1.
     */
    void setResample(const cv::Rect& crop, int scale);
    bool resamples() const { return !crop_.empty() || scale_ > 1; }

    /**
     * Preprocessed image (apply's output) -> cropped and downscaled. The size is trimmed
     * (right / bottom) to a multiple of the scale. Throws std::runtime_error when the crop
     * does not fit the image.
     */
    void resample(const cv::Mat& in, cv::Mat& out) const;

    /** OpenCV demosaic code for a GenICam pattern; -1 for "none". Throws on unknown names. */
    static int cfaToOpenCv(const std::string& pattern);

    /** White image: pixels below this fraction of the lit mean are left uncorrected (gain 1). */
    static constexpr float kMinWhiteFraction = 0.05f;

private:
    int cfaCode_ = -1;
    cv::Mat gain_;  // CV_32FC3, max_valid(W_c) / W_c (1 where masked); empty = no white image
    cv::Mat map_;   // CV_32FC1 RVF correction map at raw size; empty = no correction
    cv::Mat rawWhite_;  // CV_64FC1 W / max(W) (Python-tool white image); empty = none
    cv::Rect crop_;   // empty = whole frame
    int scale_ = 1;
};
