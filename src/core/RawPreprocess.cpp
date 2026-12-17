// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "RawPreprocess.h"
#include "FlatFieldCorrection.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

int RawPreprocess::cfaToOpenCv(const std::string& pattern) {
    if (pattern.empty() || pattern == "none") return -1;
    if (pattern == "RG") return cv::COLOR_BayerBG2BGR;
    if (pattern == "GR") return cv::COLOR_BayerGB2BGR;
    if (pattern == "GB") return cv::COLOR_BayerGR2BGR;
    if (pattern == "BG") return cv::COLOR_BayerRG2BGR;
    throw std::invalid_argument("bayer_pattern must be none, RG, GR, GB or BG, not '" + pattern + "'");
}

RawPreprocess::RawPreprocess(const std::string& bayerPattern, const std::string& flatFieldImage,
                             const std::string& flatFieldCorrection)
    : cfaCode_(cfaToOpenCv(bayerPattern)) {
    if (!flatFieldCorrection.empty()) {
        vision::FlatFieldCorrection fc;
        std::string err;
        if (!vision::loadFlatFieldCorrection(flatFieldCorrection, fc, err))
            throw std::runtime_error("flat-field correction: " + err);
        map_ = fc.correction;
    }
    if (flatFieldImage.empty()) return;

    cv::Mat white = cv::imread(flatFieldImage, cv::IMREAD_UNCHANGED);
    if (white.empty()) throw std::runtime_error("cannot read the flat-field image " + flatFieldImage);
    if (white.channels() == 1) cv::cvtColor(white, white, cv::COLOR_GRAY2BGR);
    else if (white.channels() == 4) cv::cvtColor(white, white, cv::COLOR_BGRA2BGR);
    cv::Mat w;
    white.convertTo(w, CV_32FC3);

    // Same semantics as RVF's flat-field correction (FlatFieldCalibrator.h): per channel the
    // target is the brightest lit value, gain_c = target_c / W_c inside the lit area and 1
    // outside, so a frame keeps its exposure and only the vignetting is lifted. (Earlier:
    // 255 / W_c, which scaled every frame to the white image's full scale and saturated
    // well-exposed scenes.) Pixels darker than kMinWhiteFraction of the lit mean count as
    // unlit (between the micro images, outside the image circle).
    cv::Mat gray;
    cv::cvtColor(w, gray, cv::COLOR_BGR2GRAY);
    double maxVal = 0.0;
    cv::minMaxLoc(gray, nullptr, &maxVal);
    if (maxVal <= 0.0) throw std::runtime_error("the flat-field image is black: " + flatFieldImage);
    const cv::Scalar mean = cv::mean(w, gray > kMinWhiteFraction * maxVal);
    const float minWhite = kMinWhiteFraction * static_cast<float>((mean[0] + mean[1] + mean[2]) / 3.0);
    float target[3] = {0.0f, 0.0f, 0.0f};
    for (int y = 0; y < w.rows; ++y) {
        const cv::Vec3f* src = w.ptr<cv::Vec3f>(y);
        for (int x = 0; x < w.cols; ++x)
            for (int c = 0; c < 3; ++c)
                if (src[x][c] >= minWhite && src[x][c] > target[c]) target[c] = src[x][c];
    }

    gain_.create(w.size(), CV_32FC3);
    for (int y = 0; y < w.rows; ++y) {
        const cv::Vec3f* src = w.ptr<cv::Vec3f>(y);
        cv::Vec3f* dst = gain_.ptr<cv::Vec3f>(y);
        for (int x = 0; x < w.cols; ++x)
            for (int c = 0; c < 3; ++c) dst[x][c] = src[x][c] >= minWhite ? target[c] / src[x][c] : 1.0f;
    }
}

void RawPreprocess::setRawWhiteImage(const std::string& path) {
    if (!map_.empty())
        throw std::runtime_error("raw_white_image_path and flat_field_correction_path exclude each other");
    namespace fs = std::filesystem;
    std::vector<std::string> files;
    if (fs::is_directory(path)) {
        for (const auto& e : fs::directory_iterator(path)) {
            if (!e.is_regular_file()) continue;
            const std::string ext = e.path().extension().string();
            if (ext == ".png" || ext == ".bmp") files.push_back(e.path().string());
        }
        std::sort(files.begin(), files.end());
        if (files.empty()) throw std::runtime_error("no .png/.bmp white images in " + path);
    } else {
        files.push_back(path);
    }
    // Sum in double: integer-valued, so the sum (and the average) is exact in any order --
    // identical to the tool's float64 accumulation.
    cv::Mat sum;
    for (const auto& f : files) {
        cv::Mat im = cv::imread(f, cv::IMREAD_GRAYSCALE);
        if (im.empty()) throw std::runtime_error("cannot read the white image " + f);
        if (sum.empty()) sum = cv::Mat::zeros(im.size(), CV_64FC1);
        if (im.size() != sum.size()) throw std::runtime_error("white image size differs: " + f);
        cv::Mat d;
        im.convertTo(d, CV_64FC1);
        sum += d;
    }
    cv::Mat avg = sum / static_cast<double>(files.size());
    double maxVal = 0.0;
    cv::minMaxLoc(avg, nullptr, &maxVal);
    if (maxVal <= 0.0) throw std::runtime_error("the white image is black: " + path);
    rawWhite_ = avg / maxVal;
}

void RawPreprocess::apply(const cv::Mat& in, cv::Mat& outBgr, int cfaCode) const {
    // RVF flat-field correction: on the raw mosaic, before the demosaic. The corrected mosaic
    // is per call: apply() runs concurrently on the CLI's loader threads, and a shared scratch
    // buffer (as before) let one thread's frame be overwritten by another's before the demosaic.
    cv::Mat rawScratch;
    const cv::Mat* raw = &in;
    if (!map_.empty()) {
        if (in.type() != CV_8UC1)
            throw std::runtime_error("the flat-field correction applies to the raw mosaic: expected a MONO8 frame");
        if (in.size() != map_.size())
            throw std::runtime_error("frame " + std::to_string(in.cols) + "x" + std::to_string(in.rows) +
                                     " does not match the flat-field correction " +
                                     std::to_string(map_.cols) + "x" + std::to_string(map_.rows));
        if (!vision::applyFlatFieldCorrectionInto(in, map_, rawScratch))
            throw std::runtime_error("the flat-field correction could not be applied");
        raw = &rawScratch;
    } else if (!rawWhite_.empty()) {
        if (in.type() != CV_8UC1)
            throw std::runtime_error("the raw white image applies to the raw mosaic: expected a MONO8 frame");
        if (in.size() != rawWhite_.size())
            throw std::runtime_error("frame " + std::to_string(in.cols) + "x" + std::to_string(in.rows) +
                                     " does not match the raw white image " +
                                     std::to_string(rawWhite_.cols) + "x" + std::to_string(rawWhite_.rows));
        // clip(raw / W', 0, 255) then truncation, as numpy's astype(uint8) after np.clip.
        // W' == 0: raw / 0 is inf (-> 255) for raw > 0 and nan (-> 0) for raw == 0.
        rawScratch.create(in.size(), CV_8UC1);
        for (int y = 0; y < in.rows; ++y) {
            const uchar* src = in.ptr<uchar>(y);
            const double* w = rawWhite_.ptr<double>(y);
            uchar* dst = rawScratch.ptr<uchar>(y);
            for (int x = 0; x < in.cols; ++x) {
                if (w[x] <= 0.0) { dst[x] = src[x] > 0 ? 255 : 0; continue; }
                const double v = static_cast<double>(src[x]) / w[x];
                dst[x] = v >= 255.0 ? 255 : static_cast<uchar>(v);
            }
        }
        raw = &rawScratch;
    }
    cv::Mat bgr;
    if (cfaCode >= 0) {
        if (raw->type() != CV_8UC1)
            throw std::runtime_error("bayer_pattern is set: expected a raw MONO8 mosaic");
        cv::cvtColor(*raw, bgr, cfaCode);
    } else if (raw->type() == CV_8UC1) {
        cv::cvtColor(*raw, bgr, cv::COLOR_GRAY2BGR);
    } else if (raw->type() == CV_8UC3) {
        bgr = *raw;
    } else {
        throw std::runtime_error("expected an 8-bit BGR or MONO frame");
    }

    if (gain_.empty()) {
        outBgr = (bgr.data == in.data) ? bgr.clone() : bgr;
        return;
    }
    if (bgr.size() != gain_.size())
        throw std::runtime_error("frame " + std::to_string(bgr.cols) + "x" + std::to_string(bgr.rows) +
                                 " does not match the flat-field image " +
                                 std::to_string(gain_.cols) + "x" + std::to_string(gain_.rows));
    cv::Mat f;
    bgr.convertTo(f, CV_32FC3);
    cv::multiply(f, gain_, f);
    f.convertTo(outBgr, CV_8UC3);  // saturating round
}

void RawPreprocess::setResample(const cv::Rect& crop, int scale) {
    if (crop.x < 0 || crop.y < 0 || crop.width < 0 || crop.height < 0)
        throw std::invalid_argument("crop must be x, y, w, h >= 0");
    if (scale < 1) throw std::invalid_argument("scale must be >= 1");
    crop_ = crop;
    scale_ = scale;
}

void RawPreprocess::resample(const cv::Mat& in, cv::Mat& out) const {
    cv::Rect r = crop_.empty() ? cv::Rect(0, 0, in.cols, in.rows) : crop_;
    if (r.x + r.width > in.cols || r.y + r.height > in.rows)
        throw std::runtime_error("crop " + std::to_string(r.x) + "," + std::to_string(r.y) + " " +
                                 std::to_string(r.width) + "x" + std::to_string(r.height) +
                                 " exceeds the " + std::to_string(in.cols) + "x" +
                                 std::to_string(in.rows) + " frame");
    r.width = r.width / scale_ * scale_;
    r.height = r.height / scale_ * scale_;
    if (r.width == 0 || r.height == 0)
        throw std::runtime_error("the crop is smaller than the scale " + std::to_string(scale_));
    if (scale_ == 1) {
        out = in(r).clone();
        return;
    }
    cv::resize(in(r), out, cv::Size(r.width / scale_, r.height / scale_), 0, 0, cv::INTER_AREA);
}
