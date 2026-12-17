// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#pragma once
#include <string>
#include <opencv2/core/mat.hpp>
#include <opencv2/imgcodecs.hpp>

#include "FileManager.h"

//
// Thin host-side wrapper around OpenCV image reading. Architecture-neutral I/O used
// by the depth-estimation host orchestrator to load input images. Brought over from
// the 4-fill-depth-map branch and corrected (the original `read()` overloads had a
// missing return and inverted bool semantics; the undefined `write()`/`size()`
// declarations were dropped — add them back with definitions when a phase needs them).
//
class opencv {
public:
    explicit opencv(std::string filePath);
    ~opencv() = default;

    /**
     * @brief Read the image from the configured path.
     * @param imread_modes OpenCV imread mode (default: IMREAD_UNCHANGED).
     * @return true on success; false if the file is missing or could not be decoded.
     */
    bool read(cv::ImreadModes imread_modes = cv::IMREAD_UNCHANGED);

    /** @brief Print image dimensions / channel count to stdout (debug aid). */
    void printDebug() const;

    /** @brief Access the loaded image (empty cv::Mat if read() has not succeeded). */
    const cv::Mat& getImage() const;

private:
    std::string filePath;
    cv::Mat image;
};
