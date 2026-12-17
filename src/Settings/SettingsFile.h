// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#pragma once
//
// The estimator's YAML settings file (the schema of `CudaDepthEstimation <settings.yaml>`,
// shared with the CPU reference), parsed once for every front end: the CLI driver and the
// RVF plugin (rvf-module/, config key `settings_file`) read the same file the same way.
//
// Precedence per value: built-in default < settings file < environment variable (CDE_*).
// The RVF plugin takes the file as given for the keys it covers (see rvf-module/plugin.cpp).
//
// Relative input paths (MLA calibration, images, flat-field image, camera model) are
// relative to the settings file's directory, so a file can travel with its calibration
// (e.g. a dataset's 99_Calibration/). Absolute paths are used as they are.
//

#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "core/LfDepthEstimation.h"  // FillMethod

struct DepthSettingsFile {
    YAML::Node root;  // the whole document (CLI: saving: / pipeline: blocks)

    // input:
    std::string calibXml;        // micro_lens_calibration_file_path
    std::string imagePath;       // raw_processed_images_path (CLI only; may be empty)
    std::string bayerPattern = "none";  // bayer_pattern: none | RG | GR | GB | BG (GenICam)
    std::string flatFieldImage;  // flat_field_image_path (white image; empty = none)
    std::string flatFieldCorrection;  // flat_field_correction_path (RVF png16 + .json; empty = none)
    std::string rawWhiteImage;  // raw_white_image_path (CPU-pipeline Python-tool white image/folder)
    std::string greyConversion = "auto";  // grey_conversion: auto | rgb2gray | bgr2gray

    // camera_model:
    bool useCameraModel = false;
    std::string cameraModelXml;
    bool useCentralPerspectiveProjection = false;
    float posProjectionPlane = 2.0f;
    bool posProjectionPlaneGiven = false;

    // settings:
    bool smoothAfterFilling = false;
    FillMethod fillMethod = FillMethod::PushPull;
    std::string fillMethodName = "pushpull";  // as written (an unknown name falls back to pushpull)
    int fillRadius = 17;  // 150 with a camera model (CPU fillDepthMapCp: useModel_3_0)
    int fillIterations = 1;
    float outlierFac = 4.0f;
    float outlierVarFac = 4.0f;
    int smoothRadius = 5;
    int maxRings = -1;
    float resDiv = 2.0f;

    // cuda_device: scalar or sequence; empty = default device
    std::vector<int> cudaDevices;
};

/**
 * Load a settings file. Throws std::runtime_error (with the path) when the file cannot be
 * read or a present key has the wrong type. Missing keys keep their defaults; validation of
 * paths is left to the caller (the CLI and the plugin report it differently).
 */
DepthSettingsFile loadDepthSettingsFile(const std::string& path);
