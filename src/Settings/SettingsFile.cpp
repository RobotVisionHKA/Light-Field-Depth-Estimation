// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "SettingsFile.h"

#include <cstdlib>
#include <stdexcept>

namespace {

// node[key] if present and not null; otherwise a null node (test with present()).
YAML::Node child(const YAML::Node& node, const char* key) {
    if (!node || !node.IsMap()) return YAML::Node();
    YAML::Node c = node[key];
    return c ? c : YAML::Node();
}

bool present(const YAML::Node& n) { return n.IsDefined() && !n.IsNull(); }

// A relative input path is relative to the settings file's directory.
void resolve(std::string& p, const std::string& dir) {
    if (!p.empty() && p[0] != '/' && !dir.empty()) p = dir + "/" + p;
}

template <typename T>
void read(const YAML::Node& section, const char* key, T& out) {
    const YAML::Node n = child(section, key);
    if (present(n)) out = n.as<T>();
}

}  // namespace

DepthSettingsFile loadDepthSettingsFile(const std::string& path) {
    DepthSettingsFile s;
    try {
        s.root = YAML::LoadFile(path);
        const YAML::Node input = child(s.root, "input");
        const YAML::Node model = child(s.root, "camera_model");
        const YAML::Node settings = child(s.root, "settings");

        read(input, "micro_lens_calibration_file_path", s.calibXml);
        read(input, "raw_processed_images_path", s.imagePath);
        read(input, "bayer_pattern", s.bayerPattern);
        read(input, "flat_field_image_path", s.flatFieldImage);
        read(input, "flat_field_correction_path", s.flatFieldCorrection);
        read(input, "raw_white_image_path", s.rawWhiteImage);
        read(input, "grey_conversion", s.greyConversion);

        read(model, "use_camera_model", s.useCameraModel);
        if (s.useCameraModel) {
            read(model, "camera_model_file_path", s.cameraModelXml);
            read(model, "use_central_perspective_projection", s.useCentralPerspectiveProjection);
            if (const YAML::Node n = child(model, "position_projection_plane"); present(n) && n.IsScalar()) {
                s.posProjectionPlane = n.as<float>();
                s.posProjectionPlaneGiven = true;
            }
            s.fillRadius = 150;
        }

        read(settings, "smooth_depth_map_after_filling", s.smoothAfterFilling);
        read(settings, "fill_depth_radius", s.fillRadius);
        read(settings, "fill_method", s.fillMethodName);
        read(settings, "fill_depth_iterations", s.fillIterations);
        read(settings, "outlier_removal_factor", s.outlierFac);
        read(settings, "outlier_variance_removal_factor", s.outlierVarFac);
        read(settings, "smooth_filter_radius", s.smoothRadius);
        read(settings, "max_stereo_rings", s.maxRings);
        read(settings, "depth_image_resolution_divider", s.resDiv);

        if (const YAML::Node cd = child(s.root, "cuda_device"); present(cd)) {
            if (cd.IsSequence()) { for (const auto& n : cd) s.cudaDevices.push_back(n.as<int>()); }
            else s.cudaDevices.push_back(cd.as<int>());
        }
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("settings file " + path + ": " + e.what());
    }
    const auto slash = path.find_last_of('/');
    const std::string dir = slash == std::string::npos ? std::string() : path.substr(0, slash);
    resolve(s.calibXml, dir);
    resolve(s.imagePath, dir);
    resolve(s.flatFieldImage, dir);
    resolve(s.flatFieldCorrection, dir);
    resolve(s.rawWhiteImage, dir);
    resolve(s.cameraModelXml, dir);

    // Environment overrides (CDE_*), as documented in the example settings files.
    if (const char* e = std::getenv("CDE_FILL_RADIUS")) {
        const long v = std::strtol(e, nullptr, 10);
        if (v >= 0) s.fillRadius = static_cast<int>(v);
    }
    if (const char* e = std::getenv("CDE_FILL_METHOD")) s.fillMethodName = e;
    if (const char* e = std::getenv("CDE_FILL_ITERATIONS")) s.fillIterations = std::atoi(e);
    if (const char* e = std::getenv("CDE_OUTLIER_FAC")) s.outlierFac = static_cast<float>(std::atof(e));
    if (const char* e = std::getenv("CDE_OUTLIER_VAR_FAC"))
        s.outlierVarFac = static_cast<float>(std::atof(e));
    if (const char* e = std::getenv("CDE_SMOOTH_RADIUS")) s.smoothRadius = std::atoi(e);
    if (const char* e = std::getenv("CDE_MAX_RINGS")) s.maxRings = std::atoi(e);
    if (const char* e = std::getenv("CDE_RES_DIV")) s.resDiv = static_cast<float>(std::atof(e));
    if (const char* e = std::getenv("CDE_CUDA_DEVICE")) s.cudaDevices.assign(1, std::atoi(e));

    if (s.fillMethodName == "radius") s.fillMethod = FillMethod::Radius;
    else if (s.fillMethodName == "none") s.fillMethod = FillMethod::None;
    else s.fillMethod = FillMethod::PushPull;
    if (s.fillIterations < 1) s.fillIterations = 1;
    if (s.greyConversion != "auto" && s.greyConversion != "rgb2gray" && s.greyConversion != "bgr2gray")
        throw std::runtime_error("settings file " + path +
                                 ": grey_conversion must be auto, rgb2gray or bgr2gray, not '" +
                                 s.greyConversion + "'");
    return s;
}
