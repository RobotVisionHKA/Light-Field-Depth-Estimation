// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
//
// CUDA light-field depth-estimation driver.
//
// Consumes the SAME YAML settings file as the CPU reference (LfDepthEstimation) and
// produces the same output directory layout + filenames, driving the GPU pipeline via the
// LfDepthEstimation orchestrator. This makes the GPU binary a drop-in for the CPU one in
// the existing batch workflow:  ./CudaDepthEstimation <settings.yaml>
//
// Parity notes vs the CPU reference:
//  - Depth input is grayscale (color images are converted with cvtColor like the CPU).
//  - Produces Images_Depth(_color), Images_Depth_Filled(_color), Images_DepthVar(_color),
//    Images_Focused (grayscale) and, with saving.store_color_intensity_images, the color
//    totally-focused image Images_Focused_color (BGR, the same lens blending per channel).
//
// saving.layout: rvf writes RVF streams instead (what RVF's lf-depth module records
// beside a take's raw stream), directly into saving.output_path, no timestamped run
// folder: <stream>_lf_focus, _lf_focus_color, _lf_depth (filled), _lf_depth_unfilled,
// _lf_variance and _lf_preprocessed, each with batch_0/<input stem>.png and the raw stream's
// frame_metadata.csv / session.yaml. The input stem (<frame>_<timestamp_us> for an RVF
// take) is kept without suffix, so frame number and timestamp survive for
// consumers that associate frames by number and time. <stream> is saving.stream_id, else the raw
// stream's folder name (the parent of input's batch_* folder).
//
// Exit status: 0 only when every frame was processed; any setup error is non-zero,
// so a batch runner does not count a run that wrote nothing as a success.
//
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include "core/CudaDevice.h"             // cde::listCudaDevices for the cuda_device option
#include "core/LfDepthEstimation.h"
#include "core/RawPreprocess.h"
#include "Settings/SettingsConstants.h"  // MAX_VAR, *_CMAP bounds
#include "Settings/SettingsFile.h"
#include "utils/Timing.h"

namespace fs = std::filesystem;

namespace {

// Jet-like colormap, identical to the CPU reference (GlobalFunctions.h::colorCode).
cv::Vec3b colorCode(float id, float min, float max) {
    if (min >= max) return cv::Vec3b(0, 0, 0);
    if (id < min || id > max) return cv::Vec3b(255, 255, 255);
    id = (id - min) * 8.0f / (max - min);
    float r, g, b;
    if (id < 1.0f) { r = (1.0f + id) * 0.5f; g = 0.0f; b = 0.0f; }
    else if (id < 3.0f) { r = 1.0f; g = (id - 1.0f) * 0.5f; b = 0.0f; }
    else if (id < 5.0f) { r = 1.0f - (id - 3.0f) * 0.5f; g = 1.0f; b = (id - 3.0f) * 0.5f; }
    else if (id < 7.0f) { r = 0.0f; g = 1.0f - (id - 5.0f) * 0.5f; b = 1.0f; }
    else if (id < 8.0f) { r = 0.0f; g = 0.0f; b = 1.0f - (id - 7.0f) * 0.5f; }
    else { r = 0.0f; g = 0.0f; b = 0.5f; }
    r *= 255; g *= 255; b *= 255;
    auto clamp = [](float v) -> uchar { return v < 0 ? 0 : (v > 255 ? 255 : (uchar)v); };
    return cv::Vec3b(clamp(b), clamp(g), clamp(r));
}

std::string timeStampString() {
    std::time_t t = std::time(nullptr);
    std::tm tm = *std::localtime(&t);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y_%m_%d_%H%M%S", &tm);
    return buf;
}

bool checkExtension(const std::string& path, const std::string& ext) {
    if (path.size() < ext.size()) return false;
    return path.compare(path.size() - ext.size(), ext.size(), ext) == 0;
}

// --- CP depth-map save, mirroring LfDepthEstimation::saveDepthMapCp ---
// Build the CP depth-map image from already-downloaded host arrays (download once, encode many).
// Inputs are raw pointers so the saver can encode straight from its pinned download buffers (no
// per-image vector allocation/copy). filled=false -> only regularized pixels (var_smoothed>=0);
// filled=true -> include dense fill.
cv::Mat depthMat(const unsigned char* isValid, const float* ivd, const float* var, int w, int h,
                 bool colorCoded, bool filled) {
    cv::Mat out = colorCoded ? cv::Mat::zeros(h, w, CV_8UC3) : cv::Mat::zeros(h, w, CV_16UC1);
    for (int y = 0; y < h; ++y) {
        ushort* rowU = colorCoded ? nullptr : out.ptr<ushort>(y);
        cv::Vec3b* rowC = colorCoded ? out.ptr<cv::Vec3b>(y) : nullptr;
        const int row = w * y;
        for (int x = 0; x < w; ++x) {
            const int idx = row + x;
            if (isValid[idx] && (var[idx] >= 0 || filled)) {
                const float invDepth = ivd[idx];
                if (!colorCoded)
                    rowU[x] = (ushort)((1.0 - (double)invDepth) * 65535.0);
                else
                    rowC[x] = colorCode(invDepth, MIN_INV_VIRTUAL_DEPTH_CMAP, MAX_INV_VIRTUAL_DEPTH_CMAP);
            }
        }
    }
    return out;
}

cv::Mat depthVarMat(const unsigned char* isValid, const float* var, int w, int h, bool colorCoded) {
    cv::Mat out = colorCoded ? cv::Mat::zeros(h, w, CV_8UC3) : cv::Mat::zeros(h, w, CV_16UC1);
    for (int y = 0; y < h; ++y) {
        ushort* rowU = colorCoded ? nullptr : out.ptr<ushort>(y);
        cv::Vec3b* rowC = colorCoded ? out.ptr<cv::Vec3b>(y) : nullptr;
        const int row = w * y;
        for (int x = 0; x < w; ++x) {
            const int idx = row + x;
            if (isValid[idx] && var[idx] >= 0) {
                const float v = var[idx];
                if (!colorCoded)
                    rowU[x] = (ushort)(v / MAX_VAR * 65535.0f);
                else
                    rowC[x] = colorCode(v, MIN_INV_VIRTUAL_DEPTH_CMAP, MAX_INV_VIRTUAL_DEPTH_CMAP);
            } else if (!colorCoded) {
                rowU[x] = (ushort)65535;
            }
        }
    }
    return out;
}

cv::Mat focusMat(const unsigned char* focus, int w, int h) {
    cv::Mat img(h, w, CV_8UC1);
    std::memcpy(img.data, focus, static_cast<std::size_t>(w) * h);
    return img;
}

cv::Mat focusColorMat(const unsigned char* focusBgr, int w, int h) {
    cv::Mat img(h, w, CV_8UC3);
    std::memcpy(img.data, focusBgr, static_cast<std::size_t>(w) * h * 3);
    return img;
}

// PNG-encode in memory (host CPU work, measured separately from the disk write). Compression
// level 1 (fast) trades slightly larger files for much less zlib CPU time than the default.
std::vector<uchar> encodePng(const cv::Mat& m) {
    std::vector<uchar> buf;
    const std::vector<int> params{cv::IMWRITE_PNG_COMPRESSION, 1};
    cv::imencode(".png", m, buf, params);
    return buf;
}

void writeFile(const std::string& path, const std::vector<uchar>& buf) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

bool createDir(const std::string& p) {
    std::error_code ec;
    fs::create_directories(p, ec);
    return !ec;
}

}  // namespace

int main(int argc, char** argv) {
    printf("*******************************************************************************\n");
    printf("**            Plenoptic Camera based Depth Estimation (CUDA)                 **\n");
    printf("*******************************************************************************\n");

    if (argc < 2) {
        printf("Usage: %s <settings.yaml>\n", argv[0]);
        return 1;
    }

    DepthSettingsFile settings;
    try {
        settings = loadDepthSettingsFile(argv[1]);
    } catch (const std::exception& e) {
        printf("%s\n", e.what());
        return 1;
    }
    const YAML::Node& config = settings.root;

    const std::string sCalibDataPath = settings.calibXml;
    printf("Micro lens calibration file path: %s\n", sCalibDataPath.c_str());
    if (!checkExtension(sCalibDataPath, ".xml") || !fs::exists(sCalibDataPath)) {
        printf("The calibration file is missing or has the wrong extension.\n");
        return 1;
    }

    const std::string sRawImagePath = settings.imagePath;
    printf("Raw processed images path: %s\n", sRawImagePath.c_str());
    if (!fs::exists(sRawImagePath)) {
        printf("The given image directory does not exist.\n");
        return 1;
    }

    // Camera model: version 3.0 only (the CPU's useModel_3_0 path). Failures here exit
    // non-zero -- a batch runner must not count a run that wrote nothing as a success.
    const bool useCameraModel = settings.useCameraModel;
    printf("Using camera model: %s\n", useCameraModel ? "true" : "false");
    const std::string sCameraModel = settings.cameraModelXml;
    const bool useCentralPerspectiveProjection = settings.useCentralPerspectiveProjection;
    const float posProjectionPlane = settings.posProjectionPlane;
    if (useCameraModel) {
        printf("Camera model file path: %s\n", sCameraModel.c_str());
        if (!checkExtension(sCameraModel, ".xml") || !fs::exists(sCameraModel)) {
            printf("The camera model file is missing or has the wrong extension.\n");
            return 1;
        }
        printf("Using central perspective projection: %s\n",
               useCentralPerspectiveProjection ? "true" : "false");
        if (useCentralPerspectiveProjection) {
            if (!settings.posProjectionPlaneGiven) {
                printf("position_projection_plane is required with the central perspective "
                       "projection.\n");
                return 1;
            }
            printf("Position of the projection plane: %.3f B\n", posProjectionPlane);
        }
    }

    // Default OFF when absent: smoothFilledDepthMap (~300 ms/image) only meaningfully changes the
    // saved filled-depth maps — the totally-focused image is essentially unaffected (measured
    // ~0.07/255). Set true for full parity with the CPU reference's saved depth maps.
    const bool smoothAfterFilling = settings.smoothAfterFilling;
    printf("Smooth depth map after filling: %s\n", smoothAfterFilling ? "true" : "false");

    // saving flags
    const std::string outputPath = config["saving"]["output_path"].as<std::string>();
    const bool storeDepthPng = config["saving"]["store_central_perspective_depth_maps_png"].as<bool>();
    const bool storeIntensity = config["saving"]["store_intensity_images"].as<bool>();
    // The color totally-focused image (BGR8; what RVF's lf-depth module emits as focus_color).
    // Default OFF when absent: a second (3-channel) upload, synthesis and encode per frame.
    const bool storeIntensityColor = config["saving"]["store_color_intensity_images"]
                                         ? config["saving"]["store_color_intensity_images"].as<bool>()
                                         : false;
    printf("Store color totally-focused images: %s\n", storeIntensityColor ? "true" : "false");
    const bool storeDepthVar = config["saving"]["store_depth_map_variances"].as<bool>();
    // GPU-specific: colormapped *_color depth/variance PNGs. Default OFF (absent key) — they are
    // ~3 of the 7 per-image encodes, so skipping them is a notable speedup. Set true for parity
    // with the CPU reference run's output set.
    const bool storeColor = config["saving"]["store_color_coded_maps"]
                                ? config["saving"]["store_color_coded_maps"].as<bool>()
                                : false;
    printf("Store colormapped (_color) maps: %s\n", storeColor ? "true" : "false");
    // The preprocessed frames (flat-field, demosaic) as PNG, optionally cropped
    // (preprocessed_crop: [x, y, w, h], raw pixels) and downscaled by an integer factor
    // (preprocessed_scale, k x k area mean). Only the stored images: the estimator always
    // gets the full raw raster its MLA calibration describes.
    const YAML::Node savingNode = config["saving"];
    const bool storePreprocessed = savingNode["store_preprocessed_images"]
                                       ? savingNode["store_preprocessed_images"].as<bool>()
                                       : false;
    cv::Rect preprocessedCrop;
    int preprocessedScale = 1;
    if (const YAML::Node n = savingNode["preprocessed_crop"]; n && n.IsSequence() && n.size() == 4)
        preprocessedCrop = cv::Rect(n[0].as<int>(), n[1].as<int>(), n[2].as<int>(), n[3].as<int>());
    if (const YAML::Node n = savingNode["preprocessed_scale"]; n) preprocessedScale = n.as<int>();

    if (!createDir(outputPath)) {
        printf("Could not create output directory %s\n", outputPath.c_str());
        return 1;
    }
    const std::string layout = savingNode["layout"] ? savingNode["layout"].as<std::string>() : "classic";
    if (layout != "classic" && layout != "rvf") {
        printf("saving.layout must be classic or rvf, not %s\n", layout.c_str());
        return 1;
    }
    const bool rvfLayout = layout == "rvf";
    // The raw stream folder: input itself, or its parent when input is a batch_* folder.
    fs::path rawStreamDir = fs::path(sRawImagePath).lexically_normal();
    if (rawStreamDir.filename().empty()) rawStreamDir = rawStreamDir.parent_path();
    if (rawStreamDir.filename().string().rfind("batch_", 0) == 0) rawStreamDir = rawStreamDir.parent_path();
    const std::string streamId = savingNode["stream_id"] ? savingNode["stream_id"].as<std::string>()
                                                         : rawStreamDir.filename().string();
    const std::string results = rvfLayout ? outputPath : outputPath + "/Depth_Estimation_" + timeStampString();
    createDir(results);
    // An output folder: classic Images_<name>, or the RVF stream <stream>_lf_<name>/batch_0
    // with the raw stream's metadata beside batch_0.
    auto outputDir = [&](const std::string& classicName, const std::string& rvfName) {
        if (!rvfLayout) {
            const std::string d = results + "/" + classicName;
            createDir(d);
            return d;
        }
        const fs::path stream = fs::path(results) / (streamId + "_lf_" + rvfName);
        createDir((stream / "batch_0").string());
        for (const char* meta : {"frame_metadata.csv", "session.yaml"}) {
            std::error_code ec;
            if (fs::is_regular_file(rawStreamDir / meta, ec))
                fs::copy_file(rawStreamDir / meta, stream / meta, fs::copy_options::overwrite_existing, ec);
        }
        return (stream / "batch_0").string();
    };
    // File name suffix of an output (classic only: RVF streams keep the input stem).
    auto suffixed = [&](const std::string& suffix) { return rvfLayout ? std::string() : suffix; };
    if (rvfLayout) {
        printf("Output layout: RVF streams %s_lf_* in %s\n", streamId.c_str(), results.c_str());
        if (storeColor) printf("store_color_coded_maps is ignored with saving.layout: rvf\n");
    }

    std::string sDestDepth, sDestDepthColor, sDestDepthFilled, sDestDepthFilledColor;
    std::string sDestDepthVar, sDestDepthVarColor, sDestIntensity, sDestIntensityColor;
    const bool storeColorMaps = storeColor && !rvfLayout;
    if (storeDepthPng) {
        sDestDepth = outputDir("Images_Depth", "depth_unfilled");
        sDestDepthFilled = outputDir("Images_Depth_Filled", "depth");
        if (storeColorMaps) {
            sDestDepthColor = outputDir("Images_Depth_color", "");
            sDestDepthFilledColor = outputDir("Images_Depth_Filled_color", "");
        }
    }
    if (storeDepthVar) {
        sDestDepthVar = outputDir("Images_DepthVar", "variance");
        if (storeColorMaps) sDestDepthVarColor = outputDir("Images_DepthVar_color", "");
    }
    if (storeIntensity) {
        sDestIntensity = outputDir("Images_Focused", "focus");
    }
    if (storeIntensityColor) {
        sDestIntensityColor = outputDir("Images_Focused_color", "focus_color");
    }
    std::string sDestPreprocessed;
    if (storePreprocessed) {
        sDestPreprocessed = outputDir("Images_Preprocessed", "preprocessed");
    }

    // collect input image files
    std::vector<std::string> imageFiles;
    for (const auto& e : fs::directory_iterator(sRawImagePath)) {
        if (!e.is_regular_file()) continue;
        const std::string name = e.path().filename().string();
        if (checkExtension(name, ".png") || checkExtension(name, ".bmp") || checkExtension(name, ".jpg"))
            imageFiles.push_back(name);
    }
    std::sort(imageFiles.begin(), imageFiles.end());
    if (imageFiles.empty()) {
        printf("No image files found in %s\n", sRawImagePath.c_str());
        return 1;
    }
    printf("%zu image files found.\n", imageFiles.size());

    // Raw frames: flat-field correction (input.flat_field_correction_path, RVF format, on the
    // mosaic), demosaic (input.bayer_pattern) and white image (input.flat_field_image_path)
    // before the depth estimation. Without any of them the images are read as before.
    std::unique_ptr<RawPreprocess> preprocess;
    if (settings.bayerPattern != "none" || !settings.flatFieldImage.empty() ||
        !settings.flatFieldCorrection.empty() || !settings.rawWhiteImage.empty() || storePreprocessed) {
        try {
            preprocess = std::make_unique<RawPreprocess>(settings.bayerPattern, settings.flatFieldImage,
                                                         settings.flatFieldCorrection);
            if (!settings.rawWhiteImage.empty()) preprocess->setRawWhiteImage(settings.rawWhiteImage);
            preprocess->setResample(preprocessedCrop, preprocessedScale);
        } catch (const std::exception& e) {
            printf("%s\n", e.what());
            return 1;
        }
        printf("Raw preprocessing: bayer pattern %s, flat-field correction %s, white image %s\n",
               settings.bayerPattern.c_str(),
               settings.flatFieldCorrection.empty() ? "none" : settings.flatFieldCorrection.c_str(),
               settings.flatFieldImage.empty() ? "none" : settings.flatFieldImage.c_str());
        if (!settings.rawWhiteImage.empty())
            printf("Raw white image (CPU-pipeline preprocessing, raw / (W / max W) on the mosaic): %s\n",
                   settings.rawWhiteImage.c_str());
        if (!settings.flatFieldImage.empty())
            printf("input.flat_field_image_path (white image after the demosaic) is deprecated: use "
                   "input.flat_field_correction_path (on the raw mosaic, before the demosaic).\n");
        if (storePreprocessed)
            printf("Storing the preprocessed images (crop %d,%d %dx%d, scale %d) in %s\n",
                   preprocessedCrop.x, preprocessedCrop.y, preprocessedCrop.width,
                   preprocessedCrop.height, preprocessedScale, sDestPreprocessed.c_str());
    }
    const int greyCode = settings.greyConversion == "rgb2gray"   ? cv::COLOR_RGB2GRAY
                         : settings.greyConversion == "bgr2gray" ? cv::COLOR_BGR2GRAY
                         : (preprocess && preprocess->demosaics()) ? cv::COLOR_BGR2GRAY
                                                                   : cv::COLOR_RGB2GRAY;
    printf("Grey conversion: %s\n", greyCode == cv::COLOR_RGB2GRAY ? "RGB2GRAY" : "BGR2GRAY");
    const int imreadFlags =
        (preprocess && preprocess->demosaics()) ? cv::IMREAD_GRAYSCALE : cv::IMREAD_COLOR;

    // dimensions from the first image
    cv::Mat first = cv::imread(sRawImagePath + "/" + imageFiles[0], imreadFlags);
    if (first.empty()) {
        printf("Could not read first image.\n");
        return 1;
    }
    const int width = first.cols, height = first.rows;

    // Timing: GPU phases recorded by the orchestrator; host load/save here. Shared thread-safe timer.
    StageTimer T;

    // Pipeline resource knobs — tunable via YAML `pipeline:` keys (overridable with env CDE_LOADERS /
    // CDE_SAVERS / CDE_DEPTH), so the same binary adapts to different machines/GPUs without a rebuild.
    //  - loader_threads: decode/convert upcoming images while the GPU works (hides the ~46 ms imread).
    //  - saver_threads:  PNG-encode+write in the background (two is the knee on a 36-core host).
    //  - depth (K):      number of frame slots = independent device-buffer sets, each with its own
    //                    per-thread stream. The saver downloads slot N while the compute thread runs
    //                    slot N+1, so the device->host copy overlaps compute (A/B/C pipeline).
    //                    ~0.5 GB VRAM per slot; default savers+1.
    auto resolveParam = [&](const char* yamlKey, const char* envVar, std::size_t def) -> std::size_t {
        std::size_t v = def;
        if (config["pipeline"] && config["pipeline"][yamlKey])
            v = config["pipeline"][yamlKey].as<std::size_t>();
        if (const char* e = std::getenv(envVar)) {
            const long ev = std::strtol(e, nullptr, 10);
            if (ev >= 1) v = static_cast<std::size_t>(ev);
        }
        return v < 1 ? std::size_t{1} : v;
    };
    const std::size_t numLoaders = resolveParam("loader_threads", "CDE_LOADERS", 2);
    const std::size_t numSavers = resolveParam("saver_threads", "CDE_SAVERS", 2);
    const std::size_t numSlots = resolveParam("depth", "CDE_DEPTH", numSavers + 1);

    // cp_fillDepth hole-fill radius (the dominant ~60% of GPU compute at the CPU-parity value 35).
    // Smaller is ~O(radius^2) cheaper but leaves larger holes unfilled, which the focus synthesis then
    // renders at the default depth (small divergence from CPU). 0 skips the fill. Lowered default for
    // throughput; 35 = exact parity. YAML settings.fill_depth_radius, env CDE_FILL_RADIUS override.
    // With a camera model the CPU uses radius 150 (fillDepthMapCp: useModel_3_0 -> 150).
    const int fillRadius = settings.fillRadius;

    // Hole-fill method for the cp_fillDepth stage. pushpull = O(N) pyramid fill with COMPLETE coverage
    // (every pixel) — fixes the ~40% of holes (large homogeneous regions) the radius scan can't reach,
    // which otherwise render at the default depth and produce TF artifacts. radius = the CPU-parity
    // inverse-distance scan (uses fill_depth_radius). none = skip. YAML settings.fill_method, env
    // CDE_FILL_METHOD override.
    const FillMethod fillMethod = settings.fillMethod;
    if (settings.fillMethodName != "radius" && settings.fillMethodName != "none" &&
        settings.fillMethodName != "pushpull")
        printf("Unknown fill_method '%s'; using pushpull.\n", settings.fillMethodName.c_str());

    // How many times cp_fillDepth runs back-to-back. Extra passes let the radius method fill holes
    // whose neighborhood only became valid through the previous pass; push-pull already reaches
    // every pixel in one pass. YAML settings.fill_depth_iterations, env CDE_FILL_ITERATIONS.
    const int fillIterations = settings.fillIterations;

    // CP outlier-removal factors (both 4 = CPU reference). variance test: invalidate when
    // var > fac * depth^4; neighborhood test: invalidate when (d - mean)^2 > fac * varMean.
    // Larger = more permissive (fewer pixels dropped). YAML settings.outlier_removal_factor /
    // settings.outlier_variance_removal_factor, env CDE_OUTLIER_FAC / CDE_OUTLIER_VAR_FAC.
    const float outlierFac = settings.outlierFac;
    const float outlierVarFac = settings.outlierVarFac;

    // Radius of the post-fill smoothing (only used when smooth_depth_map_after_filling: true):
    // median then mean over a (2r+1)^2 window. 5 = CPU reference (11x11); supported range [1, 10].
    // YAML settings.smooth_filter_radius, env CDE_SMOOTH_RADIUS.
    const int smoothRadius = settings.smoothRadius;

    // Frame slots: K independent orchestrators (each owns its per-frame device buffers + per-thread
    // stream). Geometry is rebuilt per slot — only ~tens of MB, negligible vs the per-frame buffers.
    // Stereo ring cap: limits rings visited per pixel in estimateVirtualDepth. -1 = all rings (full
    // quality). Fewer rings = faster but may leave far pixels without depth. YAML
    // settings.max_stereo_rings, env CDE_MAX_RINGS.
    const int maxRings = settings.maxRings;

    // Output resolution divider: the CP depth map and the totally-focused image are
    // ceil(raw/divider) per dimension. 2 = the CPU reference (DEPTH_IM_RES_DIV); 1 = full raw
    // resolution (~4x the CP/TF compute and memory). YAML settings.depth_image_resolution_divider,
    // env CDE_RES_DIV override.
    float resDiv = settings.resDiv;
    if (resDiv < 1.0f) {
        printf("depth_image_resolution_divider %.2f < 1; using 1.\n", resDiv);
        resDiv = 1.0f;
    }

    // CUDA device selection: which GPU(s) run the estimator. `cuda_device` may be a scalar
    // (all slots on that device; -1 / absent = the default device) or a YAML sequence like
    // [0, 1] to SPREAD the pipeline slots round-robin across those GPUs. Env CDE_CUDA_DEVICE
    // (scalar) overrides to a single device. The estimator validates + binds each device.
    const std::vector<int>& cudaDevices = settings.cudaDevices;
    {
        const auto devices = cde::listCudaDevices();
        printf("CUDA devices (%zu):\n", devices.size());
        for (const auto& d : devices)
            printf("  [%d] %s (%.1f GB)\n", d.index, d.name.c_str(),
                   d.totalMemBytes / (1024.0 * 1024.0 * 1024.0));
        if (cudaDevices.empty())
            printf("Using CUDA device: default\n");
        else if (cudaDevices.size() == 1)
            printf("Using CUDA device: %d\n", cudaDevices[0]);
        else {
            printf("Spreading %zu slots across CUDA devices:", numSlots);
            for (std::size_t s = 0; s < numSlots; ++s)
                printf(" %d", cudaDevices[s % cudaDevices.size()]);
            printf("\n");
        }
    }

    std::vector<std::unique_ptr<LfDepthEstimation>> slots;
    slots.reserve(numSlots);
    for (std::size_t s = 0; s < numSlots; ++s) {
        const int dev = cudaDevices.empty() ? -1 : cudaDevices[s % cudaDevices.size()];
        auto e = std::make_unique<LfDepthEstimation>(width, height, dev);
        e->setResolutionDivider(resDiv);  // before setGeometry: sizes the CP/TF buffers
        if (!e->setGeometry(sCalibDataPath)) return 1;
        if (useCameraModel &&
            !e->setCameraModel(sCameraModel, useCentralPerspectiveProjection, posProjectionPlane))
            return 1;
        e->setFillRadius(fillRadius);
        e->setFillMethod(fillMethod);
        e->setFillIterations(fillIterations);
        e->setOutlierRemovalFactor(outlierFac);
        e->setOutlierVarianceRemovalFactor(outlierVarFac);
        e->setSmoothRadius(smoothRadius);
        e->setMaxRings(maxRings);
        e->setTimer(&T);
        slots.push_back(std::move(e));
    }
    const int wOut = slots[0]->widthOut(), hOut = slots[0]->heightOut();
    printf("resolution divider: %.2f -> output %d x %d\n", resDiv, wOut, hOut);
    if (fillMethod == FillMethod::Radius)
        printf("cp_fillDepth: radius method, radius %d%s, %d iteration%s\n", fillRadius,
               fillRadius == 0 ? " (skipped)"
               : fillRadius == (useCameraModel ? 150 : 35) ? " (CPU parity)" : "",
               fillIterations, fillIterations > 1 ? "s" : "");
    else
        printf("cp_fillDepth: %s\n", fillMethod == FillMethod::PushPull ? "push-pull (complete fill)"
                                                                        : "none (skipped)");
    printf("cp_outlier factors: variance %.2f, neighborhood %.2f%s\n", outlierVarFac, outlierFac,
           outlierVarFac == 4.0f && outlierFac == 4.0f ? " (CPU reference)" : "");
    if (smoothAfterFilling)
        printf("cp_smooth: radius %d (%dx%d median+mean)\n", smoothRadius, 2 * smoothRadius + 1,
               2 * smoothRadius + 1);
    printf("stereo rings: %s\n", maxRings < 0 ? "all (full quality)" :
           (std::to_string(maxRings) + " (capped)").c_str());

    // A save job just references a finished slot; the saver downloads it (overlapping the next
    // frame's compute), frees the slot, then encodes+writes from its own pinned buffers.
    struct SaveJob {
        int slot;
        std::string stem;
    };

    // Page-locked download buffers, one set per saver thread (reused across jobs) so the async D2H
    // actually overlaps compute. Each holds widthOut*heightOut elements.
    struct Pinned {
        std::size_t n;
        unsigned char* isValid = nullptr;
        float* ivd = nullptr;
        float* var = nullptr;
        unsigned char* focus = nullptr;
        unsigned char* focusColor = nullptr;  // BGR, 3n
        explicit Pinned(std::size_t count, bool color) : n(count) {
            gpuErrchk(cudaHostAlloc(&isValid, n, cudaHostAllocDefault));
            gpuErrchk(cudaHostAlloc(&ivd, n * sizeof(float), cudaHostAllocDefault));
            gpuErrchk(cudaHostAlloc(&var, n * sizeof(float), cudaHostAllocDefault));
            gpuErrchk(cudaHostAlloc(&focus, n, cudaHostAllocDefault));
            if (color) gpuErrchk(cudaHostAlloc(&focusColor, n * 3, cudaHostAllocDefault));
        }
        ~Pinned() {
            cudaFreeHost(isValid); cudaFreeHost(ivd); cudaFreeHost(var); cudaFreeHost(focus);
            if (focusColor) cudaFreeHost(focusColor);
        }
        Pinned(const Pinned&) = delete;
        Pinned& operator=(const Pinned&) = delete;
    };

    // Free-slot pool: indices the compute thread may reuse. A saver returns a slot once its download
    // has completed (before the slow encode), so slots cycle quickly and bound frames in flight.
    std::queue<int> freeSlots;
    for (std::size_t s = 0; s < numSlots; ++s) freeSlots.push(static_cast<int>(s));
    std::mutex fmtx;
    std::condition_variable fNotEmpty;

    std::queue<SaveJob> jobs;
    std::mutex qmtx;
    std::condition_variable qNotEmpty;
    bool saverDone = false;

    auto encodeAndWrite = [&](const std::string& stem, const Pinned& p) {
        std::vector<std::pair<std::string, std::vector<uchar>>> outs;
        {
            ScopedCpuTimer t(T, "save_encode");
            // Encode the (independent) outputs concurrently — building the cv::Mat and PNG-compressing
            // are pure host work reading this saver's pinned buffers (read-only, safe to share across
            // the encode tasks). Writes happen sequentially after.
            std::vector<std::future<std::pair<std::string, std::vector<uchar>>>> futs;
            auto submit = [&](std::string path, std::function<cv::Mat()> build) {
                futs.push_back(std::async(std::launch::async,
                                          [pa = std::move(path), b = std::move(build)]() {
                                              return std::make_pair(pa, encodePng(b()));
                                          }));
            };
            if (storeIntensity)
                submit(sDestIntensity + "/" + stem + suffixed("_focus") + ".png",
                       [&] { return focusMat(p.focus, wOut, hOut); });
            if (storeIntensityColor)
                submit(sDestIntensityColor + "/" + stem + suffixed("_focus_color") + ".png",
                       [&] { return focusColorMat(p.focusColor, wOut, hOut); });
            if (storeDepthPng) {
                submit(sDestDepth + "/" + stem + suffixed("_depth") + ".png",
                       [&] { return depthMat(p.isValid, p.ivd, p.var, wOut, hOut, false, false); });
                submit(sDestDepthFilled + "/" + stem + suffixed("_depth") + ".png",
                       [&] { return depthMat(p.isValid, p.ivd, p.var, wOut, hOut, false, true); });
                if (storeColorMaps) {
                    submit(sDestDepthColor + "/" + stem + "_depth_color.png",
                           [&] { return depthMat(p.isValid, p.ivd, p.var, wOut, hOut, true, false); });
                    submit(sDestDepthFilledColor + "/" + stem + "_depth_color.png",
                           [&] { return depthMat(p.isValid, p.ivd, p.var, wOut, hOut, true, true); });
                }
            }
            if (storeDepthVar) {
                submit(sDestDepthVar + "/" + stem + suffixed("_depthVar") + ".png",
                       [&] { return depthVarMat(p.isValid, p.var, wOut, hOut, false); });
                if (storeColorMaps)
                    submit(sDestDepthVarColor + "/" + stem + "_depthVar_color.png",
                           [&] { return depthVarMat(p.isValid, p.var, wOut, hOut, true); });
            }
            for (auto& fut : futs) outs.push_back(fut.get());
        }
        {
            ScopedCpuTimer t(T, "save_write");
            for (const auto& [path, buf] : outs) writeFile(path, buf);
        }
    };

    auto saverLoop = [&] {
        Pinned pin(static_cast<std::size_t>(wOut) * hOut, storeIntensityColor);  // one reusable set per saver
        for (;;) {
            SaveJob job;
            {
                std::unique_lock<std::mutex> lk(qmtx);
                qNotEmpty.wait(lk, [&] { return saverDone || !jobs.empty(); });
                if (jobs.empty()) return;  // done and drained
                job = std::move(jobs.front());
                jobs.pop();
            }
            // Download the finished slot into this saver's pinned buffers. Runs on the saver thread's
            // own per-thread stream, so it overlaps the compute thread's next-frame kernels.
            {
                ScopedCpuTimer t(T, "save_download");
                slots[job.slot]->downloadResults((storeDepthPng || storeDepthVar) ? pin.isValid : nullptr,
                                                 (storeDepthPng || storeDepthVar) ? pin.ivd : nullptr,
                                                 (storeDepthPng || storeDepthVar) ? pin.var : nullptr,
                                                 storeIntensity ? pin.focus : nullptr);
                if (storeIntensityColor) slots[job.slot]->downloadFocusColor(pin.focusColor);
            }
            // Return the slot for reuse *before* the slow encode — the data now lives in pinned host
            // memory, so the compute thread can immediately reuse this slot's device buffers.
            {
                std::lock_guard<std::mutex> lk(fmtx);
                freeSlots.push(job.slot);
            }
            fNotEmpty.notify_one();
            encodeAndWrite(job.stem, pin);
        }
    };
    std::vector<std::thread> savers;
    savers.reserve(numSavers);
    for (std::size_t s = 0; s < numSavers; ++s) savers.emplace_back(saverLoop);

    // --- Background loaders ----------------------------------------------------------------------
    // imread + grayscale convert are pure host/IO work (~46 ms/image) the GPU does not need. Loader
    // threads prefetch+decode upcoming images into a bounded queue so the next frame is ready while
    // the (single) compute thread runs the current frame's GPU pipeline. Output is keyed by filename
    // stem, so out-of-order loading across loaders is harmless.
    struct LoadedFrame {
        std::string stem;
        cv::Mat gray;  // CV_8UC1, width x height
        cv::Mat bgr;   // CV_8UC3, width x height (only with storeIntensityColor)
    };
    std::queue<LoadedFrame> loaded;
    std::mutex lmtx;
    std::condition_variable lNotFull, lNotEmpty;
    std::atomic<std::size_t> nextIndex{0};
    std::atomic<int> activeLoaders{static_cast<int>(numLoaders)};
    bool loadersDone = false;
    std::atomic<int> skippedFrames{0};
    const std::size_t kLoadedCap = numLoaders + 1;

    auto loaderLoop = [&] {
        for (;;) {
            const std::size_t i = nextIndex.fetch_add(1);
            if (i >= imageFiles.size()) break;
            cv::Mat raw, gray;
            { ScopedCpuTimer t(T, "load_imread"); raw = cv::imread(sRawImagePath + "/" + imageFiles[i], imreadFlags); }
            if (raw.empty() || raw.cols != width || raw.rows != height) {
                printf("  skipped %s (read error or wrong dimensions).\n", imageFiles[i].c_str());
                ++skippedFrames;
                continue;
            }
            if (preprocess) {
                ScopedCpuTimer t(T, "load_preprocess");
                try {
                    cv::Mat bgr;
                    preprocess->apply(raw, bgr);
                    raw = std::move(bgr);
                    if (storePreprocessed) {
                        cv::Mat out;
                        preprocess->resample(raw, out);
                        const std::string name = imageFiles[i].substr(0, imageFiles[i].find_last_of('.'));
                        cv::imwrite(sDestPreprocessed + "/" + name + suffixed("_Preprocessed") + ".png", out);
                    }
                } catch (const std::exception& e) {
                    printf("  skipped %s (%s).\n", imageFiles[i].c_str(), e.what());
                    ++skippedFrames;
                    continue;
                }
            }
            // Grey for the estimator (input.grey_conversion). auto: colour input as the CPU
            // reference converts it (RGB2GRAY on OpenCV's BGR, kept for parity); a mosaic this
            // binary demosaiced itself like RVF's lf-depth module (BGR2GRAY, luminance).
            // rgb2gray reproduces the CPU pipeline on raw input (its preprocessed BGR files are
            // read and converted with RGB2GRAY).
            {
                ScopedCpuTimer t(T, "load_cvt");
                cv::cvtColor(raw, gray, greyCode);
            }
            cv::Mat bgr;
            if (storeIntensityColor) bgr = raw;  // BGR: imread colour or this binary's demosaic
            if (useCameraModel) {
                // CPU loadImage: undistort the grayscale image (cv::remap) before the gradient.
                ScopedCpuTimer t(T, "load_undistort");
                cv::Mat undist;
                slots[0]->undistortRawImage(gray, undist);
                gray = std::move(undist);
                if (storeIntensityColor) {
                    slots[0]->undistortRawImage(bgr, undist);
                    bgr = std::move(undist);
                }
            }
            LoadedFrame lf;
            lf.stem = imageFiles[i].substr(0, imageFiles[i].find_last_of("0123456789") + 1);
            lf.gray = std::move(gray);
            lf.bgr = std::move(bgr);
            {
                std::unique_lock<std::mutex> lk(lmtx);
                lNotFull.wait(lk, [&] { return loaded.size() < kLoadedCap; });
                loaded.push(std::move(lf));
                lNotEmpty.notify_one();
            }
        }
        if (activeLoaders.fetch_sub(1) == 1) {  // last loader out -> signal end-of-stream
            std::lock_guard<std::mutex> lk(lmtx);
            loadersDone = true;
            lNotEmpty.notify_all();
        }
    };
    std::vector<std::thread> loaders;
    loaders.reserve(numLoaders);
    for (std::size_t s = 0; s < numLoaders; ++s) loaders.emplace_back(loaderLoop);
    printf("Pipeline: %zu loaders, %zu savers\n", numLoaders, numSavers);

    // --- Compute thread (this one): single GPU issuer. Pulls a decoded frame + a free slot, runs
    // upload + gradient + estimate on that slot, then hands the slot to the saver pool (which
    // downloads it, overlapping this thread's next frame). ---
    const auto wallStart = std::chrono::steady_clock::now();
    std::size_t processed = 0;
    for (;;) {
        LoadedFrame lf;
        {
            std::unique_lock<std::mutex> lk(lmtx);
            lNotEmpty.wait(lk, [&] { return loadersDone || !loaded.empty(); });
            if (loaded.empty()) break;  // loaders done and drained
            lf = std::move(loaded.front());
            loaded.pop();
            lNotFull.notify_one();
        }
        int slot;
        {
            std::unique_lock<std::mutex> lk(fmtx);
            fNotEmpty.wait(lk, [&] { return !freeSlots.empty(); });
            slot = freeSlots.front();
            freeSlots.pop();
        }
        ++processed;
        printf("Computing image %zu: %s (slot %d)\n", processed, lf.stem.c_str(), slot);

        LfDepthEstimation& est = *slots[slot];
        bool ok;
        {
            ScopedCpuTimer t(T, "load_upload");
            // The color image first: the synthesis blends it whenever one is loaded.
            ok = !storeIntensityColor || est.loadImageColor(lf.bgr, /*alreadyUndistorted=*/true);
            ok = ok && est.loadImage(lf.gray, /*alreadyUndistorted=*/true);
        }
        if (ok) {
            est.computeGradient();  // records "gradient"
            ScopedCpuTimer t(T, "estimate");
            ok = est.estimate(smoothAfterFilling);
        }
        if (!ok) {  // (unreachable in practice: the loader already validated the frame) — recycle slot
            ++skippedFrames;
            { std::lock_guard<std::mutex> lk(fmtx); freeSlots.push(slot); }
            fNotEmpty.notify_one();
            continue;
        }
        {
            std::lock_guard<std::mutex> lk(qmtx);
            jobs.push(SaveJob{slot, std::move(lf.stem)});
        }
        qNotEmpty.notify_one();
    }
    for (auto& l : loaders) l.join();

    // Signal end-of-stream and wait for the savers to drain the queue.
    {
        std::lock_guard<std::mutex> lk(qmtx);
        saverDone = true;
        qNotEmpty.notify_all();
    }
    for (auto& s : savers) s.join();
    const double wallMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wallStart).count();

    T.report("Per-stage timing over all images (ms)");
    if (processed > 0) {
        const double n = static_cast<double>(processed);
        printf("End-to-end: %zu images in %.1f ms  (%.1f ms/image, %.2f img/s)\n", processed, wallMs,
               wallMs / n, 1000.0 * n / wallMs);
    }
    printf("Done. Output written to %s\n", results.c_str());
    if (skippedFrames > 0) {
        printf("%d of %zu frames were skipped (see above).\n", skippedFrames.load(), imageFiles.size());
        return 2;
    }
    return 0;
}
