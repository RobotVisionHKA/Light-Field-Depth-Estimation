// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
//
// plugin.cpp - RVF external-module ("xmod") plugin wrapping the CUDA light-field
// depth estimator.
//
// Implements the seven rvf_xmod_* symbols of ExternalModuleApi.h (ABI v1) around
// one LfDepthEstimation instance per context. RVF creates one context per worker
// thread, which maps exactly onto the estimator's slot model (one instance per
// pipeline slot, per-thread default streams, cudaSetDevice re-bound at every
// entry). The estimator is constructed lazily on the FIRST frame because its
// constructor needs the frame dimensions; a later resolution change is a hard
// error (the MLA calibration is resolution-specific) and parks the module.
//
// Configuration: either per key (the manifest's config entries), or `settings_file` -
// the estimator's YAML settings file (schema of `CudaDepthEstimation <settings.yaml>`,
// src/Settings/SettingsFile.h). With a settings file, the file supplies the MLA
// calibration, the settings: block, the Bayer pattern and the flat-field image; the
// per-key values of those are ignored (RVF passes every manifest default, so they could
// not be told apart from deliberate overrides). color / emit_variance / double_web /
// apply_flat_field stay per key; the file's cuda_device applies when the host passes no
// device (-1). Relative paths in the file resolve against the file's directory
// (loadDepthSettingsFile).
//
// Camera model: only through the settings file (its camera_model: block, as in the CLI).
// With use_camera_model the estimator gets the plenoptic model 3.0 (setCameraModel after
// setGeometry): the raw image is undistorted on load, the stereo uses the model's
// baselines, and with use_central_perspective_projection depth and focus are projected
// onto the plane at position_projection_plane * B. The outputs keep their size.
//
// Raw input: with a Bayer pattern the plugin takes the raw MONO8 mosaic and demosaics it
// itself. `flat_field_correction` is RVF's photometric calibration of the camera (16-bit
// PNG + .json sidecar, declared below as calibration artifact `vignetting` so RVF exports
// the store's file and fills the key); it is applied to the raw mosaic before the
// demosaic (core/FlatFieldCorrection.h, RVF's own code). `flat_field_image` (legacy) is a
// BGR white image applied after the demosaic with the same semantics (core/RawPreprocess.h).
// Inside RVF keep bayer_pattern at none when RVF already demosaics the stream from its
// pixel format; a stream recorded as Mono8 from a colour sensor needs the pattern.
// With the flat-field correction and bayer_pattern none the module asks RVF for RAW8:
// the mosaic as captured (a BayerXX8 stream is not demosaiced) with its pattern per
// frame (RvfXmodFrameIn.cfa), so the correction works on every 8-bit camera stream.
//
// Declared outputs (shaped by config at describe time, order fixed):
//   depth        F32   inverse virtual depth, NaN = invalid (ScalarMap32f)
//   variance     F32   NaN = invalid                          (if emit_variance)
//   focus        MONO8 totally-focused image
//   focus_color  BGR8  color totally-focused image            (if color)
//
// Call order replicated from the RVF in-tree LfDepthProcessor it replaces:
// loadImageColor BEFORE loadImage (the color synthesis checks colorImageLoaded_
// during the grayscale upload), then computeGradient -> estimate -> downloads,
// then NaN-mark invalid pixels in depth/variance.
//

#include "ExternalModuleApi.h"

#include <sys/stat.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core/mat.hpp>
#include <opencv2/imgproc.hpp>

#include "core/LfDepthEstimation.h"
#include "core/RawPreprocess.h"
#include "Settings/SettingsFile.h"

namespace {

constexpr const char* kPluginVersion = "1.3.0";

// last_error(NULL) reports create/get_info failures; the ABI requires TLS so
// concurrent creates don't race.
thread_local std::string g_tlsError;

bool parseBool(const std::string& v, bool& out) {
    if (v == "1" || v == "true" || v == "yes" || v == "on") { out = true; return true; }
    if (v == "0" || v == "false" || v == "no" || v == "off") { out = false; return true; }
    return false;
}

bool parseInt(const std::string& v, int& out) {
    try { size_t p = 0; out = std::stoi(v, &p); return p == v.size(); }
    catch (...) { return false; }
}

bool parseFloat(const std::string& v, float& out) {
    try { size_t p = 0; out = std::stof(v, &p); return p == v.size(); }
    catch (...) { return false; }
}

}  // namespace

// Opaque context of the C ABI. One per RVF worker thread; fully self-contained
// (no mutable globals besides g_tlsError), so several contexts run concurrently.
struct RvfXmodContext {
    // --- configuration, parsed at create ---
    std::string calibXml;  // resolved absolute path
    float resDiv = 2.0f;
    FillMethod fillMethod = FillMethod::PushPull;
    int fillRadius = 17;
    int fillIterations = 1;
    float outlierFac = 4.0f;
    float outlierVarFac = 4.0f;
    bool smoothAfterFilling = false;
    int smoothRadius = 5;
    int maxRings = -1;
    bool doubleWeb = true;
    bool color = true;
    bool emitVariance = true;
    bool applyFlatField = true;  // false: the input is already flat-field corrected
    std::string bayerPattern = "none";
    std::string flatFieldImage;
    std::string flatFieldCorrection;
    std::string settingsFile;
    // Camera model 3.0 (settings file only); empty = none.
    std::string cameraModelXml;  // resolved absolute path
    bool useProjection = false;  // central perspective projection of depth / focus
    float posProjectionPlane = 2.0f;  // in units of B
    int device = -1;  // from RvfXmodCreateParams.device_index
    std::unique_ptr<RawPreprocess> pre;  // demosaic / flat-field; null = frames as delivered

    // --- declared-output index map, fixed at describe ---
    int idxDepth = -1, idxVariance = -1, idxFocus = -1, idxFocusColor = -1;
    uint32_t numOutputs = 0;

    // --- estimator, lazily built at first process (ctor needs frame dims) ---
    std::unique_ptr<LfDepthEstimation> est;
    int estW = 0, estH = 0;

    // --- persistent plugin-owned output buffers (the ABI requires returned
    // buffers to stay valid until the next process/destroy on this context;
    // sized once at estimator init -> zero per-frame allocation) ---
    std::vector<float> depth, variance;
    std::vector<unsigned char> focus, focusColor, isValid;
    cv::Mat bgrScratch, grayScratch, preScratch;  // input staging (contiguous copies)

    std::string lastError;
};

namespace {

int32_t fail(RvfXmodContext* ctx, std::string msg) {
    if (ctx) ctx->lastError = std::move(msg);
    else g_tlsError = std::move(msg);
    return 1;
}

// Parse one config KV onto the context. Unknown keys are ignored (forward
// compatibility with probe --kv extras); invalid values fail create.
int32_t applyConfig(RvfXmodContext* c, const std::string& key, const std::string& val) {
    auto bad = [&](const char* expect) {
        return fail(nullptr, "config '" + key + "': invalid value '" + val + "' (" + expect + ")");
    };
    if (key == "calibration_xml") { c->calibXml = val; return 0; }
    if (key == "resolution_divider") return parseFloat(val, c->resDiv) ? 0 : bad("float >= 1");
    if (key == "fill_method") {
        if (val == "pushpull") c->fillMethod = FillMethod::PushPull;
        else if (val == "radius") c->fillMethod = FillMethod::Radius;
        else if (val == "none") c->fillMethod = FillMethod::None;
        else return bad("pushpull|radius|none");
        return 0;
    }
    if (key == "fill_radius") return parseInt(val, c->fillRadius) ? 0 : bad("int");
    if (key == "fill_iterations") return parseInt(val, c->fillIterations) ? 0 : bad("int");
    if (key == "outlier_removal_factor") return parseFloat(val, c->outlierFac) ? 0 : bad("float");
    if (key == "outlier_variance_removal_factor")
        return parseFloat(val, c->outlierVarFac) ? 0 : bad("float");
    if (key == "smooth_after_filling") return parseBool(val, c->smoothAfterFilling) ? 0 : bad("bool");
    if (key == "smooth_radius") return parseInt(val, c->smoothRadius) ? 0 : bad("int");
    if (key == "max_rings") return parseInt(val, c->maxRings) ? 0 : bad("int");
    if (key == "double_web") return parseBool(val, c->doubleWeb) ? 0 : bad("bool");
    if (key == "color") return parseBool(val, c->color) ? 0 : bad("bool");
    if (key == "emit_variance") return parseBool(val, c->emitVariance) ? 0 : bad("bool");
    if (key == "apply_flat_field") return parseBool(val, c->applyFlatField) ? 0 : bad("bool");
    if (key == "bayer_pattern") {
        try { RawPreprocess::cfaToOpenCv(val); } catch (...) { return bad("none|RG|GR|GB|BG"); }
        c->bayerPattern = val;
        return 0;
    }
    if (key == "flat_field_image") { c->flatFieldImage = val; return 0; }
    if (key == "flat_field_correction") { c->flatFieldCorrection = val; return 0; }
    return 0;  // unknown key: ignore
}

// Keys a settings file supplies; with settings_file their per-key values are ignored.
bool coveredBySettingsFile(const std::string& key) {
    return key == "calibration_xml" || key == "resolution_divider" || key == "fill_method" ||
           key == "fill_radius" || key == "fill_iterations" || key == "outlier_removal_factor" ||
           key == "outlier_variance_removal_factor" || key == "smooth_after_filling" ||
           key == "smooth_radius" || key == "max_rings" || key == "bayer_pattern" ||
           key == "flat_field_image" || key == "flat_field_correction";
}

// Take the settings file's values (see the header comment).
int32_t applySettingsFile(RvfXmodContext* c, const std::string& path) {
    DepthSettingsFile f;
    try {
        f = loadDepthSettingsFile(path);
    } catch (const std::exception& e) {
        return fail(nullptr, std::string("create: ") + e.what());
    }
    if (f.useCameraModel) {
        // The checks of the CLI (src/main.cpp); the model itself is read with the estimator.
        const std::string& xml = f.cameraModelXml;
        struct stat st {};
        if (xml.size() < 4 || xml.compare(xml.size() - 4, 4, ".xml") != 0 ||
            stat(xml.c_str(), &st) != 0 || !S_ISREG(st.st_mode))
            return fail(nullptr, "create: settings file " + path + ": camera_model."
                                 "camera_model_file_path '" + xml + "' is missing or not an .xml file");
        if (f.useCentralPerspectiveProjection && !f.posProjectionPlaneGiven)
            return fail(nullptr, "create: settings file " + path + ": camera_model."
                                 "position_projection_plane is required with "
                                 "use_central_perspective_projection");
        c->cameraModelXml = xml;
        c->useProjection = f.useCentralPerspectiveProjection;
        c->posProjectionPlane = f.posProjectionPlane;
    }
    c->calibXml = f.calibXml;
    c->resDiv = f.resDiv;
    c->fillMethod = f.fillMethod;
    c->fillRadius = f.fillRadius;
    c->fillIterations = f.fillIterations;
    c->outlierFac = f.outlierFac;
    c->outlierVarFac = f.outlierVarFac;
    c->smoothAfterFilling = f.smoothAfterFilling;
    c->smoothRadius = f.smoothRadius;
    c->maxRings = f.maxRings;
    c->bayerPattern = f.bayerPattern;
    c->flatFieldImage = f.flatFieldImage;
    c->flatFieldCorrection = f.flatFieldCorrection;
    // The host's GPU choice wins; without one (-1) the file's cuda_device (its first entry).
    if (c->device < 0 && !f.cudaDevices.empty() && f.cudaDevices[0] >= 0) c->device = f.cudaDevices[0];
    return 0;
}

// The flat-field correction is set without a Bayer pattern: the host must deliver the raw
// mosaic and name its pattern per frame (RVF's RAW8; RVF demosaics every other format).
bool wantsRaw8(const RvfXmodContext* c) {
    return c->pre && c->pre->correctsRaw() && !c->pre->demosaics();
}

// The input format the plugin asks for: RAW8 (see wantsRaw8); the raw mosaic as MONO8 with
// a configured Bayer pattern (standalone hosts, Mono8-recorded colour streams); else BGR8
// for color and MONO8 otherwise.
int inputFormat(const RvfXmodContext* c) {
    if (wantsRaw8(c)) return RVF_XMOD_FMT_RAW8;
    if (c->pre && c->pre->demosaics()) return RVF_XMOD_FMT_MONO8;
    return c->color ? RVF_XMOD_FMT_BGR8 : RVF_XMOD_FMT_MONO8;
}

// Build the estimator for the first frame's dimensions and size the buffers.
int32_t initEstimator(RvfXmodContext* c, int w, int h) {
    auto est = std::make_unique<LfDepthEstimation>(w, h, c->device);
    est->setResolutionDivider(c->resDiv);  // must precede setGeometry (sizes the output buffers)
    if (!est->setGeometry(c->calibXml, c->doubleWeb))
        return fail(c, "setGeometry failed for calibration '" + c->calibXml +
                           "' (unreadable file or calibration/resolution mismatch)");
    // After setGeometry: the model is checked against the grid and the output raster.
    if (!c->cameraModelXml.empty() &&
        !est->setCameraModel(c->cameraModelXml, c->useProjection, c->posProjectionPlane))
        return fail(c, "setCameraModel failed for camera model '" + c->cameraModelXml +
                           "' (unreadable file, not a version 3.0 model, or its raster does not "
                           "match the resolution divider)");
    est->setFillMethod(c->fillMethod);
    est->setFillRadius(c->fillRadius);
    est->setFillIterations(c->fillIterations);
    est->setOutlierRemovalFactor(c->outlierFac);
    est->setOutlierVarianceRemovalFactor(c->outlierVarFac);
    est->setSmoothRadius(c->smoothRadius);
    est->setMaxRings(c->maxRings);

    const size_t n = static_cast<size_t>(est->widthOut()) * est->heightOut();
    c->depth.resize(n);
    c->variance.resize(c->emitVariance ? n : 0);
    c->focus.resize(n);
    c->focusColor.resize(c->color ? n * 3 : 0);
    c->isValid.resize(n);

    c->est = std::move(est);
    c->estW = w;
    c->estH = h;
    return 0;
}

}  // namespace

extern "C" {

RVF_XMOD_EXPORT uint32_t rvf_xmod_abi_version(void) { return RVF_XMOD_ABI_VERSION; }

RVF_XMOD_EXPORT int32_t rvf_xmod_get_info(RvfXmodInfo* info) {
    if (!info || info->struct_size < sizeof(RvfXmodInfo))
        return fail(nullptr, "get_info: bad RvfXmodInfo");
    info->id = "lf_depth";
    info->name = "Light-Field Depth (CUDA)";
    info->version = kPluginVersion;
    return 0;
}

RVF_XMOD_EXPORT int32_t rvf_xmod_create(const RvfXmodCreateParams* params,
                                        RvfXmodContext** out_ctx) {
    try {
        if (!params || !out_ctx || params->struct_size < sizeof(RvfXmodCreateParams))
            return fail(nullptr, "create: bad RvfXmodCreateParams");
        auto ctx = std::make_unique<RvfXmodContext>();
        ctx->device = params->device_index;

        // settings_file first: it decides which per-key values apply.
        for (uint32_t i = 0; i < params->num_config && params->config; ++i) {
            const RvfXmodKV& kv = params->config[i];
            if (kv.key && kv.value && std::strcmp(kv.key, "settings_file") == 0)
                ctx->settingsFile = kv.value;
        }
        const bool fromFile = !ctx->settingsFile.empty();
        if (fromFile && ctx->settingsFile[0] != '/' && params->bundle_root)
            ctx->settingsFile = std::string(params->bundle_root) + "/" + ctx->settingsFile;
        std::string kvCalibXml;
        for (uint32_t i = 0; i < params->num_config && params->config; ++i) {
            const RvfXmodKV& kv = params->config[i];
            if (!kv.key || !kv.value || std::strcmp(kv.key, "settings_file") == 0) continue;
            if (fromFile && coveredBySettingsFile(kv.key)) {
                if (std::strcmp(kv.key, "calibration_xml") == 0) kvCalibXml = kv.value;
                continue;
            }
            if (applyConfig(ctx.get(), kv.key, kv.value) != 0) return 1;  // g_tlsError set
        }
        if (fromFile) {
            if (applySettingsFile(ctx.get(), ctx->settingsFile) != 0) return 1;
            // A file without an MLA path still takes the per-key one (e.g. RVF's export).
            if (ctx->calibXml.empty()) ctx->calibXml = kvCalibXml;
        }

        if (ctx->calibXml.empty())
            return fail(nullptr, "create: config 'calibration_xml' is required (absolute path "
                                 "or relative to the bundle directory), or a settings_file "
                                 "with input.micro_lens_calibration_file_path");
        // Relative paths resolve against the bundle root, so a bundle can ship
        // per-camera calibrations under <bundle>/calib/.
        if (ctx->calibXml[0] != '/' && params->bundle_root)
            ctx->calibXml = std::string(params->bundle_root) + "/" + ctx->calibXml;
        struct stat st{};
        if (stat(ctx->calibXml.c_str(), &st) != 0 || !S_ISREG(st.st_mode))
            return fail(nullptr, "create: calibration_xml not found: " + ctx->calibXml);

        // apply_flat_field false: the frames come already corrected (e.g. RVF's photometric
        // module's `corrected` stream), so an exported correction must not apply twice.
        if (!ctx->applyFlatField) {
            ctx->flatFieldImage.clear();
            ctx->flatFieldCorrection.clear();
        }
        if (!ctx->flatFieldImage.empty())
            std::fprintf(stderr, "lf-depth: flat_field_image (white image after the demosaic) is "
                                 "deprecated - use flat_field_correction (RVF's correction, "
                                 "applied to the raw mosaic before the demosaic)\n");
        if (ctx->bayerPattern != "none" || !ctx->flatFieldImage.empty() ||
            !ctx->flatFieldCorrection.empty()) {
            if (!ctx->flatFieldImage.empty() && ctx->flatFieldImage[0] != '/' && params->bundle_root)
                ctx->flatFieldImage = std::string(params->bundle_root) + "/" + ctx->flatFieldImage;
            if (!ctx->flatFieldCorrection.empty() && ctx->flatFieldCorrection[0] != '/' && params->bundle_root)
                ctx->flatFieldCorrection = std::string(params->bundle_root) + "/" + ctx->flatFieldCorrection;
            try {
                ctx->pre = std::make_unique<RawPreprocess>(ctx->bayerPattern, ctx->flatFieldImage,
                                                           ctx->flatFieldCorrection);
            } catch (const std::exception& e) {
                return fail(nullptr, std::string("create: ") + e.what());
            }
        }

        // The estimator itself is built lazily at the first frame (its
        // constructor needs the frame dimensions).
        *out_ctx = ctx.release();
        return 0;
    } catch (const std::exception& e) {
        return fail(nullptr, std::string("create: ") + e.what());
    } catch (...) {
        return fail(nullptr, "create: unknown error");
    }
}

RVF_XMOD_EXPORT int32_t rvf_xmod_describe(RvfXmodContext* ctx, RvfXmodIoDesc* desc) {
    if (!ctx) return fail(nullptr, "describe: null context");
    if (!desc || desc->struct_size < sizeof(RvfXmodIoDesc))
        return fail(ctx, "describe: bad RvfXmodIoDesc");

    // BGR8 keeps the color totally-focused output and reproduces the old
    // in-tree processor's Bayer->BGR->GRAY path; MONO8 (color=false) skips the
    // 3x transfer for genuinely monochrome pipelines.
    // A Bayer pattern means the raw mosaic comes in (MONO8) and is demosaiced here; the
    // flat-field correction without one asks RVF for the mosaic as captured (RAW8).
    desc->input_format = inputFormat(ctx);

    uint32_t n = 0;
    auto add = [&](const char* name, RvfXmodPixelFormat fmt) {
        std::snprintf(desc->outputs[n].name, RVF_XMOD_OUTPUT_NAME_MAX, "%s", name);
        desc->outputs[n].format = fmt;
        return static_cast<int>(n++);
    };
    ctx->idxDepth = add("depth", RVF_XMOD_FMT_F32);
    ctx->idxVariance = ctx->emitVariance ? add("variance", RVF_XMOD_FMT_F32) : -1;
    ctx->idxFocus = add("focus", RVF_XMOD_FMT_MONO8);
    ctx->idxFocusColor = ctx->color ? add("focus_color", RVF_XMOD_FMT_BGR8) : -1;
    desc->num_outputs = ctx->numOutputs = n;
    return 0;
}

RVF_XMOD_EXPORT int32_t rvf_xmod_process(RvfXmodContext* ctx, const RvfXmodFrameIn* in,
                                         RvfXmodFrameOut* outs, uint32_t num_outs,
                                         const RvfXmodKV** out_meta, uint32_t* out_meta_count) {
    if (out_meta) *out_meta = nullptr;
    if (out_meta_count) *out_meta_count = 0;
    if (!ctx) return fail(nullptr, "process: null context");
    try {
        // Hosts that predate the raw-input extension send the struct without `cfa`;
        // only RAW8 needs it (checked below).
        if (!in || in->struct_size < offsetof(RvfXmodFrameIn, cfa) || !in->data)
            return fail(ctx, "process: bad RvfXmodFrameIn");
        if (!outs || num_outs != ctx->numOutputs)
            return fail(ctx, "process: outs/num_outs does not match the described outputs");
        const int expectFmt = inputFormat(ctx);
        if (in->format != expectFmt)
            return fail(ctx, "process: unexpected input format " + std::to_string(in->format));
        // RAW8: the frame names its own pattern ("none" = a Mono8 stream).
        int frameCfa = -1;
        if (expectFmt == RVF_XMOD_FMT_RAW8) {
            if (in->struct_size < offsetof(RvfXmodFrameIn, cfa) + sizeof(in->cfa) || !in->cfa)
                return fail(ctx, "process: RAW8 frame without a colour filter array (host "
                                 "predates the raw-input extension)");
            frameCfa = RawPreprocess::cfaToOpenCv(in->cfa);
        }

        if (!ctx->est) {
            if (int32_t rc = initEstimator(ctx, in->width, in->height)) return rc;
        } else if (in->width != ctx->estW || in->height != ctx->estH) {
            return fail(ctx, "process: input resolution changed (" + std::to_string(ctx->estW) +
                                 "x" + std::to_string(ctx->estH) + " -> " +
                                 std::to_string(in->width) + "x" + std::to_string(in->height) +
                                 "); the MLA calibration is resolution-specific — restart the "
                                 "module with a matching source");
        }
        LfDepthEstimation& est = *ctx->est;

        // Wrap the caller-owned input (stride-aware); the estimator uploads raw
        // bytes assuming contiguous rows, so non-contiguous wraps are staged.
        const int cvType = expectFmt == RVF_XMOD_FMT_BGR8 ? CV_8UC3 : CV_8UC1;  // RAW8: 1 channel
        cv::Mat wrapped(in->height, in->width, cvType, const_cast<uint8_t*>(in->data),
                        static_cast<size_t>(in->stride_bytes));
        cv::Mat gray;
        if (ctx->pre) {
            // Raw path: demosaic and/or flat-field to BGR first, then as below.
            if (expectFmt == RVF_XMOD_FMT_RAW8) ctx->pre->apply(wrapped, ctx->preScratch, frameCfa);
            else ctx->pre->apply(wrapped, ctx->preScratch);
            if (ctx->color && !est.loadImageColor(ctx->preScratch))
                return fail(ctx, "process: loadImageColor rejected the frame");
            cv::cvtColor(ctx->preScratch, ctx->grayScratch, cv::COLOR_BGR2GRAY);
            gray = ctx->grayScratch;
        } else if (ctx->color) {
            const cv::Mat* bgr = &wrapped;
            if (!wrapped.isContinuous()) { wrapped.copyTo(ctx->bgrScratch); bgr = &ctx->bgrScratch; }
            // loadImageColor must precede loadImage (color synthesis is armed
            // when the grayscale upload sees colorImageLoaded_).
            if (!est.loadImageColor(*bgr)) return fail(ctx, "process: loadImageColor rejected the frame");
            cv::cvtColor(*bgr, ctx->grayScratch, cv::COLOR_BGR2GRAY);
            gray = ctx->grayScratch;
        } else {
            if (!wrapped.isContinuous()) { wrapped.copyTo(ctx->grayScratch); gray = ctx->grayScratch; }
            else gray = wrapped;
        }
        if (!est.loadImage(gray)) return fail(ctx, "process: loadImage rejected the frame");
        est.computeGradient();
        if (!est.estimate(ctx->smoothAfterFilling)) return fail(ctx, "process: estimate failed");

        est.downloadResults(ctx->isValid.data(), ctx->depth.data(),
                            ctx->emitVariance ? ctx->variance.data() : nullptr, ctx->focus.data());
        if (ctx->color) est.downloadFocusColor(ctx->focusColor.data());

        // NaN = invalid, matching the ScalarMap32f convention of the old
        // in-tree processor (display/recording treat NaN as holes).
        const int wOut = est.widthOut(), hOut = est.heightOut();
        const size_t n = static_cast<size_t>(wOut) * hOut;
        const float kNaN = std::numeric_limits<float>::quiet_NaN();
        for (size_t i = 0; i < n; ++i) {
            if (!ctx->isValid[i]) {
                ctx->depth[i] = kNaN;
                if (ctx->emitVariance) ctx->variance[i] = kNaN;
            }
        }

        auto emit = [&](int idx, const void* data, int channels, int elemBytes) {
            if (idx < 0) return;
            RvfXmodFrameOut& o = outs[idx];
            o.data = data;
            o.width = wOut;
            o.height = hOut;
            o.stride_bytes = wOut * channels * elemBytes;
            o.valid = 1;
        };
        emit(ctx->idxDepth, ctx->depth.data(), 1, 4);
        emit(ctx->idxVariance, ctx->variance.data(), 1, 4);
        emit(ctx->idxFocus, ctx->focus.data(), 1, 1);
        emit(ctx->idxFocusColor, ctx->focusColor.data(), 3, 1);
        return 0;
    } catch (const std::exception& e) {
        // The estimator throws on CUDA errors; exceptions must not cross the C ABI.
        return fail(ctx, std::string("process: ") + e.what());
    } catch (...) {
        return fail(ctx, "process: unknown error");
    }
}

RVF_XMOD_EXPORT void rvf_xmod_destroy(RvfXmodContext* ctx) { delete ctx; }

RVF_XMOD_EXPORT const char* rvf_xmod_last_error(const RvfXmodContext* ctx) {
    return ctx ? ctx->lastError.c_str() : g_tlsError.c_str();
}

}  // extern "C"
