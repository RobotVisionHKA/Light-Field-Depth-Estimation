// FlatFieldCorrection.h - load/apply a plenoptic flat-field (photometric) correction in
// the Robot Vision Framework format: 16-bit PNG + .json sidecar (correction_scale).
// Verbatim copy of robot-vision-framework-cpp/include/robot_vision_framework/io/
// FlatFieldCorrection.h so that the module applies exactly the correction RVF computes
// (PhotometricCalibrationTask) and exports to it (artifact: vignetting, format: flat_field).
// RVF is not public yet; its release is planned. Until then the RVF and Python paths named
// in this header are not available and this copy is the reference.
//
// correction produced by the companion Python framework.
//
// C++ port of the *application* side of
//   robotVisionFramework/io/formats/photometric_calibration.py  (load)
//   robotVisionFramework/core/photometric_calibration.py::apply_photometric_correction
//
// The correction is a per-pixel multiplicative map that flattens the
// bright-dome-per-microlens vignetting of a raw plenoptic (Bayer) frame. It is
// persisted as a 16-bit single-channel PNG plus a JSON sidecar (<png>.json):
// the PNG holds  round(correction / scale * 65535)  and the sidecar carries the
// `correction_scale` needed to reconstruct the float map (values span
// [1.0, several hundred], so a single scale factor brings the max into uint16).
// Loading is the inverse:  map = png16 * (scale / 65535).
//
// Application (matching the Python function) is a plain element-wise multiply:
//   corrected = clip(raw * map, 0, dtypeMax) cast back to raw's dtype.
// The map is full resolution (Bayer already stitched in), so no debayer logic is
// needed — it is applied directly to the single-channel raw mosaic. The multiply
// is strip-tiled (see applyFlatFieldCorrectionInto) so the float intermediate
// stays cache-resident instead of streaming a full-frame scratch through RAM —
// at 32.5 MP this is ~8x faster than the naive three-pass form and the
// difference between dropping frames and keeping up with the camera.
//
// Header-only: uses only cv::imread + yaml-cpp (yaml-cpp parses JSON — it is the
// project's structured-config parser), both already linked wherever this is used.
//

#ifndef FLATFIELDCORRECTION_H
#define FLATFIELDCORRECTION_H

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <string>

namespace vision {

/**
 * @brief Apply a flat-field correction map into a caller-provided destination.
 *
 * Semantics match Python `apply_photometric_correction`: promote @p raw to
 * float, multiply by @p correctionMap, clamp back to @p raw's integer range
 * (OpenCV's saturate_cast on the cast-back does the clip). Both inputs must be
 * single-channel and the same size; the map may be CV_32F or CV_64F.
 *
 * The work is strip-tiled: cv::parallel_for_ over row bands, each band doing
 * convert -> multiply-with-fused-cast while its float scratch is cache-hot.
 * The naive full-frame form (convert all, multiply all, cast all) streams a
 * width*height*4B scratch through RAM three times and allocates it per call —
 * at boA6500 geometry (6560x4948) that is ~103 ms/frame vs ~13 ms tiled.
 *
 * @param dst  Reused across calls when already the right size/type (e.g. a
 *             pooled output frame's payload) — no per-frame allocation.
 * @return false if the inputs are incompatible (empty, multi-channel, or size
 *         mismatch); @p dst is untouched. A streaming caller skips+counts this
 *         rather than throwing (the Python function raises ValueError; a
 *         per-frame worker must not).
 *
 * Numeric note: OpenCV rounds on the cast-back (saturate_cast) where NumPy
 * `astype` truncates — a sub-DN difference, negligible for a flat-field
 * correction.
 */
inline bool applyFlatFieldCorrectionInto(const cv::Mat& raw, const cv::Mat& correctionMap,
                                         cv::Mat& dst) {
    if (raw.empty() || correctionMap.empty()) return false;
    if (raw.channels() != 1 || correctionMap.channels() != 1) return false;
    if (raw.size() != correctionMap.size()) return false;

    cv::Mat mapF;
    if (correctionMap.type() == CV_32F) mapF = correctionMap;
    else                                correctionMap.convertTo(mapF, CV_32F);

    dst.create(raw.size(), raw.type());
    const int dtype = raw.type();
    cv::parallel_for_(cv::Range(0, raw.rows), [&](const cv::Range& r) {
        cv::Mat outB = dst.rowRange(r.start, r.end);
        cv::Mat f;
        raw.rowRange(r.start, r.end).convertTo(f, CV_32F);
        // Fused: multiply in float, saturate_cast to dtype on the store pass.
        cv::multiply(f, mapF.rowRange(r.start, r.end), outB, 1.0, dtype);
    }, cv::getNumThreads());
    return true;
}

/// Allocating convenience wrapper around applyFlatFieldCorrectionInto: returns
/// the corrected image, or an EMPTY Mat if the inputs are incompatible.
inline cv::Mat applyFlatFieldCorrection(const cv::Mat& raw, const cv::Mat& correctionMap) {
    cv::Mat corrected;
    if (!applyFlatFieldCorrectionInto(raw, correctionMap, corrected)) return cv::Mat();
    return corrected;
}

/**
 * @brief A loaded multiplicative flat-field correction plus its regime tags.
 *
 * `correction` is the reconstructed CV_32FC1 map (full resolution). The
 * remaining fields are metadata for the caller's bookkeeping and are not needed
 * to apply the correction.
 */
struct FlatFieldCorrection {
    cv::Mat correction;                 ///< CV_32FC1 multiplicative map, full resolution
    double  scale = 1.0;                ///< correction_scale from the sidecar

    // Optional metadata (from the JSON sidecar; absent/null -> unset).
    double                pixelTarget = 0.0;   ///< DN value valid pixels are pulled to ("target")
    std::string           pixelFormat;         ///< image format the correction applies to
    std::optional<double> gain;                ///< analog gain of the source stack
    std::optional<double> exposureUs;          ///< exposure of the source stack (µs)
    std::optional<int>    nSamples;            ///< frames in the source stack

    /// Apply this correction to @p raw (see applyFlatFieldCorrection).
    cv::Mat apply(const cv::Mat& raw) const {
        return applyFlatFieldCorrection(raw, correction);
    }
};

/**
 * @brief Load a FlatFieldCorrection from a 16-bit PNG + JSON sidecar.
 *
 * Reads @p pngPath with IMREAD_UNCHANGED (must be CV_16UC1) and its sidecar at
 * `<pngPath>.json` (parsed with yaml-cpp — JSON is a YAML subset). Reconstructs
 * `out.correction = png16 * (correction_scale / 65535)` and fills the metadata.
 *
 * @return true on success; false with @p error set (missing/unreadable PNG,
 *         wrong PNG type, missing sidecar, missing `correction_scale`, or a
 *         parse error).
 */
inline bool loadFlatFieldCorrection(const std::string& pngPath,
                                    FlatFieldCorrection& out,
                                    std::string& error) {
    const cv::Mat png = cv::imread(pngPath, cv::IMREAD_UNCHANGED);
    if (png.empty()) {
        error = "Could not read correction PNG: " + pngPath;
        return false;
    }
    if (png.type() != CV_16UC1) {
        error = "Correction PNG must be 16-bit single-channel (CV_16UC1): " + pngPath;
        return false;
    }

    const std::string sidecarPath = pngPath + ".json";
    if (!std::filesystem::is_regular_file(sidecarPath)) {
        error = "Sidecar JSON not found: " + sidecarPath +
                " — cannot reconstruct the correction without correction_scale.";
        return false;
    }

    double scale = 1.0;
    try {
        const YAML::Node meta = YAML::LoadFile(sidecarPath);
        if (!meta["correction_scale"]) {
            error = "Sidecar missing 'correction_scale': " + sidecarPath;
            return false;
        }
        scale = meta["correction_scale"].as<double>();

        if (meta["target"])       out.pixelTarget = meta["target"].as<double>();
        if (meta["pixel_format"]) out.pixelFormat = meta["pixel_format"].as<std::string>();
        if (meta["gain"] && !meta["gain"].IsNull())
            out.gain = meta["gain"].as<double>();
        if (meta["exposure_us"] && !meta["exposure_us"].IsNull())
            out.exposureUs = meta["exposure_us"].as<double>();
        if (meta["n_samples"] && !meta["n_samples"].IsNull())
            out.nSamples = meta["n_samples"].as<int>();
    } catch (const std::exception& e) {
        error = "Failed to parse sidecar " + sidecarPath + ": " + e.what();
        return false;
    }

    out.scale = scale;
    png.convertTo(out.correction, CV_32F, scale / 65535.0);
    error.clear();
    return true;
}

/**
 * @brief Persist a FlatFieldCorrection as a 16-bit PNG + JSON sidecar.
 *
 * The exact inverse of loadFlatFieldCorrection and a faithful port of the Python
 * saver: picks `scale = max(correction)` so the brightest correction maps to
 * 65535, writes `png16 = round(correction / scale * 65535)` (OpenCV convertTo
 * rounds + clamps), and writes `<pngPath>.json` with `correction_scale` plus the
 * regime metadata (gain/exposure/n_samples emitted as JSON `null` when unset).
 * Numbers are written at full double precision so the load round-trip stays
 * within one quantisation step (scale/65535).
 *
 * @return true on success; false with @p error set (bad map, imwrite failure, or
 *         sidecar write failure).
 */
inline bool saveFlatFieldCorrection(const FlatFieldCorrection& fc,
                                    const std::string& pngPath,
                                    std::string& error) {
    if (fc.correction.empty() || fc.correction.channels() != 1) {
        error = "correction map must be a non-empty single-channel image";
        return false;
    }
    cv::Mat mapF;
    if (fc.correction.type() == CV_32F) mapF = fc.correction;
    else                                fc.correction.convertTo(mapF, CV_32F);

    double minv = 0.0, maxv = 0.0;
    cv::minMaxLoc(mapF, &minv, &maxv);
    double scale = maxv;                 // Python convention: max correction -> 65535
    if (!(scale > 0.0)) scale = 1.0;     // all-zero/degenerate guard

    cv::Mat png16;
    mapF.convertTo(png16, CV_16U, 65535.0 / scale);  // round(correction/scale*65535), clamped

    try {
        if (!cv::imwrite(pngPath, png16)) {
            error = "cv::imwrite failed for " + pngPath;
            return false;
        }
    } catch (const std::exception& e) {
        error = std::string("cv::imwrite threw for ") + pngPath + ": " + e.what();
        return false;
    }

    const auto num = [](double v) {
        std::ostringstream ss;
        ss << std::setprecision(std::numeric_limits<double>::max_digits10) << v;
        return ss.str();
    };

    const std::string sidecarPath = pngPath + ".json";
    std::ofstream js(sidecarPath);
    if (!js) {
        error = "could not open sidecar for write: " + sidecarPath;
        return false;
    }
    js << "{\n";
    js << "  \"correction_scale\": " << num(scale) << ",\n";
    js << "  \"target\": " << num(fc.pixelTarget) << ",\n";
    js << "  \"pixel_format\": \"" << fc.pixelFormat << "\",\n";
    js << "  \"gain\": " << (fc.gain ? num(*fc.gain) : "null") << ",\n";
    js << "  \"exposure_us\": " << (fc.exposureUs ? num(*fc.exposureUs) : "null") << ",\n";
    js << "  \"n_samples\": " << (fc.nSamples ? std::to_string(*fc.nSamples) : "null") << "\n";
    js << "}\n";
    js.close();
    if (!js) {
        error = "failed writing sidecar " + sidecarPath;
        return false;
    }
    error.clear();
    return true;
}

} // namespace vision

#endif // FLATFIELDCORRECTION_H
