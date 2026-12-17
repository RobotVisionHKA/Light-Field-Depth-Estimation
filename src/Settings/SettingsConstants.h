// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#pragma once
//
// Device-safe algorithm constants, mirrored verbatim from the CPU reference
// (LfDepthEstimation/src/Settings.h). Contains ONLY compile-time `#define`s so it
// can be included from both host (.cpp) and device (.cu) translation units.
//
// Keep this header free of host-only includes (OpenCV, RunningStatistics, STL) so
// it stays `__device__`-includable. Runtime-tunable variables live in
// SettingsRuntime.h (host-only).
//
// NOTE: a few macros below (e.g. REG_DIST_VAR) expand to expressions that
// reference the runtime variable `depthSmoothingFactor`. They are faithful to the
// CPU and require that variable to be in scope at the use site. In device code the
// value must be passed into the kernel; do not assume a device global.
//

#define UNZERO(val) (val < 0 ? (val > -1e-10 ? -1e-10 : val) : (val < 1e-10 ? 1e-10 : val))

/** ============== constants for validity handling ======================= */

// validity can take values between 0 and X, where X depends on the abs. gradient at that location:
// it is calculated as VALIDITY_COUNTER_MAX + (absGrad/255)*VALIDITY_COUNTER_MAX_VARIABLE
#define VALIDITY_COUNTER_MAX (5.0f)            // validity will never be higher than this
#define VALIDITY_COUNTER_MAX_VARIABLE (250.0f) // validity will never be higher than this

#define VALIDITY_COUNTER_INC 5             // validity is increased by this on successful stereo
#define VALIDITY_COUNTER_DEC 5             // validity is decreased by this on failed stereo
#define VALIDITY_COUNTER_INITIAL_OBSERVE 5 // initial validity for first observations

#define MIN_BLACKLIST -1 // if blacklist is SMALLER than this, pixel gets ignored. blacklist starts with 0.

#define SUCC_VAR_INC_FAC (1.01f) // before an ekf-update, the variance is increased by this factor.
#define FAIL_VAR_INC_FAC 1.5f    // after a failed stereo observation, the variance is increased by this factor.
#define MAX_VAR (0.5f * 0.5f)    // initial variance on creation; if variance exceeds this, hypothesis is removed.

#define VAR_RANDOM_INIT_INITIAL (0.5f * MAX_VAR) // initial variance for Random Initialization

#define DIVISION_EPS 1e-10f

#define MIN_ABS_GRAD_2_CREATE (5.0f * 5.0f)
#define MIN_ABS_GRAD_2_DECREASE (5.0f * 5.0f)

#define MIN_INV_VIRTUAL_DEPTH (1.0f / 20.0f)
#define MAX_INV_VIRTUAL_DEPTH (1.0f / 2.0f)
#define DEFAULT_INV_VIRTUAL_DEPTH (1.0f / 4.0f)

#define MIN_INV_VIRTUAL_DEPTH_CMAP (1.0f / 15.0f)
#define MAX_INV_VIRTUAL_DEPTH_CMAP (1.0f / 2.0f)

// distance of the sample points used for the stereo descriptor.
#define GRADIENT_SAMPLE_DIST 1.0f

// pixels with too big an error are definitely thrown out.
#define MAX_ERROR_STEREO (800.0f) // maximal photometric error for a successful stereo (sum over 5 squared diffs)
#define DIFF_LENS_TYPE_ERROR_FAC (10.0f)
#define MIN_DISTANCE_ERROR_STEREO (1.5f) // minimal multiplicative gap to 2nd-best match to not be ambiguous.

#define CAMERA_PIXEL_NOISE_2 (10.0f * 10.0f)

#define INTENSITY_ERROR_WEIGHT (1.0f / 400.0f)

// ============== Smoothing and regularization ======================
// distance factor for regularization, used as assumed inverse-depth variance between neighbouring pixels.
// determines the amount of spatial smoothing (small -> more smoothing).
// NOTE: references runtime var `depthSmoothingFactor` (must be in scope at use site).
#define REG_DIST_VAR (0.075f * 0.075f * depthSmoothingFactor * depthSmoothingFactor)

// how strict the merge processes are; multiplied onto the difference (larger -> more restrictive).
#define DIFF_FAC_SMOOTHING (1.0f * 1.0f)
#define DIFF_FAC_OBSERVE (1.0f * 1.0f)
#define DIFF_FAC_PROP_MERGE (1.0f * 1.0f)
#define DIFF_FAC_INCONSISTENT (1.0f * 1.0f)

#define ML_BOARDER 1.0f // Set to 6.0f for the R25 camera

#define PIXEL_PADDING 2.0f

// DEFAULT raw-image -> CP/TF resolution divider (CPU reference value). The runtime value is
// per-map (DepthMapDeviceData::resDiv), set via LfDepthEstimation::setResolutionDivider —
// YAML settings.depth_image_resolution_divider / env CDE_RES_DIV in the CLI drivers.
#define DEPTH_IM_RES_DIV 2.0f

#define MAX_BASE_LINE 50.0f

// For the CP stage these two are runtime-tunable DEFAULTS (LfDepthEstimation
// setOutlier*Factor; YAML settings.outlier_removal_factor / outlier_variance_removal_factor).
// The raw stage still uses OUTLIER_REMOVAL_FAC (with OUTLIER_RADIUS_RAW) at compile time.
#define OUTLIER_REMOVAL_FAC 4.0f
#define OUTLIER_RADIUS_RAW 2

#define OUTLIER_VARIANCE_REMOVAL_FAC 4.0f

#define PIXEL_INCREMENT 1

#define HOLE_FILL_RADIUS_RAW 1
#define HOLE_FILL_RADIUS_CP 1
#define VAL_SUM_MIN_FOR_CREATE (15)      // minimal summed validity over region defined by the radius
#define VAL_SUM_MIN_FOR_KEEP (12)        // minimal summed validity over region defined by the radius
#define VAL_SUM_MIN_FOR_UNBLACKLIST (50) // if summed validity surpasses this, a pixel is un-blacklisted.

#define MAX_NUM_MICRO_LENSES_PER_3DPOINT 16
