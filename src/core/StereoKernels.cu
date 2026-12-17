// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "StereoKernels.cuh"

#include "Settings/SettingsConstants.h"
#include "cuda/cuda_common.cuh"

namespace lfde {
namespace {

constexpr int kBlockX = 16;
constexpr int kBlockY = 16;

// Per-pixel depth hypothesis held in registers/local memory during estimation.
// Mirrors the fields of DepthPixelHypothesis used by the estimation phase.
struct DepthHyp {
    bool isValid;
    int blacklisted;
    int validity_counter;
    int observation_counter;
    float invVirtualDepth;
    float invVirtualDepthVar;
    float longestBaseLine;
};

// Bilinear interpolation, identical to the CPU getInterpolatedElement (GlobalFunctions.h).
__device__ inline float getInterpolatedElement(const float* mat, float x, float y, int width) {
    const int ix = (int)x;
    const int iy = (int)y;
    const float dx = x - ix;
    const float dy = y - iy;
    const float dxdy = dx * dy;
    const float* bp = mat + ix + iy * width;
    return dxdy * bp[1 + width] + (dy - dxdy) * bp[width] + (dx - dxdy) * bp[1] +
           (1 - dx - dy + dxdy) * bp[0];
}

// Mirrors checkEplGrad: enough intensity gradient along the epipolar direction.
__device__ inline bool checkEplGrad(const float* gradX, const float* gradY, int idx, float epx,
                                    float epy) {
    float g = epx * gradX[idx] + epy * gradY[idx];
    g *= g;
    return g > MIN_ABS_GRAD_2_CREATE;
}

// Port of LfDepthEstimation::doStereo (no-camera-model path). Returns the squared match
// error (>= 0) on success, or a negative error code. Outputs invVdepth/var/x_ref/y_ref.
__device__ float doStereo(const StereoInputs& __restrict__ in, int idx, int x, int y,
                          float epx, float epy, float baseLineDist,
                          float min_invVdepth, float max_invVdepth,
                          float& result_invVdepth, float& result_var, float& x_ref_out,
                          float& y_ref_out) {
    const int width = in.grid.width;
    const int height = in.grid.height;
    const float* rawIm = in.image;

    // patch must lie within the image
    const float x_min = (float)x - 2.0f * epx;
    const float x_max = (float)x + 2.0f * epx;
    const float y_min = (float)y - 2.0f * epy;
    const float y_max = (float)y + 2.0f * epy;
    if (x_min < 0 || x_min >= width - 1 || x_max < 0 || x_max >= width - 1 || y_min < 0 ||
        y_min >= height - 1 || y_max < 0 || y_max >= height - 1)
        return -1;

    const bool noInterpolation = (epx == 0 || epy == 0);

    const float mlCenterX = in.grid.lensCenterX[in.grid.mapMlId[idx]];
    const float mlCenterY = in.grid.lensCenterY[in.grid.mapMlId[idx]];

    const float mlCenterX_ref = mlCenterX + epx * baseLineDist;
    const float mlCenterY_ref = mlCenterY + epy * baseLineDist;
    const int mlCenterIdx_ref = (int)mlCenterX_ref + (int)mlCenterY_ref * width;

    if (mlCenterX_ref < 0 || mlCenterX_ref >= width || mlCenterY_ref < 0 || mlCenterY_ref >= height)
        return -1;

    bool sameLensType = true;
    if (in.grid.mapMlType[idx] != in.grid.mapMlType[mlCenterIdx_ref]) sameLensType = false;

    const int mlId_ref = in.grid.mapMlId[mlCenterIdx_ref];

    // --- reference patch around current pixel
    float pix_val_p2, pix_val_p1, pix_val, pix_val_m1, pix_val_m2;
    if (noInterpolation) {
        if (epx == 0) {
            pix_val_m2 = rawIm[idx - 2 * width];
            pix_val_m1 = rawIm[idx - width];
            pix_val = rawIm[idx];
            pix_val_p1 = rawIm[idx + width];
            pix_val_p2 = rawIm[idx + 2 * width];
        } else {
            pix_val_m2 = rawIm[idx - 2];
            pix_val_m1 = rawIm[idx - 1];
            pix_val = rawIm[idx];
            pix_val_p1 = rawIm[idx + 1];
            pix_val_p2 = rawIm[idx + 2];
        }
    } else {
        pix_val_m2 = getInterpolatedElement(rawIm, (float)x - 2.0f * epx, (float)y - 2.0f * epy, width);
        pix_val_m1 = getInterpolatedElement(rawIm, (float)x - 1.0f * epx, (float)y - 1.0f * epy, width);
        pix_val = rawIm[idx];
        pix_val_p1 = getInterpolatedElement(rawIm, (float)x + 1.0f * epx, (float)y + 1.0f * epy, width);
        pix_val_p2 = getInterpolatedElement(rawIm, (float)x + 2.0f * epx, (float)y + 2.0f * epy, width);
    }

    // --- search range
    float x_ref_start = (float)x + (1.0f - max_invVdepth) * epx * baseLineDist;
    float y_ref_start = (float)y + (1.0f - max_invVdepth) * epy * baseLineDist;
    float x_ref_end = (float)x + (1.0f - min_invVdepth) * epx * baseLineDist;
    float y_ref_end = (float)y + (1.0f - min_invVdepth) * epy * baseLineDist;

    x_ref_start -= PIXEL_PADDING * epx;
    y_ref_start -= PIXEL_PADDING * epy;
    x_ref_end += PIXEL_PADDING * epx;
    y_ref_end += PIXEL_PADDING * epy;

    const float vec_mlCenter_x = mlCenterX_ref - x_ref_start;
    const float vec_mlCenter_y = mlCenterY_ref - y_ref_start;
    const float vec_mlCenter_2 = vec_mlCenter_x * vec_mlCenter_x + vec_mlCenter_y * vec_mlCenter_y;
    if (vec_mlCenter_2 > in.grid.lensValidityRadius_2) {
        const float distOnEpl = vec_mlCenter_x * epx + vec_mlCenter_y * epy;
        const float radOnEpl_2 = in.grid.lensValidityRadius_2 - vec_mlCenter_2 + distOnEpl * distOnEpl;
        if (radOnEpl_2 <= 0) return -1;
        const float radOnEpl = sqrtf(radOnEpl_2);
        const float trimFac = ceilf(distOnEpl - radOnEpl);
        x_ref_start += epx * trimFac;
        y_ref_start += epy * trimFac;
    }
    if (x_ref_start - 2.0f * epx < 0 || x_ref_start - 2.0f * epx >= width - 1 ||
        y_ref_start - 2.0f * epy < 0 || y_ref_start - 2.0f * epy >= height - 1 ||
        x_ref_end + 2.0f * epx < 0 || x_ref_end + 2.0f * epx >= width - 1 ||
        y_ref_end + 2.0f * epy < 0 || y_ref_end + 2.0f * epy >= height - 1)
        return -1;

    if (noInterpolation) {
        if (epx == 0) {
            if (y_ref_start < y_ref_end) {
                y_ref_start = (int)y_ref_start;
                y_ref_end = (int)ceilf(y_ref_end);
            } else {
                y_ref_start = (int)ceilf(y_ref_start);
                y_ref_end = (int)y_ref_end;
            }
        } else {
            if (x_ref_start < x_ref_end) {
                x_ref_start = (int)x_ref_start;
                x_ref_end = (int)ceilf(x_ref_end);
            } else {
                x_ref_start = (int)ceilf(x_ref_start);
                x_ref_end = (int)x_ref_end;
            }
        }
    }

    if ((x_ref_end - x_ref_start) * epx + (y_ref_end - y_ref_start) * epy <= 7.0f) return -1;

    // --- matching
    // e[0..4] = current patch error terms; prev[0..4] = previous iteration's terms.
    // Keeping two sets (instead of 10 eNa/eNb scalars) saves 5 float registers while
    // still allowing the cross-product DiffErr needed for subpixel refinement.
    int loopCounter = 0;
    float best_match_x = -1, best_match_y = -1;
    float best_match_err = 1e50f, second_best_match_err = 1e50f;
    float best_match_errPre = -1, best_match_errPost = -1, best_match_DiffErrPre = -1,
          best_match_DiffErrPost = -1;
    bool bestWasLastLoop = false;
    float eeLast = -1;
    float e[5] = {-1,-1,-1,-1,-1}, prev[5] = {-1,-1,-1,-1,-1};
    int loopCBest = -1, loopCSecond = -1;

    float pix_val_p2_ref, pix_val_p1_ref, pix_val_ref, pix_val_m1_ref, pix_val_m2_ref;
    float val_p2_best = 0, val_p1_best = 0, val_best = 0, val_m1_best = 0, val_m2_best = 0;

    const float x_start = x_ref_start + 2.0f * epx;
    const float y_start = y_ref_start + 2.0f * epy;

    if (noInterpolation) {
        const int idx_ref = (int)x_start + (int)y_start * width;
        if (epx == 0) {
            pix_val_m2_ref = rawIm[idx_ref - 2 * width];
            pix_val_m1_ref = rawIm[idx_ref - width];
            pix_val_ref = rawIm[idx_ref];
            pix_val_p1_ref = rawIm[idx_ref + width];
            pix_val_p2_ref = rawIm[idx_ref + 2 * width];
        } else {
            // NOTE: faithfully reproduces a quirk in the CPU reference where the +1/+2
            // neighbours here are read at `idx` (current pixel) rather than `idx_ref`.
            pix_val_m2_ref = rawIm[idx_ref - 2];
            pix_val_m1_ref = rawIm[idx_ref - 1];
            pix_val_ref = rawIm[idx_ref];
            pix_val_p1_ref = rawIm[idx + 1];
            pix_val_p2_ref = rawIm[idx + 2];
        }
    } else {
        pix_val_m2_ref = getInterpolatedElement(rawIm, x_start - 2.0f * epx, y_start - 2.0f * epy, width);
        pix_val_m1_ref = getInterpolatedElement(rawIm, x_start - epx, y_start - epy, width);
        pix_val_ref = getInterpolatedElement(rawIm, x_start, y_start, width);
        pix_val_p1_ref = getInterpolatedElement(rawIm, x_start + epx, y_start + epy, width);
    }

    const int numLoops = (int)ceilf(sqrtf((x_ref_end - x_ref_start) * (x_ref_end - x_ref_start) +
                                          (y_ref_end - y_ref_start) * (y_ref_end - y_ref_start)) -
                                    4.0f);

    for (float x_ref = x_start, y_ref = y_start; loopCounter <= numLoops;
         x_ref += epx, y_ref += epy, loopCounter++) {
        if (noInterpolation) {
            const int idx_ref = (int)x_ref + (int)y_ref * width;
            if (epx == 0)
                pix_val_p2_ref = rawIm[idx_ref + 2 * width];
            else
                pix_val_p2_ref = rawIm[idx_ref + 2];
        } else {
            pix_val_p2_ref = getInterpolatedElement(rawIm, x_ref + 2.0f * epx, y_ref + 2.0f * epy, width);
        }

        prev[0] = e[0]; prev[1] = e[1]; prev[2] = e[2]; prev[3] = e[3]; prev[4] = e[4];
        e[0] = pix_val_p2_ref - pix_val_p2;
        e[1] = pix_val_p1_ref - pix_val_p1;
        e[2] = pix_val_ref    - pix_val;
        e[3] = pix_val_m1_ref - pix_val_m1;
        e[4] = pix_val_m2_ref - pix_val_m2;
        const float ee = e[0]*e[0] + e[1]*e[1] + e[2]*e[2] + e[3]*e[3] + e[4]*e[4];

        if (ee < best_match_err) {
            second_best_match_err = best_match_err;
            loopCSecond = loopCBest;
            best_match_err = ee;
            loopCBest = loopCounter;
            best_match_errPre = eeLast;
            best_match_DiffErrPre = e[0]*prev[0] + e[1]*prev[1] + e[2]*prev[2] + e[3]*prev[3] + e[4]*prev[4];
            best_match_errPost = -1;
            best_match_x = x_ref;
            best_match_y = y_ref;
            val_p2_best = pix_val_p2_ref;
            val_p1_best = pix_val_p1_ref;
            val_best = pix_val_ref;
            val_m1_best = pix_val_m1_ref;
            val_m2_best = pix_val_m2_ref;
            bestWasLastLoop = true;
        } else {
            if (bestWasLastLoop) {
                best_match_errPost = ee;
                best_match_DiffErrPost = e[0]*prev[0] + e[1]*prev[1] + e[2]*prev[2] + e[3]*prev[3] + e[4]*prev[4];
                bestWasLastLoop = false;
            }
            if (ee < second_best_match_err) {
                second_best_match_err = ee;
                loopCSecond = loopCounter;
            }
        }

        eeLast = ee;
        pix_val_m2_ref = pix_val_m1_ref;
        pix_val_m1_ref = pix_val_ref;
        pix_val_ref = pix_val_p1_ref;
        pix_val_p1_ref = pix_val_p2_ref;
    }

    if (best_match_err > MAX_ERROR_STEREO * (sameLensType ? 1.0f : DIFF_LENS_TYPE_ERROR_FAC))
        return -3;

    const int idx_best_match = (int)(best_match_x + 0.5f) + (int)(best_match_y + 0.5f) * width;
    if (mlId_ref != in.grid.mapMlId[idx_best_match]) return -1;

    if ((epx * in.gradientX[idx_best_match] + epy * in.gradientY[idx_best_match]) *
            (epx * in.gradientX[idx_best_match] + epy * in.gradientY[idx_best_match]) <
        MIN_ABS_GRAD_2_DECREASE)
        return -5;

    if (abs(loopCBest - loopCSecond) > 1.0f &&
        MIN_DISTANCE_ERROR_STEREO * best_match_err > second_best_match_err)
        return -2;

    // --- subpixel
    bool didSubpixel = false;
    if (in.doSubPixelStereo) {
        const float gradPre_pre = -(best_match_errPre - best_match_DiffErrPre);
        const float gradPre_this = +(best_match_err - best_match_DiffErrPre);
        const float gradPost_this = -(best_match_err - best_match_DiffErrPost);
        const float gradPost_post = +(best_match_errPost - best_match_DiffErrPost);

        bool interpPost = false;
        bool interpPre = false;

        if (best_match_errPre < 0 || best_match_errPost < 0) {
            return -6;
        } else if ((gradPost_this < 0) ^ (gradPre_this < 0)) {
            // inconsistent gradient: no subpixel
        } else if ((gradPre_pre < 0) ^ (gradPre_this < 0)) {
            if ((gradPost_post < 0) ^ (gradPost_this < 0)) {
                // two zero crossings
            } else {
                interpPre = true;
            }
        } else if ((gradPost_post < 0) ^ (gradPost_this < 0)) {
            interpPost = true;
        } else {
            // no crossing
        }

        if (interpPre) {
            const float d = gradPre_this / (gradPre_this - gradPre_pre);
            best_match_x -= d * epx;
            best_match_y -= d * epy;
            best_match_err = best_match_err - 2 * d * gradPre_this - (gradPre_pre - gradPre_this) * d * d;
            didSubpixel = true;
        } else if (interpPost) {
            const float d = gradPost_this / (gradPost_this - gradPost_post);
            best_match_x += d * epx;
            best_match_y += d * epy;
            best_match_err = best_match_err + 2 * d * gradPost_this + (gradPost_post - gradPost_this) * d * d;
            didSubpixel = true;
        } else {
            if (in.allowOnlySubPixelAccuracy) return -6;
        }
    }
    if (mlId_ref != in.grid.mapMlId[(int)(best_match_x + 0.5f) + width * ((int)(best_match_y + 0.5f))])
        return -1;

    // gradient along epi-polar line
    const float sampleDist = GRADIENT_SAMPLE_DIST * 1.0f;
    float gradAlongLine = 0;
    float tmp = pix_val_p2 - pix_val_p1; gradAlongLine += tmp * tmp;
    tmp = pix_val_p1 - pix_val; gradAlongLine += tmp * tmp;
    tmp = pix_val - pix_val_m1; gradAlongLine += tmp * tmp;
    tmp = pix_val_m1 - pix_val_m2; gradAlongLine += tmp * tmp;
    tmp = val_p2_best - val_p1_best; gradAlongLine += tmp * tmp;
    tmp = val_p1_best - val_best; gradAlongLine += tmp * tmp;
    tmp = val_best - val_m1_best; gradAlongLine += tmp * tmp;
    tmp = val_m1_best - val_m2_best; gradAlongLine += tmp * tmp;
    gradAlongLine /= (sampleDist * sampleDist);

    if (best_match_err < 0) return -7;
    if (best_match_err > MAX_ERROR_STEREO * (sameLensType ? 1.0 : DIFF_LENS_TYPE_ERROR_FAC))
        return -3;

    const float disparity = -((best_match_x - x) * epx + (best_match_y - y) * epy - baseLineDist);
    const float newInvVdepth = disparity / baseLineDist;
    const float alpha = 1.0f / baseLineDist;

    if (newInvVdepth < MIN_INV_VIRTUAL_DEPTH || newInvVdepth > MAX_INV_VIRTUAL_DEPTH) return -7;

    const float potoDispError = 8.0f * CAMERA_PIXEL_NOISE_2 / (gradAlongLine + DIVISION_EPS);
    const float focusDispError =
        8.0f * INTENSITY_ERROR_WEIGHT * best_match_err / (gradAlongLine + DIVISION_EPS);
    const float var =
        alpha * alpha * ((didSubpixel ? 0.05f : 0.5f) * sampleDist * sampleDist + potoDispError + focusDispError);

    result_invVdepth = newInvVdepth;
    result_var = var;
    x_ref_out = best_match_x;
    y_ref_out = best_match_y;
    return best_match_err;
}

// Mirrors observeInverseVirtualDepthCreate (no-model path), operating on a local hyp.
__device__ bool createHyp(DepthHyp& dp, const StereoInputs& in, int idx, int x, int y, float epx,
                          float epy, float baseLineDist) {
    if (!checkEplGrad(in.gradientX, in.gradientY, idx, epx, epy)) return false;
    float nivd = 0, nvar = 0, xr = 0, yr = 0;
    const float err = doStereo(in, idx, x, y, epx, epy, baseLineDist, MIN_INV_VIRTUAL_DEPTH,
                               MAX_INV_VIRTUAL_DEPTH, nivd, nvar, xr, yr);
    if (err == -3 || err == -2) dp.blacklisted--;
    if (err < 0 || nvar > MAX_VAR) return false;

    dp.isValid = true;
    dp.blacklisted = 0;
    dp.validity_counter = VALIDITY_COUNTER_INITIAL_OBSERVE;
    dp.observation_counter = 1;
    dp.invVirtualDepth = nivd;
    dp.invVirtualDepthVar = nvar;
    dp.longestBaseLine = baseLineDist;
    return true;
}

// Mirrors observeInverseVirtualDepthUpdate (no-model path).
__device__ bool updateHyp(DepthHyp& dp, const StereoInputs& in, int idx, int x, int y, float epx,
                          float epy, float baseLineDist) {
    float minIVD = dp.invVirtualDepth - 2 * sqrtf(dp.invVirtualDepthVar);
    if (minIVD < MIN_INV_VIRTUAL_DEPTH) minIVD = MIN_INV_VIRTUAL_DEPTH;
    float maxIVD = dp.invVirtualDepth + 2 * sqrtf(dp.invVirtualDepthVar);
    if (maxIVD > MAX_INV_VIRTUAL_DEPTH) maxIVD = MAX_INV_VIRTUAL_DEPTH;

    if (!checkEplGrad(in.gradientX, in.gradientY, idx, epx, epy)) return false;
    float nivd = 0, nvar = 0, xr = 0, yr = 0;
    const float err = doStereo(in, idx, x, y, epx, epy, baseLineDist, minIVD, maxIVD, nivd, nvar, xr, yr);
    const float diff = nivd - dp.invVirtualDepth;

    if (err == -1) {
        return false;
    } else if (err == -2) {
        dp.validity_counter -= VALIDITY_COUNTER_DEC;
        if (dp.validity_counter < 0) dp.validity_counter = 0;
        dp.invVirtualDepthVar *= FAIL_VAR_INC_FAC;
        if (dp.invVirtualDepthVar > MAX_VAR) {
            dp.isValid = false;
            dp.blacklisted--;
        }
        return false;
    } else if (err == -3) {
        return false;
    } else if (DIFF_FAC_OBSERVE * diff * diff > nvar + dp.invVirtualDepthVar) {
        dp.invVirtualDepthVar *= FAIL_VAR_INC_FAC;
        if (dp.invVirtualDepthVar > MAX_VAR) dp.isValid = false;
        return false;
    } else if (err < 0) {
        return false;
    } else {
        float id_var = dp.invVirtualDepthVar * SUCC_VAR_INC_FAC;
        const float w = nvar / (nvar + id_var);
        const float new_idepth = (1 - w) * nivd + w * dp.invVirtualDepth;
        dp.invVirtualDepth = UNZERO(new_idepth);
        id_var = id_var * w;
        if (id_var < dp.invVirtualDepthVar) dp.invVirtualDepthVar = id_var;
        dp.validity_counter += VALIDITY_COUNTER_INC;
        dp.observation_counter++;
        if (dp.longestBaseLine < baseLineDist) dp.longestBaseLine = baseLineDist;
        return true;
    }
}

// ======================================================================================
// Camera model 3.0 (useModel_3_0 in the CPU reference)
// ======================================================================================

// Port of LfDepthEstimation::doStereo_3_0. ml / mlRef are lens ids. invDepth is the prior
// (-1 when creating a hypothesis). Same return codes as doStereo, minus -5: the 3.0 path has
// no gradient check at the best match.
__device__ float doStereo30(const StereoInputs& __restrict__ in, int idx, int x, int y,
                            float epx, float epy, float baseLineDist, int ml, int mlRef,
                            float invDepth, float min_invVdepth, float max_invVdepth,
                            float& result_invVdepth, float& result_var) {
    const int width = in.grid.width;
    const int height = in.grid.height;
    const float* rawIm = in.image;
    const GridDeviceData& g = in.grid;

    const float x_min = (float)x - 2.0f * epx;
    const float x_max = (float)x + 2.0f * epx;
    const float y_min = (float)y - 2.0f * epy;
    const float y_max = (float)y + 2.0f * epy;
    if (x_min < 0 || x_min >= width - 1 || x_max < 0 || x_max >= width - 1 || y_min < 0 ||
        y_min >= height - 1 || y_max < 0 || y_max >= height - 1)
        return -1;

    const bool sameLensType = (g.lensType[ml] == g.lensType[mlRef]);

    // --- pixel patch (always interpolated on this path)
    const float realVal_m2 = getInterpolatedElement(rawIm, (float)x - 2.0f * epx, (float)y - 2.0f * epy, width);
    const float realVal_m1 = getInterpolatedElement(rawIm, (float)x - 1.0f * epx, (float)y - 1.0f * epy, width);
    const float realVal = rawIm[idx];
    const float realVal_p1 = getInterpolatedElement(rawIm, (float)x + 1.0f * epx, (float)y + 1.0f * epy, width);
    const float realVal_p2 = getInterpolatedElement(rawIm, (float)x + 2.0f * epx, (float)y + 2.0f * epy, width);

    const float mlCx = g.lensCenterX[ml], mlCy = g.lensCenterY[ml];
    const float refCx = g.lensCenterX[mlRef], refCy = g.lensCenterY[mlRef];

    // A partial lens at the border can have its center just outside the image (y in -1.5..-0.5
    // passes undistortedEpipolarLine's rounded check); its truncated center would index row -1.
    // Rejected like the no-model path does (doStereo).
    if (refCx < 0 || refCx >= width || refCy < 0 || refCy >= height) return -1;

    // id of the reference lens as the CPU derives it: truncated (not rounded) center
    const int mlId_ref = g.mapMlId[(int)refCx + (int)refCy * width];

    // ===== search range, in micro-image coordinates =====
    const float xi0 = x - mlCx;
    const float yi0 = y - mlCy;

    const float disp_pixel_max = max_invVdepth * baseLineDist;
    const float disp_pixel_min = min_invVdepth * baseLineDist;

    float xi_ref_start = xi0 - disp_pixel_max * epx;
    float yi_ref_start = yi0 - disp_pixel_max * epy;
    float xi_ref_end = xi0 - disp_pixel_min * epx;
    float yi_ref_end = yi0 - disp_pixel_min * epy;

    xi_ref_start -= epx;
    yi_ref_start -= epy;
    xi_ref_end += epx;
    yi_ref_end += epy;

    if ((xi_ref_end * xi_ref_end + yi_ref_end * yi_ref_end) > g.lensValidityRadius_2) return -1;
    if (epx * epx > epy * epy) {
        if ((xi0 - xi_ref_end) / epx < 0) { xi_ref_end = xi0; yi_ref_end = yi0; }
    } else {
        if ((yi0 - yi_ref_end) / epy < 0) { xi_ref_end = xi0; yi_ref_end = yi0; }
    }

    const float vec_mlCenter_2 = xi_ref_start * xi_ref_start + yi_ref_start * yi_ref_start;
    if (vec_mlCenter_2 > g.lensValidityRadius_2) {
        // without a prior the micro image has to cover the complete search range
        if (invDepth < 0) return -1;
        const float distOnEpl = fabsf(xi_ref_start * epx + yi_ref_start * epy);
        const float radOnEpl_2 = g.lensValidityRadius_2 - vec_mlCenter_2 + distOnEpl * distOnEpl;
        if (radOnEpl_2 <= 0.001f) return -1;
        const float radOnEpl = sqrtf(radOnEpl_2);
        const float trimFac = distOnEpl - radOnEpl;
        if (trimFac > 0) {
            xi_ref_start += (epx * trimFac);
            yi_ref_start += (epy * trimFac);
        }
    }

    const float x_ref_start = xi_ref_start + refCx;
    const float y_ref_start = yi_ref_start + refCy;
    const float x_ref_end = xi_ref_end + refCx;
    const float y_ref_end = yi_ref_end + refCy;

    if (x_ref_start < 2.0f || x_ref_start >= width - 3.0f || y_ref_start < 2.0f ||
        y_ref_start >= height - 3.0f)
        return -1;
    if (x_ref_end < 2.0f || x_ref_end >= width - 3.0f || y_ref_end < 2.0f ||
        y_ref_end >= height - 3.0f)
        return -1;

    if ((x_ref_end - x_ref_start) * epx + (y_ref_end - y_ref_start) * epy <= 7.0f) return -1;

    float cpx = x_ref_start;
    float cpy = y_ref_start;

    float val_cp_m2 = getInterpolatedElement(rawIm, cpx - 2.0f * epx, cpy - 2.0f * epy, width);
    float val_cp_m1 = getInterpolatedElement(rawIm, cpx - epx, cpy - epy, width);
    float val_cp = getInterpolatedElement(rawIm, cpx, cpy, width);
    float val_cp_p1 = getInterpolatedElement(rawIm, cpx + epx, cpy + epy, width);

    // --- matching. The CPU alternates two sets of five error terms (e?A / e?B, NaN
    // initialised) to get the cross product with the previous step; e/prev below is the
    // same product (multiplication commutes), NaN-initialised the same way.
    int loopCounter = 0;
    float best_match_x = -1, best_match_y = -1;
    float best_match_err = 1e50f, second_best_match_err = 1e50f;
    float best_match_errPre = NAN, best_match_errPost = NAN, best_match_DiffErrPre = NAN,
          best_match_DiffErrPost = NAN;
    bool bestWasLastLoop = false;
    float eeLast = -1;
    float e[5] = {NAN, NAN, NAN, NAN, NAN}, prev[5] = {NAN, NAN, NAN, NAN, NAN};
    int loopCBest = -1, loopCSecond = -1;

    // The CPU loop has no iteration cap; the range is at most a micro-image diameter long, so
    // this bound is never reached on valid input -- it only keeps a malformed geometry from
    // hanging the GPU.
    const int kMaxLoops = 4096;
    while ((((epx < 0) == (cpx > x_ref_end) && (epy < 0) == (cpy > y_ref_end)) ||
            loopCounter == 0) &&
           loopCounter < kMaxLoops) {
        const float val_cp_p2 = getInterpolatedElement(rawIm, cpx + 2 * epx, cpy + 2 * epy, width);

        prev[0] = e[0]; prev[1] = e[1]; prev[2] = e[2]; prev[3] = e[3]; prev[4] = e[4];
        float ee = 0;
        e[0] = val_cp_p2 - realVal_p2; ee += e[0] * e[0];
        e[1] = val_cp_p1 - realVal_p1; ee += e[1] * e[1];
        e[2] = val_cp - realVal;       ee += e[2] * e[2];
        e[3] = val_cp_m1 - realVal_m1; ee += e[3] * e[3];
        e[4] = val_cp_m2 - realVal_m2; ee += e[4] * e[4];

        if (ee < best_match_err) {
            second_best_match_err = best_match_err;
            loopCSecond = loopCBest;
            best_match_err = ee;
            loopCBest = loopCounter;
            best_match_errPre = eeLast;
            best_match_DiffErrPre = e[0] * prev[0] + e[1] * prev[1] + e[2] * prev[2] +
                                    e[3] * prev[3] + e[4] * prev[4];
            best_match_errPost = -1;
            best_match_DiffErrPost = -1;
            best_match_x = cpx;
            best_match_y = cpy;
            bestWasLastLoop = true;
        } else {
            if (bestWasLastLoop) {
                best_match_errPost = ee;
                best_match_DiffErrPost = e[0] * prev[0] + e[1] * prev[1] + e[2] * prev[2] +
                                         e[3] * prev[3] + e[4] * prev[4];
                bestWasLastLoop = false;
            }
            if (ee < second_best_match_err) {
                second_best_match_err = ee;
                loopCSecond = loopCounter;
            }
        }

        eeLast = ee;
        val_cp_m2 = val_cp_m1;
        val_cp_m1 = val_cp;
        val_cp = val_cp_p1;
        val_cp_p1 = val_cp_p2;
        cpx += epx;
        cpy += epy;
        loopCounter++;
    }

    if (best_match_err > MAX_ERROR_STEREO * (sameLensType ? 1.0f : DIFF_LENS_TYPE_ERROR_FAC))
        return -3;

    // (int)(best_match_x+0.5) is evaluated in double on the CPU (0.5 is a double literal).
    int idx_best_match =
        (int)((double)best_match_x + 0.5) + (int)((double)best_match_y + 0.5) * width;
    if (mlId_ref != g.mapMlId[idx_best_match]) return -1;

    if (abs(loopCBest - loopCSecond) > 1.0f &&
        MIN_DISTANCE_ERROR_STEREO * best_match_err > second_best_match_err)
        return -2;

    bool didSubpixel = false;
    if (in.doSubPixelStereo) {
        const float gradPre_pre = -(best_match_errPre - best_match_DiffErrPre);
        const float gradPre_this = +(best_match_err - best_match_DiffErrPre);
        const float gradPost_this = -(best_match_err - best_match_DiffErrPost);
        const float gradPost_post = +(best_match_errPost - best_match_DiffErrPost);

        bool interpPost = false;
        bool interpPre = false;

        if (best_match_errPre < 0 || best_match_errPost < 0) {
            return -6;
        } else if ((gradPost_this < 0) ^ (gradPre_this < 0)) {
            // inconsistent gradient: no subpixel
        } else if ((gradPre_pre < 0) ^ (gradPre_this < 0)) {
            if ((gradPost_post < 0) ^ (gradPost_this < 0)) {
                // two zero crossings
            } else {
                interpPre = true;
            }
        } else if ((gradPost_post < 0) ^ (gradPost_this < 0)) {
            interpPost = true;
        }

        if (interpPre) {
            const float d = gradPre_this / (gradPre_this - gradPre_pre);
            best_match_x -= d * epx;
            best_match_y -= d * epy;
            best_match_err = best_match_err - 2 * d * gradPre_this - (gradPre_pre - gradPre_this) * d * d;
            didSubpixel = true;
        } else if (interpPost) {
            const float d = gradPost_this / (gradPost_this - gradPost_post);
            best_match_x += d * epx;
            best_match_y += d * epy;
            best_match_err = best_match_err + 2 * d * gradPost_this + (gradPost_post - gradPost_this) * d * d;
            didSubpixel = true;
        } else {
            if (in.allowOnlySubPixelAccuracy) return -6;
        }
    }

    idx_best_match = (int)((double)best_match_x + 0.5) + width * ((int)((double)best_match_y + 0.5));
    if (mlId_ref != g.mapMlId[idx_best_match]) return -1;

    // gradient along the epipolar line: only the current pixel's patch on this path
    const float sampleDist = GRADIENT_SAMPLE_DIST * 1.0f;
    float gradAlongLine = 0;
    float tmp = realVal_p2 - realVal_p1; gradAlongLine += tmp * tmp;
    tmp = realVal_p1 - realVal;          gradAlongLine += tmp * tmp;
    tmp = realVal - realVal_m1;          gradAlongLine += tmp * tmp;
    tmp = realVal_m1 - realVal_m2;       gradAlongLine += tmp * tmp;
    gradAlongLine /= (sampleDist * sampleDist);

    if (best_match_err < 0) return -7;
    if (best_match_err > MAX_ERROR_STEREO * (sameLensType ? 1.0 : DIFF_LENS_TYPE_ERROR_FAC))
        return -3;

    // disparity between the undistorted positions of both samples
    const float disp_x_pixel = best_match_x - refCx + g.imageCenterUndistX[mlRef] - g.lensCenterUndistX[mlRef] -
                               (x - mlCx + g.imageCenterUndistX[ml] - g.lensCenterUndistX[ml]);
    const float disp_y_pixel = best_match_y - refCy + g.imageCenterUndistY[mlRef] - g.lensCenterUndistY[mlRef] -
                               (y - mlCy + g.imageCenterUndistY[ml] - g.lensCenterUndistY[ml]);

    const float disparity = -((disp_x_pixel) * epx + (disp_y_pixel) * epy);
    const float newInvVdepth = disparity / baseLineDist;
    const float alpha = 1.0f / baseLineDist;

    if (newInvVdepth < MIN_INV_VIRTUAL_DEPTH || newInvVdepth > MAX_INV_VIRTUAL_DEPTH) return -7;

    const float potoDispError = 8.0f * CAMERA_PIXEL_NOISE_2 / (gradAlongLine + DIVISION_EPS);
    const float focusDispError =
        8.0f * INTENSITY_ERROR_WEIGHT * best_match_err / (gradAlongLine + DIVISION_EPS);
    const float var =
        alpha * alpha * ((didSubpixel ? 0.05f : 0.5f) * sampleDist * sampleDist + potoDispError + focusDispError);

    result_invVdepth = newInvVdepth;
    result_var = var;
    return best_match_err;
}

// The model-3.0 prologue shared by create and update: find the reference lens the distorted
// web line points at, then replace direction and baseline by the undistorted lens-center
// difference. Returns false where the CPU returns false -- and also where it calls exit(0)
// ("should never happen": no lens under the pixel or the reference center, or a reference
// center that does not match), which a kernel cannot do.
__device__ inline bool undistortedEpipolarLine(const StereoInputs& in, int idx, float& epx,
                                               float& epy, float& baseLineDist, int& ml,
                                               int& mlRef) {
    const GridDeviceData& g = in.grid;
    ml = g.mapMlId[idx];
    if (ml < 0) return false;

    const float cRefX = g.lensCenterX[ml] + epx * baseLineDist;
    const float cRefY = g.lensCenterY[ml] + epy * baseLineDist;
    const int cRefXi = (int)((double)cRefX + 0.5);
    const int cRefYi = (int)((double)cRefY + 0.5);
    if (cRefXi < 0 || cRefXi >= g.width || cRefYi < 0 || cRefYi >= g.height) return false;

    mlRef = g.mapMlId[cRefXi + g.width * cRefYi];
    if (mlRef < 0) return false;
    const float dx = cRefX - g.lensCenterX[mlRef];
    const float dy = cRefY - g.lensCenterY[mlRef];
    if ((double)(dx * dx + dy * dy) > 1e-5) return false;

    float ex = g.lensCenterUndistX[mlRef] - g.lensCenterUndistX[ml];
    float ey = g.lensCenterUndistY[mlRef] - g.lensCenterUndistY[ml];
    baseLineDist = sqrtf(ex * ex + ey * ey);
    ex /= baseLineDist;
    ey /= baseLineDist;
    epx = ex;
    epy = ey;
    return true;
}

// Mirrors observeInverseVirtualDepthCreate, useModel_3_0 branch.
__device__ bool createHyp30(DepthHyp& dp, const StereoInputs& in, int idx, int x, int y, float epx,
                            float epy, float baseLineDist) {
    int ml, mlRef;
    if (!undistortedEpipolarLine(in, idx, epx, epy, baseLineDist, ml, mlRef)) return false;
    if (!checkEplGrad(in.gradientX, in.gradientY, idx, epx, epy)) return false;

    float nivd = 0, nvar = 0;
    const float err = doStereo30(in, idx, x, y, epx, epy, baseLineDist, ml, mlRef, -1.0f,
                                 MIN_INV_VIRTUAL_DEPTH, MAX_INV_VIRTUAL_DEPTH, nivd, nvar);
    if (err == -3 || err == -2) dp.blacklisted--;
    if (err < 0 || nvar > MAX_VAR) return false;

    dp.isValid = true;
    dp.blacklisted = 0;
    dp.validity_counter = VALIDITY_COUNTER_INITIAL_OBSERVE;
    dp.observation_counter = 1;
    dp.invVirtualDepth = nivd;
    dp.invVirtualDepthVar = nvar;
    dp.longestBaseLine = baseLineDist;
    return true;
}

// Mirrors observeInverseVirtualDepthUpdate, useModel_3_0 branch.
__device__ bool updateHyp30(DepthHyp& dp, const StereoInputs& in, int idx, int x, int y, float epx,
                            float epy, float baseLineDist) {
    float minIVD = dp.invVirtualDepth - 2 * sqrtf(dp.invVirtualDepthVar);
    if (minIVD < MIN_INV_VIRTUAL_DEPTH) minIVD = MIN_INV_VIRTUAL_DEPTH;
    float maxIVD = dp.invVirtualDepth + 2 * sqrtf(dp.invVirtualDepthVar);
    if (maxIVD > MAX_INV_VIRTUAL_DEPTH) maxIVD = MAX_INV_VIRTUAL_DEPTH;

    int ml, mlRef;
    if (!undistortedEpipolarLine(in, idx, epx, epy, baseLineDist, ml, mlRef)) return false;
    if (!checkEplGrad(in.gradientX, in.gradientY, idx, epx, epy)) return false;

    float nivd = 0, nvar = 0;
    const float err = doStereo30(in, idx, x, y, epx, epy, baseLineDist, ml, mlRef,
                                 dp.invVirtualDepth, minIVD, maxIVD, nivd, nvar);
    const float diff = nivd - dp.invVirtualDepth;

    if (err == -1) {
        return false;
    } else if (err == -2) {
        dp.validity_counter -= VALIDITY_COUNTER_DEC;
        if (dp.validity_counter < 0) dp.validity_counter = 0;
        dp.invVirtualDepthVar *= FAIL_VAR_INC_FAC;
        if (dp.invVirtualDepthVar > MAX_VAR) {
            dp.isValid = false;
            dp.blacklisted--;
        }
        return false;
    } else if (err == -3) {
        return false;
    } else if (DIFF_FAC_OBSERVE * diff * diff > nvar + dp.invVirtualDepthVar) {
        dp.invVirtualDepthVar *= FAIL_VAR_INC_FAC;
        if (dp.invVirtualDepthVar > MAX_VAR) dp.isValid = false;
        return false;
    } else if (err < 0) {
        return false;
    } else {
        float id_var = dp.invVirtualDepthVar * SUCC_VAR_INC_FAC;
        const float w = nvar / (nvar + id_var);
        const float new_idepth = (1 - w) * nivd + w * dp.invVirtualDepth;
        dp.invVirtualDepth = UNZERO(new_idepth);
        id_var = id_var * w;
        if (id_var < dp.invVirtualDepthVar) dp.invVirtualDepthVar = id_var;
        dp.validity_counter += VALIDITY_COUNTER_INC;
        dp.observation_counter++;
        if (dp.longestBaseLine < baseLineDist) dp.longestBaseLine = baseLineDist;
        return true;
    }
}

// maxThreadsPerBlock=256 tells ptxas to keep registers ≤ (65536/256/2) = 128 per thread
// while targeting min 2 blocks/SM, so the GPU can schedule both blocks simultaneously
// and hide memory latency with instruction-level parallelism.
template <bool kModel30>
__global__ __launch_bounds__(256, 2)
void estimateVirtualDepthKernel(StereoInputs in, DepthMapDeviceData out, int maxRings) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int width = in.grid.width;
    const int height = in.grid.height;
    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) return;

    const int idx = x + y * width;
    if (!(in.grid.mapValidMlPixel[idx] && in.absGradient2[idx] > MIN_ABS_GRAD_2_CREATE)) return;

    DepthHyp dp;
    dp.isValid = false;
    dp.blacklisted = 0;
    dp.validity_counter = 0;
    dp.observation_counter = 0;
    dp.invVirtualDepth = 0;
    dp.invVirtualDepthVar = 0;
    dp.longestBaseLine = 0;

    // Walk rings shortest-baseline-first; stop when a ring yields no successful observation
    // or maxRings is reached (tunable for speed/quality tradeoff; -1 = all rings).
    const int* __restrict__ ringOffsets = in.web.ringOffsets;
    const float* __restrict__ webEpx = in.web.epx;
    const float* __restrict__ webEpy = in.web.epy;
    const float* __restrict__ webBld = in.web.baseLineDist;
    const int numRings = (maxRings < 0 || maxRings > in.web.numRings) ? in.web.numRings : maxRings;
    for (int r = 0; r < numRings; r++) {
        bool increase = false;
        const int s = ringOffsets[r];
        const int e = ringOffsets[r + 1];
        for (int i = s; i < e; i++) {
            const float epx = webEpx[i];
            const float epy = webEpy[i];
            const float bld = webBld[i];
            bool ok = false;
            if constexpr (kModel30) {
                if (dp.isValid)
                    ok = updateHyp30(dp, in, idx, x, y, epx, epy, bld);
                else if (dp.blacklisted > MIN_BLACKLIST)
                    ok = createHyp30(dp, in, idx, x, y, epx, epy, bld);
            } else {
                if (dp.isValid)
                    ok = updateHyp(dp, in, idx, x, y, epx, epy, bld);
                else if (dp.blacklisted > MIN_BLACKLIST)
                    ok = createHyp(dp, in, idx, x, y, epx, epy, bld);
            }
            if (ok) increase = true;
        }
        if (!increase) break;
    }

    out.isValid[idx] = dp.isValid ? 1 : 0;
    out.blacklisted[idx] = dp.blacklisted;
    out.validity_counter[idx] = dp.validity_counter;
    out.observation_counter[idx] = dp.observation_counter;
    out.invVirtualDepth[idx] = dp.invVirtualDepth;
    out.invVirtualDepthVar[idx] = dp.invVirtualDepthVar;
    out.longestBaseLine[idx] = dp.longestBaseLine;
}

}  // namespace

void launchEstimateVirtualDepth(const StereoInputs& in, const DepthMapDeviceData& out,
                                int maxRings, cudaStream_t stream) {
    const int width = in.grid.width;
    const int height = in.grid.height;
    if (width <= 0 || height <= 0) return;
    const dim3 block(kBlockX, kBlockY);
    const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    if (in.model30)
        estimateVirtualDepthKernel<true><<<grid, block, 0, stream>>>(in, out, maxRings);
    else
        estimateVirtualDepthKernel<false><<<grid, block, 0, stream>>>(in, out, maxRings);
    gpuErrchk(cudaPeekAtLastError());
}

}  // namespace lfde
