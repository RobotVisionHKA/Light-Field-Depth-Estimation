# Depth Estimation — Structure & Algorithm Summary

This document explains how the CUDA depth estimator turns a raw plenoptic (light-field)
image into a depth map, with an emphasis on the raw per-pixel matching stage. It is written
as a map of the code, so every claim points at a file and function you can open.

## 1. What this actually is

This is a **semi-dense, probabilistic (Bayesian/EKF) depth filter for a focused plenoptic
camera**. It is a CUDA port of a CPU reference whose matching core is directly descended from
LSD-SLAM's `doStereo` + depth-filter (`observeDepth` / EKF variance model). The plenoptic twist:

- A focused plenoptic camera images the scene through a grid of **microlenses**. The same 3D
  point appears in several neighbouring microlens sub-images, shifted by a disparity.
- Instead of stereo *between two camera frames*, we do stereo *between microlens sub-images of
  the same frame*, along **epipolar lines** that connect a pixel to the same feature under
  neighbouring lenses.
- Depth is expressed as **inverse virtual depth** (`invVirtualDepth`), the plenoptic analogue
  of inverse depth / disparity. Small = far, large = near, clamped to `[1/20, 1/2]`
  (`MIN/MAX_INV_VIRTUAL_DEPTH`, `SettingsConstants.h:46`).

The public entry point is `LfDepthEstimation` (`src/core/LfDepthEstimation.{h,cpp}`); the whole
estimate runs in `LfDepthEstimation::estimate()` (`LfDepthEstimation.cpp:157`).

## 2. Pipeline at a glance

`estimate()` runs seven GPU phases, all on this thread's default stream:

```
 load 8-bit image ──► [1] gradient ──► [3] raw depth (STEREO)  ← the algorithmic core
                                          │  one Gaussian depth hypothesis per raw pixel
                                          ▼
                                  [4] raw filter        outlier removal → hole fill → smoothed
                                          ▼
                                  [5] setCp (project)   raw pixels → central-perspective (CP) map,
                                          │              fused across microlenses (inverse-variance)
                                          ▼
                                  [6] CP filter         outliers → holes → regularize → fillDepth → smooth
                                          ▼
                                  [7] synthesis         totally-focused image (+ colour)
```

| Phase | Launch fn | File | Role |
|------|-----------|------|------|
| 1 gradient | `launchComputeGradient` | `LfDepthEstimationKernels.cu:60` | central-difference ∇I and `|∇I|²` |
| 3 raw depth | `launchEstimateVirtualDepth` | `StereoKernels.cu:484` | **per-pixel epipolar stereo** → raw depth map |
| 4 raw filter | `launchRemoveOutliersRaw` / `…FillHolesRaw` / `…SetSmoothedRaw` | `RawFilterKernels.cu` | clean + densify raw map |
| 5 setCp | `launchSetDepthMapCp` | `SetCpKernels.cu:110` | scatter raw→CP, fuse per CP pixel |
| 6 CP filter | `launchRemoveOutliersCp` / `FillHolesCp` / `RegularizeCp` / `…Fill` / `SmoothFilled` | `CpFilterKernels.cu`, `PushPullKernels.cu` | clean + fill + regularize CP map |
| 7 synthesis | `launchSetTotallyFocusedImage[Color]` | `TfKernels.cu` | render all-in-focus image from depth |

The **raw depth phase (3)** is what your questions are about, so the rest of this doc drills
into it. The core kernel is `estimateVirtualDepthKernel` (`StereoKernels.cu:428`).

## 3. Is every pixel processed?

**One GPU thread is launched per pixel** (16×16 blocks tiling the full `width × height`,
`StereoKernels.cu:489`), so yes — every pixel is *considered*. But most threads return
immediately. A pixel only gets a depth hypothesis if **all three** hold
(`estimateVirtualDepthKernel`, `StereoKernels.cu:434-437`):

1. it is interior (`1 ≤ x ≤ width-2`, `1 ≤ y ≤ height-2`);
2. `grid.mapValidMlPixel[idx]` is set — the pixel lies inside a usable microlens region, not in
   the dead gaps between lenses or the lens border;
3. `absGradient2[idx] > MIN_ABS_GRAD_2_CREATE` (= 5² = 25) — there is enough local texture.

So the raw stage is **semi-dense**: only *textured pixels inside valid microlens areas* are
matched. Flat regions, lens gaps, and borders are left invalid here and recovered later by the
hole-fill passes (raw filtering and CP filtering). Net effect: every pixel is visited, a minority
are matched, the map is then densified by filtering rather than by matching everywhere.

## 4. Ring search — nearest neighbours first, then extend

Yes, that is exactly the structure. The set of epipolar directions is the **epipolar web**
(`EpiPolarWeb::build`, `geometry/EpiPolarWeb.cpp:10`), organised into **rings sorted by ascending
baseline distance**:

- Ring 0 = the shortest baselines (the immediate neighbouring microlenses). Higher rings = lenses
  farther away → longer baseline → more precise but harder to match.
- Each ring holds several **epipolar lines** (directions `epx,epy`, baseline `baseLineDist`). The
  ragged rings are flattened to a CSR layout (`ringOffsets`, flat `epx/epy/baseLineDist`) for the
  GPU (`EpiPolarWeb::flatten` `:113`, `DeviceEpiPolarWeb.cuh`).

The kernel walks rings **shortest-baseline first** and extends outward only while matches keep
landing (`StereoKernels.cu:455-471`):

```cpp
for (int r = 0; r < numRings; r++) {
    bool increase = false;
    for (int i = ringOffsets[r]; i < ringOffsets[r+1]; i++) {   // every direction in the ring
        if (dp.isValid)                    ok = updateHyp(...);  // refine existing hypothesis
        else if (dp.blacklisted > MIN_...) ok = createHyp(...);  // or seed a new one
        if (ok) increase = true;
    }
    if (!increase) break;   // ring produced no observation → stop expanding to larger baselines
}
```

Two nuances vs. your mental model:

- The "extend only in good directions" gating is **per ring, not per direction**: within a ring
  it tries *every* direction, and it advances to the next (larger-baseline) ring only if the ring
  as a whole produced ≥1 successful observation.
- **First success = create, later successes = update.** The first line to match seeds the Gaussian
  (`createHyp`, `StereoKernels.cu:360`); every later line *refines* it (`updateHyp`, `:380`) and,
  crucially, searches only a **±2σ window** around the current estimate
  (`minIVD/maxIVD`, `:382-385`) instead of the full depth range. So each larger baseline both
  tightens precision and costs less search. `maxRings` (CLI `max_stereo_rings`, arg of
  `launchEstimateVirtualDepth`) caps how far out it goes — the main speed/quality knob for this
  stage.

## 5. How a match is selected — `doStereo`

`doStereo` (`StereoKernels.cu:49`) is the matcher for one (pixel, epipolar-line) pair. It mirrors
LSD-SLAM's `doStereo`.

**Descriptor.** A 5-tap sample *along the epipolar direction*: the pixel plus ±1, ±2 steps along
`(epx,epy)`. Axis-aligned lines read neighbours directly; diagonal lines use bilinear interpolation
(`getInterpolatedElement`, `:28`).

**Search.** Slide the descriptor along the epipolar line across the disparity range implied by
`[min_invVdepth, max_invVdepth]` (full range on create, ±2σ on update), padded by `PIXEL_PADDING`
and trimmed to stay inside the lens validity radius (`:109-157`). At each step compute the
**SSD** of the 5 taps, `ee = Σ eᵢ²` (`:225`), tracking best and second-best.

**Acceptance gates** (each returns a distinct negative code, used by the caller):

| Check | Reject code | Where |
|-------|-------------|-------|
| patch / search leaves image | −1 | `:63`, `:131` |
| best SSD > `MAX_ERROR_STEREO` (800; ×10 across lens types) | −3 | `:262` |
| matched pixel lands in the wrong microlens | −1 | `:266` |
| gradient along epi-line at match < `MIN_ABS_GRAD_2_DECREASE` | −5 | `:268` |
| ambiguous — 2nd-best too close (`1.5·best > second` & not adjacent) | −2 | `:273` |
| resulting inv-depth outside `[MIN,MAX]_INV_VIRTUAL_DEPTH` | −7 | `:344` |

The ambiguity test (`MIN_DISTANCE_ERROR_STEREO = 1.5`) is the classic **ratio test** against the
second-best minimum. If accepted and `doSubPixelStereo` is on, it refines the peak to sub-pixel by
interpolating the SSD curve around the best sample (`:277-319`), then converts the matched position
to disparity → `newInvVdepth = disparity / baseLineDist` (`:340-341`).

## 6. How observations from multiple directions are aggregated

There are **two fusion stages**, both inverse-variance (Bayesian) — no simple averaging.

**(a) Per-pixel, across epipolar lines (rings × directions).** Each raw pixel keeps a single
Gaussian `(invVirtualDepth, invVirtualDepthVar)`. `updateHyp` (`StereoKernels.cu:411-421`) is an
EKF-style update:

```cpp
id_var = var * SUCC_VAR_INC_FAC;             // 1.01, mild inflation before update
w      = nvar / (nvar + id_var);             // weight by relative variance
depth  = (1-w)*nivd + w*depth;               // fuse observation into estimate
var    = min(var, id_var * w);               // variance shrinks
validity_counter += 5; observation_counter++;
```

Before fusing, a **consistency gate** rejects observations that disagree with the current estimate
by more than the combined variance (`DIFF_FAC_OBSERVE·diff² > nvar+var`, `:405`), and *inflates*
the variance by `FAIL_VAR_INC_FAC = 1.5` on failure; if variance exceeds `MAX_VAR = 0.25` the
hypothesis is dropped. So each pixel folds *all* its ring/direction observations into one MAP
estimate plus a validity/observation count.

**(b) Across microlenses, in setCp.** Different microlenses see the same 3D point;
their raw pixels **project to the same central-perspective (CP) pixel** and are fused again.
`scatterKernel` (`SetCpKernels.cu:29`) sends each valid raw pixel to its CP cell and
`atomicAdd`s `1/var` and `idepth/var`; `finalizeKernel` (`:90`) recovers
`ivd = Σ(idepth/var) / Σ(1/var)`, `var = 1/Σ(1/var)` — textbook inverse-variance fusion of up to
`MAX_NUM_MICRO_LENSES_PER_3DPOINT = 16` views. (Because float atomics are unordered, this stage is
mildly run-to-run non-deterministic — verify outputs with a tolerance, not a hash.)

## 7. Are uncertainties modelled from sensor noise?

Yes — explicitly, and the variance propagates through the whole pipeline. Each successful stereo
observation gets a variance built from three terms, all scaled by `α² = (1/baseLineDist)²`
(`StereoKernels.cu:346-350`):

```cpp
potoDispError  = 8 · CAMERA_PIXEL_NOISE_2      / (gradAlongLine + eps);   // (a) sensor noise
focusDispError = 8 · INTENSITY_ERROR_WEIGHT·err / (gradAlongLine + eps);   // (b) match residual
var = α² · ( (didSubpixel ? 0.05 : 0.5)·sampleDist²    // (c) geometric / discretization
             + potoDispError + focusDispError );
```

- **(a) Sensor / photometric noise** — `CAMERA_PIXEL_NOISE_2 = 10²` (`SettingsConstants.h:61`) is
  the per-pixel intensity noise σ². It is divided by `gradAlongLine` (the intensity gradient
  *along the epipolar line*, `:324-334`): a steep gradient localizes the match well → small
  disparity uncertainty; a flat gradient → large uncertainty. This is the standard geometric
  disparity-error model (LSD-SLAM eq. for photometric disparity error).
- **(b) Matching residual** — the leftover SSD at the best match, weighted by
  `INTENSITY_ERROR_WEIGHT = 1/400`.
- **(c) Geometric term** — sub-pixel vs. whole-pixel localization (`0.05` vs `0.5`).
- **`α²` baseline scaling** — longer baseline (bigger ring) → smaller variance → far points from
  long baselines are trusted more. This is why the ring walk goes short→long: cheap coarse
  hypothesis first, precise refinement from longer baselines.

That variance is not cosmetic — it drives (i) the EKF fusion weights (§6a), (ii) the CP
inverse-variance fusion (§6b), (iii) outlier removal (a χ²-style test `diff² > FAC·var`,
`RawFilterKernels.cu:58` and CP equivalent), and (iv) hole-fill/regularization confidence. The
final CP map carries both `invVirtualDepth_smoothed` **and** `invVirtualDepthVar_smoothed`, so
downstream consumers get a depth *and* its uncertainty.

## 8. Data structures

- **`DepthMapDeviceData`** (`dataTypes/DeviceDepthMap.cuh`) — the per-pixel hypothesis map, stored
  **Struct-of-Arrays** on device (each field its own coalesced buffer): `isValid`, `blacklisted`,
  `validity_counter`, `observation_counter`, `invVirtualDepth`, `invVirtualDepthVar`, the two
  `_smoothed` fields, and `longestBaseLine`. Two maps exist: `rawMap_` (full res) and `cpMap_`
  (÷ the resolution divider, default `DEPTH_IM_RES_DIV = 2`; runtime-tunable via YAML
  `settings.depth_image_resolution_divider` / `LfDepthEstimation::setResolutionDivider`, carried
  into kernels as `DepthMapDeviceData::resDiv`).
- **`EpiPolarWebDeviceData`** (`geometry/DeviceEpiPolarWeb.cuh`) — CSR web: `ringOffsets[nRings+1]`
  plus flat `epx/epy/baseLineDist/minVirtualDepth`. Doubles are narrowed to float on upload.
- **`GridDeviceData`** (`geometry/DeviceMicroLensGrid.cuh`) — microlens grid: `mapMlId`,
  `mapMlType`, `lensCenterX/Y`, `mapValidMlPixel`, `lensValidityRadius_2`, etc.
- During matching, each thread holds its hypothesis in a **register-resident `DepthHyp`**
  (`StereoKernels.cu:17`) — no global-memory ping-pong, no atomics, no locks; results are written
  once at the end (`:473-479`).

## 9. Key constants & tunables

Compile-time (`Settings/SettingsConstants.h`):

| Constant | Value | Meaning |
|----------|-------|---------|
| `MIN_ABS_GRAD_2_CREATE` | 25 | texture gate to attempt a pixel |
| `MAX_ERROR_STEREO` | 800 | max SSD for an accepted match |
| `MIN_DISTANCE_ERROR_STEREO` | 1.5 | ratio-test gap vs. 2nd best |
| `CAMERA_PIXEL_NOISE_2` | 100 | sensor noise σ² (uncertainty model) |
| `MAX_VAR` | 0.25 | drop hypothesis above this variance |
| `MIN/MAX_INV_VIRTUAL_DEPTH` | 1/20 … 1/2 | depth range |
| `MAX_BASE_LINE` | 50 | web extent (× lens diameter) |
| `DEPTH_IM_RES_DIV` | 2 | CP/TF downscale **default** (runtime: YAML `depth_image_resolution_divider`) |
| `OUTLIER_REMOVAL_FAC` | 4 | CP neighborhood-outlier **default** (runtime: YAML `outlier_removal_factor`) |
| `OUTLIER_VARIANCE_REMOVAL_FAC` | 4 | CP variance-outlier **default** (runtime: YAML `outlier_variance_removal_factor`) |

Further CP-chain tunables (YAML `settings.*` / `LfDepthEstimation` setters, defaults = CPU
reference): `fill_method` + `fill_depth_radius` + `fill_depth_iterations` (cp_fillDepth; iterations
default 1 — extra passes only help the radius method), `smooth_filter_radius` (post-fill
median+mean window radius, default 5 = 11×11, range 1–10). The raw-stage outlier constants
(`OUTLIER_RADIUS_RAW`, raw use of `OUTLIER_REMOVAL_FAC`) remain compile-time.

Runtime (`Settings/SettingsRuntime.h`, host globals passed into kernels): `depthSmoothingFactor`,
`doSubPixelStereo`, `alowOnlySubPixelAccuracy`, `doRawImageFiltering`, `doCpImageFiltering`,
`var*` bounds. The **`maxRings`** argument to `launchEstimateVirtualDepth` (CLI `max_stereo_rings`)
caps the ring walk — the primary raw-stage speed/quality lever.

## 10. Where the time goes (optimization surface)

Per the current perf state, end-to-end throughput is **PNG-encode-bound** and the GPU is fully
hidden behind the pipeline — so "optimize the depth estimation" splits into two very different
goals:

- **Make the depth *algorithm* faster (GPU kernel time).** The two heavy kernels are the raw
  stereo (`estimateVirtualDepthKernel`) and, within CP filtering, `cp_fillDepth` (~60% of GPU
  compute). Levers: `maxRings`, the ±2σ update search, register pressure / occupancy in `doStereo`
  (currently `__launch_bounds__(256,2)`), warp divergence from the per-pixel early-outs and the
  interpolated-vs-axis-aligned split, and the `MAX_NUM_MICRO_LENSES_PER_3DPOINT` fusion.
- **Make the depth *better / denser*.** The open follow-up is smarter sparse-depth fill feeding the
  totally-focused synthesis. Also candidate: fewer wasted `doStereo` calls (direction pruning
  inside a ring), better ambiguity handling, or propagating hypotheses spatially instead of
  re-searching every pixel independently.

If the target is end-to-end latency rather than the estimator itself, the bottleneck is image
encode/IO, not these kernels.

---
*Cross-ref: the CPU reference, which is the behavioural spec.*
