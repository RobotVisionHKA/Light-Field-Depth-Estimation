# Changelog

All notable changes to the CUDA depth-estimation pipeline are documented here.
Format: [Semantic Versioning](https://semver.org/). Performance figures are from the
01_Plants/01 LiFMCR subset (25 images, local disk, smooth OFF, RTX A5000).

---

## [1.6.0] — camera model 3.0, raw input, RVF stream output, CUDA 12.8

### Camera model 3.0 (`use_camera_model: true`)

The GPU port no longer aborts on a camera model. The CPU reference's `useModel_3_0` path is
ported: a `CameraModel.xml` tagged `<CalibrationModel version="3.0">Plenoptic</...>`
(the older 1.0/2.0 formats are not ported and are refused). Both projection modes run:
`use_central_perspective_projection: false` and `true` (with `position_projection_plane`).

What the model changes, stage by stage (host: `geometry/PlenopticModel30`; device:
`DeviceCameraModel.cuh` + template branches, so the no-model kernels compile unchanged):

- **setup** — per-lens undistorted image and lens centers uploaded beside the grid; the
  raw-image undistortion remap table.
- **image load** — the raw image is undistorted with `cv::remap` on the host; the CLI does
  it in the loader threads.
- **stereo** — epipolar direction and baseline from the undistorted lens centers, search
  range in micro-image coordinates, disparity corrected by the image/lens center offsets.
- **setCp** — projection with the model (optionally onto the plane); same scatter/winner
  structure.
- **fill** — radius 150 is CPU parity with a model (the CLI default switches to it).
- **synthesis** — visible-microlens search with the distorted sensor projection, grayscale
  and colour.

Verified against CPU-reference dumps: raw depth 17 of 4.96 M valid pixels differ; CP
validity/depth agree 99.998 % / 99.999 % in both modes; focus image 95.4 % exact / 99.93 %
within ±2 (projection) and 89.8 % / 99.4 % (no projection). Throughput ~320 ms/image end to
end on an RTX A5000.

- Fix: `fillDepthMapCp` silently clamped the camera-model radius 150 to 102 (its
  shared-memory halo exceeded 48 KB), leaving holes the CPU fills. It now opts in to the
  device's larger shared memory or falls back to a global-memory kernel; the radius is never
  reduced.
- Fix: a reference lens whose center lies just outside the image indexed row -1 of the
  lens-id map (illegal memory access). Rejected now as the no-model path does.
- CLI: camera-model errors (missing file, wrong version, missing projection plane, model
  raster not matching the resolution divider) exit **1** instead of 0.

### Raw input (Bayer pattern, flat-field)

The estimator can start from raw camera frames. New keys under `input:`:

- `bayer_pattern: none | RG | GR | GB | BG` (GenICam naming; default `none`) — the frames
  are read as the raw mosaic and demosaiced.
- `flat_field_correction_path` — RVF's flat-field correction (16-bit PNG + `.json`
  sidecar), applied on the raw mosaic before the demosaic.
- `raw_white_image_path` — a raw mosaic white image (or a folder of them, averaged),
  applied as `raw / (W / max W)` before the demosaic; the CPU pipeline's preprocessing.
- `grey_conversion: auto | rgb2gray | bgr2gray`.
- `flat_field_image_path` (deprecated) — a BGR white image applied per channel after the
  demosaic.

All run on the host before the grey conversion (`core/RawPreprocess`). Without them the
frames are read exactly as before.

- Fix: `RawPreprocess::apply` used one shared scratch mosaic for the flat-field correction
  while the CLI's loader threads run it concurrently (frames could mix).
- A mosaic the CLI demosaics itself is converted to grey with `BGR2GRAY`, as RVF's lf-depth
  module does; colour input keeps the CPU reference's `RGB2GRAY`.

### Settings file

The settings file is parsed in one place (`Settings/SettingsFile`, shared by the CLI and the
RVF module); schema, defaults and the `CDE_*` environment overrides are unchanged. Relative
input paths (MLA calibration, images, flat-field image, camera model) now resolve against the
settings file's directory (before: the working directory), so a settings file can live next
to its calibration; absolute paths are unaffected. The RVF module (1.1.0) takes
`settings_file` — the path of such a file — plus the per-key `bayer_pattern` and
`flat_field_image`.

### Output

- `saving.layout: rvf` (default `classic`): the outputs are written as RVF streams directly
  into `saving.output_path` (no `Depth_Estimation_<timestamp>` folder): `<stream>_lf_focus`,
  `_lf_depth` (filled), `_lf_depth_unfilled`, `_lf_variance`, `_lf_preprocessed`, each
  `batch_0/<input stem>.png` plus the raw stream's `frame_metadata.csv` / `session.yaml`.
  The input stem is kept without the `_focus`/`_depth` suffix, so consumers can associate
  frames by number and time. `<stream>` = `saving.stream_id`, else the raw stream's folder
  name. Colour-coded maps are not written in this layout.
- `saving.store_color_intensity_images: true` (default false): the CLI also writes the
  colour totally-focused image (BGR8) as `Images_Focused_color/<stem>_focus_color.png`, or
  the RVF stream `<stream>_lf_focus_color`.
- `saving.store_preprocessed_images` with `preprocessed_crop` / `preprocessed_scale`.
- Exit status: missing calibration XML / image folder, no images, an unreadable first
  image, an MLA geometry that fails, or skipped frames now exit non-zero (before: 0), so a
  batch runner does not count a run that wrote nothing as a success.

### Build

- Build image on `nvidia/cuda:12.8.1-devel-ubuntu22.04` (was 12.1.0). CUDA < 12.8 cannot
  emit sm_120 code, so the image did not run on the RTX 5090. Host driver must be >= 570.26.
- `CUDA_DEPTH_ARCH` defaults to `86;120` (was `86`): SASS + PTX for Ampere and Blackwell in
  one fat binary.
- Removed the unused `CudaArray` / example-kernel scaffolding and its test.

---

## [1.5.0] — 2026-07-23 — runtime tunables + RVF external-module plugin

### Summary

Two independent additions. First, the remaining CP-chain compile-time constants became
runtime-tunable via the YAML `settings:` block (all defaults = the previous compiled values,
so default output is unchanged): `depth_image_resolution_divider` (was `DEPTH_IM_RES_DIV`,
scales the CP depth map, variance/confidence map and totally-focused image together),
`outlier_removal_factor` / `outlier_variance_removal_factor`, `smooth_filter_radius`
(median kernel now template-dispatched, radius 1–10), and the new `fill_depth_iterations`
(back-to-back cp_fillDepth passes; meaningful for the radius method only). Each has a
`CDE_*` env override; kernels receive the values via `DepthMapDeviceData::resDiv` and
launch parameters.

Second, `rvf-module/` packages the estimator as robot-vision-framework-cpp's **lf-depth
external-module bundle** (RVF xmod C ABI v1): `librvf_module.so` wrapping `LfDepthEstimation`
(one context per RVF worker = the slot model; lazy init from the first frame; BGR8 or MONO8
input; outputs depth/variance as F32 NaN-invalid, focus, focus_color), `module.yaml`
manifest, and `make_bundle.sh` (ldd-closure bundle for `/opt/rvf-modules/lf-depth`). RVF's
old build-time integration (`USE_DEPTH_ESTIMATION`) was removed from that repo. Enabling
changes here: the four exported archives are now built PIC, and the plugin links with
`-z nodelete` (unloading libcudart before process exit segfaults in a CUDA runtime thread).
Parity vs the CLI verified on LiFMCR (focus identical within the ±1 atomics noise floor).

---

## [1.4.0] — 2026-05-29 — setCp projection optimisation

### Summary

The central-perspective projection stage (`setCp`) was the single most expensive stage at 19.1 ms
after the 1.3.0 stereo work. Eliminated wasted global memory traffic across all three passes:
**setCp 19.1 → 18.6 ms, pure-compute total 50 → 48 ms, 20.1 → 20.8 FPS.** Also saves 130 MB of
peak VRAM per frame (the eliminated `targetIdx` buffer).

### Performance

| Stage | 1.3.0 | 1.4.0 | Change |
|---|---|---|---|
| `setCp` | 19.1 ms | **18.6 ms** | −0.5 ms |
| Total compute wall | 50 ms | **48 ms** | −4% |
| Pure-compute FPS | 20.1 | **20.8** | +3.5% |
| Peak VRAM (setCp scratch) | +130 MB | **eliminated** | −130 MB |

### Changes (`src/core/SetCpKernels.cu`)

The stage runs three sequential kernel passes over the same stream. All changes are
output-identical (10/10 ctest fixtures pass).

#### Eliminated `targetIdx` buffer (130 MB, 32.5 M ints)
`targetIdx` was allocated every frame solely to communicate the raw→CP coordinate from
`scatterKernel` (pass 1) to `winnerLongestBaseLineKernel` (pass 2). Pass 2 now recomputes
the same coordinate on-the-fly using the same depth-warp formula (5 FLOPs + 2 cached global
reads — negligible vs. reading a 130 MB buffer). Saves: 130 MB pool allocation + memset +
32.5 M writes by scatter + 32.5 M reads by the winner pass per frame.

#### scatterKernel: removed unconditional `targetIdx[idx] = -1` write
The original kernel wrote `-1` to `targetIdx` for **every** raw pixel before the validity
check — 32.5 M guaranteed global writes per frame, all wasted for invalid pixels. With
`targetIdx` eliminated, invalid pixels now exit with **zero global memory writes**.

#### winnerLongestBaseLineKernel: early validity exit
Added `if (!src.isValid[idx]) return;` as the very first operation. ~75–92% of the 32.5 M
threads (invalid raw pixels) now exit before any grid/depth reads, instead of reading the
old `targetIdx` buffer first.

#### finalizeKernel: one division instead of two
Changed `ivd = sumVdivVar[j] / sIvar` → `ivd = sumVdivVar[j] * var`, reusing the already-
computed `var = 1.0f / sIvar`. Saves 1 float division per CP output pixel (8.1 M/frame).

### Note on setCp bottleneck
The remaining ~18.5 ms is the **atomic scatter** itself: 5 atomic operations per valid raw
pixel (2× `atomicAdd` float, 2× `atomicAdd` int, 1× `atomicMin` int) targeting 8.1 M CP
pixels with ~4:1 raw:CP ratio. This is the fundamental scatter-merge pattern and cannot be
reduced further without an algorithm change (e.g. sort-based scatter or warp-level reduction).

---

## [1.3.0] — 2026-05-29 — Stereo kernel optimisation + pure-compute benchmark

### Summary

Stereo matching (`rawDepth`) reduced from **19.9 → 17.4 ms (−13%)** through register pressure
reduction, float web arrays, and `__restrict__` qualifiers. A new `CudaDepthEstimation_bench`
binary measures **pure GPU compute throughput with no disk I/O**: **20.1 FPS** on the RTX A5000
(50 ms/frame end-to-end compute, well above the 10 FPS target).

### Performance

| Stage | 1.2.x | 1.3.0 | Change |
|---|---|---|---|
| `rawDepth` | 19.9 ms | **17.4 ms** | −13% |
| `estimate` total | 41 ms | **~40 ms** | — |
| Pure-compute FPS | ~19.5 FPS | **20.1 FPS** | +3% |
| Registers/thread (stereo kernel) | 106 | **80** | −25% |

### Changes

#### Stereo kernel optimisations (`src/core/StereoKernels.cu`)
- **`__launch_bounds__(256, 2)`**: instructs ptxas to target 2 blocks/SM, allowing the register
  allocator to spill more aggressively. Result: **106 → 80 registers/thread (−25%)**, enabling
  higher SM occupancy and better memory-latency hiding.
- **Merged `e1A/e1B…e5A/e5B` into `e[5] + prev[5]`**: the alternating 10-scalar error-term
  buffers (used for the subpixel DiffErr cross-product) replaced by two 5-element arrays.
  Fewer named scalars → ptxas has more freedom to reuse register slots across loop iterations.
- **`double → float` for EpiPolarWeb device arrays** (`epx`, `epy`, `baseLineDist`,
  `minVirtualDepth`): halves per-thread web memory bandwidth (8 → 4 bytes/element). Host vectors
  remain `double`; conversion is done once at upload time in `DeviceEpiPolarWeb`.
- **`__restrict__`** on web pointer locals in the ring loop and on the `doStereo` `StereoInputs`
  parameter: removes false aliasing assumptions between image/gradient/grid buffers, enabling
  better register scheduling by the compiler.

#### Tunable stereo ring cap (`settings.max_stereo_rings` / `CDE_MAX_RINGS`)
- Limits the number of epipolar web rings visited per pixel. Default `-1` = all rings (full
  quality). The existing per-ring early-exit already handles most savings; this adds a hard upper
  bound for explicit speed/quality tradeoffs. Wired through `LfDepthEstimation::setMaxRings()`.

#### Pure-compute benchmark (`src/benchmark.cpp` → `bin/CudaDepthEstimation_bench`)
- Pre-loads a configurable number of images into host RAM, then runs the full pipeline
  (upload → gradient → estimate) in a tight loop with no file I/O during the measured window.
- Reports per-stage GPU timing and sustained FPS; exits with code 0 if ≥ 10 FPS, 1 otherwise.
- Flags: `--frames N` (pre-load limit), `--warmup W`, `--reps R`, `--slots K`.
- Benchmark result on RTX A5000, 6560×4948 → 3280×2474, push-pull fill, 100 reps:
  `rawDepth 17.4 ms · setCp 19.1 ms · cpFilter 5.4 ms · synthesis 1.5 ms · gradient 1.8 ms`
  → **50 ms/frame · 20.1 FPS**

### Tunable parameters (new in 1.3.0)

| YAML key | Env | Default | Description |
|---|---|---|---|
| `settings.max_stereo_rings` | `CDE_MAX_RINGS` | -1 (all) | Ring cap for stereo matching |

---

## [1.2.0] — 2026-05-28 — Performance round 3 + push-pull fill

### Summary

End-to-end throughput improved **~3.4× vs 1.1.0** (440 → 128–166 ms/image depending on fill
method). The dominant compute stage (cp_fillDepth) was replaced with a pyramid algorithm that
eliminates the TF synthesis artifacts in homogeneous regions it was originally designed to prevent.

### Performance

| Stage | 1.1.0 | 1.2.0 | Change |
|---|---|---|---|
| `cp_fillDepth` | 92 ms (radius 35) | **0.7 ms** (push-pull) | −130× |
| `estimate` total | 152 ms | **41 ms** | −3.7× |
| End-to-end (wall) | 440 ms/img | **166 ms/img** (push-pull) | −2.6× |
| End-to-end (no fill) | — | **128 ms/img** | — |
| Depth map coverage | 59.5% | **100%** | +40.5 pp |

### Changes

#### Push-pull pyramid fill (`fill_method: pushpull`) — new default
- **Problem:** the radius-35 inverse-distance fill left 40.5% of the CP depth map as holes
  (large homogeneous regions — walls, flat surfaces — where stereo finds no matches). Those
  holes fell back to the global `DEFAULT_INV_VIRTUAL_DEPTH` (0.25 = 4 m) in the totally-focused
  synthesis, causing ghosting/artifacts exactly in the areas where depth was most needed.
- **Solution:** a push-pull (Gortler/Kraus) pyramid fill. Valid depth is pulled up through
  a coarse-to-fine pyramid (sparse 8% coverage is enough to fill the apex), then pushed back
  down via bilinear blending into every hole. Valid pixels are left untouched. O(N) complexity,
  no atomics → deterministic.
- `settings.fill_method: pushpull | radius | none` (env `CDE_FILL_METHOD`). Default: `pushpull`.
- `fill_method: radius` retains the CPU-parity inverse-distance scan with `fill_depth_radius`
  (env `CDE_FILL_RADIUS`), including `radius: 35` for exact CPU reference match.
- All 10 pipeline/algorithm ctest fixtures use the radius wrapper at default 35 → unaffected.
- New files: `src/core/PushPullKernels.cu/.cuh`.

#### A/B/C frame pipeline — overlapped load / compute / save
- **Loader threads** (`pipeline.loader_threads`, env `CDE_LOADERS`, default 2): `imread` +
  `cvtColor` run on a prefetch pool, so the next image is decoded while the GPU processes the
  current one. Hides the ~46 ms decode cost.
- **K-slot double-buffering** (`pipeline.depth`, env `CDE_DEPTH`, default `saver_threads+1`):
  K independent orchestrator instances, each with its own device-buffer set. The saver thread
  downloads a finished slot via `cudaMemcpyAsync` on its own per-thread stream (pinned host
  buffers) while the compute thread runs the next slot's kernels. Download overlaps compute.
- **Per-thread default streams** (`CUDA_API_PER_THREAD_DEFAULT_STREAM=1`): replaces the
  legacy null stream that serialized all threads. Each host thread now has its own stream, so
  the async D2H on the saver thread genuinely overlaps kernels on the compute thread.
- Saver thread count already existed; now tunable via `pipeline.saver_threads` / `CDE_SAVERS`
  alongside the new loader and depth knobs.

#### GPU uchar→float convert
- `loadImage()` used to build a single-threaded host loop over 10.8 M pixels into a 43 MB
  float vector, then synchronously upload it. Replaced by: raw 8-bit H2D upload +
  `launchConvertU8ToFloat` (a simple GPU kernel). `load_upload`: 83 ms → 5 ms.

#### Tunable `cp_fillDepth` radius (preparatory; superseded by push-pull default)
- The radius kernel's compile-time constant was promoted to a runtime parameter via dynamic
  shared memory, so radius can be dialled from 0 (skip) to 35 (CPU parity) without a rebuild.
  Kernel API: `launchFillDepthMapCp(live, radius=35, stream=nullptr)`.

### Tunable parameters (all new in 1.2.0 unless noted)

| YAML key | Env | Default | Description |
|---|---|---|---|
| `settings.fill_method` | `CDE_FILL_METHOD` | `pushpull` | pushpull / radius / none |
| `settings.fill_depth_radius` | `CDE_FILL_RADIUS` | 35 | radius when fill_method=radius |
| `pipeline.loader_threads` | `CDE_LOADERS` | 2 | prefetch decoder threads |
| `pipeline.saver_threads` | `CDE_SAVERS` | 2 | PNG encode+write threads |
| `pipeline.depth` | `CDE_DEPTH` | savers+1 | frame slots (VRAM knob; ~0.5 GB/slot) |

---

## [1.1.0] — 2026-05-27 — Performance round 2

### Summary

Saver threads overlap GPU compute; GPU uchar→float convert; parallel PNG encoding; optional
color exports. End-to-end ~1800 ms/img → ~440 ms/img vs. the initial port.

### Changes

- **Parallel PNG encoding** (`std::async` per output file) + **background saver threads**:
  encode and disk write run on dedicated threads, overlapping the next image's compute.
  2 savers is the measured knee on the 36-core workstation.
- **Optional `_color` exports** (`saving.store_color_coded_maps`, default `false`): skips the
  3 colormapped depth/variance PNGs (3 of the 7 per-image encodes) for a significant save time
  reduction. Set `true` for full parity with the CPU reference output layout.
- **GPU uchar→float convert**: see 1.2.0 entry above (landed in this round, tagged in 1.2.0).

---

## [1.0.0] — 2026-05-26 — Initial GPU port

### Summary

Full CUDA port of the CPU light-field depth-estimation reference
(`LfDepthEstimation`) across all 7 algorithmic phases, verified against the CPU
reference to within the established mismatch budget (mean abs diff ~0.07/65535 on depth).

### Phases ported

1. Image load + uchar→float intensity buffer
2. Intensity gradient (central difference)
3. Raw inverse-virtual-depth estimation (stereo epipolar matching)
4. Raw depth filtering (outlier removal, hole fill, smoothing)
5. Central-perspective projection (scatter + winner + finalize)
6. CP depth filtering (outlier, hole fill, regularize, fill for synthesis, smooth)
7. Totally-focused image synthesis

### Infrastructure

- `CudaBuffer<T>` — RAII device buffer backed by `DeviceMemoryPool` (caching allocator,
  eliminates ~45 `cudaMalloc/Free` per image).
- `DeviceDepthMap` — SoA device representation of the CP/raw depth hypothesis maps.
- `StageTimer` / `ScopedCpuTimer` / `ScopedGpuTimer` — per-stage timing facility.
- YAML driver (`main.cpp`) compatible with the CPU reference's `settings.yaml` schema.
- Docker images + GitLab CI.
- 10 ctest fixtures verifying each pipeline stage against CPU reference dumps.
