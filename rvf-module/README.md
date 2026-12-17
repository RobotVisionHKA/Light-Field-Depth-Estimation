# RVF external-module bundle: Light-Field Depth (CUDA)

Wraps `LfDepthEstimation` behind the RVF external-module C ABI
(`ExternalModuleApi.h`, copied verbatim from the RVF tree, ABI v1). RVF
discovers the bundle on `RVF_MODULE_PATH` (default `/opt/rvf-modules`), shows a
"Light-Field Depth (CUDA)" processing tab, and runs the estimator without any
build-time coupling — this replaces the old in-tree `LfDepthProcessor` /
`USE_DEPTH_ESTIMATION` integration.

> **RVF (robot-vision-framework-cpp) is not public yet; its release is planned.** Until
> then the two files copied from it — `rvf-module/ExternalModuleApi.h` (the plugin ABI) and
> `src/core/FlatFieldCorrection.h` (the flat-field format) — are the reference, and paths
> into the RVF tree mentioned in this repository cannot be followed.

## Outputs

| stream | format | notes |
|---|---|---|
| `<camera>_lf_depth` | F32 (ScalarMap32f, .exr) | inverse virtual depth, NaN = invalid |
| `<camera>_lf_variance` | F32 | NaN = invalid; disable via `emit_variance` |
| `<camera>_lf_focus` | MONO8 | totally-focused image |
| `<camera>_lf_focus_color` | BGR8 | only with `color: true` |

All outputs are `ceil(raw/resolution_divider)` per dimension. The estimator is
constructed on the first frame (sizes itself from it); a mid-stream resolution
change is a hard error — the MLA calibration is resolution-specific.

## Configuration: per key or a settings file

The manifest's config entries set the estimator per key. Alternatively
`settings_file` names the estimator's YAML settings file — the same schema the
CLI reads (`CudaDepthEstimation <settings.yaml>`, see
`examples/lifmcr_plants01.yaml`). The file then supplies the MLA calibration
(`input.micro_lens_calibration_file_path`), the `settings:` block, the Bayer
pattern and the flat-field image; the per-key values of those are ignored,
because a host such as RVF passes every manifest default and deliberate
overrides could not be told apart. `color`, `emit_variance`, `double_web` and
`apply_flat_field` stay per key. The file's `cuda_device` (its first entry)
picks the GPU when the host passes none (`device_index` -1). Relative paths in the file resolve against the file's directory.
This is how a standalone host hands the depth estimation its own settings without knowing their contents.

## Camera model

Since module version 1.3.0 the module runs with the plenoptic camera model. It
is set through the settings file only (there is no per-key entry), with the
CLI's `camera_model:` block:

```yaml
input:
  micro_lens_calibration_file_path: MLA_Calibration.xml
camera_model:
  use_camera_model: true
  camera_model_file_path: CameraModel.xml
  use_central_perspective_projection: true
  position_projection_plane: 2
settings:
  depth_image_resolution_divider: 2
```

| key (`camera_model:`) | effect |
|---|---|
| `use_camera_model` | `true` loads the model. `false` (default): the other three keys are ignored. |
| `camera_model_file_path` | The model's `.xml`. Absolute, or relative to the settings file's directory. Required with the model. |
| `use_central_perspective_projection` | `true`: the depth map, the variance and the totally-focused images are projected onto a central-perspective plane. `false`: they stay on the micro-lens-array raster. |
| `position_projection_plane` | Position of that plane, in units of the model's B (`2` = 2·B from the micro-lens array). Required with the projection. |

What the model changes:

- The raw image is undistorted on load (one CPU `cv::remap` per frame, only when
  the model has `MicroLensCenterAdjustment` on), and the stereo uses the model's
  undistorted lens and image centres.
- The outputs keep their size, `ceil(raw/resolution_divider)`, and the depth
  stays **inverse virtual depth**; the metric conversion (f_L, b_L0, B) is the
  consumer's.
- `settings.fill_depth_radius` defaults to 150 instead of 17 (as in the CPU
  reference); a value in the file still wins.

Requirements on the model file:

- Only the plenoptic model 3.0 is supported. The file must carry the version:
  `<CalibrationModel version="3.0">Plenoptic</CalibrationModel>`. A file
  without the attribute is refused; add it by hand:

      sed -i 's#<CalibrationModel>Plenoptic</CalibrationModel>#<CalibrationModel version="3.0">Plenoptic</CalibrationModel>#' CameraModel.xml

- The model's `ImageSize` must be the raw image divided by
  `settings.depth_image_resolution_divider` (a 6560x4948 raw image with a
  3280x2474 model needs divider 2).

Errors:

| message | when | cause |
|---|---|---|
| `camera_model.camera_model_file_path '...' is missing or not an .xml file` | create | wrong path (relative paths start at the settings file) or wrong extension |
| `camera_model.position_projection_plane is required with use_central_perspective_projection` | create | the key is missing |
| `setCameraModel failed for camera model '...'` | first frame | unreadable file, not version 3.0, or `ImageSize` does not match the divider; the estimator's own line on stdout/stderr names which |
| `camera_model.use_camera_model is not supported by the RVF module yet` | create | the installed bundle is older than 1.3.0 (`version` in its `module.yaml`); install this one |

A host that also reads the camera model must be
given the same file, and must treat the module's images as undistorted.

## Raw input: Bayer pattern and flat-field

| key (settings file) | module key | effect |
|---|---|---|
| `input.bayer_pattern` | `bayer_pattern` | `none` \| `RG` \| `GR` \| `GB` \| `BG` (GenICam). Not `none`: the module takes the raw MONO8 mosaic and demosaics it. |
| `input.flat_field_correction_path` | `flat_field_correction` (RVF fills it) | RVF's flat-field correction of the camera (16-bit PNG + `.json` sidecar, from raw white images). Applied to the **raw mosaic before the demosaic**, per mosaic pixel, so each Bayer channel keeps its level (devignetting, no white balance). The preferred flat-field. |
| `input.flat_field_image_path` | `flat_field_image` | **Deprecated** (warning at create): a BGR white image at raw size (lfmlacalibration's `artificial_white_image.png`), applied per channel **after** the demosaic (gain = brightest lit value / white, 1 where unlit). |
| – | `apply_flat_field` | `false`: neither is applied. For sources that are already corrected, e.g. the `corrected` stream of RVF's photometric module — RVF still exports the camera's correction by serial, which would otherwise apply twice. |

The flat-field correction map itself is computed outside the module (RVF's
photometric calibration from raw white images).

Inside RVF leave `bayer_pattern` at `none`: RVF demosaics camera streams itself
from their pixel format and delivers BGR8. The RVF flat-field correction
(`flat_field_correction`, filled from the camera's calibration store) is defined
on the raw mosaic: with it and `bayer_pattern: none` the module requests RVF's
`RAW8` input — the camera stream as captured (BayerXX8 not demosaiced, or Mono8)
with its Bayer pattern per frame — and demosaics after the correction. This
needs an RVF with the raw-input extension (`RVF_XMOD_FMT_RAW8`); an older RVF
skips every frame ("unsupported input pixel format"). The legacy white image
works on both paths.
Note: lfmlacalibration before `fix/rawbayer-rg-demosaic` wrote the white image
with red and blue swapped.

## Build

In-tree (part of the estimator build, `CDE_BUILD_RVF_MODULE=ON` by default):

    cmake --build <build-dir> --target rvf_module

Standalone against an installed package:

    cmake -B build -DCUDA_DEPTH_ESTIMATION_ROOT=/opt/CudaDepthEstimation
    cmake --build build

Requires the estimator package to be built with PIC archives (the exported
targets set `POSITION_INDEPENDENT_CODE ON`) and a CUDA arch matching the target
GPU (`CMAKE_CUDA_ARCHITECTURES`, Docker ARG `CUDA_DEPTH_ARCH`, default `86;120`).

## Deploy

    cmake --install <build-dir> --component rvf_bundle    # -> /opt/rvf-modules/lf-depth

assembles the bundle into `${RVF_MODULE_DIR}/lf-depth` (cache variable, default
`/opt/rvf-modules`; a plain `cmake --install` also installs the estimator package).
By hand:

    ./make_bundle.sh <build-dir>/rvf-module/librvf_module.so /opt/rvf-modules/lf-depth

Then run RVF with `/opt/rvf-modules` mounted (its default `RVF_MODULE_PATH`).
Validate headlessly with RVF's probe tool:

    rvf_module_probe /opt/rvf-modules/lf-depth --device 0 \
        --kv calibration_xml=/path/to/MLA_Calibration.xml

or with a settings file (the way to test a camera model):

    rvf_module_probe /opt/rvf-modules/lf-depth --device 0 \
        --kv settings_file=/path/to/settings.yaml

The bundle must be assembled where the plugin was built (in the build container
when it was built there): `make_bundle.sh` collects the runtime libraries with
`ldd`. The installed version is the `version` of `<bundle>/module.yaml`.

## Configuration notes

- `settings_file` is an absolute path, or relative to the bundle directory;
  the paths inside it are relative to the file itself.
- `calibration_xml` is required (unless the settings file names it): absolute path, or relative to the bundle
  directory (ship per-camera calibrations under `<bundle>/calib/` if desired).
  The old panel's auto-resolve-by-camera-serial is not available through the
  generic module panel.
- Defaults match the estimator CLI, NOT the old `LfDepthConfig`: notably
  `fill_method` defaults to `pushpull` (complete hole fill) instead of the old
  `radius`. Set `fill_method: radius`, `fill_radius: 35` for CPU-reference
  parity.
- One estimator instance is created per RVF worker (~0.5 GB VRAM each). All
  workers use the single `device_index` RVF passes; per-worker multi-GPU spread
  is not supported through the module seam.
