# CudaDepthEstimation

Depth estimation for **focused plenoptic (light-field) cameras** on the GPU. From one raw
plenoptic image and the camera's micro-lens calibration it computes

- a semi-dense, probabilistic **depth map** (inverse virtual depth with a variance per pixel),
- a filled depth map, and
- the **totally-focused** (all-in-focus) image.

The estimator matches every pixel along epipolar lines between neighbouring micro-lens
images, fuses the observations in a Bayesian depth filter, projects the result to a central
perspective and synthesises the totally-focused image from it. It is a CUDA port of a CPU
reference implementation and is verified against it stage by stage. On an RTX A5000 the
pure computation takes about 48 ms per 6560x4948 frame (about 20 frames per second).

How the algorithm and the code are organised:
[`docs/depth-estimation-structure.md`](docs/depth-estimation-structure.md).

The repository builds

- `CudaDepthEstimation` — a command-line tool that processes a folder of images from one
  YAML settings file,
- `CudaDepthEstimation_bench` — a pure-compute benchmark,
- an installable CMake package (`find_package(CudaDepthEstimation)`, target
  `CudaDepthEstimation::lib`) for use from another program, and
- an optional plugin for the Robot Vision Framework ([`rvf-module/`](rvf-module/README.md)).

## Requirements

- An NVIDIA GPU and its driver. Building needs no GPU; running does.
- CUDA toolkit 11.7 or newer (12.8 or newer for RTX 50-series GPUs, with driver >= 570.26)
- CMake 3.22.1 or newer and a C++17 compiler
- OpenCV 4, pugixml, yaml-cpp
- GoogleTest (the tests are part of the default build)

On Ubuntu 22.04 the libraries are
`libopencv-dev libpugixml-dev libyaml-cpp-dev libgtest-dev`; the `Dockerfile` shows the
complete setup.

## Build

### Native

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

The binaries land in `build/bin/`. Set `-DCMAKE_CUDA_ARCHITECTURES=<sm>` to target a
specific GPU generation, and `-DOpenCV_DIR=...` if CMake picks up the wrong OpenCV.
`-DCDE_BUILD_RVF_MODULE=OFF` skips the plugin.

### Docker

```bash
docker build -t cuda-depth-estimation:latest .
docker run --rm --gpus all -v /path/to/data:/data \
    cuda-depth-estimation:latest \
    /opt/CudaDepthEstimation/bin/CudaDepthEstimation /data/settings.yaml
```

The image (Ubuntu 22.04, CUDA 12.8, OpenCV 4.5.4) builds the project and installs it to
`/opt/CudaDepthEstimation`. Build arguments:

| argument | default | meaning |
|---|---|---|
| `CUDA_DEPTH_ARCH` | `86;120` | GPU architectures to compile for (86 = RTX 30-series / A5000, 89 = RTX 40-series, 120 = RTX 50-series) |
| `CUDA_VERSION` | `12.8.1` | tag of the `nvidia/cuda` base image |
| `UBUNTU_MIRROR` | empty | apt mirror to use instead of `archive.ubuntu.com` |

`Dockerfile.runtime` derives an image with the tool on `PATH`.

## Run

```bash
build/bin/CudaDepthEstimation <settings.yaml>
```

The tool takes one argument, the settings file. It names the micro-lens calibration, the
folder of input images (`.bmp`, `.png`, `.jpg`) and the output folder; the whole folder is
processed. [`examples/lifmcr_plants01.yaml`](examples/lifmcr_plants01.yaml) is a complete,
commented settings file for a scene of the LiFMCR dataset — adjust its three paths.

Each run creates `Depth_Estimation_<timestamp>/` in the output folder with, depending on
the `saving` switches:

| folder | content |
|---|---|
| `Images_Depth` | depth map (inverse virtual depth), 16-bit PNG |
| `Images_Depth_Filled` | depth map after hole filling |
| `Images_DepthVar` | variance of the depth map |
| `Images_Focused` | totally-focused image, grey |
| `Images_Focused_color` | totally-focused image, colour |
| `Images_Preprocessed` | the input frames after demosaic and flat-field correction |
| `*_color` | colour-coded versions of the depth and variance maps |

The tool exits non-zero when it could not read its inputs or skipped a frame.

## Settings file

Missing keys keep their defaults, except the four `saving` keys marked *required*. Relative
input paths are relative to the settings file's directory. Environment variables, where
given, override the file.

### `input`

| key | default | meaning |
|---|---|---|
| `micro_lens_calibration_file_path` | — | micro-lens array calibration (`.xml`) |
| `raw_processed_images_path` | — | folder with the input images |
| `bayer_pattern` | `none` | `none`, `RG`, `GR`, `GB` or `BG`: the images are raw Bayer mosaics and are demosaiced first |
| `flat_field_correction_path` | empty | flat-field correction (16-bit PNG with `.json` sidecar), applied to the raw mosaic before the demosaic |
| `raw_white_image_path` | empty | raw white image, or a folder of them (averaged), applied to the mosaic as `raw / (W / max W)`; excludes `flat_field_correction_path` |
| `grey_conversion` | `auto` | `auto`, `rgb2gray` or `bgr2gray`: how the colour image becomes the grey image the estimator works on |
| `flat_field_image_path` | empty | deprecated: a colour white image applied per channel after the demosaic |

### `camera_model`

| key | default | meaning |
|---|---|---|
| `use_camera_model` | `false` | use a plenoptic camera model (version 3.0) |
| `camera_model_file_path` | — | the camera model (`.xml`); needed with `use_camera_model: true` |
| `use_central_perspective_projection` | `false` | project the result onto a plane |
| `position_projection_plane` | `2` | position of that plane as a multiple of the model parameter B; needed with the projection |

Without `use_camera_model` the other three keys are ignored.

### `settings`

| key | environment | default | meaning |
|---|---|---|---|
| `fill_method` | `CDE_FILL_METHOD` | `pushpull` | hole filling: `pushpull` (pyramid fill, covers every pixel), `radius` (inverse-distance scan as in the CPU reference) or `none` |
| `fill_depth_radius` | `CDE_FILL_RADIUS` | 17, with a camera model 150 | search radius for `fill_method: radius`; 35 reproduces the CPU reference without a camera model |
| `fill_depth_iterations` | `CDE_FILL_ITERATIONS` | 1 | number of fill passes; only meaningful for `radius` |
| `smooth_depth_map_after_filling` | — | `false` | smooth the filled depth map (median, then mean) |
| `smooth_filter_radius` | `CDE_SMOOTH_RADIUS` | 5 | radius of that smoothing, 1 to 10 |
| `outlier_removal_factor` | `CDE_OUTLIER_FAC` | 4.0 | neighbourhood outlier test; larger keeps more pixels |
| `outlier_variance_removal_factor` | `CDE_OUTLIER_VAR_FAC` | 4.0 | variance outlier test; larger keeps more pixels |
| `max_stereo_rings` | `CDE_MAX_RINGS` | -1 | upper bound on the epipolar rings searched per pixel; -1 = all |
| `depth_image_resolution_divider` | `CDE_RES_DIV` | 2 | output size = input size divided by this value; 1 = full resolution |

### `saving`

| key | default | meaning |
|---|---|---|
| `output_path` | *required* | output folder; created if missing |
| `store_central_perspective_depth_maps_png` | *required* | write the depth maps (original and filled) |
| `store_intensity_images` | *required* | write the grey totally-focused image |
| `store_depth_map_variances` | *required* | write the variance map |
| `store_color_intensity_images` | `false` | also write the colour totally-focused image |
| `store_color_coded_maps` | `false` | also write the colour-coded `*_color` maps |
| `store_preprocessed_images` | `false` | write the preprocessed input frames |
| `preprocessed_crop` | `[]` | `[x, y, w, h]` in raw pixels: crop of the stored preprocessed frames |
| `preprocessed_scale` | 1 | integer downscale factor of the stored preprocessed frames |
| `layout` | `classic` | `classic` (folders as above) or `rvf` (Robot Vision Framework streams, written directly into `output_path`) |
| `stream_id` | input folder name | stream name for `layout: rvf` |

`store_central_perspective_depth_maps_ply` and `store_raw_depth_maps_ply` belong to the CPU
reference's settings schema. They are accepted and ignored: this tool does not write point
clouds.

### `pipeline` and `cuda_device`

The tool decodes, computes and saves in parallel.

| key | environment | default | meaning |
|---|---|---|---|
| `pipeline.loader_threads` | `CDE_LOADERS` | 2 | threads that read and decode images ahead |
| `pipeline.saver_threads` | `CDE_SAVERS` | 2 | threads that encode and write the results |
| `pipeline.depth` | `CDE_DEPTH` | `saver_threads` + 1 | frames held on the GPU at once, about 0.5 GB of GPU memory each |
| `cuda_device` | `CDE_CUDA_DEVICE` | -1 | GPU index, or a list such as `[0, 1]` to spread the work; -1 = default device |

## Benchmark

```bash
build/bin/CudaDepthEstimation_bench <settings.yaml> [--frames N] [--warmup W] [--reps R] [--slots K]
```

Loads the images into memory first and then measures the computation alone, per stage and
in frames per second.

## Use as a library

After `cmake --install build --prefix <prefix>`:

```cmake
find_package(CudaDepthEstimation REQUIRED)
target_link_libraries(my_target PRIVATE CudaDepthEstimation::lib)
```

```cpp
#include "core/LfDepthEstimation.h"

LfDepthEstimation est(width, height);
est.setGeometry(calibXmlPath);
est.loadImage(grayMat);        // CV_8UC1
est.computeGradient();
est.estimate();
auto depth = est.cpDepthSmoothed();
```

The consumer needs no CUDA compiler, but it must use the same OpenCV as the package.
Details and a minimal consumer project:
[`docs/export-and-install.md`](docs/export-and-install.md) and `examples/export-consumer/`.

## Robot Vision Framework plugin

`rvf-module/` wraps the estimator as an external module for the Robot Vision Framework
(RVF), which loads it at runtime. RVF is not public yet; its release is planned. See
[`rvf-module/README.md`](rvf-module/README.md).

## Tests

```bash
ctest --test-dir build --output-on-failure
```

Most tests compare each stage with intermediate results dumped from the CPU reference
implementation. These dumps are large and not part of the repository, and the CPU reference
is needed to create them ([`tests/fixtures/README.md`](tests/fixtures/README.md)). Without
them, and without `-DCDE_CALIB_XML=<calibration.xml>`, these tests are skipped. The tests of
the preprocessing, the settings file and the depth-map reset run without any data.

## License

GNU General Public License, version 3 — see [`LICENSE.md`](LICENSE.md).

Copyright (C) Hochschule Karlsruhe - University of Applied Sciences, Niclas Zeller,
Aymeric Fleith, Julian Zirbel.
