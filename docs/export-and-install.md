# Installing the library and calling it from another program

The project exports a CMake package: an external program consumes it with
`find_package(CudaDepthEstimation)` and links `CudaDepthEstimation::lib`. `examples/export-consumer/` is a minimal
standalone program that validates it.

All commands below run from the repository root.

## 1. Build and install the package

```bash
cmake -S . -B build-export-test \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=$PWD/build-export-test/_install \
      -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4

cmake --build build-export-test -j"$(nproc)"
cmake --install build-export-test
```

This produces an install tree under `build-export-test/_install/`:

```
_install/
├── bin/CudaDepthEstimation              # the CLI, unchanged
├── include/CudaDepthEstimation/         # full header tree (core/, cuda/, geometry/, ...)
└── lib/
    ├── libCudaDepthEstimation_{lib,kernels,geometry,utils}.a
    └── cmake/CudaDepthEstimation/       # Config + Targets files for find_package()
```

Any `CMAKE_INSTALL_PREFIX` works (e.g. `/usr/local` with sudo); the `_install` subdir
keeps the test tree self-contained and disposable.

## 2. Consume it from another CMake project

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
auto depth = est.cpDepthSmoothed();   // or downloadResults(...) into pinned buffers
```

The consumer project only needs `LANGUAGES CXX` — no CUDA toolchain. The exported
kernel archives are device-linked at install time (`CUDA_RESOLVE_DEVICE_SYMBOLS`), and
`CUDA::cudart` comes in transitively via the package's `find_dependency(CUDAToolkit)`.
The `CUDA_API_PER_THREAD_DEFAULT_STREAM=1` compile definition also propagates
automatically, so multi-threaded consumers get the intended stream semantics.

Point the consumer at the install tree when configuring:

```bash
-DCMAKE_PREFIX_PATH=<repo>/build-export-test/_install
```

## 3. Validate with the example consumer

```bash
cmake -S examples/export-consumer -B build-export-test/consumer \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH=$PWD/build-export-test/_install \
      -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4

cmake --build build-export-test/consumer

# Smoke test: synthetic ramp image through the device gradient kernel.
./build-export-test/consumer/depth_export_consumer

# Optional full pipeline on a real plenoptic image:
./build-export-test/consumer/depth_export_consumer <calibration.xml> <image>
```

Expected output: `gradient kernel OK (gx=1.000, gy=0.000)` / `PASS`; with the
LiFMCR Plants01 calibration and an image, additionally
`full pipeline OK (~4.9M / 8.1M valid CP pixels, 3280x2474 out)`.

## Building with the Docker toolchain

The `Dockerfile` build image is **aligned with robot-vision-framework-cpp (RVF)**: Ubuntu
22.04 / OpenCV 4.5.4 / gcc-11, with CUDA 12.8 (RVF: 12.1; 12.8 is needed for Blackwell,
sm_120). A package built in it is ABI-compatible with RVF
and with any consumer on that toolchain. The one rule
that matters: **the package and its consumer must share a toolchain** — don't mix a
container-built package with a host-native consumer that links a different OpenCV.

The image is multi-stage and builds + installs the package to `/opt/CudaDepthEstimation` at
image-build time, so producing a host install is just build-then-copy-out (also in the
top-level `README.md`):

```bash
sudo mkdir -p /opt/CudaDepthEstimation && sudo chown "$(id -u):$(id -g)" /opt/CudaDepthEstimation
docker build -t cuda-depth-estimation:12.8 .          # --build-arg CUDA_DEPTH_ARCH=<sm> to match the consumer
docker run --rm --user "$(id -u):$(id -g)" \
    -v /opt/CudaDepthEstimation:/out \
    cuda-depth-estimation:12.8 cp -r /opt/CudaDepthEstimation/. /out/
```

The image also assembles the **RVF external-module bundle** (rvf-module/, the runtime
deliverable RVF dlopens — see `rvf-module/README.md`) at `/opt/rvf-modules/lf-depth`;
extract it the same way:

```bash
sudo mkdir -p /opt/rvf-modules/lf-depth && sudo chown "$(id -u):$(id -g)" /opt/rvf-modules/lf-depth
docker run --rm --user "$(id -u):$(id -g)" \
    -v /opt/rvf-modules/lf-depth:/out \
    cuda-depth-estimation:12.8 cp -r /opt/rvf-modules/lf-depth/. /out/
```

To validate the export inside the container (like sections 1–3, but against the baked
install), mount the repo and build the example consumer:

```bash
docker run --rm --gpus all \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$PWD":/workspace -w /workspace \
    cuda-depth-estimation:12.8 bash -c '
  set -e
  cmake -S examples/export-consumer -B /tmp/consumer -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH=/opt/CudaDepthEstimation
  cmake --build /tmp/consumer
  /tmp/consumer/depth_export_consumer      # needs the GPU
'
```

Docker-specific rules, each learned the hard way:

- **`--user "$(id -u):$(id -g)"`** — without it the container writes files your host user
  cannot delete (`-e HOME=/tmp` keeps tools that write to `$HOME` happy under the override).
  Pre-`chown` the host `/opt/CudaDepthEstimation` mount so the copy lands user-owned.
- **CUDA arch** — the kernel archives are RDC / device-linked, so build the image with
  `--build-arg CUDA_DEPTH_ARCH=<sm>` matching the consumer's `CMAKE_CUDA_ARCHITECTURES`
  (default `"86;120"`: Ampere, e.g. RTX A5000/3090, + RTX 5090). Only *running* needs the GPU; build/install/extract do not.
- **Consuming from another project:** point the consumer's `CMAKE_PREFIX_PATH` (or
  `CUDA_DEPTH_ESTIMATION_ROOT`) at `/opt/CudaDepthEstimation` — mount that host install into
  the consumer's build container, or `COPY --from=cuda-depth-estimation:12.8
  /opt/CudaDepthEstimation /opt/CudaDepthEstimation` in a derived image. The in-repo
  `rvf-module/` bundle build consumes it this way; RVF itself takes only the runtime
  bundle (see `rvf-module/README.md`).
- **Deployment** follows `Dockerfile.runtime` (build image + CLI on PATH); a slim
  multi-stage runtime is a planned follow-up.

## Gotchas

- **Same OpenCV on both sides.** The exported API passes `cv::Mat` across the library
  boundary, so package and consumer must build against the same OpenCV. In Docker both use
  the image's apt OpenCV 4.5.4 (found by default). For a **native host build** use the host
  apt OpenCV: `-DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4`; do not let CMake pick
  up a broken build in `/usr/local`. Never mix a Docker-built package with a host-native
  consumer.
- **Rebuild + reinstall after library changes.** Consumers link static archives; rebuild
  the image and re-copy the install for consumers to see new code.
- **Docker leftovers.** If a container wrote root-owned files into a build dir, `sudo rm -rf`
  it and start over.
- **robot-vision-framework-cpp** does not link this install at build time: it consumes the
  estimator as the runtime-discovered **lf-depth external-module bundle** (built from
  `rvf-module/` in this repo, which links the exported package, and installed under
  `/opt/rvf-modules/lf-depth`). See `rvf-module/README.md`.
