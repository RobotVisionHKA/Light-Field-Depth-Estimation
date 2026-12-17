#!/usr/bin/env bash
#
# Regenerate the CPU gradient golden dumps used by the gradient verification test.
#
# Builds the CPU reference project (LfDepthEstimation) with -DDUMP_INTERMEDIATES,
# runs it on a sample plenoptic image with $CDE_DUMP_EXIT set so it dumps the
# gradient buffers and exits before the expensive depth pipeline. Output (DMP1
# binaries) lands in this directory. The dumps are large (~40 MB each) and are
# gitignored; this script reproduces them on demand.
#
# Override defaults via env vars:
#   CPU_PROJECT  path to the LfDepthEstimation (CPU reference) checkout — required
#   OPENCV_DIR   OpenCV cmake config dir (the distribution's apt OpenCV by default)
#   SAMPLE       which sample dataset under sample_data/ to use (default: Andreas)
#
set -euo pipefail

FIXTURE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPU_PROJECT="${CPU_PROJECT:?set CPU_PROJECT to the LfDepthEstimation (CPU reference) checkout}"
OPENCV_DIR="${OPENCV_DIR:-/usr/lib/x86_64-linux-gnu/cmake/opencv4}"
SAMPLE="${SAMPLE:-Andreas}"
BUILD_DIR="${BUILD_DIR:-/tmp/cpu-build-dump}"

CALIB="$(ls "${CPU_PROJECT}/sample_data/${SAMPLE}"/*.xml | head -1)"
IMAGE_DIR="${CPU_PROJECT}/sample_data/${SAMPLE}/Image"

echo "Building CPU reference with DUMP_INTERMEDIATES ..."
cmake -S "${CPU_PROJECT}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release \
      -DDUMP_INTERMEDIATES=ON -DOpenCV_DIR="${OPENCV_DIR}" >/dev/null
cmake --build "${BUILD_DIR}" -j"$(nproc)" >/dev/null

CONFIG="$(mktemp --suffix=.yaml)"
cat > "${CONFIG}" <<EOF
input:
  micro_lens_calibration_file_path: ${CALIB}
  raw_processed_images_path: ${IMAGE_DIR}
camera_model:
  use_camera_model: false
settings:
  smooth_depth_map_after_filling: false
saving:
  output_path: $(mktemp -d)
  store_central_perspective_depth_maps_ply: false
  store_central_perspective_depth_maps_png: false
  store_raw_depth_maps_ply: false
  store_intensity_images: false
  store_depth_map_variances: false
EOF

# STAGE=gradient (default): dump image/grid/epiweb/gradient then exit (fast).
# STAGE=rawdepth: additionally run estimateVirtualDepth and dump the raw depth map.
STAGE="${STAGE:-gradient}"
echo "Running CPU reference (stage=${STAGE}) ..."
( cd "$(mktemp -d)" && \
  CDE_DUMP_DIR="${FIXTURE_DIR}" CDE_DUMP_EXIT=1 CDE_DUMP_STAGE="${STAGE}" \
    "${BUILD_DIR}/bin/LfDepthEstimation" "${CONFIG}" )

echo "Wrote dumps to ${FIXTURE_DIR}:"
ls -la "${FIXTURE_DIR}"/*.dmp
