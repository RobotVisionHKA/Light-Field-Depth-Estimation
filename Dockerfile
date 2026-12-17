# GPU depth-estimation build image — toolchain aligned with robot-vision-framework-cpp (RVF).
#
# The image matches RVF's host toolchain (Ubuntu 22.04 / OpenCV 4.5.4 / gcc-11), so the package
# installed to /opt/CudaDepthEstimation is ABI-compatible with consumers built on that toolchain.
# CUDA is 12.8, the first toolkit that emits Blackwell (sm_120, RTX 5090) code; it needs an
# NVIDIA driver >= 570.26 on the host.
#
# Besides the find_package install, the image also assembles the RVF external-module plugin
# bundle (rvf-module/) at /opt/rvf-modules/lf-depth — the runtime deliverable RVF dlopens.
# Extract either tree to the host with the same `docker run … cp` flow.
#
#   docker build -t cuda-depth-estimation:12.8 .
#   # override the CUDA arch to match the consumer's GPUs, e.g. --build-arg CUDA_DEPTH_ARCH=86
#   # extract the install and/or the bundle to the host, see docs/export-and-install.md

########################################################################################################################
# Stage 1: toolchain — Ubuntu 22.04 / CUDA 12.8 / OpenCV 4.5.4 / gcc-11 #################################################
########################################################################################################################
ARG CUDA_VERSION=12.8.1
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu22.04 AS toolchain

ENV DEBIAN_FRONTEND=noninteractive

# All build dependencies come from apt. Ubuntu 22.04 provides OpenCV 4.5.4 (matches RVF), CMake
# 3.22.1 (meets the project's cmake_minimum_required(3.22.1)) and gcc-11 by default. The
# project's only libraries are OpenCV, PugiXML, yaml-cpp and the CUDA toolkit.
# `apt-get upgrade` first: the NVIDIA base ships a STALE gcc-11 build
# (11.4.0-1ubuntu1~22.04, Apr 2023) that `apt-get install build-essential` leaves in place
# (dependency already satisfied). That build segfaults ("internal compiler error" in
# c_common_nodes_and_builtins, address-layout-sensitive — ~80% of invocations) under newer
# host kernels (seen with 6.8.0-110); the current ~22.04.3 build is fixed. Upgrading also
# refreshes glibc to the matching patch level.
# UBUNTU_MIRROR (optional, e.g. http://ftp.fau.de/ubuntu): fetch from that mirror instead of
# archive/security.ubuntu.com, for when those do not resolve. Empty (default) leaves the
# sources untouched; when set, the original sources.list is restored after the install.
ARG UBUNTU_MIRROR=
RUN if [ -n "$UBUNTU_MIRROR" ]; then \
        cp /etc/apt/sources.list /etc/apt/sources.list.orig \
        && sed -i -E "s#https?://(archive|security)\.ubuntu\.com/ubuntu/?#${UBUNTU_MIRROR}#g" /etc/apt/sources.list; \
    fi \
    && apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        git \
        libopencv-dev \
        libpugixml-dev \
        libyaml-cpp-dev \
        libgtest-dev \
        googletest \
    && rm -rf /var/lib/apt/lists/* \
    && if [ -f /etc/apt/sources.list.orig ]; then mv /etc/apt/sources.list.orig /etc/apt/sources.list; fi

# Ubuntu ships GoogleTest as sources only; build + install the static libs so the bare
# gtest / gtest_main link names resolve.
RUN cmake -S /usr/src/googletest -B /tmp/gtest-build \
    && cmake --build /tmp/gtest-build --parallel "$(nproc)" \
    && cmake --install /tmp/gtest-build \
    && ldconfig \
    && rm -rf /tmp/gtest-build

########################################################################################################################
# Stage 2: build + install the find_package-able package to /opt/CudaDepthEstimation ###################################
########################################################################################################################
# The install tree (static libs + headers + CudaDepthEstimationConfig.cmake + the CLI) is what
# consumers pick up via find_package(CudaDepthEstimation). RVF's CMake defaults
# CUDA_DEPTH_ESTIMATION_ROOT to /opt/CudaDepthEstimation, so mounting or COPY --from-ing this
# tree needs no extra flags on the consumer side.
FROM toolchain AS build

# Must match the consumer's CMAKE_CUDA_ARCHITECTURES: the kernel archives are RDC / device-
# linked, so the SASS baked here has to cover the consumer's GPUs. 86 = RTX A5000/A5500/3090
# (Ampere), 120 = RTX 5090 (Blackwell). CMake's plain numbers also embed PTX for each, so
# newer GPUs can still JIT. Semicolon-separated; quote it on the command line.
ARG CUDA_DEPTH_ARCH="86;120"
# Stamp a meaningful package version (find_package(CudaDepthEstimation X.Y) checks it); the
# build defaults to 0.0.0 when this is unset. Keep in sync with CHANGELOG.md.
ARG IO_PROJECT_VERSION=1.6.0
ENV IO_PROJECT_VERSION_ENV=${IO_PROJECT_VERSION}

# Build the CLI + install tree AND the RVF plugin (rvf_module, in-tree build), then assemble
# the ready-to-mount bundle: librvf_module.so + module.yaml + the ldd closure of THIS image's
# runtime (OpenCV 4.5.4, cudart, pugixml) under lib/ — self-contained wherever it is dlopened.
COPY . /src
RUN cmake -S /src -B /src/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_DEPTH_ARCH}" \
        -DCMAKE_INSTALL_PREFIX=/opt/CudaDepthEstimation \
    && cmake --build /src/build --target CudaDepthEstimation rvf_module --parallel "$(nproc)" \
    && cmake --install /src/build \
    && /src/rvf-module/make_bundle.sh /src/build/rvf-module/librvf_module.so /opt/rvf-modules/lf-depth \
    && rm -rf /src/build
