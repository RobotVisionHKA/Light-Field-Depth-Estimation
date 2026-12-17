cmake_minimum_required(VERSION 3.22.1)

# Standalone consumer of the *installed* CudaDepthEstimation package. Deliberately not
# part of the parent build: it exercises the exact find_package() path an external
# program (e.g. robot-vision-framework-cpp) uses.
#
# Configure against the install tree produced by `cmake --install build-export-test`:
#   cmake -S examples/export-consumer -B build-export-test/consumer \
#         -DCMAKE_BUILD_TYPE=Release \
#         -DCMAKE_PREFIX_PATH=$PWD/build-export-test/_install \
#         -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4
#
# CXX only (no CUDA language): the exported kernel archives are device-linked at
# install time (CUDA_RESOLVE_DEVICE_SYMBOLS), so a plain C++ project can consume them.
project(DepthExportConsumer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CudaDepthEstimation REQUIRED)

add_executable(depth_export_consumer main.cpp)
target_link_libraries(depth_export_consumer PRIVATE CudaDepthEstimation::lib)
