# CUDAToolkit is found at the top level (CUDA::cudart targets are available here).
# `--use_fast_math` breaks bit-exact verification against the CPU reference, so it is
# enabled for Release builds only; verification (Debug) uses precise math.
set(CDE_CUDA_OPTS $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
                  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:--use_fast_math>)

########################################################################################################################
# Kernels library (device code only, OpenCV-free) ######################################################################
#   Kept independent of host I/O so tests can link the kernels in isolation.
########################################################################################################################

add_library(${PROJECT_NAME}_kernels
        core/LfDepthEstimationKernels.cu
        core/LfDepthEstimationKernels.cuh
        core/StereoKernels.cu
        core/StereoKernels.cuh
        core/RawFilterKernels.cu
        core/RawFilterKernels.cuh
        core/SetCpKernels.cu
        core/SetCpKernels.cuh
        core/CpFilterKernels.cu
        core/CpFilterKernels.cuh
        core/PushPullKernels.cu
        core/PushPullKernels.cuh
        core/TfKernels.cu
        core/TfKernels.cuh
        core/TfModelKernels.cu
        core/TfModelKernels.cuh
        geometry/DeviceCameraModel.cuh
        dataTypes/DeviceDepthMap.cuh
        geometry/DeviceMicroLensGrid.cuh
        geometry/DeviceEpiPolarWeb.cuh
)

target_include_directories(${PROJECT_NAME}_kernels PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:include/CudaDepthEstimation>
)

target_link_libraries(${PROJECT_NAME}_kernels PUBLIC
        CUDA::cudart
)

target_compile_options(${PROJECT_NAME}_kernels PRIVATE ${CDE_CUDA_OPTS})

# Per-thread default stream: each host thread gets its own default stream, so the saver thread's
# device->host download overlaps the compute thread's kernels (the A/B/C pipeline) instead of the
# legacy null stream serializing them. PUBLIC so the orchestrator, the executable, and the tests all
# compile their CUDA runtime calls with the same semantics. Single-threaded tests are unaffected
# (one thread == one default stream, identical ordering).
target_compile_definitions(${PROJECT_NAME}_kernels PUBLIC CUDA_API_PER_THREAD_DEFAULT_STREAM=1)

set_target_properties(${PROJECT_NAME}_kernels PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        # Bake the device link into the archive so the kernels' cross-TU __device__
        # references resolve at build time. Without this, an *installed* RDC static
        # library is not device-linked when consumed from another project (the
        # __cudaRegisterLinkedBinary_* symbol is missing at the consumer's link).
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
        # PIC so the exported archives can be linked into a shared library (the RVF
        # external-module plugin bundle, rvf-module/); applies to the host stubs and
        # the device-link object alike.
        POSITION_INDEPENDENT_CODE ON
)

########################################################################################################################
# Geometry library (host plenoptic grid geometry, OpenCV-free) #########################################################
#   Parses the XML calibration and builds the per-pixel lookup maps. Depends only on
#   pugixml; kept OpenCV-free so tests link it in isolation. Owns SettingsRuntime
#   (the lowest-level component that needs the runtime settings globals).
########################################################################################################################

add_library(${PROJECT_NAME}_geometry
        geometry/MicroLensGrid.cpp
        geometry/MicroLensGrid.h
        geometry/MicroLens.h
        geometry/EpiPolarWeb.cpp
        geometry/EpiPolarWeb.h
        geometry/EpiPolarLine.h
        geometry/PlenopticModel30.cpp
        geometry/PlenopticModel30.h
        Settings/SettingsRuntime.cpp
)

target_include_directories(${PROJECT_NAME}_geometry PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:include/CudaDepthEstimation>
)

target_link_libraries(${PROJECT_NAME}_geometry PUBLIC
        pugixml
)

# PIC on all exported archives: see the note on the kernels target.
set_target_properties(${PROJECT_NAME}_geometry PROPERTIES POSITION_INDEPENDENT_CODE ON)

########################################################################################################################
# utils library ########################################################################################################
########################################################################################################################

# Renamed from the generic `utils` to a project-prefixed target so it does not clash
# with same-named targets in consuming projects (e.g. robot-vision-framework-cpp also
# defines `utils`) and so the exported target set stays namespaced.
add_library(${PROJECT_NAME}_utils
        utils/FileManager.cpp
        utils/FileManager.h
)

target_include_directories(${PROJECT_NAME}_utils PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:include/CudaDepthEstimation>
        ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(${PROJECT_NAME}_utils PRIVATE
        CUDA::cudart
        ${OpenCV_LIBS}
        pugixml
)

set_target_properties(${PROJECT_NAME}_utils PROPERTIES POSITION_INDEPENDENT_CODE ON)

########################################################################################################################
# Core library (host orchestration + image I/O) ########################################################################
########################################################################################################################

add_library(${PROJECT_NAME}_lib
        core/LfDepthEstimation.cpp
        core/LfDepthEstimation.h
        core/CudaDevice.cu
        core/CudaDevice.h
        core/RawPreprocess.cpp
        core/RawPreprocess.h
        Settings/SettingsFile.cpp
        Settings/SettingsFile.h
        utils/opencv_wrapper.cpp
        utils/opencv_wrapper.h
)

target_include_directories(${PROJECT_NAME}_lib PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:include/CudaDepthEstimation>
        ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(${PROJECT_NAME}_lib PUBLIC
        ${PROJECT_NAME}_kernels
        ${PROJECT_NAME}_geometry
        ${PROJECT_NAME}_utils
        CUDA::cudart
        ${OpenCV_LIBS}
        pugixml
        yaml-cpp
)

target_compile_options(${PROJECT_NAME}_lib PRIVATE ${CDE_CUDA_OPTS})

set_target_properties(${PROJECT_NAME}_lib PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
        POSITION_INDEPENDENT_CODE ON
)

########################################################################################################################
# Main executable ######################################################################################################
########################################################################################################################

add_executable(${PROJECT_NAME}
        main.cpp
)

target_link_libraries(${PROJECT_NAME} PRIVATE ${PROJECT_NAME}_lib ${PROJECT_NAME}_utils yaml-cpp Threads::Threads)

set_target_properties(${PROJECT_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

########################################################################################################################
# Benchmark executable — pure-compute throughput, no disk I/O ########################################################
########################################################################################################################

add_executable(${PROJECT_NAME}_bench
        benchmark.cpp
)

target_link_libraries(${PROJECT_NAME}_bench PRIVATE ${PROJECT_NAME}_lib ${PROJECT_NAME}_utils yaml-cpp)

set_target_properties(${PROJECT_NAME}_bench PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

########################################################################################################################
# Install / export ######################################################################################################
#   Lets another CMake project consume the host orchestrator via:
#       find_package(CudaDepthEstimation REQUIRED)
#       target_link_libraries(my_target PRIVATE CudaDepthEstimation::lib)
########################################################################################################################

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# Clean namespaced aliases (CudaDepthEstimation::lib etc.) instead of the verbose
# CudaDepthEstimation::CudaDepthEstimation_lib.
set_target_properties(${PROJECT_NAME}_lib      PROPERTIES EXPORT_NAME lib)
set_target_properties(${PROJECT_NAME}_kernels  PROPERTIES EXPORT_NAME kernels)
set_target_properties(${PROJECT_NAME}_geometry PROPERTIES EXPORT_NAME geometry)
set_target_properties(${PROJECT_NAME}_utils    PROPERTIES EXPORT_NAME utils)

# _lib is the public entry point; the others are its transitive deps and must be in
# the same export set so the generated targets file is self-consistent.
install(TARGETS
            ${PROJECT_NAME}_lib
            ${PROJECT_NAME}_kernels
            ${PROJECT_NAME}_geometry
            ${PROJECT_NAME}_utils
        EXPORT CudaDepthEstimationTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

# Install the whole src/ header tree (preserving core/, cuda/, geometry/, dataTypes/,
# utils/ subdirs) so `#include "core/LfDepthEstimation.h"` and its transitive .cuh
# includes resolve from the install tree.
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/
        DESTINATION include/CudaDepthEstimation
        FILES_MATCHING
            PATTERN "*.h"
            PATTERN "*.cuh"
)

install(EXPORT CudaDepthEstimationTargets
        FILE CudaDepthEstimationTargets.cmake
        NAMESPACE CudaDepthEstimation::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CudaDepthEstimation
)

configure_package_config_file(
        ${CMAKE_SOURCE_DIR}/cmake/CudaDepthEstimationConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/CudaDepthEstimationConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CudaDepthEstimation
)

write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/CudaDepthEstimationConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
)

install(FILES
            ${CMAKE_CURRENT_BINARY_DIR}/CudaDepthEstimationConfig.cmake
            ${CMAKE_CURRENT_BINARY_DIR}/CudaDepthEstimationConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CudaDepthEstimation
)
