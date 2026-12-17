# RVF external-module plugin: librvf_module.so wrapping LfDepthEstimation.
#
# Builds either
#   - in-tree (add_subdirectory from the parent build; option CDE_BUILD_RVF_MODULE),
#     linking the just-built CudaDepthEstimation_lib target, or
#   - standalone against an installed package:
#       cmake -B build -DCUDA_DEPTH_ESTIMATION_ROOT=/opt/CudaDepthEstimation
#       cmake --build build
#
# No LANGUAGES CUDA needed: CUDA_RESOLVE_DEVICE_SYMBOLS baked the device link
# into the archives, so they link as ordinary host code. The archives must be
# PIC (POSITION_INDEPENDENT_CODE ON on the exported targets) to enter a MODULE.
cmake_minimum_required(VERSION 3.22)
project(cde_rvf_module LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(TARGET CudaDepthEstimation_lib)
    set(CDE_LIB CudaDepthEstimation_lib)          # in-tree
else()
    set(CUDA_DEPTH_ESTIMATION_ROOT "/opt/CudaDepthEstimation" CACHE PATH
        "Install prefix of the CudaDepthEstimation package")
    find_package(CudaDepthEstimation REQUIRED
        HINTS ${CUDA_DEPTH_ESTIMATION_ROOT}
              ${CUDA_DEPTH_ESTIMATION_ROOT}/lib/cmake/CudaDepthEstimation)
    set(CDE_LIB CudaDepthEstimation::lib)         # standalone
endif()

add_library(rvf_module MODULE plugin.cpp)

set_target_properties(rvf_module PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    PREFIX "lib"
    # Bundles ship their runtime closure in <bundle>/lib (RVF convention).
    INSTALL_RPATH "$ORIGIN/lib"
    BUILD_WITH_INSTALL_RPATH TRUE)

# Emit classic DT_RPATH instead of DT_RUNPATH: RUNPATH does NOT apply to the
# dependencies of the bundled libraries themselves (e.g. the bundled OpenCV's
# libtiff), so on a host without those system libs the dlopen fails deep in the
# closure. DT_RPATH is searched for the whole load chain rooted at the plugin,
# which is exactly what a self-contained <bundle>/lib needs.
target_link_options(rvf_module PRIVATE "LINKER:--disable-new-dtags")

target_link_libraries(rvf_module PRIVATE ${CDE_LIB})

# The estimator archives were compiled with default symbol visibility; without
# this their symbols (LfDepthEstimation, kernels, ...) would be re-exported by
# the plugin. Confine the export surface to the seven RVF_XMOD_EXPORT symbols.
target_link_options(rvf_module PRIVATE "LINKER:--exclude-libs,ALL")

# The CUDA runtime cannot be unloaded before process exit (unsupported by
# NVIDIA — its worker threads keep running in the unmapped code and segfault).
# RVF's loader dlcloses a plugin when its last reference goes away; nodelete
# turns that dlclose into a no-op for this .so and keeps its dependency chain
# (libcudart, ...) mapped. Standard practice for dlopened CUDA plugins.
target_link_options(rvf_module PRIVATE "LINKER:-z,nodelete")

# `cmake --install <build>` assembles the bundle straight into RVF's module dir
# (RVF_MODULE_PATH, default /opt/rvf-modules): <RVF_MODULE_DIR>/lf-depth.
# Component rvf_bundle: `cmake --install <build> --component rvf_bundle` installs
# only the bundle, not the estimator package.
set(RVF_MODULE_DIR "/opt/rvf-modules" CACHE PATH "RVF external-module directory (RVF_MODULE_PATH)")
install(CODE "
    set(bundle_dir \"\$ENV{DESTDIR}${RVF_MODULE_DIR}/lf-depth\")
    message(STATUS \"Installing RVF module bundle: \${bundle_dir}\")
    execute_process(
        COMMAND bash \"${CMAKE_CURRENT_SOURCE_DIR}/make_bundle.sh\" \"$<TARGET_FILE:rvf_module>\" \"\${bundle_dir}\"
        RESULT_VARIABLE bundle_result)
    if(NOT bundle_result EQUAL 0)
        message(FATAL_ERROR \"Assembling the RVF module bundle failed (\${bundle_result})\")
    endif()
" COMPONENT rvf_bundle)
