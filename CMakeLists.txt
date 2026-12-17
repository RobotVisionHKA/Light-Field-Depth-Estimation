cmake_minimum_required(VERSION 3.22.1)

# Library and Project Information
set(IO_PROJECT_DESCRIPTION "Light-field (plenoptic) depth estimation in CUDA")

# Set version, defaulting to 0.0.0 if not set
if(DEFINED ENV{IO_PROJECT_VERSION_ENV})
    set(IO_PROJECT_VERSION $ENV{IO_PROJECT_VERSION_ENV})
else()
    set(IO_PROJECT_VERSION 0.0.0)
endif()

# Create the project
project(CudaDepthEstimation VERSION ${IO_PROJECT_VERSION} DESCRIPTION ${IO_PROJECT_DESCRIPTION} LANGUAGES CXX CUDA)

# Set C++ standard to C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Enable CUDA language
enable_language(CUDA)

# Validate CUDA compiler version
if(NOT CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 11.7)
    message(FATAL_ERROR "CUDA version 11.7 or higher is required. Found: ${CMAKE_CUDA_COMPILER_VERSION}")
endif()

# Find CUDAToolkit
find_package(CUDAToolkit REQUIRED)

# Required Libraries
# OpenCV: no version pin; the code only uses long-stable APIs (imread/imwrite/cvtColor/Mat).
find_package(OpenCV REQUIRED)
find_package(PugiXML REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Threads REQUIRED)  # std::async parallel PNG encoding in the driver

# Ensure the libraries are found
foreach(PACKAGE IN ITEMS CUDAToolkit OpenCV PugiXML)
    if (NOT ${PACKAGE}_FOUND)
        message(FATAL_ERROR "${PACKAGE} library not found.")
    endif()
endforeach()

# Add subdirectory for source-specific configuration
add_subdirectory(src)

# RVF external-module plugin bundle (librvf_module.so wrapping LfDepthEstimation).
# Also buildable standalone against the installed package; see rvf-module/README.md.
option(CDE_BUILD_RVF_MODULE "Build the RVF external-module plugin (librvf_module.so)" ON)
if(CDE_BUILD_RVF_MODULE)
    add_subdirectory(rvf-module)
endif()

# Enable CTest at the top level so `ctest` from the build root aggregates the add_test()
# registrations in tests/ (a subdirectory-scoped enable_testing() is not seen by the root).
enable_testing()

# Add subdirectory for tests
add_subdirectory(tests)

# Add installation rules
install(TARGETS ${PROJECT_NAME}
        RUNTIME DESTINATION bin)
