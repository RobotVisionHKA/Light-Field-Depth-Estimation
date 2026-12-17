########################################################################################################################
# Gradient verification test ###########################################################################################
#   Links only the OpenCV-free kernels library, so it builds/runs independently of
#   the (environment-fragile) OpenCV link path. Compares the CUDA gradient kernel
#   against a real CPU dump in tests/fixtures (skips if the dumps are absent).
########################################################################################################################

add_executable(${PROJECT_NAME}_gradient_tests
        test_gradient.cu
)

target_link_libraries(${PROJECT_NAME}_gradient_tests PRIVATE
        ${PROJECT_NAME}_kernels
        gtest
        gtest_main
)

target_include_directories(${PROJECT_NAME}_gradient_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/tests
)

target_compile_definitions(${PROJECT_NAME}_gradient_tests PRIVATE
        CDE_FIXTURE_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures"
)

target_compile_options(${PROJECT_NAME}_gradient_tests PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
set_target_properties(${PROJECT_NAME}_gradient_tests PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
)

add_test(NAME ${PROJECT_NAME}_gradient_tests COMMAND ${PROJECT_NAME}_gradient_tests)

########################################################################################################################
# Geometry (microlens grid) verification test ##########################################################################
#   Links the OpenCV-free geometry library + CUDA runtime (for the device round-trip).
#   Compares the ported host grid maps against a real CPU dump (skips if absent).
########################################################################################################################

# Calibration XML used to rebuild the grid for verification (must match the one the
# CPU dump was generated from). No default: pass -DCDE_CALIB_XML=/path/to/calibration.xml;
# while it is empty the verification tests skip.
set(CDE_CALIB_XML "" CACHE FILEPATH "Calibration XML for the grid verification test")

add_executable(${PROJECT_NAME}_grid_tests
        test_grid.cu
)

target_link_libraries(${PROJECT_NAME}_grid_tests PRIVATE
        ${PROJECT_NAME}_geometry
        CUDA::cudart
        gtest
        gtest_main
)

target_include_directories(${PROJECT_NAME}_grid_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/tests
)

target_compile_definitions(${PROJECT_NAME}_grid_tests PRIVATE
        CDE_FIXTURE_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures"
        CDE_CALIB_XML="${CDE_CALIB_XML}"
)

target_compile_options(${PROJECT_NAME}_grid_tests PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
set_target_properties(${PROJECT_NAME}_grid_tests PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
)

add_test(NAME ${PROJECT_NAME}_grid_tests COMMAND ${PROJECT_NAME}_grid_tests)

########################################################################################################################
# Epipolar web verification test #######################################################################################
########################################################################################################################

add_executable(${PROJECT_NAME}_epiweb_tests
        test_epiweb.cu
)

target_link_libraries(${PROJECT_NAME}_epiweb_tests PRIVATE
        ${PROJECT_NAME}_geometry
        CUDA::cudart
        gtest
        gtest_main
)

target_include_directories(${PROJECT_NAME}_epiweb_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/tests
)

target_compile_definitions(${PROJECT_NAME}_epiweb_tests PRIVATE
        CDE_FIXTURE_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures"
        CDE_CALIB_XML="${CDE_CALIB_XML}"
)

target_compile_options(${PROJECT_NAME}_epiweb_tests PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
set_target_properties(${PROJECT_NAME}_epiweb_tests PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
)

add_test(NAME ${PROJECT_NAME}_epiweb_tests COMMAND ${PROJECT_NAME}_epiweb_tests)

########################################################################################################################
# Depth-map reset verification test ####################################################################################
########################################################################################################################

add_executable(${PROJECT_NAME}_reset_tests
        test_reset.cu
)

target_link_libraries(${PROJECT_NAME}_reset_tests PRIVATE
        ${PROJECT_NAME}_kernels
        CUDA::cudart
        gtest
        gtest_main
)

target_include_directories(${PROJECT_NAME}_reset_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/tests
)

target_compile_options(${PROJECT_NAME}_reset_tests PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
set_target_properties(${PROJECT_NAME}_reset_tests PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
)

add_test(NAME ${PROJECT_NAME}_reset_tests COMMAND ${PROJECT_NAME}_reset_tests)

########################################################################################################################
# Stereo / raw-depth verification test #################################################################################
########################################################################################################################

add_executable(${PROJECT_NAME}_stereo_tests
        test_stereo.cu
)

target_link_libraries(${PROJECT_NAME}_stereo_tests PRIVATE
        ${PROJECT_NAME}_kernels
        ${PROJECT_NAME}_geometry
        CUDA::cudart
        gtest
        gtest_main
)

target_include_directories(${PROJECT_NAME}_stereo_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/tests
)

target_compile_definitions(${PROJECT_NAME}_stereo_tests PRIVATE
        CDE_FIXTURE_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures"
        CDE_CALIB_XML="${CDE_CALIB_XML}"
)

target_compile_options(${PROJECT_NAME}_stereo_tests PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
set_target_properties(${PROJECT_NAME}_stereo_tests PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
)

add_test(NAME ${PROJECT_NAME}_stereo_tests COMMAND ${PROJECT_NAME}_stereo_tests)

########################################################################################################################
# Raw-filtering verification test ######################################################################################
########################################################################################################################

add_executable(${PROJECT_NAME}_rawfilter_tests
        test_rawfilter.cu
)

target_link_libraries(${PROJECT_NAME}_rawfilter_tests PRIVATE
        ${PROJECT_NAME}_kernels
        ${PROJECT_NAME}_geometry
        CUDA::cudart
        gtest
        gtest_main
)

target_include_directories(${PROJECT_NAME}_rawfilter_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/tests
)

target_compile_definitions(${PROJECT_NAME}_rawfilter_tests PRIVATE
        CDE_FIXTURE_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures"
        CDE_CALIB_XML="${CDE_CALIB_XML}"
)

target_compile_options(${PROJECT_NAME}_rawfilter_tests PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
set_target_properties(${PROJECT_NAME}_rawfilter_tests PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
)

add_test(NAME ${PROJECT_NAME}_rawfilter_tests COMMAND ${PROJECT_NAME}_rawfilter_tests)

########################################################################################################################
# Central-perspective projection verification test ####################################################################
########################################################################################################################

add_executable(${PROJECT_NAME}_setcp_tests
        test_setcp.cu
)

target_link_libraries(${PROJECT_NAME}_setcp_tests PRIVATE
        ${PROJECT_NAME}_kernels
        ${PROJECT_NAME}_geometry
        CUDA::cudart
        gtest
        gtest_main
)

target_include_directories(${PROJECT_NAME}_setcp_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/tests
)

target_compile_definitions(${PROJECT_NAME}_setcp_tests PRIVATE
        CDE_FIXTURE_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures"
        CDE_CALIB_XML="${CDE_CALIB_XML}"
)

target_compile_options(${PROJECT_NAME}_setcp_tests PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
set_target_properties(${PROJECT_NAME}_setcp_tests PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
)

add_test(NAME ${PROJECT_NAME}_setcp_tests COMMAND ${PROJECT_NAME}_setcp_tests)

########################################################################################################################
# Central-perspective filtering verification test #####################################################################
########################################################################################################################

add_executable(${PROJECT_NAME}_cpfilter_tests
        test_cpfilter.cu
)

target_link_libraries(${PROJECT_NAME}_cpfilter_tests PRIVATE
        ${PROJECT_NAME}_kernels
        ${PROJECT_NAME}_geometry
        CUDA::cudart
        gtest
        gtest_main
)

target_include_directories(${PROJECT_NAME}_cpfilter_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/tests
)

target_compile_definitions(${PROJECT_NAME}_cpfilter_tests PRIVATE
        CDE_FIXTURE_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures"
        CDE_CALIB_XML="${CDE_CALIB_XML}"
)

target_compile_options(${PROJECT_NAME}_cpfilter_tests PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
set_target_properties(${PROJECT_NAME}_cpfilter_tests PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
)

add_test(NAME ${PROJECT_NAME}_cpfilter_tests COMMAND ${PROJECT_NAME}_cpfilter_tests)

########################################################################################################################
# Totally-focused synthesis (end-to-end) verification test ############################################################
########################################################################################################################

add_executable(${PROJECT_NAME}_tf_tests
        test_tf.cu
)

target_link_libraries(${PROJECT_NAME}_tf_tests PRIVATE
        ${PROJECT_NAME}_kernels
        ${PROJECT_NAME}_geometry
        CUDA::cudart
        gtest
        gtest_main
)

target_include_directories(${PROJECT_NAME}_tf_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/tests
)

target_compile_definitions(${PROJECT_NAME}_tf_tests PRIVATE
        CDE_FIXTURE_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures"
        CDE_CALIB_XML="${CDE_CALIB_XML}"
)

target_compile_options(${PROJECT_NAME}_tf_tests PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
set_target_properties(${PROJECT_NAME}_tf_tests PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
)

add_test(NAME ${PROJECT_NAME}_tf_tests COMMAND ${PROJECT_NAME}_tf_tests)

########################################################################################################################
# End-to-end pipeline test (through the host orchestrator) #############################################################
#   Links the full core library (orchestrator + OpenCV) rather than kernels in isolation.
########################################################################################################################

add_executable(${PROJECT_NAME}_pipeline_tests
        test_pipeline.cu
)

target_link_libraries(${PROJECT_NAME}_pipeline_tests PRIVATE
        ${PROJECT_NAME}_lib
        gtest
        gtest_main
)

target_include_directories(${PROJECT_NAME}_pipeline_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/tests
)

target_compile_definitions(${PROJECT_NAME}_pipeline_tests PRIVATE
        CDE_FIXTURE_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures"
        CDE_CALIB_XML="${CDE_CALIB_XML}"
)

target_compile_options(${PROJECT_NAME}_pipeline_tests PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
set_target_properties(${PROJECT_NAME}_pipeline_tests PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
)

add_test(NAME ${PROJECT_NAME}_pipeline_tests COMMAND ${PROJECT_NAME}_pipeline_tests)

########################################################################################################################
# Raw preprocessing (demosaic + flat-field) and the settings file ######################################################
#   Host-only (OpenCV, yaml-cpp); no GPU needed.
########################################################################################################################

add_executable(${PROJECT_NAME}_rawpreprocess_tests
        test_rawpreprocess.cpp
)

target_link_libraries(${PROJECT_NAME}_rawpreprocess_tests PRIVATE
        ${PROJECT_NAME}_lib
        gtest
        gtest_main
)

target_include_directories(${PROJECT_NAME}_rawpreprocess_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/src
)

add_test(NAME ${PROJECT_NAME}_rawpreprocess_tests COMMAND ${PROJECT_NAME}_rawpreprocess_tests)
