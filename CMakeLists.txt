cmake_minimum_required(VERSION 3.24)

option(VO_WITH_CUDA "Build the CUDA backend" ON)
option(VO_BUILD_TESTS "Build unit tests" ON)

if(VO_WITH_CUDA)
  project(cuda_vo LANGUAGES CXX CUDA)
else()
  project(cuda_vo LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

if(VO_WITH_CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  # RTX 4050 Laptop GPU = Ada Lovelace, compute capability 8.9 (SASS + PTX)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
  endif()
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>"                       # Nsight Compute source view
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--diag_suppress=20012>"  # Eigen host/device annotations
    "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>")
endif()

if(MSVC)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/utf-8;/wd4996>")
  add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>")
  add_compile_definitions(_USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()

# ---------------------------------------------------------------- dependencies
if(DEFINED ENV{VO_DEPS_DIR})
  file(TO_CMAKE_PATH "$ENV{VO_DEPS_DIR}" _vo_deps_default)
else()
  get_filename_component(_vo_deps_default "${CMAKE_SOURCE_DIR}/../deps" ABSOLUTE)
endif()
set(VO_DEPS_DIR "${_vo_deps_default}" CACHE PATH "Folder filled by scripts/setup_deps.ps1 (from .env)")
if(NOT DEFINED OpenCV_DIR AND EXISTS "${VO_DEPS_DIR}/opencv/build/x64/vc16/lib/OpenCVConfig.cmake")
  # Official Windows pack: vc16 binaries are ABI-compatible with VS 2022 (v143).
  set(OpenCV_DIR "${VO_DEPS_DIR}/opencv/build/x64/vc16/lib")
endif()
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs features2d calib3d highgui videoio)
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT TARGET Eigen3::Eigen)
  # Header-only fallback: plain Eigen source tree (no CMake package config installed).
  find_path(EIGEN3_INCLUDE_DIR Eigen/Core PATHS "${VO_DEPS_DIR}/eigen" REQUIRED NO_DEFAULT_PATH)
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  target_include_directories(Eigen3::Eigen INTERFACE "${EIGEN3_INCLUDE_DIR}")
  message(STATUS "Eigen3 (headers): ${EIGEN3_INCLUDE_DIR}")
endif()
find_package(OpenMP)

# Git SHA for reproducibility records (summary.json)
execute_process(COMMAND git rev-parse --short HEAD WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
                OUTPUT_VARIABLE VO_GIT_SHA OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT VO_GIT_SHA)
  set(VO_GIT_SHA "unknown")
endif()

# ---------------------------------------------------------------- library
add_library(vo STATIC
  src/core/core.cpp
  src/io/kitti.cpp
  src/io/euroc.cpp
  src/io/rectify.cpp
  src/io/dataset_factory.cpp
  src/cpu/orb_tables.cpp
  src/cpu/cpu_features.cpp
  src/cpu/backends_cpu.cpp
  src/geometry/geometry.cpp
  src/pipeline/pipeline.cpp)
target_include_directories(vo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(vo PUBLIC ${OpenCV_LIBS} Eigen3::Eigen)
if(OpenMP_CXX_FOUND)
  target_link_libraries(vo PUBLIC OpenMP::OpenMP_CXX)
endif()
if(VO_WITH_CUDA)
  target_sources(vo PRIVATE
    src/cuda/cuda_features.cu
    src/cuda/cuda_match.cu
    src/cuda/cuda_ransac.cu
    src/cuda/cuda_remap.cu
    src/cuda/cuda_info.cu)
  target_compile_definitions(vo PUBLIC VO_HAVE_CUDA)
  set_target_properties(vo PROPERTIES CUDA_RUNTIME_LIBRARY Static)
endif()

# ---------------------------------------------------------------- apps
function(vo_app name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE vo)
  target_compile_definitions(${name} PRIVATE VO_GIT_SHA="${VO_GIT_SHA}" VO_BUILD_TYPE="$<CONFIG>")
  if(VO_WITH_CUDA)
    set_target_properties(${name} PROPERTIES CUDA_RUNTIME_LIBRARY Static)
  endif()
  # Copy OpenCV DLLs next to the executable so it runs without PATH changes.
  if(WIN32)
    add_custom_command(TARGET ${name} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:${name}> $<TARGET_FILE_DIR:${name}>
      COMMAND_EXPAND_LISTS)
  endif()
endfunction()

vo_app(kitti_info apps/kitti_info.cpp)
vo_app(vo_run apps/vo_run.cpp)
vo_app(viz_features apps/viz_features.cpp)
vo_app(bench_stage apps/bench_stage.cpp)
vo_app(live_demo apps/live_demo.cpp)
if(WIN32)
  # Media Foundation camera enumeration (names of the laptop / Phone Link cameras)
  target_link_libraries(live_demo PRIVATE mfplat mf mfuuid ole32)
endif()
# OpenCV loads its camera/video plugins (Media Foundation, FFmpeg) at run time from the
# executable's folder, so copy them too.
if(WIN32 AND EXISTS "${OpenCV_DIR}/../bin")
  file(GLOB VO_OPENCV_VIDEO_PLUGINS "${OpenCV_DIR}/../bin/opencv_videoio_*_64.dll")
  if(VO_OPENCV_VIDEO_PLUGINS)
    add_custom_command(TARGET live_demo POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different ${VO_OPENCV_VIDEO_PLUGINS} $<TARGET_FILE_DIR:live_demo>)
  endif()
endif()

enable_testing()

if(VO_WITH_CUDA)
  add_executable(hello_cuda apps/hello_cuda.cu)
  add_test(NAME hello_cuda COMMAND hello_cuda)
  set_tests_properties(hello_cuda PROPERTIES LABELS "unit")
endif()

# ---------------------------------------------------------------- tests
if(VO_BUILD_TESTS)
  find_package(GTest CONFIG QUIET)
  if(NOT GTest_FOUND)
    include(FetchContent)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(googletest)
  endif()
  include(GoogleTest)

  set(VO_TEST_SOURCES
    tests/unit/test_kitti_loader.cpp
    tests/unit/test_euroc_loader.cpp
    tests/unit/test_rectify.cpp
    tests/unit/test_cpu_features.cpp
    tests/unit/test_geometry.cpp)
  if(VO_WITH_CUDA)
    list(APPEND VO_TEST_SOURCES tests/unit/test_cuda_vs_cpu.cpp)
  endif()
  vo_app(vo_unit_tests ${VO_TEST_SOURCES})
  target_link_libraries(vo_unit_tests PRIVATE GTest::gtest_main)
  gtest_discover_tests(vo_unit_tests PROPERTIES LABELS "unit" DISCOVERY_MODE PRE_TEST)

  # Regression: accuracy gates against tests/regression/golden_metrics.json.
  # Dataset roots come from .env (VO_SYNTH_ROOT / VO_KITTI_ROOT) at configure time, or the
  # environment at test time. A case whose data is missing is skipped, not failed.
  foreach(case synthetic_seq90 kitti_seq04)
    add_test(NAME regression_${case}
      COMMAND ${CMAKE_COMMAND} -DCASE=${case} -DVO_RUN=$<TARGET_FILE:vo_run>
              -DPYTHON=${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe
              -DSRC=${CMAKE_SOURCE_DIR} -DBIN=${CMAKE_BINARY_DIR}
              "-DSYNTH_ROOT=$ENV{VO_SYNTH_ROOT}" "-DKITTI_ROOT=$ENV{VO_KITTI_ROOT}"
              -P ${CMAKE_SOURCE_DIR}/tests/regression/run_regression.cmake)
    set_tests_properties(regression_${case} PROPERTIES LABELS "regression" SKIP_REGULAR_EXPRESSION "SKIP:")
  endforeach()
endif()
