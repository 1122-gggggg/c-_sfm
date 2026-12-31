cmake_minimum_required(VERSION 3.20)

project(CuBA VERSION 0.1.0 LANGUAGES CXX)

option(CUBA_ENABLE_CUDA "Enable CUDA backend" ON)
option(CUBA_USE_DOUBLE "Use FP64 instead of FP32 for GPU/configurable scalar type" OFF)
option(CUBA_ENABLE_CERES "Enable optional Ceres Solver benchmark comparison" OFF)
option(CUBA_BUILD_TESTS "Build unit and integration tests" ON)
option(CUBA_BUILD_BENCHMARKS "Build benchmark executables" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Debug, Release, RelWithDebInfo)" FORCE)
endif()

if(CUBA_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "CUDA architectures" FORCE)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    find_package(CUDAToolkit REQUIRED)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(Dependencies)

if(CUBA_BUILD_TESTS)
    enable_testing()
endif()

add_library(cuba_core STATIC
    src/core/config.cpp
    src/geometry/gauge.cpp
    src/io/bal_loader.cpp
    src/io/synthetic_generator.cpp
    src/sparse/sparse_graph.cpp
)
target_include_directories(cuba_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(cuba_core PUBLIC Eigen3::Eigen)
target_compile_definitions(cuba_core PUBLIC
    $<$<BOOL:${CUBA_USE_DOUBLE}>:CUBA_USE_DOUBLE>
    $<$<BOOL:${CUBA_ENABLE_CUDA}>:CUBA_ENABLE_CUDA>
    $<$<BOOL:${CUBA_ENABLE_CERES}>:CUBA_ENABLE_CERES>
    $<$<PLATFORM_ID:Windows>:NOMINMAX;_USE_MATH_DEFINES>
)
if(MSVC)
    target_compile_options(cuba_core PUBLIC $<$<COMPILE_LANGUAGE:CXX>:/W4;/utf-8>)
else()
    target_compile_options(cuba_core PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)
endif()

if(CUBA_ENABLE_CUDA)
    target_link_libraries(cuba_core PUBLIC CUDA::cudart)
    if(TARGET CUDA::nvtx3)
        target_link_libraries(cuba_core PUBLIC CUDA::nvtx3)
        target_compile_definitions(cuba_core PUBLIC CUBA_HAS_NVTX=1)
    endif()
endif()

set(CUBA_SOLVER_SOURCES
    src/cpu/linearization.cpp
    src/cpu/bundle_adjustment.cpp
    src/cpu/schur.cpp
    src/cpu/pcg.cpp
    src/solver/ba_solver.cpp
)

if(CUBA_ENABLE_CUDA)
    list(APPEND CUBA_SOLVER_SOURCES
        src/cuda/memory_pool.cu
        src/cuda/residual.cu
        src/cuda/jacobian.cu
        src/cuda/hessian_atomic.cu
        src/cuda/hessian_segmented.cu
        src/cuda/fused_linearization.cu
        src/cuda/small_matrix.cu
        src/cuda/spmv.cu
        src/cuda/reduction.cu
        src/cuda/update.cu
        src/cuda/pcg.cu
    )
endif()

add_library(cuba_solver STATIC ${CUBA_SOLVER_SOURCES})
target_link_libraries(cuba_solver PUBLIC cuba_core)
if(CUBA_ENABLE_CUDA AND MSVC)
    target_compile_options(cuba_solver PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8;--expt-relaxed-constexpr>)
elseif(CUBA_ENABLE_CUDA)
    target_compile_options(cuba_solver PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
endif()

add_executable(cuba apps/cuba_cli.cpp)
target_link_libraries(cuba PRIVATE cuba_solver)

if(CUBA_BUILD_BENCHMARKS)
    add_executable(cuba_benchmark benchmarks/benchmark_ba.cpp)
    target_link_libraries(cuba_benchmark PRIVATE cuba_solver)
endif()

if(CUBA_BUILD_TESTS)
    include(GoogleTest)
    set(CUBA_TESTS
        test_smoke
        test_se3
        test_jacobian
        test_cpu_reference
        test_sparse_schur
    )
    if(CUBA_ENABLE_CUDA)
        list(APPEND CUBA_TESTS test_cuda_naive test_cuda_optimized)
    endif()
    foreach(test_name IN ITEMS ${CUBA_TESTS})
        add_executable(cuba_${test_name} tests/${test_name}.cpp)
        target_link_libraries(cuba_${test_name} PRIVATE cuba_solver GTest::gtest_main)
        gtest_discover_tests(cuba_${test_name})
    endforeach()
endif()
