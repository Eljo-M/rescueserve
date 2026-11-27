cmake_minimum_required(VERSION 3.20)
project(rescueserve VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(RESCUESERVE_BUILD_PYTHON "Build pybind11 Python bindings" ON)
option(RESCUESERVE_BUILD_TESTS "Build C++20 unit tests" ON)
option(RESCUESERVE_ENABLE_CUDA "Build CUDA kernels if nvcc is available" OFF)

# Core C++20 inference engine library
add_library(rescueserve_core STATIC
    src/quant.cpp
    src/block_manager.cpp
    src/kv_cache.cpp
    src/paged_attention.cpp
    src/scheduler.cpp
    src/model.cpp
    src/speculative.cpp
    src/engine.cpp
)

target_include_directories(rescueserve_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(rescueserve_core PRIVATE
        -O3
        -Wall
        -Wextra
        -Wpedantic
    )
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)
    check_cxx_compiler_flag("-mfma" COMPILER_SUPPORTS_FMA)
    if(COMPILER_SUPPORTS_AVX2 AND COMPILER_SUPPORTS_FMA)
        target_compile_options(rescueserve_core PRIVATE -mavx2 -mfma)
    endif()
endif()

# Optional CUDA backend
if(RESCUESERVE_ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    add_library(rescueserve_cuda STATIC
        csrc/cuda/paged_attention.cu
        csrc/cuda/kv_quant_kernels.cu
        csrc/cuda/fused_ops.cu
    )
    target_include_directories(rescueserve_cuda PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda
    )
    target_link_libraries(rescueserve_core PUBLIC rescueserve_cuda)
    target_compile_definitions(rescueserve_core PUBLIC RESCUESERVE_HAS_CUDA=1)
endif()

# pybind11 Python module
if(RESCUESERVE_BUILD_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_rescueserve_cpp src/bindings.cpp)
    target_link_libraries(_rescueserve_cpp PRIVATE rescueserve_core)
    set_target_properties(_rescueserve_cpp PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/rescueserve"
    )
endif()

# C++20 Unit & Integration Tests
if(RESCUESERVE_BUILD_TESTS)
    enable_testing()
    add_executable(test_engine tests/cpp/test_engine.cpp)
    target_link_libraries(test_engine PRIVATE rescueserve_core)
    add_test(NAME rescueserve_cpp_tests COMMAND test_engine)
endif()
