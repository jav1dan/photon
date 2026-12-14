cmake_minimum_required(VERSION 3.19)
project(photon LANGUAGES CXX)
find_package(CUDAToolkit REQUIRED)
add_library(photon SHARED src/runtime.cpp src/compiler.cpp)
target_compile_features(photon PUBLIC cxx_std_17)
target_include_directories(photon PUBLIC include)
target_link_libraries(photon PRIVATE CUDA::cuda_driver CUDA::nvrtc)
target_compile_options(photon PRIVATE -Wall -Wextra -Wpedantic)
enable_testing()
add_executable(native_test tests/native.cpp)
target_link_libraries(native_test PRIVATE photon)
add_test(NAME native COMMAND native_test)

find_program(PHP_EXECUTABLE php REQUIRED)
add_test(NAME php_to_ptx COMMAND ${CMAKE_COMMAND}
    -DPHP=${PHP_EXECUTABLE}
    -DEMIT=${CMAKE_CURRENT_SOURCE_DIR}/../tests/emit.php
    -DNATIVE_TEST=$<TARGET_FILE:native_test>
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx.cmake)
