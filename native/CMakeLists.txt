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
function(add_ptx_test kernel instruction)
    add_test(NAME php_to_ptx_${kernel} COMMAND ${CMAKE_COMMAND}
        -DPHP=${PHP_EXECUTABLE}
        -DEMIT=${CMAKE_CURRENT_SOURCE_DIR}/../tests/emit.php
        -DNATIVE_TEST=$<TARGET_FILE:native_test>
        -DKERNEL=${kernel}
        -DINSTRUCTION=${instruction}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx.cmake)
endfunction()

add_ptx_test(add add.rn.f64)
add_ptx_test(norm sqrt.rn.f64)
add_ptx_test(divide atom)
add_ptx_test(guarded div.rn.f64)
add_ptx_test(iterate .f64)
add_ptx_test(math .f64)
add_ptx_test(series .f64)
add_ptx_test(zero .f64)
