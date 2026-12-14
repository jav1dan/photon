cmake_minimum_required(VERSION 3.19)
project(photon LANGUAGES CXX)
find_package(CUDAToolkit 12.4 REQUIRED)
add_compile_options(-Wall -Wextra -Wpedantic)

add_library(photon_compiler OBJECT src/compiler.cpp)
set_target_properties(photon_compiler PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(photon_compiler PRIVATE cxx_std_17)
target_include_directories(photon_compiler PRIVATE include)
target_link_libraries(photon_compiler PRIVATE CUDA::nvrtc)

add_library(photon SHARED src/runtime.cpp src/driver.cpp src/context.cpp src/launch.cpp)
target_link_options(photon PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/exports.map")
set_property(TARGET photon APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/exports.map")
target_compile_features(photon PUBLIC cxx_std_17)
target_include_directories(photon PUBLIC include)
target_link_libraries(photon PRIVATE photon_compiler CUDA::nvrtc ${CMAKE_DL_LIBS})
enable_testing()
add_executable(native_test tests/native.cpp)
target_link_libraries(native_test PRIVATE photon photon_compiler CUDA::nvrtc)
add_test(NAME native COMMAND native_test)

add_executable(native_gpu_test tests/gpu.cpp)
target_link_libraries(native_gpu_test PRIVATE photon)
add_test(NAME native_gpu COMMAND native_gpu_test ${CMAKE_CURRENT_SOURCE_DIR}/../tests/Fixtures/norm.cu)
set_tests_properties(native_gpu PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu)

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

option(PHOTON_BENCHMARKS "Build the standalone CPU and hand-written CUDA baselines" OFF)
if(PHOTON_BENCHMARKS)
    find_package(OpenMP REQUIRED)
    add_executable(photon_reference ../benchmarks/reference.cpp)
    target_link_libraries(photon_reference PRIVATE photon OpenMP::OpenMP_CXX)
    target_compile_options(photon_reference PRIVATE -O3 -ffp-contract=off)
    foreach(workload add multiply norm polynomial trig iterate)
        add_test(NAME reference_ptx_${workload} COMMAND photon_reference ptx ${workload} 1 1)
    endforeach()
    foreach(mode cpp parallel)
        add_test(NAME reference_${mode} COMMAND photon_reference ${mode} norm 1001 3)
        set_tests_properties(reference_${mode} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
    endforeach()
endif()
