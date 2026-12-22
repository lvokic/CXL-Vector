cmake_minimum_required(VERSION 3.16)
project(cxl_vector VERSION 0.1.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(CXL_VECTOR_BUILD_CONVERTERS "Build and install the index conversion tools" ON)
option(CXL_VECTOR_BUILD_BENCHMARKS "Build the xbin and raw-vector benchmarks" OFF)
option(CXL_VECTOR_BUILD_UPDATES "Build the optional HNSW builder and update code" OFF)
option(CXL_VECTOR_BUILD_TESTS "Build the test suite" OFF)
set(CXL_VECTOR_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/cxl_vector"
    CACHE STRING "CMake package config install directory")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)
include(cmake/numa.cmake)

# Instrument local Debug builds. Static archives also need the runtime at final link.
add_compile_options("$<$<CONFIG:Debug>:-fno-omit-frame-pointer;-fsanitize=address>")

add_library(cxl_vector_core STATIC src/utils/file_io.cpp third_party/roaring/roaring.c)
add_library(cxl_vector_scheduler STATIC src/scheduler.cpp)
add_library(cxl_vector STATIC src/index.cpp)
foreach(backend IN ITEMS hnsw nsg)
    add_library(cxl_vector_${backend} STATIC
        src/${backend}/storage.cpp
        src/${backend}/search.cpp
        src/${backend}/persistence.cpp)
    target_link_libraries(cxl_vector_${backend} PUBLIC cxl_vector_core cxl_vector_scheduler)
endforeach()

function(cxl_export_name target component)
    add_library(cxl_vector::${component} ALIAS ${target})
    set_target_properties(${target} PROPERTIES EXPORT_NAME ${component})
endfunction()
cxl_export_name(cxl_vector cxl_vector)
cxl_export_name(cxl_vector_core core)
cxl_export_name(cxl_vector_scheduler scheduler)
cxl_export_name(cxl_vector_hnsw hnsw)
cxl_export_name(cxl_vector_nsg nsg)

# Both backends use the inline distance kernels and NUMA detection.
target_include_directories(cxl_vector_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/roaring>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/roaring>)
target_compile_features(cxl_vector_core PUBLIC cxx_std_20)
target_compile_definitions(cxl_vector_core PUBLIC CXL_VECTOR_HAVE_NUMA=1)
target_link_libraries(cxl_vector_core PUBLIC Threads::Threads OpenMP::OpenMP_CXX NUMA::NUMA)

target_include_directories(cxl_vector_scheduler PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(cxl_vector_scheduler PUBLIC cxx_std_20)
target_link_libraries(cxl_vector_scheduler PUBLIC Threads::Threads)

# Single-config consumers may omit CMAKE_BUILD_TYPE when importing a Debug build.
string(TOUPPER "${CMAKE_BUILD_TYPE}" cxl_vector_build_type)
foreach(target cxl_vector_core cxl_vector_scheduler)
    if(CMAKE_CONFIGURATION_TYPES)
        target_link_options(${target} INTERFACE "$<$<CONFIG:Debug>:-fsanitize=address>")
    elseif(cxl_vector_build_type STREQUAL "DEBUG")
        target_link_options(${target} INTERFACE -fsanitize=address)
    endif()
endforeach()

target_link_libraries(cxl_vector PUBLIC cxl_vector_hnsw cxl_vector_nsg)

function(cxl_vector_executable name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE cxl_vector::cxl_vector)
endfunction()

if(CXL_VECTOR_BUILD_TESTS)
    enable_testing()
endif()
if(CXL_VECTOR_BUILD_CONVERTERS OR CXL_VECTOR_BUILD_TESTS)
    add_subdirectory(tools/convert)
endif()
if(CXL_VECTOR_BUILD_UPDATES)
    add_subdirectory(updates)
endif()

if(CXL_VECTOR_BUILD_BENCHMARKS)
    cxl_vector_executable(cxl_vector_benchmark benchmarks/benchmark.cpp)
    cxl_vector_executable(cxl_vector_binary_benchmark benchmarks/binary_benchmark.cpp)
    if(CXL_VECTOR_BUILD_UPDATES)
        target_link_libraries(cxl_vector_binary_benchmark PRIVATE cxl_vector_updates)
    endif()
    install(TARGETS cxl_vector_benchmark cxl_vector_binary_benchmark
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(CXL_VECTOR_BUILD_TESTS)
    function(cxl_vector_test name source)
        cxl_vector_executable(${name} ${source})
        add_test(NAME ${name} COMMAND ${name})
    endfunction()

    cxl_vector_test(cxl_distance_kernel_generalization_test tests/test_distance_kernels.cpp)
    cxl_vector_test(test_simd tests/test_simd.cpp)
    cxl_vector_test(test_storage_and_kernels tests/test_storage.cpp)
    cxl_vector_test(test_scheduler_query_scope tests/test_scheduler.cpp)
    cxl_vector_test(test_batch_ann_nsg_adapter tests/test_nsg.cpp)
    cxl_vector_test(test_numa_utils_test tests/test_numa.cpp)
    cxl_vector_executable(test_cxl_vector_facade tests/test_index.cpp)
    target_link_libraries(test_batch_ann_nsg_adapter PRIVATE cxl_vector_converter)
    target_link_libraries(test_cxl_vector_facade PRIVATE cxl_vector_converter)
    foreach(backend IN ITEMS hnsw nsg u8 ip)
        add_test(NAME test_cxl_vector_facade_${backend} COMMAND test_cxl_vector_facade ${backend})
    endforeach()

    # Exercise the same public entry points on hosts without CXL or mbind.
    foreach(backend IN ITEMS hnsw nsg)
        add_test(NAME test_cxl_vector_facade_${backend}_dram
            COMMAND ${CMAKE_COMMAND} -E env --unset=CXL_VECTOR_CPU_NODE
                --unset=CXL_VECTOR_CXL_NODE CXL_VECTOR_MEMORY=dram
                $<TARGET_FILE:test_cxl_vector_facade> ${backend})
        set_tests_properties(test_cxl_vector_facade_${backend}_dram
            PROPERTIES TIMEOUT 90 LABELS dram)
    endforeach()

    set_tests_properties(test_batch_ann_nsg_adapter
        test_cxl_vector_facade_hnsw test_cxl_vector_facade_nsg
        test_cxl_vector_facade_u8 test_cxl_vector_facade_ip PROPERTIES LABELS cxl)
    set_tests_properties(test_scheduler_query_scope test_cxl_vector_facade_hnsw
        test_cxl_vector_facade_nsg PROPERTIES TIMEOUT 90)

    if(CXL_VECTOR_BUILD_CONVERTERS)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        set(converter_test_args
            $<TARGET_FILE:cxl_vector_convert>
            $<TARGET_FILE:hnsw_native_float_to_uint8_repacker>)
        if(CXL_VECTOR_BUILD_BENCHMARKS)
            list(APPEND converter_test_args $<TARGET_FILE:cxl_vector_benchmark>)
        endif()
        add_test(NAME test_converter
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_converter.py"
                    ${converter_test_args})
        set_tests_properties(test_converter PROPERTIES LABELS cxl ENVIRONMENT "OMP_NUM_THREADS=2")
    endif()
endif()

install(TARGETS cxl_vector cxl_vector_core cxl_vector_scheduler cxl_vector_hnsw cxl_vector_nsg
    EXPORT CxlVectorTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp" PATTERN "src" EXCLUDE)
install(FILES third_party/roaring/roaring.h third_party/roaring/roaring.hh
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/roaring)
install(EXPORT CxlVectorTargets NAMESPACE cxl_vector::
    FILE cxl_vector-targets.cmake DESTINATION ${CXL_VECTOR_INSTALL_CMAKEDIR})
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/cxl_vector-config-version.cmake"
    COMPATIBILITY SameMajorVersion)
install(FILES cmake/cxl_vector-config.cmake cmake/numa.cmake
    "${CMAKE_CURRENT_BINARY_DIR}/cxl_vector-config-version.cmake"
    DESTINATION ${CXL_VECTOR_INSTALL_CMAKEDIR})
