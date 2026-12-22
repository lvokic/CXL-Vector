set(hnswlib_dir "${PROJECT_SOURCE_DIR}/third_party/hnswlib")
if(NOT EXISTS "${hnswlib_dir}/hnswlib/hnswlib.h")
    message(FATAL_ERROR "The optional builder requires git submodule update --init third_party/hnswlib")
endif()

add_library(cxl_vector_updates STATIC hnsw/build.cpp)
target_link_libraries(cxl_vector_updates PUBLIC cxl_vector::cxl_vector)
target_compile_definitions(cxl_vector_updates PUBLIC CXL_VECTOR_BUILD_UPDATES=1)
target_include_directories(cxl_vector_updates
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${PROJECT_SOURCE_DIR}/tools/convert ${hnswlib_dir})

if(CXL_VECTOR_BUILD_TESTS)
    add_executable(test_batch_ann_hnsw_adapter test_hnsw.cpp)
    target_include_directories(test_batch_ann_hnsw_adapter PRIVATE
        ${PROJECT_SOURCE_DIR}/tools/convert ${hnswlib_dir})
    target_link_libraries(test_batch_ann_hnsw_adapter PRIVATE cxl_vector_updates)
    add_test(NAME test_batch_ann_hnsw_adapter COMMAND test_batch_ann_hnsw_adapter)
endif()
