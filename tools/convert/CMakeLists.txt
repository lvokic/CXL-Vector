# The converter depends on the query library in one direction only.
add_library(cxl_vector_converter STATIC hnsw.cpp nsg.cpp)
cxl_export_name(cxl_vector_converter converter)
target_include_directories(cxl_vector_converter
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>)
target_link_libraries(cxl_vector_converter PUBLIC cxl_vector::cxl_vector)

if(CXL_VECTOR_BUILD_CONVERTERS)
    add_executable(cxl_vector_convert main.cpp)
    target_link_libraries(cxl_vector_convert PRIVATE cxl_vector::converter)
    add_executable(hnsw_native_float_to_uint8_repacker ../repack.cpp)
    target_link_libraries(hnsw_native_float_to_uint8_repacker PRIVATE cxl_vector::core)
    set_target_properties(cxl_vector_convert hnsw_native_float_to_uint8_repacker
        PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
    install(TARGETS cxl_vector_converter EXPORT CxlVectorTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(FILES cxl_vector_converter.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(TARGETS cxl_vector_convert hnsw_native_float_to_uint8_repacker
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
