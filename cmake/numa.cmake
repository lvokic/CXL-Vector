if(NOT TARGET NUMA::NUMA)
    find_library(CXL_VECTOR_NUMA_LIBRARY numa)
    find_path(CXL_VECTOR_NUMA_INCLUDE_DIR numa.h)
    if(NOT CXL_VECTOR_NUMA_LIBRARY OR NOT CXL_VECTOR_NUMA_INCLUDE_DIR)
        message(FATAL_ERROR "CXL-Vector requires libnuma and its development headers")
    endif()
    add_library(NUMA::NUMA UNKNOWN IMPORTED)
    set_target_properties(NUMA::NUMA PROPERTIES
        IMPORTED_LOCATION "${CXL_VECTOR_NUMA_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${CXL_VECTOR_NUMA_INCLUDE_DIR}")
endif()
