#pragma once

#include <cstddef>
#include <cstdint>

namespace cxl_vector {

namespace alignment {
constexpr size_t CACHE_LINE_SIZE = 64;                // Cache Line / CXL Flit
constexpr size_t HUGE_PAGE_SIZE = 2ULL * 1024 * 1024;
} // namespace alignment

} // namespace cxl_vector
