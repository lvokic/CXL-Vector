#pragma once

#include <cstddef>

namespace cxl_vector::nsg {

struct LayoutInfo {
  std::size_t dimension{0};
  std::size_t node_count{0};
  bool vectors_u8{false};
  std::size_t vector_bytes{0};
};

// Reads only the persisted CXL-NSG layout header. This is intended for
// search-only runs that load an existing layout and should not touch base data.
LayoutInfo read_layout_info(const char *filename);

} // namespace cxl_vector::nsg
