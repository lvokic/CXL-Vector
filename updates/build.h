#pragma once

#include "cxl_vector.h"

namespace cxl_vector {
class Builder {
public:
  // Build a CXL-HNSW index from raw vectors.
  static Index build_hnsw(const float *data, std::size_t n, std::size_t dim,
                          Metric metric = Metric::L2, std::size_t M = 16,
                          std::size_t ef_construction = 200);
};
} // namespace cxl_vector
