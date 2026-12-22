#pragma once

#include "cxl_vector.h"

namespace cxl_vector {

// Offline import of native graphs. Save the returned index for deployment.
class Converter {
public:
  // Native hnswlib stores row sizes but omits the logical dtype and metric.
  static Index from_hnswlib(const std::string &path, std::size_t dim,
                            Metric metric = Metric::L2,
                            DataType dtype = DataType::Float32);

  // Convert an NSG graph file (+ its base vectors) into an in-memory
  // CXL-NSG index. Persist with save().
  template <VectorElement T>
  static Index from_nsg(const std::string &nsg_path, const T *base,
                        std::size_t n, std::size_t dim,
                        Metric metric = Metric::L2);
};
} // namespace cxl_vector
