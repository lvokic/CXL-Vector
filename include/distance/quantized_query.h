#pragma once

#include "memory/aligned_vector.h"
#include "cxl_vector_types.h"

#include <algorithm>
#include <cmath>

namespace cxl_vector {

// One signed byte per coordinate. SIMD kernels read these bytes directly.
// The original query remains available to the exact reranker.
struct QuantizedQuery {
  float scale{1.f};
  float norm2{0.f};
  float sum{0.f};
  AlignedVector<int8_t> codes;

  explicit QuantizedQuery(size_t dim = 0) : codes(dim) {}

  void prepare(const float *query, size_t dim) {
    float max_abs = 1e-12f;
    float squared = 0.f, total = 0.f;
    for (size_t i = 0; i < dim; ++i) {
      const float x = query[i];
      max_abs = std::max(max_abs, std::fabs(x));
      squared += x * x;
      total += x;
    }
    norm2 = squared;
    sum = total;
    scale = max_abs / 127.f;
    const float inv_scale = 1.f / scale;
    codes.resize(dim);
    for (size_t i = 0; i < dim; ++i) {
      const long value = std::lrint(query[i] * inv_scale);
      codes[i] = static_cast<int8_t>(std::clamp(value, -127L, 127L));
    }
  }

  // SQ8 stores raw uint8 vectors. Centering the query lets VNNI multiply
  // unsigned codes by signed bytes. The stored L2 bias cancels the shift.
  void prepare(const uint8_t *query, size_t dim) {
    codes.resize(dim);
    float squared = 0.f;
    for (size_t i = 0; i < dim; ++i) {
      const float x = query[i];
      codes[i] = static_cast<int8_t>(query[i] - 128);
      squared += x * x;
    }
    norm2 = squared;
    scale = 1.f;
    sum = 0.f;
  }

  // Both SQ4 and SQ8 encode an FP32 row as min + step * code.
  float distance(Metric metric, const float *meta, int32_t dot) const {
    const float ip = meta[0] * sum + meta[1] * scale * static_cast<float>(dot);
    return metric == Metric::IP ? 1.f - ip : norm2 + meta[2] - 2.f * ip;
  }
};

} // namespace cxl_vector
