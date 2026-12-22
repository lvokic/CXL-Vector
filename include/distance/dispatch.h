#pragma once

#include "distance/exact/float32.h"
#include "distance/exact/uint8.h"
#include "cxl_vector_types.h"

#include <stdexcept>
#include <type_traits>

namespace cxl_vector {

template <typename dist_t>
inline dist_t exact_distance_dispatch(
    Metric metric, DataType vector_encoding, const void *query_vec,
    const void *data_vec, size_t dim,
    dist_t (*fallback_dist)(const void *, const void *, const void *),
    void *fallback_param) {
  if (vector_encoding == DataType::UInt8) {
    if (metric != Metric::L2) {
      throw std::runtime_error("UInt8 raw vectors currently support L2 only");
    }
    return static_cast<dist_t>(
        exact::l2_u8(static_cast<const uint8_t *>(query_vec),
                     static_cast<const uint8_t *>(data_vec), dim));
  }

  if constexpr (std::is_same_v<dist_t, float>) {
    const auto *q = static_cast<const float *>(query_vec);
    const auto *v = static_cast<const float *>(data_vec);
    if (metric == Metric::L2)
      return exact::l2(q, v, dim);
    if (metric == Metric::IP)
      return 1.0f - exact::inner_product(q, v, dim);
  }
  if (fallback_dist)
    return fallback_dist(query_vec, data_vec, fallback_param);
  throw std::invalid_argument("Unsupported vector encoding or metric");
}

// The caller owns query memory until the synchronous batch returns.
inline void exact_float_batch(Metric metric, const void *query,
                              const float *const *rows, size_t count,
                              size_t dim, float *out) {
  const auto *q = static_cast<const float *>(query);
  if (metric == Metric::L2) {
    exact::l2_batch(q, rows, count, dim, out);
    return;
  }
  exact::inner_product_batch(q, rows, count, dim, out);
  for (size_t i = 0; i < count; ++i)
    out[i] = 1.f - out[i];
}

} // namespace cxl_vector
