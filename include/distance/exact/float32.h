#pragma once

#include "distance/simd/float_ops.h"

namespace cxl_vector::exact {

namespace detail {

template <bool L2, simd::FloatKernel Kernel>
inline void exact_batch(const float *query, const float *const *rows,
                        size_t count, size_t dim, float *out) {
  size_t i = 0;
  for (; i + 3 < count; i += 4)
    simd::float_rows<L2, 4>(Kernel, query, rows + i, dim, out + i);
  for (; i < count; ++i)
    simd::float_rows<L2, 1>(Kernel, query, rows + i, dim, out + i);
}

template <bool L2> inline auto select_exact_batch() {
  using Kernel = simd::FloatKernel;
  switch (simd::float_kernel()) {
  case Kernel::AVX512:
    return exact_batch<L2, Kernel::AVX512>;
  case Kernel::AVX2FMA:
    return exact_batch<L2, Kernel::AVX2FMA>;
  case Kernel::SSE2:
    return exact_batch<L2, Kernel::SSE2>;
  default:
    return exact_batch<L2, Kernel::Scalar>;
  }
}

} // namespace detail

inline float l2(const float *query, const float *row, size_t dim) {
  float result;
  simd::float_rows<true, 1>(simd::float_kernel(), query, &row, dim, &result);
  return result;
}

inline float inner_product(const float *query, const float *row, size_t dim) {
  float result;
  simd::float_rows<false, 1>(simd::float_kernel(), query, &row, dim, &result);
  return result;
}

inline void l2_batch(const float *query_vec, const float *const *data_vecs,
                     size_t count, size_t dim, float *out_dist) {
  static const auto score = detail::select_exact_batch<true>();
  score(query_vec, data_vecs, count, dim, out_dist);
}

inline void inner_product_batch(const float *query_vec,
                                const float *const *data_vecs, size_t count,
                                size_t dim, float *out_dot) {
  static const auto score = detail::select_exact_batch<false>();
  score(query_vec, data_vecs, count, dim, out_dot);
}

} // namespace cxl_vector::exact
