#pragma once

#include "distance/simd/dispatch.h"
#include <cstddef>

namespace cxl_vector::simd {

template <bool L2>
inline float float_tail(const float *q, const float *x, size_t begin,
                        size_t dim, float sum = 0) {
  for (size_t i = begin; i < dim; ++i) {
    const float value = x[i];
    if constexpr (L2) {
      const float diff = q[i] - value;
      sum += diff * diff;
    } else {
      sum += q[i] * value;
    }
  }
  return sum;
}

inline float reduce4(__m128 v) {
  const __m128 pairs = _mm_add_ps(v, _mm_movehl_ps(v, v));
  return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 1)));
}

template <bool L2, size_t Rows>
inline void float_sse2(const float *q, const float *const *rows, size_t dim,
                       float *out) {
  __m128 sum[Rows]{};
  size_t i = 0;
  for (; i + 4 <= dim; i += 4) {
    const auto query = _mm_loadu_ps(q + i);
    for (size_t r = 0; r < Rows; ++r) {
      const auto x = _mm_loadu_ps(rows[r] + i);
      if constexpr (L2) {
        const auto d = _mm_sub_ps(query, x);
        sum[r] = _mm_add_ps(sum[r], _mm_mul_ps(d, d));
      } else {
        sum[r] = _mm_add_ps(sum[r], _mm_mul_ps(query, x));
      }
    }
  }
  for (size_t r = 0; r < Rows; ++r)
    out[r] = float_tail<L2>(q, rows[r], i, dim, reduce4(sum[r]));
}

template <bool L2, size_t Rows>
CXL_VECTOR_AVX2_FMA inline void
float_avx2(const float *q, const float *const *rows, size_t dim, float *out) {
  __m256 sum[Rows]{};
  size_t i = 0;
  for (; i + 8 <= dim; i += 8) {
    const auto query = _mm256_loadu_ps(q + i);
    for (size_t r = 0; r < Rows; ++r) {
      const auto x = _mm256_loadu_ps(rows[r] + i);
      if constexpr (L2) {
        const auto d = _mm256_sub_ps(query, x);
        sum[r] = _mm256_fmadd_ps(d, d, sum[r]);
      } else {
        sum[r] = _mm256_fmadd_ps(query, x, sum[r]);
      }
    }
  }
  for (size_t r = 0; r < Rows; ++r) {
    const auto halves = _mm_add_ps(_mm256_castps256_ps128(sum[r]),
                                   _mm256_extractf128_ps(sum[r], 1));
    out[r] = float_tail<L2>(q, rows[r], i, dim, reduce4(halves));
  }
}

template <bool L2>
CXL_VECTOR_AVX512 inline __m512 accumulate(__m512 sum, __m512 q, __m512 x) {
  if constexpr (L2) {
    const auto d = _mm512_sub_ps(q, x);
    return _mm512_fmadd_ps(d, d, sum);
  }
  return _mm512_fmadd_ps(q, x, sum);
}

// Share each query load across rows. Four accumulators per row preserve
// the reduction order for single candidates and groups of four. Unroll
// the fixed bounds so GCC keeps the accumulators in registers.
template <bool L2, size_t Rows>
CXL_VECTOR_AVX512 inline void
float_avx512(const float *q, const float *const *rows, size_t dim, float *out) {
  __m512 acc[4][Rows]{};
  size_t i = 0;
  for (; i + 64 <= dim; i += 64) {
#pragma GCC unroll 4
    for (size_t lane = 0; lane < 4; ++lane) {
      const size_t offset = i + 16 * lane;
      const auto query = _mm512_loadu_ps(q + offset);
#pragma GCC unroll 4
      for (size_t r = 0; r < Rows; ++r)
        acc[lane][r] = accumulate<L2>(acc[lane][r], query,
                                      _mm512_loadu_ps(rows[r] + offset));
    }
  }
  __m512 sum[Rows];
#pragma GCC unroll 4
  for (size_t r = 0; r < Rows; ++r)
    sum[r] = _mm512_add_ps(_mm512_add_ps(acc[0][r], acc[1][r]),
                           _mm512_add_ps(acc[2][r], acc[3][r]));
  for (; i + 16 <= dim; i += 16) {
    const auto query = _mm512_loadu_ps(q + i);
#pragma GCC unroll 4
    for (size_t r = 0; r < Rows; ++r)
      sum[r] = accumulate<L2>(sum[r], query, _mm512_loadu_ps(rows[r] + i));
  }
  if (i < dim) {
    const auto mask = static_cast<__mmask16>((1u << (dim - i)) - 1);
    const auto query = _mm512_maskz_loadu_ps(mask, q + i);
#pragma GCC unroll 4
    for (size_t r = 0; r < Rows; ++r)
      sum[r] = accumulate<L2>(sum[r], query,
                              _mm512_maskz_loadu_ps(mask, rows[r] + i));
  }
#pragma GCC unroll 4
  for (size_t r = 0; r < Rows; ++r)
    out[r] = _mm512_reduce_add_ps(sum[r]);
}

template <bool L2, size_t Rows>
inline void float_rows(FloatKernel kernel, const float *q,
                       const float *const *rows, size_t dim, float *out) {
  switch (kernel) {
  case FloatKernel::AVX512:
    return float_avx512<L2, Rows>(q, rows, dim, out);
  case FloatKernel::AVX2FMA:
    return float_avx2<L2, Rows>(q, rows, dim, out);
  case FloatKernel::SSE2:
    return float_sse2<L2, Rows>(q, rows, dim, out);
  case FloatKernel::Scalar:
    for (size_t r = 0; r < Rows; ++r)
      out[r] = float_tail<L2>(q, rows[r], 0, dim);
  }
}

} // namespace cxl_vector::simd
