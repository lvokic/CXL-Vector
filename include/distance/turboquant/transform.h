#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#define CXL_TQ_AVX512 1
#else
#define CXL_TQ_AVX512 0
#endif

#if CXL_TQ_AVX512 && defined(__AVX512BW__) && defined(__AVX512VBMI__) &&       \
    defined(__AVX512VNNI__)
#define CXL_TQ_INT_DIST 1
#else
#define CXL_TQ_INT_DIST 0
#endif

namespace cxl_vector::turboquant {
// =========================================================================
// Power-of-two helpers
// =========================================================================

inline int prev_power_of_2(int n) {
  if (n <= 1)
    return 1;

#if defined(__GNUC__) || defined(__clang__)
  unsigned int x = static_cast<unsigned int>(n);
  return static_cast<int>(1u << (31 - __builtin_clz(x)));
#else
  int p = 1;
  while (p <= n / 2)
    p <<= 1;
  return p;
#endif
}

// =========================================================================
// RHT: Random signs + Walsh-Hadamard Transform
// =========================================================================

inline int rht_sign(uint32_t seed, int idx) {
  uint32_t h = seed + 0x9e3779b9u * (static_cast<uint32_t>(idx) + 1u);
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  h ^= h >> 16;
  return (h & 1u) ? 1 : -1;
}

inline void apply_signs_simd(float *data, const float *signs, int n) {
#if CXL_TQ_AVX512
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    __m512 x = _mm512_loadu_ps(data + i);
    __m512 s = _mm512_loadu_ps(signs + i);
    _mm512_storeu_ps(data + i, _mm512_mul_ps(x, s));
  }
  for (; i < n; ++i)
    data[i] *= signs[i];
#else
  for (int i = 0; i < n; ++i)
    data[i] *= signs[i];
#endif
}

inline void scale_inplace_simd(float *data, int n, float scale) {
#if CXL_TQ_AVX512
  const __m512 sc = _mm512_set1_ps(scale);

  int i = 0;
  for (; i + 16 <= n; i += 16) {
    __m512 x = _mm512_loadu_ps(data + i);
    _mm512_storeu_ps(data + i, _mm512_mul_ps(x, sc));
  }
  for (; i < n; ++i)
    data[i] *= scale;
#else
  for (int i = 0; i < n; ++i)
    data[i] *= scale;
#endif
}

inline void walsh_hadamard_simd(float *data, int n) {
  for (int len = 1; len < n; len <<= 1) {
    for (int i = 0; i < n; i += len << 1) {
#if CXL_TQ_AVX512
      if (len >= 16) {
        int j = 0;
        for (; j + 16 <= len; j += 16) {
          float *a = data + i + j;
          float *b = data + i + j + len;

          __m512 u = _mm512_loadu_ps(a);
          __m512 v = _mm512_loadu_ps(b);

          _mm512_storeu_ps(a, _mm512_add_ps(u, v));
          _mm512_storeu_ps(b, _mm512_sub_ps(u, v));
        }

        for (; j < len; ++j) {
          float u = data[i + j];
          float v = data[i + j + len];
          data[i + j] = u + v;
          data[i + j + len] = u - v;
        }
      } else
#endif
      {
        for (int j = 0; j < len; ++j) {
          float u = data[i + j];
          float v = data[i + j + len];
          data[i + j] = u + v;
          data[i + j + len] = u - v;
        }
      }
    }
  }
}

inline void rht_transform(float *data, int dim, const float *signs) {
  const int n = prev_power_of_2(dim);
  apply_signs_simd(data, signs, n);
  walsh_hadamard_simd(data, n);
  const float scale = 1.0f / std::sqrt(static_cast<float>(n));
  scale_inplace_simd(data, n, scale);
}

/// Mixed-radix RHT over the binary block decomposition of `dim` (e.g.
/// 960 = 512+256+128+64). Each block is an exact orthonormal transform, so
/// inner products are preserved without padding `dim` to a power of two —
/// codes store exactly `dim` quantized coordinates.
inline void rht_transform_blocks(float *data, size_t dim, const float *signs) {
  size_t off = 0;
  size_t rem = dim;
  while (rem > 0) {
    const size_t block = size_t(1)
                         << (63 - static_cast<size_t>(__builtin_clzll(rem)));
    rht_transform(data + off, static_cast<int>(block), signs + off);
    off += block;
    rem -= block;
  }
}

// -- SIMD utility section --

// =========================================================================
// SIMD utility kernels
// =========================================================================

inline float dot_self_f32_simd(const float *x, size_t n) {
#if CXL_TQ_AVX512
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();

  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    __m512 a = _mm512_loadu_ps(x + i);
    __m512 b = _mm512_loadu_ps(x + i + 16);
    acc0 = _mm512_fmadd_ps(a, a, acc0);
    acc1 = _mm512_fmadd_ps(b, b, acc1);
  }
  acc0 = _mm512_add_ps(acc0, acc1);
  for (; i + 16 <= n; i += 16) {
    __m512 a = _mm512_loadu_ps(x + i);
    acc0 = _mm512_fmadd_ps(a, a, acc0);
  }
  float sum = _mm512_reduce_add_ps(acc0);
  for (; i < n; ++i)
    sum += x[i] * x[i];
  return sum;
#else
  float sum = 0.0f;
  for (size_t i = 0; i < n; ++i)
    sum += x[i] * x[i];
  return sum;
#endif
}

inline void copy_scale_zero_simd(const float *src, size_t dim, size_t n,
                                 float scale, float *dst) {
#if CXL_TQ_AVX512
  const __m512 sc = _mm512_set1_ps(scale);

  size_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    __m512 x = _mm512_loadu_ps(src + i);
    _mm512_storeu_ps(dst + i, _mm512_mul_ps(x, sc));
  }
  for (; i < dim; ++i)
    dst[i] = src[i] * scale;
  for (; i + 16 <= n; i += 16) {
    _mm512_storeu_ps(dst + i, _mm512_setzero_ps());
  }
  for (; i < n; ++i)
    dst[i] = 0.0f;
#else
  size_t i = 0;
  for (; i < dim; ++i)
    dst[i] = src[i] * scale;
  for (; i < n; ++i)
    dst[i] = 0.0f;
#endif
}

inline void copy_zero_simd(const float *src, size_t dim, size_t n, float *dst) {
#if CXL_TQ_AVX512
  size_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    __m512 x = _mm512_loadu_ps(src + i);
    _mm512_storeu_ps(dst + i, x);
  }
  for (; i < dim; ++i)
    dst[i] = src[i];
  for (; i + 16 <= n; i += 16) {
    _mm512_storeu_ps(dst + i, _mm512_setzero_ps());
  }
  for (; i < n; ++i)
    dst[i] = 0.0f;
#else
  size_t i = 0;
  for (; i < dim; ++i)
    dst[i] = src[i];
  for (; i < n; ++i)
    dst[i] = 0.0f;
#endif
}

inline float max_abs_f32_simd(const float *x, size_t n) {
#if CXL_TQ_AVX512
  const __m512 zero = _mm512_setzero_ps();
  __m512 maxv = _mm512_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    __m512 v = _mm512_loadu_ps(x + i);
    __m512 neg = _mm512_sub_ps(zero, v);
    __m512 av = _mm512_max_ps(v, neg);
    maxv = _mm512_max_ps(maxv, av);
  }
  float max_abs = _mm512_reduce_max_ps(maxv);
  for (; i < n; ++i)
    max_abs = std::max(max_abs, std::fabs(x[i]));
  return max_abs;
#else
  float max_abs = 0.0f;
  for (size_t i = 0; i < n; ++i)
    max_abs = std::max(max_abs, std::fabs(x[i]));
  return max_abs;
#endif
}

} // namespace cxl_vector::turboquant
