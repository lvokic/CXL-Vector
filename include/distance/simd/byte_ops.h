#pragma once

#include "distance/simd/dispatch.h"
#include <cstddef>
#include <cstdint>

namespace cxl_vector::simd {

CXL_VECTOR_AVX2 inline int32_t reduce8(__m256i v) {
  auto s =
      _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
  return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
}

// Packed SQ4 uses a second stream of signed query bytes for the high nibbles.
template <bool Packed>
inline int32_t dot_tail(const uint8_t *code, const int8_t *q, const int8_t *odd,
                        size_t begin, size_t dim, uint32_t sum = 0) {
  for (size_t i = begin; i < dim; ++i) {
    if constexpr (Packed)
      sum += (code[i] & 15) * q[i] + (code[i] >> 4) * odd[i];
    else
      sum += code[i] * q[i];
  }
  return static_cast<int32_t>(sum);
}

// Widen before multiplying. A saturating pairwise byte multiply-add would
// lose information for inputs such as (255, 255) and (127, 127).
template <size_t Rows, bool Packed>
CXL_VECTOR_AVX2 inline void dot_avx2(const uint8_t *const *codes,
                                     const int8_t *q, const int8_t *odd,
                                     size_t dim, int32_t *out) {
  __m256i sum[Rows]{};
  size_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    const auto even = _mm256_cvtepi8_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(q + i)));
    for (size_t r = 0; r < Rows; ++r) {
      auto x = _mm256_cvtepu8_epi16(
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(codes[r] + i)));
      if constexpr (Packed) {
        const auto high = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i *>(odd + i)));
        sum[r] = _mm256_add_epi32(
            sum[r], _mm256_madd_epi16(_mm256_srli_epi16(x, 4), high));
        x = _mm256_and_si256(x, _mm256_set1_epi16(15));
      }
      sum[r] = _mm256_add_epi32(sum[r], _mm256_madd_epi16(x, even));
    }
  }
  for (size_t r = 0; r < Rows; ++r)
    out[r] = dot_tail<Packed>(codes[r], q, odd, i, dim, reduce8(sum[r]));
}

template <size_t Rows, bool Packed>
CXL_VECTOR_AVX512_BW inline void
dot_avx512bw(const uint8_t *const *codes, const int8_t *q, const int8_t *odd,
             size_t dim, int32_t *out) {
  __m512i sum[Rows]{};
  size_t i = 0;
  for (; i + 32 <= dim; i += 32) {
    const auto even = _mm512_cvtepi8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + i)));
    for (size_t r = 0; r < Rows; ++r) {
      auto x = _mm512_cvtepu8_epi16(
          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(codes[r] + i)));
      if constexpr (Packed) {
        const auto high = _mm512_cvtepi8_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(odd + i)));
        sum[r] = _mm512_add_epi32(
            sum[r], _mm512_madd_epi16(_mm512_srli_epi16(x, 4), high));
        x = _mm512_and_si512(x, _mm512_set1_epi16(15));
      }
      sum[r] = _mm512_add_epi32(sum[r], _mm512_madd_epi16(x, even));
    }
  }
  for (size_t r = 0; r < Rows; ++r)
    out[r] = dot_tail<Packed>(codes[r], q, odd, i, dim,
                              _mm512_reduce_add_epi32(sum[r]));
}

template <size_t Rows, bool Packed>
CXL_VECTOR_AVX_VNNI inline void dot_avx_vnni(const uint8_t *const *codes,
                                             const int8_t *q, const int8_t *odd,
                                             size_t dim, int32_t *out) {
  __m256i sum[Rows]{};
  size_t i = 0;
  for (; i + 32 <= dim; i += 32) {
    const auto even =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + i));
    for (size_t r = 0; r < Rows; ++r) {
      auto x =
          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(codes[r] + i));
      if constexpr (Packed) {
        const auto high =
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(odd + i));
        const auto mask = _mm256_set1_epi8(15);
        const auto hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask);
        sum[r] = _mm256_dpbusd_avx_epi32(sum[r], hi, high);
        x = _mm256_and_si256(x, mask);
      }
      sum[r] = _mm256_dpbusd_avx_epi32(sum[r], x, even);
    }
  }
  for (size_t r = 0; r < Rows; ++r)
    out[r] = dot_tail<Packed>(codes[r], q, odd, i, dim, reduce8(sum[r]));
}

// Share each query load across the rows. Two accumulators per row let the
// next 64-byte dot product start before the previous one has finished.
template <size_t Rows>
CXL_VECTOR_VNNI inline void dot_vnni(const uint8_t *const *codes,
                                     const int8_t *query, size_t dim,
                                     int32_t *out) {
  __m512i a[Rows]{}, b[Rows]{};
  size_t i = 0;
  for (; i + 128 <= dim; i += 128) {
    const auto q0 = _mm512_loadu_si512(query + i);
    const auto q1 = _mm512_loadu_si512(query + i + 64);
    for (size_t r = 0; r < Rows; ++r) {
      a[r] = _mm512_dpbusd_epi32(a[r], _mm512_loadu_si512(codes[r] + i), q0);
      b[r] =
          _mm512_dpbusd_epi32(b[r], _mm512_loadu_si512(codes[r] + i + 64), q1);
    }
  }
  if (i + 64 <= dim) {
    const auto q = _mm512_loadu_si512(query + i);
    for (size_t r = 0; r < Rows; ++r)
      a[r] = _mm512_dpbusd_epi32(a[r], _mm512_loadu_si512(codes[r] + i), q);
    i += 64;
  }
  if (i < dim) {
    const auto mask = static_cast<__mmask64>((uint64_t{1} << (dim - i)) - 1);
    const auto q = _mm512_maskz_loadu_epi8(mask, query + i);
    for (size_t r = 0; r < Rows; ++r)
      b[r] = _mm512_dpbusd_epi32(
          b[r], _mm512_maskz_loadu_epi8(mask, codes[r] + i), q);
  }
  for (size_t r = 0; r < Rows; ++r)
    out[r] = _mm512_reduce_add_epi32(_mm512_add_epi32(a[r], b[r]));
}

// SQ4 and SQ8 share the lower SIMD tiers.
template <size_t Rows, bool Packed = false>
inline void dot_fallback(ByteKernel kernel, const uint8_t *const *codes,
                         const int8_t *q, size_t dim, int32_t *out,
                         const int8_t *odd = nullptr) {
  if (kernel == ByteKernel::AVXVNNI)
    return dot_avx_vnni<Rows, Packed>(codes, q, odd, dim, out);
  if (kernel == ByteKernel::AVX512BW)
    return dot_avx512bw<Rows, Packed>(codes, q, odd, dim, out);
  if (kernel == ByteKernel::AVX2)
    return dot_avx2<Rows, Packed>(codes, q, odd, dim, out);
  for (size_t r = 0; r < Rows; ++r)
    out[r] = dot_tail<Packed>(codes[r], q, odd, 0, dim);
}

template <bool Centered>
inline int32_t l2_tail(const uint8_t *q, const uint8_t *x, size_t begin,
                       size_t dim, int32_t sum = 0) {
  for (size_t i = begin; i < dim; ++i) {
    const int d = (Centered ? (q[i] ^ 128) : q[i]) - x[i];
    sum += d * d;
  }
  return sum;
}

template <bool Centered>
CXL_VECTOR_AVX2 inline int32_t l2_avx2(const uint8_t *q, const uint8_t *x,
                                       size_t dim) {
  auto sum = _mm256_setzero_si256();
  size_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    auto a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q + i));
    if constexpr (Centered)
      a = _mm_xor_si128(a, _mm_set1_epi8(-128));
    const auto b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(x + i));
    const auto d =
        _mm256_sub_epi16(_mm256_cvtepu8_epi16(a), _mm256_cvtepu8_epi16(b));
    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(d, d));
  }
  return l2_tail<Centered>(q, x, i, dim, reduce8(sum));
}

// VNNI multiplies unsigned by signed bytes. For d = |q-x|, XOR with 128
// encodes d-128 as a signed byte. Then d*(d-128) - d*(-128) equals d*d.
template <bool Centered>
CXL_VECTOR_AVX_VNNI inline int32_t l2_avx_vnni(const uint8_t *q,
                                               const uint8_t *x, size_t dim) {
  const auto bias = _mm256_set1_epi8(-128);
  auto sum = _mm256_setzero_si256();
  auto correction = _mm256_setzero_si256();
  size_t i = 0;
  for (; i + 32 <= dim; i += 32) {
    auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + i));
    if constexpr (Centered)
      a = _mm256_xor_si256(a, bias);
    const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + i));
    const auto d =
        _mm256_sub_epi8(_mm256_max_epu8(a, b), _mm256_min_epu8(a, b));
    sum = _mm256_dpbusd_avx_epi32(sum, d, _mm256_xor_si256(d, bias));
    correction = _mm256_dpbusd_avx_epi32(correction, d, bias);
  }
  return l2_tail<Centered>(q, x, i, dim,
                           reduce8(_mm256_sub_epi32(sum, correction)));
}

template <bool Centered>
CXL_VECTOR_VNNI inline int32_t l2_avx512_vnni(const uint8_t *q,
                                              const uint8_t *x, size_t dim) {
  const auto bias = _mm512_set1_epi8(-128);
  auto sum = _mm512_setzero_si512();
  auto correction = _mm512_setzero_si512();
  size_t i = 0;
  for (; i + 64 <= dim; i += 64) {
    auto a = _mm512_loadu_si512(q + i);
    if constexpr (Centered)
      a = _mm512_xor_si512(a, bias);
    const auto b = _mm512_loadu_si512(x + i);
    const auto d =
        _mm512_sub_epi8(_mm512_max_epu8(a, b), _mm512_min_epu8(a, b));
    sum = _mm512_dpbusd_epi32(sum, d, _mm512_xor_si512(d, bias));
    correction = _mm512_dpbusd_epi32(correction, d, bias);
  }
  return l2_tail<Centered>(
      q, x, i, dim, _mm512_reduce_add_epi32(_mm512_sub_epi32(sum, correction)));
}

} // namespace cxl_vector::simd
