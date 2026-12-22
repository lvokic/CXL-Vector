#pragma once

#include "distance/simd/byte_ops.h"
#include <cstring>

namespace cxl_vector::exact {

template <bool Centered = false>
CXL_VECTOR_AVX512_BW __attribute__((always_inline)) inline __m512i
accumulate_l2_u8_32(const uint8_t *query_vec, const uint8_t *data_vec,
                    __m512i sum) {
  __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(query_vec));
  if constexpr (Centered)
    q8 = _mm256_xor_si256(q8, _mm256_set1_epi8(-128));
  const __m256i x8 =
      _mm256_loadu_si256(reinterpret_cast<const __m256i *>(data_vec));
  const __m512i q16 = _mm512_cvtepu8_epi16(q8);
  const __m512i x16 = _mm512_cvtepu8_epi16(x8);
  const __m512i diff16 = _mm512_sub_epi16(q16, x16);
  const __m512i sq32 = _mm512_madd_epi16(diff16, diff16);
  return _mm512_add_epi32(sum, sq32);
}

template <bool Centered>
CXL_VECTOR_AVX512_BW inline int32_t sum_l2_u8_avx512bw(const uint8_t *query_vec,
                                                       const uint8_t *data_vec,
                                                       size_t dim) {
  __m512i sum0 = _mm512_setzero_si512();
  __m512i sum1 = _mm512_setzero_si512();

  size_t i = 0;
  for (; i + 63 < dim; i += 64) {
    sum0 = accumulate_l2_u8_32<Centered>(query_vec + i, data_vec + i, sum0);
    sum1 = accumulate_l2_u8_32<Centered>(query_vec + i + 32, data_vec + i + 32,
                                         sum1);
  }

  for (; i + 31 < dim; i += 32) {
    sum0 = accumulate_l2_u8_32<Centered>(query_vec + i, data_vec + i, sum0);
  }

  const size_t rem = dim - i;
  if (rem > 0) {
    alignas(32) uint8_t query_tail[32] = {};
    alignas(32) uint8_t data_tail[32] = {};
    if constexpr (Centered)
      std::memset(query_tail, 128, sizeof(query_tail));
    std::memcpy(query_tail, query_vec + i, rem);
    std::memcpy(data_tail, data_vec + i, rem);
    sum0 = accumulate_l2_u8_32<Centered>(query_tail, data_tail, sum0);
  }

  return _mm512_reduce_add_epi32(_mm512_add_epi32(sum0, sum1));
}

namespace detail {

template <bool Centered, simd::ByteKernel Kernel>
inline int32_t sum_l2(const uint8_t *q, const uint8_t *x, size_t dim) {
  if constexpr (Kernel == simd::ByteKernel::AVX512VNNI)
    return simd::l2_avx512_vnni<Centered>(q, x, dim);
  else if constexpr (Kernel == simd::ByteKernel::AVXVNNI)
    return simd::l2_avx_vnni<Centered>(q, x, dim);
  else if constexpr (Kernel == simd::ByteKernel::AVX512BW)
    return sum_l2_u8_avx512bw<Centered>(q, x, dim);
  else if constexpr (Kernel == simd::ByteKernel::AVX2)
    return simd::l2_avx2<Centered>(q, x, dim);
  else
    return simd::l2_tail<Centered>(q, x, 0, dim);
}

template <bool Centered, simd::ByteKernel Kernel>
inline float raw_l2(const uint8_t *q, const uint8_t *x, size_t dim) {
  // Each SIMD reduction must fit a signed 32-bit accumulator.
  constexpr size_t chunk = 32768;
  int64_t total = 0;
  while (dim > chunk) {
    total += sum_l2<Centered, Kernel>(q, x, chunk);
    q += chunk;
    x += chunk;
    dim -= chunk;
  }
  return static_cast<float>(total + sum_l2<Centered, Kernel>(q, x, dim));
}

template <bool Centered> inline auto select_raw_l2() {
  using Kernel = simd::ByteKernel;
  switch (simd::byte_kernel()) {
  case Kernel::AVX512VNNI:
    return raw_l2<Centered, Kernel::AVX512VNNI>;
  case Kernel::AVXVNNI:
    return raw_l2<Centered, Kernel::AVXVNNI>;
  case Kernel::AVX512BW:
    return raw_l2<Centered, Kernel::AVX512BW>;
  case Kernel::AVX2:
    return raw_l2<Centered, Kernel::AVX2>;
  default:
    return raw_l2<Centered, Kernel::Scalar>;
  }
}

} // namespace detail

template <bool Centered = false>
inline float l2_u8(const uint8_t *query_vec, const uint8_t *data_vec,
                   size_t dim) {
  static const auto score = detail::select_raw_l2<Centered>();
  return score(query_vec, data_vec, dim);
}

} // namespace cxl_vector::exact
