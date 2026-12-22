#pragma once
/// SQ4 coarse-distance kernels that mirror the SQ8/VNNI dispatch style.
///
/// Layout:
///   meta: float[4] = {min_v, inv_scale, ||x||^2, sum(code4)}
///   code: packed 4-bit unsigned codes, two coordinates per byte, padded to
///         64 bytes so the VNNI path can use full zmm loads.
///
/// VNNI co-design:
///   A packed code byte holds dimensions 2i and 2i+1.  The query preload splits
///   q_i8 into two signed byte streams, one for low nibbles and one for high
///   nibbles.  Candidate scoring then extracts low/high nibbles as unsigned
///   bytes and uses two vpdpbusd streams without expanding code4 to dim bytes.

#include "distance/sq4/encode.h"
#include "cxl_vector_types.h"
#include "distance/simd/byte_ops.h"
#include "distance/quantized_query.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace cxl_vector::sq4 {

struct PreloadedQuery {
  Metric metric{Metric::L2};
  size_t chunk_count{0};
  alignas(64) int8_t q_even[sq4::kMaxPackedBytes];
  alignas(64) int8_t q_odd[sq4::kMaxPackedBytes];
};

inline void preload_query_chunks(PreloadedQuery &preloaded, const int8_t *q_i8,
                                 size_t dim) {
  const size_t stride = sq4::code_stride(dim);
  auto &q_even = preloaded.q_even;
  auto &q_odd = preloaded.q_odd;
  std::fill_n(q_even, stride, 0);
  std::fill_n(q_odd, stride, 0);
  for (size_t packed = 0; packed < sq4::code_bytes(dim); ++packed) {
    const size_t even_dim = packed * 2;
    const size_t odd_dim = even_dim + 1;
    q_even[packed] = q_i8[even_dim];
    if (odd_dim < dim) {
      q_odd[packed] = q_i8[odd_dim];
    }
  }

  preloaded.chunk_count = stride / sq4::kPackedBlockBytes;
}

CXL_VECTOR_VNNI inline int32_t
dot_avx512_vnni(const uint8_t *code, const PreloadedQuery &preloaded) {
  const __m512i low_mask = _mm512_set1_epi8(0x0f);
  const __m512i high_mask = _mm512_set1_epi8(static_cast<char>(0xf0));
  __m512i acc_lo0 = _mm512_setzero_si512();
  __m512i acc_hi0 = _mm512_setzero_si512();
  __m512i acc_lo1 = _mm512_setzero_si512();
  __m512i acc_hi1 = _mm512_setzero_si512();

  for (size_t chunk = 0; chunk < preloaded.chunk_count; ++chunk) {
    const size_t offset = chunk * sq4::kPackedBlockBytes;
    const __m512i packed =
        _mm512_loadu_si512(reinterpret_cast<const void *>(code + offset));
    const __m512i lo = _mm512_and_si512(packed, low_mask);
    const __m512i hi = _mm512_and_si512(
        _mm512_srli_epi16(_mm512_and_si512(packed, high_mask), 4), low_mask);
    if ((chunk & 1U) == 0) {
      acc_lo0 = _mm512_dpbusd_epi32(
          acc_lo0, lo, _mm512_load_si512(preloaded.q_even + offset));
      acc_hi0 = _mm512_dpbusd_epi32(
          acc_hi0, hi, _mm512_load_si512(preloaded.q_odd + offset));
    } else {
      acc_lo1 = _mm512_dpbusd_epi32(
          acc_lo1, lo, _mm512_load_si512(preloaded.q_even + offset));
      acc_hi1 = _mm512_dpbusd_epi32(
          acc_hi1, hi, _mm512_load_si512(preloaded.q_odd + offset));
    }
  }
  return _mm512_reduce_add_epi32(_mm512_add_epi32(
      _mm512_add_epi32(acc_lo0, acc_hi0), _mm512_add_epi32(acc_lo1, acc_hi1)));
}

__attribute__((always_inline)) inline int32_t
dot_preloaded(const uint8_t *code, const PreloadedQuery &preloaded) {
  const auto kernel = simd::byte_kernel();
  if (kernel == simd::ByteKernel::AVX512VNNI)
    return dot_avx512_vnni(code, preloaded);
  int32_t dot;
  simd::dot_fallback<1, true>(kernel, &code, preloaded.q_even,
                              preloaded.chunk_count * sq4::kPackedBlockBytes,
                              &dot, preloaded.q_odd);
  return dot;
}

__attribute__((always_inline)) inline int32_t
dot_scalar_dim(const uint8_t *code, const int8_t *q_i8, size_t dim) {
  int32_t dot = 0;
  for (size_t i = 0; i < dim; ++i) {
    const uint8_t packed = code[i >> 1];
    const uint8_t nibble = (i & 1U)
                               ? static_cast<uint8_t>((packed >> 4) & 0x0fU)
                               : static_cast<uint8_t>(packed & 0x0fU);
    dot += static_cast<int32_t>(nibble) * static_cast<int32_t>(q_i8[i]);
  }
  return dot;
}

inline PreloadedQuery make_preloaded_query(Metric metric, bool use_vnni,
                                           const QuantizedQuery &qctx,
                                           size_t dim) {
  PreloadedQuery preloaded;
  preloaded.metric = metric;
  if (use_vnni && dim > 0 && dim <= sq4::kMaxPreloadedDim)
    preload_query_chunks(preloaded, qctx.codes.data(), dim);
  return preloaded;
}

inline float preloaded_distance(const QuantizedQuery &qctx,
                                const void *sq4_meta_base,
                                const void *sq4_code_base, size_t dim,
                                const PreloadedQuery &preloaded) {
  const auto *meta = static_cast<const float *>(sq4_meta_base);
  const auto *code = static_cast<const uint8_t *>(sq4_code_base);
  const auto dot = preloaded.chunk_count
                       ? dot_preloaded(code, preloaded)
                       : dot_scalar_dim(code, qctx.codes.data(), dim);
  return qctx.distance(preloaded.metric, meta, dot);
}

inline float distance(Metric metric, const QuantizedQuery &qctx,
                      const void *sq4_meta_base, const void *sq4_code_base,
                      size_t dim, bool use_vnni) {
  const auto preloaded = sq4::make_preloaded_query(metric, use_vnni, qctx, dim);
  return preloaded_distance(qctx, sq4_meta_base, sq4_code_base, dim, preloaded);
}

} // namespace cxl_vector::sq4
