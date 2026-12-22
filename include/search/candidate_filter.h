#pragma once

#include "distance/simd/dispatch.h"
#include <algorithm>
#include <bit>
#include <cstdint>

namespace cxl_vector {

// One AVX-512 mask covers at most 16 candidates. All kernels use the same groups.
inline constexpr unsigned kCandidateBatchSize = 16;

CXL_VECTOR_AVX512 inline unsigned
filter_candidates_avx512(const std::uint32_t *ids, const float *dist,
                         unsigned count, float bound, std::uint32_t *out_ids,
                         float *out_dist) {
  const auto valid = static_cast<__mmask16>((1u << count) - 1);
  const auto values = _mm512_maskz_loadu_ps(valid, dist);
  const auto mask =
      _mm512_mask_cmp_ps_mask(valid, values, _mm512_set1_ps(bound), _CMP_LT_OQ);
  if (mask) {
    _mm512_mask_compressstoreu_ps(out_dist, mask, values);
    _mm512_mask_compressstoreu_epi32(out_ids, mask,
                                     _mm512_maskz_loadu_epi32(valid, ids));
  }
  return std::popcount(static_cast<unsigned>(mask));
}

namespace detail {

inline unsigned candidate_mask_sse2(const float *dist, unsigned count,
                                    float bound) {
  unsigned mask = 0;
  unsigned i = 0;
  for (; i + 4 <= count; i += 4) {
    const auto match = _mm_cmplt_ps(_mm_loadu_ps(dist + i), _mm_set1_ps(bound));
    mask |= static_cast<unsigned>(_mm_movemask_ps(match)) << i;
  }
  for (; i < count; ++i)
    if (dist[i] < bound)
      mask |= 1u << i;
  return mask;
}

CXL_VECTOR_AVX2 inline unsigned
candidate_mask_avx2(const float *dist, unsigned count, float bound) {
  unsigned mask = 0;
  unsigned i = 0;
  for (; i + 8 <= count; i += 8) {
    const auto match = _mm256_cmp_ps(_mm256_loadu_ps(dist + i),
                                     _mm256_set1_ps(bound), _CMP_LT_OQ);
    mask |= static_cast<unsigned>(_mm256_movemask_ps(match)) << i;
  }
  if (i < count)
    mask |= candidate_mask_sse2(dist + i, count - i, bound) << i;
  return mask;
}

template <simd::FloatKernel Kernel>
inline unsigned filter_mask(const std::uint32_t *ids, const float *dist,
                            unsigned count, float bound, std::uint32_t *out_ids,
                            float *out_dist) {
  unsigned mask = 0;
  if constexpr (Kernel == simd::FloatKernel::AVX2FMA)
    mask = candidate_mask_avx2(dist, count, bound);
  else if constexpr (Kernel == simd::FloatKernel::SSE2)
    mask = candidate_mask_sse2(dist, count, bound);
  else
    for (unsigned i = 0; i < count; ++i)
      if (dist[i] < bound)
        mask |= 1u << i;

  unsigned accepted = 0;
  while (mask) {
    const unsigned i = std::countr_zero(mask);
    out_ids[accepted] = ids[i];
    out_dist[accepted++] = dist[i];
    mask &= mask - 1;
  }
  return accepted;
}

} // namespace detail

using CandidateFilter = decltype(&filter_candidates_avx512);

inline CandidateFilter select_candidate_filter() {
  using Kernel = simd::FloatKernel;
  switch (simd::float_kernel()) {
  case Kernel::AVX512:
    return filter_candidates_avx512;
  case Kernel::AVX2FMA:
    return detail::filter_mask<Kernel::AVX2FMA>;
  case Kernel::SSE2:
    return detail::filter_mask<Kernel::SSE2>;
  default:
    return detail::filter_mask<Kernel::Scalar>;
  }
}

// Keep the bound fixed for all candidates in the chunk, even if the heap
// fills up as the caller enqueues them.
inline unsigned
filter_candidates(const std::uint32_t *ids, const float *dist, unsigned count,
                  bool full, float bound, std::uint32_t *out_ids,
                  float *out_dist,
                  CandidateFilter filter = select_candidate_filter()) {
  if (full)
    return filter(ids, dist, count, bound, out_ids, out_dist);
  std::copy_n(ids, count, out_ids);
  std::copy_n(dist, count, out_dist);
  return count;
}

} // namespace cxl_vector
