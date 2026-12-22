#pragma once

#include "memory/config.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cxl_vector::sq8 {

inline constexpr size_t kMetadataBytes = 4 * sizeof(float);
inline constexpr float kUInt8InvScaleSentinel = -1.f;

inline constexpr size_t code_stride(size_t dim) {
  constexpr size_t line = alignment::CACHE_LINE_SIZE;
  return (dim + line - 1) & ~(line - 1);
}

// The code buffer includes cache-line padding. Both file formats store
// four metadata floats per row, including the sum of the unpadded codes.
inline void encode(const float *x, size_t dim, float *meta, uint8_t *codes,
                   size_t stride) {
  float lo = x[0], hi = x[0], norm = x[0] * x[0];
  for (size_t i = 1; i < dim; ++i) {
    lo = std::min(lo, x[i]);
    hi = std::max(hi, x[i]);
    norm += x[i] * x[i];
  }
  const float range = hi == lo ? 1e-5f : hi - lo;
  const float scale = 255.f / range;
  float sum = 0;
  for (size_t i = 0; i < dim; ++i) {
    const float value = std::clamp(std::round((x[i] - lo) * scale), 0.f, 255.f);
    codes[i] = static_cast<uint8_t>(value);
    sum += value;
  }
  std::memset(codes + dim, 0, stride - dim);
  meta[0] = lo;
  meta[1] = range / 255.f;
  meta[2] = norm;
  meta[3] = sum;
}

// Legacy HNSW files need this metadata rebuilt directly from saved codes.
inline void uint8_metadata(const uint8_t *codes, size_t dim, float *meta) {
  float norm = 0, sum = 0;
  for (size_t i = 0; i < dim; ++i) {
    const float value = codes[i];
    norm += value * value;
    sum += value;
  }
  meta[0] = 0;
  meta[1] = kUInt8InvScaleSentinel;
  // Compensate for subtracting 128 from each query byte in the dot product.
  meta[2] = norm - 256.f * sum;
  meta[3] = sum;
}

inline void encode(const uint8_t *x, size_t dim, float *meta, uint8_t *codes,
                   size_t stride) {
  std::memcpy(codes, x, dim);
  std::memset(codes + dim, 0, stride - dim);
  uint8_metadata(codes, dim, meta);
}

} // namespace cxl_vector::sq8
