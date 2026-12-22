#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace cxl_vector::sq4 {

inline constexpr size_t kMetadataBytes = 4 * sizeof(float);
inline constexpr size_t kPackedBlockBytes = 64;
inline constexpr size_t kMaxPreloadedChunks = 16;
inline constexpr size_t kMaxPackedBytes =
    kPackedBlockBytes * kMaxPreloadedChunks;
inline constexpr size_t kMaxPreloadedDim = kMaxPackedBytes * 2;

inline constexpr size_t align_up(size_t x, size_t a) {
  return (x + a - 1) & ~(a - 1);
}

inline constexpr size_t code_bytes(size_t dim) { return (dim + 1) / 2; }

inline constexpr size_t code_stride(size_t dim) {
  return align_up(code_bytes(dim), kPackedBlockBytes);
}

inline void encode_vector(const float *vec, size_t dim, void *meta_out,
                          void *code_out) {
  auto *meta = static_cast<float *>(meta_out);
  auto *code = static_cast<uint8_t *>(code_out);
  const size_t stride = code_stride(dim);
  std::memset(code, 0, stride);

  float min_v = vec[0];
  float max_v = vec[0];
  float norm2 = vec[0] * vec[0];
  for (size_t i = 1; i < dim; ++i) {
    min_v = std::min(min_v, vec[i]);
    max_v = std::max(max_v, vec[i]);
    norm2 += vec[i] * vec[i];
  }

  float range = max_v - min_v;
  if (range == 0.0f) {
    range = 1e-5f;
  }
  const float scale = 15.0f / range;
  const float inv_scale = range / 15.0f;

  float code_sum = 0.0f;
  for (size_t i = 0; i < dim; ++i) {
    int value = static_cast<int>(std::lrint((vec[i] - min_v) * scale));
    value = std::clamp(value, 0, 15);
    code_sum += static_cast<float>(value);
    const size_t byte = i >> 1;
    if ((i & 1U) == 0) {
      code[byte] = static_cast<uint8_t>((code[byte] & 0xf0U) |
                                        static_cast<uint8_t>(value));
    } else {
      code[byte] = static_cast<uint8_t>((code[byte] & 0x0fU) |
                                        static_cast<uint8_t>(value << 4));
    }
  }

  meta[0] = min_v;
  meta[1] = inv_scale;
  meta[2] = norm2;
  meta[3] = code_sum;
}

} // namespace cxl_vector::sq4
