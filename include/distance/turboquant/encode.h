#pragma once

#include "distance/turboquant/transform.h"
#include <cstring>

namespace cxl_vector::turboquant {

// =========================================================================
// Threshold quantization
// =========================================================================

inline void quantize_by_thresholds_simd(const float *y, size_t n, float inv_std,
                                        const float *thresholds,
                                        int n_thresholds, uint8_t *out) {
#if CXL_TQ_AVX512 && defined(__AVX512BW__)
  const __m512 scale = _mm512_set1_ps(inv_std);
  const __m512i one = _mm512_set1_epi32(1);

  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    __m512 x = _mm512_mul_ps(_mm512_loadu_ps(y + i), scale);
    __m512i idx = _mm512_setzero_si512();
    for (int k = 0; k < n_thresholds; ++k) {
      __m512 th = _mm512_set1_ps(thresholds[k]);
      __mmask16 gt = _mm512_cmp_ps_mask(x, th, _CMP_GT_OQ);
      idx = _mm512_mask_add_epi32(idx, gt, idx, one);
    }
    __m128i packed = _mm512_cvtepi32_epi8(idx);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i), packed);
  }
  for (; i < n; ++i) {
    float x = y[i] * inv_std;
    uint8_t idx = 0;
    for (int k = 0; k < n_thresholds; ++k) {
      idx = static_cast<uint8_t>(idx + static_cast<uint8_t>(x > thresholds[k]));
    }
    out[i] = idx;
  }
#else
  for (size_t i = 0; i < n; ++i) {
    float x = y[i] * inv_std;
    uint8_t idx = 0;
    for (int k = 0; k < n_thresholds; ++k) {
      idx = static_cast<uint8_t>(idx + static_cast<uint8_t>(x > thresholds[k]));
    }
    out[i] = idx;
  }
#endif
}

// -- LSB pack/unpack section --

// =========================================================================
// LSB-first bit packing / unpacking
// =========================================================================
inline size_t code_stride(size_t n, int pq_bits) {
  return (n * static_cast<size_t>(pq_bits) + 7) / 8;
}

inline void pack_lsb_generic(const uint8_t *vals, size_t count,
                             int bits_per_val, uint8_t *out) {
  const size_t n_bytes = code_stride(count, bits_per_val);
  std::memset(out, 0, n_bytes);

  for (size_t i = 0; i < count; ++i) {
    uint32_t val = vals[i] & ((1u << bits_per_val) - 1u);
    size_t bit_off = i * static_cast<size_t>(bits_per_val);
    size_t byte_idx = bit_off >> 3;
    int shift = static_cast<int>(bit_off & 7);

    out[byte_idx] |= static_cast<uint8_t>(val << shift);

    if (shift + bits_per_val > 8) {
      out[byte_idx + 1] |= static_cast<uint8_t>(val >> (8 - shift));
    }
  }
}

inline void pack_lsb_fast(const uint8_t *vals, size_t count, int bits_per_val,
                          uint8_t *out) {
  const size_t n_bytes = code_stride(count, bits_per_val);

  if (bits_per_val == 4) {
    size_t i = 0;
    size_t o = 0;

    for (; i + 1 < count; i += 2, ++o) {
      out[o] = static_cast<uint8_t>((vals[i] & 0x0fu) |
                                    ((vals[i + 1] & 0x0fu) << 4));
    }

    if (i < count) {
      out[o++] = static_cast<uint8_t>(vals[i] & 0x0fu);
    }

    if (o < n_bytes)
      std::memset(out + o, 0, n_bytes - o);
    return;
  }

  if (bits_per_val == 2) {
    size_t i = 0;
    size_t o = 0;

    for (; i + 3 < count; i += 4, ++o) {
      out[o] = static_cast<uint8_t>(
          ((vals[i] & 0x03u) << 0) | ((vals[i + 1] & 0x03u) << 2) |
          ((vals[i + 2] & 0x03u) << 4) | ((vals[i + 3] & 0x03u) << 6));
    }

    if (i < count) {
      uint8_t b = 0;
      int shift = 0;
      for (; i < count; ++i, shift += 2) {
        b |= static_cast<uint8_t>((vals[i] & 0x03u) << shift);
      }
      out[o++] = b;
    }

    if (o < n_bytes)
      std::memset(out + o, 0, n_bytes - o);
    return;
  }

  if (bits_per_val == 1) {
    size_t i = 0;
    size_t o = 0;

    for (; i + 7 < count; i += 8, ++o) {
      out[o] = static_cast<uint8_t>(
          ((vals[i] & 1u) << 0) | ((vals[i + 1] & 1u) << 1) |
          ((vals[i + 2] & 1u) << 2) | ((vals[i + 3] & 1u) << 3) |
          ((vals[i + 4] & 1u) << 4) | ((vals[i + 5] & 1u) << 5) |
          ((vals[i + 6] & 1u) << 6) | ((vals[i + 7] & 1u) << 7));
    }

    if (i < count) {
      uint8_t b = 0;
      int shift = 0;
      for (; i < count; ++i, ++shift) {
        b |= static_cast<uint8_t>((vals[i] & 1u) << shift);
      }
      out[o++] = b;
    }

    if (o < n_bytes)
      std::memset(out + o, 0, n_bytes - o);
    return;
  }

  // 3-bit / 5-bit generic path.
  pack_lsb_generic(vals, count, bits_per_val, out);
}

inline uint8_t unpack_one_lsb(const uint8_t *packed, size_t i,
                              int bits_per_val) {
  const uint32_t mask = (1u << bits_per_val) - 1u;
  size_t bit_off = i * static_cast<size_t>(bits_per_val);
  size_t byte_idx = bit_off >> 3;
  int shift = static_cast<int>(bit_off & 7);

  uint32_t val = static_cast<uint32_t>(packed[byte_idx] >> shift);

  if (shift + bits_per_val > 8) {
    val |= static_cast<uint32_t>(packed[byte_idx + 1]) << (8 - shift);
  }

  return static_cast<uint8_t>(val & mask);
}

inline void unpack_lsb_generic(const uint8_t *packed, size_t count,
                               int bits_per_val, uint8_t *out) {
  for (size_t i = 0; i < count; ++i) {
    out[i] = unpack_one_lsb(packed, i, bits_per_val);
  }
}

struct UnpackTables {
  uint64_t b1[256];
  uint32_t b2[256];
  uint16_t b4[256];

  UnpackTables() {
    for (int x = 0; x < 256; ++x) {
      uint64_t v1 = 0;
      for (int k = 0; k < 8; ++k) {
        v1 |= static_cast<uint64_t>((x >> k) & 1) << (8 * k);
      }
      b1[x] = v1;

      uint32_t v2 = 0;
      for (int k = 0; k < 4; ++k) {
        v2 |= static_cast<uint32_t>((x >> (2 * k)) & 3) << (8 * k);
      }
      b2[x] = v2;

      uint16_t v4 = 0;
      v4 |= static_cast<uint16_t>(x & 0x0f);
      v4 |= static_cast<uint16_t>((x >> 4) & 0x0f) << 8;
      b4[x] = v4;
    }
  }
};

inline const UnpackTables &unpack_tables() {
  static const UnpackTables tables;
  return tables;
}

inline void unpack_lsb_fast(const uint8_t *packed, size_t count,
                            int bits_per_val, uint8_t *out) {
  const UnpackTables &T = unpack_tables();

  if (bits_per_val == 4) {
    size_t full_bytes = count / 2;
    size_t o = 0;

    for (size_t b = 0; b < full_bytes; ++b, o += 2) {
      uint16_t v = T.b4[packed[b]];
      std::memcpy(out + o, &v, sizeof(uint16_t));
    }

    if (o < count) {
      out[o] = unpack_one_lsb(packed, o, bits_per_val);
    }

    return;
  }

  if (bits_per_val == 2) {
    size_t full_bytes = count / 4;
    size_t o = 0;

    for (size_t b = 0; b < full_bytes; ++b, o += 4) {
      uint32_t v = T.b2[packed[b]];
      std::memcpy(out + o, &v, sizeof(uint32_t));
    }

    for (; o < count; ++o) {
      out[o] = unpack_one_lsb(packed, o, bits_per_val);
    }

    return;
  }

  if (bits_per_val == 1) {
    size_t full_bytes = count / 8;
    size_t o = 0;

    for (size_t b = 0; b < full_bytes; ++b, o += 8) {
      uint64_t v = T.b1[packed[b]];
      std::memcpy(out + o, &v, sizeof(uint64_t));
    }

    for (; o < count; ++o) {
      out[o] = unpack_one_lsb(packed, o, bits_per_val);
    }

    return;
  }

  if (bits_per_val == 5) {
    size_t i = 0;
    const uint8_t *p = packed;
    for (; i + 8 <= count; i += 8, p += 5) {
      uint64_t w = 0;
      std::memcpy(&w, p, 5);
      out[i + 0] = static_cast<uint8_t>((w >> 0) & 0x1fu);
      out[i + 1] = static_cast<uint8_t>((w >> 5) & 0x1fu);
      out[i + 2] = static_cast<uint8_t>((w >> 10) & 0x1fu);
      out[i + 3] = static_cast<uint8_t>((w >> 15) & 0x1fu);
      out[i + 4] = static_cast<uint8_t>((w >> 20) & 0x1fu);
      out[i + 5] = static_cast<uint8_t>((w >> 25) & 0x1fu);
      out[i + 6] = static_cast<uint8_t>((w >> 30) & 0x1fu);
      out[i + 7] = static_cast<uint8_t>((w >> 35) & 0x1fu);
    }
    for (; i < count; ++i)
      out[i] = unpack_one_lsb(packed, i, 5);
    return;
  }

  // 3-bit generic path.
  unpack_lsb_generic(packed, count, bits_per_val, out);
}

} // namespace cxl_vector::turboquant
