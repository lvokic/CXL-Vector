#pragma once

#include "distance/turboquant/encode.h"

namespace cxl_vector::turboquant {

// Integer distance path (AVX512-VBMI + VNNI). Per 64 packed values (40 code
// bytes at 5 bits): masked load -> vpermb (byte gather into qword lanes) ->
// vpmultishiftqb (5-bit field extract) -> and 0x1f -> vpermb (biased-uint8
// codebook lookup) -> vpdpbusd against the prequantized int8 query chunk.
// Bias-correction algebra (mirrors the SQ8 kernel):
//   cb_u8[c] = round(centroid[c]*127/cb_max)+128; q_i8[i] = round(q_rht[i]/sq)
//   dot_int = sum cb_u8[idx]*q_i8 = sum c_i8*q_i8 + 128*sum(q_i8)
//   ip_scaled = (dot_int - 128*q_sum) * sq * cb_max/127 ~ sum q_rht*centroid
// Query is zero-padded to a multiple of 64, so tail garbage multiplies by 0.

#if CXL_TQ_INT_DIST

namespace detail {

alignas(64) inline constexpr uint8_t kGatherIdx5[64] = {
    0,  1,  2,  3,  4,  5,  6,  7,  //
    5,  6,  7,  8,  9,  10, 11, 12, //
    10, 11, 12, 13, 14, 15, 16, 17, //
    15, 16, 17, 18, 19, 20, 21, 22, //
    20, 21, 22, 23, 24, 25, 26, 27, //
    25, 26, 27, 28, 29, 30, 31, 32, //
    30, 31, 32, 33, 34, 35, 36, 37, //
    35, 36, 37, 38, 39, 40, 41, 42};

// Per-qword multishift controls: bit offsets {0,5,10,15,20,25,30,35}.
inline constexpr long long kShiftCtrl5 = 0x231E19140F0A0500LL;

__attribute__((always_inline)) inline __mmask64 byte_mask64(size_t bytes) {
  if (bytes >= 64)
    return ~static_cast<__mmask64>(0);
  return (static_cast<__mmask64>(1) << bytes) - 1;
}

/// Unpack one 64-value group of 5-bit codes into byte indices (in-register).
__attribute__((always_inline)) inline __m512i
unpack5bit_group(const uint8_t *p, size_t rem_bytes, __m512i gather,
                 __m512i ctrl, __m512i mask5) {
  const __m512i raw =
      (rem_bytes >= 64) ? _mm512_loadu_si512(reinterpret_cast<const void *>(p))
                        : _mm512_maskz_loadu_epi8(byte_mask64(rem_bytes), p);
  const __m512i g = _mm512_permutexvar_epi8(gather, raw);
  const __m512i f = _mm512_multishift_epi64_epi8(ctrl, g);
  return _mm512_and_si512(f, mask5);
}

/// Reduce four zmm int32 accumulators to {s0,s1,s2,s3} packed in an xmm.
__attribute__((always_inline)) inline __m128i
hsum4_epi32(__m512i a0, __m512i a1, __m512i a2, __m512i a3) {
  const __m512i t0 = _mm512_unpacklo_epi32(a0, a1);
  const __m512i t1 = _mm512_unpackhi_epi32(a0, a1);
  const __m512i t2 = _mm512_unpacklo_epi32(a2, a3);
  const __m512i t3 = _mm512_unpackhi_epi32(a2, a3);
  const __m512i u0 = _mm512_add_epi32(t0, t1);
  const __m512i u1 = _mm512_add_epi32(t2, t3);
  const __m512i v = _mm512_add_epi32(_mm512_unpacklo_epi64(u0, u1),
                                     _mm512_unpackhi_epi64(u0, u1));
  const __m256i lo = _mm512_castsi512_si256(v);
  const __m256i hi = _mm512_extracti64x4_epi64(v, 1);
  const __m256i s = _mm256_add_epi32(lo, hi);
  return _mm_add_epi32(_mm256_castsi256_si128(s),
                       _mm256_extracti128_si256(s, 1));
}

/// Single-candidate fused 5-bit dot: ~6 uops per 64 values.
__attribute__((always_inline)) inline int32_t
dot5bit_int(const uint8_t *code, size_t code_bytes, const int8_t *q_i8,
            const uint8_t *cb_u8_mem) {
  const __m512i gather =
      _mm512_load_si512(reinterpret_cast<const void *>(kGatherIdx5));
  const __m512i ctrl = _mm512_set1_epi64(kShiftCtrl5);
  const __m512i mask5 = _mm512_set1_epi8(0x1f);
  const __m512i cb =
      _mm512_load_si512(reinterpret_cast<const void *>(cb_u8_mem));

  __m512i acc = _mm512_setzero_si512();
  size_t off = 0;
  size_t qoff = 0;
  while (off < code_bytes) {
    const __m512i idx =
        unpack5bit_group(code + off, code_bytes - off, gather, ctrl, mask5);
    const __m512i c = _mm512_permutexvar_epi8(idx, cb);
    const __m512i q =
        _mm512_loadu_si512(reinterpret_cast<const void *>(q_i8 + qoff));
    acc = _mm512_dpbusd_epi32(acc, c, q);
    off += 40;
    qoff += 64;
  }
  return _mm512_reduce_add_epi32(acc);
}

/// Four candidates interleaved: 4 independent dpbusd chains, shared
/// gather/ctrl/codebook/query registers, packed reduce.
__attribute__((always_inline)) inline __m128i
dot5bit_int_batch4(const uint8_t *c0, const uint8_t *c1, const uint8_t *c2,
                   const uint8_t *c3, size_t code_bytes, const int8_t *q_i8,
                   const uint8_t *cb_u8_mem) {
  const __m512i gather =
      _mm512_load_si512(reinterpret_cast<const void *>(kGatherIdx5));
  const __m512i ctrl = _mm512_set1_epi64(kShiftCtrl5);
  const __m512i mask5 = _mm512_set1_epi8(0x1f);
  const __m512i cb =
      _mm512_load_si512(reinterpret_cast<const void *>(cb_u8_mem));

  __m512i a0 = _mm512_setzero_si512();
  __m512i a1 = _mm512_setzero_si512();
  __m512i a2 = _mm512_setzero_si512();
  __m512i a3 = _mm512_setzero_si512();

  size_t off = 0;
  size_t qoff = 0;
  while (off < code_bytes) {
    const size_t rem = code_bytes - off;
    const __m512i q =
        _mm512_loadu_si512(reinterpret_cast<const void *>(q_i8 + qoff));
    const __m512i i0 = unpack5bit_group(c0 + off, rem, gather, ctrl, mask5);
    const __m512i i1 = unpack5bit_group(c1 + off, rem, gather, ctrl, mask5);
    const __m512i i2 = unpack5bit_group(c2 + off, rem, gather, ctrl, mask5);
    const __m512i i3 = unpack5bit_group(c3 + off, rem, gather, ctrl, mask5);
    a0 = _mm512_dpbusd_epi32(a0, _mm512_permutexvar_epi8(i0, cb), q);
    a1 = _mm512_dpbusd_epi32(a1, _mm512_permutexvar_epi8(i1, cb), q);
    a2 = _mm512_dpbusd_epi32(a2, _mm512_permutexvar_epi8(i2, cb), q);
    a3 = _mm512_dpbusd_epi32(a3, _mm512_permutexvar_epi8(i3, cb), q);
    off += 40;
    qoff += 64;
  }
  return hsum4_epi32(a0, a1, a2, a3);
}

/// Generic-bits integer dot from an unpacked, zero-padded byte-index array.
__attribute__((always_inline)) inline int32_t
dot_idx_int(const uint8_t *idx_bytes, size_t n64, const int8_t *q_i8,
            const uint8_t *cb_u8_mem) {
  const __m512i cb =
      _mm512_load_si512(reinterpret_cast<const void *>(cb_u8_mem));
  __m512i acc = _mm512_setzero_si512();
  for (size_t off = 0; off < n64; off += 64) {
    const __m512i idx =
        _mm512_loadu_si512(reinterpret_cast<const void *>(idx_bytes + off));
    const __m512i c = _mm512_permutexvar_epi8(idx, cb);
    const __m512i q =
        _mm512_loadu_si512(reinterpret_cast<const void *>(q_i8 + off));
    acc = _mm512_dpbusd_epi32(acc, c, q);
  }
  return _mm512_reduce_add_epi32(acc);
}

} // namespace detail

#endif // CXL_TQ_INT_DIST

// =========================================================================
// Fused 5-bit unpack + centroid dot product (fp32 fallback path, Variant F)
// =========================================================================

inline float accumulate_5bit_packed(const float *q_rht, const uint8_t *packed,
                                    size_t n, const float *centroids) {
#if CXL_TQ_AVX512 && defined(__AVX512BW__)
  const __m512 cb0 = _mm512_loadu_ps(centroids);
  const __m512 cb1 = _mm512_loadu_ps(centroids + 16);
  const __m512i sixteen = _mm512_set1_epi32(16);
  // Lane k receives shift k*5, extracting the k-th 5-bit value from a broadcast
  // u64.
  const __m512i shifts64 =
      _mm512_set_epi64(35LL, 30LL, 25LL, 20LL, 15LL, 10LL, 5LL, 0LL);
  const __m512i mask5_64 = _mm512_set1_epi64(0x1fLL);

  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();

  size_t i = 0;
  const uint8_t *p = packed;

  // Main loop: 32 values (20 bytes) per iteration — two groups of 16.
  for (; i + 32 <= n; i += 32, p += 20) {
    uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
    std::memcpy(&w0, p, 5);
    std::memcpy(&w1, p + 5, 5);
    std::memcpy(&w2, p + 10, 5);
    std::memcpy(&w3, p + 15, 5);

    auto extract8 = [&](uint64_t w) -> __m256i {
      return _mm512_cvtepi64_epi32(_mm512_and_epi64(
          _mm512_srlv_epi64(_mm512_set1_epi64(static_cast<long long>(w)),
                            shifts64),
          mask5_64));
    };

    // First 16 values → acc0
    {
      __m512i idx32 = _mm512_inserti32x8(_mm512_castsi256_si512(extract8(w0)),
                                         extract8(w1), 1);
      __m512 c = _mm512_permutexvar_ps(idx32, cb0);
      __mmask16 hi = _mm512_cmp_epu32_mask(idx32, sixteen, _MM_CMPINT_GE);
      __m512 h = _mm512_permutexvar_ps(_mm512_sub_epi32(idx32, sixteen), cb1);
      c = _mm512_mask_blend_ps(hi, c, h);
      acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(q_rht + i), c, acc0);
    }
    // Second 16 values → acc1
    {
      __m512i idx32 = _mm512_inserti32x8(_mm512_castsi256_si512(extract8(w2)),
                                         extract8(w3), 1);
      __m512 c = _mm512_permutexvar_ps(idx32, cb0);
      __mmask16 hi = _mm512_cmp_epu32_mask(idx32, sixteen, _MM_CMPINT_GE);
      __m512 h = _mm512_permutexvar_ps(_mm512_sub_epi32(idx32, sixteen), cb1);
      c = _mm512_mask_blend_ps(hi, c, h);
      acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(q_rht + i + 16), c, acc1);
    }
  }

  // Cleanup: remaining 16 values (n % 32 == 16, e.g. n=16 or n=48 tails).
  if (i + 16 <= n) {
    uint64_t w0 = 0, w1 = 0;
    std::memcpy(&w0, p, 5);
    std::memcpy(&w1, p + 5, 5);
    auto extract8 = [&](uint64_t w) -> __m256i {
      return _mm512_cvtepi64_epi32(_mm512_and_epi64(
          _mm512_srlv_epi64(_mm512_set1_epi64(static_cast<long long>(w)),
                            shifts64),
          mask5_64));
    };
    __m512i idx32 = _mm512_inserti32x8(_mm512_castsi256_si512(extract8(w0)),
                                       extract8(w1), 1);
    __m512 c = _mm512_permutexvar_ps(idx32, cb0);
    __mmask16 hi = _mm512_cmp_epu32_mask(idx32, sixteen, _MM_CMPINT_GE);
    __m512 h = _mm512_permutexvar_ps(_mm512_sub_epi32(idx32, sixteen), cb1);
    c = _mm512_mask_blend_ps(hi, c, h);
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(q_rht + i), c, acc0);
    i += 16;
    p += 10;
  }

  float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
  for (; i < n; ++i)
    sum += q_rht[i] * centroids[unpack_one_lsb(packed, i, 5)];
  return sum;

#else
  // Scalar fused fallback: u64 extraction, 8 values per 5-byte load.
  float sum = 0.0f;
  size_t i = 0;
  const uint8_t *p = packed;
  for (; i + 8 <= n; i += 8, p += 5) {
    uint64_t w = 0;
    std::memcpy(&w, p, 5);
    sum += q_rht[i + 0] * centroids[(w >> 0) & 0x1fu];
    sum += q_rht[i + 1] * centroids[(w >> 5) & 0x1fu];
    sum += q_rht[i + 2] * centroids[(w >> 10) & 0x1fu];
    sum += q_rht[i + 3] * centroids[(w >> 15) & 0x1fu];
    sum += q_rht[i + 4] * centroids[(w >> 20) & 0x1fu];
    sum += q_rht[i + 5] * centroids[(w >> 25) & 0x1fu];
    sum += q_rht[i + 6] * centroids[(w >> 30) & 0x1fu];
    sum += q_rht[i + 7] * centroids[(w >> 35) & 0x1fu];
  }
  for (; i < n; ++i)
    sum += q_rht[i] * centroids[unpack_one_lsb(packed, i, 5)];
  return sum;
#endif
}

// Batched fp inner product: four candidates against one shared rotated query,
// one fp32 accumulator each, interleaved so the four permute+FMA chains
// overlap. This is the floating-point counterpart of dot5bit_int_batch4, used
// to compare the fp codebook decode against the integer kernel at the same
// 4-wide batching.
inline void accumulate_5bit_packed_batch4(const float *q_rht, const uint8_t *c0,
                                          const uint8_t *c1, const uint8_t *c2,
                                          const uint8_t *c3, size_t n,
                                          const float *centroids,
                                          float out[4]) {
#if CXL_TQ_AVX512 && defined(__AVX512BW__)
  const __m512 cb0 = _mm512_loadu_ps(centroids);
  const __m512 cb1 = _mm512_loadu_ps(centroids + 16);
  const __m512i sixteen = _mm512_set1_epi32(16);
  const __m512i shifts64 =
      _mm512_set_epi64(35LL, 30LL, 25LL, 20LL, 15LL, 10LL, 5LL, 0LL);
  const __m512i mask5_64 = _mm512_set1_epi64(0x1fLL);

  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps();
  __m512 acc3 = _mm512_setzero_ps();

  auto extract16 = [&](const uint8_t *p) -> __m512i {
    uint64_t wa = 0, wb = 0;
    std::memcpy(&wa, p, 5);
    std::memcpy(&wb, p + 5, 5);
    const __m256i lo = _mm512_cvtepi64_epi32(_mm512_and_epi64(
        _mm512_srlv_epi64(_mm512_set1_epi64(static_cast<long long>(wa)),
                          shifts64),
        mask5_64));
    const __m256i hi = _mm512_cvtepi64_epi32(_mm512_and_epi64(
        _mm512_srlv_epi64(_mm512_set1_epi64(static_cast<long long>(wb)),
                          shifts64),
        mask5_64));
    return _mm512_inserti32x8(_mm512_castsi256_si512(lo), hi, 1);
  };
  auto lookup = [&](const __m512i idx) -> __m512 {
    const __m512 lo = _mm512_permutexvar_ps(idx, cb0);
    const __mmask16 hm = _mm512_cmp_epu32_mask(idx, sixteen, _MM_CMPINT_GE);
    const __m512 hi =
        _mm512_permutexvar_ps(_mm512_sub_epi32(idx, sixteen), cb1);
    return _mm512_mask_blend_ps(hm, lo, hi);
  };

  size_t i = 0;
  const uint8_t *p0 = c0, *p1 = c1, *p2 = c2, *p3 = c3;
  for (; i + 16 <= n; i += 16, p0 += 10, p1 += 10, p2 += 10, p3 += 10) {
    const __m512 q = _mm512_loadu_ps(q_rht + i);
    acc0 = _mm512_fmadd_ps(q, lookup(extract16(p0)), acc0);
    acc1 = _mm512_fmadd_ps(q, lookup(extract16(p1)), acc1);
    acc2 = _mm512_fmadd_ps(q, lookup(extract16(p2)), acc2);
    acc3 = _mm512_fmadd_ps(q, lookup(extract16(p3)), acc3);
  }
  out[0] = _mm512_reduce_add_ps(acc0);
  out[1] = _mm512_reduce_add_ps(acc1);
  out[2] = _mm512_reduce_add_ps(acc2);
  out[3] = _mm512_reduce_add_ps(acc3);
  for (; i < n; ++i) {
    const float qv = q_rht[i];
    out[0] += qv * centroids[unpack_one_lsb(c0, i, 5)];
    out[1] += qv * centroids[unpack_one_lsb(c1, i, 5)];
    out[2] += qv * centroids[unpack_one_lsb(c2, i, 5)];
    out[3] += qv * centroids[unpack_one_lsb(c3, i, 5)];
  }
#else
  out[0] = accumulate_5bit_packed(q_rht, c0, n, centroids);
  out[1] = accumulate_5bit_packed(q_rht, c1, n, centroids);
  out[2] = accumulate_5bit_packed(q_rht, c2, n, centroids);
  out[3] = accumulate_5bit_packed(q_rht, c3, n, centroids);
#endif
}

// =========================================================================
// Search accumulation: q_rht[i] * centroid[index[i]] (fp32 fallback path)
// =========================================================================

inline float accumulate_ip_centroid_permute_simd(const float *q_rht,
                                                 const uint8_t *indices,
                                                 size_t n,
                                                 const float *centroids,
                                                 int levels) {
#if CXL_TQ_AVX512 && defined(__AVX512BW__)
  const __mmask16 cb_mask0 = levels >= 16
                                 ? static_cast<__mmask16>(0xffffu)
                                 : static_cast<__mmask16>((1u << levels) - 1u);

  const __m512 cb0 = _mm512_maskz_loadu_ps(cb_mask0, centroids);
  const __m512 cb1 =
      (levels > 16) ? _mm512_loadu_ps(centroids + 16) : _mm512_setzero_ps();

  const __m512i sixteen = _mm512_set1_epi32(16);

  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();

  size_t i = 0;

  for (; i + 32 <= n; i += 32) {
    __m128i idx8_0 =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(indices + i));
    __m128i idx8_1 =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(indices + i + 16));

    __m512i idx32_0 = _mm512_cvtepu8_epi32(idx8_0);
    __m512i idx32_1 = _mm512_cvtepu8_epi32(idx8_1);

    __m512 c0 = _mm512_permutexvar_ps(idx32_0, cb0);
    __m512 c1 = _mm512_permutexvar_ps(idx32_1, cb0);

    if (levels > 16) {
      __mmask16 hi0 = _mm512_cmp_epu32_mask(idx32_0, sixteen, _MM_CMPINT_GE);
      __mmask16 hi1 = _mm512_cmp_epu32_mask(idx32_1, sixteen, _MM_CMPINT_GE);

      __m512i idx_hi0 = _mm512_sub_epi32(idx32_0, sixteen);
      __m512i idx_hi1 = _mm512_sub_epi32(idx32_1, sixteen);

      __m512 h0 = _mm512_permutexvar_ps(idx_hi0, cb1);
      __m512 h1 = _mm512_permutexvar_ps(idx_hi1, cb1);

      c0 = _mm512_mask_blend_ps(hi0, c0, h0);
      c1 = _mm512_mask_blend_ps(hi1, c1, h1);
    }

    __m512 q0 = _mm512_loadu_ps(q_rht + i);
    __m512 q1 = _mm512_loadu_ps(q_rht + i + 16);

    acc0 = _mm512_fmadd_ps(q0, c0, acc0);
    acc1 = _mm512_fmadd_ps(q1, c1, acc1);
  }

  acc0 = _mm512_add_ps(acc0, acc1);

  for (; i + 16 <= n; i += 16) {
    __m128i idx8 =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(indices + i));
    __m512i idx32 = _mm512_cvtepu8_epi32(idx8);

    __m512 c = _mm512_permutexvar_ps(idx32, cb0);

    if (levels > 16) {
      __mmask16 hi = _mm512_cmp_epu32_mask(idx32, sixteen, _MM_CMPINT_GE);

      __m512i idx_hi = _mm512_sub_epi32(idx32, sixteen);
      __m512 h = _mm512_permutexvar_ps(idx_hi, cb1);

      c = _mm512_mask_blend_ps(hi, c, h);
    }

    __m512 q = _mm512_loadu_ps(q_rht + i);
    acc0 = _mm512_fmadd_ps(q, c, acc0);
  }

  float sum = _mm512_reduce_add_ps(acc0);

  for (; i < n; ++i) {
    sum += q_rht[i] * centroids[indices[i]];
  }

  return sum;
#else
  float sum = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    sum += q_rht[i] * centroids[indices[i]];
  }
  return sum;
#endif
}

} // namespace cxl_vector::turboquant
