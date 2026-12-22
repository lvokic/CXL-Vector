#pragma once

#include "memory/aligned_vector.h"
#include "distance/quantizer.h"
#include "distance/turboquant/codebook.h"
#include "distance/turboquant/distance.h"

namespace cxl_vector::turboquant {

/// Decode both fp32 halves of an 8-byte meta word.
__attribute__((always_inline)) inline void decode_meta2(const void *meta,
                                                        float &a, float &b) {
  const float *m = static_cast<const float *>(meta);
  a = m[0];
  b = m[1];
}

// Format v3 stores the vector norm and inner product scale as two floats.
inline constexpr size_t kMetaStride = 8;

// Randomized Hadamard transform with Lloyd-Max centroids and 1-5 bit codes.
class TurboQuantQuantizer final : public quantizer::IQuantizer {
public:
  // Codes store exactly `dim` quantized coordinates: the RHT runs over the
  // binary block decomposition of dim (rht_transform_blocks), so no
  // power-of-two padding is materialized.
  TurboQuantQuantizer(size_t dim, int pq_bits = 5, uint64_t seed = 42)
      : dim_(dim), n_(dim), n64_((n_ + 63) & ~static_cast<size_t>(63)),
        pq_bits_(pq_bits), seed_(static_cast<uint32_t>(seed)), signs_(n_) {
    if (pq_bits < 1 || pq_bits > 5) {
      throw std::invalid_argument("pq_bits must be 1-5");
    }

    if (!dim)
      throw std::invalid_argument("TurboQuant dimension must be positive");
    n_levels_ = 1 << pq_bits;
    centroids_ = get_codebook(pq_bits);
    if (!centroids_) {
      throw std::invalid_argument("invalid codebook");
    }

    for (size_t i = 0; i < n_; ++i) {
      signs_[i] = static_cast<float>(rht_sign(seed_, static_cast<int>(i)));
    }

    for (int k = 0; k < n_levels_ - 1; ++k) {
      thresholds_[k] = 0.5f * (centroids_[k] + centroids_[k + 1]);
    }

    code_bytes_ = turboquant::code_stride(n_, pq_bits_);

    // Integer-path codebook: int8-quantized centroids, biased to uint8 so
    // they can be the unsigned operand of vpdpbusd.
    const float cb_max = centroids_[n_levels_ - 1];
    inv_cb_scale_ = cb_max / 127.0f; // == 1 / sc
    const float sc = 127.0f / cb_max;
    for (int c = 0; c < 64; ++c) {
      int v = 0;
      if (c < n_levels_) {
        v = static_cast<int>(std::lrint(centroids_[c] * sc));
        v = std::min(127, std::max(-127, v));
      }
      cb_u8_[c] = static_cast<uint8_t>(v + 128);
    }

#if CXL_TQ_INT_DIST
    int_path_ = true;
#else
    int_path_ = false;
#endif
  }

  quantizer::QuantizerKind kind() const override {
    return quantizer::QuantizerKind::TurboQuant;
  }

  size_t dim() const override { return dim_; }

  size_t meta_stride() const override { return kMetaStride; }

  size_t code_stride() const override { return code_bytes_; }

  const char *label() const override { return "turboquant"; }

  void encode(const float *vec, void *meta_out, void *code_out) const override;

  size_t query_state_bytes() const override;

  void prepare_query(const float *query, void *state) const override;

  float compute_distance(const void *meta, const void *code,
                         const void *state) const override;

  /// Batched distances for strided storage. Same results as calling
  /// compute_distance() per id, but processes candidates 4 at a time on the
  /// integer path (interleaved dpbusd chains; overlaps CXL/DRAM misses).
  /// Intended for consume_level0-style callers holding a pending id chunk.
  void compute_distance_batch_strided(const char *meta_segment,
                                      size_t meta_stride,
                                      const char *code_segment,
                                      size_t code_stride, const uint32_t *ids,
                                      uint32_t count, const void *state,
                                      float *dist_out) const;

  bool integer_path_active() const { return int_path_; }

private:
  size_t dim_;
  size_t n_;
  size_t n64_; // n_ rounded up to a multiple of 64 (q_i8 padding)
  int pq_bits_;
  int n_levels_;
  uint32_t seed_;
  const float *centroids_;
  size_t code_bytes_;
  float inv_cb_scale_; // cb_max / 127
  bool int_path_;

  AlignedVector<float> signs_;

  // thresholds[k] = midpoint(centroids[k], centroids[k + 1]).
  alignas(64) float thresholds_[31]{};

  // Biased-uint8 codebook for the integer path; entries >= n_levels are
  // the bias value (== centroid 0.0) and are only ever hit by tail garbage
  // that multiplies a zero-padded query byte.
  alignas(64) uint8_t cb_u8_[64]{};

  // Query state layout (all offsets 64-byte friendly):
  //   [ 0]  float   q_norm2
  //   [ 4]  float   recon       (= sq * cb_max / 127; int path)
  //   [ 8]  int32   corr        (= 128 * sum(q_i8);   int path)
  //   [64]  int8    q_i8[n64]   (zero padded; int path)
  //   [64+n64] float q_rht[n]   (fp32 fallback path)
  struct StateLayout {
    static constexpr size_t align_up(size_t x, size_t a = 64) {
      return (x + a - 1) & ~(a - 1);
    }

    size_t q_i8_off() const { return 64; }
    size_t rht_off() const { return 64 + n64; }
    size_t total() const { return align_up(rht_off() + sizeof(float) * n); }

    float *q_n2(void *s) const { return reinterpret_cast<float *>(s); }
    const float *q_n2(const void *s) const {
      return reinterpret_cast<const float *>(s);
    }

    float *recon(void *s) const {
      return reinterpret_cast<float *>(static_cast<char *>(s) + 4);
    }
    const float *recon(const void *s) const {
      return reinterpret_cast<const float *>(static_cast<const char *>(s) + 4);
    }

    int32_t *corr(void *s) const {
      return reinterpret_cast<int32_t *>(static_cast<char *>(s) + 8);
    }
    const int32_t *corr(const void *s) const {
      return reinterpret_cast<const int32_t *>(static_cast<const char *>(s) +
                                               8);
    }

    int8_t *q_i8(void *s) const {
      return reinterpret_cast<int8_t *>(static_cast<char *>(s) + q_i8_off());
    }
    const int8_t *q_i8(const void *s) const {
      return reinterpret_cast<const int8_t *>(static_cast<const char *>(s) +
                                              q_i8_off());
    }

    float *rht(void *s) const {
      return reinterpret_cast<float *>(static_cast<char *>(s) + rht_off());
    }
    const float *rht(const void *s) const {
      return reinterpret_cast<const float *>(static_cast<const char *>(s) +
                                             rht_off());
    }

    size_t n;
    size_t n64;
    int levels;
  };

  StateLayout layout() const { return StateLayout{n_, n64_, n_levels_}; }

  // fp32 fallback inner product (Variant F path).
  float ip_scaled_fp32(const uint8_t *packed, const float *q_rht) const;

#if CXL_TQ_INT_DIST
  // Integer-path inner product for the generic-bits (1-4) case.
  int32_t dot_int_generic(const uint8_t *packed, const int8_t *q_i8) const;
#endif
};

// -------------------------------------------------------------------------
// encode
// -------------------------------------------------------------------------
inline void TurboQuantQuantizer::encode(const float *vec, void *meta_out,
                                        void *code_out) const {
  float norm2 = dot_self_f32_simd(vec, dim_);
  float vec_norm = std::sqrt(norm2);

  float inv_vn = (vec_norm > 1e-12f) ? (1.0f / vec_norm) : 0.0f;

  // thread_local scratch: encode used to heap-allocate two vectors per call.
  thread_local AlignedVector<float> tls_y;
  thread_local AlignedVector<uint8_t> tls_idx;
  if (tls_y.size() < n_)
    tls_y.resize(n_);
  if (tls_idx.size() < n_)
    tls_idx.resize(n_);

  copy_scale_zero_simd(vec, dim_, n_, inv_vn, tls_y.data());

  rht_transform_blocks(tls_y.data(), n_, signs_.data());

  float max_abs = max_abs_f32_simd(tls_y.data(), n_);
  if (max_abs < 1e-10f)
    max_abs = 1.0f;
  const float outer_centroid = centroids_[n_levels_ - 1];
  const float inv_std = outer_centroid / max_abs;
  quantize_by_thresholds_simd(tls_y.data(), n_, inv_std, thresholds_,
                              n_levels_ - 1, tls_idx.data());
  uint8_t *code = static_cast<uint8_t *>(code_out);
  pack_lsb_fast(tls_idx.data(), n_, pq_bits_, code);

  // Meta v3: fp32 {vec_norm, ip_scale = vec_norm / inv_std}. fp16 norms cost
  // 2-3% relative error on near-neighbor distances (q²+v²-2ip cancellation).
  const float ip_scale = vec_norm / inv_std; // == vec_norm * max_abs / outer
  float *meta = static_cast<float *>(meta_out);
  meta[0] = vec_norm;
  meta[1] = ip_scale;
}

// -------------------------------------------------------------------------
// query_state_bytes
// -------------------------------------------------------------------------
inline size_t TurboQuantQuantizer::query_state_bytes() const {
  return layout().total();
}

// -------------------------------------------------------------------------
// prepare_query
// -------------------------------------------------------------------------
inline void TurboQuantQuantizer::prepare_query(const float *query,
                                               void *state) const {
  const StateLayout L = layout();
  *L.q_n2(state) = dot_self_f32_simd(query, dim_);

  float *q_rht = L.rht(state);
  copy_zero_simd(query, dim_, n_, q_rht);
  rht_transform_blocks(q_rht, n_, signs_.data());

  *L.recon(state) = 0.0f;
  *L.corr(state) = 0;

#if CXL_TQ_INT_DIST
  if (int_path_) {
    int8_t *q_i8 = L.q_i8(state);
    const float qmax = max_abs_f32_simd(q_rht, n_);
    const float sq = (qmax > 1e-20f) ? (qmax / 127.0f) : 1.0f;
    const float inv_sq = 1.0f / sq;

    int64_t q_sum = 0;
    size_t i = 0;
    const __m512 inv = _mm512_set1_ps(inv_sq);
    __m512i sum_acc = _mm512_setzero_si512();
    for (; i + 16 <= n_; i += 16) {
      const __m512 f = _mm512_mul_ps(_mm512_loadu_ps(q_rht + i), inv);
      const __m512i v = _mm512_cvtps_epi32(f); // round-to-nearest
      sum_acc = _mm512_add_epi32(sum_acc, v);
      const __m128i b = _mm512_cvtsepi32_epi8(v); // saturating pack
      _mm_storeu_si128(reinterpret_cast<__m128i *>(q_i8 + i), b);
    }
    q_sum += _mm512_reduce_add_epi32(sum_acc);
    for (; i < n_; ++i) { // n_ < 16 (tiny dims)
      const int v = static_cast<int>(std::lrintf(q_rht[i] * inv_sq));
      const int c = std::min(127, std::max(-127, v));
      q_i8[i] = static_cast<int8_t>(c);
      q_sum += c;
    }
    if (n64_ > n_) {
      std::memset(q_i8 + n_, 0, n64_ - n_); // zero pad => tail is free
    }

    *L.recon(state) = sq * inv_cb_scale_;
    *L.corr(state) = static_cast<int32_t>(128 * q_sum);
  }
#endif
}

// -------------------------------------------------------------------------
// fp32 fallback inner product (Variant F)
// -------------------------------------------------------------------------
inline float TurboQuantQuantizer::ip_scaled_fp32(const uint8_t *packed,
                                                 const float *q_rht) const {
  if (pq_bits_ == 5) {
    return accumulate_5bit_packed(q_rht, packed, n_, centroids_);
  }
  alignas(64) uint8_t indices_stack[4096];
  uint8_t *indices = indices_stack;
  if (n_ > sizeof(indices_stack)) {
    thread_local AlignedVector<uint8_t> tls_indices;
    if (tls_indices.size() < n_)
      tls_indices.resize(n_);
    indices = tls_indices.data();
  }
  unpack_lsb_fast(packed, n_, pq_bits_, indices);
  return accumulate_ip_centroid_permute_simd(q_rht, indices, n_, centroids_,
                                             n_levels_);
}

#if CXL_TQ_INT_DIST
// -------------------------------------------------------------------------
// integer inner product, generic bits (1-4): unpack to bytes, then
// vpermb codebook lookup + dpbusd over 64-byte chunks.
// -------------------------------------------------------------------------
inline int32_t TurboQuantQuantizer::dot_int_generic(const uint8_t *packed,
                                                    const int8_t *q_i8) const {
  thread_local AlignedVector<uint8_t> tls_idx;
  if (tls_idx.size() < n64_)
    tls_idx.resize(n64_);
  unpack_lsb_fast(packed, n_, pq_bits_, tls_idx.data());
  if (n64_ > n_) {
    std::memset(tls_idx.data() + n_, 0, n64_ - n_);
  }
  return detail::dot_idx_int(tls_idx.data(), n64_, q_i8, cb_u8_);
}
#endif

// -------------------------------------------------------------------------
// compute_distance
// -------------------------------------------------------------------------
inline float TurboQuantQuantizer::compute_distance(const void *meta,
                                                   const void *code,
                                                   const void *state) const {
  const StateLayout L = layout();

  float vec_norm, ip_scale;
  decode_meta2(meta, vec_norm, ip_scale);

  const uint8_t *packed = static_cast<const uint8_t *>(code);

  float ip_scaled;
#if CXL_TQ_INT_DIST
  if (int_path_) {
    const int8_t *q_i8 = L.q_i8(state);
    const int32_t dot =
        (pq_bits_ == 5) ? detail::dot5bit_int(packed, code_bytes_, q_i8, cb_u8_)
                        : dot_int_generic(packed, q_i8);
    ip_scaled = static_cast<float>(dot - *L.corr(state)) * (*L.recon(state));
  } else
#endif
  {
    ip_scaled = ip_scaled_fp32(packed, L.rht(state));
  }

  // ip_scaled ~ inv_std * <q, x_unit>;  ip_scale == vec_norm / inv_std.
  const float total_ip = ip_scaled * ip_scale;

  const float q_norm2 = *L.q_n2(state);
  const float x_norm2 = vec_norm * vec_norm;

  const float l2_sq = q_norm2 + x_norm2 - 2.0f * total_ip;

  return std::max(0.0f, l2_sq);
}

// -------------------------------------------------------------------------
// compute_distance_batch_strided
// -------------------------------------------------------------------------
inline void TurboQuantQuantizer::compute_distance_batch_strided(
    const char *meta_segment, size_t meta_stride, const char *code_segment,
    size_t code_stride, const uint32_t *ids, uint32_t count, const void *state,
    float *dist_out) const {
  const StateLayout L = layout();
  const float q_norm2 = *L.q_n2(state);

  const auto meta_ptr = [&](uint32_t j) -> const void * {
    return meta_segment + static_cast<size_t>(ids[j]) * meta_stride;
  };
  const auto code_ptr = [&](uint32_t j) -> const uint8_t * {
    return reinterpret_cast<const uint8_t *>(
        code_segment + static_cast<size_t>(ids[j]) * code_stride);
  };

#if CXL_TQ_INT_DIST
  if (int_path_ && pq_bits_ == 5) {
    const int8_t *q_i8 = L.q_i8(state);
    const float recon = *L.recon(state);
    const int32_t corr = *L.corr(state);

    uint32_t j = 0;
    for (; j + 4 <= count; j += 4) {
      const __m128i dots4 = detail::dot5bit_int_batch4(
          code_ptr(j), code_ptr(j + 1), code_ptr(j + 2), code_ptr(j + 3),
          code_bytes_, q_i8, cb_u8_);
      alignas(16) int32_t d[4];
      _mm_store_si128(reinterpret_cast<__m128i *>(d), dots4);
      for (uint32_t lane = 0; lane < 4; ++lane) {
        float vec_norm, ip_scale;
        decode_meta2(meta_ptr(j + lane), vec_norm, ip_scale);
        const float ip_scaled = static_cast<float>(d[lane] - corr) * recon;
        const float l2 =
            q_norm2 + vec_norm * vec_norm - 2.0f * ip_scaled * ip_scale;
        dist_out[j + lane] = std::max(0.0f, l2);
      }
    }
    for (; j < count; ++j) {
      float vec_norm, ip_scale;
      decode_meta2(meta_ptr(j), vec_norm, ip_scale);
      const int32_t dot =
          detail::dot5bit_int(code_ptr(j), code_bytes_, q_i8, cb_u8_);
      const float ip_scaled = static_cast<float>(dot - corr) * recon;
      const float l2 =
          q_norm2 + vec_norm * vec_norm - 2.0f * ip_scaled * ip_scale;
      dist_out[j] = std::max(0.0f, l2);
    }
    return;
  }
#endif

  // fp fallback. For 5-bit, score four candidates at a time with interleaved
  // accumulators (the fp counterpart of the integer batch-4 path), so a cost
  // comparison against the integer kernel is iso-batched rather than pitting a
  // 4-wide integer kernel against a one-at-a-time fp decode.
  if (pq_bits_ == 5) {
    const float *q_rht = L.rht(state);
    uint32_t j = 0;
    for (; j + 4 <= count; j += 4) {
      float ips[4];
      accumulate_5bit_packed_batch4(q_rht, code_ptr(j), code_ptr(j + 1),
                                    code_ptr(j + 2), code_ptr(j + 3), n_,
                                    centroids_, ips);
      for (uint32_t lane = 0; lane < 4; ++lane) {
        float vec_norm, ip_scale;
        decode_meta2(meta_ptr(j + lane), vec_norm, ip_scale);
        const float total_ip = ips[lane] * ip_scale;
        const float l2 = q_norm2 + vec_norm * vec_norm - 2.0f * total_ip;
        dist_out[j + lane] = std::max(0.0f, l2);
      }
    }
    for (; j < count; ++j)
      dist_out[j] = compute_distance(meta_ptr(j), code_ptr(j), state);
    return;
  }

  for (uint32_t j = 0; j < count; ++j) {
    dist_out[j] = compute_distance(meta_ptr(j), code_ptr(j), state);
  }
}

} // namespace cxl_vector::turboquant
