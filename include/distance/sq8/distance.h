#pragma once

#include "distance/exact/uint8.h"
#include "distance/quantized_query.h"

#include <stdexcept>

namespace cxl_vector::sq8 {

// Bind the ISA and strides once per search batch. Both graph backends call
// the same scorer for an entire span of neighbors, including the last 1-3.
class BatchScorer {
public:
  BatchScorer(const char *meta, size_t meta_stride, const char *codes,
              size_t code_stride, size_t dim, Metric metric, bool vectors_u8)
      : meta_(meta), codes_(codes), meta_stride_(meta_stride),
        code_stride_(code_stride), dim_(dim), metric_(metric),
        vectors_u8_(vectors_u8), score_(select(simd::byte_kernel(), dim)) {
    if (vectors_u8 && metric != Metric::L2)
      throw std::invalid_argument("UInt8 vectors require L2");
  }

  void prepare(QuantizedQuery &query, const void *data) const {
    if (vectors_u8_)
      query.prepare(static_cast<const uint8_t *>(data), dim_);
    else
      query.prepare(static_cast<const float *>(data), dim_);
  }

  void operator()(const QuantizedQuery &query, const uint32_t *ids,
                  uint32_t count, float *out) const {
    score_(*this, query, ids, count, out);
  }

  void prefetch(uint32_t id) const {
    _mm_prefetch(metadata(id), _MM_HINT_T0);
    const char *addr = code(id);
    if (code_stride_ == 128) {
      _mm_prefetch(addr, _MM_HINT_T1);
      _mm_prefetch(addr + 64, _MM_HINT_T1);
      return;
    }
    for (size_t offset = 0; offset < code_stride_; offset += 64)
      _mm_prefetch(addr + offset, _MM_HINT_T1);
  }

private:
  const char *metadata(uint32_t id) const { return meta_ + id * meta_stride_; }
  const char *code(uint32_t id) const { return codes_ + id * code_stride_; }

  using Kernel = simd::ByteKernel;
  using Score = void (*)(const BatchScorer &, const QuantizedQuery &,
                         const uint32_t *, uint32_t, float *);

  static Score select(Kernel kernel, size_t dim) {
    switch (kernel) {
    case Kernel::AVX512VNNI:
      // Two full cache lines need no masked tail or dimension loop.
      return dim == 128 ? vnni<128> : vnni<0>;
    case Kernel::AVXVNNI:
      return score<Kernel::AVXVNNI>;
    case Kernel::AVX512BW:
      return score<Kernel::AVX512BW>;
    case Kernel::AVX2:
      return score<Kernel::AVX2>;
    default:
      return score<Kernel::Scalar>;
    }
  }

  template <size_t Dim>
  CXL_VECTOR_VNNI static void
  vnni(const BatchScorer &self, const QuantizedQuery &ctx, const uint32_t *ids,
       uint32_t count, float *out) {
    score<Kernel::AVX512VNNI, Dim>(self, ctx, ids, count, out);
  }

  template <Kernel K, size_t Dim = 0>
  __attribute__((always_inline)) static inline void
  score(const BatchScorer &self, const QuantizedQuery &ctx, const uint32_t *ids,
        uint32_t count, float *out) {
    const size_t dim = Dim ? Dim : self.dim_;
    const auto *q = ctx.codes.data();
    // Above this dimension an FP32 norm may lose integer precision.
    // Compute uint8 L2 from differences to keep nearby points distinct.
    constexpr size_t max_exact_norm_dim = (1u << 24) / (255 * 255);
    if (self.vectors_u8_ && dim > max_exact_norm_dim) {
      for (uint32_t i = 0; i < count; ++i)
        out[i] = exact::detail::raw_l2<true, K>(
            reinterpret_cast<const uint8_t *>(q),
            reinterpret_cast<const uint8_t *>(self.code(ids[i])), dim);
      return;
    }
    uint32_t i = 0;
    for (; count - i >= 4; i += 4)
      rows<4, K>(self, ctx, q, dim, ids + i, out + i);
    for (; i < count; ++i)
      rows<1, K>(self, ctx, q, dim, ids + i, out + i);
  }

  template <size_t Rows, Kernel K>
  __attribute__((always_inline)) static inline void
  rows(const BatchScorer &self, const QuantizedQuery &ctx, const int8_t *q,
       size_t dim, const uint32_t *ids, float *out) {
    const uint8_t *codes[Rows];
    const float *meta[Rows];
    int32_t dots[Rows];
    for (size_t r = 0; r < Rows; ++r) {
      codes[r] = reinterpret_cast<const uint8_t *>(self.code(ids[r]));
      meta[r] = reinterpret_cast<const float *>(self.metadata(ids[r]));
    }
    if constexpr (K == Kernel::AVX512VNNI)
      simd::dot_vnni<Rows>(codes, q, dim, dots);
    else
      simd::dot_fallback<Rows>(K, codes, q, dim, dots);

    for (size_t r = 0; r < Rows; ++r) {
      if (self.vectors_u8_)
        out[r] = ctx.norm2 + meta[r][2] - 2.f * static_cast<float>(dots[r]);
      else
        out[r] = ctx.distance(self.metric_, meta[r], dots[r]);
    }
  }

  const char *meta_, *codes_;
  size_t meta_stride_, code_stride_, dim_;
  Metric metric_;
  bool vectors_u8_;
  Score score_;
};

} // namespace cxl_vector::sq8
