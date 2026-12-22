#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace cxl_vector::quantizer {

// Low-level quantizer interface. Graph search uses sq8::BatchScorer directly.
enum class QuantizerKind : uint8_t {
  SQ8 = 0,
  TurboQuant = 1,
};

// Encoders write metadata and codes to separate, strided segments.
class IQuantizer {
public:
  virtual ~IQuantizer() = default;

  virtual QuantizerKind kind() const = 0;
  virtual size_t dim() const = 0;

  // --- Storage layout ---
  virtual size_t meta_stride() const = 0; // bytes per-vector metadata
  virtual size_t code_stride() const = 0; // bytes per-vector compressed code

  // --- Encode ---
  virtual void encode(const float *vec, void *meta_out,
                      void *code_out) const = 0;

  // --- Query state ---
  // Returns the number of bytes needed for a per-query state buffer.
  // The caller allocates an aligned buffer and passes it to prepare_query.
  virtual size_t query_state_bytes() const = 0;

  // Fill `state` (size >= query_state_bytes()) with the quantizer-specific
  // representation of the query.  The same state pointer is passed to
  // compute_distance for each candidate.
  virtual void prepare_query(const float *query, void *state) const = 0;

  // --- Distance ---
  // Approximate L2 distance between the stored vector (meta, code) and the
  // prepared query (state).  The state must have been produced by
  // prepare_query on the same quantizer instance.
  virtual float compute_distance(const void *meta, const void *code,
                                 const void *state) const = 0;

  // --- Human-readable label ---
  virtual const char *label() const = 0;
};

} // namespace cxl_vector::quantizer
