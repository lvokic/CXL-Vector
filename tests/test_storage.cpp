#include "hnsw/storage.h"
#include "distance/quantizer.h"
#include "distance/turboquant/quantizer.h"
// Keep SQ8 first here and SQ4 first in test_simd.cpp.
#include "distance/sq8/distance.h"
#include "distance/sq4/distance.h"

#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
constexpr size_t dim = 128;
using cxl_vector::DataType;

template <typename T>
void check_storage(const std::array<T, dim> &values, DataType encoding,
                   bool force_dram, bool expect_cxl) {
  // The local allocator tests routing without requiring NUMA hardware.
  cxl_vector::CxlAllocator allocator;
  cxl_vector::hnsw::Storage storage;
  cxl_vector::hnsw::Storage::Config config{2,  dim, dim * sizeof(T),
                                           32, 16,  encoding};
  config.placement.vec_in_dram = force_dram;
  storage.init(config, &allocator);
  storage.setVector(1, values.data());
  if (storage.isVectorInCxl() != expect_cxl ||
      std::memcmp(storage.getVector(1), values.data(), config.data_size) != 0)
    throw std::runtime_error("Unexpected raw vector placement or contents");

  if (encoding == DataType::UInt8 &&
      (!storage.hasSQ8Storage() ||
       std::memcmp(storage.getSQ8CodeBase(1), values.data(), dim) != 0))
    throw std::runtime_error("Byte codes must preserve all input bytes");
}

void check_upper_layers() {
  cxl_vector::CxlAllocator allocator;
  cxl_vector::hnsw::Storage storage;
  storage.init({3, dim, dim * sizeof(float), 32, 16, DataType::Float32},
               &allocator);
  if (!storage.allocateUpperLinksArena(storage.upperLinksBytesForLevel(2)) ||
      !storage.allocUpperLinks(0, 2))
    throw std::runtime_error("Cannot allocate two HNSW layers");
  const uint32_t neighbors[] = {1, 2};
  storage.setUpperNeighbors(0, 1, neighbors, 2);
  storage.setUpperNeighbors(0, 2, neighbors + 1, 1);
  const auto first = storage.getUpperNeighborSpan(0, 1);
  const auto second = storage.getUpperNeighborSpan(0, 2);
  if (first.count != 2 || first.ptr[0] != 1 || second.count != 1 ||
      second.ptr[0] != 2)
    throw std::runtime_error("HNSW read the wrong upper layer");
}

void check_sq4(const float *values) {
  float meta[4];
  std::array<uint8_t, cxl_vector::sq4::code_stride(dim)> code;
  cxl_vector::sq4::encode_vector(values, dim, meta, code.data());
  cxl_vector::QuantizedQuery query(dim);
  query.prepare(values, dim);
  auto distance = [&](bool vnni) {
    return cxl_vector::sq4::distance(cxl_vector::Metric::L2, query, meta,
                                     code.data(), dim, vnni);
  };
  const float scalar = distance(false);
  if (!std::isfinite(scalar) || distance(true) != scalar)
    throw std::runtime_error("SQ4 scalar and VNNI scores differ");
}

void check_sq4_fallback() {
  using namespace cxl_vector;
  constexpr auto ip = Metric::IP;
  for (size_t n : {dim, sq4::kMaxPreloadedDim + 1}) {
    std::vector<float> values(n, 1.f);
    std::vector<uint8_t> code(sq4::code_stride(n));
    float meta[4];
    sq4::encode_vector(values.data(), n, meta, code.data());
    QuantizedQuery q(n);
    q.prepare(values.data(), n);
    for (bool enable : {false, true}) {
      auto preloaded = sq4::make_preloaded_query(ip, enable, q, n);
      const float score =
          sq4::preloaded_distance(q, meta, code.data(), n, preloaded);
      if (score != 1.f - n)
        throw std::runtime_error("SQ4 lost the inner product metric");
    }
  }
}

void check_turboquant(const float *values) {
  for (int bits : {-1, 0, 6, 32}) {
    try {
      cxl_vector::turboquant::TurboQuantQuantizer invalid(dim, bits);
      throw std::runtime_error("TurboQuant accepted an invalid bit count");
    } catch (const std::invalid_argument &) {
    }
  }
  cxl_vector::turboquant::TurboQuantQuantizer quantizer(dim);
  const cxl_vector::quantizer::IQuantizer &q = quantizer;
  std::vector<uint8_t> meta(q.meta_stride()), code(q.code_stride());
  std::vector<uint8_t> state(q.query_state_bytes());
  q.encode(values, meta.data(), code.data());
  q.prepare_query(values, state.data());
  const float near = q.compute_distance(meta.data(), code.data(), state.data());
  std::array<float, dim> zero{};
  q.prepare_query(zero.data(), state.data());
  const float far = q.compute_distance(meta.data(), code.data(), state.data());
  if (!(std::isfinite(near) && std::isfinite(far) && near < far))
    throw std::runtime_error(
        "TurboQuant failed to rank the matching vector first");
}
} // namespace

int main() {
  std::array<uint8_t, dim> bytes;
  std::array<float, dim> floats;
  for (size_t i = 0; i < dim; ++i) {
    bytes[i] = static_cast<uint8_t>(i * 37);
    floats[i] = bytes[i] / 16.0f;
  }
  check_storage(floats, DataType::Float32, false, true);
  check_storage(floats, DataType::Float32, true, false);
  check_storage(bytes, DataType::UInt8, false, false);
  check_upper_layers();
  check_sq4(floats.data());
  check_sq4_fallback();
  check_turboquant(floats.data());
}
