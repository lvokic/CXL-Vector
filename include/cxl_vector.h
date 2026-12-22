#pragma once

// SearchParams controls K, width and threads. Both engines select at most
// ceil(1.2 * K) records for refinement, without patience-based early stopping.
//
// Example
//   auto index = cxl_vector::Index::load_hnsw("sift.cxl_hnsw", 128);
//   auto result = index.search(queries, nq, {.k = 10, .search_width = 64});
//
// One live Index owns the process pool. Calls from different threads queue
// at batch boundaries. Join all callers before moving or destroying an Index.

#include "cxl_vector_types.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace cxl_vector {

namespace hnsw {
template <class Distance> class Index;
}
namespace nsg {
class Index;
}

struct SearchResult {
  std::size_t nq{0};
  std::size_t k{0};
  std::vector<std::int64_t> labels; // nq * k, row-major
  std::vector<float> distances;     // nq * k for HNSW; empty for NSG
  std::int64_t label(std::size_t q, std::size_t i) const {
    return labels[q * k + i];
  }
};

template <typename T>
concept VectorElement =
    std::is_same_v<T, float> || std::is_same_v<T, std::uint8_t>;

class Index {
public:
  Index(Index &&) noexcept;
  Index &operator=(Index &&) noexcept;
  Index(const Index &) = delete;
  Index &operator=(const Index &) = delete;

  ~Index();

  // Load a persisted CXL-HNSW runtime index written by save().
  static Index load_hnsw(const std::string &path, std::size_t dim,
                         Metric metric = Metric::L2);

  // Load a persisted CXL-NSG SQ8 layout (as written by save()).
  static Index load_nsg(const std::string &layout_path,
                        Metric metric = Metric::L2);

  void save(const std::string &path) const;

  // Row-major input. Supply nq*k labels, and optionally nq*k distances
  // and nq service times. Buffers remain owned by the caller.
  template <VectorElement T>
  void search_into(const T *queries, std::size_t nq, const SearchParams &params,
                   std::int64_t *labels, float *distances = nullptr,
                   std::uint64_t *latency_us = nullptr) const;

  template <VectorElement T>
  SearchResult search(const T *queries, std::size_t nq,
                      const SearchParams &params = {}) const {
    validate_search<T>(nq, params);
    SearchResult result;
    result.nq = nq;
    result.k = params.k;
    result.labels.resize(nq * params.k);
    if (backend_ == Backend::HNSW)
      result.distances.resize(nq * params.k);
    search_into(queries, nq, params, result.labels.data(),
                result.distances.empty() ? nullptr : result.distances.data());
    return result;
  }

  bool is_uint8() const;
  NumaNodes numa_nodes() const;
  Backend backend() const noexcept { return backend_; }
  Metric metric() const noexcept { return metric_; }
  std::size_t dim() const noexcept { return dim_; }
  std::size_t size() const noexcept;

private:
  friend class Converter;
  friend class Builder;
  struct Impl;
  Index(Backend backend, Metric metric, std::size_t dim);
  void attach(std::unique_ptr<hnsw::Index<float>> graph);
  void attach(std::unique_ptr<hnsw::Index<int>> graph);
  void attach(std::unique_ptr<nsg::Index> graph);

  template <VectorElement T>
  void validate_search(std::size_t nq, const SearchParams &params) const {
    if (is_uint8() != std::is_same_v<T, uint8_t>)
      throw std::invalid_argument("Query dtype does not match index");
    if (params.k == 0 || params.threads < 0 ||
        params.effective_width() > UINT32_MAX || nq > SIZE_MAX / params.k ||
        !dim_ || nq > SIZE_MAX / dim_)
      throw std::invalid_argument(
          "Invalid search shape, width or thread count");
  }

  std::unique_ptr<Impl> impl_;
  Backend backend_;
  Metric metric_;
  std::size_t dim_;
};

} // namespace cxl_vector
