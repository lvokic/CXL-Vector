#pragma once

#include "cxl_vector_types.h"
#include "hnsw/persistence.h"
#include "hnsw/storage.h"
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace cxl_vector::hnsw {

template <typename T> class GraphAdapter;

// Compact HNSW graph. The distance type selects FP32 or byte vectors.
template <typename dist_t> class Index {
  static_assert(std::is_same_v<dist_t, float> || std::is_same_v<dist_t, int>);

public:
  using Scalar =
      std::conditional_t<std::is_same_v<dist_t, int>, uint8_t, float>;

  Index(const IndexFile &file, std::unique_ptr<CxlAllocator> allocator);
  Index(const std::string &path, size_t dim, Metric metric)
      : Index(IndexFile(path, dim, metric), nullptr) {}
  NumaNodes numa_nodes() const { return storage_.getAllocator()->nodes(); }
  void save(const std::string &path) const;
  void checkIntegrity() const;

  size_t size() const { return storage_.getLevel0NodeCount(); }
  size_t dim() const { return storage_.getDim(); }
  Metric metric() const { return metric_; }
  tableint getEntryPoint() const { return entry_; }
  labeltype getExternalLabel(tableint id) const {
    return storage_.getLabel(id);
  }
  bool isMarkedDeleted(tableint id) const { return storage_.isDeleted(id); }
  size_t getDeletedCount() const { return storage_.numDeleted(); }

  void search_into(const Scalar *queries, size_t count, size_t k, size_t width,
                   int64_t *labels, float *distances = nullptr,
                   uint64_t *latency_us = nullptr) const;

private:
  friend class GraphAdapter<dist_t>;
  template <typename> friend class IndexEditor;
  template <typename> friend class ExactSearch;
  template <typename T, class Source>
  friend std::unique_ptr<Index<T>> materialize(const Source &, size_t, Metric,
                                               std::unique_ptr<CxlAllocator>);

  static constexpr DataType encoding =
      std::is_same_v<dist_t, int> ? DataType::UInt8 : DataType::Float32;

  explicit Index(Metric metric) : metric_(metric) {}
  std::vector<io::FileChunk>
  file_chunks(std::vector<uint32_t> &deleted_ids) const;

  const Metric metric_;
  size_t ef_construction_{0};
  int max_level_{-1};
  tableint entry_{0};
  double mult_{0}, rev_size_{0};
  // The arena must outlive all storage segments.
  std::unique_ptr<CxlAllocator> allocator_;
  Storage storage_;
};

} // namespace cxl_vector::hnsw
