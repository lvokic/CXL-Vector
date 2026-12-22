#pragma once

#include "cxl_vector_types.h"
#include "nsg/persistence.h"
#include "nsg/storage.h"
#include "utils/file_io.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cxl_vector::nsg {

class Index {
public:
  Index(size_t dimension, size_t n, Metric metric)
      : dimension_(dimension), metric_(metric), count_(n) {}

  NumaNodes numa_nodes() const { return storage_.numa_nodes(); }

  size_t dim() const { return dimension_; }
  size_t size() const { return count_; }
  Metric metric() const { return metric_; }

  bool vectors_u8() const { return storage_.config().vectors_u8; }
  void save(const char *filename) const;
  void load(const char *filename, const LayoutConfig &config = LayoutConfig{});

  template <class T>
  void search_into(const T *queries, std::size_t count, std::size_t k,
                   std::size_t width, std::int64_t *labels,
                   float *distances = nullptr,
                   std::uint64_t *latency_us = nullptr) const;

private:
  friend class Importer;
  const size_t dimension_;
  const Metric metric_;
  size_t count_;

  static std::vector<io::FileChunk> file_chunks(const Storage &storage);

  Storage storage_;
};
} // namespace cxl_vector::nsg
