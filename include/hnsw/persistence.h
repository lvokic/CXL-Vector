#pragma once
#include "cxl_vector_types.h"
#include "utils/file_io.h"
#include "memory/allocator.h"
#include <cstdint>
#include <memory>
#include <string>

namespace cxl_vector::hnsw {

struct FileHeader {
  char magic[16];
  uint32_t version;
  uint32_t reserved;
  uint64_t file_max_elements;
  uint64_t cur_count;
  uint64_t M;
  uint64_t maxM;
  uint64_t maxM0;
  uint64_t ef_construction;
  uint64_t dim;
  uint64_t data_size;
  uint32_t vector_encoding;
  uint32_t flags;
  double mult;
  double revSize;
  int32_t maxlevel;
  uint32_t enterpoint_node;
  uint64_t num_deleted;
  uint64_t sq8_meta_stride;
  uint64_t sq8_code_stride;
  uint64_t size_links_per_element;
  uint64_t total_level0_edges;
  uint64_t total_upper_bytes;
  uint64_t sq8_meta_total_bytes;
  uint64_t sq8_code_total_bytes;
};

// Validate the file before reserving memory. The header and all following
// segments are read from the same open file.
class IndexFile {
public:
  IndexFile(const std::string &path, size_t dim, Metric metric);
  DataType encoding() const {
    return static_cast<DataType>(header_.vector_encoding);
  }
  std::unique_ptr<CxlAllocator> make_allocator() const;

private:
  template <class> friend class Index;
  io::ScopedFD fd_;
  FileHeader header_{};
  size_t bytes_{};
  Metric metric_;
};

} // namespace cxl_vector::hnsw
