#pragma once

#include "mapped_file.h"
#include "utils/parallel.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace cxl_vector::hnsw::detail {

struct NeighborView {
  const uint32_t *ptr{nullptr};
  uint32_t count{0};
};

// hnswlib saveIndex on 64-bit Linux. The file does not store a dtype,
// logical dimension or metric. The caller supplies them at conversion time.
struct HnswlibHeader {
  size_t level0_offset, capacity, count, stride, label_offset, data_offset;
  int32_t max_level;
  uint32_t entry;
  size_t max_m, max_m0, m;
  double mult;
  size_t ef_construction;
};
static_assert(sizeof(HnswlibHeader) == 96);

inline HnswlibHeader
read_native_header(const cxl_vector::detail::MappedFile<> &file,
                   size_t vector_bytes) {
  if (file.bytes() < sizeof(HnswlibHeader))
    throw std::runtime_error("Truncated hnswlib header");
  HnswlibHeader h;
  std::memcpy(&h, file.data(), sizeof(h));
  if (!h.count || h.count > h.capacity || h.count > UINT32_MAX ||
      h.entry >= h.count || h.max_level < 0 || h.level0_offset || !h.m ||
      h.m > 10000 || h.max_m != h.m || h.max_m0 != 2 * h.m ||
      h.data_offset != (h.max_m0 + 1) * sizeof(uint32_t) || !vector_bytes ||
      vector_bytes > UINT32_MAX ||
      h.label_offset != h.data_offset + vector_bytes ||
      h.stride != h.label_offset + sizeof(size_t))
    throw std::invalid_argument("Invalid hnswlib header, dtype or dimension");

  if (h.count > (file.bytes() - sizeof(h)) / (h.stride + sizeof(uint32_t)))
    throw std::runtime_error("Truncated hnswlib records");
  return h;
}

// Use mapped records directly as a graph source. Only the variable-length
// upper links need an offset table. No per-vector allocation is necessary.
class HnswlibReader {
public:
  HnswlibReader(const std::string &path, size_t vector_bytes)
      : file_(path), header_(read_native_header(file_, vector_bytes)) {
    const auto &h = header_;
    size_t cursor = sizeof(h) + h.count * h.stride;
    upper_.reserve(h.count + 1);
    for (size_t i = 0; i < h.count; ++i) {
      if (file_.bytes() - cursor < sizeof(uint32_t))
        throw std::runtime_error("Missing hnswlib upper link length");
      const auto length = read<uint32_t>(file_.data() + cursor);
      upper_.push_back(cursor);
      cursor += sizeof(uint32_t);
      if (length > file_.bytes() - cursor || length % upper_stride() ||
          length / upper_stride() > static_cast<size_t>(h.max_level))
        throw std::runtime_error("Invalid hnswlib upper links");
      cursor += length;
    }
    upper_.push_back(cursor);
    if (cursor != file_.bytes() || element_level(h.entry) != h.max_level)
      throw std::runtime_error("Invalid hnswlib length or entry level");

    // Batch search uses a static graph. Reject tombstones instead of
    // exposing marked labels through the read-only search API.
    parallel::for_nodes(h.count, [&](uint32_t i) {
      if (is_deleted(i))
        throw std::invalid_argument(
            "Compact deleted HNSW nodes before conversion");
      for (int level = 0; level <= element_level(i); ++level) {
        const auto *links = link_block(i, level);
        const auto degree = read<uint16_t>(links);
        if (degree > (level ? h.max_m : h.max_m0))
          throw std::runtime_error("Invalid hnswlib degree");
        for (size_t j = 1; j <= degree; ++j) {
          const auto id = read<uint32_t>(links + sizeof(uint32_t) * j);
          if (id >= h.count || (level && element_level(id) < level))
            throw std::runtime_error("Invalid hnswlib neighbor");
        }
      }
    });
  }

  const HnswlibHeader &header() const { return header_; }
  const cxl_vector::detail::MappedFile<> &file() const { return file_; }

  // A read-only runtime needs space for live rows only.
  size_t max_elements() const { return header_.count; }
  size_t current_element_count() const { return header_.count; }
  size_t M() const { return header_.m; }
  size_t ef_construction() const { return header_.ef_construction; }
  int max_level() const { return header_.max_level; }
  uint32_t entry_point() const { return header_.entry; }
  int element_level(uint32_t i) const {
    return (upper_[i + 1] - upper_[i] - sizeof(uint32_t)) / upper_stride();
  }
  size_t external_label(uint32_t i) const {
    return read<size_t>(row(i) + header_.label_offset);
  }
  const void *vector_data(uint32_t i) const {
    return row(i) + header_.data_offset;
  }
  bool is_deleted(uint32_t i) const { return (row(i)[2] & 1) != 0; }
  NeighborView level_neighbors(uint32_t i, int level) const {
    const auto *links = link_block(i, level);
    return {reinterpret_cast<const uint32_t *>(links + sizeof(uint32_t)),
            read<uint16_t>(links)};
  }

private:
  // Labels and link headers can be unaligned, especially for byte vectors.
  template <class T> static T read(const char *src) {
    T value;
    std::memcpy(&value, src, sizeof(T));
    return value;
  }
  const char *row(uint32_t i) const {
    return file_.data() + sizeof(header_) + i * header_.stride;
  }
  size_t upper_stride() const { return (header_.max_m + 1) * sizeof(uint32_t); }
  const char *link_block(uint32_t i, int level) const {
    if (level == 0)
      return row(i);
    return file_.data() + upper_[i] + sizeof(uint32_t) +
           (level - 1) * upper_stride();
  }

  cxl_vector::detail::MappedFile<> file_;
  HnswlibHeader header_{};
  std::vector<size_t> upper_;
};
} // namespace cxl_vector::hnsw::detail
