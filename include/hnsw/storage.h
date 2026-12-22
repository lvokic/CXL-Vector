#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "distance/sq8/encode.h"
#include "memory/allocator.h"
#include "memory/config.h"
#include "memory/numa.h"
#include <roaring.hh>

namespace cxl_vector {

// Keep the graph, codes and labels in DRAM by default. Store raw FP32
// vectors in CXL memory unless the caller selects DRAM or an SSD.
struct StoragePlacement {
  bool graph_in_cxl{false};
  bool sq8_in_cxl{false};
  bool vec_in_dram{false};
  bool disable_sq8{false};
  std::string vec_ssd_path{};
  bool vec_ssd_mmap_read{false};
};

} // namespace cxl_vector

namespace cxl_vector::hnsw {

using labeltype = size_t;
using linklistsizeint = uint32_t;
using tableint = uint32_t;

// Search results use signed 64-bit labels and reserve -1 for missing hits.
inline void validate_label(labeltype label) {
  if (label > static_cast<labeltype>(INT64_MAX))
    throw std::invalid_argument("HNSW label exceeds INT64_MAX");
}

class Storage {
public:
  struct Config {
    size_t max_elements;
    size_t dim;
    size_t data_size;
    size_t max_level0_neighbors;
    size_t max_upper_neighbors;
    DataType vector_encoding;
    StoragePlacement placement{};

    MemoryTier graphTier() const {
      return placement.graph_in_cxl ? MemoryTier::Cxl : MemoryTier::Dram;
    }
    MemoryTier sq8Tier() const {
      return placement.sq8_in_cxl ? MemoryTier::Cxl : MemoryTier::Dram;
    }
    MemoryTier vectorTier() const {
      return placement.vec_in_dram || vector_encoding == DataType::UInt8
                 ? MemoryTier::Dram
                 : MemoryTier::Cxl;
    }
  };

  struct NeighborSpan {
    const uint32_t *ptr;
    uint32_t count;
  };

private:
  template <class> friend class Index;
  Config config_{};
  CxlAllocator *allocator_{nullptr};

  uint64_t *level0_offsets_{nullptr};
  uint32_t *compact_nav_segment_level0_{nullptr};
  size_t level0_node_count_{0};
  size_t total_level0_edges_{0};

  char **upper_links_{nullptr};
  char *upper_links_arena_{nullptr};
  size_t upper_links_arena_size_{0};
  size_t upper_links_arena_cursor_{0};
  size_t upper_link_stride_{0};

  char *sq8_meta_segment_{nullptr};
  size_t sq8_meta_stride_{0};
  char *sq8_code_segment_{nullptr};
  size_t sq8_code_stride_{0};

  char *vec_segment_{nullptr};
  size_t vec_element_size_{0};
  labeltype *label_segment_{nullptr};
  int *level_segment_{nullptr};
  // Edits require exclusive access. Serving threads only read this bitmap.
  roaring::Roaring deleted_;
  bool vec_in_dram_{false};
  bool vec_on_ssd_{false};
  int vec_ssd_fd_{-1};
  size_t vec_ssd_bytes_{0};
  int vec_ssd_direct_fd_{-1};
  bool vec_ssd_odirect_{false};
  mutable std::once_flag vec_ssd_flush_once_;
  bool graph_in_cxl_{false};

  void release() noexcept;
  const char *readVectorDirect(tableint id) const;

  bool shouldMaterializeSQ8() const {
    if (config_.placement.disable_sq8) {
      return false;
    }
    return config_.vector_encoding == DataType::Float32 ||
           config_.vector_encoding == DataType::UInt8;
  }

  inline void prefetchVectorRecord(const char *addr) const {
    _mm_prefetch(addr, _MM_HINT_T0);
    if (vec_element_size_ > 64)
      _mm_prefetch(addr + 64, _MM_HINT_T0);
    if (vec_element_size_ > 128)
      _mm_prefetch(addr + 128, _MM_HINT_T0);
    if (vec_element_size_ > 192)
      _mm_prefetch(addr + 192, _MM_HINT_T0);
    if (vec_element_size_ > 256)
      _mm_prefetch(addr + 256, _MM_HINT_T0);
    if (vec_element_size_ > 320)
      _mm_prefetch(addr + 320, _MM_HINT_T0);
    if (vec_element_size_ > 384)
      _mm_prefetch(addr + 384, _MM_HINT_T0);
    if (vec_element_size_ > 448)
      _mm_prefetch(addr + 448, _MM_HINT_T0);
  }

public:
  // The upper layers use the host heap unless the graph is placed in CXL.
  // A build uses the level-0 degree bound. A load uses the stored edge count.
  static std::unique_ptr<CxlAllocator>
  make_allocator(const Config &cfg, size_t edges, size_t upper_bytes = 0);

  Storage() = default;
  Storage(const Storage &) = delete;
  Storage &operator=(const Storage &) = delete;
  ~Storage() { release(); }

  inline char *getUpperNodeBase(tableint id, int level) const {
    if (!upper_links_ || !upper_links_[id] || level <= 0)
      return nullptr;
    return upper_links_[id] +
           static_cast<size_t>(level - 1) * upper_link_stride_;
  }

  inline char *getSQ8MetaBase(tableint id) const {
    if (!sq8_meta_segment_)
      return nullptr;
    return sq8_meta_segment_ + static_cast<size_t>(id) * sq8_meta_stride_;
  }

  inline char *getSQ8CodeBase(tableint id) const {
    if (!sq8_code_segment_)
      return nullptr;
    return sq8_code_segment_ + static_cast<size_t>(id) * sq8_code_stride_;
  }

  void init(const Config &config, CxlAllocator *allocator);

  bool allocateLevel0Compact(size_t node_count, size_t total_edges);

  bool allocateUpperLinksArena(size_t total_bytes);

  size_t upperLinksBytesForLevel(int max_level) const {
    if (max_level <= 0)
      return 0;
    return static_cast<size_t>(max_level) * upper_link_stride_;
  }

  NeighborSpan getLevel0NeighborSpan(tableint id) const {
    const uint64_t offset = level0_offsets_[id];
    const uint32_t count =
        static_cast<uint32_t>(level0_offsets_[id + 1] - offset);
    return NeighborSpan{
        count > 0 ? compact_nav_segment_level0_ + offset : nullptr, count};
  }

  inline void getLevel0NeighborsInline(tableint id, uint32_t *out_neighbors,
                                       uint32_t *out_count) const {
    const uint64_t offset = level0_offsets_[id];
    const uint32_t count =
        static_cast<uint32_t>(level0_offsets_[id + 1] - offset);
    if (count > 0) {
      std::memcpy(out_neighbors, compact_nav_segment_level0_ + offset,
                  count * sizeof(uint32_t));
    }
    *out_count = count;
  }

  void prefetchNodeNav(tableint id) const {
    const uint64_t offset = level0_offsets_[id];
    const uint32_t count =
        static_cast<uint32_t>(level0_offsets_[id + 1] - offset);
    if (count == 0)
      return;
    const char *addr =
        reinterpret_cast<const char *>(compact_nav_segment_level0_ + offset);
    _mm_prefetch(addr, _MM_HINT_T0);
    if (count > 16)
      _mm_prefetch(addr + 64, _MM_HINT_T0);
    if (count > 32)
      _mm_prefetch(addr + 128, _MM_HINT_T0);
    if (count > 48)
      _mm_prefetch(addr + 192, _MM_HINT_T0);
  }

  bool allocUpperLinks(tableint id, int max_level);

  inline NeighborSpan getUpperNeighborSpan(tableint id, int level) const {
    const char *base = getUpperNodeBase(id, level);
    if (!base) {
      return NeighborSpan{nullptr, 0};
    }

    const auto *size_ptr = reinterpret_cast<const linklistsizeint *>(base);
    const uint32_t count = static_cast<uint32_t>(*size_ptr);
    const auto *data_ptr = reinterpret_cast<const uint32_t *>(size_ptr + 1);
    return NeighborSpan{count > 0 ? data_ptr : nullptr, count};
  }

  void setUpperNeighbors(tableint id, int level, const uint32_t *neighbors,
                         size_t count) {
    char *base = getUpperNodeBase(id, level);
    if (!base) {
      throw std::runtime_error("Upper links not allocated");
    }

    if (count > config_.max_upper_neighbors)
      throw std::out_of_range("HNSW upper degree exceeds capacity");
    auto *size_ptr = reinterpret_cast<linklistsizeint *>(base);
    *size_ptr = static_cast<linklistsizeint>(count);
    auto *data_ptr = reinterpret_cast<tableint *>(size_ptr + 1);
    if (count > 0) {
      std::memcpy(data_ptr, neighbors, count * sizeof(tableint));
    }
  }

  template <typename Callback>
  void forEachUpperNeighbor(tableint id, int level, Callback &&cb) const {
    const NeighborSpan nbrs = getUpperNeighborSpan(id, level);
    for (uint32_t i = 0; i < nbrs.count; ++i) {
      cb(nbrs.ptr[i]);
    }
  }

  char *getVector(tableint id) {
    return vec_segment_ + static_cast<size_t>(id) * vec_element_size_;
  }
  const char *getVector(tableint id) const {
    if (vec_ssd_odirect_) {
      return readVectorDirect(id);
    }
    return vec_segment_ + static_cast<size_t>(id) * vec_element_size_;
  }

  bool isVectorInCxl() const { return !vec_in_dram_ && !vec_on_ssd_; }
  void generateSQ8(tableint id) {
    if (!hasSQ8Storage()) {
      return;
    }

    auto *meta = reinterpret_cast<float *>(getSQ8MetaBase(id));
    auto *codes = reinterpret_cast<uint8_t *>(getSQ8CodeBase(id));
    if (config_.vector_encoding == DataType::Float32)
      sq8::encode(reinterpret_cast<const float *>(getVector(id)), config_.dim,
                  meta, codes, sq8_code_stride_);
    else
      sq8::encode(reinterpret_cast<const uint8_t *>(getVector(id)), config_.dim,
                  meta, codes, sq8_code_stride_);
  }

  void setVector(tableint id, const void *data) {
    std::memcpy(getVector(id), data, vec_element_size_);
    generateSQ8(id);
  }

  void prefetchVecBatch(const uint32_t *ids, size_t count) const {
    count = std::min(count, size_t(64));
    for (size_t i = 0; i < count; i++) {
      const char *addr =
          vec_segment_ + static_cast<size_t>(ids[i]) * vec_element_size_;
      prefetchVectorRecord(addr);
    }
  }

  void prefetchVecNode(tableint id) const {
    const char *addr =
        vec_segment_ + static_cast<size_t>(id) * vec_element_size_;
    prefetchVectorRecord(addr);
  }

  labeltype getLabel(tableint id) const { return label_segment_[id]; }
  void setLabel(tableint id, labeltype label) { label_segment_[id] = label; }

  int getLevel(tableint id) const { return level_segment_[id]; }
  void setLevel(tableint id, int level) { level_segment_[id] = level; }

  bool isDeleted(tableint id) const { return deleted_.contains(id); }
  void markDeleted(tableint id) { deleted_.add(id); }
  void unmarkDeleted(tableint id) { deleted_.remove(id); }
  size_t numDeleted() const { return deleted_.cardinality(); }

  size_t getMaxElements() const { return config_.max_elements; }
  size_t getDim() const { return config_.dim; }
  size_t getMaxLevel0Neighbors() const { return config_.max_level0_neighbors; }
  size_t getMaxUpperNeighbors() const { return config_.max_upper_neighbors; }
  size_t getUpperLinkStride() const { return upper_link_stride_; }
  size_t getVecElementSize() const { return vec_element_size_; }
  size_t getSQ8MetaStride() const { return sq8_meta_stride_; }
  size_t getSQ8CodeStride() const { return sq8_code_stride_; }
  bool hasSQ8Storage() const {
    return sq8_meta_segment_ != nullptr && sq8_code_segment_ != nullptr;
  }
  CxlAllocator *getAllocator() const { return allocator_; }

  const labeltype *getLabelSegmentBase() const { return label_segment_; }
  const uint64_t *getLevel0OffsetsBase() const { return level0_offsets_; }
  uint64_t *getMutableLevel0OffsetsBase() { return level0_offsets_; }
  uint32_t *getMutableCompactLevel0Base() {
    return compact_nav_segment_level0_;
  }
  size_t getLevel0NodeCount() const { return level0_node_count_; }
  size_t getTotalLevel0Edges() const { return total_level0_edges_; }
  size_t getUpperLinksArenaSize() const { return upper_links_arena_size_; }
};

} // namespace cxl_vector::hnsw
