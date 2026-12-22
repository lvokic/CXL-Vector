#pragma once

#include "memory/allocator.h"
#include "memory/numa.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace cxl_vector::nsg {

struct LayoutConfig {
  int local_dram_node{numa::default_dram_node()};
  int cxl_node{numa::default_cxl_node()};
};

// One owner for the graph, SQ8 rows and original vectors. The index publishes
// a new Storage only after conversion or load has completed.
class Storage {
public:
  struct Config {
    size_t count;
    size_t dim;
    Metric metric;
    bool vectors_u8;
    unsigned width;
    unsigned entry;
    unsigned search_entry;
    unsigned hot_node_count;
    size_t edge_count{};
    bool offsets_u32{};
    // Older files can split fixed-size adjacency records across two tiers.
    size_t fixed_stride{};
    size_t data_len{};
    size_t neighbor_len{};
  };

  Storage() = default;

  bool ready() const { return allocator_ != nullptr; }
  NumaNodes numa_nodes() const {
    return ready() ? allocator_->nodes() : NumaNodes{-1, -1};
  }

  const Config &config() const { return config_; }
  bool is_csr() const { return config_.fixed_stride == 0; }
  const char *metadata() const { return meta_.base; }
  const char *codes() const { return codes_.base; }
  size_t code_stride() const { return code_stride_; }
  size_t vector_stride() const { return vector_stride_; }
  const char *vector_record(unsigned id) const {
    return vectors_.base + id * vector_stride_;
  }

  // The FP32 L2 format stores a norm before the original coordinates.
  static size_t vector_bytes_per_row(size_t dim, Metric metric, bool u8) {
    return u8 ? dim : (dim + (metric == Metric::L2)) * sizeof(float);
  }

  std::span<const unsigned> neighbors(unsigned id) const {
    if (!is_csr()) {
      const unsigned *row = fixed_row(id);
      return {row + 1, *row};
    }
    return config_.offsets_u32 ? csr_row<uint32_t>(id) : csr_row<uint64_t>(id);
  }

private:
  friend class Index;
  friend class Importer;

  Storage(const LayoutConfig &placement, const Config &config);
  void validate_graph() const;

  struct Segment {
    char *base{};
    size_t bytes{};
  };

  template <class Offset> std::span<const unsigned> csr_row(size_t id) const {
    const auto *offsets = reinterpret_cast<const Offset *>(offsets_.base);
    const auto *ids = reinterpret_cast<const unsigned *>(neighbors_.base);
    const size_t begin = offsets[id], end = offsets[id + 1];
    return {end > begin ? ids + begin : nullptr, end - begin};
  }

  const unsigned *fixed_row(unsigned id) const {
    const auto hot = config_.hot_node_count;
    const char *row =
        id < hot ? hot_graph_.base + id * config_.fixed_stride
                 : cold_graph_.base + (id - hot) * config_.fixed_stride;
    return reinterpret_cast<const unsigned *>(row);
  }

  Config config_{};
  std::unique_ptr<CxlAllocator> allocator_;
  Segment hot_graph_, cold_graph_, offsets_, neighbors_, vectors_, meta_,
      codes_;
  size_t vector_stride_{}, code_stride_{};
};

} // namespace cxl_vector::nsg
