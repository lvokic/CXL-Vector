#include "nsg/storage.h"

#include "utils/parallel.h"
#include "distance/sq8/encode.h"

#include <stdexcept>

namespace cxl_vector::nsg {

Storage::Storage(const LayoutConfig &placement, const Config &config)
    : config_(config), vector_stride_(vector_bytes_per_row(
                           config.dim, config.metric, config.vectors_u8)),
      code_stride_(sq8::code_stride(config.dim)) {
  if (!config.count || !config.dim || !config.width ||
      config.entry >= config.count || config.search_entry >= config.count ||
      config.hot_node_count > config.count ||
      (config.vectors_u8 && config.metric != Metric::L2))
    throw std::invalid_argument("Invalid NSG storage configuration");

  if (is_csr()) {
    offsets_.bytes = CxlAllocator::bytes(config.count + 1,
                                         config.offsets_u32 ? sizeof(uint32_t)
                                                            : sizeof(uint64_t));
    neighbors_.bytes = CxlAllocator::bytes(config.edge_count, sizeof(unsigned));
  } else {
    hot_graph_.bytes =
        CxlAllocator::bytes(config.hot_node_count, config.fixed_stride);
    cold_graph_.bytes = CxlAllocator::bytes(
        config.count - config.hot_node_count, config.fixed_stride);
  }
  vectors_.bytes = CxlAllocator::bytes(config.count, vector_stride_);
  meta_.bytes = CxlAllocator::bytes(config.count, sq8::kMetadataBytes);
  codes_.bytes = CxlAllocator::bytes(config.count, code_stride_);

  const auto dram = {&hot_graph_, &offsets_, &neighbors_, &meta_, &codes_};
  const auto cxl = {&cold_graph_, &vectors_};
  CxlAllocator::Plan plan(alignment::HUGE_PAGE_SIZE);
  for (auto *segment : dram)
    plan.add(MemoryTier::Dram, segment->bytes);
  for (auto *segment : cxl)
    plan.add(MemoryTier::Cxl, segment->bytes);

  NumaNodes nodes{placement.local_dram_node, placement.cxl_node};
  allocator_ = std::make_unique<CxlAllocator>(nodes, plan);
  for (auto *segment : dram)
    segment->base = allocator_->allocate(segment->bytes, MemoryTier::Dram);
  for (auto *segment : cxl)
    segment->base = allocator_->allocate(segment->bytes, MemoryTier::Cxl);
}

void Storage::validate_graph() const {
  // Queries use unchecked neighbor spans. Validate the graph once on load.
  auto validate_ids = [&](const unsigned *ids, size_t count) {
    for (size_t j = 0; j < count; ++j)
      if (ids[j] >= config_.count)
        throw std::runtime_error("Invalid CXL-NSG neighbor ID");
  };
  if (is_csr()) {
    auto validate_offsets = [&](const auto *offsets) {
      if (offsets[0] != 0 || offsets[config_.count] != config_.edge_count)
        throw std::runtime_error("Invalid CXL-NSG graph offsets");
      parallel::for_range(config_.count, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i)
          if (offsets[i] > offsets[i + 1] ||
              offsets[i + 1] - offsets[i] > config_.width)
            throw std::runtime_error("Invalid CXL-NSG graph row");
      });
    };
    if (config_.offsets_u32)
      validate_offsets(reinterpret_cast<const uint32_t *>(offsets_.base));
    else
      validate_offsets(reinterpret_cast<const uint64_t *>(offsets_.base));
    const auto *ids = reinterpret_cast<const unsigned *>(neighbors_.base);
    parallel::for_range(
        config_.edge_count,
        [&](size_t begin, size_t end) {
          validate_ids(ids + begin, end - begin);
        },
        65536);
  } else {
    parallel::for_range(config_.count, [&](size_t begin, size_t end) {
      for (size_t i = begin; i < end; ++i) {
        const auto *row = fixed_row(i);
        if (*row > config_.width ||
            *row >= config_.fixed_stride / sizeof(unsigned))
          throw std::runtime_error("Invalid CXL-NSG fixed graph row");
        validate_ids(row + 1, *row);
      }
    });
  }
}

} // namespace cxl_vector::nsg
