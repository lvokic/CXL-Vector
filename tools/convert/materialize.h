#pragma once

#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include "hnsw/index.h"
#include "utils/parallel.h"
#include <cmath>

namespace cxl_vector::hnsw {

namespace detail {

// Most graphs use a permutation of row IDs. Use one bit per row for these
// labels and hash only external IDs outside the row range.
inline void validate_unique_labels(const labeltype *labels, size_t count) {
  std::vector<bool> seen(count);
  std::unordered_set<labeltype> external;
  for (size_t i = 0; i < count; ++i) {
    const auto label = labels[i];
    validate_label(label);
    if (label < count) {
      if (seen[label])
        throw std::invalid_argument("Duplicate HNSW external label");
      seen[label] = true;
    } else if (!external.insert(label).second) {
      throw std::invalid_argument("Duplicate HNSW external label");
    }
  }
}

} // namespace detail

template <typename dist_t, typename GraphSource>
std::unique_ptr<Index<dist_t>>
materialize(const GraphSource &source, size_t dim, Metric metric,
            std::unique_ptr<CxlAllocator> allocator) {
  using Graph = Index<dist_t>;
  const size_t cur_count = source.current_element_count();
  const size_t M = source.M();
  auto cxl_index = std::unique_ptr<Graph>(new Graph(metric));
  cxl_index->allocator_ = std::move(allocator);
  cxl_index->storage_.init({source.max_elements(), dim,
                            dim * sizeof(typename Graph::Scalar), 2 * M, M,
                            Graph::encoding},
                           cxl_index->allocator_.get());
  cxl_index->ef_construction_ = std::max(source.ef_construction(), M);
  cxl_index->mult_ = 1.0 / std::log(static_cast<double>(M));
  cxl_index->rev_size_ = 1.0 / cxl_index->mult_;

  // Copy the graph metadata.
  cxl_index->max_level_ = source.max_level();
  cxl_index->entry_ = source.entry_point();

  auto &storage = cxl_index->storage_;
  std::vector<uint32_t> degrees(cur_count);
  parallel::for_nodes(cur_count, [&](uint32_t i) {
    storage.setLevel(i, source.element_level(i));
    storage.setLabel(i, source.external_label(i));
    storage.setVector(i, source.vector_data(i));
    degrees[i] = source.level_neighbors(i, 0).count;
  });
  detail::validate_unique_labels(storage.getLabelSegmentBase(), cur_count);

  // Write the prefix sum directly into the final 64-bit offset table.
  size_t edges = 0;
  size_t upper_bytes = 0;
  for (size_t i = 0; i < cur_count; ++i) {
    edges += degrees[i];
    upper_bytes += storage.upperLinksBytesForLevel(storage.getLevel(i));
  }
  if (!storage.allocateLevel0Compact(cur_count, edges))
    throw std::runtime_error("Cannot allocate HNSW level 0");
  auto *offsets = storage.getMutableLevel0OffsetsBase();
  offsets[0] = 0;
  for (size_t i = 0; i < cur_count; ++i)
    offsets[i + 1] = offsets[i] + degrees[i];
  std::vector<uint32_t>().swap(degrees);

  if (!storage.allocateUpperLinksArena(upper_bytes))
    throw std::runtime_error("Cannot allocate HNSW upper layers");
  for (size_t i = 0; i < cur_count; ++i) {
    const int level = storage.getLevel(i);
    if (level > 0 && !storage.allocUpperLinks(i, level))
      throw std::runtime_error("Cannot allocate HNSW upper links");
  }

  auto *neighbors = storage.getMutableCompactLevel0Base();
  parallel::for_nodes(cur_count, [&](uint32_t i) {
    const auto row = source.level_neighbors(i, 0);
    if (row.count)
      std::memcpy(neighbors + offsets[i], row.ptr,
                  row.count * sizeof(uint32_t));
    const int top = storage.getLevel(i);
    for (int level = 1; level <= top; ++level) {
      const auto upper = source.level_neighbors(i, level);
      storage.setUpperNeighbors(i, level, upper.ptr, upper.count);
    }
  });

  // Restore logical deletions.
  for (uint32_t i = 0; i < cur_count; ++i) {
    if (source.is_deleted(i))
      storage.markDeleted(i);
  }

  if (cur_count && cxl_index->entry_ >= cur_count)
    throw std::runtime_error("Invalid HNSW entry point after conversion");
  return cxl_index;
}

} // namespace cxl_vector::hnsw
