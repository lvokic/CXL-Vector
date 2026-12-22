#pragma once

#include "distance/quantized_query.h"
#include "utils/heap.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cxl_vector {

// Each worker reuses the allocations across rows, batches and search widths.
// The graph adapter chooses the visited filter and capacity hints.
template <class Visited> struct alignas(64) QueryBuffers {
  const void *query{nullptr};
  QuantizedQuery coarse_ctx;
  utils::DynamicResultHeap top_candidates{1};
  utils::DynamicFrontierHeap frontier{0};
  std::vector<std::uint32_t> pending_ids;
  std::size_t pending_count{0};
  Visited visited;

  void ensure_pending_capacity(std::size_t count) {
    if (pending_ids.size() < count)
      pending_ids.resize(count);
  }

  void reset(const void *row, std::size_t width, std::size_t frontier_capacity,
             std::size_t pending_capacity) {
    query = row;
    top_candidates.reset(width);
    frontier.clear();
    frontier.reserve(frontier_capacity);
    ensure_pending_capacity(pending_capacity);
    pending_count = 0;
    visited.reset();
  }
};

} // namespace cxl_vector
