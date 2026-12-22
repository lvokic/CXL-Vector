#pragma once

#include "distance/dispatch.h"
#include "utils/heap.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace cxl_vector::rerank {

using Candidates = std::span<utils::ValueType>;

inline constexpr auto nearer = [](const auto &a, const auto &b) {
  return a.first < b.first;
};

// The heap is no longer needed after traversal. Partition its rows in place.
inline Candidates nearest_prefix(Candidates items, std::size_t limit) {
  if (items.size() <= limit)
    return items;
  std::nth_element(items.begin(), items.begin() + limit, items.end(), nearer);
  return items.first(limit);
}

// Replace the SQ8 scores in place. The adapter supplies the raw FP32 rows.
// One block covers the common 12, 60 and 120 budgets. Larger budgets use
// multiple blocks, so SSD-backed row pointers never outlive the read ring.
template <class VectorAt>
inline void score_fp32(Candidates items, Metric metric, const void *query,
                       std::size_t dim, VectorAt vector_at) {
  constexpr std::size_t block_size = 128;
  alignas(64) const float *rows[block_size];
  alignas(64) float scores[block_size];
  while (!items.empty()) {
    const auto count = std::min(items.size(), block_size);
    for (std::size_t i = 0; i < count; ++i)
      rows[i] = vector_at(items[i].second);
    exact_float_batch(metric, query, rows, count, dim, scores);
    for (std::size_t i = 0; i < count; ++i)
      items[i].first = scores[i];
    items = items.subspan(count);
  }
}

inline Candidates sorted_top_k(Candidates items, std::size_t k) {
  auto hits = nearest_prefix(items, k);
  std::sort(hits.begin(), hits.end(), nearer);
  return hits;
}

template <class LabelAt>
inline void write_results(std::span<const utils::ValueType> hits, std::size_t k,
                          std::int64_t *labels, float *distances,
                          LabelAt label_at) {
  const auto count = std::min(hits.size(), k);
  for (std::size_t i = 0; i < count; ++i) {
    labels[i] = static_cast<std::int64_t>(label_at(hits[i].second));
    if (distances)
      distances[i] = hits[i].first;
  }
  if (count < k) {
    std::fill(labels + count, labels + k, -1);
    if (distances)
      std::fill(distances + count, distances + k,
                std::numeric_limits<float>::infinity());
  }
}

} // namespace cxl_vector::rerank
