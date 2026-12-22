#pragma once

#include "distance/sq8/distance.h"
#include "hnsw/index.h"
#include "search/candidate_filter.h"
#include "search/query_state.h"
#include "search/rerank.h"
#include "utils/bloom_filter.h"
#include <algorithm>
#include <cstdint>

namespace cxl_vector::hnsw {

template <typename dist_t>
struct QueryState : QueryBuffers<utils::BlockedBloomFilter<8192, 64, 2>> {
  size_t ef;
  dist_t lower_bound;
  int search_level;
  tableint current_ep;
};

template <typename dist_t> class GraphAdapter {
public:
  using QueryState = hnsw::QueryState<dist_t>;

  explicit GraphAdapter(const Index<dist_t> &index)
      : index_(index), has_deletions_(index.getDeletedCount() != 0),
        score_(index.storage_.getSQ8MetaBase(0),
               index.storage_.getSQ8MetaStride(),
               index.storage_.getSQ8CodeBase(0),
               index.storage_.getSQ8CodeStride(), index.dim(), index.metric_,
               (Index<dist_t>::encoding == DataType::UInt8)) {}

  size_t max_level0_neighbors() const {
    return index_.storage_.getMaxLevel0Neighbors();
  }

  void initialize_query(QueryState &state, const void *query,
                        size_t state_ef) const {
    score_.prefetch(index_.entry_);
    state.reset(query, state_ef, state_ef * 2, max_level0_neighbors());
    state.ef = state_ef;
    state.search_level = index_.max_level_;
    state.current_ep = index_.entry_;
    score_.prepare(state.coarse_ctx, query);
    float distance;
    score_(state.coarse_ctx, &state.current_ep, 1, &distance);
    state.lower_bound = static_cast<dist_t>(distance);
  }

  void route_upper_layers(QueryState &state) const {
    alignas(64) float distances[kCandidateBatchSize];
    for (int level = state.search_level; level > 0; --level) {
      bool changed = true;
      while (changed) {
        changed = false;
        const auto upper_neighbors =
            index_.storage_.getUpperNeighborSpan(state.current_ep, level);
        for (uint32_t i = 0; i < upper_neighbors.count; ++i) {
          score_.prefetch(upper_neighbors.ptr[i]);
        }
        for (uint32_t base = 0; base < upper_neighbors.count;
             base += kCandidateBatchSize) {
          const auto count = std::min<uint32_t>(kCandidateBatchSize,
                                                upper_neighbors.count - base);
          const auto *ids = upper_neighbors.ptr + base;
          score_(state.coarse_ctx, ids, count, distances);
          for (uint32_t i = 0; i < count; ++i) {
            const auto dist = static_cast<dist_t>(distances[i]);
            if (dist < state.lower_bound) {
              state.lower_bound = dist;
              state.current_ep = ids[i];
              changed = true;
            }
          }
        }
      }
    }
  }

  void search_level0(QueryState &state) const {
    // Select once per query so static graphs never probe the deletion bitmap.
    if (has_deletions_)
      expand_level0<true>(state);
    else
      expand_level0<false>(state);
  }

  template <bool FilterDeleted> void expand_level0(QueryState &state) const {
    // Upper-layer routing already scored the seed. Mark it before a reverse
    // edge can insert it again.
    state.visited.test_and_set(state.current_ep);
    enqueue<FilterDeleted>(state, state.current_ep, state.lower_bound);
    while (issue_level0(state)) {
      if (state.pending_count)
        consume_level0<FilterDeleted>(state);
    }
  }

  bool issue_level0(QueryState &state) const {
    state.pending_count = 0;

    if (state.frontier.empty() ||
        (state.frontier.top().first > state.lower_bound &&
         state.top_candidates.size() == state.ef)) {
      return false;
    }

    const auto current = state.frontier.top();
    state.frontier.pop();
    if (!state.frontier.empty()) {
      index_.storage_.prefetchNodeNav(state.frontier.top().second);
    }

    uint32_t pending_write = 0;
    auto &bloom = state.visited;
    uint32_t *pending_neighbors = state.pending_ids.data();
    const auto nbrs = index_.storage_.getLevel0NeighborSpan(current.second);
    for (uint32_t i = 0; i < nbrs.count; ++i) {
      const uint32_t cand = nbrs.ptr[i];
      const bool present = bloom.test_and_set(cand);
      if (__builtin_expect(!present, 1)) {
        pending_neighbors[pending_write++] = cand;
      }
    }
    state.pending_count = pending_write;
    if (pending_write == 0) {
      return true;
    }

    for (uint32_t i = 0; i < pending_write; ++i) {
      score_.prefetch(pending_neighbors[i]);
    }
    return true;
  }

  template <bool FilterDeleted> void consume_level0(QueryState &state) const {
    alignas(64) float batch_dist[kCandidateBatchSize],
        accepted_dist[kCandidateBatchSize];
    alignas(64) uint32_t accepted_ids[kCandidateBatchSize];
    for (uint32_t base = 0; base < state.pending_count;
         base += kCandidateBatchSize) {
      const uint32_t *chunk_ids = state.pending_ids.data() + base;
      const uint32_t chunk =
          std::min<uint32_t>(kCandidateBatchSize, state.pending_count - base);
      score_(state.coarse_ctx, chunk_ids, chunk, batch_dist);

      const bool full = state.top_candidates.size() >= state.ef;
      const auto accepted_count =
          filter_candidates(chunk_ids, batch_dist, chunk, full,
                            full ? static_cast<float>(state.lower_bound) : 0.0f,
                            accepted_ids, accepted_dist, filter_);

      for (uint32_t j = 0; j < accepted_count; ++j) {
        const dist_t d = static_cast<dist_t>(accepted_dist[j]);
        const uint32_t cand = accepted_ids[j];
        enqueue<FilterDeleted>(state, cand, d);
      }
      if (!state.top_candidates.empty()) {
        state.lower_bound = state.top_candidates.top().first;
      }
    }

    if (!state.frontier.empty()) {
      index_.storage_.prefetchNodeNav(state.frontier.top().second);
    }
  }

  void finish_query(QueryState &state, size_t k, size_t budget, int64_t *labels,
                    float *distances) const {
    auto items =
        rerank::nearest_prefix(state.top_candidates.take_unordered(), budget);
    if constexpr (Index<dist_t>::encoding == DataType::UInt8) {
      // Native byte codes already give exact L2 distances.
      std::sort(items.begin(), items.end(), rerank::nearer);
    } else {
      const auto prefetch_count = std::min<size_t>(items.size(), 64);
      for (size_t i = 0; i < prefetch_count; ++i)
        index_.storage_.prefetchVecNode(items[i].second);
      rerank::score_fp32(items, index_.metric_, state.query, index_.dim(),
                         [&](uint32_t id) {
                           return reinterpret_cast<const float *>(
                               index_.storage_.getVector(id));
                         });
      // Keep HNSW's heap tie order, including ties at the k-th distance.
      items = state.top_candidates.sort_prefix(items.size(), k);
    }
    rerank::write_results(items, k, labels, distances, [&](uint32_t id) {
      return index_.getExternalLabel(id);
    });
  }

private:
  template <bool FilterDeleted>
  void enqueue(QueryState &state, tableint id, dist_t dist) const {
    // Deleted nodes still connect the graph, but must not use result slots.
    state.frontier.push({dist, id});
    if (!FilterDeleted || !index_.isMarkedDeleted(id))
      state.top_candidates.push({dist, id});
  }

  const Index<dist_t> &index_;
  const bool has_deletions_;
  const sq8::BatchScorer score_;
  const CandidateFilter filter_ = select_candidate_filter();
};

} // namespace cxl_vector::hnsw
