#pragma once

#include "distance/sq8/distance.h"
#include "distance/sq8/encode.h"
#include "nsg/storage.h"
#include "search/candidate_filter.h"
#include "search/query_state.h"
#include "search/rerank.h"
#include "utils/bloom_filter.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <x86intrin.h>

namespace cxl_vector::nsg {

using QueryState = QueryBuffers<utils::BlockedBloomFilter<>>;

struct GraphAdapter {
  using node_type = unsigned;
  using distance_type = float;

  explicit GraphAdapter(const Storage &storage)
      : storage_(storage), config_(storage.config()),
        score_(storage.metadata(), sq8::kMetadataBytes, storage.codes(),
               storage.code_stride(), config_.dim, config_.metric,
               config_.vectors_u8) {}

  void initialize_query(QueryState &state, const void *query,
                        size_t search_width) const {
    state.reset(query, search_width, frontier_reserve_hint(search_width),
                pending_capacity_hint(search_width));
    score_.prepare(state.coarse_ctx, query);

    const node_type entry = config_.search_entry;
    state.visited.test_and_set(entry);
    const auto entry_neighbors = neighbors(entry);

    auto seed = [&](node_type id) {
      if (!state.visited.test_and_set(id)) {
        state.ensure_pending_capacity(state.pending_count + 1);
        state.pending_ids[state.pending_count++] = id;
      }
    };
    for (std::size_t i = 0;
         state.pending_count < search_width && i < entry_neighbors.size();
         ++i) {
      seed(entry_neighbors[i]);
    }
    for (node_type id = 0;
         state.pending_count < search_width && id < config_.count; ++id) {
      seed(id);
    }
    // The entry is a searchable row. Keep the full neighbor seed width.
    state.ensure_pending_capacity(state.pending_count + 1);
    state.pending_ids[state.pending_count++] = entry;
    score_pending(state, search_width);
    state.pending_count = 0;
  }

  void search_level0(QueryState &state, size_t search_width) const {
    while (expand_next(state, search_width))
      score_pending(state, search_width);
  }

  void finish_query(QueryState &state, std::size_t k, std::size_t budget,
                    std::int64_t *labels, float *distances) const {
    auto items =
        rerank::nearest_prefix(state.top_candidates.take_unordered(), budget);
    prefetch_exact(items);
    if (config_.vectors_u8) {
      const auto *query = static_cast<const std::uint8_t *>(state.query);
      for (auto &[distance, id] : items) {
        const auto *record =
            reinterpret_cast<const std::uint8_t *>(storage_.vector_record(id));
        distance = l2_u8(query, record, config_.dim);
      }
    } else {
      // L2 records have a stored norm before the FP32 coordinates.
      const size_t skip = config_.metric == Metric::L2 ? 1 : 0;
      rerank::score_fp32(
          items, config_.metric, state.query, config_.dim, [&](uint32_t id) {
            return reinterpret_cast<const float *>(storage_.vector_record(id)) +
                   skip;
          });
    }
    rerank::write_results(rerank::sorted_top_k(items, k), k, labels, distances,
                          [](uint32_t id) { return id; });
  }

private:
  std::span<const node_type> neighbors(node_type id) const {
    return storage_.neighbors(id);
  }

  void prefetch_exact(rerank::Candidates items) const {
    for (const auto &[distance, id] : items) {
      const char *record = storage_.vector_record(id);
      for (size_t i = 0; i < storage_.vector_stride();
           i += alignment::CACHE_LINE_SIZE)
        _mm_prefetch(record + i, _MM_HINT_T0);
    }
  }

  std::size_t frontier_reserve_hint(std::size_t search_width) const {
    return std::max<std::size_t>(1024, search_width + config_.width + 16);
  }

  std::size_t pending_capacity_hint(std::size_t search_width) const {
    return std::max<std::size_t>(search_width, config_.width) + 16;
  }

  bool expand_next(QueryState &state, std::size_t search_width) const {
    state.pending_count = 0;
    if (state.frontier.empty()) {
      return false;
    }
    const auto current = state.frontier.top();
    if (state.top_candidates.size() >= search_width &&
        current.first > state.top_candidates.top().first) {
      return false;
    }
    state.frontier.pop();

    const node_type expanded = static_cast<node_type>(current.second);
    const auto span = neighbors(expanded);
    state.ensure_pending_capacity(span.size());
    for (std::size_t i = 0; i < span.size(); ++i) {
      const node_type id = span[i];
      if (state.visited.test_and_set(id)) {
        continue;
      }
      score_.prefetch(id);
      state.pending_ids[state.pending_count++] = static_cast<std::uint32_t>(id);
    }
    return true;
  }

  void score_pending(QueryState &state, std::size_t search_width) const {
    alignas(64) float chunk_dist[kCandidateBatchSize];
    alignas(64) std::uint32_t accepted_ids[kCandidateBatchSize];
    alignas(64) float accepted_dist[kCandidateBatchSize];

    for (std::size_t offset = 0; offset < state.pending_count;) {
      const unsigned chunk = static_cast<unsigned>(std::min<std::size_t>(
          kCandidateBatchSize, state.pending_count - offset));
      const std::uint32_t *chunk_ids = state.pending_ids.data() + offset;
      offset += chunk;

      score_(state.coarse_ctx, chunk_ids, chunk, chunk_dist);

      const bool full = state.top_candidates.size() >= search_width;
      const auto accepted_count = filter_candidates(
          chunk_ids, chunk_dist, chunk, full,
          full ? static_cast<float>(state.top_candidates.top().first) : 0.0f,
          accepted_ids, accepted_dist, filter_);

      for (unsigned i = 0; i < accepted_count; ++i) {
        accept_candidate(state, search_width,
                         static_cast<distance_type>(accepted_dist[i]),
                         static_cast<node_type>(accepted_ids[i]));
      }
    }
  }

  void accept_candidate(QueryState &state, std::size_t search_width,
                        distance_type dist, node_type id) const {
    if (state.top_candidates.size() < search_width ||
        (!state.top_candidates.empty() &&
         dist < state.top_candidates.top().first)) {
      state.top_candidates.push({dist, static_cast<std::uint32_t>(id)});
      state.frontier.push({dist, static_cast<std::uint32_t>(id)});
    }
  }

  const CandidateFilter filter_ = select_candidate_filter();
  const Storage &storage_;
  const Storage::Config &config_;
  const sq8::BatchScorer score_;
  const decltype(&exact::l2_u8<false>) l2_u8 =
      exact::detail::select_raw_l2<false>();
};

} // namespace cxl_vector::nsg
