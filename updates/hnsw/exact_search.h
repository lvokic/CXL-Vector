#pragma once

#include "distance/dispatch.h"
#include "hnsw/index.h"
#include "search/batch.h"
#include "utils/heap.h"
#include <hnswlib/hnswlib.h>
#include <hnswlib/visited_list_pool.h>
#include <queue>

namespace cxl_vector::hnsw {

// Reference traversal for offline checks with hnswlib filters and stop
// conditions.
template <typename dist_t> class ExactSearch {
  const Index<dist_t> &graph_;
  const Storage &storage_;
  mutable hnswlib::VisitedListPool visited_;
  const size_t width_;

  dist_t exact_distance(const void *q, const void *v) const {
    return exact_distance_dispatch<dist_t>(graph_.metric(),
                                           Index<dist_t>::encoding, q, v,
                                           graph_.dim(), nullptr, nullptr);
  }

public:
  ExactSearch(const Index<dist_t> &index, size_t width)
      : graph_(index), storage_(index.storage_), visited_(1, index.size()),
        width_(width) {}
  template <bool bare_bone_search = true>
  std::priority_queue<std::pair<dist_t, tableint>>
  searchBaseLayerST(tableint ep_id, const void *data_point, size_t ef,
                    hnswlib::BaseFilterFunctor *isIdAllowed = nullptr,
                    hnswlib::BaseSearchStopCondition<dist_t> *stop_condition =
                        nullptr) const {
    auto release = [this](hnswlib::VisitedList *list) {
      visited_.releaseVisitedList(list);
    };
    std::unique_ptr<hnswlib::VisitedList, decltype(release)> vl(
        visited_.getFreeVisitedList(), release);
    hnswlib::vl_type *visited_array = vl->mass;
    const hnswlib::vl_type visited_array_tag = vl->curV;

    // A custom stop condition owns the result limit and may use ef == 0.
    std::priority_queue<std::pair<dist_t, tableint>> top_candidates;
    utils::DynamicFrontierHeap candidate_set(ef * 2);
    dist_t lowerBound = std::numeric_limits<dist_t>::max();

    auto enqueue = [&](tableint id, dist_t dist) {
      candidate_set.push({dist, id});
      if constexpr (!bare_bone_search) {
        if (graph_.isMarkedDeleted(id) ||
            (isIdAllowed && !(*isIdAllowed)(graph_.getExternalLabel(id))))
          return;
      }

      top_candidates.emplace(dist, id);
      if (stop_condition) {
        stop_condition->add_point_to_result(graph_.getExternalLabel(id),
                                            storage_.getVector(id), dist);
        while (!top_candidates.empty() &&
               stop_condition->should_remove_extra()) {
          const auto [removed_dist, removed_id] = top_candidates.top();
          top_candidates.pop();
          stop_condition->remove_point_from_result(
              graph_.getExternalLabel(removed_id),
              storage_.getVector(removed_id), removed_dist);
        }
      } else if (top_candidates.size() > ef) {
        top_candidates.pop();
      }
      lowerBound = top_candidates.empty() ? std::numeric_limits<dist_t>::max()
                                          : top_candidates.top().first;
    };
    enqueue(ep_id, exact_distance(data_point, storage_.getVector(ep_id)));
    visited_array[ep_id] = visited_array_tag;

    size_t max_neighbors = storage_.getMaxLevel0Neighbors();
    std::vector<uint32_t> prefetch_buffer_vec(max_neighbors);
    uint32_t *prefetch_buffer = prefetch_buffer_vec.data();

    while (!candidate_set.empty()) {
      auto current_node_pair = candidate_set.top();
      dist_t candidate_dist = current_node_pair.first;

      const bool stop =
          stop_condition
              ? stop_condition->should_stop_search(candidate_dist, lowerBound)
              : candidate_dist > lowerBound && top_candidates.size() == ef;
      if (stop)
        break;
      candidate_set.pop();

      tableint current_node_id = current_node_pair.second;

      uint32_t write_pos = 0;
      storage_.getLevel0NeighborsInline(current_node_id, prefetch_buffer,
                                        &write_pos);

      uint32_t filtered_pos = 0;
      for (uint32_t i = 0; i < write_pos; i++) {
        uint32_t candidate_id = prefetch_buffer[i];
        if (visited_array[candidate_id] != visited_array_tag) {
          visited_array[candidate_id] = visited_array_tag;
          prefetch_buffer[filtered_pos++] = candidate_id;
        }
      }

      constexpr size_t LOOKAHEAD = 6;
      size_t prime_count =
          std::min(static_cast<size_t>(filtered_pos), LOOKAHEAD);
      for (size_t i = 0; i < prime_count; i++)
        storage_.prefetchVecNode(prefetch_buffer[i]);

      for (size_t i = 0; i < filtered_pos; i++) {
        if (i + LOOKAHEAD < filtered_pos)
          storage_.prefetchVecNode(prefetch_buffer[i + LOOKAHEAD]);

        const tableint id = prefetch_buffer[i];
        const dist_t dist = exact_distance(data_point, storage_.getVector(id));
        const bool consider =
            stop_condition
                ? stop_condition->should_consider_candidate(dist, lowerBound)
                : top_candidates.size() < ef || dist < lowerBound;
        if (consider) {
          storage_.prefetchNodeNav(id);
          enqueue(id, dist);
        }
      }
    }
    return top_candidates;
  }

private:
  tableint findLevel0Entry(const void *query_data) const {
    tableint currObj = graph_.getEntryPoint();
    dist_t curdist = exact_distance(query_data, storage_.getVector(currObj));

    for (int level = graph_.max_level_; level > 0; level--) {
      bool changed = true;
      while (changed) {
        changed = false;
        storage_.forEachUpperNeighbor(currObj, level, [&](uint32_t cand) {
          dist_t d = exact_distance(query_data, storage_.getVector(cand));
          if (d < curdist) {
            curdist = d;
            currObj = cand;
            changed = true;
          }
        });
      }
    }

    return currObj;
  }

public:
  std::priority_queue<std::pair<dist_t, labeltype>>
  searchKnn(const void *query_data, size_t k,
            hnswlib::BaseFilterFunctor *isIdAllowed = nullptr) const {
    std::priority_queue<std::pair<dist_t, labeltype>> result;
    if (graph_.size() == 0 || k == 0)
      return result;

    const tableint entry = findLevel0Entry(query_data);
    const size_t ef = std::max(width_, k);
    auto top_candidates =
        !graph_.getDeletedCount() && !isIdAllowed
            ? searchBaseLayerST<true>(entry, query_data, ef)
            : searchBaseLayerST<false>(entry, query_data, ef, isIdAllowed);

    while (top_candidates.size() > k)
      top_candidates.pop();
    while (!top_candidates.empty()) {
      result.push({top_candidates.top().first,
                   graph_.getExternalLabel(top_candidates.top().second)});
      top_candidates.pop();
    }
    return result;
  }

public:
  std::vector<std::pair<dist_t, labeltype>> searchStopConditionClosest(
      const void *query_data,
      hnswlib::BaseSearchStopCondition<dist_t> &stop_condition,
      hnswlib::BaseFilterFunctor *isIdAllowed = nullptr) const {
    std::vector<std::pair<dist_t, labeltype>> result;
    if (graph_.size() == 0)
      return result;

    auto top_candidates =
        searchBaseLayerST<false>(findLevel0Entry(query_data), query_data, 0,
                                 isIdAllowed, &stop_condition);
    size_t sz = top_candidates.size();
    result.resize(sz);
    while (!top_candidates.empty()) {
      result[--sz] = {top_candidates.top().first,
                      graph_.getExternalLabel(top_candidates.top().second)};
      top_candidates.pop();
    }
    stop_condition.filter_results(result);
    return result;
  }

  using Row = std::vector<std::pair<dist_t, labeltype>>;
  std::vector<Row> search_batch_exact(const std::vector<const void *> &queries,
                                      size_t k,
                                      std::vector<uint64_t> *latency) const {
    std::vector<Row> rows(queries.size());
    if (latency)
      latency->assign(queries.size(), 0);
    parallel_queries(queries.size(), latency ? latency->data() : nullptr,
                     [&](size_t i) {
                       auto results = searchKnn(queries[i], k);
                       auto &row = rows[i];
                       row.resize(results.size());
                       while (!results.empty()) {
                         row[results.size() - 1] = results.top();
                         results.pop();
                       }
                     });
    return rows;
  }
};

} // namespace cxl_vector::hnsw
