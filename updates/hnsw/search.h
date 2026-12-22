#pragma once

#include "builder.h"

namespace cxl_vector::hnsw {

template <typename dist_t>
LightweightResultHeap Builder<dist_t>::searchBaseLayer(tableint ep_id,
                                                       const void *data_point,
                                                       int layer) {
  VisitedList *vl = visited_list_pool_->getFreeVisitedList();
  vl_type *visited_array = vl->mass;
  vl_type visited_array_tag = vl->curV;

  const size_t result_cap = ef_construction_ > 0 ? ef_construction_ : 1;
  LightweightResultHeap top_candidates(result_cap);
  LightweightFrontierHeap candidateSet(result_cap);

  dist_t lowerBound;
  if (!isMarkedDeleted(ep_id)) {
    dist_t dist =
        fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
    top_candidates.push(
        {static_cast<float>(dist), static_cast<uint32_t>(ep_id)});
    lowerBound = dist;
    candidateSet.push({static_cast<float>(dist), static_cast<uint32_t>(ep_id)});
  } else {
    lowerBound = std::numeric_limits<dist_t>::max();
    candidateSet.push(
        {static_cast<float>(lowerBound), static_cast<uint32_t>(ep_id)});
  }
  visited_array[ep_id] = visited_array_tag;

  while (!candidateSet.empty()) {
    auto curr_el_pair = candidateSet.top();
    if (static_cast<dist_t>(curr_el_pair.first) > lowerBound &&
        top_candidates.size() == ef_construction_) {
      break;
    }
    candidateSet.pop();

    tableint curNodeNum = static_cast<tableint>(curr_el_pair.second);
    std::unique_lock<std::mutex> lock(getLinkListMutex(curNodeNum));

    int *data = nullptr;
    if (layer == 0) {
      data = reinterpret_cast<int *>(get_linklist0(curNodeNum));
    } else {
      data = reinterpret_cast<int *>(get_linklist(curNodeNum, layer));
    }

    size_t size = getListCount(reinterpret_cast<linklistsizeint *>(data));
    tableint *datal = reinterpret_cast<tableint *>(data + 1);

#ifdef USE_SSE
    if (size > 0) {
      _mm_prefetch(reinterpret_cast<const char *>(visited_array + datal[0]),
                   _MM_HINT_T0);
      _mm_prefetch(
          reinterpret_cast<const char *>(visited_array + datal[0] + 64),
          _MM_HINT_T0);
      _mm_prefetch(getDataByInternalId(datal[0]), _MM_HINT_T0);
      if (size > 1) {
        _mm_prefetch(getDataByInternalId(datal[1]), _MM_HINT_T0);
      }
    }
#endif

    for (size_t j = 0; j < size; j++) {
      tableint candidate_id = datal[j];

#ifdef USE_SSE
      if (j + 1 < size) {
        _mm_prefetch(
            reinterpret_cast<const char *>(visited_array + datal[j + 1]),
            _MM_HINT_T0);
        _mm_prefetch(getDataByInternalId(datal[j + 1]), _MM_HINT_T0);
      }
#endif

      if (visited_array[candidate_id] == visited_array_tag)
        continue;
      visited_array[candidate_id] = visited_array_tag;

      char *currObj1 = getDataByInternalId(candidate_id);
      dist_t dist1 = fstdistfunc_(data_point, currObj1, dist_func_param_);

      if (top_candidates.size() < ef_construction_ || lowerBound > dist1) {
        candidateSet.push(
            {static_cast<float>(dist1), static_cast<uint32_t>(candidate_id)});

#ifdef USE_SSE
        if (!candidateSet.empty()) {
          _mm_prefetch(getDataByInternalId(
                           static_cast<tableint>(candidateSet.top().second)),
                       _MM_HINT_T0);
        }
#endif

        if (!isMarkedDeleted(candidate_id)) {
          top_candidates.push(
              {static_cast<float>(dist1), static_cast<uint32_t>(candidate_id)});
        }

        if (!top_candidates.empty())
          lowerBound = static_cast<dist_t>(top_candidates.top().first);
      }
    }
  }

  visited_list_pool_->releaseVisitedList(vl);
  return top_candidates;
}

template <typename dist_t>
template <bool bare_bone_search, bool collect_metrics>
std::priority_queue<std::pair<dist_t, tableint>,
                    std::vector<std::pair<dist_t, tableint>>,
                    typename Builder<dist_t>::CompareByFirst>
Builder<dist_t>::searchBaseLayerST(
    tableint ep_id, const void *data_point, size_t ef,
    BaseFilterFunctor *isIdAllowed,
    BaseSearchStopCondition<dist_t> *stop_condition) const {
  VisitedList *vl = visited_list_pool_->getFreeVisitedList();
  vl_type *visited_array = vl->mass;
  vl_type visited_array_tag = vl->curV;

  std::priority_queue<std::pair<dist_t, tableint>,
                      std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
      top_candidates;
  std::priority_queue<std::pair<dist_t, tableint>,
                      std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
      candidate_set;

  dist_t lowerBound;
  if (bare_bone_search ||
      (!isMarkedDeleted(ep_id) &&
       ((!isIdAllowed) || (*isIdAllowed)(getExternalLabel(ep_id))))) {
    char *ep_data = getDataByInternalId(ep_id);
    dist_t dist = fstdistfunc_(data_point, ep_data, dist_func_param_);
    lowerBound = dist;
    top_candidates.emplace(dist, ep_id);
    if (!bare_bone_search && stop_condition) {
      stop_condition->add_point_to_result(getExternalLabel(ep_id), ep_data,
                                          dist);
    }
    candidate_set.emplace(-dist, ep_id);
  } else {
    lowerBound = std::numeric_limits<dist_t>::max();
    candidate_set.emplace(-lowerBound, ep_id);
  }

  visited_array[ep_id] = visited_array_tag;

  while (!candidate_set.empty()) {
    auto current_node_pair = candidate_set.top();
    dist_t candidate_dist = -current_node_pair.first;

    bool flag_stop_search;
    if (bare_bone_search) {
      flag_stop_search = candidate_dist > lowerBound;
    } else {
      if (stop_condition) {
        flag_stop_search =
            stop_condition->should_stop_search(candidate_dist, lowerBound);
      } else {
        flag_stop_search =
            candidate_dist > lowerBound && top_candidates.size() == ef;
      }
    }

    if (flag_stop_search) {
      break;
    }

    candidate_set.pop();

    tableint current_node_id = current_node_pair.second;
    int *data = reinterpret_cast<int *>(get_linklist0(current_node_id));
    size_t size = getListCount(reinterpret_cast<linklistsizeint *>(data));

    if (collect_metrics) {
      metric_hops++;
      metric_distance_computations += size;
    }

#ifdef USE_SSE
    if (size > 0) {
      _mm_prefetch(reinterpret_cast<const char *>(visited_array + *(data + 1)),
                   _MM_HINT_T0);
      _mm_prefetch(
          reinterpret_cast<const char *>(visited_array + *(data + 1) + 64),
          _MM_HINT_T0);
      _mm_prefetch(data_level0_memory_ +
                       (*(data + 1)) * size_data_per_element_ + offsetData_,
                   _MM_HINT_T0);
    }
    if (size > 1) {
      _mm_prefetch(reinterpret_cast<const char *>(data + 2), _MM_HINT_T0);
    }
#endif

    for (size_t j = 1; j <= size; j++) {
      int candidate_id = *(data + j);

#ifdef USE_SSE
      if (j + 1 <= size) {
        _mm_prefetch(
            reinterpret_cast<const char *>(visited_array + *(data + j + 1)),
            _MM_HINT_T0);
        _mm_prefetch(data_level0_memory_ +
                         (*(data + j + 1)) * size_data_per_element_ +
                         offsetData_,
                     _MM_HINT_T0);
      }
#endif

      if (!(visited_array[candidate_id] == visited_array_tag)) {
        visited_array[candidate_id] = visited_array_tag;

        char *currObj1 = getDataByInternalId(candidate_id);
        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);

        bool flag_consider_candidate;
        if (!bare_bone_search && stop_condition) {
          flag_consider_candidate =
              stop_condition->should_consider_candidate(dist, lowerBound);
        } else {
          flag_consider_candidate =
              top_candidates.size() < ef || lowerBound > dist;
        }

        if (flag_consider_candidate) {
          candidate_set.emplace(-dist, candidate_id);

#ifdef USE_SSE
          if (!candidate_set.empty()) {
            _mm_prefetch(data_level0_memory_ +
                             candidate_set.top().second *
                                 size_data_per_element_ +
                             offsetLevel0_,
                         _MM_HINT_T0);
          }
#endif

          if (bare_bone_search ||
              (!isMarkedDeleted(candidate_id) &&
               ((!isIdAllowed) ||
                (*isIdAllowed)(getExternalLabel(candidate_id))))) {
            top_candidates.emplace(dist, candidate_id);
            if (!bare_bone_search && stop_condition) {
              stop_condition->add_point_to_result(
                  getExternalLabel(candidate_id), currObj1, dist);
            }
          }

          bool flag_remove_extra = false;
          if (!bare_bone_search && stop_condition) {
            flag_remove_extra = stop_condition->should_remove_extra();
          } else {
            flag_remove_extra = top_candidates.size() > ef;
          }

          while (flag_remove_extra && !top_candidates.empty()) {
            const auto [removed_dist, id] = top_candidates.top();
            top_candidates.pop();
            if (!bare_bone_search && stop_condition) {
              stop_condition->remove_point_from_result(
                  getExternalLabel(id), getDataByInternalId(id), removed_dist);
              flag_remove_extra = stop_condition->should_remove_extra();
            } else {
              flag_remove_extra = top_candidates.size() > ef;
            }
          }

          if (!top_candidates.empty())
            lowerBound = top_candidates.top().first;
        }
      }
    }
  }

  visited_list_pool_->releaseVisitedList(vl);
  return top_candidates;
}

template <typename dist_t>
std::priority_queue<std::pair<dist_t, labeltype>>
Builder<dist_t>::searchKnn(const void *query_data, size_t k,
                           BaseFilterFunctor *isIdAllowed) const {
  std::priority_queue<std::pair<dist_t, labeltype>> result;
  if (cur_element_count == 0)
    return result;

  tableint currObj = enterpoint_node_;
  dist_t curdist = fstdistfunc_(
      query_data, getDataByInternalId(enterpoint_node_), dist_func_param_);

  for (int level = maxlevel_; level > 0; level--) {
    bool changed = true;
    while (changed) {
      changed = false;
      unsigned int *data =
          reinterpret_cast<unsigned int *>(get_linklist(currObj, level));
      int size = getListCount(reinterpret_cast<linklistsizeint *>(data));
      metric_hops++;
      metric_distance_computations += size;

      tableint *datal = (tableint *)(data + 1);
      for (int i = 0; i < size; i++) {
        tableint cand = datal[i];
        dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand),
                                dist_func_param_);

        if (d < curdist) {
          curdist = d;
          currObj = cand;
          changed = true;
        }
      }
    }
  }

  std::priority_queue<std::pair<dist_t, tableint>,
                      std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
      top_candidates;
  bool bare_bone_search = !num_deleted_ && !isIdAllowed;
  if (bare_bone_search) {
    top_candidates = searchBaseLayerST<true>(currObj, query_data,
                                             std::max(getEf(), k), isIdAllowed);
  } else {
    top_candidates = searchBaseLayerST<false>(
        currObj, query_data, std::max(getEf(), k), isIdAllowed);
  }

  while (top_candidates.size() > k) {
    top_candidates.pop();
  }
  while (top_candidates.size() > 0) {
    auto rez = top_candidates.top();
    result.push(
        std::pair<dist_t, labeltype>(rez.first, getExternalLabel(rez.second)));
    top_candidates.pop();
  }
  return result;
}

template <typename dist_t>
std::vector<std::pair<dist_t, labeltype>>
Builder<dist_t>::searchStopConditionClosest(
    const void *query_data, BaseSearchStopCondition<dist_t> &stop_condition,
    BaseFilterFunctor *isIdAllowed) const {
  std::vector<std::pair<dist_t, labeltype>> result;
  if (cur_element_count == 0)
    return result;

  tableint currObj = enterpoint_node_;
  dist_t curdist = fstdistfunc_(
      query_data, getDataByInternalId(enterpoint_node_), dist_func_param_);

  for (int level = maxlevel_; level > 0; level--) {
    bool changed = true;
    while (changed) {
      changed = false;
      unsigned int *data =
          reinterpret_cast<unsigned int *>(get_linklist(currObj, level));
      int size = getListCount(reinterpret_cast<linklistsizeint *>(data));
      metric_hops++;
      metric_distance_computations += size;

      tableint *datal = (tableint *)(data + 1);
      for (int i = 0; i < size; i++) {
        tableint cand = datal[i];
        dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand),
                                dist_func_param_);

        if (d < curdist) {
          curdist = d;
          currObj = cand;
          changed = true;
        }
      }
    }
  }

  auto top_candidates = searchBaseLayerST<false>(currObj, query_data, 0,
                                                 isIdAllowed, &stop_condition);

  size_t sz = top_candidates.size();
  result.resize(sz);
  while (!top_candidates.empty()) {
    result[--sz] = top_candidates.top();
    top_candidates.pop();
  }

  stop_condition.filter_results(result);
  return result;
}

template <typename dist_t>
template <typename data_t>
std::vector<data_t> Builder<dist_t>::getDataByLabel(labeltype label) const {
  std::unique_lock<std::mutex> lock_label(getLabelOpMutex(label));

  std::unique_lock<std::mutex> lock_table(label_lookup_lock);
  auto search = label_lookup_.find(label);
  if (search == label_lookup_.end() || isMarkedDeleted(search->second)) {
    throw std::runtime_error("Label not found");
  }
  tableint internalId = search->second;
  lock_table.unlock();

  char *data_ptrv = getDataByInternalId(internalId);
  size_t dim = *((size_t *)dist_func_param_);
  std::vector<data_t> data;
  data.reserve(dim);
  data_t *data_ptr = (data_t *)data_ptrv;
  for (size_t i = 0; i < dim; i++) {
    data.push_back(*data_ptr);
    data_ptr += 1;
  }
  return data;
}

} // namespace cxl_vector::hnsw
