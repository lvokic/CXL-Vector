#pragma once

#include "builder.h"

namespace cxl_vector::hnsw {

template <typename dist_t>
void Builder<dist_t>::getNeighborsByHeuristic2(
    LightweightResultHeap &top_candidates, const size_t M) {
  if (top_candidates.size() < M) {
    return;
  }

  LightweightFrontierHeap queue_closest(top_candidates.size());
  std::vector<LightweightValueType> return_list;
  return_list.reserve(M);

  while (!top_candidates.empty()) {
    auto current = top_candidates.top();
    queue_closest.push(current);
    top_candidates.pop();
  }

  while (!queue_closest.empty()) {
    if (return_list.size() >= M)
      break;

    auto current_pair = queue_closest.top();
    dist_t dist_to_query = static_cast<dist_t>(current_pair.first);
    queue_closest.pop();

    bool good = true;

    for (auto second_pair : return_list) {
      dist_t curdist = fstdistfunc_(
          getDataByInternalId(static_cast<tableint>(second_pair.second)),
          getDataByInternalId(static_cast<tableint>(current_pair.second)),
          dist_func_param_);
      if (curdist < dist_to_query) {
        good = false;
        break;
      }
    }

    if (good) {
      return_list.push_back(current_pair);
    }
  }

  LightweightResultHeap rebuilt(M > 0 ? M : 1);
  for (auto current_pair : return_list) {
    rebuilt.push(current_pair);
  }
  top_candidates = std::move(rebuilt);
}

template <typename dist_t>
tableint Builder<dist_t>::mutuallyConnectNewElement(
    const void * /*data_point*/, tableint cur_c,
    LightweightResultHeap &top_candidates, int level, bool isUpdate) {
  size_t Mcurmax = level ? maxM_ : maxM0_;
  getNeighborsByHeuristic2(top_candidates, M_);

  if (top_candidates.size() > M_) {
    throw std::runtime_error(
        "Should not be more than M_ candidates returned by heuristic");
  }

  std::vector<tableint> selectedNeighbors;
  selectedNeighbors.reserve(M_);

  while (!top_candidates.empty()) {
    selectedNeighbors.push_back(
        static_cast<tableint>(top_candidates.top().second));
    top_candidates.pop();
  }

  tableint next_closest_entry_point =
      selectedNeighbors.empty() ? cur_c : selectedNeighbors.back();

  {
    std::unique_lock<std::mutex> lock(getLinkListMutex(cur_c), std::defer_lock);
    if (isUpdate) {
      lock.lock();
    }

    linklistsizeint *ll_cur;
    if (level == 0)
      ll_cur = get_linklist0(cur_c);
    else
      ll_cur = get_linklist(cur_c, level);

    if (*ll_cur && !isUpdate) {
      throw std::runtime_error(
          "The newly inserted element should have blank link list");
    }

    setListCount(ll_cur, selectedNeighbors.size());
    tableint *data = (tableint *)(ll_cur + 1);

    for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
      if (data[idx] && !isUpdate) {
        throw std::runtime_error("Possible memory corruption");
      }
      if (level > element_levels_[selectedNeighbors[idx]]) {
        throw std::runtime_error(
            "Trying to make a link on a non-existent level");
      }

      data[idx] = selectedNeighbors[idx];
    }
  }

  for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
    tableint neigh = selectedNeighbors[idx];
    std::unique_lock<std::mutex> lock(getLinkListMutex(neigh));

    linklistsizeint *ll_other;
    if (level == 0)
      ll_other = get_linklist0(neigh);
    else
      ll_other = get_linklist(neigh, level);

    size_t sz_link_list_other = getListCount(ll_other);

    if (sz_link_list_other > Mcurmax)
      throw std::runtime_error("Bad value of sz_link_list_other");
    if (neigh == cur_c)
      throw std::runtime_error("Trying to connect an element to itself");
    if (level > element_levels_[neigh])
      throw std::runtime_error("Trying to make a link on a non-existent level");

    tableint *data = (tableint *)(ll_other + 1);

    bool is_cur_c_present = false;
    if (isUpdate) {
      for (size_t j = 0; j < sz_link_list_other; j++) {
        if (data[j] == cur_c) {
          is_cur_c_present = true;
          break;
        }
      }
    }

    if (!is_cur_c_present) {
      if (sz_link_list_other < Mcurmax) {
        data[sz_link_list_other] = cur_c;
        setListCount(ll_other, sz_link_list_other + 1);
      } else {
        dist_t d_max =
            fstdistfunc_(getDataByInternalId(cur_c), getDataByInternalId(neigh),
                         dist_func_param_);

        LightweightResultHeap candidates((Mcurmax + 1) > 0 ? (Mcurmax + 1) : 1);
        candidates.push(
            {static_cast<float>(d_max), static_cast<uint32_t>(cur_c)});

        for (size_t j = 0; j < sz_link_list_other; j++) {
          candidates.push({static_cast<float>(fstdistfunc_(
                               getDataByInternalId(data[j]),
                               getDataByInternalId(neigh), dist_func_param_)),
                           static_cast<uint32_t>(data[j])});
        }

        getNeighborsByHeuristic2(candidates, Mcurmax);

        int indx = 0;
        while (!candidates.empty()) {
          data[indx] = static_cast<tableint>(candidates.top().second);
          candidates.pop();
          indx++;
        }

        setListCount(ll_other, indx);
      }
    }
  }

  return next_closest_entry_point;
}

template <typename dist_t>
void Builder<dist_t>::addPoint(const void *data_point, labeltype label,
                               bool replace_deleted) {
  if ((allow_replace_deleted_ == false) && (replace_deleted == true)) {
    throw std::runtime_error(
        "Replacement of deleted elements is disabled in constructor");
  }

  std::unique_lock<std::mutex> lock_label(getLabelOpMutex(label));
  if (!replace_deleted) {
    addPoint(data_point, label, -1);
    return;
  }

  tableint internal_id_replaced;
  std::unique_lock<std::mutex> lock_deleted_elements(deleted_elements_lock);
  bool is_vacant_place = !deleted_elements.empty();
  if (is_vacant_place) {
    internal_id_replaced = *deleted_elements.begin();
    deleted_elements.erase(internal_id_replaced);
  }
  lock_deleted_elements.unlock();

  if (!is_vacant_place) {
    addPoint(data_point, label, -1);
  } else {
    labeltype label_replaced = getExternalLabel(internal_id_replaced);
    setExternalLabel(internal_id_replaced, label);

    std::unique_lock<std::mutex> lock_table(label_lookup_lock);
    label_lookup_.erase(label_replaced);
    label_lookup_[label] = internal_id_replaced;
    lock_table.unlock();

    unmarkDeletedInternal(internal_id_replaced);
    updatePoint(data_point, internal_id_replaced, 1.0);
  }
}

template <typename dist_t>
tableint Builder<dist_t>::addPoint(const void *data_point, labeltype label,
                                   int level) {
  tableint cur_c = 0;
  int curlevel;
  {
    std::unique_lock<std::mutex> lock_table(label_lookup_lock);
    auto search = label_lookup_.find(label);
    if (search != label_lookup_.end()) {
      tableint existingInternalId = search->second;
      if (allow_replace_deleted_) {
        if (isMarkedDeleted(existingInternalId)) {
          throw std::runtime_error(
              "Can't use addPoint to update deleted elements if replacement "
              "of deleted elements is enabled.");
        }
      }
      lock_table.unlock();

      if (isMarkedDeleted(existingInternalId)) {
        unmarkDeletedInternal(existingInternalId);
      }
      updatePoint(data_point, existingInternalId, 1.0);

      return existingInternalId;
    }

    if (cur_element_count >= max_elements_) {
      throw std::runtime_error(
          "The number of elements exceeds the specified limit");
    }

    cur_c = cur_element_count;
    cur_element_count++;
    label_lookup_[label] = cur_c;
    // Assign the random level under the same lock as the internal ID.
    curlevel = level > 0 ? level : getRandomLevel(mult_);
  }

  // A new highest-level insertion also locks existing neighbor lists.
  // Always acquire the entry-point lock before any node lock.
  std::unique_lock<std::mutex> entry_lock(global);
  const int maxlevelcopy = maxlevel_;
  const tableint enterpoint_copy = enterpoint_node_;
  if (curlevel <= maxlevelcopy)
    entry_lock.unlock();

  std::unique_lock<std::mutex> lock_el(getLinkListMutex(cur_c));
  element_levels_[cur_c] = curlevel;
  tableint currObj = enterpoint_copy;

  std::memset(data_level0_memory_ + cur_c * size_data_per_element_ +
                  offsetLevel0_,
              0, size_data_per_element_);

  std::memcpy(getExternalLabeLp(cur_c), &label, sizeof(labeltype));
  std::memcpy(getDataByInternalId(cur_c), data_point, data_size_);

  if (curlevel) {
    linkLists_[cur_c] = (char *)malloc(size_links_per_element_ * curlevel + 1);
    if (linkLists_[cur_c] == nullptr)
      throw std::runtime_error(
          "Not enough memory: addPoint failed to allocate linklist");
    std::memset(linkLists_[cur_c], 0, size_links_per_element_ * curlevel + 1);
  }

  if ((signed)currObj != -1) {
    if (curlevel < maxlevelcopy) {
      dist_t curdist = fstdistfunc_(data_point, getDataByInternalId(currObj),
                                    dist_func_param_);
      for (int level = maxlevelcopy; level > curlevel; level--) {
        bool changed = true;
        while (changed) {
          changed = false;
          unsigned int *data = nullptr;
          std::unique_lock<std::mutex> lock(getLinkListMutex(currObj));
          data = reinterpret_cast<unsigned int *>(get_linklist(currObj, level));
          int size = getListCount(reinterpret_cast<linklistsizeint *>(data));

          tableint *datal = (tableint *)(data + 1);
          for (int i = 0; i < size; i++) {
            tableint cand = datal[i];
            dist_t d = fstdistfunc_(data_point, getDataByInternalId(cand),
                                    dist_func_param_);
            if (d < curdist) {
              curdist = d;
              currObj = cand;
              changed = true;
            }
          }
        }
      }
    }

    bool epDeleted = isMarkedDeleted(enterpoint_copy);
    for (int level = std::min(curlevel, maxlevelcopy); level >= 0; level--) {
      if (level > maxlevelcopy || level < 0)
        throw std::runtime_error("Level error");

      auto top_candidates = searchBaseLayer(currObj, data_point, level);
      if (epDeleted) {
        top_candidates.push(
            {static_cast<float>(
                 fstdistfunc_(data_point, getDataByInternalId(enterpoint_copy),
                              dist_func_param_)),
             static_cast<uint32_t>(enterpoint_copy)});
      }
      currObj = mutuallyConnectNewElement(data_point, cur_c, top_candidates,
                                          level, false);
    }
  } else {
    enterpoint_node_ = 0;
    maxlevel_ = curlevel;
  }

  if (curlevel > maxlevelcopy) {
    enterpoint_node_ = cur_c;
    maxlevel_ = curlevel;
  }

  return cur_c;
}

} // namespace cxl_vector::hnsw
