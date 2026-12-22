#pragma once

#include "builder.h"

namespace cxl_vector::hnsw {

template <typename dist_t>
void Builder<dist_t>::markDeletedInternal(tableint internalId) {
  assert(internalId < cur_element_count);
  if (!isMarkedDeleted(internalId)) {
    unsigned char *ll_cur = ((unsigned char *)get_linklist0(internalId)) + 2;
    *ll_cur |= DELETE_MARK;
    num_deleted_ += 1;
    if (allow_replace_deleted_) {
      std::unique_lock<std::mutex> lock_deleted_elements(deleted_elements_lock);
      deleted_elements.insert(internalId);
    }
  } else {
    throw std::runtime_error("Element is already deleted");
  }
}

template <typename dist_t>
void Builder<dist_t>::unmarkDeletedInternal(tableint internalId) {
  assert(internalId < cur_element_count);
  if (isMarkedDeleted(internalId)) {
    unsigned char *ll_cur = ((unsigned char *)get_linklist0(internalId)) + 2;
    *ll_cur &= ~DELETE_MARK;
    num_deleted_ -= 1;
    if (allow_replace_deleted_) {
      std::unique_lock<std::mutex> lock_deleted_elements(deleted_elements_lock);
      deleted_elements.erase(internalId);
    }
  } else {
    throw std::runtime_error("Element is not deleted");
  }
}

template <typename dist_t> void Builder<dist_t>::markDelete(labeltype label) {
  std::unique_lock<std::mutex> lock_label(getLabelOpMutex(label));
  std::unique_lock<std::mutex> lock_table(label_lookup_lock);
  auto search = label_lookup_.find(label);
  if (search == label_lookup_.end()) {
    throw std::runtime_error("Label not found");
  }
  tableint internalId = search->second;
  lock_table.unlock();
  markDeletedInternal(internalId);
}

template <typename dist_t> void Builder<dist_t>::unmarkDelete(labeltype label) {
  std::unique_lock<std::mutex> lock_label(getLabelOpMutex(label));
  std::unique_lock<std::mutex> lock_table(label_lookup_lock);
  auto search = label_lookup_.find(label);
  if (search == label_lookup_.end()) {
    throw std::runtime_error("Label not found");
  }
  tableint internalId = search->second;
  lock_table.unlock();
  unmarkDeletedInternal(internalId);
}

template <typename dist_t>
std::vector<tableint>
Builder<dist_t>::getConnectionsWithLock(tableint internalId, int level) {
  std::unique_lock<std::mutex> lock(getLinkListMutex(internalId));
  unsigned int *data = reinterpret_cast<unsigned int *>(
      get_linklist_at_level(internalId, level));
  int size = getListCount(reinterpret_cast<linklistsizeint *>(data));

  std::vector<tableint> result(size);
  tableint *ll = reinterpret_cast<tableint *>(data + 1);
  std::memcpy(result.data(), ll, size * sizeof(tableint));
  return result;
}

template <typename dist_t>
void Builder<dist_t>::updatePoint(const void *dataPoint, tableint internalId,
                                  float updateNeighborProbability) {
  std::memcpy(getDataByInternalId(internalId), dataPoint, data_size_);

  int maxLevelCopy = maxlevel_;
  tableint entryPointCopy = enterpoint_node_;

  if (entryPointCopy == internalId && cur_element_count == 1)
    return;

  int elemLevel = element_levels_[internalId];
  std::uniform_real_distribution<float> distribution(0.0, 1.0);

  for (int layer = 0; layer <= elemLevel; layer++) {
    std::unordered_set<tableint> sCand;
    std::unordered_set<tableint> sNeigh;
    std::vector<tableint> listOneHop =
        getConnectionsWithLock(internalId, layer);
    if (listOneHop.empty())
      continue;

    sCand.insert(internalId);

    for (auto &&elOneHop : listOneHop) {
      sCand.insert(elOneHop);

      if (distribution(update_probability_generator_) >
          updateNeighborProbability)
        continue;

      sNeigh.insert(elOneHop);

      std::vector<tableint> listTwoHop =
          getConnectionsWithLock(elOneHop, layer);
      for (auto &&elTwoHop : listTwoHop) {
        sCand.insert(elTwoHop);
      }
    }

    for (auto &&neigh : sNeigh) {
      size_t size =
          sCand.find(neigh) == sCand.end() ? sCand.size() : sCand.size() - 1;
      size_t elementsToKeep = std::min(ef_construction_, size);
      LightweightResultHeap candidates(elementsToKeep > 0 ? elementsToKeep : 1);

      for (auto &&cand : sCand) {
        if (cand == neigh)
          continue;

        dist_t distance =
            fstdistfunc_(getDataByInternalId(neigh), getDataByInternalId(cand),
                         dist_func_param_);

        if (candidates.size() < elementsToKeep) {
          candidates.push(
              {static_cast<float>(distance), static_cast<uint32_t>(cand)});
        } else if (elementsToKeep > 0 &&
                   distance < static_cast<dist_t>(candidates.top().first)) {
          candidates.pop();
          candidates.push(
              {static_cast<float>(distance), static_cast<uint32_t>(cand)});
        }
      }

      getNeighborsByHeuristic2(candidates, layer == 0 ? maxM0_ : maxM_);

      {
        std::unique_lock<std::mutex> lock(getLinkListMutex(neigh));
        linklistsizeint *ll_cur = get_linklist_at_level(neigh, layer);
        size_t candSize = candidates.size();
        setListCount(ll_cur, candSize);
        tableint *data = (tableint *)(ll_cur + 1);
        for (size_t idx = 0; idx < candSize; idx++) {
          data[idx] = static_cast<tableint>(candidates.top().second);
          candidates.pop();
        }
      }
    }
  }

  repairConnectionsForUpdate(dataPoint, entryPointCopy, internalId, elemLevel,
                             maxLevelCopy);
}

template <typename dist_t>
void Builder<dist_t>::repairConnectionsForUpdate(const void *dataPoint,
                                                 tableint entryPointInternalId,
                                                 tableint dataPointInternalId,
                                                 int dataPointLevel,
                                                 int maxLevel) {
  tableint currObj = entryPointInternalId;
  if (dataPointLevel < maxLevel) {
    dist_t curdist =
        fstdistfunc_(dataPoint, getDataByInternalId(currObj), dist_func_param_);

    for (int level = maxLevel; level > dataPointLevel; level--) {
      bool changed = true;
      while (changed) {
        changed = false;
        unsigned int *data = nullptr;
        std::unique_lock<std::mutex> lock(getLinkListMutex(currObj));
        data = reinterpret_cast<unsigned int *>(
            get_linklist_at_level(currObj, level));
        int size = getListCount(reinterpret_cast<linklistsizeint *>(data));
        tableint *datal = (tableint *)(data + 1);

#ifdef USE_SSE
        if (size > 0) {
          _mm_prefetch(getDataByInternalId(*datal), _MM_HINT_T0);
        }
#endif

        for (int i = 0; i < size; i++) {
#ifdef USE_SSE
          if (i + 1 < size) {
            _mm_prefetch(getDataByInternalId(*(datal + i + 1)), _MM_HINT_T0);
          }
#endif
          tableint cand = datal[i];
          dist_t d = fstdistfunc_(dataPoint, getDataByInternalId(cand),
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

  if (dataPointLevel > maxLevel)
    throw std::runtime_error(
        "Level of item to be updated cannot be bigger than max level");

  for (int level = dataPointLevel; level >= 0; level--) {
    auto topCandidates = searchBaseLayer(currObj, dataPoint, level);
    LightweightResultHeap filteredTopCandidates(
        ef_construction_ > 0 ? ef_construction_ : 1);

    while (!topCandidates.empty()) {
      if (static_cast<tableint>(topCandidates.top().second) !=
          dataPointInternalId) {
        filteredTopCandidates.push(topCandidates.top());
      }
      topCandidates.pop();
    }

    if (filteredTopCandidates.size() > 0) {
      bool epDeleted = isMarkedDeleted(entryPointInternalId);
      if (epDeleted) {
        filteredTopCandidates.push(
            {static_cast<float>(fstdistfunc_(
                 dataPoint, getDataByInternalId(entryPointInternalId),
                 dist_func_param_)),
             static_cast<uint32_t>(entryPointInternalId)});
      }

      currObj = mutuallyConnectNewElement(dataPoint, dataPointInternalId,
                                          filteredTopCandidates, level, true);
    }
  }
}

template <typename dist_t>
void Builder<dist_t>::resizeIndex(size_t new_max_elements) {
  if (new_max_elements < cur_element_count)
    throw std::runtime_error(
        "Cannot resize, max element is less than the current number of "
        "elements");

  visited_list_pool_.reset(new VisitedListPool(1, new_max_elements));

  element_levels_.resize(new_max_elements);
  std::vector<std::mutex>(new_max_elements).swap(link_list_locks_);

  char *data_level0_memory_new = (char *)realloc(
      data_level0_memory_, new_max_elements * size_data_per_element_);
  if (data_level0_memory_new == nullptr)
    throw std::runtime_error(
        "Not enough memory: resizeIndex failed to allocate base layer");
  data_level0_memory_ = data_level0_memory_new;

  char **linkLists_new =
      (char **)realloc(linkLists_, sizeof(void *) * new_max_elements);
  if (linkLists_new == nullptr)
    throw std::runtime_error(
        "Not enough memory: resizeIndex failed to allocate other layers");
  linkLists_ = linkLists_new;

  for (size_t i = max_elements_; i < new_max_elements; ++i) {
    linkLists_[i] = nullptr;
  }

  max_elements_ = new_max_elements;
}

} // namespace cxl_vector::hnsw
