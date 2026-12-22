#pragma once

#include "hnsw/index.h"
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace cxl_vector::hnsw {

// Offline access only. The caller must exclude other edits and queries.
// Build the reverse mapping here so serving a compact file needs no hash table.
template <typename T> class IndexEditor {
  Index<T> &index_;
  std::unordered_map<labeltype, tableint> labels_;

  tableint lookup(labeltype label) const {
    auto it = labels_.find(label);
    if (it == labels_.end())
      throw std::runtime_error("Label not found");
    return it->second;
  }

public:
  explicit IndexEditor(Index<T> &index) : index_(index) {
    labels_.reserve(index.size());
    for (size_t id = 0; id < index.size(); ++id) {
      if (!labels_.emplace(index.getExternalLabel(id), id).second)
        throw std::invalid_argument("Duplicate HNSW external label");
    }
  }
  IndexEditor(const IndexEditor &) = delete;
  IndexEditor &operator=(const IndexEditor &) = delete;

  void setExternalLabel(tableint id, labeltype label) {
    if (id >= index_.size())
      throw std::out_of_range("HNSW node ID out of range");
    validate_label(label);
    const auto old = index_.getExternalLabel(id);
    if (old == label)
      return;
    if (!labels_.emplace(label, id).second)
      throw std::invalid_argument("Duplicate HNSW external label");
    index_.storage_.setLabel(id, label);
    labels_.erase(old);
  }

  void markDelete(labeltype label) {
    const auto id = lookup(label);
    if (index_.isMarkedDeleted(id))
      throw std::runtime_error("Element is already deleted");
    index_.storage_.markDeleted(id);
  }

  void unmarkDelete(labeltype label) {
    const auto id = lookup(label);
    if (!index_.isMarkedDeleted(id))
      throw std::runtime_error("Element is not deleted");
    index_.storage_.unmarkDeleted(id);
  }

  template <typename Scalar>
  std::vector<Scalar> getDataByLabel(labeltype label) const {
    if constexpr (!std::is_same_v<Scalar, typename Index<T>::Scalar>)
      throw std::invalid_argument("Requested vector type does not match index");
    const auto id = lookup(label);
    if (index_.isMarkedDeleted(id))
      throw std::runtime_error("Label not found");
    std::vector<Scalar> data(index_.dim());
    std::memcpy(data.data(), index_.storage_.getVector(id),
                data.size() * sizeof(Scalar));
    return data;
  }

  std::vector<tableint> neighbors(tableint id, int level) const {
    if (id >= index_.size() || level < 0 ||
        level > index_.storage_.getLevel(id))
      throw std::out_of_range("Invalid HNSW node or level");
    const auto span = level ? index_.storage_.getUpperNeighborSpan(id, level)
                            : index_.storage_.getLevel0NeighborSpan(id);
    if (!span.count)
      return {};
    return {span.ptr, span.ptr + span.count};
  }
};

} // namespace cxl_vector::hnsw
