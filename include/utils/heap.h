#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace cxl_vector::utils {

using dist_t = float;
using ValueType = std::pair<dist_t, uint32_t>;

// The bounded result heap keeps the worst retained distance at the root.

class DynamicResultHeap {
public:
  explicit DynamicResultHeap(size_t max_size) : max_size_(max_size), size_(0) {
    data_.resize(max_size);
  }

  [[nodiscard]] inline bool empty() const noexcept { return size_ == 0; }
  [[nodiscard]] inline size_t size() const noexcept { return size_; }
  [[nodiscard]] inline const ValueType &top() const noexcept {
    return data_[0];
  }

  inline void reset(size_t max_size) {
    max_size_ = max_size;
    size_ = 0;
    if (data_.size() < max_size_) {
      data_.resize(max_size_);
    }
  }

  inline void push(const ValueType &value) noexcept {
    if (size_ < max_size_) {
      shift_up(size_++, value);
    } else if (value.first < data_[0].first) {
      shift_down(0, value);
    }
  }

  inline void pop() noexcept {
    if (size_ > 0) {
      --size_;
      if (size_ > 0) {
        shift_down(0, data_[size_]);
      }
    }
  }

  void clear() noexcept { size_ = 0; }

  // Consume the active range without copying. The next heap mutation
  // may overwrite these entries or invalidate the span.
  std::span<ValueType> take_unordered() noexcept {
    return {data_.data(), std::exchange(size_, 0)};
  }

  // Reuse the rescored prefix returned by take_unordered(). Push only
  // touches the current and earlier slots. Pop fills the freed tail in order.
  std::span<ValueType> sort_prefix(size_t count, size_t k) noexcept {
    assert(empty() && count <= data_.size() && k > 0 && k <= data_.size());
    max_size_ = k;
    for (size_t i = 0; i < count; ++i) {
      const auto item = data_[i];
      push(item);
    }
    const auto kept = size_;
    while (!empty()) {
      const auto worst = top();
      pop();
      data_[size_] = worst;
    }
    return {data_.data(), kept};
  }

  auto begin() { return data_.begin(); }
  auto end() { return data_.begin() + size_; }
  auto begin() const { return data_.begin(); }
  auto end() const { return data_.begin() + size_; }

private:
  std::vector<ValueType> data_;
  size_t max_size_;
  size_t size_;

  inline void shift_up(size_t idx, const ValueType &val) noexcept {
    ValueType *__restrict__ ptr = data_.data();
    while (idx > 0) {
      const size_t parent = (idx - 1) >> 1;
      if (ptr[parent].first < val.first) {
        ptr[idx] = ptr[parent];
        idx = parent;
      } else {
        break;
      }
    }
    ptr[idx] = val;
  }

  inline void shift_down(size_t idx, const ValueType &val) noexcept {
    ValueType *__restrict__ ptr = data_.data();
    const size_t half = size_ >> 1;
    while (idx < half) {
      const size_t left = (idx << 1) + 1;
      const size_t right = left + 1;
      size_t largest = left;

      if (right < size_ && ptr[right].first > ptr[left].first) {
        largest = right;
      }

      if (ptr[largest].first > val.first) {
        ptr[idx] = ptr[largest];
        idx = largest;
      } else {
        break;
      }
    }
    ptr[idx] = val;
  }
};

// The frontier heap returns the nearest candidate to expand next.

class DynamicFrontierHeap {
public:
  explicit DynamicFrontierHeap(size_t initial_capacity) : size_(0) {
    // Always start with at least kMinCapacity slots so that typical HNSW
    // level-0 searches never realloc mid-loop.  The frontier for
    // ef in [16..128] typically peaks at several hundred entries, so we
    // bump the floor to 1024 regardless of `initial_capacity`.
    data_.resize(std::max(initial_capacity, kMinCapacity));
  }

  [[nodiscard]] inline bool empty() const noexcept { return size_ == 0; }
  [[nodiscard]] inline size_t size() const noexcept { return size_; }
  [[nodiscard]] inline const ValueType &top() const noexcept {
    return data_[0];
  }

  // Pre-grow the backing buffer to hold at least `n` elements without
  // reallocating.  Safe to call between queries (when size_ == 0).
  inline void reserve(size_t n) {
    if (n > data_.size()) {
      data_.resize(n);
    }
  }

  inline void push(const ValueType &value) {
    if (size_ >= data_.size()) {
      data_.resize(data_.size() * 2);
    }
    shift_up(size_++, value);
  }

  inline void pop() noexcept {
    if (size_ > 0) {
      --size_;
      if (size_ > 0) {
        shift_down(0, data_[size_]);
      }
    }
  }

  void clear() noexcept { size_ = 0; }

private:
  static constexpr size_t kMinCapacity = 1024;

  std::vector<ValueType> data_;
  size_t size_;

  inline void shift_up(size_t idx, const ValueType &val) noexcept {
    ValueType *__restrict__ ptr = data_.data();
    while (idx > 0) {
      const size_t parent = (idx - 1) >> 1;
      if (ptr[parent].first > val.first) {
        ptr[idx] = ptr[parent];
        idx = parent;
      } else {
        break;
      }
    }
    ptr[idx] = val;
  }

  inline void shift_down(size_t idx, const ValueType &val) noexcept {
    ValueType *__restrict__ ptr = data_.data();
    const size_t half = size_ >> 1;
    while (idx < half) {
      const size_t left = (idx << 1) + 1;
      const size_t right = left + 1;
      size_t smallest = left;

      if (right < size_ && ptr[right].first < ptr[left].first) {
        smallest = right;
      }

      if (ptr[smallest].first < val.first) {
        ptr[idx] = ptr[smallest];
        idx = smallest;
      } else {
        break;
      }
    }
    ptr[idx] = val;
  }
};

} // namespace cxl_vector::utils
