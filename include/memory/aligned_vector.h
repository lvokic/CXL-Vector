#pragma once

#include "memory/config.h"

#include <limits>
#include <new>
#include <vector>

namespace cxl_vector {

// Reusable SIMD scratch buffers. Index segments use CxlAllocator instead.
template <class T> struct CacheLineAllocator {
  using value_type = T;
  static constexpr std::align_val_t kAlignment{alignment::CACHE_LINE_SIZE};
  static_assert(alignof(T) <= alignment::CACHE_LINE_SIZE);

  CacheLineAllocator() = default;
  template <class U>
  CacheLineAllocator(const CacheLineAllocator<U> &) noexcept {}

  T *allocate(std::size_t n) {
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::bad_array_new_length();
    return static_cast<T *>(::operator new(n * sizeof(T), kAlignment));
  }

  void deallocate(T *p, std::size_t) noexcept {
    ::operator delete(p, kAlignment);
  }

  template <class U>
  bool operator==(const CacheLineAllocator<U> &) const noexcept {
    return true;
  }
};

template <class T> using AlignedVector = std::vector<T, CacheLineAllocator<T>>;

} // namespace cxl_vector
