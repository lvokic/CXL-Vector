#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace cxl_vector {

enum class DataType : uint32_t { Float32 = 0, UInt8 = 1 };

struct NumaNodes {
  int dram_node;
  int cxl_node;
};

enum class Backend { HNSW, NSG };
enum class Metric { L2, IP };

// ceil(6*k/5), with no floating point rounding or overflowing product.
constexpr std::size_t rerank_budget(std::size_t k) {
  const auto extra = k / 5 + (k % 5 != 0);
  if (k > std::numeric_limits<std::size_t>::max() - extra)
    throw std::overflow_error("Rerank budget overflows size_t");
  return k + extra;
}

constexpr std::size_t effective_search_width(std::size_t k, std::size_t width) {
  return std::max(width, rerank_budget(k));
}

struct SearchParams {
  std::size_t k{10};
  std::size_t search_width{64};
  int threads{0}; // Zero uses all allowed CPUs on the compute node.

  constexpr std::size_t effective_width() const {
    return effective_search_width(k, search_width);
  }
};

} // namespace cxl_vector
