#pragma once

// Runtime NUMA topology detection.
//
// Model: a CXL memory expander appears as a CPU-less NUMA node. Detection
// classifies every configured node with memory as either a compute node
// (has CPUs eligible under the current affinity mask) or a CXL node (no
// CPUs), then picks the (compute, cxl) pair with minimal NUMA distance.
// Explicit DRAM mode uses the process memory policy without NUMA binding.

#include "memory/config.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <climits>
#include <cstddef>
#include <cstdlib>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#if defined(CXL_VECTOR_HAVE_NUMA)
#include <numa.h>
#include <sched.h>
#endif

namespace cxl_vector {
namespace numa {

struct RuntimePlacement {
  bool tiered{false};
  int compute_node{-1};
  int cxl_node{-1};
  int distance{-1};
  std::vector<int> compute_cpus;
};

class NumaTopologyProvider {
public:
  virtual ~NumaTopologyProvider() = default;

  virtual std::vector<int> configured_nodes() const = 0;
  virtual long long memory_bytes(int node) const = 0;
  virtual std::vector<int> cpus(int node) const = 0;
  virtual int distance(int from, int to) const = 0;
  virtual std::vector<int> allowed_cpus() const = 0;
};

namespace detail {

inline void sort_unique(std::vector<int> &values) {
  std::sort(values.begin(), values.end());
  values.erase(std::unique(values.begin(), values.end()), values.end());
}

inline std::vector<int>
normalize_memory_allowed_nodes(int configured_node_count,
                               std::vector<int> memory_allowed_nodes) {
  if (configured_node_count <= 0)
    return {};
  memory_allowed_nodes.erase(std::remove_if(memory_allowed_nodes.begin(),
                                            memory_allowed_nodes.end(),
                                            [](int node) { return node < 0; }),
                             memory_allowed_nodes.end());
  sort_unique(memory_allowed_nodes);
  if (memory_allowed_nodes.size() >
      static_cast<std::size_t>(configured_node_count))
    return {};
  return memory_allowed_nodes;
}

#if defined(CXL_VECTOR_HAVE_NUMA)

struct NumaBitmaskDeleter {
  void operator()(bitmask *mask) const {
    if (mask != nullptr)
      numa_bitmask_free(mask);
  }
};

using NumaBitmaskPtr = std::unique_ptr<bitmask, NumaBitmaskDeleter>;

inline std::vector<int> read_allowed_cpus() {
  constexpr std::size_t bits_per_word = sizeof(unsigned long) * CHAR_BIT;
  const int configured_cpus = numa_num_configured_cpus();
  if (configured_cpus <= 0)
    return {};

  std::size_t cpu_capacity = static_cast<std::size_t>(configured_cpus);
  for (;;) {
    const std::size_t word_count =
        (cpu_capacity + bits_per_word - 1) / bits_per_word;
    std::vector<unsigned long> mask(word_count, 0);
    if (sched_getaffinity(0, mask.size() * sizeof(mask.front()),
                          reinterpret_cast<cpu_set_t *>(mask.data())) == 0) {
      std::vector<int> cpus;
      for (std::size_t cpu = 0; cpu < cpu_capacity; ++cpu) {
        if ((mask[cpu / bits_per_word] >> (cpu % bits_per_word)) & 1UL)
          cpus.push_back(static_cast<int>(cpu));
      }
      return cpus;
    }
    if (errno != EINVAL || cpu_capacity > static_cast<std::size_t>(INT_MAX) / 2)
      return {};
    cpu_capacity *= 2;
  }
}

class LibNumaTopologyProvider final : public NumaTopologyProvider {
public:
  LibNumaTopologyProvider() { load(); }

  std::vector<int> configured_nodes() const override {
    return valid_ ? nodes_ : std::vector<int>{};
  }

  long long memory_bytes(int node) const override {
    if (!valid_)
      return -1;
    const auto it = memory_bytes_.find(node);
    return it == memory_bytes_.end() ? -1 : it->second;
  }

  std::vector<int> cpus(int node) const override {
    if (!valid_)
      return {};
    const auto it = node_cpus_.find(node);
    return it == node_cpus_.end() ? std::vector<int>{} : it->second;
  }

  int distance(int from, int to) const override {
    return valid_ ? numa_distance(from, to) : -1;
  }

  std::vector<int> allowed_cpus() const override {
    return valid_ ? allowed_cpus_ : std::vector<int>{};
  }

private:
  void load() {
    if (numa_available() < 0)
      return;

    const int configured_node_count = numa_num_configured_nodes();
    if (configured_node_count <= 0 || numa_all_nodes_ptr == nullptr)
      return;

    std::vector<int> memory_allowed_nodes;
    for (unsigned long node = 0; node < numa_all_nodes_ptr->size; ++node) {
      if (!numa_bitmask_isbitset(numa_all_nodes_ptr, node))
        continue;
      if (node > static_cast<unsigned long>(INT_MAX))
        return;
      memory_allowed_nodes.push_back(static_cast<int>(node));
    }
    nodes_ = normalize_memory_allowed_nodes(configured_node_count,
                                            std::move(memory_allowed_nodes));
    if (nodes_.empty())
      return;

    allowed_cpus_ = read_allowed_cpus();
    if (allowed_cpus_.empty()) {
      nodes_.clear();
      return;
    }

    for (const int node : nodes_) {
      long long free_bytes = 0;
      const long long total_bytes = numa_node_size64(node, &free_bytes);
      if (total_bytes < 0) {
        nodes_.clear();
        return;
      }
      memory_bytes_.emplace(node, total_bytes);

      NumaBitmaskPtr cpu_mask(numa_allocate_cpumask());
      if (!cpu_mask || numa_node_to_cpus(node, cpu_mask.get()) != 0) {
        nodes_.clear();
        return;
      }
      std::vector<int> cpus;
      for (unsigned long cpu = 0; cpu < cpu_mask->size; ++cpu) {
        if (numa_bitmask_isbitset(cpu_mask.get(), cpu))
          cpus.push_back(static_cast<int>(cpu));
      }
      node_cpus_.emplace(node, std::move(cpus));
    }
    valid_ = true;
  }

  bool valid_{false};
  std::vector<int> nodes_;
  std::map<int, long long> memory_bytes_;
  std::map<int, std::vector<int>> node_cpus_;
  std::vector<int> allowed_cpus_;
};

#else

class LibNumaTopologyProvider final : public NumaTopologyProvider {
public:
  std::vector<int> configured_nodes() const override { return {}; }
  long long memory_bytes(int) const override { return -1; }
  std::vector<int> cpus(int) const override { return {}; }
  int distance(int, int) const override { return -1; }
  std::vector<int> allowed_cpus() const override { return {}; }
};

#endif

} // namespace detail

inline RuntimePlacement
select_runtime_placement(const NumaTopologyProvider &provider, int cpu = -1,
                         int memory = -1, std::size_t required_bytes = 0) {
  std::vector<int> nodes = provider.configured_nodes();
  std::vector<int> allowed_cpus = provider.allowed_cpus();
  detail::sort_unique(nodes);
  detail::sort_unique(allowed_cpus);
  if (nodes.empty() || allowed_cpus.empty())
    return {};

  std::vector<int> compute_nodes;
  std::vector<int> cxl_nodes;
  std::map<int, std::vector<int>> eligible_cpus;
  for (const int node : nodes) {
    if (provider.memory_bytes(node) <= 0)
      continue;

    std::vector<int> node_cpus = provider.cpus(node);
    detail::sort_unique(node_cpus);
    if (node_cpus.empty()) {
      // Memory without CPUs => CXL expander (or far memory) node.
      if ((memory < 0 || memory == node) &&
          static_cast<std::size_t>(provider.memory_bytes(node)) >=
              required_bytes)
        cxl_nodes.push_back(node);
      continue;
    }

    std::vector<int> eligible;
    std::set_intersection(node_cpus.begin(), node_cpus.end(),
                          allowed_cpus.begin(), allowed_cpus.end(),
                          std::back_inserter(eligible));
    if (!eligible.empty() && (cpu < 0 || cpu == node)) {
      compute_nodes.push_back(node);
      eligible_cpus.emplace(node, std::move(eligible));
    }
  }

  RuntimePlacement placement;
  std::tuple<int, long long, int, int> best;
  bool found = false;
  for (const int compute_node : compute_nodes) {
    for (const int cxl_node : cxl_nodes) {
      const int node_distance = provider.distance(compute_node, cxl_node);
      if (node_distance <= 0)
        continue;
      const auto candidate =
          std::make_tuple(node_distance, -provider.memory_bytes(cxl_node),
                          compute_node, cxl_node);
      if (!found || candidate < best) {
        best = candidate;
        found = true;
      }
    }
  }
  if (!found)
    return placement;

  placement.tiered = true;
  placement.distance = std::get<0>(best);
  placement.compute_node = std::get<2>(best);
  placement.cxl_node = std::get<3>(best);
  placement.compute_cpus = eligible_cpus.at(placement.compute_node);
  return placement;
}

inline RuntimePlacement detect_runtime_placement() {
  auto read_node = [](const char *key) {
    const char *s = std::getenv(key);
    if (!s)
      return -1;
    int value = -1;
    const auto end = s + std::char_traits<char>::length(s);
    const auto parsed = std::from_chars(s, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value < 0)
      throw std::invalid_argument(std::string("Invalid NUMA node in ") + key);
    return value;
  };
  const int cpu = read_node("CXL_VECTOR_CPU_NODE");
  const int memory = read_node("CXL_VECTOR_CXL_NODE");
  if (const char *mode = std::getenv("CXL_VECTOR_MEMORY")) {
    if (std::string_view(mode) == "dram") {
      if (cpu >= 0 || memory >= 0)
        throw std::invalid_argument(
            "DRAM mode cannot be combined with explicit NUMA nodes");
      return {};
    }
    if (std::string_view(mode) != "tiered")
      throw std::invalid_argument("CXL_VECTOR_MEMORY must be tiered or dram");
  }
  auto selected =
      select_runtime_placement(detail::LibNumaTopologyProvider{}, cpu, memory);
  if (!selected.tiered)
    throw std::runtime_error(
        "No matching CXL memory node. For local memory, unset node overrides "
        "and set CXL_VECTOR_MEMORY=dram");
  return selected;
}

inline const RuntimePlacement &cached_runtime_placement() {
  static const RuntimePlacement placement = detect_runtime_placement();
  return placement;
}

inline int default_dram_node() {
  return cached_runtime_placement().compute_node;
}

inline int default_cxl_node(std::size_t required_bytes = 0) {
  const RuntimePlacement &placement = cached_runtime_placement();
  if (required_bytes && placement.tiered &&
      !std::getenv("CXL_VECTOR_CXL_NODE")) {
    // Keep the compute node fixed once workers have started.
    const auto selected =
        select_runtime_placement(detail::LibNumaTopologyProvider{},
                                 placement.compute_node, -1, required_bytes);
    if (!selected.tiered)
      throw std::runtime_error("No CXL node can fit this index");
    return selected.cxl_node;
  }
  return placement.cxl_node;
}

} // namespace numa
} // namespace cxl_vector
