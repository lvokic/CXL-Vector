#include "memory/numa.h"

#include <vector>

int main() {
  struct Topology : cxl_vector::numa::NumaTopologyProvider {
    std::vector<int> configured_nodes() const override { return {0, 1, 2, 3}; }
    std::vector<int> allowed_cpus() const override { return {5}; }
    long long memory_bytes(int node) const override {
      return node == 2 ? 4 : 256;
    }
    int distance(int, int) const override { return 20; }
    std::vector<int> cpus(int node) const override {
      if (node == 0)
        return {0};
      if (node == 1)
        return {4, 5};
      return {};
    }
  } topology;
  using cxl_vector::numa::select_runtime_placement;
  const auto placement = select_runtime_placement(topology);
  if (!placement.tiered || placement.compute_node != 1 ||
      placement.cxl_node != 3 ||
      placement.compute_cpus != std::vector<int>{5} ||
      select_runtime_placement(topology, 0).tiered ||
      select_runtime_placement(topology, 1, 2, 5).tiered ||
      select_runtime_placement(topology, 1, 2, 4).cxl_node != 2)
    return 1;
  return 0;
}
