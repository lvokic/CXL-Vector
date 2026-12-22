#pragma once

#include "memory/numa.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <memory>
#include <omp.h>
#include <stdexcept>
#include <system_error>

#if defined(CXL_VECTOR_HAVE_NUMA)
#include <numa.h>
#include <numaif.h>
#endif

namespace cxl_vector::detail {

inline std::size_t default_threads() {
  const auto &placement = numa::cached_runtime_placement();
  if (placement.tiered && !placement.compute_cpus.empty())
    return placement.compute_cpus.size();
  return std::max(1, omp_get_num_procs());
}

// Newly created workers inherit the submitting thread's placement. Restore
// the caller's own affinity and memory policy on both success and failure.
class ScopedBinding {
public:
  ScopedBinding() {
#if defined(CXL_VECTOR_HAVE_NUMA)
    const auto &placement = numa::cached_runtime_placement();
    if (bound_ || !placement.tiered)
      return;
    saved_cpus_.reset(numa_allocate_cpumask());
    saved_nodes_.reset(numa_allocate_nodemask());
    numa::detail::NumaBitmaskPtr cpus(numa_allocate_cpumask());
    numa::detail::NumaBitmaskPtr memory(numa_allocate_nodemask());
    if (!saved_cpus_ || !saved_nodes_ || !cpus || !memory)
      throw std::bad_alloc();
    for (int cpu : placement.compute_cpus)
      numa_bitmask_setbit(cpus.get(), cpu);
    numa_bitmask_setbit(memory.get(), placement.compute_node);
    if (numa_sched_getaffinity(0, saved_cpus_.get()) < 0 ||
        get_mempolicy(&mode_, saved_nodes_->maskp, saved_nodes_->size, nullptr,
                      0) < 0 ||
        numa_sched_setaffinity(0, cpus.get()) < 0)
      throw std::system_error(errno, std::generic_category(),
                              "NUMA binding failed");
    if (set_mempolicy(MPOL_BIND, memory->maskp, memory->size) < 0) {
      const int error = errno;
      numa_sched_setaffinity(0, saved_cpus_.get());
      throw std::system_error(error, std::generic_category(),
                              "NUMA memory binding failed");
    }
    bound_ = true;
#endif
  }

  ScopedBinding(const ScopedBinding &) = delete;
  ScopedBinding &operator=(const ScopedBinding &) = delete;

  ~ScopedBinding() {
#if defined(CXL_VECTOR_HAVE_NUMA)
    if (!saved_cpus_)
      return;
    bound_ = false;
    if (mode_ == MPOL_DEFAULT || mode_ == MPOL_LOCAL)
      set_mempolicy(mode_, nullptr, 0);
    else
      set_mempolicy(mode_, saved_nodes_->maskp, saved_nodes_->size);
    numa_sched_setaffinity(0, saved_cpus_.get());
#endif
  }

private:
#if defined(CXL_VECTOR_HAVE_NUMA)
  inline static thread_local bool bound_{false};
  numa::detail::NumaBitmaskPtr saved_cpus_;
  numa::detail::NumaBitmaskPtr saved_nodes_;
  int mode_{MPOL_DEFAULT};
#endif
};

} // namespace cxl_vector::detail
