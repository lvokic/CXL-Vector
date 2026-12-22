#pragma once

#include "memory/config.h"
#include "cxl_vector_types.h"

#include <numa.h>
#include <numaif.h>
#include <sys/mman.h>

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>

#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif

namespace cxl_vector {

enum class MemoryTier { Dram, Cxl };

// Index construction allocates segments serially. Workers only access the
// resulting memory. The allocator owns both mappings until the index dies.
class CxlAllocator final {
public:
  using Nodes = NumaNodes;

  // Use the same padding when sizing the mappings and taking slices.
  class Plan {
  public:
    explicit Plan(size_t segment_alignment = alignment::CACHE_LINE_SIZE)
        : alignment_(segment_alignment) {
      if (alignment_ != alignment::CACHE_LINE_SIZE &&
          alignment_ != alignment::HUGE_PAGE_SIZE)
        throw std::invalid_argument("Invalid index segment alignment");
    }

    void add(MemoryTier tier, size_t count, size_t stride = 1) {
      const size_t reserved = round_up(bytes(count, stride), alignment_);
      size_t &total = tier == MemoryTier::Dram ? dram_bytes_ : cxl_bytes_;
      if (reserved > SIZE_MAX - total)
        throw std::overflow_error("Index capacity overflow");
      total += reserved;
    }

    size_t dram_bytes() const {
      return round_up(dram_bytes_, alignment::HUGE_PAGE_SIZE);
    }
    size_t cxl_bytes() const {
      return round_up(cxl_bytes_, alignment::HUGE_PAGE_SIZE);
    }
    size_t segment_alignment() const { return alignment_; }

  private:
    size_t alignment_;
    size_t dram_bytes_{0};
    size_t cxl_bytes_{0};
  };

  // Local storage for callers that do not request NUMA binding.
  CxlAllocator() = default;

  CxlAllocator(Nodes nodes, const Plan &plan)
      : nodes_(nodes), alignment_(plan.segment_alignment()) {
    // Both unbound regions still belong to this allocator and use the same
    // segment alignment and lifetime as a tiered index.
    if (nodes.dram_node != -1 || nodes.cxl_node != -1) {
      check_capacity(nodes.dram_node, plan.dram_bytes());
      check_capacity(nodes.cxl_node, plan.cxl_bytes());
    }
    dram_.map(nodes.dram_node, plan.dram_bytes());
    cxl_.map(nodes.cxl_node, plan.cxl_bytes());
  }

  CxlAllocator(const CxlAllocator &) = delete;
  CxlAllocator &operator=(const CxlAllocator &) = delete;

  Nodes nodes() const { return nodes_; }

  static size_t bytes(size_t count, size_t stride) {
    if (stride && count > SIZE_MAX / stride)
      throw std::overflow_error("Index segment size overflow");
    return count * stride;
  }

  template <typename T = char> T *allocate(size_t count, MemoryTier tier) {
    static_assert(alignof(T) <= alignment::CACHE_LINE_SIZE);
    if (!count)
      return nullptr;
    const size_t size = bytes(count, sizeof(T));
    if (!alignment_) {
      void *ptr = nullptr;
      if (posix_memalign(&ptr, alignment::CACHE_LINE_SIZE, size))
        throw std::bad_alloc();
      return static_cast<T *>(ptr);
    }
    auto &region = tier == MemoryTier::Dram ? dram_ : cxl_;
    const size_t reserved = round_up(size, alignment_);
    if (reserved > region.size - region.used)
      throw std::bad_alloc();
    char *ptr = region.base + region.used;
    region.used += reserved;
    return reinterpret_cast<T *>(ptr);
  }

  // Mapped segments share a lifetime. Only local allocations need free().
  void deallocate(void *ptr) const noexcept {
    if (!alignment_)
      std::free(ptr);
  }

private:
  static size_t round_up(size_t bytes, size_t alignment) {
    if (bytes > SIZE_MAX - (alignment - 1))
      throw std::overflow_error("Index alignment overflow");
    return (bytes + alignment - 1) & ~(alignment - 1);
  }

  static void check_capacity(int node, size_t bytes) {
    if (!bytes)
      return;
    if (node < 0 ||
        static_cast<unsigned>(node) >= sizeof(unsigned long) * CHAR_BIT)
      throw std::invalid_argument("NUMA node exceeds the binding mask");
    const auto capacity = numa_node_size64(node, nullptr);
    if (capacity <= 0 || bytes > static_cast<size_t>(capacity))
      throw std::runtime_error("Insufficient NUMA capacity on node " +
                               std::to_string(node));
  }

  struct Region {
    char *base{nullptr};
    size_t size{0};
    size_t used{0};

    ~Region() {
      if (base)
        munmap(base, size);
    }

    void map(int node, size_t bytes) {
      if (!bytes)
        return;
      void *ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (ptr == MAP_FAILED)
        throw std::system_error(errno, std::generic_category(), "mmap");
      base = static_cast<char *>(ptr);
      size = bytes;

      const bool huge = madvise(base, size, MADV_HUGEPAGE) == 0;
      if (!huge)
        std::fprintf(stderr, "MADV_HUGEPAGE failed on node %d: %s\n", node,
                     std::strerror(errno));

      // DRAM-only mappings inherit the caller's NUMA policy.
      if (node != -1) {
        unsigned long mask = 1UL << node;
        if (mbind(base, size, MPOL_BIND, &mask, sizeof(mask) * CHAR_BIT,
                  MPOL_MF_MOVE) != 0)
          throw std::system_error(errno, std::generic_category(),
                                  "mbind on node " + std::to_string(node));
      }

      // Both modes prepare huge pages on a best-effort basis.
      const size_t stride = huge ? alignment::HUGE_PAGE_SIZE : 4096;
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < bytes; i += stride)
        reinterpret_cast<volatile char *>(base)[i] = 0;

      if (huge && madvise(base, size, MADV_COLLAPSE) != 0)
        std::fprintf(stderr, "MADV_COLLAPSE failed on node %d: %s\n", node,
                     std::strerror(errno));
    }
  };

  Nodes nodes_{-1, -1};
  size_t alignment_{0};
  Region dram_;
  Region cxl_;
};

} // namespace cxl_vector
