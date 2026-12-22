#include "hnsw/storage.h"
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <system_error>
#include <unistd.h>

namespace cxl_vector::hnsw {

std::unique_ptr<CxlAllocator>
Storage::make_allocator(const Config &cfg, size_t edges, size_t upper_bytes) {
  const size_t n = cfg.max_elements;
  if (!n || n > UINT32_MAX || !cfg.dim || cfg.dim > UINT32_MAX)
    throw std::invalid_argument("Invalid HNSW storage shape");
  CxlAllocator::Plan plan;
  if (!cfg.placement.disable_sq8) {
    plan.add(cfg.sq8Tier(), n, sq8::kMetadataBytes);
    plan.add(cfg.sq8Tier(), n, sq8::code_stride(cfg.dim));
  }
  if (cfg.placement.vec_ssd_path.empty())
    plan.add(cfg.vectorTier(), n, cfg.data_size);
  plan.add(MemoryTier::Dram, n, sizeof(labeltype));
  plan.add(MemoryTier::Dram, n, sizeof(int));
  plan.add(cfg.graphTier(), n + 1, sizeof(uint64_t));
  plan.add(cfg.graphTier(), edges, sizeof(uint32_t));
  if (cfg.placement.graph_in_cxl) {
    plan.add(MemoryTier::Cxl, n, sizeof(char *));
    plan.add(MemoryTier::Cxl, upper_bytes);
  }
  CxlAllocator::Nodes nodes{numa::default_dram_node(),
                            numa::default_cxl_node(plan.cxl_bytes())};
  return std::make_unique<CxlAllocator>(nodes, plan);
}

void Storage::init(const Config &config, CxlAllocator *allocator) {
  if (allocator_)
    throw std::runtime_error("Storage already initialized");

  config_ = config;
  static CxlAllocator local;
  allocator_ = allocator ? allocator : &local;
  vec_element_size_ = config_.data_size;
  graph_in_cxl_ = config_.placement.graph_in_cxl;

  upper_link_stride_ =
      sizeof(linklistsizeint) + config_.max_upper_neighbors * sizeof(tableint);

  if (shouldMaterializeSQ8()) {
    sq8_meta_stride_ = sq8::kMetadataBytes;
    sq8_code_stride_ = sq8::code_stride(config_.dim);
    const auto tier = config_.sq8Tier();
    sq8_meta_segment_ = allocator_->allocate(
        CxlAllocator::bytes(config_.max_elements, sq8_meta_stride_), tier);
    sq8_code_segment_ = allocator_->allocate(
        CxlAllocator::bytes(config_.max_elements, sq8_code_stride_), tier);
  }

  const size_t vec_total =
      CxlAllocator::bytes(config_.max_elements, vec_element_size_);
  const std::string &vec_ssd_path = config_.placement.vec_ssd_path;
  vec_on_ssd_ = !vec_ssd_path.empty();
  vec_in_dram_ = !vec_on_ssd_ && config_.vectorTier() == MemoryTier::Dram;

  if (vec_on_ssd_) {
    // Load via mmap and optionally read reranking vectors with O_DIRECT.
    vec_ssd_fd_ = ::open(vec_ssd_path.c_str(), O_RDWR | O_CREAT, 0644);
    if (vec_ssd_fd_ < 0)
      throw std::runtime_error(std::string("vec_ssd_path open failed: ") +
                               vec_ssd_path);
    if (::ftruncate(vec_ssd_fd_, static_cast<off_t>(vec_total)) != 0)
      throw std::runtime_error("vec_ssd_path ftruncate failed");
    void *m = ::mmap(nullptr, vec_total, PROT_READ | PROT_WRITE, MAP_SHARED,
                     vec_ssd_fd_, 0);
    if (m == MAP_FAILED)
      throw std::runtime_error("vec_ssd_path mmap failed");
    vec_segment_ = static_cast<char *>(m);
    vec_ssd_bytes_ = vec_total;
    ::madvise(vec_segment_, vec_total, MADV_RANDOM);
    if (!config_.placement.vec_ssd_mmap_read)
      vec_ssd_direct_fd_ = ::open(vec_ssd_path.c_str(), O_RDONLY | O_DIRECT);
    vec_ssd_odirect_ = vec_ssd_direct_fd_ >= 0;
  } else {
    vec_segment_ = allocator_->allocate(vec_total, config_.vectorTier());
  }

  label_segment_ =
      allocator_->allocate<labeltype>(config_.max_elements, MemoryTier::Dram);
  level_segment_ =
      allocator_->allocate<int>(config_.max_elements, MemoryTier::Dram);
  std::memset(level_segment_, 0, config_.max_elements * sizeof(int));

  const size_t upper_link_ptr_bytes = config_.max_elements * sizeof(char *);
  if (graph_in_cxl_) {
    upper_links_ =
        allocator_->allocate<char *>(config_.max_elements, MemoryTier::Cxl);
    std::memset(upper_links_, 0, upper_link_ptr_bytes);
  } else {
    upper_links_ =
        static_cast<char **>(std::calloc(config_.max_elements, sizeof(char *)));
  }
  if (!upper_links_) {
    throw std::runtime_error("Failed to allocate upper link pointer array");
  }

  deleted_ = roaring::Roaring{};
}

void Storage::release() noexcept {
  if (!allocator_)
    return;

  // init() can fail after acquiring only some of these resources.
  auto release_segment = [&](auto *&ptr) {
    allocator_->deallocate(std::exchange(ptr, nullptr));
  };
  release_segment(level0_offsets_);
  release_segment(compact_nav_segment_level0_);
  release_segment(sq8_meta_segment_);
  release_segment(sq8_code_segment_);
  release_segment(label_segment_);
  release_segment(level_segment_);
  if (vec_on_ssd_) {
    if (vec_segment_)
      ::munmap(vec_segment_, vec_ssd_bytes_);
    if (vec_ssd_fd_ >= 0)
      ::close(vec_ssd_fd_);
    if (vec_ssd_direct_fd_ >= 0)
      ::close(vec_ssd_direct_fd_);
    vec_segment_ = nullptr;
    vec_ssd_fd_ = vec_ssd_direct_fd_ = -1;
    vec_ssd_bytes_ = 0;
    vec_ssd_odirect_ = false;
  } else {
    release_segment(vec_segment_);
  }
  if (graph_in_cxl_) {
    release_segment(upper_links_arena_);
    release_segment(upper_links_);
  } else {
    std::free(std::exchange(upper_links_arena_, nullptr));
    std::free(std::exchange(upper_links_, nullptr));
  }
  allocator_ = nullptr;
  level0_node_count_ = 0;
  total_level0_edges_ = 0;
  sq8_meta_stride_ = sq8_code_stride_ = 0;
  upper_links_arena_size_ = 0;
  upper_links_arena_cursor_ = 0;
  graph_in_cxl_ = false;
}

bool Storage::allocateLevel0Compact(size_t node_count, size_t total_edges) {
  if (level0_offsets_ || compact_nav_segment_level0_) {
    throw std::runtime_error("Level0 compact storage already allocated");
  }

  const auto tier = config_.graphTier();
  level0_offsets_ = allocator_->allocate<uint64_t>(node_count + 1, tier);
  compact_nav_segment_level0_ =
      allocator_->allocate<uint32_t>(total_edges, tier);

  level0_node_count_ = node_count;
  total_level0_edges_ = total_edges;
  return true;
}

bool Storage::allocateUpperLinksArena(size_t total_bytes) {
  if (upper_links_arena_) {
    throw std::runtime_error("Upper links arena already allocated");
  }

  if (total_bytes == 0) {
    upper_links_arena_size_ = 0;
    upper_links_arena_cursor_ = 0;
    return true;
  }

  if (graph_in_cxl_) {
    upper_links_arena_ = allocator_->allocate(total_bytes, MemoryTier::Cxl);
  } else {
    void *ptr = nullptr;
    if (posix_memalign(&ptr, 64, total_bytes) != 0) {
      return false;
    }
    upper_links_arena_ = static_cast<char *>(ptr);
  }
  std::memset(upper_links_arena_, 0, total_bytes);
  upper_links_arena_size_ = total_bytes;
  upper_links_arena_cursor_ = 0;
  if (upper_links_) {
    std::memset(upper_links_, 0, sizeof(char *) * config_.max_elements);
  }
  return true;
}

bool Storage::allocUpperLinks(tableint id, int max_level) {
  if (max_level <= 0)
    return true;
  if (!upper_links_ || !upper_links_arena_) {
    return false;
  }

  const size_t bytes = upperLinksBytesForLevel(max_level);
  if (upper_links_arena_cursor_ + bytes > upper_links_arena_size_) {
    return false;
  }

  upper_links_[id] = upper_links_arena_ + upper_links_arena_cursor_;
  upper_links_arena_cursor_ += bytes;
  return true;
}

const char *Storage::readVectorDirect(tableint id) const {
  // O_DIRECT bypasses the page cache, so flush the mmap-written vectors to
  // disk (and evict) exactly once before the first direct read.
  std::call_once(vec_ssd_flush_once_, [this]() {
    if (::msync(vec_segment_, vec_ssd_bytes_, MS_SYNC) != 0)
      throw std::system_error(errno, std::generic_category(),
                              "msync HNSW vectors");
    ::madvise(vec_segment_, vec_ssd_bytes_, MADV_DONTNEED);
  });
  constexpr size_t kAlign = 512;
  constexpr size_t kSlots = 256;
  // Retain each vector for 256 reads, including unaligned records.
  const size_t need_stride =
      ((vec_element_size_ + kAlign) + kAlign - 1) & ~(kAlign - 1);
  thread_local std::vector<char> ring;
  thread_local size_t slot_stride = 0;
  thread_local size_t slot = 0;
  if (slot_stride < need_stride) {
    slot_stride = need_stride;
    ring.assign(kSlots * slot_stride + kAlign, 0);
    slot = 0;
  }
  const uintptr_t base = reinterpret_cast<uintptr_t>(ring.data());
  const uintptr_t abase = (base + kAlign - 1) & ~(uintptr_t)(kAlign - 1);
  char *buf = reinterpret_cast<char *>(abase) + slot * slot_stride;
  slot = (slot + 1) % kSlots;
  const size_t off = static_cast<size_t>(id) * vec_element_size_;
  const size_t aoff = off & ~(kAlign - 1);
  const size_t within = off - aoff;
  size_t rlen = within + vec_element_size_;
  rlen = (rlen + kAlign - 1) & ~(kAlign - 1); // 512 or 1024
  ssize_t n;
  do {
    n = ::pread(vec_ssd_direct_fd_, buf, rlen, static_cast<off_t>(aoff));
  } while (n < 0 && errno == EINTR);
  if (n < 0)
    throw std::system_error(errno, std::generic_category(),
                            "pread HNSW vector");
  if (static_cast<size_t>(n) < within + vec_element_size_)
    throw std::runtime_error("Truncated HNSW vector");
  return buf + within;
}

} // namespace cxl_vector::hnsw
