#include "hnsw/persistence.h"
#include "distance/sq8/encode.h"

#include "hnsw/index.h"
#include "utils/file_io.h"
#include "utils/parallel.h"
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace cxl_vector::hnsw {

namespace {
inline constexpr const char *kMagic = "CXL_HNSW_V3";
inline constexpr uint32_t kVersion = 4;
inline constexpr uint32_t kLevel0OffsetBytes = sizeof(uint64_t);

// Older version 4 files left the metric unspecified.
inline constexpr uint32_t kMetricL2 = 1;
inline constexpr uint32_t kMetricIP = 2;

inline bool is_valid_header(const FileHeader &header) {
  return std::memcmp(header.magic, kMagic, 11) == 0 &&
         header.version == kVersion;
}

inline uint32_t stored_offset_bytes(const FileHeader &header) {
  if (header.reserved == 0 || header.reserved == kLevel0OffsetBytes) {
    return kLevel0OffsetBytes;
  }
  throw std::runtime_error("Unsupported CXL HNSW level0 offset width");
}

// Validate lengths before sizing the memory arenas or reading any rows.
inline void validate_layout(const FileHeader &h, uint64_t file_bytes) {
  const auto n = h.cur_count;
  const bool u8 = h.vector_encoding == static_cast<uint32_t>(DataType::UInt8);
  if (!n || n > UINT32_MAX || n > h.file_max_elements ||
      h.enterpoint_node >= n || h.maxlevel < 0 || h.num_deleted > n || !h.M ||
      h.M > 10000 || h.maxM != h.M || h.maxM0 != 2 * h.M ||
      h.size_links_per_element != (h.M + 1) * sizeof(uint32_t) ||
      h.total_level0_edges > n * h.maxM0 ||
      (!u8 && h.vector_encoding != static_cast<uint32_t>(DataType::Float32)) ||
      !h.dim || h.dim > UINT32_MAX ||
      h.data_size != h.dim * (u8 ? 1 : sizeof(float)))
    throw std::runtime_error("Invalid HNSW shape or entry point");

  auto consume = [&](uint64_t count, uint64_t stride) {
    if (count && stride > file_bytes / count)
      throw std::runtime_error("Truncated HNSW index");
    file_bytes -= count * stride;
  };
  consume(1, sizeof(h));
  consume(n, h.data_size);
  consume(n, sizeof(size_t) + sizeof(int));
  consume(h.num_deleted, sizeof(uint32_t));
  consume(n, sq8::kMetadataBytes);
  consume(n, sq8::code_stride(h.dim));
  consume(n + 1, stored_offset_bytes(h));
  consume(h.total_level0_edges, sizeof(uint32_t));
  consume(1, h.total_upper_bytes);
  if (h.sq8_meta_stride != sq8::kMetadataBytes ||
      h.sq8_code_stride != sq8::code_stride(h.dim) ||
      h.sq8_meta_total_bytes != n * h.sq8_meta_stride ||
      h.sq8_code_total_bytes != n * h.sq8_code_stride)
    throw std::runtime_error("Invalid HNSW SQ8 layout");
}

} // namespace

IndexFile::IndexFile(const std::string &path, size_t dim, Metric metric)
    : fd_(::open(path.c_str(), O_RDONLY)), metric_(metric) {
  if (fd_.get() < 0)
    throw std::system_error(errno, std::generic_category(),
                            "Cannot open HNSW file " + path);
  struct stat st {};
  if (::fstat(fd_.get(), &st) != 0)
    throw std::system_error(errno, std::generic_category(), "fstat");
  bytes_ = st.st_size;
  io::read_exact(fd_.get(), reinterpret_cast<char *>(&header_), sizeof(header_),
                 0);
  if (!is_valid_header(header_))
    throw std::invalid_argument(
        "Unsupported HNSW format. Run cxl_vector_convert hnsw.");
  validate_layout(header_, bytes_);
  if (header_.dim != dim)
    throw std::invalid_argument("HNSW dimension mismatch");
  const auto flags = metric == Metric::IP ? kMetricIP : kMetricL2;
  if ((header_.flags && header_.flags != flags) ||
      (encoding() == DataType::UInt8 && metric != Metric::L2))
    throw std::invalid_argument("HNSW index metric mismatch");
}

std::unique_ptr<CxlAllocator> IndexFile::make_allocator() const {
  return Storage::make_allocator(
      {header_.cur_count, header_.dim, header_.data_size, header_.maxM0,
       header_.maxM, encoding()},
      header_.total_level0_edges, header_.total_upper_bytes);
}

// The compact file stores all segments consecutively after its header.
// Both I/O directions must use exactly the same offsets and lengths.
template <typename dist_t>
std::vector<io::FileChunk>
Index<dist_t>::file_chunks(std::vector<uint32_t> &deleted_ids) const {
  std::vector<io::FileChunk> chunks;
  chunks.reserve(9);
  off_t offset = sizeof(FileHeader);
  auto add = [&](void *base, size_t bytes, const char *name) {
    if (!bytes)
      return;
    auto *data = static_cast<char *>(base);
    chunks.push_back({data, data, bytes, offset, name});
    offset += static_cast<off_t>(bytes);
  };
  const auto n = size();
  add(storage_.vec_segment_, n * storage_.getVecElementSize(), "vectors");
  add(storage_.label_segment_, n * sizeof(labeltype), "labels");
  add(storage_.level_segment_, n * sizeof(int), "levels");
  add(deleted_ids.data(), deleted_ids.size() * sizeof(uint32_t), "deletions");
  add(storage_.sq8_meta_segment_, n * storage_.getSQ8MetaStride(), "sq8_meta");
  add(storage_.sq8_code_segment_, n * storage_.getSQ8CodeStride(), "sq8_codes");
  add(storage_.level0_offsets_, (n + 1) * sizeof(uint64_t), "graph_offsets");
  add(storage_.compact_nav_segment_level0_,
      storage_.getTotalLevel0Edges() * sizeof(uint32_t), "graph_neighbors");
  add(storage_.upper_links_arena_, storage_.getUpperLinksArenaSize(),
      "upper_links");
  return chunks;
}

template <typename dist_t>
void Index<dist_t>::save(const std::string &location) const {
  const size_t cur_count = this->size();
  const size_t num_deleted = storage_.numDeleted();
  const size_t total_level0_edges = storage_.getTotalLevel0Edges();
  const size_t total_upper_bytes = storage_.getUpperLinksArenaSize();

  FileHeader header{};
  std::memset(&header, 0, sizeof(header));
  std::memcpy(header.magic, kMagic, 11);
  header.version = kVersion;
  header.reserved = kLevel0OffsetBytes;
  header.file_max_elements = storage_.getMaxElements();
  header.cur_count = cur_count;
  header.M = storage_.getMaxUpperNeighbors();
  header.maxM = storage_.getMaxUpperNeighbors();
  header.maxM0 = storage_.getMaxLevel0Neighbors();
  header.ef_construction = ef_construction_;
  header.dim = storage_.getDim();
  header.data_size = storage_.getVecElementSize();
  header.vector_encoding = static_cast<uint32_t>(encoding);
  header.flags = metric_ == Metric::IP ? kMetricIP : kMetricL2;
  header.mult = mult_;
  header.revSize = rev_size_;
  header.maxlevel = max_level_;
  header.enterpoint_node = entry_;
  header.num_deleted = num_deleted;
  header.sq8_meta_stride = storage_.getSQ8MetaStride();
  header.sq8_code_stride = storage_.getSQ8CodeStride();
  header.size_links_per_element = storage_.getUpperLinkStride();
  header.total_level0_edges = total_level0_edges;
  header.total_upper_bytes = total_upper_bytes;
  header.sq8_meta_total_bytes = cur_count * storage_.getSQ8MetaStride();
  header.sq8_code_total_bytes = cur_count * storage_.getSQ8CodeStride();

  std::vector<uint32_t> deleted_ids(num_deleted);
  if (num_deleted)
    storage_.deleted_.toUint32Array(deleted_ids.data());
  io::write_index(location, &header, sizeof(header), file_chunks(deleted_ids));
}

template <typename dist_t>
Index<dist_t>::Index(const IndexFile &file,
                     std::unique_ptr<CxlAllocator> allocator)
    : metric_(file.metric_), allocator_(std::move(allocator)) {
  if (file.encoding() != encoding)
    throw std::invalid_argument("HNSW vector encoding mismatch");
  const auto &header = file.header_;
  const size_t cur_count = header.cur_count;
  ef_construction_ = header.ef_construction;
  mult_ = header.mult;
  rev_size_ = header.revSize;
  max_level_ = header.maxlevel;
  entry_ = header.enterpoint_node;

  storage_.init({cur_count, header.dim, header.data_size, header.maxM0,
                 header.maxM, encoding},
                allocator_.get());
  const size_t num_deleted = static_cast<size_t>(header.num_deleted);
  const size_t total_level0_edges =
      static_cast<size_t>(header.total_level0_edges);
  const size_t total_upper_bytes =
      static_cast<size_t>(header.total_upper_bytes);
  std::vector<uint32_t> deleted_ids(num_deleted);

  if (!storage_.allocateLevel0Compact(cur_count, total_level0_edges)) {
    throw std::runtime_error("Failed to allocate compact Level0 storage");
  }

  if (!storage_.allocateUpperLinksArena(total_upper_bytes))
    throw std::runtime_error("Failed to allocate upper links arena");
  io::read_chunks(file.fd_.get(), file_chunks(deleted_ids),
                  file.bytes_ - sizeof(FileHeader));

  // The level array determines each node's slice in the loaded arena.
  for (size_t i = 0; i < cur_count; ++i) {
    const int level = storage_.getLevel(i);
    if (level < 0 || level > max_level_ || !storage_.allocUpperLinks(i, level))
      throw std::runtime_error("Invalid HNSW upper layer extent");
  }
  if (storage_.upper_links_arena_cursor_ != total_upper_bytes)
    throw std::runtime_error("HNSW upper link size mismatch");

  if constexpr (encoding == DataType::UInt8) {
    parallel::for_range(cur_count, [&](size_t begin, size_t end) {
      for (size_t i = begin; i < end; ++i) {
        const uint8_t *code =
            reinterpret_cast<const uint8_t *>(storage_.getSQ8CodeBase(i));
        float *meta = reinterpret_cast<float *>(storage_.getSQ8MetaBase(i));
        sq8::uint8_metadata(code, storage_.getDim(), meta);
      }
    });
  }

  for (uint32_t deleted_id : deleted_ids) {
    if (deleted_id >= cur_count)
      throw std::runtime_error("Invalid HNSW deleted node ID");
    storage_.markDeleted(deleted_id);
  }
  if (storage_.numDeleted() != num_deleted)
    throw std::runtime_error("Duplicate HNSW deleted node ID");
  checkIntegrity();
}

template <typename dist_t> void Index<dist_t>::checkIntegrity() const {
  const size_t count = this->size();
  if (count > storage_.getMaxElements())
    throw std::runtime_error("Inconsistent HNSW node counts");
  if (!count)
    return;
  if (entry_ >= count || storage_.getLevel(entry_) != max_level_)
    throw std::runtime_error("Invalid HNSW entry point");

  const auto *offsets = storage_.getLevel0OffsetsBase();
  const auto edges = storage_.getTotalLevel0Edges();
  if (!offsets || offsets[0] != 0 || offsets[count] != edges)
    throw std::runtime_error("Invalid HNSW level 0 offsets");
  for (size_t i = 0; i < count; ++i) {
    if (offsets[i] > offsets[i + 1] || offsets[i + 1] > edges ||
        offsets[i + 1] - offsets[i] > storage_.getMaxLevel0Neighbors())
      throw std::runtime_error("Invalid HNSW level 0 row");
    validate_label(storage_.getLabel(i));
    const int highest = storage_.getLevel(i);
    if (highest < 0 || highest > max_level_)
      throw std::runtime_error("Invalid HNSW node level");
    for (int level = 0; level <= highest; ++level) {
      const auto neighbors = level == 0
                                 ? storage_.getLevel0NeighborSpan(i)
                                 : storage_.getUpperNeighborSpan(i, level);
      if (level && neighbors.count > storage_.getMaxUpperNeighbors())
        throw std::runtime_error("Invalid HNSW upper degree");
      for (uint32_t j = 0; j < neighbors.count; ++j) {
        const auto id = neighbors.ptr[j];
        if (id >= count || (level > 0 && storage_.getLevel(id) < level))
          throw std::runtime_error("Invalid HNSW neighbor");
      }
    }
  }
}

template class Index<float>;
template class Index<int>;

} // namespace cxl_vector::hnsw
