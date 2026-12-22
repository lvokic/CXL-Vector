#include "nsg/index.h"

#include "utils/file_io.h"
#include "distance/sq8/encode.h"
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace cxl_vector::nsg {

namespace {

constexpr char kMagic[16] = {'C', 'X', 'L', 'N', 'S', 'G', 'S', 'Q', '8', '\0'};
constexpr std::uint32_t kVersion = 1;
constexpr std::uint32_t kUInt8Version = 2;
constexpr std::uint32_t kGraphFixed = 0;
constexpr std::uint32_t kGraphCsr = 1;
constexpr std::uint64_t kMetricL2 = 0;
constexpr std::uint64_t kMetricIP = 1;
constexpr std::uint64_t kMetricL2UInt8 = 2;

struct FileHeader {
  char magic[16];
  std::uint32_t version;
  std::uint32_t header_size;
  std::uint64_t dimension;
  std::uint64_t node_count;
  std::uint32_t width;
  std::uint32_t entry;
  std::uint32_t entry_new;
  std::uint32_t graph_format;
  std::uint64_t hot_node_count;
  std::uint64_t node_size;
  std::uint64_t data_len;
  std::uint64_t neighbor_len;
  std::uint64_t vector_record_size;
  std::uint64_t sq8_meta_stride;
  std::uint64_t sq8_code_stride;
  std::uint64_t hot_graph_bytes;
  std::uint64_t cold_graph_bytes;
  std::uint64_t vector_bytes;
  std::uint64_t sq8_meta_bytes;
  std::uint64_t sq8_code_bytes;
  std::uint64_t graph_offsets_bytes;
  std::uint64_t graph_neighbors_bytes;
  std::uint64_t graph_edge_count;
  std::uint64_t reserved0;
};

std::uint64_t encode_metric(Metric metric) {
  return metric == Metric::IP ? kMetricIP : kMetricL2;
}

Metric decode_metric(std::uint64_t metric) {
  if (metric == kMetricIP) {
    return Metric::IP;
  }
  return Metric::L2;
}

bool is_valid_header(const FileHeader &header) {
  return std::memcmp(header.magic, kMagic, sizeof(kMagic)) == 0 &&
         ((header.version == kVersion &&
           (header.reserved0 == kMetricL2 || header.reserved0 == kMetricIP)) ||
          (header.version == kUInt8Version &&
           header.reserved0 == kMetricL2UInt8)) &&
         header.header_size == sizeof(FileHeader) && header.node_count &&
         header.node_count <= UINT32_MAX && header.dimension &&
         header.dimension <= UINT32_MAX;
}

} // namespace

// Use one segment order for both directions. The I/O helpers use src on
// writes and dst on reads. Only a staging Storage is passed to read_chunks.
std::vector<io::FileChunk> Index::file_chunks(const Storage &storage) {
  std::vector<io::FileChunk> chunks;
  chunks.reserve(5);
  off_t offset = sizeof(FileHeader);
  auto add = [&](const Storage::Segment &segment, const char *name) {
    if (!segment.bytes)
      return;
    chunks.push_back({segment.base, segment.base, segment.bytes, offset, name});
    offset += static_cast<off_t>(segment.bytes);
  };
  if (storage.is_csr()) {
    add(storage.offsets_, "graph_offsets");
    add(storage.neighbors_, "graph_neighbors");
  } else {
    add(storage.hot_graph_, "hot_graph");
    add(storage.cold_graph_, "cold_graph");
  }
  add(storage.vectors_, "vectors");
  add(storage.meta_, "sq8_meta");
  add(storage.codes_, "sq8_code");
  return chunks;
}

LayoutInfo read_layout_info(const char *filename) {
  if (filename == nullptr) {
    throw std::runtime_error("read_layout_info requires a filename");
  }

  const int raw_fd = ::open(filename, O_RDONLY);
  if (raw_fd < 0) {
    throw std::system_error(errno, std::generic_category(),
                            std::string("Cannot open file: ") + filename);
  }
  io::ScopedFD fd(raw_fd);

  FileHeader header{};
  io::read_exact(fd.get(), reinterpret_cast<char *>(&header), sizeof(header),
                 0);
  if (!is_valid_header(header)) {
    throw std::runtime_error("Unsupported CXL-NSG SQ8 index format");
  }

  return {static_cast<std::size_t>(header.dimension),
          static_cast<std::size_t>(header.node_count),
          header.version == kUInt8Version, header.vector_bytes};
}

void Index::save(const char *filename) const {
  if (filename == nullptr) {
    throw std::runtime_error("save requires a filename");
  }
  if (!storage_.ready())
    throw std::runtime_error("NSG save requires a loaded or built index");

  const auto &cfg = storage_.config();
  FileHeader header{};
  std::memcpy(header.magic, kMagic, sizeof(kMagic));
  header.version = cfg.vectors_u8 ? kUInt8Version : kVersion;
  header.header_size = sizeof(FileHeader);
  header.dimension = cfg.dim;
  header.node_count = cfg.count;
  header.width = cfg.width;
  header.entry = cfg.entry;
  header.entry_new = cfg.search_entry;
  header.graph_format = storage_.is_csr() ? kGraphCsr : kGraphFixed;
  header.hot_node_count = cfg.hot_node_count;
  header.node_size = cfg.fixed_stride;
  header.data_len = cfg.data_len;
  header.neighbor_len = cfg.neighbor_len;
  header.vector_record_size = storage_.vector_stride();
  header.sq8_meta_stride = sq8::kMetadataBytes;
  header.sq8_code_stride = storage_.code_stride();
  header.graph_offsets_bytes = storage_.offsets_.bytes;
  header.graph_neighbors_bytes = storage_.neighbors_.bytes;
  header.graph_edge_count = cfg.edge_count;
  header.hot_graph_bytes = storage_.hot_graph_.bytes +
                           header.graph_offsets_bytes +
                           header.graph_neighbors_bytes;
  header.cold_graph_bytes = storage_.cold_graph_.bytes;
  header.vector_bytes = storage_.vectors_.bytes;
  header.sq8_meta_bytes = storage_.meta_.bytes;
  header.sq8_code_bytes = storage_.codes_.bytes;
  header.reserved0 =
      cfg.vectors_u8 ? kMetricL2UInt8 : encode_metric(cfg.metric);

  io::write_index(filename, &header, sizeof(header), file_chunks(storage_));
}

void Index::load(const char *filename, const LayoutConfig &config) {
  if (filename == nullptr) {
    throw std::runtime_error("load requires a filename");
  }

  const int raw_fd = ::open(filename, O_RDONLY);
  if (raw_fd < 0) {
    throw std::system_error(errno, std::generic_category(),
                            std::string("Cannot open file: ") + filename);
  }
  io::ScopedFD fd(raw_fd);

  struct stat st {};
  if (::fstat(fd.get(), &st) != 0) {
    throw std::system_error(errno, std::generic_category(), "fstat");
  }

  FileHeader header{};
  io::read_exact(fd.get(), reinterpret_cast<char *>(&header), sizeof(header),
                 0);
  if (!is_valid_header(header)) {
    throw std::runtime_error("Unsupported CXL-NSG SQ8 index format");
  }
  const bool load_csr_graph = header.graph_format == kGraphCsr;
  const bool vectors_u8 = header.version == kUInt8Version;
  const Metric persisted_metric = decode_metric(header.reserved0);
  if (persisted_metric != metric_) {
    throw std::runtime_error("CXL-NSG persisted layout metric mismatch");
  }

  if (header.dimension != dimension_ || header.node_count != count_) {
    throw std::runtime_error(
        "CXL-NSG persisted layout dimension/node-count mismatch");
  }
  const auto expected_stride =
      Storage::vector_bytes_per_row(dimension_, metric_, vectors_u8);
  if (header.width == 0 || header.entry >= header.node_count ||
      header.entry_new >= header.node_count ||
      header.hot_node_count > header.node_count ||
      (header.graph_format != kGraphFixed &&
       header.graph_format != kGraphCsr) ||
      (!load_csr_graph && header.node_size == 0) ||
      header.vector_record_size != expected_stride ||
      header.sq8_meta_stride != sq8::kMetadataBytes ||
      header.sq8_code_stride != sq8::code_stride(header.dimension)) {
    throw std::runtime_error("Invalid CXL-NSG persisted layout header");
  }

  // Bound each segment by the remaining file length before multiplying.
  uint64_t remaining = static_cast<uint64_t>(st.st_size) - sizeof(header);
  auto consume = [&](uint64_t count, uint64_t stride, uint64_t bytes) {
    if ((count && stride > remaining / count) || count * stride != bytes)
      throw std::runtime_error("Invalid CXL-NSG segment length");
    remaining -= bytes;
  };
  consume(header.node_count, header.vector_record_size, header.vector_bytes);
  consume(header.node_count, header.sq8_meta_stride, header.sq8_meta_bytes);
  consume(header.node_count, header.sq8_code_stride, header.sq8_code_bytes);
  if (load_csr_graph) {
    consume(header.graph_edge_count, sizeof(unsigned),
            header.graph_neighbors_bytes);
    consume(1, header.graph_offsets_bytes, header.graph_offsets_bytes);
  } else {
    consume(header.hot_node_count, header.node_size, header.hot_graph_bytes);
    consume(header.node_count - header.hot_node_count, header.node_size,
            header.cold_graph_bytes);
  }
  const bool offsets_u32 =
      header.graph_offsets_bytes == (count_ + 1) * sizeof(uint32_t);
  if (load_csr_graph) {
    if ((!offsets_u32 &&
         header.graph_offsets_bytes != (count_ + 1) * sizeof(uint64_t)) ||
        header.hot_graph_bytes !=
            header.graph_offsets_bytes + header.graph_neighbors_bytes ||
        header.cold_graph_bytes ||
        header.graph_edge_count > count_ * header.width)
      throw std::runtime_error("Invalid CXL-NSG CSR graph size");
  } else if (header.node_size % sizeof(unsigned)) {
    throw std::runtime_error("Unaligned CXL-NSG graph record");
  }
  const size_t total_bytes = static_cast<size_t>(st.st_size) - remaining;
  Storage next(config,
               {.count = count_,
                .dim = dimension_,
                .metric = metric_,
                .vectors_u8 = vectors_u8,
                .width = header.width,
                .entry = header.entry,
                .search_entry = header.entry_new,
                .hot_node_count = static_cast<unsigned>(header.hot_node_count),
                .edge_count = load_csr_graph ? header.graph_edge_count : 0,
                .offsets_u32 = load_csr_graph && offsets_u32,
                .fixed_stride = load_csr_graph ? 0 : header.node_size,
                .data_len = header.data_len,
                .neighbor_len = header.neighbor_len});
  io::read_chunks(fd.get(), file_chunks(next), total_bytes - sizeof(header));
  fd.close();

  next.validate_graph();
  storage_ = std::move(next);
}

} // namespace cxl_vector::nsg
