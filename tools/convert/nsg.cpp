#include "nsg.h"
#include "cxl_vector_converter.h"
#include "mapped_file.h"
#include "memory/binding.h"

#include "distance/sq8/encode.h"
#include "utils/parallel.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace cxl_vector::nsg {

template <class T>
void Importer::load(Index &index, const char *filename, const T *data,
                    const LayoutConfig &config) {
  constexpr bool u8 = std::is_same_v<T, uint8_t>;
  if (!data || (u8 && index.metric_ != Metric::L2))
    throw std::invalid_argument("Invalid NSG base vectors or metric");
  static_assert(sizeof(unsigned) == 4);
  cxl_vector::detail::MappedFile<unsigned> file(filename);
  const auto *graph = file.data();
  const auto words = file.bytes() / sizeof(unsigned);
  if (words < 3 || !graph[0] || index.count_ > words - 2)
    throw std::runtime_error("Invalid NSG header");

  // Two header words (width, entry), then [degree, neighbor IDs...] per row.
  // Preserve the native ID order and self-loops. Only CSR offsets need storage.
  std::vector<uint64_t> offsets;
  offsets.reserve(index.count_ + 1);
  offsets.push_back(0);
  unsigned max_id = graph[1];
  for (size_t cursor = 2; cursor < words;) {
    const auto degree = graph[cursor++];
    if (degree > graph[0] || degree > words - cursor)
      throw std::runtime_error("Invalid or truncated NSG row");
    for (unsigned j = 0; j < degree; ++j)
      max_id = std::max(max_id, graph[cursor++]);
    offsets.push_back(offsets.back() + degree);
  }
  const auto rows = offsets.size() - 1;
  if ((index.count_ && rows != index.count_) || rows > UINT32_MAX ||
      max_id >= rows)
    throw std::runtime_error("NSG node count or ID out of range");

  // New files use identity IDs, 64-bit CSR offsets and a DRAM graph.
  Storage next(config, {.count = rows,
                        .dim = index.dimension_,
                        .metric = index.metric_,
                        .vectors_u8 = u8,
                        .width = graph[0],
                        .entry = graph[1],
                        .search_entry = graph[1],
                        .hot_node_count = static_cast<unsigned>(rows),
                        .edge_count = offsets.back(),
                        .data_len = Storage::vector_bytes_per_row(
                            index.dimension_, index.metric_, u8)});
  std::memcpy(next.offsets_.base, offsets.data(), next.offsets_.bytes);
  auto *neighbors = reinterpret_cast<unsigned *>(next.neighbors_.base);
  parallel::for_range(rows, [&](size_t begin, size_t end) {
    for (size_t row = begin; row < end; ++row) {
      const size_t offset = offsets[row];
      const size_t degree = offsets[row + 1] - offset;
      // Skip two header words and the degree word of each row through this one.
      if (degree)
        std::memcpy(neighbors + offset, graph + 3 + row + offset,
                    degree * sizeof(unsigned));
    }
  });

  parallel::for_range(rows, [&](size_t begin, size_t end) {
    for (size_t row = begin; row < end; ++row) {
      const auto *vector = data + row * index.dimension_;
      auto *meta = reinterpret_cast<float *>(next.meta_.base +
                                             row * sq8::kMetadataBytes);
      auto *codes = reinterpret_cast<uint8_t *>(next.codes_.base +
                                                row * next.code_stride());
      sq8::encode(vector, index.dimension_, meta, codes, next.code_stride());
      char *record = next.vectors_.base + row * next.vector_stride();
      if (!u8 && index.metric_ == Metric::L2) {
        std::memcpy(record, &meta[2], sizeof(float));
        record += sizeof(float);
      }
      std::memcpy(record, vector, index.dimension_ * sizeof(T));
    }
  });
  index.storage_ = std::move(next);
  index.count_ = rows;
}

} // namespace cxl_vector::nsg

namespace cxl_vector {
template <VectorElement T>
Index Converter::from_nsg(const std::string &nsg_path, const T *base,
                          std::size_t n, std::size_t dim, Metric metric) {
  if (!base || !dim || !n || n > UINT32_MAX || dim > UINT32_MAX ||
      (std::is_same_v<T, uint8_t> && metric != Metric::L2))
    throw std::invalid_argument("Invalid NSG data shape or metric");
  detail::ScopedBinding binding;
  Index index(Backend::NSG, metric, dim);
  auto graph = std::make_unique<nsg::Index>(dim, n, metric);
  nsg::LayoutConfig config;
  const size_t stride = nsg::Storage::vector_bytes_per_row(
      dim, metric, std::is_same_v<T, uint8_t>);
  config.cxl_node = numa::default_cxl_node(CxlAllocator::bytes(n, stride));
  nsg::Importer::load(*graph, nsg_path.c_str(), base, config);
  index.attach(std::move(graph));
  return index;
}

template Index Converter::from_nsg(const std::string &, const float *,
                                   std::size_t, std::size_t, Metric);
template Index Converter::from_nsg(const std::string &, const std::uint8_t *,
                                   std::size_t, std::size_t, Metric);
} // namespace cxl_vector
