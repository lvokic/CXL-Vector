// Offline conversion follows the same NUMA policy as search.
#include "common.h"
#include "cxl_vector_converter.h"
#include "hnswlib_reader.h"
#include "mapped_file.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
using cxl_vector::DataType;
using cxl_vector::Index;
using cxl_vector::Metric;
using cxl_vector::tools::dimension;
using cxl_vector::tools::TemporaryFile;

constexpr auto usage = R"(Usage:
  cxl_vector_convert hnsw f32|u8 l2|ip DIM INPUT.hnsw OUTPUT.cxl_hnsw
  cxl_vector_convert nsg  f32|u8 l2|ip GRAPH.nsg BASE.xbin OUTPUT.cxl_nsg
  cxl_vector_convert nsg-from-hnsw f32|u8 l2|ip INPUT.hnsw BASE.xbin OUTPUT.cxl_nsg

Use the original metric and dtype. Byte vectors require L2.
BASE.xbin contains two uint32 values (rows, dimension) followed by row-major vectors.
nsg-from-hnsw uses level 0 only. HNSW labels must be base row IDs.
The output must not exist.)";

// The native reader owns the upper-link offsets. Remapping level 0 needs
// an inverse permutation and one adjacency list, independent of edge count.
void write_level_zero(const char *source, size_t rows, size_t vector_bytes,
                      const std::string &path) {
  const cxl_vector::hnsw::detail::HnswlibReader graph(source, vector_bytes);
  if (graph.current_element_count() != rows)
    throw std::invalid_argument("HNSW and base row counts differ");
  std::vector<uint32_t> internal(rows, UINT32_MAX);
  for (size_t id = 0; id < rows; ++id) {
    const auto label = graph.external_label(id);
    if (label >= rows || internal[label] != UINT32_MAX)
      throw std::invalid_argument("HNSW labels must cover each base row once");
    internal[label] = id;
  }

  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(path, std::ios::binary);
  const uint32_t width = 2 * graph.M();
  const auto entry = graph.external_label(graph.entry_point());
  const uint32_t header[] = {width, static_cast<uint32_t>(entry)};
  out.write(reinterpret_cast<const char *>(header), sizeof(header));

  std::vector<uint32_t> row(width + 1);
  for (const auto id : internal) {
    const auto links = graph.level_neighbors(id, 0);
    row[0] = links.count;
    // Byte records can start at an unaligned address.
    std::memcpy(row.data() + 1, links.ptr, links.count * sizeof(uint32_t));
    for (size_t j = 1; j <= links.count; ++j)
      row[j] = graph.external_label(row[j]);
    out.write(reinterpret_cast<const char *>(row.data()),
              (links.count + 1) * sizeof(uint32_t));
  }
  out.close();
}

template <class T>
Index convert_nsg(const char *graph, const char *base, Metric metric,
                  bool from_hnsw, const char *output) {
  cxl_vector::detail::MappedFile<> file(base);
  uint32_t shape[2];
  if (file.bytes() < sizeof(shape))
    throw std::invalid_argument("Truncated xbin header");
  std::memcpy(shape, file.data(), sizeof(shape));
  const size_t rows = shape[0], dim = shape[1];
  const size_t payload = file.bytes() - sizeof(shape);
  if (!rows || !dim || payload % sizeof(T) || payload / sizeof(T) != rows * dim)
    throw std::invalid_argument(
        "Base xbin size does not match shape and dtype");
  const auto *vectors =
      reinterpret_cast<const T *>(file.data() + sizeof(shape));
  if (!from_hnsw)
    return cxl_vector::Converter::from_nsg(graph, vectors, rows, dim, metric);
  TemporaryFile level_zero(output);
  write_level_zero(graph, rows, dim * sizeof(T), level_zero.path());
  return cxl_vector::Converter::from_nsg(level_zero.path(), vectors, rows, dim,
                                         metric);
}

Index convert(std::string_view backend, std::string_view dtype,
              std::string_view metric, const char *first, const char *second,
              const char *output) {
  if ((dtype != "f32" && dtype != "u8") || (metric != "ip" && metric != "l2") ||
      (dtype == "u8" && metric == "ip"))
    throw std::invalid_argument("Expected f32 l2, f32 ip or u8 l2");
  const auto distance = metric == "l2" ? Metric::L2 : Metric::IP;
  if (backend == "hnsw")
    return cxl_vector::Converter::from_hnswlib(
        second, dimension(first), distance,
        dtype == "u8" ? DataType::UInt8 : DataType::Float32);
  const bool from_hnsw = backend == "nsg-from-hnsw";
  if (backend != "nsg" && !from_hnsw)
    throw std::invalid_argument("Expected hnsw, nsg or nsg-from-hnsw");
  if (dtype == "u8")
    return convert_nsg<uint8_t>(first, second, distance, from_hnsw, output);
  return convert_nsg<float>(first, second, distance, from_hnsw, output);
}

} // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << usage << '\n';
    return 0;
  }
  if (argc != 7) {
    std::cerr << usage << '\n';
    return 2;
  }
  try {
    if (std::filesystem::exists(argv[6]))
      throw std::invalid_argument("Output already exists: " +
                                  std::string(argv[6]));
    auto index = convert(argv[1], argv[2], argv[3], argv[4], argv[5], argv[6]);
    TemporaryFile temp(argv[6]);
    index.save(temp.path());
    temp.publish(argv[6]);
    std::cout << "Converted " << index.size() << " x " << index.dim() << " "
              << argv[2] << " " << argv[3] << " -> " << argv[6] << '\n';
  } catch (const std::exception &error) {
    std::cerr << "Conversion failed: " << error.what() << '\n';
    return 1;
  }
}
