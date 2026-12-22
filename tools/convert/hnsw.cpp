#include "hnsw/index.h"
#include "hnswlib_reader.h"
#include "materialize.h"

#include "cxl_vector_converter.h"
#include "memory/binding.h"

namespace cxl_vector {
namespace {
template <typename Distance>
std::unique_ptr<hnsw::Index<Distance>> import_hnsw(const std::string &path,
                                                   size_t dim, Metric metric) {
  using Scalar = typename hnsw::Index<Distance>::Scalar;
  if (!dim || dim > UINT32_MAX ||
      (std::is_same_v<Scalar, uint8_t> && metric != Metric::L2))
    throw std::invalid_argument("Invalid native HNSW dimension or metric");
  const auto row_bytes = dim * sizeof(Scalar);
  hnsw::detail::HnswlibReader source(path, row_bytes);
  const auto rows = source.current_element_count();
  auto allocator = hnsw::Storage::make_allocator(
      {rows, dim, row_bytes, 2 * source.M(), source.M(),
       std::is_same_v<Scalar, uint8_t> ? DataType::UInt8 : DataType::Float32},
      rows * 2 * source.M());
  return hnsw::materialize<Distance>(source, dim, metric, std::move(allocator));
}

} // namespace

Index Converter::from_hnswlib(const std::string &path, std::size_t dim,
                              Metric metric, DataType dtype) {
  detail::ScopedBinding binding;
  Index index(Backend::HNSW, metric, dim);
  if (dtype == DataType::UInt8)
    index.attach(import_hnsw<int>(path, dim, metric));
  else
    index.attach(import_hnsw<float>(path, dim, metric));
  return index;
}

} // namespace cxl_vector
