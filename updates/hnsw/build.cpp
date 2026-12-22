#include "build.h"
#include "builder.h"
#include "memory/binding.h"
#include <atomic>
#include <exception>
#include <omp.h>
namespace cxl_vector {
namespace detail {

inline std::unique_ptr<hnswlib::SpaceInterface<float>>
make_space(Metric metric, std::size_t dim) {
  if (metric == Metric::IP)
    return std::make_unique<hnswlib::InnerProductSpace>(dim);
  return std::make_unique<hnswlib::L2Space>(dim);
}

} // namespace detail

// Build a CXL-HNSW index from raw vectors.
Index Builder::build_hnsw(const float *data, std::size_t n, std::size_t dim,
                          Metric metric, std::size_t M,
                          std::size_t ef_construction) {
  if (!data || !n || !dim || n > UINT32_MAX || dim > UINT32_MAX ||
      dim > SIZE_MAX / sizeof(float) / n)
    throw std::invalid_argument("Invalid HNSW data shape");
  if (M < 2 || M > 10000)
    throw std::invalid_argument("HNSW M must be in [2, 10000]");
  detail::ScopedBinding binding;
  Index index(Backend::HNSW, metric, dim);
  auto space = detail::make_space(metric, dim);
  const int threads = static_cast<int>(detail::default_threads());
  auto allocator = hnsw::Storage::make_allocator(
      {n, dim, dim * sizeof(float), 2 * M, M, DataType::Float32}, n * 2 * M);
  hnsw::Builder<float> builder(space.get(), n, M, ef_construction);
  builder.addPoint(data, 0);
  std::exception_ptr error;
  std::atomic<bool> failed{false};
#pragma omp parallel for num_threads(threads) schedule(dynamic)
  for (std::size_t i = 1; i < n; ++i) {
    if (failed.load(std::memory_order_relaxed))
      continue;
    try {
      builder.addPoint(data + i * dim, i);
    } catch (...) {
      // OpenMP exceptions must be caught on the worker that raised them.
      if (!failed.exchange(true, std::memory_order_relaxed))
        error = std::current_exception();
    }
  }
  if (error)
    std::rethrow_exception(error);
  index.attach(
      hnsw::convert_builder(builder, dim, metric, std::move(allocator)));
  return index;
}

} // namespace cxl_vector
