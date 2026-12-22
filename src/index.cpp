#include "hnsw/index.h"
#include "cxl_vector.h"
#include "memory/binding.h"
#include "nsg/index.h"
#include "scheduler.h"
#include <atomic>

namespace cxl_vector {
namespace {
// Only one live Index can own the process pool. Start it on the first search.
class IndexSession {
public:
  IndexSession() {
    if (active_.test_and_set())
      throw std::logic_error(
          "Only one live CXL-Vector index is supported per process");
  }
  IndexSession(const IndexSession &) = delete;
  IndexSession &operator=(const IndexSession &) = delete;
  ~IndexSession() {
    Scheduler::teardown();
    active_.clear();
  }

private:
  inline static std::atomic_flag active_{};
};

} // namespace

struct Index::Impl {
  // Release the session only after the backend releases its storage.
  IndexSession session;
  // HNSW specializes on distance type. NSG reads the dtype from its layout.
  std::unique_ptr<hnsw::Index<float>> hnsw_f32_;
  std::unique_ptr<hnsw::Index<int>> hnsw_u8_;
  std::unique_ptr<nsg::Index> nsg_;
};

Index::Index(Backend backend, Metric metric, std::size_t dim)
    : impl_(std::make_unique<Impl>()), backend_(backend), metric_(metric),
      dim_(dim) {}

Index::~Index() = default;
Index::Index(Index &&) noexcept = default;
Index &Index::operator=(Index &&) noexcept = default;

void Index::attach(std::unique_ptr<hnsw::Index<float>> graph) {
  impl_->hnsw_f32_ = std::move(graph);
}

void Index::attach(std::unique_ptr<hnsw::Index<int>> graph) {
  impl_->hnsw_u8_ = std::move(graph);
}

void Index::attach(std::unique_ptr<nsg::Index> graph) {
  impl_->nsg_ = std::move(graph);
}

Index Index::load_hnsw(const std::string &path, std::size_t dim,
                       Metric metric) {
  const hnsw::IndexFile file(path, dim, metric);
  detail::ScopedBinding binding;
  Index index(Backend::HNSW, metric, dim);
  if (file.encoding() == DataType::UInt8)
    index.attach(
        std::make_unique<hnsw::Index<int>>(file, file.make_allocator()));
  else
    index.attach(
        std::make_unique<hnsw::Index<float>>(file, file.make_allocator()));
  return index;
}

// Load a persisted CXL-NSG SQ8 layout (as written by save()).
Index Index::load_nsg(const std::string &layout_path, Metric metric) {
  const nsg::LayoutInfo info = nsg::read_layout_info(layout_path.c_str());
  detail::ScopedBinding binding;
  Index index(Backend::NSG, metric, info.dimension);
  auto graph =
      std::make_unique<nsg::Index>(info.dimension, info.node_count, metric);
  nsg::LayoutConfig config;
  config.cxl_node = numa::default_cxl_node(info.vector_bytes);
  graph->load(layout_path.c_str(), config);
  index.attach(std::move(graph));
  return index;
}

void Index::save(const std::string &path) const {
  Scheduler::QueryScope batch;
  if (impl_->hnsw_u8_) {
    impl_->hnsw_u8_->save(path);
  } else if (backend_ == Backend::HNSW) {
    impl_->hnsw_f32_->save(path);
  } else {
    impl_->nsg_->save(path.c_str());
  }
}

template <VectorElement T>
void Index::search_into(const T *queries, std::size_t nq,
                        const SearchParams &params, std::int64_t *labels,
                        float *distances, std::uint64_t *latency_us) const {
  validate_search<T>(nq, params);
  if (!nq)
    return;
  if (!queries || !labels)
    throw std::invalid_argument("Missing query or label buffer");
  Scheduler::QueryScope batch;
  detail::ScopedBinding binding;
  Scheduler::setup(params.threads ? static_cast<std::size_t>(params.threads)
                                  : detail::default_threads());
  const auto width = params.effective_width();
  auto search = [&](const auto &backend) {
    backend->search_into(queries, nq, params.k, width, labels, distances,
                         latency_us);
  };
  if (backend_ == Backend::NSG)
    search(impl_->nsg_);
  else if constexpr (std::is_same_v<T, uint8_t>)
    search(impl_->hnsw_u8_);
  else
    search(impl_->hnsw_f32_);
}

bool Index::is_uint8() const {
  return backend_ == Backend::HNSW ? impl_->hnsw_u8_ != nullptr
                                   : impl_->nsg_->vectors_u8();
}

NumaNodes Index::numa_nodes() const {
  if (impl_->nsg_)
    return impl_->nsg_->numa_nodes();
  return impl_->hnsw_u8_ ? impl_->hnsw_u8_->numa_nodes()
                         : impl_->hnsw_f32_->numa_nodes();
}

std::size_t Index::size() const noexcept {
  if (backend_ == Backend::NSG)
    return impl_->nsg_->size();
  return impl_->hnsw_u8_ ? impl_->hnsw_u8_->size() : impl_->hnsw_f32_->size();
}

template void Index::search_into(const float *, std::size_t,
                                 const SearchParams &, std::int64_t *, float *,
                                 std::uint64_t *) const;
template void Index::search_into(const std::uint8_t *, std::size_t,
                                 const SearchParams &, std::int64_t *, float *,
                                 std::uint64_t *) const;

} // namespace cxl_vector
