#include "cxl_vector.h"
#include "runner.h"

namespace {
template <typename T>
void run_search(const bench::Options &o, const bench::Matrix<T> &q,
                const bench::Matrix<uint32_t> &gt) {
  const auto metric =
      o.metric == "ip" ? cxl_vector::Metric::IP : cxl_vector::Metric::L2;
  auto index = o.backend == "hnsw"
                   ? cxl_vector::Index::load_hnsw(o.index, q.cols, metric)
                   : cxl_vector::Index::load_nsg(o.index, metric);
  if (index.dim() != q.cols || o.k > index.size())
    throw std::invalid_argument("Query dimension or K incompatible with index");
  const auto placement = index.numa_nodes();
  std::cout << "[placement] dram=" << placement.dram_node
            << " cxl=" << placement.cxl_node << '\n';
  const cxl_vector::SearchParams params{o.k, o.width,
                                        static_cast<int>(o.threads)};
  std::vector<int64_t> labels(q.rows * o.k);
  bench::measure(o, q.rows, gt.values.data(), gt.cols, labels.data(), [&] {
    index.search_into(q.values.data(), q.rows, params, labels.data());
  });
  std::vector<uint64_t> times(q.rows);
  index.search_into(q.values.data(), q.rows, params, labels.data(), nullptr,
                    times.data());
  bench::service_times(times);
}
} // namespace

int main(int argc, char **argv) {
  try {
    const auto options = bench::parse(argc, argv);
    // Bind before the first touch of query and ground-truth buffers.
    cxl_vector::detail::ScopedBinding binding;
    if (options.dtype == "u8")
      bench::run<uint8_t>(options, run_search<uint8_t>);
    else
      bench::run<float>(options, run_search<float>);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
