#include "hnsw/graph_adapter.h"
#include "hnsw/index.h"

#include "search/batch.h"
#include <cstdint>

namespace cxl_vector::hnsw {

template <typename dist_t>
void Index<dist_t>::search_into(const Scalar *queries, size_t count, size_t k,
                                size_t width, int64_t *labels, float *distances,
                                uint64_t *latency_us) const {
  if (!count || !k)
    return;
  const GraphAdapter<dist_t> adapter(*this);
  const size_t budget = cxl_vector::rerank_budget(k);
  const size_t state_ef = effective_search_width(k, width);
  parallel_queries(count, latency_us, [&](size_t i) {
    thread_local QueryState<dist_t> state;
    adapter.initialize_query(state, queries + i * dim(), state_ef);
    adapter.route_upper_layers(state);
    adapter.search_level0(state);
    adapter.finish_query(state, k, budget, labels + i * k,
                         distances ? distances + i * k : nullptr);
  });
}

template void Index<float>::search_into(const Scalar *, size_t, size_t, size_t,
                                        int64_t *, float *, uint64_t *) const;
template void Index<int>::search_into(const Scalar *, size_t, size_t, size_t,
                                      int64_t *, float *, uint64_t *) const;
} // namespace cxl_vector::hnsw
