#include "nsg/graph_adapter.h"
#include "nsg/index.h"
#include "search/batch.h"
#include <type_traits>

namespace cxl_vector::nsg {

template <class T>
void Index::search_into(const T *queries, size_t count, size_t k,
                        size_t search_width, int64_t *labels, float *distances,
                        uint64_t *latency_us) const {
  if (vectors_u8() != std::is_same_v<T, std::uint8_t>)
    throw std::invalid_argument("Query type does not match NSG layout");
  if (!storage_.ready())
    throw std::runtime_error("NSG search requires a loaded or built index");

  if (!count || !k)
    return;

  const GraphAdapter adapter(storage_);
  const size_t width = effective_search_width(k, search_width);
  const size_t budget = rerank_budget(k);
  parallel_queries(count, latency_us, [&](size_t i) {
    thread_local QueryState state;
    adapter.initialize_query(state, queries + i * dimension_, width);
    adapter.search_level0(state, width);
    adapter.finish_query(state, k, budget, labels + i * k,
                         distances ? distances + i * k : nullptr);
  });
}

template void Index::search_into(const float *, size_t, size_t, size_t,
                                 int64_t *, float *, uint64_t *) const;
template void Index::search_into(const uint8_t *, size_t, size_t, size_t,
                                 int64_t *, float *, uint64_t *) const;

} // namespace cxl_vector::nsg
