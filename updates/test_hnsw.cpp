#include "build.h"
#include "hnsw/builder.h"
#include "hnsw/editor.h"
#include "hnsw/exact_search.h"
#include "hnsw/graph_adapter.h"
#include "hnsw/index.h"
#include "hnsw/persistence.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unistd.h>
#include <vector>

// The serving index exposes no insertion, deletion or relabeling operations.
template <class T>
concept MutableGraph = requires(T &graph) {
  graph.markDelete(0);
}
|| requires(T &graph) { graph.setExternalLabel(0, 0); }
|| requires(T &graph) { graph.addPoint(nullptr, 0); };
static_assert(!MutableGraph<cxl_vector::hnsw::Index<float>>);
static_assert(!MutableGraph<cxl_vector::hnsw::Index<int>>);
template class cxl_vector::hnsw::Builder<float>;
template class cxl_vector::hnsw::Builder<int>;
template class cxl_vector::hnsw::IndexEditor<float>;
template class cxl_vector::hnsw::IndexEditor<int>;

namespace {

void require(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

float exact_l2(const float *a, const float *b, std::size_t dim) {
  float sum = 0.0f;
  for (std::size_t d = 0; d < dim; ++d) {
    const float diff = a[d] - b[d];
    sum += diff * diff;
  }
  return sum;
}

} // namespace

int main() {
  constexpr std::size_t kDim = 4;
  constexpr std::size_t kCount = 10;
  std::vector<float> points(kCount * kDim, 0.0f);
  for (std::size_t i = 0; i < kCount; ++i) {
    points[i * kDim] = static_cast<float>(i);
    points[i * kDim + 1] = static_cast<float>(i % 3);
  }

  for (std::size_t m : {0, 1, 10001}) {
    bool rejected = false;
    try {
      cxl_vector::Builder::build_hnsw(points.data(), kCount, kDim,
                                      cxl_vector::Metric::L2, m);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "HNSW accepted an invalid M");
  }
  hnswlib::L2Space space(kDim);
  cxl_vector::hnsw::Builder<float> builder(&space, kCount, 4, 16, 100, false);
  for (std::size_t i = 0; i < kCount; ++i) {
    builder.addPoint(points.data() + i * kDim,
                     static_cast<hnswlib::labeltype>(i));
  }

  auto index =
      cxl_vector::hnsw::convert_builder(builder, kDim, cxl_vector::Metric::L2);
  constexpr size_t width = 8;

  constexpr size_t nq = 3;
  const float queries[nq * kDim] = {
      0.1f, 0.0f, 0.0f, 0.0f, 5.2f, 2.0f, 0.0f, 0.0f, 9.0f, 0.0f, 0.0f, 0.0f,
  };
  const auto *query0 = queries;
  const auto *query1 = queries + kDim;

  cxl_vector::hnsw::GraphAdapter<float>::QueryState reusable_state;
  reusable_state.reset(query0, width, 2 * width, 4);
  require(reusable_state.pending_ids.size() >= 4,
          "HNSW QueryState should grow pending neighbor scratch on reset");
  static_assert(cxl_vector::rerank_budget(10) == 12);
  static_assert(cxl_vector::rerank_budget(50) == 60);
  static_assert(cxl_vector::rerank_budget(100) == 120);
  static_assert(cxl_vector::rerank_budget(6) == 8);
  static_assert(cxl_vector::SearchParams{100, 64}.effective_width() == 120);

  // On this small graph, every result must match a distinct exact neighbor.
  for (std::size_t k : {std::size_t{1}, std::size_t{3}}) {
    std::vector<std::int64_t> labels(nq * k);
    std::vector<float> distances(nq * k);
    index->search_into(queries, nq, k, width, labels.data(), distances.data());
    for (std::size_t q = 0; q < nq; ++q) {
      const float *query = queries + q * kDim;
      std::vector<float> truth(kCount);
      for (std::size_t i = 0; i < kCount; ++i) {
        truth[i] = exact_l2(query, points.data() + i * kDim, kDim);
      }
      std::sort(truth.begin(), truth.end());

      std::vector<bool> seen(kCount);
      for (std::size_t i = 0; i < k; ++i) {
        const auto label = static_cast<std::size_t>(labels[q * k + i]);
        const auto distance = distances[q * k + i];
        require(label < kCount && !seen[label],
                "Invalid or duplicate HNSW label");
        seen[label] = true;
        require(std::fabs(exact_l2(query, points.data() + label * kDim, kDim) -
                          distance) < 1e-5f,
                "HNSW distance does not match its label");
        require(std::fabs(distance - truth[i]) < 1e-4f,
                "HNSW results do not match sorted brute-force distances");
      }
    }
  }
  std::int64_t untouched = 12345;
  index->search_into(queries, nq, 0, width, &untouched);
  index->search_into(queries, 0, 1, width, &untouched);
  require(untouched == 12345, "An empty search wrote a label");

  cxl_vector::hnsw::ExactSearch exact(*index, width);
  struct RejectAll : hnswlib::BaseFilterFunctor {
    bool operator()(hnswlib::labeltype) override { return false; }
  } reject;
  require(exact.searchKnn(query0, 3, &reject).empty(),
          "A filtered neighbor escaped the label filter");
  const auto best = exact.searchKnn(query1, 1).top();
  const float expected = exact_l2(query1, points.data() + 5 * kDim, kDim);
  require(best.second == 5 && std::fabs(best.first - expected) < 1e-6f,
          "Scalar search returned a coarse distance");
  std::vector<uint64_t> latency;
  const auto raw = exact.search_batch_exact(
      {query0, query1, queries + 2 * kDim}, 1, &latency);
  require(raw[1].front() == best && latency.size() == nq,
          "Raw batch and scalar distances disagree");
  hnswlib::EpsilonSearchStopCondition<float> limit(1000.f, 1, 2);
  const auto capped = exact.searchBaseLayerST<false>(
      index->getEntryPoint(), query1, 8, nullptr, &limit);
  require(capped.size() == 2, "Search ignored the custom candidate limit");
  hnswlib::EpsilonSearchStopCondition<float> stop(0.1f, kCount, kCount);
  auto nearby = exact.searchStopConditionClosest(query1, stop);
  require(nearby.size() == 1 && nearby.front() == best,
          "Stop condition did not limit results to the search radius");

  index->checkIntegrity();

  cxl_vector::hnsw::IndexEditor editor(*index);
  // Use a non-identity label and persist a deletion before the first lookup
  // on the loaded index.
  editor.setExternalLabel(3, 1003);
  bool invalid_label = false;
  try {
    editor.setExternalLabel(3, UINT64_MAX);
  } catch (const std::invalid_argument &) {
    invalid_label = true;
  }
  require(invalid_label && index->getExternalLabel(3) == 1003,
          "An invalid label must leave the previous mapping intact");
  auto check_deleted = [&](auto &graph) {
    std::int64_t labels[kCount]{};
    float distances[kCount]{};
    graph.search_into(points.data() + 3 * kDim, 1, kCount, width, labels,
                      distances);
    for (size_t i = 0; i < kCount - 1; ++i)
      require(labels[i] >= 0 && labels[i] != 1003,
              "A live node is missing or deleted");
    require(labels[kCount - 1] == -1 &&
                distances[kCount - 1] == std::numeric_limits<float>::infinity(),
            "Missing HNSW hits must have label -1 and infinite distance");
  };
  editor.markDelete(1003);
  check_deleted(*index);
  require(index->isMarkedDeleted(3), "Deletion used the wrong internal ID");
  char path[] = "/tmp/cxl-vector-test-XXXXXX";
  const int fd = mkstemp(path);
  require(fd >= 0, "mkstemp failed");
  close(fd);
  // Native builder files and compact serving files use distinct layouts.
  builder.markDelete(3);
  builder.saveIndex(path);
  {
    cxl_vector::hnsw::Builder<float> restored(&space, std::string(path));
    require(restored.getDeletedCount() == 1, "Builder lost a deletion");
    restored.unmarkDelete(3);
    const auto hit = restored.searchKnn(points.data() + 3 * kDim, 1);
    require(!hit.empty() && hit.top().second == 3,
            "Builder reload lost a label");
  }
  index->save(path);
  cxl_vector::hnsw::Index<float> loaded(path, kDim, cxl_vector::Metric::L2);
  loaded.checkIntegrity();
  bool rejected_metric = false;
  try {
    cxl_vector::hnsw::Index<float> mismatch(path, kDim, cxl_vector::Metric::IP);
  } catch (const std::invalid_argument &) {
    rejected_metric = true;
  }
  require(rejected_metric, "Loaded an L2 index with an IP distance space");

  // Version 4 files written before metric tagging used zero flags.
  cxl_vector::hnsw::FileHeader header{};
  std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
  file.read(reinterpret_cast<char *>(&header), sizeof(header));
  auto write_header = [&] {
    file.seekp(0);
    file.write(reinterpret_cast<const char *>(&header), sizeof(header));
    file.flush();
    require(file.good(), "Failed to update the test index header");
  };
  header.flags = 0;
  write_header();
  cxl_vector::hnsw::Index<float> legacy(path, kDim, cxl_vector::Metric::L2);
  check_deleted(legacy);
  // Corrupt the second offset on disk, without exposing mutable storage.
  const auto tail_bytes = header.total_upper_bytes +
                          header.total_level0_edges * sizeof(uint32_t) +
                          kCount * sizeof(uint64_t);
  file.seekg(-static_cast<std::streamoff>(tail_bytes), std::ios::end);
  uint64_t saved_offset{};
  file.read(reinterpret_cast<char *>(&saved_offset), sizeof(saved_offset));
  file.seekp(-static_cast<std::streamoff>(tail_bytes), std::ios::end);
  const uint64_t invalid_offset = header.total_level0_edges + 1;
  file.write(reinterpret_cast<const char *>(&invalid_offset),
             sizeof(invalid_offset));
  file.flush();
  require(file.good(), "Failed to corrupt the test index");
  bool invalid_row = false;
  try {
    cxl_vector::hnsw::Index<float> invalid(path, kDim, cxl_vector::Metric::L2);
  } catch (const std::runtime_error &) {
    invalid_row = true;
  }
  require(invalid_row, "Integrity check accepted an invalid level 0 row");
  // Repair the row so the next check isolates the entry point.
  file.seekp(-static_cast<std::streamoff>(tail_bytes), std::ios::end);
  file.write(reinterpret_cast<const char *>(&saved_offset),
             sizeof(saved_offset));
  const auto entry = header.enterpoint_node;
  header.enterpoint_node = kCount;
  write_header();
  bool rejected_entry = false;
  try {
    cxl_vector::hnsw::Index<float> invalid(path, kDim, cxl_vector::Metric::L2);
  } catch (const std::runtime_error &) {
    rejected_entry = true;
  }
  require(rejected_entry, "Loaded an invalid entry point");
  header.enterpoint_node = entry;
  write_header();
  file.close();
  // A pathname may disappear between validation and segment reads.
  const cxl_vector::hnsw::IndexFile validated(path, kDim,
                                              cxl_vector::Metric::L2);
  require(unlink(path) == 0, "Failed to unlink temporary HNSW file");
  cxl_vector::hnsw::Index<float> detached(validated, nullptr);
  check_deleted(detached);
  require(loaded.isMarkedDeleted(3), "Deletion did not survive reload");
  check_deleted(loaded);
  cxl_vector::hnsw::IndexEditor loaded_editor(loaded);
  loaded_editor.unmarkDelete(1003);
  bool bad_type = false;
  try {
    (void)loaded_editor.getDataByLabel<uint8_t>(1003);
  } catch (const std::invalid_argument &) {
    bad_type = true;
  }
  require(bad_type, "Label lookup accepted the wrong vector type");
  std::int64_t restored = -1;
  loaded.search_into(points.data() + 3 * kDim, 1, 1, width, &restored);
  require(restored == 1003, "Restored label missing from batch search");
  require(loaded.getDeletedCount() == 0 &&
              loaded_editor.getDataByLabel<float>(1003)[0] == points[3 * kDim],
          "Reverse lookup failed after reload");
  for (size_t id = 0; id < kCount; ++id) {
    for (int level = 0; level <= builder.getElementLevel(id); ++level) {
      require(loaded_editor.neighbors(id, level) == editor.neighbors(id, level),
              "Neighbor list changed after reload");
    }
  }

  loaded_editor.setExternalLabel(3, 2003);
  require(loaded_editor.getDataByLabel<float>(2003)[0] == points[3 * kDim],
          "Relabeling left the reverse lookup stale");
  bool duplicate = false;
  try {
    loaded_editor.setExternalLabel(3, loaded.getExternalLabel(4));
  } catch (const std::invalid_argument &) {
    duplicate = true;
  }
  require(duplicate && loaded.getExternalLabel(3) == 2003,
          "Relabeling must preserve the index on duplicate labels");
  bool missing = false;
  try {
    loaded_editor.markDelete(1003);
  } catch (const std::runtime_error &) {
    missing = true;
  }
  require(missing && !loaded.isMarkedDeleted(3),
          "A retired label must not delete the relabeled node");

  for (std::size_t i = 0; i < kCount; ++i)
    loaded_editor.markDelete(loaded.getExternalLabel(i));
  std::int64_t deleted[nq * 3]{};
  loaded.search_into(queries, nq, 3, width, deleted);
  for (auto label : deleted)
    require(label == -1, "Deleted level 0 seed leaked into results");

  std::cout << "test_batch_ann_hnsw_adapter passed" << std::endl;
  return 0;
}
