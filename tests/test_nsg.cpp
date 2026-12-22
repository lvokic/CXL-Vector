#include "nsg.h"
#include "nsg/graph_adapter.h"
#include "nsg/index.h"
#include "scheduler.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

void require(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::string write_fixture() {
  char path_template[] = "/tmp/test_batch_ann_nsgXXXXXX";
  const int fd = mkstemp(path_template);
  require(fd >= 0, "mkstemp failed");
  close(fd);

  const std::string path = std::string(path_template) + ".nsg";
  require(std::rename(path_template, path.c_str()) == 0, "rename failed");

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  require(out.good(), "failed to open fixture file");

  const unsigned width = 3;
  const unsigned entry = 2;
  const std::vector<std::vector<unsigned>> graph = {
      {},
      {3},
      {0, 1},
      {},
  };
  out.write(reinterpret_cast<const char *>(&width), sizeof(width));
  out.write(reinterpret_cast<const char *>(&entry), sizeof(entry));
  for (const auto &neighbors : graph) {
    const unsigned degree = static_cast<unsigned>(neighbors.size());
    out.write(reinterpret_cast<const char *>(&degree), sizeof(degree));
    out.write(reinterpret_cast<const char *>(neighbors.data()),
              static_cast<std::streamsize>(degree * sizeof(unsigned)));
  }
  return path;
}

constexpr unsigned kDim = 8;
constexpr unsigned kNodeCount = 4;

void fill_points(float *buffer) {
  for (unsigned i = 0; i < kNodeCount * kDim; ++i) {
    buffer[i] = 0.0f;
  }
  buffer[0 * kDim] = 0.0f;
  buffer[1 * kDim] = 1.0f;
  buffer[2 * kDim] = 2.0f;
  buffer[3 * kDim] = 3.0f;
}

} // namespace

int main() {
  const std::string graph_path = write_fixture();
  try {
    cxl_vector::nsg::QueryState reusable_state;
    reusable_state.pending_ids.resize(1);
    reusable_state.pending_count = 1;
    reusable_state.top_candidates.push({1.0f, 1});
    reusable_state.frontier.push({1.0f, 1});
    reusable_state.visited.test_and_set(1);
    reusable_state.reset(nullptr, 8, 16, 4);
    require(reusable_state.top_candidates.empty() &&
                reusable_state.frontier.empty() &&
                !reusable_state.visited.test_and_set(1),
            "NSG QueryState reset should clear candidates and visited IDs");
    require(reusable_state.pending_ids.size() >= 4 &&
                reusable_state.pending_count == 0,
            "NSG QueryState reset should own pending scratch capacity");

    float points[kNodeCount * kDim];
    fill_points(points);

    cxl_vector::nsg::Index backend(kDim, kNodeCount, cxl_vector::Metric::L2);
    cxl_vector::nsg::LayoutConfig config;
    cxl_vector::nsg::Importer::load(backend, graph_path.c_str(), points,
                                    config);
    require(backend.size() == kNodeCount && backend.dim() == kDim,
            "NSG conversion changed the index shape");

    std::int64_t all_ids[kNodeCount]{};
    backend.search_into(points + 2 * kDim, 1, kNodeCount, kNodeCount, all_ids);
    require(all_ids[0] == 2, "NSG did not return its entry for a self-query");
    bool seen[kNodeCount]{};
    for (std::int64_t id : all_ids) {
      require(id >= 0 && id < kNodeCount && !seen[id],
              "NSG missing or duplicate node");
      seen[id] = true;
    }

    const float batch_queries[2 * kDim] = {
        1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        3.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    };

    std::int64_t single0[2] = {999, 999};
    std::int64_t single1[2] = {999, 999};
    backend.search_into(batch_queries, 1, 2, 1, single0);
    backend.search_into(batch_queries + kDim, 1, 2, 1, single1);

    std::int64_t batch_ids[4] = {999, 999, 999, 999};
    backend.search_into(batch_queries, 2, 2, 1, batch_ids);

    require(batch_ids[0] == single0[0] && batch_ids[1] == single0[1] &&
                batch_ids[2] == single1[0] && batch_ids[3] == single1[1],
            "NSG batch results must match single-query results");

    cxl_vector::Scheduler::setup(2);
    std::int64_t scheduled_batch_ids[4] = {999, 999, 999, 999};
    backend.search_into(batch_queries, 2, 2, 1, scheduled_batch_ids);
    cxl_vector::Scheduler::teardown();
    require(scheduled_batch_ids[0] == single0[0] &&
                scheduled_batch_ids[1] == single0[1] &&
                scheduled_batch_ids[2] == single1[0] &&
                scheduled_batch_ids[3] == single1[1],
            "The scheduler must preserve NSG batch results");

    std::int64_t padded[kNodeCount + 1]{};
    float distances[kNodeCount + 1]{};
    backend.search_into(batch_queries, 1, kNodeCount + 1, 1, padded, distances);
    require(padded[kNodeCount] == -1 &&
                distances[kNodeCount] == std::numeric_limits<float>::infinity(),
            "Missing NSG hits must have label -1 and infinite distance");

    std::int64_t untouched = 12345;
    backend.search_into(batch_queries, 0, 1, 2, &untouched);
    require(untouched == 12345, "zero-query NSG batch should not write output");
    backend.search_into(batch_queries, 1, 0, 2, &untouched);
    require(untouched == 12345, "zero-k NSG batch should not write output");

    // Truncate the last degree word. Loading must fail before any row access.
    const auto length =
        std::ifstream(graph_path, std::ios::binary | std::ios::ate).tellg();
    require(::truncate(graph_path.c_str(), static_cast<off_t>(length) - 4) == 0,
            "truncate failed");
    bool rejected = false;
    try {
      cxl_vector::nsg::Importer::load(backend, graph_path.c_str(), points,
                                      config);
    } catch (const std::runtime_error &) {
      rejected = true;
    }
    require(rejected, "NSG conversion accepted a missing row");
    std::int64_t after_conversion[2]{};
    backend.search_into(batch_queries, 1, 2, 1, after_conversion);
    require(after_conversion[0] == single0[0] &&
                after_conversion[1] == single0[1],
            "Failed NSG conversion replaced live storage");

    // Loading a corrupt CSR graph must leave the previous storage searchable.
    backend.save(graph_path.c_str());
    backend.load(graph_path.c_str(), config);
    {
      std::fstream file(graph_path,
                        std::ios::in | std::ios::out | std::ios::binary);
      uint32_t header_bytes{};
      // The file starts with a 16-byte magic and a 32-bit version.
      file.seekg(16 + sizeof(uint32_t));
      file.read(reinterpret_cast<char *>(&header_bytes), sizeof(header_bytes));
      const uint64_t invalid = 1;
      file.seekp(header_bytes);
      file.write(reinterpret_cast<const char *>(&invalid), sizeof(invalid));
      require(file.good(), "Failed to corrupt the first CSR offset");
    }
    bool rejected_reload = false;
    try {
      backend.load(graph_path.c_str(), config);
    } catch (const std::runtime_error &) {
      rejected_reload = true;
    }
    require(rejected_reload, "NSG accepted an invalid first CSR offset");
    std::int64_t after_reload[2]{};
    backend.search_into(batch_queries, 1, 2, 1, after_reload);
    require(after_reload[0] == single0[0] && after_reload[1] == single0[1],
            "Failed NSG reload replaced live storage");

    std::remove(graph_path.c_str());
  } catch (...) {
    cxl_vector::Scheduler::teardown();
    std::remove(graph_path.c_str());
    throw;
  }
  return 0;
}
