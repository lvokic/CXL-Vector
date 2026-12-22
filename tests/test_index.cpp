// Smoke test for the cxl_vector.h facade.
//
// Usage: test_cxl_vector_facade <hnsw|nsg|u8|ip>

#include "cxl_vector.h"
#include "cxl_vector_converter.h"
#include "hnsw/persistence.h"
#include "hnswlib_reader.h"
#include "memory/allocator.h"
#include "memory/numa.h"

#include <algorithm>
#include <barrier>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <limits>
#include <random>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::vector<float> make_dataset(std::size_t n, std::size_t dim, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> data(n * dim);
  for (auto &v : data)
    v = dist(rng);
  return data;
}

// Fraction of self-queries whose top-k results include the query itself.
double self_recall(cxl_vector::Index &index, const std::vector<float> &data,
                   std::size_t nq, std::size_t dim,
                   const cxl_vector::SearchParams &params) {
  require(index.dim() == dim, "Index dimension mismatch");
  auto result = index.search(data.data(), nq, params);
  std::vector<int64_t> ids(result.labels.size() + 1, -2);
  std::vector<float> scores(result.labels.size());
  index.search_into(data.data(), nq, params, ids.data(), scores.data());
  require(ids.back() == -2, "Output buffer overrun");
  require(std::equal(result.labels.begin(), result.labels.end(), ids.begin()),
          "Caller-owned output changed labels");
  if (!result.distances.empty())
    require(scores == result.distances,
            "Caller-owned output changed distances");
  require(result.nq == nq && result.k == params.k,
          "search result shape mismatch");
  std::size_t hits = 0;
  for (std::size_t q = 0; q < nq; ++q) {
    auto first = ids.begin() + q * params.k;
    auto last = first + params.k;
    std::sort(first, last);
    require(*first >= 0 && std::adjacent_find(first, last) == last,
            "Search returned a missing or duplicate label");
    for (std::size_t i = 0; i < params.k; ++i) {
      if (result.label(q, i) == static_cast<std::int64_t>(q)) {
        ++hits;
        break;
      }
    }
  }
  return static_cast<double>(hits) / static_cast<double>(nq);
}

// Exercise all standard budgets, then cross the FP32 block boundary and
// shrink the same worker's buffers back to a small search.
void check_reranking(const cxl_vector::Index &index,
                     const std::vector<float> &data) {
  constexpr size_t max_k = 250;
  std::vector<int64_t> labels(max_k);
  std::vector<float> scores(max_k);
  const auto dim = index.dim();
  for (size_t k : {10, 50, 100, 250, 1, 10}) {
    const cxl_vector::SearchParams params{k, 32, 1};
    index.search_into(data.data(), 1, params, labels.data(), scores.data());
    require(std::is_sorted(scores.begin(), scores.begin() + k),
            "FP32 reranking returned unordered distances");
    for (size_t i = 0; i < k; ++i) {
      const auto id = static_cast<size_t>(labels[i]);
      require(id < index.size(), "FP32 reranking returned an invalid ID");
      float expected = 0;
      for (size_t d = 0; d < dim; ++d) {
        const auto delta = data[d] - data[id * dim + d];
        expected += delta * delta;
      }
      require(std::abs(scores[i] - expected) <= 1e-5f * std::max(1.f, expected),
              "FP32 score does not match the returned label");
    }
  }
}

std::string temp_path(const char *suffix) {
  char path_template[] = "/tmp/cxl_vector_facadeXXXXXX";
  const int fd = mkstemp(path_template);
  require(fd >= 0, "mkstemp failed");
  close(fd);
  std::remove(path_template);
  return std::string(path_template) + suffix;
}

// Fail the second save before the first data write. The old inode must survive.
void check_failed_save(const cxl_vector::Index &index,
                       const std::string &path) {
  struct stat before {
  }, after{};
  require(::stat(path.c_str(), &before) == 0 && before.st_size > 256,
          "Missing original index");
  struct rlimit previous {};
  require(getrlimit(RLIMIT_FSIZE, &previous) == 0, "getrlimit failed");
  const auto handler = std::signal(SIGXFSZ, SIG_IGN);
  require(handler != SIG_ERR, "Cannot ignore SIGXFSZ");
  const struct rlimit small { 256, previous.rlim_max };
  require(setrlimit(RLIMIT_FSIZE, &small) == 0, "Cannot limit file size");
  bool failed = false;
  try {
    index.save(path);
  } catch (const std::system_error &error) {
    failed = error.code().value() == EFBIG;
  }
  require(setrlimit(RLIMIT_FSIZE, &previous) == 0, "Cannot restore file limit");
  std::signal(SIGXFSZ, handler);
  require(failed, "Saving beyond the file limit must fail");
  require(::stat(path.c_str(), &after) == 0 && before.st_ino == after.st_ino &&
              before.st_size == after.st_size,
          "A failed save changed the original index");
}

void check_index_memory() {
  using namespace cxl_vector;
  constexpr size_t page = alignment::HUGE_PAGE_SIZE;
  CxlAllocator::Plan plan;
  plan.add(MemoryTier::Dram, page - 1);
  plan.add(MemoryTier::Dram, 1);
  plan.add(MemoryTier::Cxl, 1);
  require(plan.dram_bytes() == 2 * page, "Missing cache-line padding");

  char *dram, *cxl;
  {
    CxlAllocator allocator(
        {numa::default_dram_node(), numa::default_cxl_node()}, plan);
    dram = allocator.allocate(page - 1, MemoryTier::Dram);
    require(allocator.allocate(1, MemoryTier::Dram) == dram + page,
            "Segment does not start on the next cache line");
    cxl = allocator.allocate(1, MemoryTier::Cxl);
    require(cxl != dram, "DRAM and CXL overlap");
    require(!allocator.allocate(0, MemoryTier::Cxl),
            "Empty segment has storage");
  }
  // Both mappings must be gone when the owning allocator goes out of scope.
  unsigned char resident;
  for (auto *base : {dram, cxl})
    require(mincore(base, 1, &resident) == -1 && errno == ENOMEM,
            "Index mapping leaked");
}

void check_concurrent_search(const cxl_vector::Index &index,
                             const std::vector<float> &data) {
  constexpr size_t nq = 48;
  const cxl_vector::SearchParams narrow{4, 6, 1};
  const cxl_vector::SearchParams wide{4, 72, 3};
  if (!cxl_vector::numa::cached_runtime_placement().tiered) {
    const auto nodes = index.numa_nodes();
    require(nodes.dram_node == -1 && nodes.cxl_node == -1,
            "Local index reported a NUMA binding");
  }
  const auto a = index.search(data.data(), nq, narrow);
  const auto b = index.search(data.data(), nq, wide);
  std::barrier start(2);
  auto submit = [&](auto params, const cxl_vector::SearchResult &expected) {
    start.arrive_and_wait();
    cpu_set_t before{}, after{};
    const bool tiered = index.numa_nodes().cxl_node >= 0;
    int policy_before = 0, policy_after = 0;
    if (tiered)
      require(get_mempolicy(&policy_before, nullptr, 0, nullptr, 0) == 0,
              "Read NUMA memory policy");
    require(sched_getaffinity(0, sizeof(before), &before) == 0,
            "Read affinity");
    for (int round = 0; round < 12; ++round) {
      const auto result = index.search(data.data(), nq, params);
      require(result.labels == expected.labels &&
                  result.distances == expected.distances,
              "Concurrent search differs from serial search");
    }
    if (tiered)
      require(get_mempolicy(&policy_after, nullptr, 0, nullptr, 0) == 0 &&
                  policy_before == policy_after,
              "Search changed caller memory policy");
    require(sched_getaffinity(0, sizeof(after), &after) == 0 &&
                CPU_EQUAL(&before, &after),
            "Search changed caller affinity");
  };
  auto first = std::async(std::launch::async, submit, narrow, std::cref(a));
  auto second = std::async(std::launch::async, submit, wide, std::cref(b));
  first.get();
  second.get();

  bool failed = false;
  try {
    index.search_into(data.data(), nq, narrow, nullptr);
  } catch (const std::invalid_argument &) {
    failed = true;
  }
  require(failed, "Missing result buffer accepted");
  require(index.search(data.data(), nq, narrow).labels == a.labels,
          "Failed request changed subsequent search");
}

// A single-level graph tests native import without an external graph builder.
// The entry reaches all rows and each other row points back to the entry.
std::string write_hnsw(const std::vector<float> &data, size_t n, size_t dim,
                       size_t first_label = 0) {
  using cxl_vector::hnsw::detail::HnswlibHeader;
  const size_t m = n / 2;
  const size_t offset = (2 * m + 1) * sizeof(uint32_t);
  const size_t label = offset + dim * sizeof(float);
  const HnswlibHeader header{
      0, n,     n, label + sizeof(size_t), label, offset, 0, 0,
      m, 2 * m, m, 1. / std::log(m),       m};
  const auto path = temp_path(".hnsw");
  std::ofstream out(path, std::ios::binary);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.write(reinterpret_cast<const char *>(&header), sizeof(header));
  std::vector<uint32_t> links(2 * m + 1);
  links[0] = n - 1;
  for (uint32_t i = 1; i < n; ++i)
    links[i] = i;
  for (size_t i = 0; i < n; ++i) {
    if (i == 1) {
      links[0] = 1;
      links[1] = 0;
    }
    out.write(reinterpret_cast<const char *>(links.data()), offset);
    out.write(reinterpret_cast<const char *>(data.data() + i * dim),
              dim * sizeof(float));
    const size_t external = i == 0 ? first_label : i;
    out.write(reinterpret_cast<const char *>(&external), sizeof(external));
  }
  // No upper layers.
  std::vector<uint32_t> upper(n);
  out.write(reinterpret_cast<const char *>(upper.data()), n * sizeof(uint32_t));
  out.close();
  return path;
}

void check_hnsw_labels() {
  constexpr size_t n = 8, dim = 4;
  {
    // All four rows reach reranking. The bounded heap keeps the first
    // three equal hits and emits them in reverse pop order.
    const std::vector<float> tied(4 * dim, 1.f);
    const auto path = write_hnsw(tied, 4, dim);
    auto index = cxl_vector::Converter::from_hnswlib(path, dim);
    std::remove(path.c_str());
    const auto hits = index.search(tied.data(), 1, {3, 4, 1});
    require(hits.labels == std::vector<int64_t>{1, 2, 0},
            "HNSW changed the order or membership of tied hits");
  }

  const auto data = make_dataset(n, dim, 42);
  const auto compact = temp_path(".cxl_hnsw");
  const auto native = write_hnsw(data, n, dim, INT64_MAX);
  {
    auto index = cxl_vector::Converter::from_hnswlib(native, dim);
    auto result = index.search(data.data(), 1, {n + 1, n, 1});
    require(result.labels.front() == INT64_MAX && result.labels.back() == -1,
            "Maximum valid label collided with padding");
    index.save(compact);
    index.save(compact);
  }
  std::remove(native.c_str());

  // The compact file stores labels immediately after the FP32 records.
  const uint64_t invalid = UINT64_MAX;
  {
    std::fstream out(compact, std::ios::binary | std::ios::in | std::ios::out);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.seekp(sizeof(cxl_vector::hnsw::FileHeader) + n * dim * sizeof(float));
    out.write(reinterpret_cast<const char *>(&invalid), sizeof(invalid));
  }
  bool rejected = false;
  try {
    auto index = cxl_vector::Index::load_hnsw(compact, dim);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  std::remove(compact.c_str());
  require(rejected, "Compact loader accepted an out-of-range label");

  for (uint64_t label : {uint64_t{1} << 63, invalid}) {
    const auto bad = write_hnsw(data, n, dim, label);
    rejected = false;
    try {
      auto index = cxl_vector::Converter::from_hnswlib(bad, dim);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    std::remove(bad.c_str());
    require(rejected, "Converter accepted an out-of-range label");
  }
}

void run_hnsw() {
  check_hnsw_labels();
  check_index_memory();
  constexpr std::size_t kN = 2000;
  constexpr std::size_t kDim = 32;
  constexpr std::size_t kQueries = 200;
  const std::vector<float> data = make_dataset(kN, kDim, 42);

  cxl_vector::SearchParams params;
  params.k = 10;
  params.search_width = 64;

  const std::string path = temp_path(".cxl_hnsw");
  {
    // One live Index per process: destroy the built index before reloading.
    const auto native = write_hnsw(data, kN, kDim);
    auto built = cxl_vector::Converter::from_hnswlib(native, kDim);
    std::remove(native.c_str());
    auto index = std::move(built);
    require(index.backend() == cxl_vector::Backend::HNSW, "backend mismatch");
    require(index.dim() == kDim, "dim mismatch");
    require(index.size() == kN, "size mismatch");
    const auto padded = index.search(data.data(), 1, {.k = kN + 1});
    require(padded.labels.back() == -1 &&
                padded.distances.back() ==
                    std::numeric_limits<float>::infinity(),
            "Missing HNSW hits must have label -1 and infinite distance");

    const double recall = self_recall(index, data, kQueries, kDim, params);
    std::printf("[hnsw] self-recall@10 = %.3f\n", recall);
    require(recall > 0.95, "HNSW self-recall too low");

    check_reranking(index, data);
    check_concurrent_search(index, data);
    index.save(path);
    check_failed_save(index, path);
    bool rejected = false;
    try {
      auto second = cxl_vector::Index::load_hnsw(path, kDim);
    } catch (const std::logic_error &) {
      rejected = true;
    }
    require(rejected, "Concurrent index must not replace the active index");
  }
  bool failed = false;
  try {
    auto missing = cxl_vector::Converter::from_hnswlib(path + ".missing", kDim);
  } catch (const std::runtime_error &) {
    failed = true;
  }
  require(failed, "Missing input did not fail");
  // A failed factory must release the single-index guard.
  auto reloaded = cxl_vector::Index::load_hnsw(path, kDim);
  const double recall_reload =
      self_recall(reloaded, data, kQueries, kDim, params);
  std::printf("[hnsw] self-recall@10 (reloaded) = %.3f\n", recall_reload);
  std::remove(path.c_str());
  require(recall_reload > 0.95, "reloaded HNSW self-recall too low");
}

// Write a tiny NSG file: every node points at its 8 nearest by index.
std::string write_nsg_fixture(std::size_t n, unsigned entry) {
  const std::string path = temp_path(".nsg");
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  require(out.good(), "failed to open NSG fixture");
  const unsigned width = 8;
  out.write(reinterpret_cast<const char *>(&width), sizeof(width));
  out.write(reinterpret_cast<const char *>(&entry), sizeof(entry));
  for (std::size_t i = 0; i < n; ++i) {
    std::vector<unsigned> neighbors;
    for (long delta = -4; delta <= 4; ++delta) {
      if (delta == 0)
        continue;
      const long j = static_cast<long>(i) + delta;
      if (j >= 0 && j < static_cast<long>(n))
        neighbors.push_back(static_cast<unsigned>(j));
    }
    const unsigned degree = static_cast<unsigned>(neighbors.size());
    out.write(reinterpret_cast<const char *>(&degree), sizeof(degree));
    out.write(reinterpret_cast<const char *>(neighbors.data()),
              static_cast<std::streamsize>(degree * sizeof(unsigned)));
  }
  return path;
}

void check_nsg_distances() {
  constexpr std::size_t n = 4, dim = 1536;
  const auto path = write_nsg_fixture(n, 2);
  int64_t labels[n]{};
  float distances[n]{};
  std::vector<float> data(n * dim, 10000.f);
  for (std::size_t i = 0; i < n; ++i)
    data[i * dim] += i;
  {
    auto index = cxl_vector::Converter::from_nsg(path, data.data(), n, dim);
    index.search_into(data.data(), 1, {n, n, 2}, labels, distances);
    for (std::size_t i = 0; i < n; ++i)
      require(labels[i] == static_cast<int64_t>(i) && distances[i] == i * i,
              "NSG L2 lost a small difference between large vectors");
  }
  // The strongest inner product is farthest from row zero in L2.
  std::fill(data.begin(), data.end(), 0.f);
  for (std::size_t i = 0; i < n; ++i)
    data[i * dim] = i + 1;
  auto index = cxl_vector::Converter::from_nsg(path, data.data(), n, dim,
                                               cxl_vector::Metric::IP);
  std::remove(path.c_str());
  index.search_into(data.data(), 1, {1, n, 2}, labels, distances);
  require(labels[0] == 3 && distances[0] == -3.f,
          "NSG used L2 during high-dimensional IP traversal");
}

void run_nsg() {
  constexpr std::size_t kN = 512;
  constexpr std::size_t kDim = 16;
  constexpr std::size_t kQueries = 64;
  // Line dataset: vector i = (i, i, ..., i); the chain graph is navigable.
  std::vector<float> data(kN * kDim);
  for (std::size_t i = 0; i < kN; ++i)
    for (std::size_t d = 0; d < kDim; ++d)
      data[i * kDim + d] = static_cast<float>(i);

  cxl_vector::SearchParams params;
  params.k = 4;
  params.search_width = 64;

  const std::string layout_path = temp_path(".cxl_nsg");
  {
    // Destroy this index before reloading its layout.
    const std::string nsg_path = write_nsg_fixture(kN, kN / 2);
    auto index =
        cxl_vector::Converter::from_nsg(nsg_path, data.data(), kN, kDim);
    std::remove(nsg_path.c_str());
    require(index.backend() == cxl_vector::Backend::NSG, "backend mismatch");
    require(index.dim() == kDim, "dim mismatch");

    const double recall = self_recall(index, data, kQueries, kDim, params);
    std::printf("[nsg] self-recall@4 = %.3f\n", recall);
    require(recall > 0.95, "NSG self-recall too low");

    check_reranking(index, data);
    check_concurrent_search(index, data);
    index.save(layout_path);
    check_failed_save(index, layout_path);
  }

  auto reloaded = cxl_vector::Index::load_nsg(layout_path);
  require(reloaded.dim() == kDim, "reloaded dim mismatch");
  const double recall_reload =
      self_recall(reloaded, data, kQueries, kDim, params);
  std::printf("[nsg] self-recall@4 (reloaded) = %.3f\n", recall_reload);
  std::remove(layout_path.c_str());
  require(recall_reload > 0.95, "reloaded NSG self-recall too low");
}

template <class T> void check_nsg_roundtrip(cxl_vector::Metric metric) {
  constexpr size_t n = 177, dim = 37;
  std::vector<T> data(n * dim);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < dim; ++j)
      data[i * dim + j] = static_cast<T>(i + (j % 5));
  const auto graph = write_nsg_fixture(n, n / 2);
  const auto path = temp_path(".cxl_nsg");
  {
    auto index =
        cxl_vector::Converter::from_nsg(graph, data.data(), n, dim, metric);
    index.save(path);
  }
  auto index = cxl_vector::Index::load_nsg(path, metric);
  std::remove(graph.c_str());
  std::remove(path.c_str());
  require(index.is_uint8() == std::is_same_v<T, uint8_t>, "Lost vector dtype");
  for (size_t k : {10, 50, 100, 10}) {
    const cxl_vector::SearchParams params{k, n, 2};
    constexpr size_t nq = 5;
    std::vector<int64_t> labels(nq * k);
    std::vector<float> distances(nq * k);
    index.search_into(data.data(), nq, params, labels.data(), distances.data());
    for (size_t i = 0; i < nq; ++i) {
      float previous = -std::numeric_limits<float>::infinity();
      for (size_t j = 0; j < k; ++j) {
        const auto id = labels[i * k + j];
        require(id >= 0 && static_cast<size_t>(id) < n, "Invalid result ID");
        float expected = metric == cxl_vector::Metric::IP ? 1.f : 0.f;
        for (size_t d = 0; d < dim; ++d) {
          const float x = data[i * dim + d], y = data[id * dim + d];
          expected +=
              metric == cxl_vector::Metric::IP ? -x * y : (x - y) * (x - y);
        }
        require(expected == distances[i * k + j] && expected >= previous,
                "Incorrect exact ordering");
        previous = expected;
      }
      if (metric == cxl_vector::Metric::L2)
        require(labels[i * k] == static_cast<int64_t>(i),
                "Wrong byte nearest neighbor");
    }
  }
  bool rejected = false;
  try {
    std::conditional_t<std::is_same_v<T, float>, uint8_t, float> wrong[dim]{};
    index.search(wrong, 1);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "Accepted incorrect query dtype");
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <hnsw|nsg|u8|ip>\n", argv[0]);
    return 2;
  }
  const std::string mode = argv[1];
  try {
    if (mode == "hnsw") {
      run_hnsw();
    } else if (mode == "u8") {
      check_nsg_roundtrip<uint8_t>(cxl_vector::Metric::L2);
    } else if (mode == "ip") {
      check_nsg_roundtrip<float>(cxl_vector::Metric::IP);
    } else if (mode == "nsg") {
      check_nsg_distances();
      run_nsg();
    } else {
      std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
      return 2;
    }
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[FAIL] %s\n", e.what());
    return 1;
  }
  std::printf("[PASS] facade %s\n", mode.c_str());
  return 0;
}
