#pragma once

#include "memory/binding.h"
#include "cxl_vector_types.h"
#include "distance/simd/dispatch.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace bench {
struct Options {
  std::string backend, index, queries, truth, dtype, metric;
  size_t k, width, threads, iterations;
  size_t budget() const { return cxl_vector::rerank_budget(k); }
  size_t effective_width() const {
    return cxl_vector::SearchParams{k, width}.effective_width();
  }
};

inline size_t positive(const char *value) {
  size_t n = 0;
  auto end = value + std::char_traits<char>::length(value);
  const auto parsed = std::from_chars(value, end, n);
  if (parsed.ec != std::errc{} || parsed.ptr != end || !n || n > INT32_MAX)
    throw std::invalid_argument("Expected positive 32-bit integer");
  return n;
}

inline Options parse(int argc, char **argv) {
  if (argc != 11)
    throw std::invalid_argument("usage: benchmark hnsw|nsg INDEX QUERIES GT "
                                "f32|u8 l2|ip K WIDTH THREADS ITERS");
  Options opts{argv[1],           argv[2],           argv[3],
               argv[4],           argv[5],           argv[6],
               positive(argv[7]), positive(argv[8]), positive(argv[9]),
               positive(argv[10])};
  if ((opts.backend != "hnsw" && opts.backend != "nsg") ||
      (opts.dtype != "u8" && opts.dtype != "f32") ||
      (opts.metric != "l2" && opts.metric != "ip") ||
      (opts.dtype == "u8" && opts.metric != "l2"))
    throw std::invalid_argument("Unsupported backend, dtype or metric");
  return opts;
}

template <typename T> struct Matrix {
  uint32_t rows{}, cols{};
  std::vector<T> values;

  // xbin stores two little-endian uint32 values followed by row-major data.
  // DiskANN ground truth optionally appends a float distance matrix.
  explicit Matrix(const std::string &path, bool truth = false) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
      throw std::runtime_error("Cannot open " + path);
    const auto bytes = static_cast<uint64_t>(file.tellg());
    file.seekg(0);
    file.read(reinterpret_cast<char *>(&rows), 4);
    file.read(reinterpret_cast<char *>(&cols), 4);
    const auto count = size_t(rows) * cols;
    if (!file || !rows || !cols || count > (bytes - 8) / sizeof(T) ||
        (bytes - 8 != count * sizeof(T) &&
         !(truth && (bytes - 8) % 8 == 0 && (bytes - 8) / 8 == count)))
      throw std::runtime_error("Invalid xbin size or dtype in " + path);
    values.resize(count);
    if (!file.read(reinterpret_cast<char *>(values.data()), count * sizeof(T)))
      throw std::runtime_error("Truncated xbin payload");
  }
};

template <typename Label, typename Truth>
double recall(const Label *labels, const Truth *gt, size_t stride, size_t rows,
              size_t k) {
  size_t hits = 0;
  for (size_t i = 0; i < rows; ++i) {
    std::unordered_set<int64_t> remaining(gt + i * stride, gt + i * stride + k);
    for (size_t j = 0; j < k; ++j)
      hits += remaining.erase(static_cast<int64_t>(labels[i * k + j]));
  }
  return double(hits) / (rows * k);
}

template <class Search, class Label, class Truth>
void measure(const Options &opts, size_t rows, const Truth *gt, size_t stride,
             const Label *labels, Search search) {
  using Clock = std::chrono::steady_clock;
  std::cout << "[simd] fp32=" << cxl_vector::simd::float_name()
            << " bytes=" << cxl_vector::simd::byte_name() << '\n';
  search(); // warm up the scheduler, thread-local scratch and input pages
  if (const char *dir = std::getenv("CXL_BENCH_READY_DIR")) {
    // Let the launcher inspect page placement outside the timed region.
    const std::string path(dir);
    if (!std::ofstream(path + "/ready"))
      throw std::runtime_error("Cannot signal ready");
    const auto deadline = Clock::now() + std::chrono::seconds(10);
    while (!std::ifstream(path + "/go")) {
      if (Clock::now() >= deadline)
        throw std::runtime_error("Snapshot timeout");
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  }
  std::vector<double> samples(opts.iterations);
  for (auto &seconds : samples) {
    const auto start = Clock::now();
    search();
    seconds = std::chrono::duration<double>(Clock::now() - start).count();
  }
  const double total = std::accumulate(samples.begin(), samples.end(), 0.0);
  const double qps = double(rows) * opts.iterations / total;
  const auto quality = recall(labels, gt, stride, rows, opts.k);
  uint64_t checksum = 0;
  for (size_t i = 0; i < rows * opts.k; ++i)
    checksum = checksum * 1099511628211ULL + static_cast<uint64_t>(labels[i]);
  std::cout << std::setprecision(12);
  for (size_t i = 0; i < samples.size(); ++i)
    std::cout << "[iteration] i=" << i << " seconds=" << samples[i] << '\n';
  std::cout << "[RESULT] backend=" << opts.backend << " dtype=" << opts.dtype
            << " metric=" << opts.metric << " queries=" << rows
            << " k=" << opts.k << " requested_width=" << opts.width
            << " width=" << opts.effective_width()
            << " rerank=" << opts.budget()
            << " patience=off threads=" << opts.threads
            << " iters=" << opts.iterations << " qps=" << qps
            << " amortized_us_per_query=" << 1e6 / qps << " recall@" << opts.k
            << "=" << quality << " label_hash=" << checksum << std::endl;
}

// Measure service time separately so clock reads never enter production QPS.
inline void service_times(std::vector<uint64_t> &samples) {
  std::sort(samples.begin(), samples.end());
  auto quantile = [&](double q) {
    return samples[std::ceil(samples.size() * q) - 1];
  };
  std::cout << "[service] samples=" << samples.size() << " mean_us="
            << std::accumulate(samples.begin(), samples.end(), 0.) /
                   samples.size()
            << " p99_us=" << quantile(.99) << " p999_us=" << quantile(.999)
            << '\n';
}

template <typename T, class Run> void run(const Options &opts, Run execute) {
  Matrix<T> queries(opts.queries);
  Matrix<uint32_t> truth(opts.truth, true);
  if (truth.rows != queries.rows || truth.cols < opts.k)
    throw std::runtime_error("Ground truth must match query count and contain "
                             "at least K IDs per query");
  execute(opts, queries, truth);
}
} // namespace bench
