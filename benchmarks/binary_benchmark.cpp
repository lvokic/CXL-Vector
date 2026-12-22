// CXL-HNSW benchmark for raw TEXMEX-style ANN vector files.
//
// build: cxl_vector_binary_benchmark build base.fvecs index.cxl_hnsw [options]
// run:   cxl_vector_binary_benchmark run query.fvecs gt.ivecs index.cxl_hnsw
// [options]
#include "cxl_vector.h"
#include "runner.h"
#ifdef CXL_VECTOR_BUILD_UPDATES
#include "build.h"
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

enum class VectorEncoding { Float32, Uint8 };

struct Matrix {
  std::size_t rows{0};
  std::size_t dim{0};
  std::vector<float> values;
};

struct GroundTruth {
  std::size_t rows{0};
  std::size_t width{0};
  std::vector<std::int64_t> labels;
};

std::string lowercase(std::string value) {
  for (char &ch : value)
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return value;
}

std::string extension(const std::string &path) {
  return lowercase(std::filesystem::path(path).extension().string());
}

VectorEncoding vector_encoding(const std::string &path) {
  const std::string suffix = extension(path);
  if (suffix == ".fvecs")
    return VectorEncoding::Float32;
  if (suffix == ".bvecs")
    return VectorEncoding::Uint8;
  throw std::runtime_error("unsupported vector input '" + path +
                           "'; expected .fvecs or .bvecs");
}

template <typename T>
void read_exact(std::istream &input, T *data, std::size_t count,
                const std::string &path) {
  input.read(reinterpret_cast<char *>(data),
             static_cast<std::streamsize>(sizeof(T) * count));
  if (!input)
    throw std::runtime_error("truncated record in " + path);
}

struct RecordLayout {
  std::size_t rows{0};
  std::size_t dim{0};
  std::size_t record_bytes{0};
};

RecordLayout record_layout(const std::string &path, std::size_t payload_bytes) {
  const std::uintmax_t byte_count = std::filesystem::file_size(path);
  if (byte_count < sizeof(std::int32_t))
    throw std::runtime_error("empty or truncated vector file: " + path);

  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("unable to open " + path);
  std::int32_t dim_i = 0;
  read_exact(input, &dim_i, 1, path);
  if (dim_i <= 0)
    throw std::runtime_error("invalid vector dimension in " + path);

  const std::size_t dim = static_cast<std::size_t>(dim_i);
  const std::size_t record_bytes = sizeof(std::int32_t) + dim * payload_bytes;
  if (byte_count % record_bytes != 0)
    throw std::runtime_error(
        "file size is not divisible by its record layout: " + path);
  return RecordLayout{static_cast<std::size_t>(byte_count / record_bytes), dim,
                      record_bytes};
}

Matrix read_vectors(const std::string &path) {
  const VectorEncoding encoding = vector_encoding(path);
  const std::size_t payload_bytes = encoding == VectorEncoding::Float32
                                        ? sizeof(float)
                                        : sizeof(std::uint8_t);
  const RecordLayout layout = record_layout(path, payload_bytes);

  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("unable to open " + path);

  Matrix matrix;
  matrix.rows = layout.rows;
  matrix.dim = layout.dim;
  matrix.values.resize(layout.rows * layout.dim);
  std::vector<std::uint8_t> byte_row;
  if (encoding == VectorEncoding::Uint8)
    byte_row.resize(layout.dim);

  for (std::size_t row = 0; row < layout.rows; ++row) {
    std::int32_t dim_i = 0;
    read_exact(input, &dim_i, 1, path);
    if (static_cast<std::size_t>(dim_i) != layout.dim)
      throw std::runtime_error("inconsistent dimension at record " +
                               std::to_string(row) + " in " + path);
    float *destination = matrix.values.data() + row * layout.dim;
    if (encoding == VectorEncoding::Float32) {
      read_exact(input, destination, layout.dim, path);
    } else {
      read_exact(input, byte_row.data(), layout.dim, path);
      for (std::size_t i = 0; i < layout.dim; ++i)
        destination[i] = static_cast<float>(byte_row[i]);
    }
  }
  return matrix;
}

GroundTruth read_ground_truth(const std::string &path, std::size_t k) {
  if (extension(path) != ".ivecs")
    throw std::runtime_error("unsupported ground-truth input '" + path +
                             "'; expected .ivecs");
  if (k == 0)
    throw std::runtime_error("k must be > 0");

  const RecordLayout layout = record_layout(path, sizeof(std::int32_t));
  if (k > layout.dim)
    throw std::runtime_error("requested top-" + std::to_string(k) +
                             " but ground truth has only " +
                             std::to_string(layout.dim) + " labels per query");

  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("unable to open " + path);

  GroundTruth ground_truth;
  ground_truth.rows = layout.rows;
  ground_truth.width = k;
  ground_truth.labels.resize(layout.rows * k);
  std::vector<std::int32_t> full_row(layout.dim);
  for (std::size_t row = 0; row < layout.rows; ++row) {
    std::int32_t dim_i = 0;
    read_exact(input, &dim_i, 1, path);
    if (static_cast<std::size_t>(dim_i) != layout.dim)
      throw std::runtime_error("inconsistent dimension at record " +
                               std::to_string(row) + " in " + path);
    read_exact(input, full_row.data(), layout.dim, path);
    for (std::size_t i = 0; i < k; ++i) {
      if (full_row[i] < 0)
        throw std::invalid_argument("Negative ground-truth label");
      ground_truth.labels[row * k + i] = full_row[i];
    }
  }
  return ground_truth;
}

cxl_vector::Metric parse_metric(const std::string &value) {
  const std::string metric = lowercase(value);
  if (metric == "l2")
    return cxl_vector::Metric::L2;
  if (metric == "ip" || metric == "inner_product")
    return cxl_vector::Metric::IP;
  throw std::runtime_error("metric must be 'l2' or 'ip'");
}

void print_usage(const char *program) {
  std::cout << "Usage:\n"
#ifdef CXL_VECTOR_BUILD_UPDATES
            << "  " << program
            << " build <base.{fvecs,bvecs}> <index.cxl_hnsw> [--metric l2|ip] "
               "[--M 16]"
               " [--efc 200]\n"
#endif
            << "  " << program
            << " run <query.{fvecs,bvecs}> <groundtruth.ivecs> <index.cxl_hnsw>"
               " [--metric l2|ip] [--ef 64] [--k 10] [--threads 0]"
               " [--iters 3]\n";
}

#ifdef CXL_VECTOR_BUILD_UPDATES
int run_build(int argc, char **argv) {
  if (argc < 4)
    throw std::runtime_error("build requires <base> and <index>");
  const std::string base_path = argv[2];
  const std::string index_path = argv[3];
  cxl_vector::Metric metric = cxl_vector::Metric::L2;
  std::size_t M = 16;
  std::size_t ef_construction = 200;

  for (int i = 4; i < argc; i += 2) {
    if (i + 1 >= argc)
      throw std::runtime_error("missing value for " + std::string(argv[i]));
    const std::string flag = argv[i];
    const std::string value = argv[i + 1];
    if (flag == "--metric")
      metric = parse_metric(value);
    else if (flag == "--M")
      M = bench::positive(value.c_str());
    else if (flag == "--efc")
      ef_construction = bench::positive(value.c_str());
    else
      throw std::runtime_error("unknown build option: " + flag);
  }

  if (std::filesystem::exists(index_path) &&
      std::filesystem::equivalent(base_path, index_path))
    throw std::invalid_argument("Output index would overwrite the input");
  Matrix base = read_vectors(base_path);
  std::cout << "[build] source=" << base_path << " base=" << base.rows << "x"
            << base.dim
            << " metric=" << (metric == cxl_vector::Metric::L2 ? "l2" : "ip")
            << " M=" << M << " ef_construction=" << ef_construction << "\n";
  const auto start = std::chrono::steady_clock::now();
  auto index = cxl_vector::Builder::build_hnsw(
      base.values.data(), base.rows, base.dim, metric, M, ef_construction);
  const double elapsed_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  index.save(index_path);
  std::cout << "[build] built " << index.size() << " vectors in " << std::fixed
            << std::setprecision(1) << elapsed_s << "s -> " << index_path
            << "\n";
  return 0;
}

#endif

int run_search(int argc, char **argv) {
  if (argc < 5)
    throw std::runtime_error(
        "run requires <query>, <groundtruth>, and <index>");
  const std::string query_path = argv[2];
  const std::string ground_truth_path = argv[3];
  const std::string index_path = argv[4];
  cxl_vector::Metric metric = cxl_vector::Metric::L2;
  std::size_t ef = 64;
  std::size_t k = 10;
  std::size_t iterations = 3;
  int threads = 0;

  for (int i = 5; i < argc; i += 2) {
    if (i + 1 >= argc)
      throw std::runtime_error("missing value for " + std::string(argv[i]));
    const std::string flag = argv[i];
    const std::string value = argv[i + 1];
    if (flag == "--metric")
      metric = parse_metric(value);
    else if (flag == "--ef")
      ef = bench::positive(value.c_str());
    else if (flag == "--k")
      k = bench::positive(value.c_str());
    else if (flag == "--threads")
      threads =
          value == "0" ? 0 : static_cast<int>(bench::positive(value.c_str()));
    else if (flag == "--iters")
      iterations = bench::positive(value.c_str());
    else
      throw std::runtime_error("unknown run option: " + flag);
  }

  Matrix queries = read_vectors(query_path);
  GroundTruth ground_truth = read_ground_truth(ground_truth_path, k);
  if (queries.rows != ground_truth.rows)
    throw std::runtime_error("query count does not match ground-truth rows");

  auto index = cxl_vector::Index::load_hnsw(index_path, queries.dim, metric);
  cxl_vector::SearchParams params;
  params.k = k;
  params.search_width = ef;
  params.threads = threads;
  if (k > index.size())
    throw std::invalid_argument("K exceeds index size");
  const bench::Options options{"hnsw",
                               index_path,
                               query_path,
                               ground_truth_path,
                               "f32",
                               metric == cxl_vector::Metric::IP ? "ip" : "l2",
                               k,
                               ef,
                               threads ? static_cast<size_t>(threads)
                                       : cxl_vector::detail::default_threads(),
                               iterations};
  std::vector<int64_t> labels(queries.rows * k);
  bench::measure(options, queries.rows, ground_truth.labels.data(), k,
                 labels.data(), [&] {
                   index.search_into(queries.values.data(), queries.rows,
                                     params, labels.data());
                 });
  std::vector<uint64_t> service(queries.rows);
  index.search_into(queries.values.data(), queries.rows, params, labels.data(),
                    nullptr, service.data());
  bench::service_times(service);
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2 || std::string_view(argv[1]) == "--help" ||
        std::string_view(argv[1]) == "-h") {
      print_usage(argv[0]);
      return argc < 2 ? 1 : 0;
    }
    const std::string command = argv[1];
    if (command == "build") {
#ifdef CXL_VECTOR_BUILD_UPDATES
      return run_build(argc, argv);
#else
      throw std::invalid_argument(
          "Rebuild with -DCXL_VECTOR_BUILD_UPDATES=ON to enable construction");
#endif
    }
    if (command == "run")
      return run_search(argc, argv);
    throw std::runtime_error("unknown command: " + command);
  } catch (const std::exception &error) {
    std::cerr << "[ERROR] " << error.what() << "\n";
    print_usage(argv[0]);
    return 2;
  }
}
