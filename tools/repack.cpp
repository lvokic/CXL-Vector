// Repack native hnswlib vectors while preserving labels, links and capacity.
#include "convert/common.h"
#include "convert/hnswlib_reader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace {
void repack(size_t dim, const char *source, const char *destination) {
  if (std::filesystem::exists(destination))
    throw std::invalid_argument("Output already exists");
  const cxl_vector::hnsw::detail::HnswlibReader graph(source, dim * sizeof(float));
  const auto &input = graph.file();
  const auto &in = graph.header();
  auto out = in;
  out.label_offset = in.data_offset + dim;
  out.stride = out.label_offset + sizeof(size_t);

  cxl_vector::tools::TemporaryFile temp(destination);
  std::ofstream stream;
  stream.exceptions(std::ios::failbit | std::ios::badbit);
  stream.open(temp.path(), std::ios::binary);
  stream.write(reinterpret_cast<const char *>(&out), sizeof(out));

  // Bound the output buffer independently of the number of graph nodes.
  const size_t batch =
      std::min(in.count, std::max<size_t>(1, (16U << 20) / out.stride));
  std::vector<char> buffer(batch * out.stride);
  for (size_t first = 0; first < in.count; first += batch) {
    const size_t count = std::min(batch, in.count - first);
    bool invalid = false;
#pragma omp parallel for reduction(|| : invalid) if (count >= 1024)
    for (size_t i = 0; i < count; ++i) {
      const char *src = input.data() + sizeof(in) + (first + i) * in.stride;
      char *dst = buffer.data() + i * out.stride;
      std::memcpy(dst, src, in.data_offset);
      std::memcpy(dst + out.label_offset, src + in.label_offset,
                  sizeof(size_t));
      for (size_t j = 0; j < dim; ++j) {
        float value;
        std::memcpy(&value, src + in.data_offset + j * sizeof(float),
                    sizeof(value));
        if (!(value >= 0 && value <= 255 && std::trunc(value) == value)) {
          invalid = true;
          break;
        }
        dst[out.data_offset + j] = static_cast<uint8_t>(value);
      }
    }
    if (invalid)
      throw std::invalid_argument("Expected integer coordinates in [0, 255]");
    stream.write(buffer.data(), count * out.stride);
  }

  // The variable-length upper links are independent of the vector encoding.
  const size_t upper = sizeof(in) + in.count * in.stride;
  stream.write(input.data() + upper, input.bytes() - upper);
  stream.close();
  if (::fdatasync(temp.fd()) != 0)
    throw std::system_error(errno, std::generic_category(), destination);
  temp.publish(destination);
}
} // namespace

int main(int argc, char **argv) {
  constexpr auto usage =
      "Usage: hnsw_native_float_to_uint8_repacker DIM INPUT.hnsw OUTPUT.hnsw\n";
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << usage;
    return 0;
  }
  if (argc != 4) {
    std::cerr << usage;
    return 2;
  }
  try {
    repack(cxl_vector::tools::dimension(argv[1]), argv[2], argv[3]);
  } catch (const std::exception &error) {
    std::cerr << "Repack failed: " << error.what() << '\n';
    return 1;
  }
}
