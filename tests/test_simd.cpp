// Compare each kernel that can run on this CPU with an independent reference.
#include "distance/sq4/distance.h"
#include "distance/sq8/distance.h"
#include "distance/exact/float32.h"
#include "distance/exact/uint8.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace cxl_vector;
using namespace cxl_vector::simd;

constexpr bool check_priority() {
  Features cpu{};
  if (select_byte(cpu) != ByteKernel::Scalar ||
      select_float(cpu) != FloatKernel::Scalar)
    return false;
  cpu.sse2 = cpu.avx2 = true;
  if (select_byte(cpu) != ByteKernel::AVX2 ||
      select_float(cpu) != FloatKernel::SSE2)
    return false;
  cpu.fma = true;
  if (select_float(cpu) != FloatKernel::AVX2FMA)
    return false;
  cpu.avx512f = cpu.avx512bw = true;
  if (select_byte(cpu) != ByteKernel::AVX512BW ||
      select_float(cpu) != FloatKernel::AVX512)
    return false;
  cpu.avx_vnni = true;
  if (select_byte(cpu) != ByteKernel::AVXVNNI)
    return false;
  cpu.avx512_vnni = true;
  return select_byte(cpu) == ByteKernel::AVX512VNNI;
}
static_assert(check_priority());

void check_floats(FloatKernel kernel, size_t dim) {
  std::vector<float> q(dim), data(4 * dim);
  const float *rows[4];
  // Binary fractions keep references exact across different reduction orders.
  for (size_t i = 0; i < dim; ++i)
    q[i] = (int(i % 7) - 3) * 0.25f;
  for (size_t i = 0; i < data.size(); ++i)
    data[i] = (int(i % 13) - 6) * 0.125f;
  for (size_t r = 0; r < 4; ++r)
    rows[r] = data.data() + r * dim;
  float l2[4], ip[4];
  float_rows<true, 4>(kernel, q.data(), rows, dim, l2);
  float_rows<false, 4>(kernel, q.data(), rows, dim, ip);
  for (size_t r = 0; r < 4; ++r) {
    float expected_l2 = 0, expected_ip = 0;
    for (size_t i = 0; i < dim; ++i) {
      const auto d = q[i] - rows[r][i];
      expected_l2 += d * d;
      expected_ip += q[i] * rows[r][i];
    }
    if (l2[r] != expected_l2 || ip[r] != expected_ip)
      throw std::runtime_error("Incorrect FP32 batch reduction");
  }
}

void check_dots(ByteKernel kernel, size_t dim) {
  std::vector<int8_t> q(dim), odd(dim);
  std::vector<uint8_t> data(4 * dim);
  const uint8_t *rows[4];
  for (size_t i = 0; i < dim; ++i) {
    q[i] = i % 4 < 2 ? -128 : 127;
    odd[i] = int(i % 255) - 127;
  }
  for (size_t i = 0; i < data.size(); ++i)
    data[i] = i < dim ? 255 : uint8_t(31 * i);
  for (size_t r = 0; r < 4; ++r)
    rows[r] = data.data() + r * dim;

  int32_t dots[4], packed_dot;
  if (kernel == ByteKernel::AVX512VNNI) {
    dot_vnni<4>(rows, q.data(), dim, dots);
  } else {
    dot_fallback<4>(kernel, rows, q.data(), dim, dots);
    dot_fallback<1, true>(kernel, rows + 1, q.data(), dim, &packed_dot,
                          odd.data());
  }
  for (size_t r = 0; r < 4; ++r) {
    int32_t expected = 0;
    for (size_t i = 0; i < dim; ++i)
      expected += rows[r][i] * q[i];
    int32_t single;
    if (kernel == ByteKernel::AVX512VNNI)
      dot_vnni<1>(rows + r, q.data(), dim, &single);
    else
      dot_fallback<1>(kernel, rows + r, q.data(), dim, &single);
    if (dots[r] != expected || single != expected)
      throw std::runtime_error("Incorrect unsigned by signed byte dot product");
  }
  if (kernel != ByteKernel::AVX512VNNI) {
    int32_t expected = 0;
    for (size_t i = 0; i < dim; ++i)
      expected += (rows[1][i] & 15) * q[i] + (rows[1][i] >> 4) * odd[i];
    if (packed_dot != expected)
      throw std::runtime_error("Incorrect packed SQ4 dot product");
  }
}

template <bool Centered> void check_l2(ByteKernel kernel, size_t dim) {
  std::vector<uint8_t> q(dim), x(dim);
  int32_t expected = 0;
  for (size_t i = 0; i < dim; ++i) {
    const uint8_t value = dim == 32768 ? 0 : uint8_t(i * 13);
    q[i] = Centered ? (value ^ 128) : value;
    x[i] = dim == 32768 ? 255 : uint8_t(255 - i * 17);
    const int diff = value - x[i];
    expected += diff * diff;
  }
  int32_t result;
  switch (kernel) {
  case ByteKernel::AVX512VNNI:
    result = l2_avx512_vnni<Centered>(q.data(), x.data(), dim);
    break;
  case ByteKernel::AVXVNNI:
    result = l2_avx_vnni<Centered>(q.data(), x.data(), dim);
    break;
  case ByteKernel::AVX512BW:
    result = exact::sum_l2_u8_avx512bw<Centered>(q.data(), x.data(), dim);
    break;
  case ByteKernel::AVX2:
    result = l2_avx2<Centered>(q.data(), x.data(), dim);
    break;
  default:
    result = l2_tail<Centered>(q.data(), x.data(), 0, dim);
  }
  if (result != expected)
    throw std::runtime_error("Incorrect byte L2 reduction");
}

} // namespace

int main(int argc, char **argv) {
  std::cout << "fp32=" << float_name() << " bytes=" << byte_name() << '\n';
  if (argc == 3 && (std::string_view(argv[1]) != float_name() ||
                    std::string_view(argv[2]) != byte_name()))
    return 1;

  const auto cpu = detect_features();
  if (float_kernel() != select_float(cpu) || byte_kernel() != select_byte(cpu))
    return 1;

  constexpr int dims[] = {1,  3,  4,  7,  8,   15,  16,  17,  31,  32,   33,
                          63, 64, 65, 96, 100, 128, 201, 768, 960, 1023, 1024};
  auto test_float = [&](FloatKernel tier) {
    for (size_t dim : dims)
      check_floats(tier, dim);
  };
  auto test_byte = [&](ByteKernel tier) {
    for (size_t dim : dims) {
      check_dots(tier, dim);
      check_l2<true>(tier, dim);
      check_l2<false>(tier, dim);
    }
    check_l2<true>(tier, 32768);
    check_l2<false>(tier, 32768);
  };

  test_float(FloatKernel::Scalar);
  if (cpu.sse2)
    test_float(FloatKernel::SSE2);
  if (cpu.avx2 && cpu.fma)
    test_float(FloatKernel::AVX2FMA);
  if (cpu.avx512f)
    test_float(FloatKernel::AVX512);

  test_byte(ByteKernel::Scalar);
  if (cpu.avx2)
    test_byte(ByteKernel::AVX2);
  if (cpu.avx2 && cpu.avx512f && cpu.avx512bw)
    test_byte(ByteKernel::AVX512BW);
  if (cpu.avx2 && cpu.avx_vnni)
    test_byte(ByteKernel::AVXVNNI);
  if (select_byte(cpu) == ByteKernel::AVX512VNNI)
    test_byte(ByteKernel::AVX512VNNI);
}
