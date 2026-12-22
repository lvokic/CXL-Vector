#include "search/candidate_filter.h"
#include "distance/dispatch.h"
#include "distance/sq8/distance.h"
#include "distance/sq8/encode.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

namespace {

bool expect_true(bool value, const char *message) {
  if (value)
    return true;
  std::cerr << "[FAIL] " << message << std::endl;
  return false;
}

bool expect_close(float actual, float expected, const char *message,
                  float tolerance = 1e-3f) {
  const float diff = std::fabs(actual - expected);
  if (diff <= tolerance)
    return true;
  std::cerr << "[FAIL] " << message << ": expected " << expected << ", got "
            << actual << ", diff " << diff << std::endl;
  return false;
}

int32_t scalar_dot_u8s8(const uint8_t *u8, const int8_t *s8, size_t dim) {
  int32_t sum = 0;
  for (size_t i = 0; i < dim; ++i) {
    sum += static_cast<int32_t>(u8[i]) * static_cast<int32_t>(s8[i]);
  }
  return sum;
}

float scalar_l2_u8(const uint8_t *query, const uint8_t *code, size_t dim) {
  uint64_t sum = 0;
  for (size_t i = 0; i < dim; ++i) {
    const int diff = static_cast<int>(query[i]) - static_cast<int>(code[i]);
    sum += static_cast<uint64_t>(diff * diff);
  }
  return static_cast<float>(sum);
}

std::vector<float> make_query(size_t dim) {
  std::vector<float> query(dim);
  for (size_t i = 0; i < dim; ++i) {
    query[i] = static_cast<float>((static_cast<int>(i % 17) - 8) * 0.125f);
  }
  return query;
}

bool test_query_reuse() {
  cxl_vector::QuantizedQuery ctx;
  const uint8_t bytes[] = {0, 128, 255};
  ctx.prepare(bytes, 3);
  const auto *address = ctx.codes.data();
  if (reinterpret_cast<uintptr_t>(address) % 64 != 0 || address[0] != -128 ||
      address[1] != 0 || address[2] != 127)
    return false;
  const float q[] = {-127.f, 0.f, 127.f};
  ctx.prepare(q, 3);
  if (ctx.codes.data() != address || ctx.scale != 1.f || ctx.sum != 0.f ||
      ctx.norm2 != 32258.f || address[0] != -127 || address[1] != 0 ||
      address[2] != 127)
    return false;
  ctx.prepare(q + 1, 1);
  return ctx.codes.data() == address && ctx.codes.size() == 1 &&
         address[0] == 0 && ctx.norm2 == 0.f && ctx.sum == 0.f;
}

bool test_uint8_l2(size_t dim) {
  using namespace cxl_vector;
  constexpr uint32_t ids[] = {2, 1, 4, 0, 3};
  const size_t stride = sq8::code_stride(dim);
  std::vector<uint8_t> codes(5 * stride), q(dim, 255);
  float meta[5][4];
  for (size_t row = 0; row < 5; ++row) {
    auto *x = codes.data() + row * stride;
    for (size_t i = 0; i < dim; ++i)
      x[i] = row < 2 ? 255 : static_cast<uint8_t>(row * 17 + i * 37);
    if (row == 1)
      --x[dim - 1];
    sq8::uint8_metadata(x, dim, meta[row]);
  }
  const sq8::BatchScorer score(reinterpret_cast<const char *>(meta),
                               sizeof(meta[0]),
                               reinterpret_cast<const char *>(codes.data()),
                               stride, dim, Metric::L2, true);
  QuantizedQuery ctx;
  for (int iteration = 0; iteration < 2; ++iteration) {
    score.prepare(ctx, q.data());
    float out[5];
    score(ctx, ids, 5, out);
    for (size_t i = 0; i < 5; ++i) {
      const float expected =
          scalar_l2_u8(q.data(), codes.data() + ids[i] * stride, dim);
      float single;
      score(ctx, ids + i, 1, &single);
      if (!expect_true(out[i] == expected && single == expected,
                       "UInt8 L2 differs from the scalar reference"))
        return false;
    }
    for (size_t i = 0; i < dim; ++i)
      q[i] = static_cast<uint8_t>(19 * i + 7);
  }
  return true;
}

bool test_l2_exact_dispatch(size_t dim) {
  std::vector<float> query = make_query(dim);
  std::vector<float> data(dim);
  for (size_t i = 0; i < dim; ++i) {
    data[i] =
        static_cast<float>((static_cast<int>((i * 11) % 37) - 18) * 0.0275f);
  }

  const float actual = cxl_vector::exact_distance_dispatch<float>(
      cxl_vector::Metric::L2, cxl_vector::DataType::Float32, query.data(),
      data.data(), dim, nullptr, nullptr);
  float expected = 0;
  for (size_t i=0;i<dim;++i) {
    const float delta = query[i]-data[i];
    expected += delta*delta;
  }
  return expect_close(actual, expected, "exact L2 dispatch mismatch");
}

bool test_exact_batch(size_t dim) {
  using namespace cxl_vector;
  constexpr size_t count = 7;
  auto q = make_query(dim);
  std::vector<float> data(count * dim);
  const float *rows[count];
  float l2[count], ip[count];
  for (size_t i = 0; i < data.size(); ++i)
    data[i] = (static_cast<int>(i % 31) - 15) * .03125f;
  for (size_t r = 0; r < count; ++r)
    rows[r] = data.data() + r * dim;
  exact_float_batch(Metric::L2, q.data(), rows, count, dim, l2);
  exact_float_batch(Metric::IP, q.data(), rows, count, dim, ip);
  for (size_t r = 0; r < count; ++r) {
    const auto *x = rows[r];
    float squared = 0, dot = 0;
    for (size_t i = 0; i < dim; ++i) {
      const float diff = q[i] - x[i];
      squared += diff * diff;
      dot += q[i] * x[i];
    }
    if (l2[r] != squared || ip[r] != 1.f - dot ||
        exact::l2(q.data(), x, dim) != squared ||
        exact::inner_product(q.data(), x, dim) != dot)
      return false;
  }

  // Norm subtraction loses the one-unit difference for these inputs.
  std::fill(q.begin(), q.end(), 10000.f);
  std::fill(data.begin(), data.end(), 10000.f);
  for (size_t r = 0; r < count; ++r)
    data[(r + 1) * dim - 1] += 1.f;
  exact_float_batch(Metric::L2, q.data(), rows, count, dim, l2);
  return std::all_of(l2, l2 + count, [](float x) { return x == 1.f; });
}

// Reuse one bound scorer across queries, non-contiguous IDs and chunk tails.
bool test_sq8_batch(size_t dim) {
  using namespace cxl_vector;
  constexpr uint32_t ids[] = {3, 0, 1, 4, 2, 0, 3};
  const size_t stride = dim + 7;
  std::vector<uint8_t> codes(5 * stride);
  for (size_t i = 0; i < codes.size(); ++i)
    codes[i] = static_cast<uint8_t>(17 * i + 3);
  float meta[5][6]{};
  for (unsigned i = 0; i < 5; ++i) {
    meta[i][0] = i * .25f;
    meta[i][1] = .03125f;
    meta[i][2] = i + 1;
  }
  QuantizedQuery ctx;
  auto q = make_query(dim);
  for (auto metric : {Metric::L2, Metric::IP}) {
    const sq8::BatchScorer score(reinterpret_cast<const char *>(meta),
                                 sizeof(meta[0]),
                                 reinterpret_cast<const char *>(codes.data()),
                                 stride, dim, metric, false);
    for (unsigned iteration = 0; iteration < 2; ++iteration) {
      q[0] += .25f;
      score.prepare(ctx, q.data());
      for (uint32_t count = 0; count <= 7; ++count) {
        float out[8]{};
        out[count] = -1.f;
        score(ctx, ids, count, out);
        if (out[count] != -1.f)
          return false;
        for (unsigned i = 0; i < count; ++i) {
          const auto id = ids[i];
          const auto dot = scalar_dot_u8s8(codes.data() + id * stride,
                                           ctx.codes.data(), dim);
          const float ip =
              meta[id][0] * ctx.sum + meta[id][1] * ctx.scale * dot;
          const float expected = metric == Metric::L2
                                     ? ctx.norm2 + meta[id][2] - 2.f * ip
                                     : 1.f - ip;
          if (!expect_close(out[i], expected,
                            "SQ8 batch stride or tail mismatch"))
            return false;
        }
      }
    }
  }
  return true;
}

bool test_sq8_encoding() {
  using namespace cxl_vector;
  float meta[4];
  uint8_t code[64];
  const float constant[] = {-3, -3, -3};
  std::memset(code, 0xff, sizeof(code));
  sq8::encode(constant, 3, meta, code, sizeof(code));
  if (meta[0] != -3 || meta[1] != 1e-5f / 255.f || meta[2] != 27 ||
      meta[3] != 0 ||
      std::any_of(code, code + 64, [](uint8_t x) { return x != 0; }))
    return false;
  const float values[] = {-1, 0, 1};
  sq8::encode(values, 3, meta, code, sizeof(code));
  if (code[0] != 0 || code[1] != 128 || code[2] != 255 || meta[3] != 383)
    return false;
  const uint8_t bytes[] = {255, 0, 1};
  std::memset(code, 0xff, sizeof(code));
  sq8::encode(bytes, 3, meta, code, sizeof(code));
  return std::memcmp(code, bytes, 3) == 0 && meta[3] == 256 &&
         meta[1] == sq8::kUInt8InvScaleSentinel &&
         meta[2] + 256.f * meta[3] == 65026 &&
         std::all_of(code + 3, code + 64, [](uint8_t x) { return x == 0; });
}

bool test_filter() {
  uint32_t ids[16], accepted[16];
  float values[16], scores[16];
  for (unsigned i = 0; i < 16; ++i) {
    ids[i] = 100 + i;
    values[i] = static_cast<float>(i % 3);
  }
  values[4] = std::numeric_limits<float>::quiet_NaN();
  for (unsigned n = 0; n <= 16; ++n) {
    const auto count = cxl_vector::filter_candidates(ids, values, n, true, 1.0f,
                                                     accepted, scores);
    if (count != (n + 2) / 3)
      return false;
    for (unsigned i = 0; i < count; ++i)
      if (accepted[i] != 100 + i * 3 || scores[i] != 0)
        return false;
  }
  return true;
}

} // namespace

int main() {
  if (!expect_true(test_sq8_encoding(), "SQ8 encoding or padding mismatch"))
    return 1;
  if (!expect_true(test_query_reuse(), "Quantized query reuse failed") ||
      !expect_true(test_filter(), "candidate filter mismatch"))
    return 1;
  for (size_t dim : {1,   15,  16,  31,  32,  63,  64,  65,  96,   100,  127,
                     128, 129, 200, 258, 259, 384, 768, 960, 1024, 1025, 1536})
    if (!test_sq8_batch(dim) || !test_uint8_l2(dim))
      return 1;
  if (!test_uint8_l2(32769))
    return 1;

  for (size_t dim : {1, 15, 31, 63, 64, 65, 96, 100, 128, 200, 768, 960})
    if (!test_l2_exact_dispatch(dim) ||
        !expect_true(test_exact_batch(dim), "Exact L2 or IP mismatch"))
      return 1;

  std::cout << "[PASS] CXL distance kernels generalize target dimensions"
            << std::endl;
  return 0;
}
