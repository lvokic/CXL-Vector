#pragma once

#include "distance/simd/cpu_features.h"
#include <immintrin.h>

// Target attributes keep the baseline ABI free of wide vector arguments.
#define CXL_VECTOR_AVX2 __attribute__((target("avx2")))
#define CXL_VECTOR_AVX2_FMA __attribute__((target("avx2,fma")))
#define CXL_VECTOR_AVX_VNNI __attribute__((target("avx2,avxvnni")))
#define CXL_VECTOR_AVX512 __attribute__((target("avx512f")))
#define CXL_VECTOR_AVX512_BW __attribute__((target("avx2,avx512f,avx512bw")))
#define CXL_VECTOR_VNNI                                                        \
  __attribute__((target("avx2,avx512f,avx512bw,avx512vnni")))

namespace cxl_vector::simd {

enum class FloatKernel { Scalar, SSE2, AVX2FMA, AVX512 };
enum class ByteKernel { Scalar, AVX2, AVX512BW, AVXVNNI, AVX512VNNI };

constexpr FloatKernel select_float(Features cpu) {
  if (cpu.avx512f)
    return FloatKernel::AVX512;
  if (cpu.avx2 && cpu.fma)
    return FloatKernel::AVX2FMA;
  return cpu.sse2 ? FloatKernel::SSE2 : FloatKernel::Scalar;
}

constexpr ByteKernel select_byte(Features cpu) {
  if (!cpu.avx2)
    return ByteKernel::Scalar;
  const bool bw = cpu.avx512f && cpu.avx512bw;
  if (bw && cpu.avx512_vnni)
    return ByteKernel::AVX512VNNI;
  // Prefer a 256-bit dot product to 512-bit widening and multiplication.
  if (cpu.avx_vnni)
    return ByteKernel::AVXVNNI;
  return bw ? ByteKernel::AVX512BW : ByteKernel::AVX2;
}

struct Kernels {
  FloatKernel fp32;
  ByteKernel bytes;
};

inline const Kernels &kernels() noexcept {
  static const Kernels selected = [] {
    const auto cpu = detect_features();
    return Kernels{select_float(cpu), select_byte(cpu)};
  }();
  return selected;
}

inline FloatKernel float_kernel() noexcept { return kernels().fp32; }
inline ByteKernel byte_kernel() noexcept { return kernels().bytes; }

inline const char *float_name() noexcept {
  switch (float_kernel()) {
  case FloatKernel::AVX512:
    return "avx512";
  case FloatKernel::AVX2FMA:
    return "avx2_fma";
  case FloatKernel::SSE2:
    return "sse2";
  case FloatKernel::Scalar:
    return "scalar";
  }
  return "unknown";
}

inline const char *byte_name() noexcept {
  switch (byte_kernel()) {
  case ByteKernel::AVX512VNNI:
    return "avx512_vnni";
  case ByteKernel::AVXVNNI:
    return "avx_vnni";
  case ByteKernel::AVX512BW:
    return "avx512bw";
  case ByteKernel::AVX2:
    return "avx2";
  case ByteKernel::Scalar:
    return "scalar";
  }
  return "unknown";
}

} // namespace cxl_vector::simd
