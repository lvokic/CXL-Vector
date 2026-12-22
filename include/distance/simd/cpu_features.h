#pragma once

#include <cpuid.h>

namespace cxl_vector::simd {

struct Features {
  bool sse2, avx2, fma, avx512f, avx512bw, avx_vnni, avx512_vnni;
};

inline Features detect_features() noexcept {
  // Clang 14 lacks the "avxvnni" string for __builtin_cpu_supports.
  // Check OS support for YMM state via the AVX2 check before using leaf 7.1.
  const bool avx2 = __builtin_cpu_supports("avx2");
  unsigned eax, ebx, ecx, edx;
  const bool avx_vnni =
      avx2 && __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) && eax >= 1 &&
      __get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx) && (eax & (1u << 4));
  return {bool(__builtin_cpu_supports("sse2")),
          avx2,
          bool(__builtin_cpu_supports("fma")),
          bool(__builtin_cpu_supports("avx512f")),
          bool(__builtin_cpu_supports("avx512bw")),
          avx_vnni,
          bool(__builtin_cpu_supports("avx512vnni"))};
}

} // namespace cxl_vector::simd
