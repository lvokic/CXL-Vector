#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__GNUC__) || defined(__clang__)
#define CXL_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define CXL_ALWAYS_INLINE inline
#endif

namespace cxl_vector::utils {

// Per-query visited filter. Each key touches a single cache line.
// A positive result can be a false positive.
template <size_t TotalBytes = 4096, size_t BlockBytes = 64,
          size_t HashCount = 4>
class alignas(64) BlockedBloomFilter {
  static_assert(TotalBytes % BlockBytes == 0,
                "TotalBytes must be a multiple of BlockBytes");
  static_assert(BlockBytes == 64, "This implementation assumes 64B blocks");
  static_assert(HashCount >= 2 && HashCount <= 4,
                "HashCount must be in [2, 4]");

public:
  static constexpr size_t kTotalBytes = TotalBytes;
  static constexpr size_t kBlockBytes = BlockBytes;
  static constexpr size_t kNumBlocks = TotalBytes / BlockBytes;
  static constexpr size_t kWordsPerBlock = BlockBytes / sizeof(uint64_t);

  BlockedBloomFilter() { reset(); }

  CXL_ALWAYS_INLINE void reset() noexcept {
    std::memset(bits_.data(), 0, sizeof(bits_));
  }

  CXL_ALWAYS_INLINE bool test_and_set(uint32_t key) noexcept {
    const uint64_t h = mix64(key);
    uint64_t *block = block_ptr(block_index(h));

    const size_t w0 = word_index0(h);
    const size_t w1 = word_index1(h);
    const size_t w2 = word_index2(h);
    const size_t w3 = word_index3(h);

    const uint64_t m0 = mask0(h);
    const uint64_t m1 = mask1(h);
    const uint64_t m2 = mask2(h);
    const uint64_t m3 = mask3(h);

    bool present = ((block[w0] & m0) && (block[w1] & m1));
    if constexpr (HashCount >= 3) {
      present = present && (block[w2] & m2);
    }
    if constexpr (HashCount >= 4) {
      present = present && (block[w3] & m3);
    }

    // Only pay the 4 store + RFO when the key was NOT already present.
    // On the hot "already-seen" path we skip writing back identical bits,
    // which avoids needlessly bouncing the cache line across cores.
    if (__builtin_expect(!present, 1)) {
      block[w0] |= m0;
      block[w1] |= m1;
      if constexpr (HashCount >= 3) {
        block[w2] |= m2;
      }
      if constexpr (HashCount >= 4) {
        block[w3] |= m3;
      }
    }

    return present;
  }

private:
  std::array<uint64_t, TotalBytes / sizeof(uint64_t)> bits_{};

  CXL_ALWAYS_INLINE static uint64_t mix64(uint64_t x) noexcept {
    x ^= x >> 16;
    x *= 0x9e3779b97f4a7c15ull;
    return x ^ (x >> 32);
  }

  CXL_ALWAYS_INLINE size_t block_index(uint64_t h) const noexcept {
    return static_cast<size_t>(h & (kNumBlocks - 1));
  }

  CXL_ALWAYS_INLINE uint64_t *block_ptr(size_t block_idx) noexcept {
    return bits_.data() + block_idx * kWordsPerBlock;
  }

  CXL_ALWAYS_INLINE const uint64_t *block_ptr(size_t block_idx) const noexcept {
    return bits_.data() + block_idx * kWordsPerBlock;
  }

  CXL_ALWAYS_INLINE static size_t word_index0(uint64_t h) noexcept {
    return (h >> 6) & 7u;
  }
  CXL_ALWAYS_INLINE static size_t word_index1(uint64_t h) noexcept {
    return (h >> 12) & 7u;
  }
  CXL_ALWAYS_INLINE static size_t word_index2(uint64_t h) noexcept {
    return (h >> 18) & 7u;
  }
  CXL_ALWAYS_INLINE static size_t word_index3(uint64_t h) noexcept {
    return (h >> 24) & 7u;
  }

  CXL_ALWAYS_INLINE static uint64_t mask0(uint64_t h) noexcept {
    return 1ull << ((h >> 30) & 63u);
  }
  CXL_ALWAYS_INLINE static uint64_t mask1(uint64_t h) noexcept {
    return 1ull << ((h >> 36) & 63u);
  }
  CXL_ALWAYS_INLINE static uint64_t mask2(uint64_t h) noexcept {
    return 1ull << ((h >> 42) & 63u);
  }
  CXL_ALWAYS_INLINE static uint64_t mask3(uint64_t h) noexcept {
    return 1ull << ((h >> 48) & 63u);
  }
};

} // namespace cxl_vector::utils
