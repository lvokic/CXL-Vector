#pragma once

#include "scheduler.h"

#include <chrono>
#include <cstddef>
#include <cstdint>

namespace cxl_vector {

// Time only the work for one row. Queueing and pool setup are outside this
// scope.
template <typename SearchRow>
void parallel_queries(std::size_t count, std::uint64_t *latency_us,
                      SearchRow search_row) {
  using Clock = std::chrono::steady_clock;
  Scheduler::parallelFor(0, count, [&](std::size_t, std::size_t i) {
    const auto start = latency_us ? Clock::now() : Clock::time_point{};
    search_row(i);
    if (latency_us)
      latency_us[i] = std::chrono::duration_cast<std::chrono::microseconds>(
                          Clock::now() - start)
                          .count();
  });
}

} // namespace cxl_vector
