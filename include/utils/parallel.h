#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <omp.h>
#include <thread>
#include <vector>

namespace cxl_vector::parallel {

// For conversion and file I/O. Query threads belong to the scheduler.
inline size_t thread_count(size_t task_count) {
  const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
  return std::max<size_t>(1, std::min(hw, task_count));
}

template <typename RangeFn>
inline void for_range(size_t count, RangeFn &&fn, size_t grain = 4096,
                      size_t max_threads = SIZE_MAX) {
  if (count == 0)
    return;
  const size_t safe_grain = std::max<size_t>(1, grain);
  const size_t task_count = 1 + (count - 1) / safe_grain;
  const size_t num_threads = std::min(max_threads, thread_count(task_count));
  if (num_threads <= 1 || task_count <= 1) {
    fn(0, count);
    return;
  }

  std::atomic<size_t> next_task{0};
  std::exception_ptr first_error = nullptr;
  std::mutex error_lock;

  auto worker = [&]() {
    try {
      while (true) {
        const size_t task_idx =
            next_task.fetch_add(1, std::memory_order_relaxed);
        if (task_idx >= task_count)
          break;
        const size_t begin = task_idx * safe_grain;
        const size_t end = begin + std::min(safe_grain, count - begin);
        fn(begin, end);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(error_lock);
      if (!first_error)
        first_error = std::current_exception();
    }
  };

  std::vector<std::jthread> workers;
  workers.reserve(num_threads - 1);
  for (size_t i = 1; i < num_threads; ++i) {
    workers.emplace_back(worker);
  }
  worker();
  for (auto &thread : workers)
    thread.join();
  if (first_error)
    std::rethrow_exception(first_error);
}

template <typename Fn> inline void for_nodes(size_t count, Fn &&fn) {
  const size_t threads = count < 1024 ? 1 : omp_get_max_threads();
  for_range(
      count,
      [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i)
          fn(static_cast<uint32_t>(i));
      },
      64, threads);
}

} // namespace cxl_vector::parallel
