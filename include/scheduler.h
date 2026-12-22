// A single process pool admits one batch at a time. Workers claim rows
// with atomic counters and steal work from other workers in the same batch.
#pragma once

#include "utils/function_ref.h"
#include <cstddef>

namespace cxl_vector {

class Scheduler {
  // Thread-local worker ID
  static thread_local size_t currentWorker;

public:
  struct Worker;
  struct Impl;

  /// Task base class (defined in .cpp)
  class Task;

  /// Task implementation template (defined in .cpp)
  template <typename Fun> class TaskImpl;

  /// Create or resize the worker pool between batches.
  static void setup(size_t num_threads);

  /// Wait for outstanding work and join all worker threads.
  static void teardown();

private:
  /// Start a query batch
  static void startQuery();

  /// End a query batch
  static void endQuery() noexcept;

public:
  /// Serialize configuration and dispatch across submitting threads.
  class QueryScope {
  public:
    QueryScope() { Scheduler::startQuery(); }
    ~QueryScope() noexcept { Scheduler::endQuery(); }

    QueryScope(const QueryScope &) = delete;
    QueryScope &operator=(const QueryScope &) = delete;
  };

  /// Run a parallel task (internal implementation)
  /// @param size Number of items
  /// @param task Callback: void task(workerId, index)
  static void parallelImpl(size_t size, FunctionRef<void(size_t, size_t)> task,
                           bool finalizeTask = false);

  /// Run a synchronous work-stealing loop, one item per task.
  /// @param task Callback: void task(workerId, index)
  template <typename Fun>
  static void parallelFor(size_t begin, size_t end, Fun &&task,
                          bool finalizeTask = false) {
    if (end <= begin && !finalizeTask)
      return;
    return parallelImpl(
        end > begin ? end - begin : 0,
        [&task, begin](size_t workerId, size_t i) {
          // i == ~0ull - 1 means init, i == ~0ull means finalize
          size_t idx = (i >= ~0ull - 1) ? i : (begin + i);
          task(workerId, idx);
        },
        finalizeTask);
  }

  /// Get current thread's worker ID
  static size_t threadId() noexcept { return currentWorker; }

  /// Get hardware concurrency
  static size_t concurrency() noexcept;

  /// Get number of unused cores ratio
  static size_t unusedRatio() noexcept;
};

} // namespace cxl_vector
