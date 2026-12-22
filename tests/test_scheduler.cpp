#include "scheduler.h"

#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <future>
#include <stdexcept>
#include <thread>

namespace {

void require(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

} // namespace

int main() {
  using cxl_vector::Scheduler;
  Scheduler::setup(2);
  try {
    int calls = 0;
    auto increment = [&] { ++calls; };
    cxl_vector::FunctionRef<void()> view(increment);
    auto copy = view;
    copy();
    require(calls == 1, "FunctionRef failed to call a named target");

    bool caught = false;
    try {
      Scheduler::QueryScope query_scope;
      Scheduler::parallelFor(0, 8, [](std::size_t, std::size_t) {
        throw std::runtime_error("intentional scheduler test failure");
      });
    } catch (const std::runtime_error &) {
      caught = true;
    }
    require(caught, "scheduler should propagate task failures");

    std::atomic<bool> worker_ran{false};
    caught = false;
    try {
      Scheduler::parallelFor(0, 256, [&](size_t worker, size_t) {
        if (worker) {
          worker_ran.store(true);
          throw std::runtime_error("worker failure");
        }
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!worker_ran && std::chrono::steady_clock::now() < deadline)
          std::this_thread::yield();
        if (!worker_ran)
          throw std::runtime_error("worker timed out");
      });
    } catch (const std::runtime_error &) {
      caught = true;
    }
    require(worker_ran && caught, "worker failure did not reach the caller");

    std::atomic<std::size_t> visited{0};
    {
      Scheduler::QueryScope query_scope;
      Scheduler::parallelFor(0, 8, [&visited](std::size_t, std::size_t) {
        visited.fetch_add(1, std::memory_order_relaxed);
      });
    }
    require(visited.load(std::memory_order_relaxed) == 8,
            "scheduler should accept work after an exception");

    caught = false;
    try {
      Scheduler::parallelFor(0, 64,
                             [](size_t, size_t) { Scheduler::setup(1); });
    } catch (const std::logic_error &) {
      caught = true;
    }
    require(caught, "Recursive reconfiguration must fail without deadlocking");

    std::barrier start(2);
    auto submit = [&](size_t threads) {
      start.arrive_and_wait();
      for (int round = 0; round < 20; ++round) {
        Scheduler::QueryScope batch;
        Scheduler::setup(threads);
        std::atomic<size_t> sum{0};
        Scheduler::parallelFor(0, 257, [&](size_t worker, size_t row) {
          require(worker < threads && Scheduler::concurrency() == threads,
                  "Pool changed during dispatch");
          sum.fetch_add(row, std::memory_order_relaxed);
        });
        require(sum == 256 * 257 / 2, "Concurrent dispatch lost work");
      }
    };
    auto first = std::async(std::launch::async, submit, 1);
    auto second = std::async(std::launch::async, submit, 3);
    first.get();
    second.get();
    Scheduler::teardown();
    Scheduler::teardown();
    size_t serial = 0;
    Scheduler::parallelFor(0, 3, [&](size_t, size_t) { ++serial; });
    require(serial == 3, "Serial fallback failed after teardown");
    Scheduler::setup(2);
    Scheduler::teardown();
  } catch (...) {
    Scheduler::teardown();
    throw;
  }
  return 0;
}
