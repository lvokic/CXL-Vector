// The caller and workers share one batch and steal unclaimed query IDs.
#include "scheduler.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <exception>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace cxl_vector {

[[gnu::always_inline]] static inline void cpuYield() {
#if defined(__x86_64__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield");
#elif defined(__PPC64__)
  __asm__ volatile("or 27,27,27");
#else
  std::this_thread::yield();
#endif
}

// Each batch owns the process pool until every participating worker returns.
// The owner can configure and dispatch under one QueryScope. A worker must
// never wait on that scope, since the owner is waiting for the worker.
namespace {
thread_local bool in_callback = false;
std::recursive_mutex pool_mutex;
std::atomic<size_t> pool_size{0};

struct CallbackScope {
  CallbackScope() { in_callback = true; }
  ~CallbackScope() { in_callback = false; }
};
} // namespace

thread_local size_t Scheduler::currentWorker = 0;

class Scheduler::Task {
protected:
  virtual void executeImpl(size_t workerId) const = 0;

public:
  Task() noexcept = default;
  virtual ~Task() noexcept = default;

  void execute(size_t workerId) noexcept {
    CallbackScope callback;
    try {
      executeImpl(workerId);
    } catch (...) {
      std::lock_guard lock(error_mutex_);
      if (!error_)
        error_ = std::current_exception();
    }
  }

  void rethrowIfFailed() const {
    if (error_)
      std::rethrow_exception(error_);
  }

private:
  std::mutex error_mutex_;
  std::exception_ptr error_;
};

template <typename Fun> class Scheduler::TaskImpl : public Task {
  Fun fun;

public:
  TaskImpl(Fun &&fun) noexcept : fun(std::move(fun)) {}
  TaskImpl(const Fun &fun) noexcept : fun(fun) {}
  ~TaskImpl() noexcept override = default;

  void executeImpl(size_t workerId) const override { fun(workerId); }
};

namespace {
struct DeadTask : Scheduler::Task {
  void executeImpl(size_t) const override {}
};
DeadTask deadTask;
} // namespace

constexpr size_t kCacheLineSize = 64;

struct Scheduler::Worker {
  std::atomic<bool> sleeping{true};
  size_t id;
  Impl *schedulerImpl = nullptr;
  std::thread myThread;

  Worker(Impl &impl, size_t id);
  ~Worker() noexcept = default;

  void operator()();
};

struct Scheduler::Impl {
  std::vector<std::unique_ptr<Worker>> workers;
  std::atomic<Task *> availableTask{nullptr};

  Impl() = default;
  ~Impl() noexcept;

  void start(size_t threads);
  void stop();
  void run(Task &task);
};

static std::unique_ptr<Scheduler::Impl> schedulerImpl;

Scheduler::Worker::Worker(Impl &impl, size_t workerId)
    : id(workerId), schedulerImpl(&impl), myThread([this] {
        currentWorker = this->id;
        (*this)();
      }) {}

void Scheduler::Worker::operator()() {
  std::mt19937 rng(id);

  while (schedulerImpl->availableTask.load(std::memory_order_acquire) !=
         &deadTask) {
    Task *target = nullptr;

    // Wait for task with exponential backoff
    {
      // Fast spin
      if (id % 4 == 0) {
        for (size_t i = 0; i < 16 * 1024 && !schedulerImpl->availableTask.load(
                                                std::memory_order_relaxed);
             i++) {
          cpuYield();
        }
      }

      // Slower wait
      while (!schedulerImpl->availableTask.load(std::memory_order_acquire)) {
        for (size_t i = 0; i < 32 && !schedulerImpl->availableTask.load(
                                         std::memory_order_relaxed);
             i++) {
          cpuYield();
        }

        // If still no task, yield the core gently
        if (!schedulerImpl->availableTask.load(std::memory_order_relaxed)) {
          std::this_thread::sleep_for(
              std::chrono::microseconds(rng() % 12 + 1));
        }
      }
    }

    // Announce participation before rechecking the task. Together with
    // run() this prevents a late worker from using an expired stack task.
    sleeping.store(false, std::memory_order_seq_cst);
    target = schedulerImpl->availableTask.load(std::memory_order_seq_cst);
    if (target == &deadTask)
      break;
    if (target) {
      target->execute(id);
      schedulerImpl->availableTask.compare_exchange_strong(target, nullptr);
    }
    sleeping.store(true, std::memory_order_release);
  }
}

Scheduler::Impl::~Impl() noexcept { stop(); }

void Scheduler::Impl::start(size_t threads) {
  workers.reserve(threads - 1);
  for (size_t i = 1; i < threads; ++i)
    workers.push_back(std::make_unique<Worker>(*this, i));
}

void Scheduler::Impl::stop() {
  availableTask.store(&deadTask, std::memory_order_release);

  for (auto &worker : workers) {
    if (worker->myThread.joinable()) {
      worker->myThread.join();
    }
  }

  workers.clear();
  availableTask.store(nullptr, std::memory_order_relaxed);
}

void Scheduler::Impl::run(Task &task) {
  assert(currentWorker == 0);
  assert(!availableTask.load(std::memory_order_acquire));
  availableTask.store(&task, std::memory_order_release);
  task.execute(currentWorker);

  // Stop admitting workers before waiting for those that already joined.
  availableTask.store(nullptr, std::memory_order_seq_cst);
  for (const auto &worker : workers) {
    while (!worker->sleeping.load(std::memory_order_seq_cst))
      cpuYield();
  }
  task.rethrowIfFailed();
}

namespace {
struct alignas(kCacheLineSize) JobState {
  std::atomic<size_t> current{0};
  size_t end{0};
};
} // namespace

void Scheduler::parallelImpl(size_t size,
                             FunctionRef<void(size_t, size_t)> task,
                             bool finalizeTask) {
  QueryScope batch;
  if (!schedulerImpl) {
    CallbackScope callback;
    if (finalizeTask) {
      task(0, ~0ull - 1);
    }
    for (size_t i = 0; i < size; ++i) {
      task(0, i);
    }
    if (finalizeTask) {
      task(0, ~0ull);
    }
    return;
  }

  const size_t conc = concurrency();
  const size_t jobs = std::max<size_t>(1, std::min(size, conc));

  std::vector<JobState> states(jobs);
  const size_t step = size / jobs + (size % jobs != 0);
  size_t begin = 0;

  for (size_t i = 0; i < jobs; i++) {
    states[i].current.store(begin, std::memory_order_release);
    states[i].end = std::min(begin + step, size);
    begin += step;
  }
  assert(states[jobs - 1].end == size);

  auto workerTask = [&](size_t workerId) {
    size_t initialJobId = workerId / ((conc + jobs - 1) / jobs);
    size_t currentJobId = initialJobId;
    bool first = finalizeTask;

    while (schedulerImpl->availableTask.load(std::memory_order_relaxed)) {
      JobState *job = &states[currentJobId];

      if (job->current.load(std::memory_order_relaxed) < job->end) {
        size_t i;
        while ((i = job->current.fetch_add(1, std::memory_order_relaxed)) <
               job->end) {
          if (first) {
            first = false;
            task(workerId, ~0ull - 1);
          }
          task(workerId, i);
        }
      }

      size_t nextJobId = (currentJobId + 1) >= jobs ? 0 : currentJobId + 1;
      if (nextJobId == initialJobId) {
        break;
      }
      currentJobId = nextJobId;
    }

    if (!first && finalizeTask) {
      task(workerId, ~0ull);
    }
  };

  TaskImpl<decltype(workerTask)> taskImpl(std::move(workerTask));
  schedulerImpl->run(taskImpl);
}

size_t Scheduler::concurrency() noexcept {
  const auto threads = pool_size.load(std::memory_order_relaxed);
  return threads ? threads : std::max(1u, std::thread::hardware_concurrency());
}

size_t Scheduler::unusedRatio() noexcept {
  return std::max<size_t>(1,
                          std::thread::hardware_concurrency() / concurrency());
}

void Scheduler::setup(size_t num_threads) {
  QueryScope batch;
  if (!num_threads)
    num_threads = std::max(1u, std::thread::hardware_concurrency());
  if (num_threads == pool_size.load(std::memory_order_relaxed))
    return;

  schedulerImpl.reset();
  pool_size.store(0, std::memory_order_relaxed);
  auto next = std::make_unique<Impl>();
  next->start(num_threads);
  schedulerImpl = std::move(next);
  pool_size.store(num_threads, std::memory_order_relaxed);
}

void Scheduler::teardown() {
  QueryScope batch;
  schedulerImpl.reset();
  pool_size.store(0, std::memory_order_relaxed);
}

void Scheduler::startQuery() {
  if (in_callback)
    throw std::logic_error("Nested scheduler calls are not supported");
  pool_mutex.lock();
}

void Scheduler::endQuery() noexcept { pool_mutex.unlock(); }

} // namespace cxl_vector
