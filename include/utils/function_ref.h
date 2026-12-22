#pragma once

#include <memory>
#include <type_traits>
#include <utility>

namespace cxl_vector {

// A non-owning callback. The scheduler completes each batch before returning.
template <typename T> class FunctionRef;

// Specialization for function signature R(Args...)
template <typename R, typename... Args> class FunctionRef<R(Args...)> {
private:
  using FuncPtr = R (*)(const void *, Args...);

  FuncPtr func_ = nullptr;
  const void *obj_ = nullptr;

public:
  constexpr FunctionRef() noexcept = default;

  // The callable must outlive the view. Copying a view copies its target.
  template <typename F>
  requires(
      !std::is_same_v<std::remove_cvref_t<F>, FunctionRef> &&
      !std::is_function_v<
          std::remove_reference_t<F>>) constexpr FunctionRef(F &&f) noexcept
      : obj_(std::addressof(f)) {
    func_ = [](const void *o, Args... args) -> R {
      using Target = std::remove_reference_t<F>;
      return (*static_cast<Target *>(const_cast<void *>(o)))(
          std::forward<Args>(args)...);
    };
  }

  // Construct from function pointer
  constexpr FunctionRef(R (*f)(Args...)) noexcept {
    obj_ = reinterpret_cast<const void *>(f);
    func_ = [](const void *o, Args... args) -> R {
      return (reinterpret_cast<R (*)(Args...)>(const_cast<void *>(o)))(
          std::forward<Args>(args)...);
    };
  }

  // Invoke
  R operator()(Args... args) const {
    return func_(obj_, std::forward<Args>(args)...);
  }

  explicit constexpr operator bool() const noexcept { return func_ != nullptr; }
};

} // namespace cxl_vector
