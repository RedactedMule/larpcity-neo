// larp core: the operating-system layer (design §10.2 file 6). Everything
// above core talks to the OS through this header only.
#pragma once

#include <atomic>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>

#include "larp/core/base.h"

namespace larp {

using Path = std::filesystem::path;

namespace vm {

enum class Prot : u8 { None, R, RW, RX, RWX };

enum ReserveFlags : u32 {
  kWriteWatch = 1,  // GetWriteWatch tracking (title memory dirty pages)
  kTopDown = 2,
};

[[nodiscard]] usize page_size() noexcept;
[[nodiscard]] usize granularity() noexcept;  // reservation alignment (64 KiB on Windows)

// Reserves address space (no memory). `at` is a hint unless non-null and the
// reservation must be there: then failure is an error, not another place.
[[nodiscard]] Result<void*> reserve(usize size, void* at = nullptr, u32 flags = 0) noexcept;
// Reserves `size` within +/- `reach` of `target` (for rel32 patch pages).
[[nodiscard]] Result<void*> reserve_near(uptr target, usize size, usize reach = 0x6000'0000) noexcept;
[[nodiscard]] Result<void> commit(void* at, usize size, Prot prot) noexcept;
[[nodiscard]] Result<void> protect(void* at, usize size, Prot prot, Prot* old = nullptr) noexcept;

// A non-owning, type-erased `void()` (std::function_ref, C++26, is not in
// C++23): the callable is only called from patch_code, while the argument
// that named it is still alive. No allocation, so patch_code stays noexcept.
template <class Sig>
class FunctionRef;

template <>
class FunctionRef<void()> {
 public:
  FunctionRef() noexcept = default;
  template <class F>
    requires (std::is_class_v<std::decay_t<F>> && !std::is_same_v<std::decay_t<F>, FunctionRef>)
  FunctionRef(F&& f) noexcept
      : obj_(static_cast<void*>(std::addressof(f))), call_([](void* o) { (*static_cast<std::decay_t<F>*>(o))(); }) {}
  void operator()() const noexcept {
    if (call_) call_(obj_);
  }

 private:
  void* obj_ = nullptr;
  void (*call_)(void*) = nullptr;
};

// Makes [at, at+len) writable and executable, runs `write` there, then gives
// the range `after` (without one: the protection it had) and flushes the
// instruction cache. A failure to make the range writable is an error and
// `write` never runs.
[[nodiscard]] Result<void> patch_code(void* at, usize len, FunctionRef<void()> write,
                                      std::optional<Prot> after = std::nullopt) noexcept;
void decommit(void* at, usize size) noexcept;
void release(void* at) noexcept;

// Pages written since the last reset in [base, base+size) of a kWriteWatch
// reservation. Returns how many were stored in `pages_out`; `*more` is set
// when `pages_out` was too small (call again).
[[nodiscard]] Result<usize> written(void* base, usize size, std::span<void*> pages_out, bool reset,
                                    bool* more = nullptr) noexcept;

}  // namespace vm

namespace thread {

[[nodiscard]] u32 current_id() noexcept;
void set_name(std::string_view name) noexcept;

// Blocks while `a == expected` (or until woken / timeout). Spurious wake-ups
// are allowed: callers re-check their condition.
void wait_on(const std::atomic<u32>& a, u32 expected, u32 timeout_ms) noexcept;
void wake_one(const std::atomic<u32>& a) noexcept;
void wake_all(const std::atomic<u32>& a) noexcept;

[[nodiscard]] u64 ticks() noexcept;              // monotonic, high resolution
[[nodiscard]] double ticks_to_ns(u64 t) noexcept;
[[nodiscard]] u64 now_ns() noexcept;
[[nodiscard]] bool under_wine() noexcept;

}  // namespace thread

// A read-only file mapping. Move-only; unmaps on destruction.
class MappedFile {
 public:
  [[nodiscard]] static Result<MappedFile> open_read(const Path& path) noexcept;
  MappedFile() noexcept = default;
  MappedFile(MappedFile&& o) noexcept;
  MappedFile& operator=(MappedFile&& o) noexcept;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  ~MappedFile();

  [[nodiscard]] std::span<const u8> bytes() const noexcept { return {data_, size_}; }

 private:
  void close() noexcept;
  const u8* data_ = nullptr;
  usize size_ = 0;
  void* file_ = nullptr;
  void* mapping_ = nullptr;
};

// Writes `bytes` to a temporary file beside `path`, flushes it, then renames
// it over `path`: readers see the old file or the new one, never a torn one.
[[nodiscard]] Result<void> write_file_atomic(const Path& path, std::span<const u8> bytes) noexcept;

}  // namespace larp
