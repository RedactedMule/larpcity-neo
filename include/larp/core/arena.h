// larp core: bump arena and the no-allocation guard.
// Design §4 / §6.3: per-frame and per-parse memory comes from arenas; the
// per-draw fast path runs under NoAllocScope and the replay gate checks
// allocs_under_guard() stays 0.
#pragma once

#include <limits>
#include <new>
#include <span>
#include <type_traits>

#include "larp/core/base.h"

namespace larp {

namespace arena_detail {

template <class T>
[[nodiscard]] constexpr bool checked_add(T a, T b, T& out) noexcept {
  static_assert(std::is_unsigned_v<T>);
  if (b > std::numeric_limits<T>::max() - a) return false;
  out = a + b;
  return true;
}

template <class T>
[[nodiscard]] constexpr bool checked_mul(T a, T b, T& out) noexcept {
  static_assert(std::is_unsigned_v<T>);
  if (a != 0 && b > std::numeric_limits<T>::max() / a) return false;
  out = a * b;
  return true;
}

template <class T>
[[nodiscard]] constexpr bool checked_align_up(T value, T align, T& out) noexcept {
  static_assert(std::is_unsigned_v<T>);
  if (!is_pow2(align)) return false;
  const T mask = static_cast<T>(align - 1);
  T rounded;
  if (!checked_add(value, mask, rounded)) return false;
  out = static_cast<T>(rounded & ~mask);
  return true;
}

}  // namespace arena_detail

// Where an arena gets its chunks. Default: the C heap.
struct ChunkSource {
  virtual void* get(usize bytes) noexcept = 0;
  virtual void put(void* p, usize bytes) noexcept = 0;

 protected:
  ~ChunkSource() = default;
};

ChunkSource& heap_chunks() noexcept;

class Arena {
 public:
  explicit Arena(usize chunk_bytes = 64 << 10, ChunkSource* src = nullptr) noexcept;
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;
  Arena(Arena&& o) noexcept;
  Arena& operator=(Arena&& o) noexcept;
  ~Arena();

  // Never null: out of memory is fatal (arenas back structures that cannot
  // be half-built). `align` must be a power of two.
  [[nodiscard]] void* alloc(usize bytes, usize align = alignof(std::max_align_t)) noexcept;

  template <class T>
  [[nodiscard]] std::span<T> alloc_span(usize n) noexcept {
    static_assert(std::is_trivially_destructible_v<T>, "arena memory is never destroyed");
    usize bytes;
    if (!arena_detail::checked_mul(sizeof(T), n, bytes)) fatal(0, "arena: allocation size overflow");
    T* p = static_cast<T*>(alloc(bytes, alignof(T)));
    for (usize i = 0; i < n; ++i) std::construct_at(p + i);
    return {p, n};
  }

  template <class T, class... A>
  [[nodiscard]] T* make(A&&... a) noexcept {
    static_assert(std::is_trivially_destructible_v<T>, "arena memory is never destroyed");
    return std::construct_at(static_cast<T*>(alloc(sizeof(T), alignof(T))), std::forward<A>(a)...);
  }

  // Copies `s` into the arena; the view stays valid for the arena's life.
  [[nodiscard]] std::string_view copy(std::string_view s) noexcept;

  struct Mark {
    void* chunk;
    usize used;
  };
  [[nodiscard]] Mark mark() const noexcept { return {head_, used_}; }
  // Frees everything allocated after `m` (chunks after it go back).
  void rewind(Mark m) noexcept;
  // Frees everything; keeps the first chunk for reuse.
  void reset() noexcept;

  [[nodiscard]] usize bytes_used() const noexcept { return total_used_ + used_; }
  [[nodiscard]] usize chunk_count() const noexcept { return chunks_; }

 private:
  struct Chunk;
  void grow(usize need, usize align) noexcept;
  void release_after(Chunk* keep) noexcept;

  ChunkSource* src_;
  usize chunk_bytes_;
  Chunk* head_ = nullptr;  // current chunk; chunks link backwards
  usize used_ = 0;         // bytes used in head_ (after its header)
  usize total_used_ = 0;   // bytes used in chunks before head_
  usize chunks_ = 0;
};

// Heap allocations inside one of these count (and, with LARP_ALLOC_GUARD,
// are fatal). Nestable; per thread.
struct NoAllocScope {
  NoAllocScope() noexcept;
  ~NoAllocScope();
  NoAllocScope(const NoAllocScope&) = delete;
  NoAllocScope& operator=(const NoAllocScope&) = delete;
};

[[nodiscard]] bool in_no_alloc_scope() noexcept;
// Called by the guarded global operator new; tests call it directly.
void note_alloc_under_guard() noexcept;
[[nodiscard]] u64 allocs_under_guard() noexcept;

}  // namespace larp
