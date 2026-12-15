// Host copies of memory the GPU owns outside the title's alias pool
// (shadow's owned copies), placed in heaps shared by many (port of larp-gpu
// ownedslab.rs).
//
// Each such copy was a committed buffer of its own. Making one is a call
// into the kernel, 1 to 3 ms, on the title's render thread that binds the
// view asking for it. A frame reset made about 210 of them in one frame, and
// the world's entry 2,320. Placing a buffer in a heap made already takes
// microseconds.
//
// A copy is placed at the next free offset of the heap made last, and a
// range is never placed twice: a heap is zeroed when it is made, so a copy
// starts with zeroed bytes, as a committed buffer did. When a copy does not
// fit, a new heap is made and the last one is let go here: each placed copy
// holds its heap (poolheap::hold), so a heap goes with the last copy in it,
// after the card is done with that copy. A copy larger than kLargest is
// committed as before, and so is one whose heap or placement the host
// refuses.
//
// What heaps keep. A copy that lives on keeps its whole heap, with the
// ranges of copies gone before it. So the bytes of the copies alive
// (Counts::live) and of the heaps they keep (Counts::kept) are counted, and
// a heap is made only while the heaps kept, with it, stay within twice the
// copies alive and kSlack (may_grow). Past that a copy is committed on its
// own until copies are let go. So the heaps kept never pass twice the most
// bytes of copies alive at once, the slack and the heap being filled; a
// committed buffer each kept the bytes alive.
#pragma once

#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "larp/core/base.h"

struct ID3D12Device;
struct ID3D12Heap;

namespace larp::gpu::ownedslab {

// The bytes of a heap.
inline constexpr u64 kHeap = u64{16} << 20;
// The largest copy placed: one heap holds 16 of them at least.
inline constexpr u64 kLargest = u64{1} << 20;
// A buffer's placement alignment.
inline constexpr u64 kAlign = u64{1} << 16;
// What the heaps kept may hold past twice the copies alive.
inline constexpr u64 kSlack = u64{64} << 20;
static_assert(kLargest <= kHeap / 16);

namespace detail {

// The bytes of copies placed and alive, and of the heaps that hold them
// (with the one placed in now).
struct Counts {
  std::atomic<u64> live{0};
  std::atomic<u64> kept{0};
};

// A heap's share of Counts::kept, given back when the last copy in it and
// the heap's turn as the one placed in are over.
struct Book {
  Counts* counts;
  explicit Book(Counts* c) noexcept : counts(c) {}
  Book(const Book&) = delete;
  Book& operator=(const Book&) = delete;
  ~Book() { counts->kept.fetch_sub(kHeap, std::memory_order_relaxed); }
};

constexpr std::optional<u64> next_multiple(u64 value, u64 of) noexcept {
  const u64 rem = value % of;
  if (rem == 0) return value;
  const u64 add = of - rem;
  if (value > ~u64{0} - add) return std::nullopt;
  return value + add;
}
constexpr u64 saturating_add(u64 a, u64 b) noexcept { return a > ~u64{0} - b ? ~u64{0} : a + b; }

// Where in a heap whose next free offset is `next` a buffer of `size` bytes
// goes (the offset, and the next free one after it); none if it does not
// fit.
[[nodiscard]] constexpr std::optional<std::pair<u64, u64>> fit(u64 next, u64 size) noexcept {
  const auto at = next_multiple(next, kAlign);
  if (!at) return std::nullopt;
  const auto bytes = next_multiple(size, kAlign);
  if (!bytes) return std::nullopt;
  if (*at > ~u64{0} - *bytes) return std::nullopt;
  const u64 end = *at + *bytes;
  if (end > kHeap) return std::nullopt;
  return std::pair<u64, u64>{*at, end};
}

// Whether one more heap may be made for a copy of `size` bytes, with `live`
// bytes of copies alive and `kept` bytes of heaps kept.
[[nodiscard]] constexpr bool may_grow(u64 live, u64 kept, u64 size) noexcept {
  const u64 sum = saturating_add(live, size);
  const u64 twice = sum > ~u64{0} / 2 ? ~u64{0} : sum * 2;
  return saturating_add(kept, kHeap) <= saturating_add(twice, kSlack);
}

}  // namespace detail

// A copy's place: kept with the copy, it counts the copy's bytes as alive
// and its heap as kept until the copy is let go.
class Placed {
 public:
  Placed() noexcept = default;
  Placed(std::shared_ptr<detail::Book> book, u64 bytes) noexcept : book_(std::move(book)), bytes_(bytes) {}
  Placed(Placed&& other) noexcept : book_(std::move(other.book_)), bytes_(std::exchange(other.bytes_, 0)) {}
  Placed& operator=(Placed&& other) noexcept {
    if (this != &other) {
      let_go();
      book_ = std::move(other.book_);
      bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
  }
  ~Placed() { let_go(); }

 private:
  void let_go() noexcept {
    if (book_) book_->counts->live.fetch_sub(bytes_, std::memory_order_relaxed);
    book_.reset();
  }
  std::shared_ptr<detail::Book> book_;
  u64 bytes_ = 0;
};

namespace detail {

// The heaps copies are placed in, of `H` (a host heap; a stand-in in the
// tests).
template <class H>
struct Slabs {
  // The heap placed in now, and its next free offset.
  struct Now {
    H heap;
    u64 next;
    std::shared_ptr<Book> book;
  };
  struct Place {
    H heap;
    u64 at;
    Placed placed;
  };

  Counts* counts;
  std::optional<Now> now;

  // A heap and an offset in it, never placed before, for a buffer of `size`
  // bytes, made by `make` (an optional<H>) if the last does not hold it;
  // none for a copy to commit on its own.
  template <class Make>
  [[nodiscard]] std::optional<Place> place(u64 size, Make&& make) {
    if (size == 0 || size > kLargest) return std::nullopt;
    const u64 bytes = *next_multiple(size, kAlign);
    if (now)
      if (const auto f = fit(now->next, bytes)) {
        now->next = f->second;
        counts->live.fetch_add(bytes, std::memory_order_relaxed);
        return Place{now->heap, f->first, Placed(now->book, bytes)};
      }
    // The last heap is let go here: the copies in it hold it.
    now.reset();
    if (!may_grow(counts->live.load(std::memory_order_relaxed), counts->kept.load(std::memory_order_relaxed), bytes))
      return std::nullopt;
    std::optional<H> heap = make();
    if (!heap) return std::nullopt;
    counts->kept.fetch_add(kHeap, std::memory_order_relaxed);
    auto book = std::make_shared<Book>(counts);
    const auto f = fit(0, bytes);
    if (!f) return std::nullopt;
    counts->live.fetch_add(bytes, std::memory_order_relaxed);
    Placed placed(book, bytes);
    now.emplace(Now{*heap, f->second, std::move(book)});
    return Place{std::move(*heap), f->first, std::move(placed)};
  }
};

// Between sequential device tests, relinquish the allocator's current heap.
// Live placements retain their own accounting until their last reference goes.
void release_heap_for_tests() noexcept;

}  // namespace detail

// What a heap for copies asks of parts not ported yet.
struct OwnedslabHooks {
  ID3D12Device* (*host_device)() = nullptr;     // host::host()'s device (null: no host)
  void (*hostmem_heap)(ID3D12Heap* heap) = nullptr;  // hostmem::heap(Pool::Copies, heap)
  // host::name(heap, ..): the name is made only where names are on.
  void (*host_name)(ID3D12Heap* heap, std::string (*name)()) = nullptr;
};
void set_ownedslab_hooks(const OwnedslabHooks& hooks) noexcept;
[[nodiscard]] const OwnedslabHooks& ownedslab_hooks() noexcept;

// A heap and an offset in it, never placed before, for a buffer of `size`
// bytes, and the place to keep with the copy; none for a copy to commit on
// its own. The caller owns the heap's reference.
struct Place {
  ID3D12Heap* heap = nullptr;
  u64 at = 0;
  Placed placed;
};
[[nodiscard]] std::optional<Place> place(u64 size);

// The bytes of copies alive and of heaps kept (for tests).
[[nodiscard]] std::pair<u64, u64> counts() noexcept;

}  // namespace larp::gpu::ownedslab
