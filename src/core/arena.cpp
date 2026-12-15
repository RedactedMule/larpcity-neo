#include "larp/core/arena.h"

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace larp {

namespace {

struct HeapChunks final : ChunkSource {
  void* get(usize bytes) noexcept override { return std::malloc(bytes); }
  void put(void* p, usize) noexcept override { std::free(p); }
};

}  // namespace

ChunkSource& heap_chunks() noexcept {
  static HeapChunks source;
  return source;
}

struct Arena::Chunk {
  Chunk* prev;
  usize size;  // usable bytes after the header
  usize used_before;  // total_used_ when this chunk became head
  // payload follows
  u8* data() noexcept { return reinterpret_cast<u8*>(this) + header(); }
  static constexpr usize header() noexcept { return align_up(sizeof(Chunk), alignof(std::max_align_t)); }
};

Arena::Arena(usize chunk_bytes, ChunkSource* src) noexcept
    : src_(src ? src : &heap_chunks()), chunk_bytes_(chunk_bytes < 4096 ? 4096 : chunk_bytes) {}

Arena::Arena(Arena&& o) noexcept
    : src_(o.src_),
      chunk_bytes_(o.chunk_bytes_),
      head_(std::exchange(o.head_, nullptr)),
      used_(std::exchange(o.used_, 0)),
      total_used_(std::exchange(o.total_used_, 0)),
      chunks_(std::exchange(o.chunks_, 0)) {}

Arena& Arena::operator=(Arena&& o) noexcept {
  if (this != &o) {
    release_after(nullptr);
    src_ = o.src_;
    chunk_bytes_ = o.chunk_bytes_;
    head_ = std::exchange(o.head_, nullptr);
    used_ = std::exchange(o.used_, 0);
    total_used_ = std::exchange(o.total_used_, 0);
    chunks_ = std::exchange(o.chunks_, 0);
  }
  return *this;
}

Arena::~Arena() { release_after(nullptr); }

void* Arena::alloc(usize bytes, usize align) noexcept {
  LARP_ASSERT(is_pow2(align));
  if (head_) {
    const uptr base = reinterpret_cast<uptr>(head_->data());
    uptr cursor, at, end, limit;
    if (arena_detail::checked_add(base, static_cast<uptr>(used_), cursor) &&
        arena_detail::checked_align_up(cursor, static_cast<uptr>(align), at) &&
        arena_detail::checked_add(at, static_cast<uptr>(bytes), end) &&
        arena_detail::checked_add(base, static_cast<uptr>(head_->size), limit) && end <= limit) {
      used_ = static_cast<usize>(end - base);
      return reinterpret_cast<void*>(at);
    }
  }
  grow(bytes, align);
  const uptr base = reinterpret_cast<uptr>(head_->data());
  uptr at, end;
  if (!arena_detail::checked_align_up(base, static_cast<uptr>(align), at) ||
      !arena_detail::checked_add(at, static_cast<uptr>(bytes), end))
    fatal(0, "arena: address overflow");
  used_ = static_cast<usize>(end - base);
  return reinterpret_cast<void*>(at);
}

std::string_view Arena::copy(std::string_view s) noexcept {
  if (s.empty()) return {};
  char* p = static_cast<char*>(alloc(s.size(), 1));
  std::memcpy(p, s.data(), s.size());
  return {p, s.size()};
}

void Arena::grow(usize need, usize align) noexcept {
  usize want;
  if (!arena_detail::checked_add(need, align - 1, want)) fatal(0, "arena: allocation size overflow");
  const usize size = want > chunk_bytes_ ? want : chunk_bytes_;
  usize allocation_size;
  if (!arena_detail::checked_add(Chunk::header(), size, allocation_size))
    fatal(0, "arena: allocation size overflow");
  usize new_total;
  if (!arena_detail::checked_add(total_used_, used_, new_total)) fatal(0, "arena: usage overflow");
  void* mem = src_->get(allocation_size);
  if (!mem) fatal(0, "arena: out of memory ({} bytes)", allocation_size);
  auto* c = static_cast<Chunk*>(mem);
  c->prev = head_;
  c->size = size;
  total_used_ = new_total;
  c->used_before = total_used_;
  head_ = c;
  used_ = 0;
  ++chunks_;
}

void Arena::release_after(Chunk* keep) noexcept {
  while (head_ && head_ != keep) {
    Chunk* prev = head_->prev;
    total_used_ = head_->used_before;
    src_->put(head_, Chunk::header() + head_->size);
    head_ = prev;
    --chunks_;
  }
  if (!head_) total_used_ = 0;
}

void Arena::rewind(Mark m) noexcept {
  auto* keep = static_cast<Chunk*>(m.chunk);
  release_after(keep);
  if (head_) {
    // used_before of the kept chunk is what preceded it.
    total_used_ = head_->used_before;
    used_ = m.used;
  } else {
    used_ = 0;
  }
}

void Arena::reset() noexcept {
  if (!head_) return;
  Chunk* first = head_;
  while (first->prev) first = first->prev;
  release_after(first);
  total_used_ = 0;
  first->used_before = 0;
  used_ = 0;
}

namespace {
thread_local u32 t_guard_depth = 0;
std::atomic<u64> g_allocs_under_guard{0};
}  // namespace

NoAllocScope::NoAllocScope() noexcept { ++t_guard_depth; }
NoAllocScope::~NoAllocScope() { --t_guard_depth; }
bool in_no_alloc_scope() noexcept { return t_guard_depth != 0; }

void note_alloc_under_guard() noexcept {
  g_allocs_under_guard.fetch_add(1, std::memory_order_relaxed);
#ifdef LARP_ALLOC_GUARD
  fatal_message(0, "heap allocation inside NoAllocScope");
#endif
}

u64 allocs_under_guard() noexcept { return g_allocs_under_guard.load(std::memory_order_relaxed); }

}  // namespace larp
