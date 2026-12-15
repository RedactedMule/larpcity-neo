#include <cstring>

#include "check.h"
#include "larp/core/arena.h"

using namespace larp;

namespace {
struct CountingChunks final : ChunkSource {
  int live = 0;
  void* get(usize n) noexcept override { ++live; return std::malloc(n); }
  void put(void* p, usize) noexcept override { --live; std::free(p); }
};
}  // namespace

TEST(arena_alignment_and_growth) {
  CountingChunks src;
  {
    Arena a(4096, &src);
    for (usize align : {1, 2, 8, 16, 64, 256}) {
      void* p = a.alloc(3, align);
      CHECK(reinterpret_cast<uptr>(p) % align == 0);
    }
    CHECK(a.chunk_count() == 1);
    void* big = a.alloc(100000, 64);  // larger than a chunk: its own chunk
    CHECK(big != nullptr);
    CHECK(reinterpret_cast<uptr>(big) % 64 == 0);
    std::memset(big, 0xAB, 100000);
    CHECK(a.chunk_count() == 2);
    CHECK(a.bytes_used() >= 100000);
  }
  CHECK(src.live == 0);
}

TEST(arena_mark_rewind_reset) {
  CountingChunks src;
  Arena a(4096, &src);
  (void)a.alloc(100);
  const auto m = a.mark();
  const usize before = a.bytes_used();
  for (int i = 0; i < 100; ++i) (void)a.alloc(1000);
  CHECK(a.chunk_count() > 1);
  a.rewind(m);
  CHECK(a.bytes_used() == before);
  CHECK(a.chunk_count() == 1);
  void* again = a.alloc(8);
  CHECK(again != nullptr);
  for (int i = 0; i < 50; ++i) (void)a.alloc(1000);
  a.reset();
  CHECK(a.bytes_used() == 0);
  CHECK(a.chunk_count() == 1);
  CHECK(src.live == 1);
}

TEST(arena_rewind_to_empty_mark) {
  CountingChunks src;
  Arena a(4096, &src);
  const auto m = a.mark();
  for (int i = 0; i < 10; ++i) (void)a.alloc(1000);
  a.rewind(m);
  CHECK(a.bytes_used() == 0);
  CHECK(src.live == 0);
}

TEST(arena_make_span_copy) {
  Arena a;
  struct P { int x, y; };
  P* p = a.make<P>(P{3, 4});
  CHECK(p->x == 3 && p->y == 4);
  auto s = a.alloc_span<u32>(10);
  CHECK(s.size() == 10 && s[9] == 0);
  auto v = a.copy("hello");
  CHECK(v == "hello");
  Arena b(std::move(a));
  CHECK(b.bytes_used() > 0);
  CHECK(a.bytes_used() == 0);
  CHECK(v == "hello");
}

TEST(arena_checked_size_arithmetic) {
  usize out = 0;
  CHECK(arena_detail::checked_mul<usize>(sizeof(u64), 3, out));
  CHECK(out == sizeof(u64) * 3);
  CHECK(!arena_detail::checked_mul<usize>(sizeof(u64), std::numeric_limits<usize>::max(), out));
  CHECK(arena_detail::checked_add<usize>(10, 20, out));
  CHECK(out == 30);
  CHECK(!arena_detail::checked_add<usize>(std::numeric_limits<usize>::max(), 1, out));
  CHECK(arena_detail::checked_align_up<usize>(33, 16, out));
  CHECK(out == 48);
  CHECK(!arena_detail::checked_align_up<usize>(0, 0, out));
  CHECK(!arena_detail::checked_align_up<usize>(12, 3, out));
  CHECK(out == 48);
  CHECK(arena_detail::checked_mul<usize>(std::numeric_limits<usize>::max(), 0, out));
  CHECK(out == 0);
  CHECK(!arena_detail::checked_align_up<usize>(std::numeric_limits<usize>::max(), 16, out));
}

TEST(arena_no_alloc_scope_counts) {
  const u64 before = allocs_under_guard();
  CHECK(!in_no_alloc_scope());
  {
    NoAllocScope g;
    CHECK(in_no_alloc_scope());
    { NoAllocScope inner; CHECK(in_no_alloc_scope()); }
    CHECK(in_no_alloc_scope());
    note_alloc_under_guard();
  }
  CHECK(!in_no_alloc_scope());
  CHECK(allocs_under_guard() == before + 1);
}
