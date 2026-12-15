#include <algorithm>
#include <random>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/core/containers/interval_map.h"

using namespace larp;

TEST(interval_map_matches_brute_force) {
  std::mt19937_64 rng(7);
  IntervalMap<u32> m;
  struct R { u64 b, e; u32 v; };
  std::vector<R> ref;
  for (u32 n = 0; n < 1500; ++n) {
    const u64 b = rng() % 100000;
    const u64 len = 1 + (rng() % 8 == 0 ? rng() % 50000 : rng() % 300);  // some long, mostly short (nested buffers)
    m.insert(b, b + len, n);
    ref.push_back({b, b + len, n});
    if (n % 97 == 0) {  // occasional removal
      const u32 kill = static_cast<u32>(rng() % (n + 1));
      m.erase_if([&](const auto& r) { return r.value == kill; });
      std::erase_if(ref, [&](const R& r) { return r.v == kill; });
    }
  }
  CHECK(m.size() == ref.size());
  for (int q = 0; q < 3000; ++q) {
    const u64 x = rng() % 160000;
    std::vector<u32> got, want;
    m.stab(x, [&](const auto& r) { got.push_back(r.value); });
    for (const R& r : ref)
      if (r.b <= x && x < r.e) want.push_back(r.v);
    std::sort(got.begin(), got.end());
    std::sort(want.begin(), want.end());
    CHECK(got == want);
    const u64 e = x + 1 + rng() % 500;
    std::vector<u32> og, ow;
    m.overlaps(x, e, [&](const auto& r) { og.push_back(r.value); });
    for (const R& r : ref)
      if (r.b < e && x < r.e) ow.push_back(r.v);
    std::sort(og.begin(), og.end());
    std::sort(ow.begin(), ow.end());
    CHECK(og == ow);
  }
}

TEST(interval_map_innermost_is_latest_start) {
  IntervalMap<int> m;
  m.insert(0x1000, 0x9000, 1);  // a heap
  m.insert(0x2000, 0x3000, 2);  // a buffer in it
  m.insert(0x2800, 0x2900, 3);  // a view in the buffer
  CHECK(m.innermost(0x2850)->value == 3);
  CHECK(m.innermost(0x2950)->value == 2);
  CHECK(m.innermost(0x5000)->value == 1);
  CHECK(m.innermost(0x9000) == nullptr);  // end is exclusive
  CHECK(m.innermost(0x0fff) == nullptr);
}

TEST(interval_map_empty_or_reversed_overlap_query_matches_nothing) {
  IntervalMap<int> m;
  m.insert(10, 20, 1);
  m.insert(20, 30, 2);

  for (const auto [begin, end] : {std::pair<u64, u64>{15, 15}, {10, 10}, {20, 20}, {30, 30}, {21, 19}}) {
    usize calls = 0;
    m.overlaps(begin, end, [&](const auto&) { ++calls; });
    CHECK(calls == 0);
  }

  std::vector<int> boundary;
  m.overlaps(20, 21, [&](const auto& r) { boundary.push_back(r.value); });
  CHECK((boundary == std::vector<int>{2}));
}
