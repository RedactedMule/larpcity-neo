// allocators.rs (its own test, and command allocators shared by a thread's
// lists on the host's device) and poolheap.rs (the alias pool's layout, and
// its heaps on the host's device).
#include "larp/gpu/poolheap.h"

#include <d3d12.h>
#include <windows.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/allocators.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/resource.h"

using namespace larp;
namespace al = larp::gpu::allocators;
namespace ph = larp::gpu::poolheap;
namespace pd = larp::gpu::poolheap::detail;

namespace {

constexpr usize kPage = pd::kPage;
ID3D12Device* g_device = nullptr;

bool host_device() {
  if (g_device != nullptr) return true;
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return false;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  if (create == nullptr) return false;
  return SUCCEEDED(
             create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device))) &&
         g_device != nullptr;
}

// The alias pool's reservation and the pages under it.
constexpr usize kPool = usize{0x7b10} << 32;
constexpr usize kPoolLen = 32 * kPage;
bool g_pool = false;
bool g_busy = false;
u64 g_placement = 1;
std::vector<ph::Page> g_pages;
int g_named = 0;

ph::PoolheapHooks pool_hooks() {
  ph::PoolheapHooks hooks;
  hooks.host_device = [] { return g_device; };
  hooks.host_name = [](ID3D12Object*, std::string_view what) {
    CHECK(what.starts_with("the alias pool 0x7b1000000000+0x200000, heap "));
    ++g_named;
  };
  hooks.regions_pool_range_of = [](usize address, usize* start, usize* end) {
    if (!g_pool || address < kPool || address >= kPool + kPoolLen) return false;
    *start = kPool;
    *end = kPool + kPoolLen;
    return true;
  };
  hooks.regions_pool_placements = [] { return g_placement; };
  hooks.regions_pool_ranges = [] {
    return g_pool ? std::vector<std::pair<usize, usize>>{{kPool, kPool + kPoolLen}}
                  : std::vector<std::pair<usize, usize>>{};
  };
  hooks.regions_pool_pages = [](usize from, usize to, std::vector<ph::Page>* out) {
    if (g_busy) return false;
    for (const ph::Page& p : g_pages)
      if (p.at >= from && p.at < to) out->push_back(p);
    return true;
  };
  return hooks;
}

D3D12_RESOURCE_DESC target_desc(u32 width, u32 height) {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.Width = width;
  d.Height = height;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  d.SampleDesc.Count = 1;
  d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  return d;
}

}  // namespace

TEST(gpu_allocators_draining_keeps_the_per_kind_vector_allocation) {
  std::vector<int> allocators;
  allocators.reserve(8);
  allocators.insert(allocators.end(), {1, 2, 3});
  const int* const allocation = allocators.data();
  const usize capacity = allocators.capacity();
  std::vector<int> released;
  al::detail::drain_preserving_capacity(allocators, [&](int allocator) { released.push_back(allocator); });
  CHECK((released == std::vector<int>{1, 2, 3}));
  CHECK(allocators.empty());
  CHECK(allocators.data() == allocation);
  CHECK(allocators.capacity() == capacity);
}

// On the host's device: a thread's lists of a frame record from one
// allocator one after another, two open at once from two; an allocator is
// reset once the thread has let it go and every lease is back.
TEST(gpu_allocators_are_shared_by_a_threads_lists_and_reset_when_every_lease_is_back) {
  const al::AllocatorsHooks before = al::allocators_hooks();
  al::set_allocators_hooks({});
  // With no host there is no allocator.
  if (al::detail::free_count() == 0) {
    std::thread t([] {
      const auto none = al::create(al::kDirect, nullptr);
      CHECK(!none.has_value() && none.error() == E_FAIL);
    });
    t.join();
  }
  if (!host_device()) {
    std::printf("  (no host D3D12 device: the command allocators not tested)\n");
    al::set_allocators_hooks(before);
    return;
  }
  static int made_told, failed;
  made_told = failed = 0;
  al::AllocatorsHooks hooks;
  hooks.host_device = [] { return g_device; };
  hooks.made_at = [](const char* what, u64 bytes, const std::source_location&) {
    CHECK(bytes == 0 &&
          (std::strcmp(what, "command allocator") == 0 || std::strcmp(what, "copy command allocator") == 0));
    ++made_told;
  };
  hooks.host_fail = [](std::string_view) { ++failed; };
  al::set_allocators_hooks(hooks);
  const auto start = al::detail::counts();
  const usize free_start = al::detail::free_count();
  al::Lease kept;
  std::vector<ID3D12GraphicsCommandList*> lists;
  std::thread t([&] {
    auto a = al::create(al::kDirect, g_device);
    if (!a) return;
    lists.push_back(a->second);
    CHECK(static_cast<bool>(a->first));
    // A second list while the first records: a second allocator.
    auto b = al::create(al::kDirect, g_device);
    if (!b) return;
    lists.push_back(b->second);
    CHECK(made_told == 2);
    // The first closed: a list opened now records from its allocator.
    CHECK(SUCCEEDED(a->second->Close()));
    a->first.closed();
    auto c = al::closed_list(al::kDirect, g_device);
    if (!c) return;
    lists.push_back(*c);
    auto opened = al::open(al::kDirect, *c);
    CHECK(opened.has_value() && made_told == 2);
    // The copy queue's lists have allocators of their own.
    auto d = al::create(al::kCopy, g_device);
    if (!d) return;
    lists.push_back(d->second);
    CHECK(made_told == 3);
    for (usize i = 1; i < lists.size(); ++i) CHECK(SUCCEEDED(lists[i]->Close()));
    // The first list's lease outlives the thread (the card may still run it).
    kept = std::move(a->first);
  });
  t.join();
  CHECK(lists.size() == 4 && static_cast<bool>(kept));
  // The thread let its allocators go: the two with no lease out are reset.
  auto now = al::detail::counts();
  CHECK(al::detail::free_count() == free_start + 2);
  CHECK(now[al::detail::kReset] == start[al::detail::kReset] + 2 &&
        now[al::detail::kLists] == start[al::detail::kLists] + 4);
  CHECK(now[al::detail::kAlive] == start[al::detail::kAlive] + 3);
  // The last lease back: the third is.
  kept = al::Lease();
  now = al::detail::counts();
  CHECK(al::detail::free_count() == free_start + 3 && now[al::detail::kReset] == start[al::detail::kReset] + 3);
  CHECK(failed == 0);
  // The next thread takes the kept ones: none is made.
  std::thread again([&] {
    auto a = al::create(al::kDirect, g_device);
    if (!a) return;
    CHECK(made_told == 3 && al::detail::free_count() == free_start + 2);
    CHECK(SUCCEEDED(a->second->Close()));
    a->second->Release();
  });
  again.join();
  CHECK(al::detail::free_count() == free_start + 3);
  for (ID3D12GraphicsCommandList* list : lists) list->Release();
  al::skipped();
  al::log(1.0);
  al::set_allocators_hooks(before);
}

TEST(gpu_poolheap_members_overlap_only_where_they_share_a_page) {
  // A and B share physical page 1; C shares none.
  const pd::Span members[] = {{0, 2 * kPage}, {2 * kPage, 4 * kPage}, {4 * kPage, 6 * kPage}, {8 * kPage, 9 * kPage}};
  const ph::Page pages[] = {{0, {1, 0}},         {kPage, {2, 0}},     {2 * kPage, {1, 0}},
                            {3 * kPage, {3, 0}}, {4 * kPage, {4, 0}}, {5 * kPage, {5, 0}}};
  const auto all = [](usize) { return std::optional(pd::Size{2 * kPage, kPage, 0}); };
  pd::Packing p = pd::pack(members, pages, 1, all);
  // The member with no page under it is left out.
  REQUIRE(p.ones.size() == 3 && p.heaps.size() == 1);
  CHECK(p.ones[0].index == 0 && p.ones[0].offset == 0);
  CHECK(p.ones[1].index == 1 && p.ones[1].offset == 0);
  CHECK(p.ones[2].index == 2 && p.ones[2].offset == 2 * kPage);
  CHECK((p.heaps[0] == std::pair<u64, u64>{4 * kPage, kPage}));
  // Largest first, on its alignment; one the device has no size for is left
  // out; a heap of each kind, the empty one of a page.
  p = pd::pack(members, pages, 3, [](usize index) -> std::optional<pd::Size> {
    if (index == 1) return std::nullopt;
    return pd::Size{index == 0 ? kPage + 1 : 3 * kPage, index == 0 ? kPage : 2 * kPage,
                    index == 0 ? usize{2} : usize{0}};
  });
  REQUIRE(p.ones.size() == 2 && p.heaps.size() == 3);
  CHECK(p.ones[0].index == 0 && p.ones[0].heap == 2 && p.ones[0].offset == 0);
  CHECK(p.ones[1].index == 2 && p.ones[1].heap == 0 && p.ones[1].offset == 0);
  CHECK((p.heaps[0] == std::pair<u64, u64>{4 * kPage, 2 * kPage}));
  CHECK((p.heaps[1] == std::pair<u64, u64>{kPage, kPage}));
  CHECK((p.heaps[2] == std::pair<u64, u64>{2 * kPage, kPage}));
  // Three that share pairwise only through one: A-B and B-C share, A-C do not.
  const ph::Page chained[] = {{0, {1, 0}}, {kPage, {1, 0}}, {2 * kPage, {2, 0}}, {3 * kPage, {2, 0}}};
  const pd::Span joined[] = {{0, kPage}, {kPage, 3 * kPage}, {3 * kPage, 4 * kPage}};
  p = pd::pack(joined, chained, 1,
               [](usize index) { return std::optional(pd::Size{(index == 1 ? 2 : 1) * kPage, kPage, 0}); });
  REQUIRE(p.ones.size() == 3);
  // B (the largest) at 0, A over it, C not over A.
  CHECK(p.ones[1].offset == 0 && p.ones[0].offset == 0 && p.ones[2].offset == kPage);
  CHECK((pd::under(pages, kPage + 5, 3 * kPage) == std::pair<usize, usize>{1, 3}));
  CHECK((pd::under(pages, 6 * kPage, 9 * kPage) == std::pair<usize, usize>{6, 6}));
}

namespace {

constexpr u64 next_multiple_of(u64 v, u64 of) { return (v + of - 1) / of * of; }

using PagesOf = std::vector<std::vector<std::array<usize, 2>>>;

// H_0: shares_of and place_all as they were at 80fb34e (a tree of pages, and
// for each member each end against everything placed: O(n^3)), kept here as
// the oracle the reference placer is held to.
std::vector<bool> oracle_shares(const PagesOf& pages_of) {
  const usize n = pages_of.size();
  std::map<std::array<usize, 2>, std::vector<usize>> by_page;
  for (usize i = 0; i < n; ++i)
    for (const auto& page : pages_of[i]) by_page[page].push_back(i);
  std::vector<bool> shares(n * n, false);
  for (const auto& [page, there] : by_page)
    for (const usize i : there)
      for (const usize j : there) shares[i * n + j] = i != j;
  return shares;
}

pd::Packing oracle_place(std::vector<pd::One> ones, const std::vector<bool>& shares, usize heaps_n) {
  const usize n = ones.size();
  std::vector<usize> order(n);
  for (usize i = 0; i < n; ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](usize a, usize b) { return ones[a].size > ones[b].size; });
  struct Taken {
    u64 from, to;
    usize one;
  };
  std::vector<std::vector<Taken>> placed(heaps_n);
  std::vector<std::vector<u64>> ends(heaps_n, std::vector<u64>{0});
  for (const usize i : order) {
    pd::One& one = ones[i];
    std::vector<Taken>& there = placed[one.heap];
    u64 at = 0;
    for (const u64 end : ends[one.heap]) {
      const u64 candidate = next_multiple_of(end, one.alignment);
      if (std::all_of(there.begin(), there.end(), [&](const Taken& t) {
            return t.to <= candidate || t.from >= candidate + one.size || shares[i * n + t.one];
          })) {
        at = candidate;
        break;
      }
    }
    one.offset = at;
    there.push_back(Taken{at, at + one.size, i});
    const u64 end = at + one.size;
    std::vector<u64>& sorted = ends[one.heap];
    const auto spot = std::lower_bound(sorted.begin(), sorted.end(), end);
    if (spot == sorted.end() || *spot != end) sorted.insert(spot, end);
  }
  pd::Packing out;
  for (const std::vector<Taken>& there : placed) {
    u64 top = 0, alignment = 0;
    for (const Taken& t : there) {
      top = std::max(top, t.to);
      alignment = std::max(alignment, ones[t.one].alignment);
    }
    if (there.empty()) alignment = kPage;
    top = next_multiple_of(std::max<u64>(top, kPage), kPage);
    out.heaps.emplace_back(next_multiple_of(top, alignment), alignment);
  }
  out.ones = std::move(ones);
  return out;
}

struct SplitMix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
    return z ^ (z >> 31);
  }
  u64 below(u64 n) { return next() % n; }
};

struct Instance {
  std::vector<pd::One> ones;
  PagesOf pages_of;
  usize heaps_n = 1;
};

// As refdiff's gpu-poolheap cases: a few members on few physical pages, odd
// sizes and alignments, one heap or three.
Instance small_case(u64 seed) {
  SplitMix m{seed};
  Instance c;
  c.heaps_n = m.below(2) == 0 ? 1 : 3;
  const usize n = 1 + m.below(14);
  const usize physical = 3 + m.below(24);
  for (usize i = 0; i < n; ++i) {
    u64 size = 0;
    switch (m.below(3)) {
      case 0:
        size = (1 + m.below(8)) * kPage;
        break;
      case 1:
        size = (1 + m.below(40)) * 4096;
        break;
      default:
        size = 1 + m.below(2'000'000);
        break;
    }
    c.ones.push_back(pd::One{i, size, u64{kPage} << m.below(3), c.heaps_n == 1 ? 0 : m.below(3), 0});
    auto& mine = c.pages_of.emplace_back();
    for (usize p = 0, k = 1 + m.below(6); p < k; ++p) mine.push_back({m.below(physical), 0x77});
  }
  return c;
}

// A frame's render graph as the title lays it out: `n` resources living over
// spans of `passes` passes, given physical pages by the title so that two
// whose passes overlap share none (pages free at a resource's first pass go
// to it, lowest first, the rest are new). The host copies' sizes differ from
// the title's (other tiling), and about one in ten (MSAA) is on 4 MiB.
Instance render_graph(u64 seed, usize n, usize passes) {
  SplitMix m{seed};
  struct Life {
    usize first, last, pages;
  };
  static constexpr usize kPages[] = {1, 2, 4, 8, 16, 16, 32, 32, 64, 128, 130, 256};
  std::vector<Life> lives(n);
  for (Life& l : lives) {
    l.first = m.below(passes);
    const usize span = 1 + (m.below(4) == 0 ? m.below(passes / 2) : m.below(passes / 8 + 1));
    l.last = std::min(passes - 1, l.first + span);
    l.pages = kPages[m.below(std::size(kPages))];
  }
  std::vector<usize> by_first(n);
  for (usize i = 0; i < n; ++i) by_first[i] = i;
  std::stable_sort(by_first.begin(), by_first.end(), [&](usize a, usize b) { return lives[a].first < lives[b].first; });
  // Each physical page: the pass after which it is free again.
  std::vector<usize> free_after;
  Instance c;
  c.pages_of.resize(n);
  for (const usize i : by_first) {
    const Life& l = lives[i];
    for (usize p = 0; p < free_after.size() && c.pages_of[i].size() < l.pages; ++p)
      if (free_after[p] < l.first) {
        free_after[p] = l.last;
        c.pages_of[i].push_back({p, 0x77});
      }
    while (c.pages_of[i].size() < l.pages) {
      c.pages_of[i].push_back({free_after.size(), 0x77});
      free_after.push_back(l.last);
    }
  }
  static constexpr u64 kScale[] = {3, 4, 4, 4, 5};  // quarters
  for (usize i = 0; i < n; ++i) {
    const u64 size = next_multiple_of(lives[i].pages * kPage * kScale[m.below(std::size(kScale))] / 4, kPage);
    const u64 alignment = m.below(10) == 0 ? u64{4} << 20 : kPage;
    c.ones.push_back(pd::One{i, size, alignment, 0, 0});
  }
  return c;
}

// A densely overlapping frame trace: most resources span half to nearly the
// whole frame (long-lived G-buffer, shadow and history targets with shorter
// transient passes weaving around them), so ~75-85% of resource pairs conflict
// simultaneously while preserving real aliasing structure.
Instance dense_render_graph(u64 seed, usize n, usize passes) {
  SplitMix m{seed};
  struct Life {
    usize first, last, pages;
  };
  static constexpr usize kPages[] = {1, 2, 4, 8, 16, 16, 32, 32, 64, 128, 130, 256};
  std::vector<Life> lives(n);
  for (Life& l : lives) {
    const u64 bucket = m.below(20);
    usize span = 1;
    if (bucket < 11) {
      // 55% long-lived: 50%..95% of the frame.
      const usize lo = std::max<usize>(1, passes / 2);
      const usize hi = std::max<usize>(lo + 1, passes - passes / 20);
      span = lo + m.below(hi - lo);
    } else if (bucket < 17) {
      // 30% medium-lived: 25%..55% of the frame.
      const usize lo = std::max<usize>(1, passes / 4);
      const usize hi = std::max<usize>(lo + 1, passes / 2 + passes / 20);
      span = lo + m.below(hi - lo);
    } else {
      // 15% short-lived: 1..25% of the frame.
      span = 1 + m.below(std::max<usize>(1, passes / 4));
    }
    if (span >= passes) span = passes - 1;
    l.first = m.below(passes - span);
    l.last = l.first + span;
    l.pages = kPages[m.below(std::size(kPages))];
  }
  std::vector<usize> by_first(n);
  for (usize i = 0; i < n; ++i) by_first[i] = i;
  std::stable_sort(by_first.begin(), by_first.end(), [&](usize a, usize b) { return lives[a].first < lives[b].first; });
  std::vector<usize> free_after;
  Instance c;
  c.pages_of.resize(n);
  for (const usize i : by_first) {
    const Life& l = lives[i];
    for (usize p = 0; p < free_after.size() && c.pages_of[i].size() < l.pages; ++p)
      if (free_after[p] < l.first) {
        free_after[p] = l.last;
        c.pages_of[i].push_back({p, 0x77});
      }
    while (c.pages_of[i].size() < l.pages) {
      c.pages_of[i].push_back({free_after.size(), 0x77});
      free_after.push_back(l.last);
    }
  }
  static constexpr u64 kScale[] = {3, 4, 4, 4, 5};  // quarters
  for (usize i = 0; i < n; ++i) {
    const u64 size = next_multiple_of(lives[i].pages * kPage * kScale[m.below(std::size(kScale))] / 4, kPage);
    const u64 alignment = m.below(10) == 0 ? u64{4} << 20 : kPage;
    c.ones.push_back(pd::One{i, size, alignment, 0, 0});
  }
  return c;
}

// A densely overlapping multi-wave render-target trace: large targets (1-16 MiB,
// 10% 4 MiB MSAA alignment) spanning 25%-65% of a compact 24-pass frame, creating
// both high simultaneous lifetime overlap AND heavy physical-page reuse across waves.
Instance dense_wave_graph(u64 seed, usize n, usize passes) {
  SplitMix m{seed};
  struct Life {
    usize first, last, pages;
  };
  static constexpr usize kPages[] = {16, 32, 32, 64, 64, 128, 128, 256};
  std::vector<Life> lives(n);
  for (Life& l : lives) {
    const usize lo = std::max<usize>(1, passes / 4);
    const usize hi = std::max<usize>(lo + 1, passes * 2 / 3);
    usize span = lo + m.below(hi - lo);
    if (span >= passes) span = passes - 1;
    l.first = m.below(passes - span);
    l.last = l.first + span;
    l.pages = kPages[m.below(std::size(kPages))];
  }
  std::vector<usize> by_first(n);
  for (usize i = 0; i < n; ++i) by_first[i] = i;
  std::stable_sort(by_first.begin(), by_first.end(), [&](usize a, usize b) { return lives[a].first < lives[b].first; });
  std::vector<usize> free_after;
  Instance c;
  c.pages_of.resize(n);
  for (const usize i : by_first) {
    const Life& l = lives[i];
    for (usize p = 0; p < free_after.size() && c.pages_of[i].size() < l.pages; ++p)
      if (free_after[p] < l.first) {
        free_after[p] = l.last;
        c.pages_of[i].push_back({p, 0x77});
      }
    while (c.pages_of[i].size() < l.pages) {
      c.pages_of[i].push_back({free_after.size(), 0x77});
      free_after.push_back(l.last);
    }
  }
  static constexpr u64 kScale[] = {3, 4, 4, 4, 5};  // quarters
  for (usize i = 0; i < n; ++i) {
    const u64 size = next_multiple_of(lives[i].pages * kPage * kScale[m.below(std::size(kScale))] / 4, kPage);
    const u64 alignment = m.below(10) == 0 ? u64{4} << 20 : kPage;
    c.ones.push_back(pd::One{i, size, alignment, 0, 0});
  }
  return c;
}

double conflict_pct(const pd::BitMatrix& shares) {
  const usize n = shares.size();
  if (n < 2) return 0.0;
  u64 conflicts = 0;
  for (usize a = 0; a < n; ++a)
    for (usize b = a + 1; b < n; ++b)
      if (!shares.test(a, b)) ++conflicts;
  const u64 pairs = static_cast<u64>(n) * static_cast<u64>(n - 1) / 2;
  return 100.0 * static_cast<double>(conflicts) / static_cast<double>(pairs);
}

// Every member on its alignment and inside its heap, and none overlapping one
// it shares no page with.
bool sound(const pd::Packing& p, const pd::BitMatrix& shares) {
  for (usize a = 0; a < p.ones.size(); ++a) {
    const pd::One& x = p.ones[a];
    if (x.offset % x.alignment != 0 || x.offset + x.size > p.heaps[x.heap].first) return false;
    if (p.heaps[x.heap].first % p.heaps[x.heap].second != 0) return false;
    for (usize b = a + 1; b < p.ones.size(); ++b) {
      const pd::One& y = p.ones[b];
      if (x.heap == y.heap && !shares.test(a, b) && x.offset < y.offset + y.size && y.offset < x.offset + x.size)
        return false;
    }
  }
  return true;
}

bool same_packing(const pd::Packing& a, const pd::Packing& b) {
  if (a.heaps != b.heaps || a.ones.size() != b.ones.size()) return false;
  for (usize i = 0; i < a.ones.size(); ++i) {
    const pd::One &x = a.ones[i], &y = b.ones[i];
    if (x.index != y.index || x.size != y.size || x.alignment != y.alignment || x.heap != y.heap ||
        x.offset != y.offset)
      return false;
  }
  return true;
}

bool same_bits(const pd::BitMatrix& m, const std::vector<bool>& v) {
  const usize n = m.size();
  if (v.size() != n * n) return false;
  for (usize i = 0; i < n; ++i)
    for (usize j = 0; j < n; ++j)
      if (m.test(i, j) != v[i * n + j]) return false;
  return true;
}

u64 total(const pd::Packing& p) {
  u64 t = 0;
  for (const auto& h : p.heaps) t += h.first;
  return t;
}

// One instance through H_0, the reference placer and the portfolio: what each
// packs, and whether it holds.
struct Outcome {
  bool shares_same = false, reference_same = false, min_sound = false, min_not_more = false;
  u64 base = 0, opt = 0, bound = 0;
};
Outcome run(const Instance& c) {
  Outcome o;
  const std::vector<bool> old_shares = oracle_shares(c.pages_of);
  const pd::BitMatrix shares = pd::shares_of(c.pages_of);
  o.shares_same = same_bits(shares, old_shares);
  const pd::Packing h0 = oracle_place(c.ones, old_shares, c.heaps_n);
  const pd::Packing ref = pd::place_all(pd::Sharing{c.ones, shares}, c.heaps_n);
  const pd::Packing min = pd::place_min(pd::Sharing{c.ones, shares}, c.heaps_n);
  o.reference_same = same_packing(h0, ref);
  o.min_sound = sound(min, shares) && min.ones.size() == h0.ones.size();
  o.min_not_more = min.heaps.size() == h0.heaps.size();
  for (usize h = 0; h < h0.heaps.size() && o.min_not_more; ++h)
    o.min_not_more = min.heaps[h].first <= h0.heaps[h].first && min.heaps[h].second == h0.heaps[h].second;
  o.base = total(h0);
  o.opt = total(min);
  for (const u64 b : min.bounds) o.bound += b;
  return o;
}

}  // namespace

// The reference placer (O(n^2)) and shares_of (sorted runs into rows of bits)
// give H_0's layout to the byte; the portfolio's layouts hold (aligned, inside
// the heap, nothing overlapping what it shares no page with) and never take
// more bytes a heap.
TEST(gpu_poolheap_reference_matches_the_old_placer_and_the_portfolio_never_packs_more) {
  usize better = 0;
  for (u64 seed = 1; seed <= 400; ++seed) {
    const Outcome o = run(small_case(seed));
    CHECK(o.shares_same && o.reference_same && o.min_sound && o.min_not_more);
    better += o.opt < o.base ? 1 : 0;
  }
  for (u64 seed = 1; seed <= 20; ++seed) {
    const Outcome o = run(render_graph(seed * 7919, 40 + seed * 8, 60 + seed * 4));
    CHECK(o.shares_same && o.reference_same && o.min_sound && o.min_not_more);
    CHECK(o.opt >= o.bound);
    better += o.opt < o.base ? 1 : 0;
  }
  const Outcome big = run(render_graph(641, 641, 220));
  CHECK(big.shares_same && big.reference_same && big.min_sound && big.min_not_more && big.opt >= big.bound);
  better += big.opt < big.base ? 1 : 0;
  for (u64 seed = 1; seed <= 4; ++seed) {
    const Instance dense = dense_render_graph(0xde15e000 + seed, seed <= 2 ? 256 : 641, 100);
    const Outcome o = run(dense);
    CHECK(o.shares_same && o.reference_same && o.min_sound && o.min_not_more && o.opt >= o.bound);
    better += o.opt < o.base ? 1 : 0;
  }
  for (u64 seed = 1; seed <= 2; ++seed) {
    const Instance wave = dense_wave_graph(0x7a7e0000 + seed, seed == 1 ? 256 : 641, 24);
    const Outcome o = run(wave);
    CHECK(o.shares_same && o.reference_same && o.min_sound && o.min_not_more && o.opt >= o.bound);
    better += o.opt < o.base ? 1 : 0;
  }
  std::printf("  (portfolio smaller than the reference in %zu of 427 cases)\n", better);
}

// The five members of poolheap_win.cpp's compile-time proof, through
// place_min: the reference's 36 MiB, the portfolio's 30, the bound's 30.
TEST(gpu_poolheap_portfolio_reaches_the_bound_the_reference_misses) {
  constexpr u64 kMiB = u64{1} << 20;
  pd::Sharing s;
  const u64 sizes[] = {10, 10, 10, 16, 14};
  for (usize i = 0; i < 5; ++i) s.ones.push_back(pd::One{i, sizes[i] * kMiB, kPage, 0, 0});
  s.shares = pd::BitMatrix(5);
  const std::pair<usize, usize> apart[] = {{0, 1}, {0, 2}, {1, 2}, {3, 4}, {0, 3}};
  for (usize a = 0; a < 5; ++a)
    for (usize b = 0; b < 5; ++b)
      if (a != b &&
          std::find(std::begin(apart), std::end(apart), std::pair(std::min(a, b), std::max(a, b))) == std::end(apart))
        s.shares.set(a, b);
  const pd::Packing ref = pd::place_all(s, 1);
  const pd::Packing min = pd::place_min(s, 1);
  CHECK(ref.heaps[0].first == 36 * kMiB);
  CHECK(min.heaps[0].first == 30 * kMiB && min.bounds.size() == 1 && min.bounds[0] == 30 * kMiB);
  CHECK(sound(min, s.shares) && sound(ref, s.shares));
  // The reference's own layout (H_0's offsets) for it.
  std::vector<bool> shares(25, false);
  for (usize a = 0; a < 5; ++a)
    for (usize b = 0; b < 5; ++b) shares[a * 5 + b] = s.shares.test(a, b);
  CHECK(same_packing(oracle_place(s.ones, shares, 1), ref));
}

// LARP_POOLHEAP_BENCH=1: H_0, the reference placer and the portfolio timed on
// 20 render graphs, 10 pools of 641 members, 10 densely overlapping traces
// (5 mid-size + 5 641-member), and 5 dense multi-wave aliasing traces (each
// instance counterbalanced A B C C B A, plus placement-only ref vs smallest).
TEST(gpu_poolheap_bench) {
  const char* const on = std::getenv("LARP_POOLHEAP_BENCH");
  if (on == nullptr || std::strcmp(on, "1") != 0) return;
  using Clock = std::chrono::steady_clock;
  const auto ms = [](Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
  std::printf(
      "  case n conflict_pct base_bytes opt_bytes clique_LB_bytes base_ms ref_ms opt_ms ref_place_ms opt_place_ms ok\n");
  for (usize k = 0; k < 45; ++k) {
    const char* tag = "rg";
    Instance c;
    if (k < 20) {
      tag = "rg";
      c = render_graph(0xbeef0000 + k, 40 + k * 10, 60 + k * 5);
    } else if (k < 30) {
      tag = "pool";
      c = render_graph(0x5eed0000 + k, 641, 220);
    } else if (k < 35) {
      tag = "dense";
      c = dense_render_graph(0xde150000 + k, 160 + (k - 30) * 40, 80);
    } else if (k < 40) {
      tag = "densepool";
      c = dense_render_graph(0xde150000 + k, 641, 120);
    } else {
      static constexpr usize kWaveN[] = {256, 384, 512, 641, 641};
      tag = "densewave";
      c = dense_wave_graph(0x7a7e0000 + k, kWaveN[k - 40], 24);
    }
    const pd::BitMatrix shares = pd::shares_of(c.pages_of);
    const double density = conflict_pct(shares);
    const Outcome o = run(c);
    std::array<double, 5> samples[3]{};
    for (usize r = 0; r < 5; ++r) {
      double pair[3] = {0, 0, 0};
      for (const int which : {0, 1, 2, 2, 1, 0}) {
        const Clock::time_point start = Clock::now();
        u64 sink = 0;
        if (which == 0) sink = total(oracle_place(c.ones, oracle_shares(c.pages_of), c.heaps_n));
        if (which == 1) sink = total(pd::place_all(pd::Sharing{c.ones, pd::shares_of(c.pages_of)}, c.heaps_n));
        if (which == 2) sink = total(pd::place_min(pd::Sharing{c.ones, pd::shares_of(c.pages_of)}, c.heaps_n));
        pair[which] += ms(Clock::now() - start) / 2;
        CHECK(sink != 0);
      }
      for (int w = 0; w < 3; ++w) samples[w][r] = pair[w];
    }
    // Placement-only timing (precomputed Sharing, counterbalanced ABBA).
    std::array<double, 5> place_samples[2]{};
    for (usize r = 0; r < 5; ++r) {
      double pair[2] = {0, 0};
      for (const int which : {0, 1, 1, 0}) {
        pd::Sharing s{c.ones, shares};
        const Clock::time_point start = Clock::now();
        const u64 sink = which == 0 ? total(pd::place_all(std::move(s), c.heaps_n))
                                    : total(pd::place_min(std::move(s), c.heaps_n));
        pair[which] += ms(Clock::now() - start) / 2;
        CHECK(sink != 0);
      }
      for (int w = 0; w < 2; ++w) place_samples[w][r] = pair[w];
    }
    for (int w = 0; w < 3; ++w) std::sort(samples[w].begin(), samples[w].end());
    for (int w = 0; w < 2; ++w) std::sort(place_samples[w].begin(), place_samples[w].end());
    std::printf("  %s%02zu %zu %.1f %llu %llu %llu %.3f %.3f %.3f %.3f %.3f %d\n", tag, k, c.ones.size(), density,
                static_cast<unsigned long long>(o.base), static_cast<unsigned long long>(o.opt),
                static_cast<unsigned long long>(o.bound), samples[0][2], samples[1][2], samples[2][2],
                place_samples[0][2], place_samples[1][2],
                o.shares_same && o.reference_same && o.min_sound && o.min_not_more ? 1 : 0);
    CHECK(o.shares_same && o.reference_same && o.min_sound && o.min_not_more);
  }
}

// On the host's device: the pool's members placed in heaps of the layout's.
TEST(gpu_poolheap_places_the_pools_host_copies_in_its_heaps) {
  const ph::PoolheapHooks before = ph::poolheap_hooks();
  pd::reset();
  g_pool = false;
  ph::set_poolheap_hooks(pool_hooks());
  const D3D12_RESOURCE_DESC target = target_desc(256, 256);
  // Outside the pool: no member, no place.
  ph::member(1, kPool, kPool + 4 * kPage, target, {});
  CHECK(!ph::texture(kPool, target).has_value());
  if (!host_device()) {
    std::printf("  (no host D3D12 device: the alias pool's heaps not tested)\n");
    ph::set_poolheap_hooks(before);
    return;
  }
  // A card with no room for a host copy each.
  const gpu::cardmem::CardmemHooks card_before = gpu::cardmem::cardmem_hooks();
  gpu::cardmem::CardmemHooks card;
  card.host_initialized = [] { return true; };
  card.host_video_memory = [](std::array<u64, 4>* out) {
    *out = {u64{4} << 30, 0, 0, 0};
    return true;
  };
  gpu::cardmem::set_cardmem_hooks(card);
  gpu::cardmem::detail::reset();
  if (!gpu::cardmem::share_pool()) {
    std::printf("  (LARP_ALIAS_SHARE says no sharing: the alias pool's heaps not tested)\n");
  } else {
    g_pool = true;
    g_busy = false;
    g_placement = 1;
    g_named = 0;
    g_pages.clear();
    // Two targets on the same four physical pages, a third on its own, and a
    // buffer.
    for (usize i = 0; i < 4; ++i) g_pages.push_back({kPool + i * kPage, {i + 1, 0}});
    for (usize i = 0; i < 4; ++i) g_pages.push_back({kPool + (4 + i) * kPage, {i + 1, 0}});
    for (usize i = 0; i < 4; ++i) g_pages.push_back({kPool + (8 + i) * kPage, {i + 9, 0}});
    for (usize i = 0; i < 2; ++i) g_pages.push_back({kPool + (16 + i) * kPage, {i + 20, 0}});
    const u32 casts[] = {static_cast<u32>(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)};
    ph::member(1, kPool, kPool + 4 * kPage, target, casts);
    ph::member(2, kPool + 4 * kPage, kPool + 8 * kPage, target, {});
    ph::member(3, kPool + 8 * kPage, kPool + 12 * kPage, target, {});
    D3D12_RESOURCE_DESC buffer;
    ph::buffer_desc(2 * kPage, &buffer);
    CHECK(buffer.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && buffer.Width == 2 * kPage &&
          buffer.Flags == D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    ph::member(4, kPool + 16 * kPage, kPool + 18 * kPage, buffer, {});
    // One with no pages under it.
    ph::member(5, kPool + 24 * kPage, kPool + 25 * kPage, target, {});
    const auto a = ph::texture(kPool, target);
    const auto b = ph::texture(kPool + 4 * kPage, target);
    const auto c = ph::texture(kPool + 8 * kPage, target);
    const auto d = ph::buffer(kPool + 16 * kPage, 2 * kPage);
    REQUIRE(a.has_value() && b.has_value() && c.has_value() && d.has_value());
    CHECK(a->heap == b->heap && a->heap == c->heap && a->offset == b->offset && c->offset != a->offset);
    const u64 takes = g_device->GetResourceAllocationInfo(0, 1, &target).SizeInBytes;
    CHECK(c->offset >= a->offset + takes || c->offset + takes <= a->offset);
    auto counts = pd::counts();
    CHECK(counts[pd::kLaidOut] == 1 && counts[pd::kPlacedTextures] == 3 && counts[pd::kPlacedBuffers] == 1);
    const auto last = pd::last();
    CHECK(last[0] == 4 && last[1] >= 3 * takes + 2 * kPage && last[2] < last[1] && last[2] >= 2 * takes + 2 * kPage);
    CHECK(g_named >= 1);
    // The member with no pages, one made after the layout, and a description
    // that is not the one laid out: memory of their own.
    CHECK(!ph::texture(kPool + 24 * kPage, target).has_value());
    ph::member(6, kPool + 12 * kPage, kPool + 16 * kPage, target, {});
    CHECK(!ph::texture(kPool + 12 * kPage, target).has_value());
    CHECK(!ph::texture(kPool, target_desc(128, 128)).has_value());
    CHECK(!ph::buffer(kPool + 16 * kPage, kPage).has_value());
    counts = pd::counts();
    CHECK(counts[pd::kLate] == 2 && counts[pd::kUnlike] == 2 && counts[pd::kLaidOut] == 1);
    // A texture placed there holds its heap.
    ID3D12Resource* placed = nullptr;
    CHECK(SUCCEEDED(g_device->CreatePlacedResource(a->heap, a->offset, &target, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                                   nullptr, __uuidof(ID3D12Resource),
                                                   reinterpret_cast<void**>(&placed))));
    if (placed != nullptr) {
      CHECK(ph::hold(placed, a->heap));
      placed->Release();
    }
    ph::refused();
    CHECK(pd::counts()[pd::kRefused] == 1);
    // The title places the pool again: a new layout, once the pages can be asked.
    g_placement = 2;
    g_busy = true;
    CHECK(!ph::texture(kPool, target).has_value());
    CHECK(pd::counts()[pd::kBusy] == 1);
    g_busy = false;
    // An object gone is no member: the layout has the other one made at its address.
    ph::gone(99, kPool);
    ph::gone(6, kPool + 12 * kPage);
    const auto again = ph::texture(kPool, target);
    CHECK(again.has_value() && pd::counts()[pd::kLaidOut] == 2 && pd::last()[0] == 4);
    if (again) again->heap->Release();
    for (const auto& held : {a, b, c, d}) held->heap->Release();

    // install() puts the pool behind the resources' table.
    const gpu::resource::ResourceHooks resource_before = gpu::resource::resource_hooks();
    ph::install();
    const gpu::resource::ResourceHooks r = gpu::resource::resource_hooks();
    gpu::resource::ResourceDesc rd{};
    std::memcpy(&rd, &target, sizeof rd);
    ID3D12Heap* heap = nullptr;
    u64 offset = ~u64{0};
    CHECK(r.poolheap_texture(kPool + 4 * kPage, &rd, &heap, &offset) && heap != nullptr && offset != ~u64{0});
    if (heap != nullptr) heap->Release();
    r.poolheap_gone(4, kPool + 16 * kPage);
    r.poolheap_member(7, kPool + 16 * kPage, kPool + 18 * kPage, nullptr, 2 * kPage, {});
    g_placement = 3;
    const auto e = ph::buffer(kPool + 16 * kPage, 2 * kPage);
    CHECK(e.has_value());
    if (e) e->heap->Release();
    r.poolheap_refused();
    CHECK(pd::counts()[pd::kRefused] == 2);
    gpu::resource::set_resource_hooks(resource_before);
  }
  g_pool = false;
  pd::reset();
  gpu::cardmem::set_cardmem_hooks(card_before);
  gpu::cardmem::detail::reset();
  ph::set_poolheap_hooks(before);
}
