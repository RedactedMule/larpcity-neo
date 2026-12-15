// Host copies placed in shared heaps: where a copy goes, what is counted,
// and the bound on the heaps kept (ownedslab.rs's tests), then real heaps
// through the host d3d12.dll.
#include <windows.h>
#include <d3d12.h>

#include <cstdio>
#include <functional>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

#include "check.h"
#include "larp/gpu/ownedslab.h"

using namespace larp;
namespace os = larp::gpu::ownedslab;
using os::kAlign;
using os::kHeap;
using os::kLargest;
using os::kSlack;
using os::detail::fit;

namespace {

using Pair = std::pair<u64, u64>;

os::detail::Counts* fresh_counts() { return new os::detail::Counts(); }  // leaked, as the Rust's

// Places 200,000 copies of 64 KiB, the `n`th let go `life(n)` copies later
// (never for none), and checks after each that the heaps kept stay within
// twice the most copies alive so far, the slack and the heap being filled.
// The copies placed, those left to commit, and the bytes of copies alive and
// of heaps kept at the end.
std::tuple<u32, u32, u64, u64> churn(const std::function<std::optional<u32>(u32)>& life) {
  os::detail::Counts* const c = fresh_counts();
  os::detail::Slabs<u32> slabs{c, std::nullopt};
  std::map<u32, std::vector<os::Placed>> alive;
  std::vector<os::Placed> forever;
  u32 placed = 0, committed = 0;
  u64 most = 0;
  bool within = true;
  for (u32 n = 0; n < 200'000; ++n) {
    alive.erase(n);
    if (auto p = slabs.place(kAlign, [n] { return std::optional<u32>(n); })) {
      ++placed;
      if (const auto l = life(n))
        alive[n + (*l > 1 ? *l : 1)].push_back(std::move(p->placed));
      else
        forever.push_back(std::move(p->placed));
    } else {
      ++committed;
    }
    const u64 live = c->live.load(), kept = c->kept.load();
    most = most > live ? most : live;
    within = within && kept <= 2 * most + kSlack + kHeap;
  }
  CHECK(within);
  return {placed, committed, c->live.load(), c->kept.load()};
}

}  // namespace

TEST(gpu_ownedslab_copies_are_placed_one_after_another_on_64_kib) {
  CHECK(fit(0, 1) == Pair(0, kAlign));
  CHECK(fit(kAlign, 3 * kAlign) == Pair(kAlign, 4 * kAlign));
  CHECK(fit(kAlign + 1, kAlign) == Pair(2 * kAlign, 3 * kAlign));
  // A copy that does not fit asks for a new heap.
  CHECK(fit(kHeap - kAlign, kAlign) == Pair(kHeap - kAlign, kHeap));
  CHECK(!fit(kHeap - kAlign, kAlign + 1) && !fit(kHeap, 1) && !fit(~u64{0} - 1, kAlign));
  // The largest copy fits a fresh heap many times.
  CHECK(fit(0, kLargest) == Pair(0, kLargest));
}

TEST(gpu_ownedslab_copies_and_heaps_are_counted_until_let_go) {
  os::detail::Counts* const c = fresh_counts();
  os::detail::Slabs<u32> slabs{c, std::nullopt};
  bool made_again = false;
  auto a = slabs.place(1, [] { return std::optional<u32>(1); });
  auto b = slabs.place(kAlign + 1, [&] {
    made_again = true;
    return std::optional<u32>(9);
  });
  REQUIRE(a && b);
  CHECK(a->heap == 1 && a->at == 0 && b->heap == 1 && b->at == kAlign && !made_again);
  CHECK(c->live.load() == 3 * kAlign && c->kept.load() == kHeap);
  CHECK(!slabs.place(kLargest + 1, [&] {
    made_again = true;
    return std::optional<u32>(9);
  }));
  CHECK(!slabs.place(0, [] { return std::optional<u32>(9); }) && !made_again);
  a.reset();
  b.reset();
  CHECK(c->live.load() == 0);
  // The heap placed in now is still kept.
  CHECK(c->kept.load() == kHeap);
  slabs.now.reset();
  CHECK(c->kept.load() == 0);
  // A heap the host refuses: the copy is committed on its own, nothing counted.
  CHECK(!slabs.place(kAlign, [] { return std::optional<u32>(); }));
  CHECK(c->live.load() == 0 && c->kept.load() == 0);
}

// Copies let go after a few hundred others, as a frame's are: all are placed.
TEST(gpu_ownedslab_short_lived_copies_are_all_placed) {
  const auto [placed, committed, live, kept] = churn([](u32 n) { return std::optional<u32>(200 + n % 300); });
  CHECK(placed == 200'000 && committed == 0);
  // The copies of about two heaps alive at the end.
  CHECK(kept <= 3 * kHeap);
  (void)live;
}

// Lifetimes from one copy to about 100,000, spread: the heaps kept stay
// within the bound, and every copy is placed or committed.
TEST(gpu_ownedslab_staggered_lifetimes_stay_within_the_bound) {
  const auto [placed, committed, live, kept] = churn([](u32 n) { return std::optional<u32>(n * 2'654'435'761u % 100'000); });
  CHECK(placed + committed == 200'000);
  (void)live;
  (void)kept;
}

// One copy in seven kept for good pins every heap: past the bound the rest
// are committed on their own, and the heaps kept stay within it.
TEST(gpu_ownedslab_copies_kept_for_good_fall_back_to_their_own_buffers) {
  const auto [placed, committed, live, kept] =
      churn([](u32 n) { return n % 7 != 0 ? std::optional<u32>(300) : std::nullopt; });
  CHECK(placed > 0 && committed > 0);
  (void)live;
  (void)kept;
}

namespace {
ID3D12Device* g_device = nullptr;
int g_heaps_told = 0;
int g_names_asked = 0;
}  // namespace

// The process's heaps on a real device: copies share a heap of 16 MiB at
// offsets on 64 KiB, a buffer can be placed at each, and the heap goes with
// the last copy and its turn.
TEST(gpu_ownedslab_places_copies_in_heaps_the_host_makes) {
  // Changing hooks alone leaves the most recent heap available to place().
  // End its turn before releasing this test's device, including early exits.
  struct Restore {
    os::OwnedslabHooks hooks = os::ownedslab_hooks();
    Pair baseline = os::counts();
    ~Restore() {
      os::detail::release_heap_for_tests();
      CHECK(os::counts() == baseline);
      os::set_ownedslab_hooks(hooks);
      if (g_device != nullptr) g_device->Release();
      g_device = nullptr;
    }
  } restore;
  g_heaps_told = g_names_asked = 0;
  // With no host there is no heap: every copy is committed on its own.
  os::set_ownedslab_hooks({});
  CHECK(!os::place(kAlign));
  const HMODULE d3d12 = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  REQUIRE(d3d12 != nullptr);
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12CreateDevice")));
  REQUIRE(create != nullptr);
  if (FAILED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device))) ||
      g_device == nullptr) {
    std::printf("  (no host D3D12 device: heaps of host copies not tested)\n");
    return;
  }
  os::OwnedslabHooks hooks;
  hooks.host_device = [] { return g_device; };
  hooks.hostmem_heap = [](ID3D12Heap*) { ++g_heaps_told; };
  hooks.host_name = [](ID3D12Heap* heap, std::string (*name)()) {
    ++g_names_asked;
    const std::string text = name();
    CHECK(text == "host copies of memory the GPU owns");
    heap->SetName(L"host copies of memory the GPU owns");
  };
  os::set_ownedslab_hooks(hooks);
  const auto before = os::counts();
  {
    auto a = os::place(100);
    auto b = os::place(kAlign + 1);
    auto c = os::place(kLargest);
    REQUIRE(a && b && c);
    CHECK(a->heap == b->heap && b->heap == c->heap && a->heap != nullptr);
    CHECK(a->at == 0 && b->at == kAlign && c->at == 3 * kAlign);
    CHECK(g_heaps_told == 1 && g_names_asked == 1);
    CHECK(os::counts().first == before.first + 3 * kAlign + kLargest && os::counts().second == before.second + kHeap);
    const D3D12_HEAP_DESC heap = a->heap->GetDesc();
    CHECK(heap.SizeInBytes == kHeap && heap.Properties.Type == D3D12_HEAP_TYPE_DEFAULT);
    CHECK((heap.Flags & D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS) == D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS);
    // The host places a buffer at each offset.
    for (const auto* p : {&*a, &*b, &*c}) {
      D3D12_RESOURCE_DESC desc{};
      desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
      desc.Width = p == &*c ? kLargest : kAlign;
      desc.Height = 1;
      desc.DepthOrArraySize = 1;
      desc.MipLevels = 1;
      desc.SampleDesc.Count = 1;
      desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
      ID3D12Resource* buffer = nullptr;
      CHECK(SUCCEEDED(g_device->CreatePlacedResource(p->heap, p->at, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                     __uuidof(ID3D12Resource), reinterpret_cast<void**>(&buffer))));
      if (buffer != nullptr) buffer->Release();
    }
    // Too large a copy is the caller's to commit.
    CHECK(!os::place(kLargest + 1) && !os::place(0));
    // Filling the heap asks for the next one: 16 MiB less the four units placed.
    std::vector<os::Place> rest;
    for (u64 at = 3 * kAlign + kLargest; at + kLargest <= kHeap; at += kLargest) {
      auto p = os::place(kLargest);
      REQUIRE(p.has_value());
      CHECK(p->heap == a->heap && p->at == at);
      p->heap->Release();
      rest.push_back(std::move(*p));
    }
    auto next = os::place(kLargest);
    REQUIRE(next.has_value());
    CHECK(next->heap != a->heap && next->at == 0 && g_heaps_told == 2);
    CHECK(os::counts().second == before.second + 2 * kHeap);
    // The first heap goes with its last copy: the references handed out are
    // the only ones left.
    rest.clear();
    ID3D12Heap* const first = a->heap;
    b->heap->Release();
    c->heap->Release();
    b.reset();
    c.reset();
    a->placed = os::Placed();
    CHECK(os::counts().second == before.second + kHeap);
    CHECK(first->Release() == 0);
    next->heap->Release();
  }
  CHECK(os::counts().first == before.first && os::counts().second == before.second + kHeap);
}
