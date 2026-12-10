// larp_gpu shows.rs: descriptors of destroyed objects (see shows.h).
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/shows.h"

using namespace larp;
namespace shows = larp::gpu::shows;

namespace {

constexpr usize kHeap = 0x1000;
constexpr u32 kStep = 64;
constexpr std::array<u32, 3> kEnds = {10, 20, 30};
constexpr usize kObject = 0xABC;
constexpr std::string_view kShape = "256x256x1 levels=1 format=10 flags=0x4 dimension=3, object 0xabc";

std::string g_watched;
void watch_shown(ID3D12Resource*, std::string shape) { g_watched = std::move(shape); }

usize slot(u32 index) { return kHeap + usize{index} * kStep; }

}  // namespace

TEST(gpu_shows_wrote_and_gone_marks_a_stale_descriptor) {
  shows::detail::reset();
  shows::heap(kHeap, kStep, kEnds);
  shows::detail::wrote_at(slot(2), kObject, kShape, "a draw", 5);
  CHECK(!shows::stale_any());
  CHECK(shows::detail::line_text().empty());

  shows::detail::gone_at(kObject, kShape, 7);
  CHECK(shows::stale_any());
  const std::string line = shows::detail::line_text();
  CHECK(line.find("since the start 1 objects destroyed while 1 descriptors showed them") != std::string::npos);
  CHECK(line.find("now 1") != std::string::npos);
  CHECK(line.find("1 a title slot written a draw") != std::string::npos);

  // Written again: no longer stale, counted.
  shows::detail::wrote_at(slot(2), 0, kShape, "a clear", 8);
  CHECK(!shows::stale_any());
  CHECK(shows::detail::line_text().find("1 of those written again since") != std::string::npos);
}

TEST(gpu_shows_place_names_the_three_regions) {
  shows::detail::reset();
  shows::heap(kHeap, kStep, kEnds);
  for (const u32 index : {1u, 15u, 25u}) {
    shows::detail::wrote_at(slot(index), kObject + index, kShape, "a draw", 1);
    shows::detail::gone_at(kObject + index, kShape, 2);
  }
  const std::string line = shows::detail::line_text();
  CHECK(line.find("1 a title slot written a draw") != std::string::npos);
  CHECK(line.find("1 a single slot of a list's written a draw") != std::string::npos);
  CHECK(line.find("1 a staged view's slot written a draw") != std::string::npos);
}

TEST(gpu_shows_listed_counts_a_bind_that_names_a_stale_slot) {
  shows::detail::reset();
  shows::heap(kHeap, kStep, kEnds);
  shows::detail::wrote_at(slot(3), kObject, kShape, "a draw", 5);
  shows::detail::gone_at(kObject, kShape, 7);
  const std::array<u32, 2> words = {3, 0x8000'0004u};
  shows::listed(words, [](u32 index) { return slot(index); }, [] { return std::string("test program"); });
  CHECK(shows::detail::line_text().find("1 binds whose list of slots named one") != std::string::npos);
}

TEST(gpu_shows_heap_reuse_drops_what_was_there) {
  shows::detail::reset();
  shows::heap(kHeap, kStep, kEnds);
  shows::detail::wrote_at(slot(3), kObject, kShape, "a draw", 5);
  shows::detail::gone_at(kObject, kShape, 7);
  CHECK(shows::stale_any());
  shows::heap(kHeap, kStep, kEnds);
  CHECK(!shows::stale_any());
}

TEST(gpu_shows_wrote_reads_a_real_textures_desc) {
  ID3D12Device* device = nullptr;
  const HMODULE d3d12 = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create =
      d3d12 != nullptr ? reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12CreateDevice")))
                       : nullptr;
  if (create == nullptr ||
      FAILED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&device))) ||
      device == nullptr)
    return;

  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  desc.Width = 4;
  desc.Height = 4;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  desc.SampleDesc = {1, 0};
  desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
  ID3D12Resource* texture = nullptr;
  if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                             IID_PPV_ARGS(&texture))) ||
      texture == nullptr) {
    device->Release();
    return;
  }

  shows::detail::reset();
  shows::heap(kHeap, kStep, kEnds);
  auto& hooks = gpu::host::gone_hooks();
  const auto old_watch = hooks.watch_shown;
  hooks.watch_shown = watch_shown;
  g_watched.clear();
  shows::wrote(slot(5), texture, "unit test");
  hooks.watch_shown = old_watch;
  // The object's first descriptor asks the host to watch its end, with the
  // shape built from the real GetDesc (R8G8B8A8_UNORM is 28).
  CHECK(g_watched.find("4x4x1 levels=1 format=28 flags=0x0 dimension=3") != std::string::npos);
  CHECK(!shows::stale_any());
  shows::gone(reinterpret_cast<usize>(texture), "4x4");
  CHECK(shows::stale_any());
  CHECK(shows::detail::line_text().find("written unit test") != std::string::npos);
  texture->Release();
  device->Release();
}

TEST(gpu_shows_install_fills_the_wrote_hook) {
  shows::install();
  const auto wrote = gpu::present::present_hooks().shows_wrote;
  CHECK(wrote != nullptr);
  shows::detail::reset();
  wrote(slot(4), nullptr, "a null view");
  CHECK(!shows::stale_any());
}
