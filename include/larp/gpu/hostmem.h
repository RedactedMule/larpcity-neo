// The memory the layer takes on the host device, by pool: what each pool
// holds now, for a log line (second) and the performance panel (port of
// larp-gpu hostmem.rs).
//
// A pool is a purpose (Pool); the maker of a resource names the pool. Each
// count says where the memory lies (Place, from the heap's properties): the
// card's own memory (heap types DEFAULT and GPU_UPLOAD, a custom heap in
// pool L1) or the PC's (UPLOAD, READBACK, the custom write-back heap).
//
// What is counted, and its bytes:
// - A committed resource (committed): a buffer's width on 64 KiB, a
//   texture's GetResourceAllocationInfo size.
// - A heap used whole by one maker (heap): its size.
// - A piece of a heap of gpu/heaps.h's (piece): the piece's length, in the
//   maker's pool; the heaps themselves (heap_of_pieces) are counted apart,
//   and what pieces do not take of them is their free space.
// - The textures the title places (gpu/texheap.h): the allocator's own
//   counts of its heaps and of the pieces taken, read when the account is
//   read; the pieces are Pool::Streamed, the rest of those heaps is free
//   space.
//
// A count ends when the host destroys the object: a private-data object of
// the resource's or the heap's, which the host releases then; no release
// path has to know of the account. The counts are atomics, read without a
// lock of the layer's (now).
//
// What is done with the account is gpu/cardmem.h; its figures end the line.
// The host device, the system's memory groups and wcdemand's figures go
// through HostmemHooks.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/heaps.h"

struct D3D12_HEAP_PROPERTIES;
struct ID3D12Device;
struct ID3D12Heap;
struct ID3D12Resource;

namespace larp::gpu::hostmem {

// What memory is for.
enum class Pool : usize {
  Streamed = 0,  // the textures the title places and streams (texheap), the kept mip textures among them
  Textures,      // the title's texture objects, their depth twins and the buffers copies between twins go through
  Copies,        // host copies of title memory (shadow)
  FedHeap,       // the title's graphics heap fed on the card (heapfeed)
  Geometry,      // the buffers streamed geometry is cut from (pieces)
  RayTracing,    // structures, scratch, the positions' pool, decoded inputs, instance arrays, counts
  Bind,          // the lists' scratch chunks and constants, indirect work, the shift table, the walks' tables
  FrameGen,      // frame generation's own textures
  Sharpen,       // the sharpening pass's copy of the upscaled picture
  Upload,        // upload and staging memory the CPU fills for the card to read
  ReadBack,      // memory the card writes for the CPU to read
  Diagnostics,   // time stamps, the pass recorder, captures
  AliasPool,     // the heaps the title's alias pool's host copies share (poolheap)
};
inline constexpr usize kPools = 13;
// Every pool, in Pool's order.
inline constexpr std::array<Pool, kPools> kAll = {
    Pool::Streamed, Pool::Textures, Pool::Copies,   Pool::FedHeap,     Pool::Geometry, Pool::RayTracing, Pool::Bind,
    Pool::FrameGen, Pool::Sharpen,  Pool::Upload,   Pool::ReadBack,    Pool::Diagnostics, Pool::AliasPool};

// Where memory lies (the card's own memory, or the PC's).
using Place = heaps::Place;

// A pool's name in the log line and on the panel (20 characters at most).
[[nodiscard]] std::string_view name(Pool pool) noexcept;

// Where a heap of type `heap_type` (D3D12_HEAP_TYPE) and pool preference
// `memory_pool` (D3D12_MEMORY_POOL) lies.
[[nodiscard]] constexpr Place place_of(i32 heap_type, i32 memory_pool) noexcept {
  // DEFAULT 1, GPU_UPLOAD 5; CUSTOM 4 in pool L1 (2).
  if (heap_type == 1 || heap_type == 5) return Place::Card;
  if (heap_type == 4 && memory_pool == 2) return Place::Card;
  return Place::Pc;
}
[[nodiscard]] Place place_of(const D3D12_HEAP_PROPERTIES& heap) noexcept;

// `resource`, made committed in a heap of `heap`'s properties, is counted
// into `pool` until the host destroys it.
void committed(Pool pool, const D3D12_HEAP_PROPERTIES& heap, ID3D12Resource* resource);
// `heap`, made for `pool` and used whole by it, is counted into it until the
// host destroys it.
void heap(Pool pool, ID3D12Heap* heap);
// A heap of gpu/heaps.h's of `bytes` was made at `place`; and released.
void heap_of_pieces(Place place, u64 bytes) noexcept;
void heap_of_pieces_gone(Place place, u64 bytes) noexcept;
// A piece of `bytes` of such a heap at `place` was taken for `pool`; and
// given back.
void piece(Pool pool, Place place, u64 bytes) noexcept;
void piece_back(Pool pool, Place place, u64 bytes) noexcept;

// The account as it stands.
struct Account {
  // Bytes by pool and place.
  std::array<std::array<u64, 2>, kPools> pools{};
  // The free space of the layer's heaps by place, and of it what is in the
  // streamed textures' heaps (on the card).
  std::array<u64, 2> free{};
  u64 streamed_free = 0;

  // What the layer took at `place`: its pools and its heaps' free space.
  [[nodiscard]] u64 total(Place place) const noexcept;
  // The pools at `place` with bytes, largest first.
  [[nodiscard]] std::vector<std::pair<Pool, u64>> largest(Place place) const;
};

// Reads the account: atomics, and the streamed textures' allocator's own
// counts (texheap::bytes).
[[nodiscard]] Account now();

// Names the title's write-combined heap's allocator (the object's address),
// for the line's reading of how full that heap is.
void title_wc_heap(usize allocator) noexcept;

// Once a second (the frame line's): writes the account's line every 30
// seconds, and at once when the card's use first passes its budget.
void second();

// The system's two memory groups: the card's own and the PC's shared with
// it, each {budget, use, available for reservation, reserved}.
using Groups = std::array<std::array<u64, 4>, 2>;
// One allocation breakdown per minute during local memory pressure, using
// the frame line's DXGI figures and a recent texture heap sample.
void report_pressure(const Groups& groups);

// wcdemand::figures: {now, most, outside, refused} and, a frame, {commits,
// commit ms, decommits, decommit ms}.
struct WcDemand {
  std::array<u64, 4> counts{};
  std::array<f64, 4> a_frame{};
};

struct HostmemHooks {
  // host::host()'s device (null: no host).
  ID3D12Device* (*host_device)() = nullptr;
  // host_if_initialized().video_memory_groups() (null or false: none).
  bool (*host_video_memory_groups)(Groups* out) = nullptr;
  // wcdemand::figures (null or false: none).
  bool (*wcdemand_figures)(WcDemand* out) = nullptr;
  // larp_core::i18n::lookup (null, or an empty answer: the English text).
  std::string_view (*i18n_lookup)(std::string_view key) = nullptr;
};
void set_hostmem_hooks(const HostmemHooks& hooks) noexcept;
[[nodiscard]] const HostmemHooks& hostmem_hooks() noexcept;

// Fills hostmem's entries of the heaps', resource's and ownedslab's hook
// tables.
void install();

namespace detail {
[[nodiscard]] constexpr bool pressure_due(const Groups& groups, u64 now_ms, u64 next_ms) noexcept {
  const auto& local = groups[0];
  return local[0] != 0 && local[1] > local[0] && now_ms >= next_ms;
}

// The account's line (hostmem.rs `line`'s text): `kept` the kept mip
// textures' bytes if sampled, `wc_heap` the title's write-combined heap as its
// allocator counts it {handed out, size, largest allocation}, `untagged` the
// objects that took no private data, `card_line` cardmem's part.
[[nodiscard]] std::string line_text(const Account& a, std::optional<u64> kept, const std::optional<Groups>& groups,
                                    bool passed, const std::optional<std::array<u64, 3>>& wc_heap,
                                    const std::optional<WcDemand>& wc_demand, u64 untagged, std::string_view card_line);
// Objects that took no private data so far.
[[nodiscard]] u64 untagged() noexcept;
}  // namespace detail

}  // namespace larp::gpu::hostmem
