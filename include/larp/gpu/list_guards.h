// The checks list.rs makes before a title's copy, clear, resolve or indirect
// execution reaches D3D12 (larp #6533): the calls D3D12 itself refuses (a
// copy of a subresource onto itself, a depth clear naming no plane, a
// resolve or an arguments range past its buffer) are skipped here, so a
// title's invalid call never reaches the host's validation or driver. Pure
// functions of the call's arguments; list_win.cpp makes the calls.
#pragma once

#include <array>
#include <optional>
#include <span>

#include "larp/core/base.h"
#include "larp/gpu/list.h"

namespace larp::gpu::list {

// The subresource index a copy location names, when it names one
// (D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, kind 0): the footprint's
// offset field holds it.
[[nodiscard]] constexpr std::optional<u32> copy_location_subresource(const CopyLocation& location) noexcept {
  if (location.kind != 0) return std::nullopt;
  return static_cast<u32>(location.footprint.offset);
}

// Whether a copy from `src_subresource` (`source_box`) to `dst_subresource`
// at (x, y, z) on one texture must be skipped: a copy of a whole
// subresource (no box) onto itself, an empty box (min >= max), or boxes that
// overlap on the same subresource.
[[nodiscard]] constexpr bool same_subresource_copy_conflicts(u32 dst_subresource, u32 src_subresource, u32 x, u32 y,
                                                             u32 z,
                                                             const std::array<u32, 6>* source_box) noexcept {
  if (dst_subresource != src_subresource) return false;
  if (source_box == nullptr) return true;
  const auto [left, top, front, right, bottom, back] = *source_box;
  if (left >= right || top >= bottom || front >= back) return true;
  // The destination's far edge is summed in 64 bits, so a destination near
  // the top of the range does not wrap.
  const auto overlaps = [](u32 src_min, u32 src_max, u32 dst_min) {
    const u64 extent = u64{src_max - src_min};
    const u64 dst_max = u64{dst_min} + extent;
    return u64{src_min} < dst_max && u64{dst_min} < u64{src_max};
  };
  return overlaps(left, right, x) && overlaps(top, bottom, y) && overlaps(front, back, z);
}

// The planes a ClearDepthStencilView names: depth (1) and stencil (2). None
// is invalid in D3D12 and clears nothing.
[[nodiscard]] constexpr std::optional<i32> dsv_clear_flags(u32 flags) noexcept {
  const i32 clear = static_cast<i32>(flags & 3);
  if (clear == 0) return std::nullopt;
  return clear;
}

// Whether `count` results of `element_bytes` each fit a ResolveQueryData
// destination buffer of `size` bytes at `offset`: the offset must be a
// multiple of 8, and the range must end inside the buffer without the sum
// wrapping.
[[nodiscard]] constexpr bool resolve_range_fits(u64 offset, u64 count, u64 element_bytes, u64 size) noexcept {
  if (offset % 8 != 0) return false;
  if (element_bytes != 0 && count > ~u64{0} / element_bytes) return false;
  const u64 total = count * element_bytes;
  if (total > ~u64{0} - offset) return false;
  return offset + total <= size;
}

// The bytes an ExecuteIndirect of `max` records of `stride` reads, for the
// signatures the host runs (one argument each: draw 16, indexed draw 20,
// dispatch, mesh dispatch and single-pass dispatch 12). A record may be
// padded but must hold its argument and stay 4-byte aligned. None for any
// other signature, a zero `max`, or a stride that fails.
[[nodiscard]] constexpr std::optional<u64> indirect_record_bytes(std::span<const std::array<u32, 4>> arguments,
                                                                 u32 stride, u32 max) noexcept {
  if (arguments.size() != 1) return std::nullopt;
  u32 minimum = 0;
  switch (arguments[0][0]) {
    case 0: minimum = 16; break;
    case 1: minimum = 20; break;
    case 2:
    case 10:
    case 105: minimum = 12; break;
    default: return std::nullopt;
  }
  if (max == 0 || stride < minimum || stride % 4 != 0) return std::nullopt;
  return u64{stride} * u64{max};
}

// The address of `bytes` at `offset` in an indirect arguments or count
// buffer of `width` bytes at `base`: None if the offset is not a multiple of
// 4, the range is empty or past the buffer, or an address wraps.
[[nodiscard]] constexpr std::optional<u64> indirect_buffer_address(u64 base, u64 width, u64 offset,
                                                                   u64 bytes) noexcept {
  if (bytes == 0 || offset % 4 != 0) return std::nullopt;
  if (offset > ~u64{0} - bytes || offset + bytes > width) return std::nullopt;
  if (offset > ~u64{0} - base) return std::nullopt;
  const u64 address = base + offset;
  if (bytes > ~u64{0} - address) return std::nullopt;
  return address;
}

}  // namespace larp::gpu::list
