// Format tables of larp-gpu resource.rs that need no host device: texel
// sizes, the host's format for the console's own, typeless families, sRGB
// and depth twins, the stand-in for targets the host will not render to,
// and the mip count of a description. (The resource objects themselves are
// gpu/resource.h.)
#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <utility>

#include "larp/core/base.h"

namespace larp::gpu::formats {

// D3D12_RESOURCE_DESC as the console lays it out.
struct ResourceDesc {
  u32 dimension;
  u64 alignment;
  u64 width;
  u32 height;
  u16 depth_or_array_size;
  u16 mip_levels;
  u32 format;
  u32 sample_count;
  u32 sample_quality;
  u32 layout;
  u32 flags;

  friend constexpr bool operator==(const ResourceDesc&, const ResourceDesc&) = default;
};
static_assert(sizeof(ResourceDesc) == 56 && offsetof(ResourceDesc, format) == 32 && offsetof(ResourceDesc, flags) == 48);

inline constexpr u32 kBuffer = 1;
inline constexpr u32 kTexture1d = 2;
inline constexpr u32 kTexture2d = 3;
inline constexpr u32 kTexture3d = 4;

// Bytes per element and the block edge (4 for block compression), by DXGI
// format number. None for 1-bit and video formats. The console adds 116/117
// (10-bit float color), 118-120 (16-bit depth with 8-bit stencil, two planes:
// 3 bytes per texel), 189 (signed 10-bit color), 190 (two 4-bit channels) and
// 191 (24/8 color).
[[nodiscard]] std::optional<std::pair<u64, u64>> element(u32 format) noexcept;

// A format as the host has it: the console's 16-bit depth with stencil (and
// its typeless views) has no PC format; the 24-bit ones stand in.
[[nodiscard]] u32 pc_format(u32 format) noexcept;

// The typeless format of a format's family (itself if it has none).
[[nodiscard]] u32 family(u32 format) noexcept;

// sRGB formats and their linear twins.
inline constexpr std::array<std::pair<u32, u32>, 3> kSrgb = {{{29, 28}, {91, 87}, {93, 88}}};
// Depth formats with their typeless family: depth textures that shaders read
// are made typeless on the host, which only allows views of typeless depth.
inline constexpr std::array<std::pair<u32, u32>, 4> kDepthFormats = {{{20, 19}, {40, 39}, {45, 44}, {55, 53}}};

// The format of a texture the host GPU renders to or writes as unordered
// access, for the title's `format`: B5G5R5A1 (86) and B4G4R4A4 (115) become
// 8-bit RGBA (28), R9G9B9E5 (67) 16-bit float RGBA (10), each only if the
// host refuses the format as both a render target and a typed UAV. Whether it
// does is asked once per format through `refuses` (host.rs's device query;
// none installed: nothing is refused).
[[nodiscard]] u32 target_format(u32 format) noexcept;
void set_refuses(bool (*refuses)(u32 format)) noexcept;

// Mip levels, the full chain for 0.
[[nodiscard]] u32 mip_count(const ResourceDesc& desc) noexcept;

}  // namespace larp::gpu::formats
