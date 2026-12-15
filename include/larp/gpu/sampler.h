// Samplers as the host describes them, from the console's sampler description
// (CreateSamplerX), which names the hardware's sampler fields (port of
// larp-gpu sampler.rs). Immediate samplers in shader code come decoded with
// the translation.
#pragma once

#include <array>

#include "larp/core/base.h"

namespace larp::gpu::sampler {

// D3D12_SAMPLER_DESC, field for field (sampler_win.cpp checks the layout
// against d3d12.h), so this header needs no Windows headers.
struct HostDesc {
  i32 filter;
  i32 address_u, address_v, address_w;
  f32 mip_lod_bias;
  u32 max_anisotropy;
  i32 comparison_func;
  f32 border_color[4];
  f32 min_lod;
  f32 max_lod;
};
static_assert(sizeof(HostDesc) == 52);

// The console's sampler description (27 words): flags, magnification,
// minification, mip and depth filters, filter mode, three address modes,
// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias and
// threshold, comparison, border color, then tuning words. Keep the guest
// decoding independent of device capabilities for reference comparisons.
[[nodiscard]] HostDesc console(const std::array<u32, 27>& words) noexcept;

// A descriptor for CreateSampler. Apply host bounds and select anisotropic
// point mips only with D3D12_OPTIONS19.AnisoFilterWithPointMipSupported.
[[nodiscard]] HostDesc for_host(const std::array<u32, 27>& words, bool aniso_point_mip) noexcept;

}  // namespace larp::gpu::sampler
