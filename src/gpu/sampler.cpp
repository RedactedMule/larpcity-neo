#include "larp/gpu/sampler.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <limits>

#if defined(_WIN32)
#include <d3d12.h>
#endif

namespace larp::gpu::sampler {

#if defined(_WIN32)
static_assert(sizeof(HostDesc) == sizeof(D3D12_SAMPLER_DESC));
static_assert(offsetof(HostDesc, filter) == offsetof(D3D12_SAMPLER_DESC, Filter));
static_assert(offsetof(HostDesc, address_w) == offsetof(D3D12_SAMPLER_DESC, AddressW));
static_assert(offsetof(HostDesc, max_anisotropy) == offsetof(D3D12_SAMPLER_DESC, MaxAnisotropy));
static_assert(offsetof(HostDesc, border_color) == offsetof(D3D12_SAMPLER_DESC, BorderColor));
static_assert(offsetof(HostDesc, max_lod) == offsetof(D3D12_SAMPLER_DESC, MaxLOD));
#endif

namespace {

// D3D12_MIP_LOD_BIAS_MIN and D3D12_MIP_LOD_BIAS_MAX.
constexpr f32 kBiasMin = -16.0f, kBiasMax = 15.99f;
constexpr f32 kLodLimit = std::numeric_limits<f32>::max();

// A console address mode (1 ... 5) as the host's, else clamp.
i32 address_mode(i32 mode) noexcept { return mode >= 1 && mode <= 5 ? mode : 3; }

// An LOD bound the host takes: NaN becomes `fallback`, infinities clamp.
f32 finite_lod(f32 value, f32 fallback) noexcept {
  return value != value ? fallback : std::clamp(value, -kLodLimit, kLodLimit);
}

// A border colour component the host takes: NaN becomes 0, the rest clamps to
// [0, 1].
f32 border_component(f32 value) noexcept { return value != value ? 0.0f : std::clamp(value, 0.0f, 1.0f); }

// The fields both forms share.
struct Fields {
  // Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
  u32 mag, min;
  // None 0, point 1, linear 2.
  u32 mip;
  // Plain 0, minimum 1, maximum 2.
  u32 mode;
  // Host address modes.
  u32 address[3];
  u32 anisotropy;
  // Host comparison function.
  u32 compare;
  f32 min_lod, max_lod, bias;
  f32 border[4];

  [[nodiscard]] HostDesc host() const noexcept {
    const auto linear = [](u32 f) { return u32{f == 1 || f == 3}; };
    const bool aniso = mag >= 2 || min >= 2;
    // The console compares when the instruction says so, with the sampler's
    // function; the host needs a comparison sampler for that. A sampler given
    // a real test (less ... greater-or-equal) is one; never, always and none
    // are plain samplers.
    constexpr u32 kLess = 2, kGreaterEqual = 7;
    const bool compares = compare >= kLess && compare <= kGreaterEqual;
    const u32 reduction = mode == 1 ? 2 : mode == 2 ? 3 : u32{compares};
    const u32 filter = aniso ? 0x55 : linear(min) << 4 | linear(mag) << 2 | u32{mip == 2};
    HostDesc d{};
    d.filter = static_cast<i32>(reduction << 7 | filter);
    d.address_u = static_cast<i32>(address[0]);
    d.address_v = static_cast<i32>(address[1]);
    d.address_w = static_cast<i32>(address[2]);
    d.mip_lod_bias = bias;
    d.max_anisotropy = aniso ? std::clamp<u32>(anisotropy, 1, 16) : 1;
    d.comparison_func = static_cast<i32>(std::max<u32>(compare, 1));
    std::copy_n(border, 4, d.border_color);
    d.min_lod = min_lod;
    // Without a mip filter the LOD is fixed at the supplied minimum.
    d.max_lod = mip == 0 ? min_lod : max_lod;
    return d;
  }
};

}  // namespace

HostDesc console(const std::array<u32, 27>& w) noexcept {
  const auto f = [&](usize i) { return std::bit_cast<f32>(w[i]); };
  Fields x{};
  x.mag = w[1];
  x.min = w[2];
  x.mip = w[3];
  x.mode = w[5];
  x.address[0] = w[6];
  x.address[1] = w[7];
  x.address[2] = w[8];
  x.min_lod = f(9);
  x.max_lod = f(10);
  x.bias = f(11);
  x.anisotropy = w[13];
  x.compare = w[16];
  for (usize i = 0; i < 4; ++i) x.border[i] = f(17 + i);
  return x.host();
}

HostDesc for_host(const std::array<u32, 27>& w, bool aniso_point_mip) noexcept {
  HostDesc d = console(w);
  // Preserve the decoded fallback for reserved filter and reduction modes.
  // For mip none or point, clear only the mip-linear bit. On older devices
  // the nearest legal anisotropic filter retains linear mip sampling.
  const bool point = w[3] == 0 || w[3] == 1;
  const bool known = w[1] <= 3 && w[2] <= 3 && w[5] <= 2;
  if (aniso_point_mip && point && known && (d.filter & 0x40)) d.filter &= ~1;
  d.address_u = address_mode(d.address_u);
  d.address_v = address_mode(d.address_v);
  d.address_w = address_mode(d.address_w);
  const f32 bias = d.mip_lod_bias;
  d.mip_lod_bias = bias != bias ? 0.0f : std::clamp(bias, kBiasMin, kBiasMax);
  // The decoder selects comparison reduction only for functions 2 through 7.
  if (((d.filter >> 7) & 3) != 1) d.comparison_func = 1;
  for (f32& component : d.border_color) component = border_component(component);
  d.min_lod = finite_lod(d.min_lod, 0.0f);
  d.max_lod = std::max(finite_lod(d.max_lod, d.min_lod), d.min_lod);
  return d;
}

}  // namespace larp::gpu::sampler
