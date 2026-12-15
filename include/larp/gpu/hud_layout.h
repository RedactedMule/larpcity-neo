// Experimental minimap placement and scale, applied before HUD composition
// (port of larp-gpu hud_layout.rs).
#pragma once

#include <cmath>
#include <optional>
#include <string_view>
#include <utility>

#include "larp/core/base.h"

namespace larp::gpu::hud_layout {

// D3D12_VIEWPORT's layout.
struct Viewport {
  f32 top_left_x = 0, top_left_y = 0, width = 0, height = 0, min_depth = 0, max_depth = 0;
  bool operator==(const Viewport&) const = default;
};

void enable_live(std::pair<u32, u32> stage) noexcept;
[[nodiscard]] bool live() noexcept;
void set_active_virtual_size(std::pair<u32, u32> stage) noexcept;
[[nodiscard]] std::optional<std::pair<u32, u32>> active_virtual_size() noexcept;
// The settings' placement (1: at the screen's edges) and scale (0.5 to 1.5).
void ask_placement(f64 value) noexcept;
void ask_scale(f64 value) noexcept;

// LARP_EXPERIMENTAL_VIRTUAL_HUD=1: the experimental virtual HUD, read once
// for the run. Every reader of the switch asks here, so all agree.
[[nodiscard]] bool virtual_hud();

// Whether a layout other than the title's is asked for and can be applied:
// no virtual HUD, a native output chosen (dxgi::native_output), and the
// edges or a scale other than 1.
[[nodiscard]] bool active();

// Only this legacy RGBA8 target can receive the per-draw HUD layout.
// Match the resource format before the presenter selects a sampling view.
[[nodiscard]] constexpr bool draw_target(u64 width, u64 height, u64 format) noexcept {
  return width == 3840 && height == 2160 && format == 28;
}

// Virtual dimensions used for layout. A larger virtual surface makes the
// authored UI proportionally smaller when the title maps it to the output.
// The centered mode uses the 16:9 authored stage, while the edge mode spans
// the actual output aspect ratio.
[[nodiscard]] inline std::optional<std::pair<u32, u32>> virtual_size(std::pair<u32, u32> output, bool edges,
                                                                    f32 scale) noexcept {
  const auto [width, height] = output;
  if (width == 0 || height == 0 || !std::isfinite(scale) || !(scale >= 0.5f && scale <= 1.5f)) return std::nullopt;
  const f64 base_height = 2160.0 / static_cast<f64>(scale);
  const f64 base_width = edges ? base_height * static_cast<f64>(width) / static_cast<f64>(height) : base_height * 16.0 / 9.0;
  if (base_width > 16384.0 || base_height > 16384.0) return std::nullopt;
  return std::pair<u32, u32>{static_cast<u32>(std::round(base_width)), static_cast<u32>(std::round(base_height))};
}

// Whether the screen-edge layout was selected for this run.
[[nodiscard]] bool selected_edges() noexcept;
// The choices fixed for this run before title initialization.
[[nodiscard]] std::optional<std::pair<u32, u32>> selected_virtual_size(std::pair<u32, u32> output) noexcept;

// The viewport of the interface (of the minimap: `minimap`) in place of
// `original`; none where the layout is the title's.
[[nodiscard]] std::optional<Viewport> viewport(const Viewport& original, bool minimap);

namespace detail {
[[nodiscard]] bool virtual_hud_said(std::optional<std::string_view> value) noexcept;
// ask_scale's stored value.
[[nodiscard]] f32 scale_of(f64 value) noexcept;
// viewport() past its `active()` test, on the native output `output` with
// the asked placement and scale.
[[nodiscard]] std::optional<Viewport> viewport_on(const Viewport& original, bool minimap, std::pair<u32, u32> output,
                                                  bool asked_edges, f32 asked_scale) noexcept;
}  // namespace detail

}  // namespace larp::gpu::hud_layout
