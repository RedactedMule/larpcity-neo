// Per-poll state for the optional shortcuts in controls.ini. The state belongs
// to the mouse pad, so each poll advances it just once even with multiple pads.
#pragma once

#include <optional>
#include <span>

#include "larp/hle/modules/gameinput/controls.h"

namespace larp::hle::gameinput::mouse::detail {

struct ActionContext {
  bool menu = false;
  bool map = false;
  bool radial = false;
  bool on_foot = false;
  bool lmb_melee = false;
  std::optional<u32> equipped;
};

struct ZoomState {
  u32 button = 0;
  u32 taps_left = 0;
  u64 until = 0, limit = 0, resume = 0;

  u32 step(const controls::Actions& cfg, i32 delta, u64 ms) noexcept;
};

struct ActionState {
  bool back_down = false, back_in_menu = false, map_down = false;
  std::optional<u64> confirm_at, camera_since, grab_since, reload_since;
  ZoomState zoom;

  void apply(const controls::Keys& cfg, std::span<const KeyState> keys, u32 mb, i32 wheel, u64 ms,
             const ActionContext& context, PadState& pad) noexcept;
};

}  // namespace larp::hle::gameinput::mouse::detail
