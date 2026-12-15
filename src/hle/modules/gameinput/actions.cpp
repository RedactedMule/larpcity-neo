#include "larp/hle/modules/gameinput/actions.h"

#include <algorithm>
#include <utility>

#include "larp/hle/modules/gameinput/mouse.h"

namespace larp::hle::gameinput::mouse::detail {

u32 ZoomState::step(const controls::Actions& cfg, i32 delta, u64 ms) noexcept {
  const u32 direction = delta > 0 ? UP : DOWN;
  if (delta != 0 && direction != button) {
    *this = {};
    button = direction;
  }
  // WHEEL_DELTA is 120. Count partial notches as one, as in ordinary scrolling.
  const i64 signed_delta = delta;
  const auto notches = static_cast<u32>(std::min<i64>(15, ((signed_delta < 0 ? -signed_delta : signed_delta) + 119) / 120));
  if (cfg.zoom_by_hold) {
    if (limit && ms >= limit) {
      // Always emit a released poll at the cap, even with a new notch at
      // exactly the old deadline. Otherwise continuous scrolling can open
      // another menu through an unbroken D-pad hold.
      until = limit = 0;
      resume = ms + 50;
      return 0;
    }
    if (ms < resume) return 0;
    if (delta != 0) {
      if (!limit) limit = ms + cfg.wheel_zoom_max_hold_ms;
      until = std::min(limit, std::max(ms, until) + notches * cfg.wheel_zoom_step_ms);
    } else if (ms >= until) {
      until = limit = 0;
    }
  } else {
    taps_left = std::min(15u, taps_left + notches * cfg.wheel_zoom_taps);
    if (taps_left && ms >= resume) {
      --taps_left;
      until = ms + 40;
      resume = ms + 90;
    }
  }
  return ms < until ? button : 0;
}

void ActionState::apply(const controls::Keys& cfg, std::span<const KeyState> keys, u32 mb, i32 wheel, u64 ms,
                        const ActionContext& context, PadState& pad) noexcept {
  const auto& a = cfg.actions;
  const auto held = [&](u8 vk) { return vk && bound_vk_held(keys, mb, vk); };
  // Consume only the key being reassigned. A second key pressing the same
  // button independently (e.g. P alongside Esc) must still reach the game.
  const auto remap = [&](u8 key, u32 replacement) {
    u32 consumed = 0;
    u32 other = 0;
    for (const auto& [vk, bit] : cfg.buttons) {
      if (vk == key) consumed |= bit;
      else if (held(vk)) other |= bit;
    }
    pad.buttons = (pad.buttons & ~(consumed & ~other)) | replacement;
  };

  const bool menu = context.menu || context.map;
  const bool playing = !menu;
  // Esc changing the menu state must not turn the same held key into Back.
  const bool back = held(a.menu_back);
  if (back && !back_down) back_in_menu = menu;
  back_down = back;
  if (back && back_in_menu) remap(a.menu_back, B);

  const bool open = held(a.map_open);
  if (open) remap(a.map_open, 0);
  if (back || context.map || (pad.buttons & (B | A | MENU))) confirm_at.reset();
  if (open && !map_down && !back && !context.map && !(pad.buttons & (B | A | MENU))) {
    if (context.menu) {
      pad.buttons |= A;
    } else {
      pad.buttons |= MENU;
      confirm_at = ms + a.map_open_delay_ms;
    }
  }
  map_down = open;
  // Do not deliver a delayed A in gameplay if the menu never opened.
  if (confirm_at && ms >= *confirm_at) {
    if (ms > *confirm_at + 1000) confirm_at.reset();
    else if (context.menu) {
      pad.buttons |= A;
      confirm_at.reset();
    }
  }

  if (!playing || !(pad.buttons & DOWN)) camera_since.reset();
  else if (!camera_since) camera_since = ms;
  const bool camera = camera_since && ms - *camera_since >= 350;
  if ((context.map || camera) && held(a.map_tags)) remap(a.map_tags, LEFT_SHOULDER);
  const bool items = context.on_foot && playing && !camera &&
                     (context.radial || (pad.buttons & LEFT_SHOULDER));
  if (items) {
    if (held(a.wheel_item_1)) remap(a.wheel_item_1, X);
    if (held(a.wheel_item_2)) remap(a.wheel_item_2, Y);
  }

  const bool foot = playing && context.on_foot && !camera && !items && !context.radial;
  if (foot && (held(a.wheel_zoom_hold) ||
               (context.equipped && std::ranges::find(a.wheel_zoom_weapons, *context.equipped) != a.wheel_zoom_weapons.end()))) {
    pad.buttons |= zoom.step(a, wheel, ms);
  } else {
    zoom = {};
    if (wheel > 0) pad.buttons |= LEFT;
    else if (wheel < 0) pad.buttons |= RIGHT;
  }

  const bool unarmed = context.equipped == vehicle::detail::WEAPON_UNARMED_HASH;
  const bool armed = foot && context.equipped && !unarmed;
  if (armed && held(a.reload_key)) {
    if (!reload_since) reload_since = ms;
    if (a.reload_raise) pad.left_trigger = 1.0f;
    remap(a.reload_key, a.reload_raise && ms - *reload_since < 100 ? 0u : a.reload_button);
  } else {
    reload_since.reset();
  }

  const bool left = (mb & BUTTON_LEFT) != 0;
  if (foot && unarmed && context.lmb_melee && a.lmb_grab_hold_ms) {
    if (left) {
      if (!grab_since) grab_since = ms;
      if (ms - *grab_since < a.lmb_grab_hold_ms) {
        if (!held(cfg.right_trigger)) pad.right_trigger = 0.0f;
      } else if (held(a.grab_action)) {
        remap(a.grab_action, X);
      }
    } else if (grab_since) {
      if (ms - *grab_since < a.lmb_grab_hold_ms) pad.buttons |= X;
      grab_since.reset();
    }
  } else {
    grab_since.reset();
  }
}

}  // namespace larp::hle::gameinput::mouse::detail
