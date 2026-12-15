// Where the player sits and what is in hand, and the vehicle camera's
// auto-centre, for build 1.0.2.1 (RVAs from the preferred base 0x140000000;
// the image's BLAKE3 hash is checked, and the bytes of the one call hooked).
// Port of larp-hle vehicle.rs at 06c7b857; implemented in
// src/hle/vehicle_win.cpp. The input profile selects these features.
// Unknown builds keep the ordinary button mappings.
//
// - Keyboard driving (`controls.ini` `keyboard_driving = 1`, or
//   `LARP_KEYBOARD_DRIVING=1`): in the driver's seat of a car, boat or bike
//   (not an aircraft) the move keys are the triggers. gameinput/mouse.h
//   applies it; `seat` tells it where the player sits.
// - Pilot-seat flight keys (`flight_*` in `controls.ini`): `seat`'s
//   `AircraftPilot` turns them on.
// - The equipped weapon (`lmb_melee`, `ads_sensitivity`): `is_unarmed`.
// - Vehicle camera auto-centre (`vehicle_auto_center`,
//   `LARP_VEHICLE_AUTO_CENTER`): the call to the follow camera's auto-centre
//   update is hooked; while the player is in a vehicle and the mode asks for
//   it, the camera is held where the player left it, its springs at rest.
#pragma once

#include <optional>
#include <string_view>
#include <utility>

#include "larp/core/base.h"

namespace larp::hle::vehicle {

/// Where the local player sits.
enum class Seat : u8 {
  /// On foot (or not known).
  None,
  Driver,
  AircraftPilot,
  Passenger,
};

/// Vehicle camera auto-centre (`vehicle_auto_center`).
enum class AutoCenterMode : u8 {
  /// The title's own: the camera centres behind the vehicle.
  On = 0,
  /// Free for 1.5 s after the mouse moved, then centred smoothly.
  Auto = 1,
  /// Never centred while in a vehicle.
  Off = 2,
};

/// Where the local player sits: none on foot, out of play, or when no
/// feature is on.
[[nodiscard]] Seat seat() noexcept;
/// Whether the pause menu currently owns keyboard shortcuts.
[[nodiscard]] bool pause_menu_active() noexcept;
/// Keyboard driving is on (and the build known).
[[nodiscard]] bool keyboard_driving() noexcept;
/// Whether the title's cinematic camera (or another camera director that is
/// not the gameplay one) is rendering.
[[nodiscard]] bool is_cinematic_camera_active() noexcept;
/// The local player's equipped weapon hash; nullopt out of play or on
/// another build.
[[nodiscard]] std::optional<u32> equipped_weapon_hash() noexcept;
/// true: unarmed; false: a weapon in hand; nullopt: not known, out of play.
[[nodiscard]] std::optional<bool> is_unarmed() noexcept;
/// Records live mouse motion for the `auto` mode's 1.5 s hold.
void note_mouse_motion() noexcept;
/// Whether the auto-centre call hook is installed (F8 cycles then).
[[nodiscard]] bool auto_center_hook_active() noexcept;
/// Sets the live auto-centre mode.
void set_auto_center_mode(AutoCenterMode mode) noexcept;
/// Cycles the mode live (F8: auto, off, on, auto); the new mode.
AutoCenterMode cycle_auto_center() noexcept;

/// Turns on what `controls.ini` and the environment ask for, if the image is
/// build 1.0.2.1 (`blake3_hex`).
///
/// `base` must be the mapped title image, and no title thread runs yet.
void install(std::string_view blake3_hex, uptr base);

/// The reads, on any memory laid out as the image's globals (the
/// implementation's, the tests' and refdiff's).
namespace detail {

/// The image offsets read (build 1.0.2.1).
inline constexpr usize LOCAL_PLAYER = 0x0ab5'6e38;
inline constexpr usize CAM_GAMEPLAY_DIRECTOR = 0x099f'ece8;
inline constexpr usize CAM_CINEMATIC_DIRECTOR = 0x098c'1470;
inline constexpr usize CAM_CINEMATIC_ALT_DIRECTOR = 0x098c'1478;
inline constexpr usize CAM_DOMINANT_DIRECTOR = 0x098c'14e8;
inline constexpr u64 CAM_DIR_RENDER_STATE_OFF = 0x258;
inline constexpr u64 CAM_DIR_PAUSED_OFF = 0x25e;
inline constexpr usize PED_COMP_STRIDE = 0x0abb'eecc;
inline constexpr usize PED_COMP_MAP = 0x0abb'eed8;
inline constexpr usize PED_COMP_POOLS = 0x0abb'eee8;
inline constexpr usize PED_COMP_VEH_ALT = 0x46;
inline constexpr usize PED_COMP_VEHICLE = 0x47;
inline constexpr usize PED_COMP_WEAPON = 0x4b;
inline constexpr u64 PED_WEAPON_HASH_OFF = 0x1714;
inline constexpr u32 WEAPON_UNARMED_HASH = 0xa271'9263;
inline constexpr usize PED_POOL = 0x0abb'6918;
inline constexpr usize ENTITY_POOL_PED = 0x0abb'e7d8;
inline constexpr usize GLOBAL_COMP_REGISTRY = 0x0abb'f3b0;
inline constexpr usize GLOBAL_COMP_REG_STRIDE = 0x238;
inline constexpr usize VEH_SEAT_COMP_SLOT_OFF = 0x77;
inline constexpr u8 ENTITY_TYPE_VEHICLE = 2;
inline constexpr u8 ENTITY_TYPE_PED = 3;
/// In `auto` mode the camera is free this long after the mouse moved.
inline constexpr u64 AUTO_CENTER_IDLE_DELAY_US = 1'500'000;

/// Whether the auto-centre update is bypassed under `mode`, the mouse last
/// moved at `last_move_us` (0: never), at time `now`.
[[nodiscard]] constexpr bool should_bypass_auto_center_at(AutoCenterMode mode, u64 last_move_us, u64 now) noexcept {
  switch (mode) {
    case AutoCenterMode::Off: return true;
    case AutoCenterMode::On: return false;
    case AutoCenterMode::Auto:
      return last_move_us != 0 && (now > last_move_us ? now - last_move_us : 0) < AUTO_CENTER_IDLE_DELAY_US;
  }
  return false;
}

/// The seat of the local player of the image at `base` (its globals
/// readable; every pointer followed is checked first).
[[nodiscard]] Seat seat_in(uptr base) noexcept;
/// Whether a camera director other than the gameplay one renders, and which
/// ("cinematic_1470", "cinematic_1478", "non_gameplay", "gameplay").
[[nodiscard]] std::pair<bool, std::string_view> cinematic_camera_active_in(uptr base) noexcept;
/// The local player's weapon hash (the weapon component's +0x1714).
[[nodiscard]] std::optional<u32> equipped_weapon_hash_in(uptr base) noexcept;
/// The component `comp_id` of entity `ent_idx` and its pool's element size;
/// `map` and `pools` may be any values.
[[nodiscard]] std::optional<std::pair<u64, u64>> ecs_slot_ptr_with_size(usize ent_idx, usize stride, u64 map,
                                                                       u64 pools, usize comp_id) noexcept;
/// Whether the vehicle at `veh` (any value) is a plane, helicopter or blimp.
[[nodiscard]] bool is_aircraft(u64 veh) noexcept;
/// The heading and pitch the auto-centre at `ac` follows, when its update
/// (called with `flag`) is one to bypass: flag 0, both pointers and values
/// good. Whether the mode asks for it and the player sits in a vehicle is
/// the caller's to ask first.
[[nodiscard]] std::optional<std::pair<float, float>> auto_center_followed(u64 ac, u64 flag) noexcept;
/// The auto-centre's outputs held at (h, p), its springs at rest. `ac` is a
/// live auto-centre (0x17c bytes at least).
void hold(u64 ac, float h, float p) noexcept;

}  // namespace detail

}  // namespace larp::hle::vehicle
