// Port of larp-hle vehicle.rs at 06c7b857 (see vehicle.h). Log lines keep the
// Rust's text; what it wrote into the sentence is a field here.
#include "larp/hle/vehicle.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "larp/core/log.h"
#include "larp/hle/mapmouse.h"
#include "larp/hle/modules/gameinput/controls.h"
#include "larp/hle/modules/gameinput/mouse.h"
#include "larp/hle/mousehook.h"
#include "larp/hle/runtime.h"
#include "larp/loader/callhook.h"

namespace larp::hle::vehicle {

namespace {

namespace mouse = gameinput::mouse;
using callhook::Regs;
using namespace detail;

/// The first 16 hex digits of build 1.0.2.1's BLAKE3 hash.
constexpr std::string_view BUILD_1_0_2_1 = "b99f876b74d4a77f";

constexpr usize UI_FRONTEND_ACTIVE = 0x0984'8c01;
constexpr usize USER_PAUSE = 0x0abb'e2e0;
constexpr usize MENU_PAUSE = 0x0abb'e2e1;
constexpr usize SYS_PAUSE = 0x0744'6278;

/// The follow camera's call to its auto-centre update
/// (`0x1407c5ee1: call 0x140b69900`).
constexpr usize AUTO_CENTER_CALL_SITE = 0x007c'5ee1;
constexpr usize AUTO_CENTER_UPDATE = 0x00b6'9900;

constexpr u32 INVALID_HANDLE_IDX = 0x0001'ffff;
/// The vehicle's model info (`[veh + 0x20]`): `(u8 [+0x99] & 7) == 5` is a
/// vehicle's; `u32 [+0x1dc]` its type (1 plane, 5 helicopter, 6 blimp).
constexpr u8 MODEL_TYPE_MASK = 0x07;
constexpr u8 MODEL_TYPE_VEHICLE = 5;
constexpr u64 VEH_MODEL_TYPE_OFF = 0x1dc;
constexpr u32 VEH_TYPE_AIRCRAFT_MASK = 0x62;
constexpr u32 PED_IN_VEHICLE_BIT = 0x20;

/// The image, once it is known to be build 1.0.2.1 and a feature is on (0: off).
std::atomic<uptr> g_base{0};
std::atomic<uptr> g_ac_after{0};
std::atomic<bool> g_ac_hooked{false};
std::atomic<bool> g_keyboard_driving{false};
std::atomic<u8> g_auto_center_mode{static_cast<u8>(AutoCenterMode::On)};
std::atomic<u64> g_last_mouse_move_us{0};

/// Auto-centre updates under way on this thread, bypassed.
struct AcCall {
  u64 ret;
  u64 ac;
  float h;
  float p;
};
thread_local std::vector<AcCall> t_ac_calls;

u64 now_us() noexcept {
  static const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  return static_cast<u64>(
             std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count()) +
         1;
}

template <class T>
T rd(u64 at) noexcept {
  T v;
  std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uptr>(at)), sizeof v);
  return v;
}

template <class T>
void wr(u64 at, T v) noexcept {
  std::memcpy(reinterpret_cast<void*>(static_cast<uptr>(at)), &v, sizeof v);
}

constexpr bool ptr_ok(u64 at) noexcept { return at >= 0x1'0000 && (at >> 47) == 0 && (at & 3) == 0; }
constexpr bool ptr_ok_u16(u64 at) noexcept { return at >= 0x1'0000 && (at >> 47) == 0 && (at & 1) == 0; }

constexpr AutoCenterMode mode_from_u8(u8 v) noexcept {
  switch (v) {
    case 1: return AutoCenterMode::Auto;
    case 2: return AutoCenterMode::Off;
    default: return AutoCenterMode::On;
  }
}

bool should_bypass_auto_center() noexcept {
  return should_bypass_auto_center_at(mode_from_u8(g_auto_center_mode.load(std::memory_order_relaxed)),
                                      g_last_mouse_move_us.load(std::memory_order_relaxed), now_us());
}

/// a + b * c, nullopt when it does not fit.
std::optional<u64> mul_add(u64 a, u64 b, u64 c) noexcept {
  if (c != 0 && b > ~u64{0} / c) return std::nullopt;
  const u64 product = b * c;
  if (a > ~u64{0} - product) return std::nullopt;
  return a + product;
}

std::optional<std::pair<u64, u64>> ped_comp_with_size(uptr base, u32 ped_handle, usize comp_id) noexcept {
  if ((ped_handle & 0x003e'0000) != 0x0006'0000) return std::nullopt;
  // `.data` globals of the image.
  const usize stride = rd<u32>(base + PED_COMP_STRIDE);
  const u64 map = rd<u64>(base + PED_COMP_MAP);
  const u64 pools = rd<u64>(base + PED_COMP_POOLS);
  return ecs_slot_ptr_with_size(ped_handle & INVALID_HANDLE_IDX, stride, map, pools, comp_id);
}

std::optional<u64> ped_comp(uptr base, u32 ped_handle, usize comp_id) noexcept {
  const auto found = ped_comp_with_size(base, ped_handle, comp_id);
  if (!found) return std::nullopt;
  return found->first;
}

std::optional<u64> ped_from_pool_ref(uptr base, u32 ped_ref) noexcept {
  const u32 idx = ped_ref & INVALID_HANDLE_IDX;
  if (idx == INVALID_HANDLE_IDX) return std::nullopt;
  // The ped pool (a `.data` global), its fields pointer-checked.
  u64 pool = rd<u64>(base + PED_POOL);
  if (!ptr_ok(pool)) pool = rd<u64>(base + ENTITY_POOL_PED);
  if (!ptr_ok(pool)) return std::nullopt;
  const u64 storage = rd<u64>(pool);
  const u64 elem_size = rd<u32>(pool + 0x08);
  const u64 flags_ptr = rd<u64>(pool + 0x28);
  const u32 occ_mask = rd<u32>(pool + 0x30);
  if (!ptr_ok(storage) || !ptr_ok(flags_ptr) || occ_mask == 0 || elem_size < 1 || elem_size > 0x4'0000) {
    return std::nullopt;
  }
  const u32 flag = rd<u32>(flags_ptr + u64{idx} * 4);
  if ((flag & occ_mask) != occ_mask || (flag & 0x07fe'0000) != (ped_ref & 0xfffe'0000)) return std::nullopt;
  const auto ped = mul_add(storage, idx, elem_size);
  if (!ped || !ptr_ok(*ped) || rd<u8>(*ped + 0x30) != ENTITY_TYPE_PED) return std::nullopt;
  return *ped;
}

/// `player` is a checked pointer.
std::optional<u64> vehicle_ped_is_in(uptr base, u64 player, u32 ped_handle) noexcept {
  if (rd<u8>(player + 0x30) != ENTITY_TYPE_PED) return std::nullopt;
  if (const auto comp = ped_comp(base, ped_handle, PED_COMP_VEHICLE)) {
    const u32 flags = rd<u32>(*comp + 0x10);
    const u64 veh = rd<u64>(*comp + 0x898);
    if ((flags & PED_IN_VEHICLE_BIT) != 0 && ptr_ok(veh) && rd<u8>(veh + 0x30) == ENTITY_TYPE_VEHICLE) return veh;
  }
  if (const auto comp = ped_comp(base, ped_handle, PED_COMP_VEH_ALT); comp && (rd<u8>(*comp + 0xdb2) & 1) != 0) {
    const u64 veh = rd<u64>(*comp + 0xda0);
    if (ptr_ok(veh) && rd<u8>(veh + 0x30) == ENTITY_TYPE_VEHICLE) return veh;
  }
  return std::nullopt;
}

std::optional<u64> veh_seat_comp(uptr base, u32 veh_handle) noexcept {
  if ((veh_handle & 0x003e'0000) != 0x0004'0000) return std::nullopt;
  const usize ent_idx = veh_handle & INVALID_HANDLE_IDX;
  const usize type_idx = (veh_handle >> 17) & 0x1f;
  // The registry, in the image's `.data` (32 entries).
  const uptr reg = base + GLOBAL_COMP_REGISTRY + type_idx * GLOBAL_COMP_REG_STRIDE;
  const usize stride = rd<u32>(reg + 0x14);
  const usize comp_slot = rd<u8>(reg + VEH_SEAT_COMP_SLOT_OFF);
  if (comp_slot == 0xff) return std::nullopt;
  const u64 map = rd<u64>(reg + 0x20);
  const u64 pools = rd<u64>(reg + 0x30);
  const auto found = ecs_slot_ptr_with_size(ent_idx, stride, map, pools, comp_slot);
  if (!found) return std::nullopt;
  return found->first;
}

/// `veh` is a checked vehicle.
bool is_driver_of(uptr base, u64 veh, u64 player) noexcept {
  // The vehicle's seat manager (`seat_comp + 0x40`) and its driver's ped.
  const u32 veh_handle = rd<u32>(veh + 0x9c);
  const auto seat_comp = veh_seat_comp(base, veh_handle);
  if (!seat_comp) return false;
  const u64 seat_mgr = *seat_comp + 0x40;
  const usize driver_seat = rd<u8>(seat_mgr);
  if (driver_seat > 0x0f) return false;
  const u32 ped_ref = rd<u32>(seat_mgr + 0x44 + driver_seat * 4);
  const auto ped = ped_from_pool_ref(base, ped_ref);
  return ped && *ped == player;
}

/// The title is in play: no front end, pause or map, and a local player.
bool in_play(uptr base) {
  if (mapmouse::is_map_active()) return false;
  // `.data` globals of the 1.0.2.1 image.
  return rd<u8>(base + UI_FRONTEND_ACTIVE) == 0 && rd<u8>(base + USER_PAUSE) == 0 && rd<u8>(base + MENU_PAUSE) == 0 &&
         rd<u8>(base + SYS_PAUSE) == 0 && rd<u64>(base + LOCAL_PLAYER) != 0;
}

bool director_rendering(u64 dir, u64 dominant) noexcept {
  if (!ptr_ok(dir)) return false;
  if (dir == dominant) return true;
  // `+0x258` is the director's render state (below 3: rendering or
  // blending), `+0x25e` its paused flag.
  const u32 render_state = rd<u32>(dir + CAM_DIR_RENDER_STATE_OFF);
  const u8 paused = rd<u8>(dir + CAM_DIR_PAUSED_OFF);
  return paused == 0 && render_state < 3;
}

/// A damped spring (0x1c bytes) at rest at `val`.
void reset_spring(u64 spring, float val) noexcept {
  wr<float>(spring, val);
  wr<float>(spring + 0x04, 0.0f);
  wr<float>(spring + 0x10, val);
  wr<float>(spring + 0x18, 1.0f);
}

constexpr std::string_view seat_name(Seat s) noexcept {
  switch (s) {
    case Seat::None: return "None";
    case Seat::Driver: return "Driver";
    case Seat::AircraftPilot: return "AircraftPilot";
    case Seat::Passenger: return "Passenger";
  }
  return "None";
}

/// Before the auto-centre update (rcx = auto-centre, dl = flag): when it is
/// to be bypassed, the heading and pitch it follows now are kept and its
/// return taken, so `ac_returned` can put them back.
void ac_entered(Regs* regs) {
  if (!should_bypass_auto_center() || (regs->rdx & 0xff) != 0 || !ptr_ok(regs->rcx) || seat() == Seat::None) return;
  const auto followed = auto_center_followed(regs->rcx, regs->rdx);
  if (!followed) return;
  t_ac_calls.push_back(AcCall{regs->ret, regs->rcx, followed->first, followed->second});
  regs->ret = g_ac_after.load(std::memory_order_relaxed);
}

void ac_returned(u64, u64* slot) {
  if (t_ac_calls.empty()) runtime::hook_return_lost("the vehicle camera auto-center hook (vehicle)");
  const AcCall call = t_ac_calls.back();
  t_ac_calls.pop_back();
  *slot = call.ret;
  // `ac` was checked in `ac_entered` for this call.
  hold(call.ac, call.h, call.p);
}

void install_auto_center(uptr base, AutoCenterMode mode) {
  const Result<uptr> stub = callhook::after_stub(ac_returned);
  if (!stub) {
    LARP_LOG(Warn, "vehicle", "vehicle controls: auto-center not hooked (after_stub failed)",
             log_arg("error", errc_text(stub.error().code)));
    return;
  }
  g_ac_after.store(*stub, std::memory_order_relaxed);
  // The caller's promise; `redirect_call` checks the 5 bytes are that call
  // before it writes anything.
  const Result<void> hooked =
      callhook::redirect_call(base + AUTO_CENTER_CALL_SITE, base + AUTO_CENTER_UPDATE, ac_entered);
  if (hooked) {
    g_ac_hooked.store(true, std::memory_order_release);
    LARP_LOG(Info, "vehicle", "vehicle controls: camera auto-center hook installed (F8 cycles auto/off/on)",
             log_arg("mode", gameinput::controls::auto_center_name(mode)));
  } else {
    LARP_LOG(Warn, "vehicle", "vehicle controls: auto-center call not hooked, the title's auto-center stays",
             log_arg("error", errc_text(hooked.error().code)));
  }
}

}  // namespace

namespace detail {

std::optional<std::pair<u64, u64>> ecs_slot_ptr_with_size(usize ent_idx, usize stride, u64 map, u64 pools,
                                                          usize comp_id) noexcept {
  if (ent_idx == INVALID_HANDLE_IDX || stride < 1 || stride > 512 || comp_id >= stride || !ptr_ok_u16(map) ||
      !ptr_ok(pools)) {
    return std::nullopt;
  }
  // Pointer-shaped tables, the component below the stride.
  const u16 slot = rd<u16>(map + (ent_idx * stride + comp_id) * 2);
  if (slot == 0xffff) return std::nullopt;
  const u64 pool_base = rd<u64>(pools + comp_id * 16);
  const u64 elem_size = rd<u64>(pools + comp_id * 16 + 8);
  if (!ptr_ok(pool_base) || elem_size < 1 || elem_size > 0x4'0000) return std::nullopt;
  const auto comp = mul_add(pool_base, slot, elem_size);
  if (!comp || !ptr_ok(*comp)) return std::nullopt;
  return std::pair{*comp, elem_size};
}

bool is_aircraft(u64 veh) noexcept {
  veh &= ~u64{0x0f};
  if (!ptr_ok(veh)) return false;
  // The vehicle's model info, pointer-checked.
  const u64 model_info = rd<u64>(veh + 0x20);
  if (!ptr_ok(model_info) || (rd<u8>(model_info + 0x99) & MODEL_TYPE_MASK) != MODEL_TYPE_VEHICLE) return false;
  const u32 veh_type = rd<u32>(model_info + VEH_MODEL_TYPE_OFF);
  return veh_type <= 6 && ((VEH_TYPE_AIRCRAFT_MASK >> veh_type) & 1) != 0;
}

Seat seat_in(uptr base) noexcept {
  // The image's local player, then its entity state, each pointer checked
  // before it is read through.
  const u64 player = rd<u64>(base + LOCAL_PLAYER);
  if (!ptr_ok(player)) return Seat::None;
  const u32 handle = rd<u32>(player + 0x9c);
  const auto veh = vehicle_ped_is_in(base, player, handle);
  if (!veh) return Seat::None;
  if (is_driver_of(base, *veh, player)) return is_aircraft(*veh) ? Seat::AircraftPilot : Seat::Driver;
  return Seat::Passenger;
}

std::pair<bool, std::string_view> cinematic_camera_active_in(uptr base) noexcept {
  const u64 dominant = rd<u64>(base + CAM_DOMINANT_DIRECTOR);
  const u64 gameplay = rd<u64>(base + CAM_GAMEPLAY_DIRECTOR);
  const u64 cin_a = rd<u64>(base + CAM_CINEMATIC_DIRECTOR);
  const u64 cin_b = rd<u64>(base + CAM_CINEMATIC_ALT_DIRECTOR);
  if (director_rendering(cin_a, dominant)) return {true, "cinematic_1470"};
  if (director_rendering(cin_b, dominant)) return {true, "cinematic_1478"};
  if (ptr_ok(dominant) && ptr_ok(gameplay) && dominant != gameplay) return {true, "non_gameplay"};
  return {false, "gameplay"};
}

std::optional<u32> equipped_weapon_hash_in(uptr base) noexcept {
  const u64 player = rd<u64>(base + LOCAL_PLAYER);
  if (!ptr_ok(player) || rd<u8>(player + 0x30) != ENTITY_TYPE_PED) return std::nullopt;
  const u32 ped_handle = rd<u32>(player + 0x9c);
  const auto comp = ped_comp_with_size(base, ped_handle, PED_COMP_WEAPON);
  if (!comp || comp->second < PED_WEAPON_HASH_OFF + 4) return std::nullopt;
  return rd<u32>(comp->first + PED_WEAPON_HASH_OFF);
}

std::optional<std::pair<float, float>> auto_center_followed(u64 ac, u64 flag) noexcept {
  if ((flag & 0xff) != 0 || !ptr_ok(ac)) return std::nullopt;
  // `ac + 0xd8` / `ac + 0xe0` hold pointers to the current heading and
  // pitch (the auto-centre's layout in 1.0.2.1), each checked.
  const u64 h_ptr = rd<u64>(ac + 0xd8);
  const u64 p_ptr = rd<u64>(ac + 0xe0);
  if (!ptr_ok(h_ptr) || !ptr_ok(p_ptr)) return std::nullopt;
  const float h = rd<float>(h_ptr);
  const float p = rd<float>(p_ptr);
  if (!std::isfinite(h) || !std::isfinite(p)) return std::nullopt;
  return std::pair{h, p};
}

void hold(u64 ac, float h, float p) noexcept {
  const float out[4] = {h, p, 0.0f, 0.0f};
  // The output pointer is checked before use.
  const u64 out_ptr = rd<u64>(ac + 0xe8);
  if (ptr_ok(out_ptr)) std::memcpy(reinterpret_cast<void*>(static_cast<uptr>(out_ptr)), out, sizeof out);
  std::memcpy(reinterpret_cast<void*>(static_cast<uptr>(ac + 0xf0)), out, sizeof out);
  reset_spring(ac + 0x48, 0.0f);
  reset_spring(ac + 0x64, 0.0f);
  reset_spring(ac + 0x80, h);
  reset_spring(ac + 0x9c, p);
  wr<float>(ac + 0x178, 0.0f);
}

}  // namespace detail

void note_mouse_motion() noexcept {
  if (g_ac_hooked.load(std::memory_order_relaxed) &&
      g_auto_center_mode.load(std::memory_order_relaxed) == static_cast<u8>(AutoCenterMode::Auto)) {
    g_last_mouse_move_us.store(now_us(), std::memory_order_relaxed);
  }
}

bool auto_center_hook_active() noexcept { return g_ac_hooked.load(std::memory_order_relaxed); }

void set_auto_center_mode(AutoCenterMode mode) noexcept {
  g_auto_center_mode.store(static_cast<u8>(mode), std::memory_order_release);
}

AutoCenterMode cycle_auto_center() noexcept {
  u8 cur = g_auto_center_mode.load(std::memory_order_acquire);
  AutoCenterMode next = AutoCenterMode::On;
  for (;;) {
    switch (mode_from_u8(cur)) {
      case AutoCenterMode::Auto: next = AutoCenterMode::Off; break;
      case AutoCenterMode::Off: next = AutoCenterMode::On; break;
      case AutoCenterMode::On: next = AutoCenterMode::Auto; break;
    }
    if (g_auto_center_mode.compare_exchange_weak(cur, static_cast<u8>(next), std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
      break;
    }
  }
  LARP_LOG(Info, "vehicle", "vehicle controls: camera auto-center cycled (F8)",
           log_arg("mode", gameinput::controls::auto_center_name(next)));
  return next;
}

bool keyboard_driving() noexcept { return g_keyboard_driving.load(std::memory_order_relaxed); }

Seat seat() noexcept {
  static std::atomic<u8> last{0};
  const uptr base = g_base.load(std::memory_order_acquire);
  const Seat s = base == 0 || !in_play(base) ? Seat::None : seat_in(base);
  const u8 code = static_cast<u8>(s);
  if (last.exchange(code, std::memory_order_relaxed) != code) {
    LARP_LOG(Debug, "vehicle", "vehicle controls: seat changed", log_arg("seat", seat_name(s)));
  }
  return s;
}

bool pause_menu_active() noexcept {
  const uptr base = g_base.load(std::memory_order_acquire);
  return base && rd<u64>(base + LOCAL_PLAYER) &&
         (rd<u8>(base + UI_FRONTEND_ACTIVE) || rd<u8>(base + USER_PAUSE) || rd<u8>(base + MENU_PAUSE));
}

bool is_cinematic_camera_active() noexcept {
  static std::atomic<bool> last{false};
  const uptr base = g_base.load(std::memory_order_acquire);
  // `g_base` is set only for build 1.0.2.1; the director globals lie in `.data`.
  const std::pair<bool, std::string_view> found =
      base == 0 || !in_play(base) ? std::pair<bool, std::string_view>{false, "inactive"}
                                  : cinematic_camera_active_in(base);
  if (last.exchange(found.first, std::memory_order_relaxed) != found.first) {
    LARP_LOG(Debug, "vehicle", "vehicle controls: cinematic camera changed", log_arg("cinematic", found.first),
             log_arg("director", found.second));
  }
  return found.first;
}

std::optional<u32> equipped_weapon_hash() noexcept {
  const uptr base = g_base.load(std::memory_order_acquire);
  if (base == 0 || !in_play(base)) return std::nullopt;
  return equipped_weapon_hash_in(base);
}

std::optional<bool> is_unarmed() noexcept {
  static std::atomic<u8> last{0xff};
  const std::optional<u32> hash = equipped_weapon_hash();
  const std::optional<bool> unarmed = hash ? std::optional<bool>(*hash == WEAPON_UNARMED_HASH) : std::nullopt;
  const u8 code = !unarmed ? u8{0} : (*unarmed ? u8{2} : u8{1});
  if (last.exchange(code, std::memory_order_relaxed) != code) {
    LARP_LOG(Debug, "vehicle", "vehicle controls: local player unarmed state changed",
             log_arg("unarmed", !unarmed ? std::string_view("None") : (*unarmed ? "Some(true)" : "Some(false)")));
  }
  return unarmed;
}

void install(std::string_view blake3_hex, uptr base) {
  if (!mouse::mnk_enabled()) return;
  const bool driving = mouse::keyboard_driving_wanted();
  const AutoCenterMode ac_mode = mouse::vehicle_auto_center_mode();
  const bool hook_auto_center = ac_mode != AutoCenterMode::On || mousehook::active();
  const bool weapon_read = mouse::weapon_read_wanted();
  const bool flight_keys = mouse::flight_keys_wanted();
  const auto& actions = gameinput::controls::active()->keys.actions;
  const bool menus = actions.menu_back || actions.map_open;
  if (!driving && !hook_auto_center && !weapon_read && !flight_keys && !menus) return;
  bool known = blake3_hex.size() >= BUILD_1_0_2_1.size();
  for (usize i = 0; known && i < BUILD_1_0_2_1.size(); ++i) {
    const char c = blake3_hex[i];
    known = ((c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c) == BUILD_1_0_2_1[i];
  }
  if (!known) {
    LARP_LOG(Warn, "vehicle",
             "vehicle controls: not for this build, keyboard driving and the auto-center switch stay off");
    return;
  }
  g_base.store(base, std::memory_order_release);
  g_auto_center_mode.store(static_cast<u8>(ac_mode), std::memory_order_release);
  if (driving) {
    g_keyboard_driving.store(true, std::memory_order_relaxed);
    LARP_LOG(Info, "vehicle", "vehicle controls: keyboard driving on (W / S are gas / brake at the wheel)");
  }
  if (hook_auto_center) install_auto_center(base, ac_mode);
}

}  // namespace larp::hle::vehicle
