// larp-hle vehicle.rs at 06c7b857: its own tests (their names are given), and
// the seat read on a hand-built player, vehicle and seat table. Nothing here
// installs a hook: the reads run on arenas laid out as the image's globals.
#include <cstring>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/core/base.h"
#include "larp/hle/vehicle.h"

namespace {

using namespace larp;
namespace vehicle = larp::hle::vehicle;
namespace vd = larp::hle::vehicle::detail;
using vehicle::AutoCenterMode;
using vehicle::Seat;

template <class T>
void put(void* base, usize off, T v) {
  std::memcpy(static_cast<u8*>(base) + off, &v, sizeof v);
}
template <class T>
T get(const void* base, usize off) {
  T v;
  std::memcpy(&v, static_cast<const u8*>(base) + off, sizeof v);
  return v;
}
u64 addr(const void* p) { return reinterpret_cast<u64>(p); }

/// Zeroed, 8-byte aligned storage.
struct Block {
  explicit Block(usize bytes) : words((bytes + 7) / 8, 0) {}
  void* data() { return words.data(); }
  u64 at() { return addr(words.data()); }
  std::vector<u64> words;
};

}  // namespace

// vehicle.rs: auto_center_mode_delays_for_1_5s_and_cycles
TEST(vehicle_auto_center_mode_delays_for_1_5s_and_cycles) {
  CHECK(!vd::should_bypass_auto_center_at(AutoCenterMode::On, 100, 200));
  CHECK(vd::should_bypass_auto_center_at(AutoCenterMode::Off, 0, 10'000'000));
  // Auto mode: no mouse motion yet, so centring is allowed.
  CHECK(!vd::should_bypass_auto_center_at(AutoCenterMode::Auto, 0, 500'000));
  // Within 1.5 s of mouse motion the camera is held free.
  CHECK(vd::should_bypass_auto_center_at(AutoCenterMode::Auto, 1'000'000, 2'499'999));
  // At or after 1.5 s idle it centres.
  CHECK(!vd::should_bypass_auto_center_at(AutoCenterMode::Auto, 1'000'000, 2'500'000));
  // A clock behind the last motion counts as no time passed.
  CHECK(vd::should_bypass_auto_center_at(AutoCenterMode::Auto, 1'000'000, 5));
  vehicle::set_auto_center_mode(AutoCenterMode::On);
  CHECK(vehicle::cycle_auto_center() == AutoCenterMode::Auto);
  CHECK(vehicle::cycle_auto_center() == AutoCenterMode::Off);
  CHECK(vehicle::cycle_auto_center() == AutoCenterMode::On);
}

// vehicle.rs: cinematic_camera_active_matches_dominant_director_pointer
TEST(vehicle_cinematic_camera_active_matches_dominant_director_pointer) {
  Block arena(vd::CAM_GAMEPLAY_DIRECTOR + 16);
  const uptr base = static_cast<uptr>(arena.at());
  Block cin_a(0x300), cin_b(0x300), gameplay(0x300), other(0x300);
  put<u32>(cin_a.data(), vd::CAM_DIR_RENDER_STATE_OFF, 3);
  put<u32>(cin_b.data(), vd::CAM_DIR_RENDER_STATE_OFF, 3);
  CHECK(!vd::cinematic_camera_active_in(base).first);
  put<u64>(arena.data(), vd::CAM_GAMEPLAY_DIRECTOR, gameplay.at());
  put<u64>(arena.data(), vd::CAM_CINEMATIC_DIRECTOR, cin_a.at());
  put<u64>(arena.data(), vd::CAM_CINEMATIC_ALT_DIRECTOR, cin_b.at());
  put<u64>(arena.data(), vd::CAM_DOMINANT_DIRECTOR, gameplay.at());
  CHECK(!vd::cinematic_camera_active_in(base).first);
  put<u64>(arena.data(), vd::CAM_DOMINANT_DIRECTOR, cin_a.at());
  CHECK((vd::cinematic_camera_active_in(base) == std::pair<bool, std::string_view>(true, "cinematic_1470")));
  put<u64>(arena.data(), vd::CAM_DOMINANT_DIRECTOR, cin_b.at());
  CHECK((vd::cinematic_camera_active_in(base) == std::pair<bool, std::string_view>(true, "cinematic_1478")));
  put<u64>(arena.data(), vd::CAM_DOMINANT_DIRECTOR, gameplay.at());
  put<u32>(cin_b.data(), vd::CAM_DIR_RENDER_STATE_OFF, 1);
  CHECK((vd::cinematic_camera_active_in(base) == std::pair<bool, std::string_view>(true, "cinematic_1478")));
  // Paused, it does not render.
  put<u8>(cin_b.data(), vd::CAM_DIR_PAUSED_OFF, 1);
  CHECK(!vd::cinematic_camera_active_in(base).first);
  put<u8>(cin_b.data(), vd::CAM_DIR_PAUSED_OFF, 0);
  put<u32>(cin_b.data(), vd::CAM_DIR_RENDER_STATE_OFF, 3);
  put<u64>(arena.data(), vd::CAM_DOMINANT_DIRECTOR, other.at());
  CHECK((vd::cinematic_camera_active_in(base) == std::pair<bool, std::string_view>(true, "non_gameplay")));
  put<u64>(arena.data(), vd::CAM_GAMEPLAY_DIRECTOR, 0);
  put<u64>(arena.data(), vd::CAM_CINEMATIC_DIRECTOR, 0x100);
  put<u64>(arena.data(), vd::CAM_CINEMATIC_ALT_DIRECTOR, 0x100);
  put<u64>(arena.data(), vd::CAM_DOMINANT_DIRECTOR, 0x100);
  CHECK(!vd::cinematic_camera_active_in(base).first);
}

// Exercise the published unarmed sentinel and a synthetic second ID.
TEST(vehicle_equipped_weapon_hash_reads_the_unarmed_sentinel_and_a_second_id) {
  Block arena(vd::PED_COMP_POOLS + 16);
  Block player(0x100);
  put<u8>(player.data(), 0x30, vd::ENTITY_TYPE_PED);
  const usize ped_idx = 1;
  const u32 ped_handle = 0x0046'0000 | static_cast<u32>(ped_idx);
  put<u32>(player.data(), 0x9c, ped_handle);

  const usize stride = vd::PED_COMP_WEAPON + 2;
  std::vector<u16> comp_map((ped_idx + 1) * stride, 0xffff);
  comp_map[ped_idx * stride + vd::PED_COMP_WEAPON] = 0;

  const usize elem_size = 0x1930;
  Block comp_pool(elem_size);
  put<u32>(comp_pool.data(), vd::PED_WEAPON_HASH_OFF, vd::WEAPON_UNARMED_HASH);

  std::vector<u64> pools(stride * 2, 0);
  pools[vd::PED_COMP_WEAPON * 2] = comp_pool.at();
  pools[vd::PED_COMP_WEAPON * 2 + 1] = elem_size;

  put<u64>(arena.data(), vd::LOCAL_PLAYER, player.at());
  put<u32>(arena.data(), vd::PED_COMP_STRIDE, static_cast<u32>(stride));
  put<u64>(arena.data(), vd::PED_COMP_MAP, addr(comp_map.data()));
  put<u64>(arena.data(), vd::PED_COMP_POOLS, addr(pools.data()));

  const uptr base = static_cast<uptr>(arena.at());
  CHECK(vd::equipped_weapon_hash_in(base) == std::optional<u32>(vd::WEAPON_UNARMED_HASH));
  put<u32>(comp_pool.data(), vd::PED_WEAPON_HASH_OFF, 0x1234u);
  CHECK(vd::equipped_weapon_hash_in(base) == std::optional<u32>(0x1234u));
  // A pool whose elements end before the hash holds no weapon component.
  pools[vd::PED_COMP_WEAPON * 2 + 1] = vd::PED_WEAPON_HASH_OFF + 3;
  CHECK(!vd::equipped_weapon_hash_in(base).has_value());
  pools[vd::PED_COMP_WEAPON * 2 + 1] = elem_size;
  // Not a ped, or a handle of another kind: nothing is read.
  put<u8>(player.data(), 0x30, vd::ENTITY_TYPE_VEHICLE);
  CHECK(!vd::equipped_weapon_hash_in(base).has_value());
  put<u8>(player.data(), 0x30, vd::ENTITY_TYPE_PED);
  put<u32>(player.data(), 0x9c, 0x0004'0000u | static_cast<u32>(ped_idx));
  CHECK(!vd::equipped_weapon_hash_in(base).has_value());
}

// The seat: the player's vehicle component names the vehicle, the vehicle's
// seat component names its driver in the ped pool, the model says aircraft.
TEST(vehicle_seat_reads_driver_pilot_and_passenger) {
  Block arena(vd::GLOBAL_COMP_REGISTRY + 32 * vd::GLOBAL_COMP_REG_STRIDE);
  const uptr base = static_cast<uptr>(arena.at());
  CHECK(vd::seat_in(base) == Seat::None);

  // The ped pool: four peds of 0x100 bytes; the player is ped 2.
  const usize ped_idx = 2;
  Block peds(4 * 0x100);
  void* const player = static_cast<u8*>(peds.data()) + ped_idx * 0x100;
  const u64 player_at = peds.at() + ped_idx * 0x100;
  put<u8>(player, 0x30, vd::ENTITY_TYPE_PED);
  const u32 ped_handle = 0x0046'0000 | static_cast<u32>(ped_idx);
  put<u32>(player, 0x9c, ped_handle);
  std::vector<u32> ped_flags(4, 0);
  ped_flags[ped_idx] = 0x0002'0000 | 1;
  Block pool(0x38);
  put<u64>(pool.data(), 0x00, peds.at());
  put<u32>(pool.data(), 0x08, 0x100);
  put<u64>(pool.data(), 0x28, addr(ped_flags.data()));
  put<u32>(pool.data(), 0x30, 1);
  put<u64>(arena.data(), vd::PED_POOL, pool.at());
  put<u64>(arena.data(), vd::LOCAL_PLAYER, player_at);

  // The ped's components: the vehicle component in slot 0 of its pool.
  const usize stride = vd::PED_COMP_WEAPON + 2;
  std::vector<u16> ped_map((ped_idx + 1) * stride, 0xffff);
  ped_map[ped_idx * stride + vd::PED_COMP_VEHICLE] = 0;
  Block veh_comp(0x8a0);
  std::vector<u64> ped_pools(stride * 2, 0);
  ped_pools[vd::PED_COMP_VEHICLE * 2] = veh_comp.at();
  ped_pools[vd::PED_COMP_VEHICLE * 2 + 1] = 0x8a0;
  put<u32>(arena.data(), vd::PED_COMP_STRIDE, static_cast<u32>(stride));
  put<u64>(arena.data(), vd::PED_COMP_MAP, addr(ped_map.data()));
  put<u64>(arena.data(), vd::PED_COMP_POOLS, addr(ped_pools.data()));

  // The vehicle (entity type 2, handle type 2, index 3) and its model.
  Block veh(0x100), model(0x200);
  put<u8>(veh.data(), 0x30, vd::ENTITY_TYPE_VEHICLE);
  const u32 veh_handle = 0x0004'0000 | 3;
  put<u32>(veh.data(), 0x9c, veh_handle);
  put<u64>(veh.data(), 0x20, model.at());
  put<u8>(model.data(), 0x99, 5);
  put<u32>(model.data(), 0x1dc, 0);
  put<u64>(veh_comp.data(), 0x898, veh.at());
  // Not flagged as in the vehicle yet.
  CHECK(vd::seat_in(base) == Seat::None);
  put<u32>(veh_comp.data(), 0x10, 0x20);

  // No seat component registered: a passenger.
  const usize reg = vd::GLOBAL_COMP_REGISTRY + 2 * vd::GLOBAL_COMP_REG_STRIDE;
  put<u8>(arena.data(), reg + vd::VEH_SEAT_COMP_SLOT_OFF, 0xff);
  CHECK(vd::seat_in(base) == Seat::Passenger);

  // The vehicles' registry entry: the seat component is component 5.
  const usize veh_stride = 8;
  std::vector<u16> veh_map(4 * veh_stride, 0xffff);
  veh_map[3 * veh_stride + 5] = 1;
  Block seats(2 * 0x100);
  std::vector<u64> veh_pools(veh_stride * 2, 0);
  veh_pools[5 * 2] = seats.at();
  veh_pools[5 * 2 + 1] = 0x100;
  put<u32>(arena.data(), reg + 0x14, static_cast<u32>(veh_stride));
  put<u8>(arena.data(), reg + vd::VEH_SEAT_COMP_SLOT_OFF, 5);
  put<u64>(arena.data(), reg + 0x20, addr(veh_map.data()));
  put<u64>(arena.data(), reg + 0x30, addr(veh_pools.data()));
  void* const seat_mgr = static_cast<u8*>(seats.data()) + 0x100 + 0x40;
  put<u8>(seat_mgr, 0, 1);  // the driver's seat is seat 1
  put<u32>(seat_mgr, 0x44 + 1 * 4, 0x0002'0000 | static_cast<u32>(ped_idx));
  CHECK(vd::seat_in(base) == Seat::Driver);

  // Planes (1), helicopters (5) and blimps (6) are aircraft; nothing else.
  for (u32 type = 0; type <= 8; ++type) {
    put<u32>(model.data(), 0x1dc, type);
    const bool aircraft = type == 1 || type == 5 || type == 6;
    CHECK(vd::is_aircraft(veh.at()) == aircraft);
    CHECK(vd::seat_in(base) == (aircraft ? Seat::AircraftPilot : Seat::Driver));
  }
  put<u32>(model.data(), 0x1dc, 0);

  // Another ped in the driver's seat, a stale reference, or a seat out of
  // range: a passenger.
  put<u32>(seat_mgr, 0x44 + 1 * 4, 0x0002'0000 | 1);
  CHECK(vd::seat_in(base) == Seat::Passenger);
  put<u32>(seat_mgr, 0x44 + 1 * 4, 0x0004'0000 | static_cast<u32>(ped_idx));
  CHECK(vd::seat_in(base) == Seat::Passenger);
  put<u32>(seat_mgr, 0x44 + 1 * 4, 0x0002'0000 | static_cast<u32>(ped_idx));
  put<u8>(seat_mgr, 0, 0x10);
  CHECK(vd::seat_in(base) == Seat::Passenger);
  put<u8>(seat_mgr, 0, 1);
  CHECK(vd::seat_in(base) == Seat::Driver);

  // The other vehicle component names the vehicle when the first does not.
  put<u32>(veh_comp.data(), 0x10, 0);
  CHECK(vd::seat_in(base) == Seat::None);
  ped_map[ped_idx * stride + vd::PED_COMP_VEH_ALT] = 0;
  Block alt(0xdc0);
  ped_pools[vd::PED_COMP_VEH_ALT * 2] = alt.at();
  ped_pools[vd::PED_COMP_VEH_ALT * 2 + 1] = 0xdc0;
  put<u64>(alt.data(), 0xda0, veh.at());
  CHECK(vd::seat_in(base) == Seat::None);
  put<u8>(alt.data(), 0xdb2, 1);
  CHECK(vd::seat_in(base) == Seat::Driver);

  // The ped pool's second global is read when the first is not a pointer.
  put<u64>(arena.data(), vd::PED_POOL, 0);
  CHECK(vd::seat_in(base) == Seat::Passenger);
  put<u64>(arena.data(), vd::ENTITY_POOL_PED, pool.at());
  CHECK(vd::seat_in(base) == Seat::Driver);

  // Before `install` nothing is read: on foot, no weapon known.
  CHECK(vehicle::seat() == Seat::None && !vehicle::keyboard_driving());
  CHECK(!vehicle::is_unarmed().has_value() && !vehicle::equipped_weapon_hash().has_value());
  CHECK(!vehicle::is_cinematic_camera_active() && !vehicle::auto_center_hook_active());
}

// The bypass: the heading and pitch followed are kept, then the outputs are
// held there and the four springs put at rest.
TEST(vehicle_auto_center_is_held_where_the_player_left_it) {
  Block ac(0x180);
  float heading = 1.25f, pitch = -0.5f;
  alignas(8) float out[4] = {9.0f, 9.0f, 9.0f, 9.0f};
  std::memset(ac.data(), 0x5a, 0x180);
  put<u64>(ac.data(), 0xd8, addr(&heading));
  put<u64>(ac.data(), 0xe0, addr(&pitch));
  put<u64>(ac.data(), 0xe8, addr(out));
  // A flag other than 0, or a bad pointer: the title's update runs.
  CHECK(!vd::auto_center_followed(ac.at(), 1).has_value());
  CHECK(!vd::auto_center_followed(ac.at() + 1, 0).has_value());
  CHECK(!vd::auto_center_followed(0, 0).has_value());
  const auto followed = vd::auto_center_followed(ac.at(), 0x100);  // only the low byte is the flag
  REQUIRE(followed.has_value());
  CHECK(followed->first == 1.25f && followed->second == -0.5f);
  heading = std::numeric_limits<float>::infinity();
  CHECK(!vd::auto_center_followed(ac.at(), 0).has_value());
  put<u64>(ac.data(), 0xe0, 0);
  heading = 1.25f;
  CHECK(!vd::auto_center_followed(ac.at(), 0).has_value());

  vd::hold(ac.at(), 1.25f, -0.5f);
  CHECK(out[0] == 1.25f && out[1] == -0.5f && out[2] == 0.0f && out[3] == 0.0f);
  CHECK(get<float>(ac.data(), 0xf0) == 1.25f && get<float>(ac.data(), 0xf4) == -0.5f);
  CHECK(get<float>(ac.data(), 0xf8) == 0.0f && get<float>(ac.data(), 0xfc) == 0.0f);
  const auto spring = [&](usize at, float val) {
    return get<float>(ac.data(), at) == val && get<float>(ac.data(), at + 0x04) == 0.0f &&
           get<float>(ac.data(), at + 0x10) == val && get<float>(ac.data(), at + 0x18) == 1.0f &&
           // what a spring keeps between those is not touched
           get<u32>(ac.data(), at + 0x08) == 0x5a5a5a5au && get<u32>(ac.data(), at + 0x14) == 0x5a5a5a5au;
  };
  CHECK(spring(0x48, 0.0f) && spring(0x64, 0.0f) && spring(0x80, 1.25f) && spring(0x9c, -0.5f));
  CHECK(get<float>(ac.data(), 0x178) == 0.0f && get<u32>(ac.data(), 0x17c) == 0x5a5a5a5au);
  // Without an output pointer only the object is written.
  put<u64>(ac.data(), 0xe8, 0);
  out[0] = 7.0f;
  vd::hold(ac.at(), 2.0f, 3.0f);
  CHECK(out[0] == 7.0f && get<float>(ac.data(), 0xf0) == 2.0f);
}
