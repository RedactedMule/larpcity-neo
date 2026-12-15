// refdiff's modes for the input ports (larp-hle vehicle.rs and the
// PlayStation pad modules); tools/refdiff.cpp dispatches here (`input_run`).
// Each mode draws its cases from a splitmix64 stream the Rust harness
// (refdiff-rs src/input_*.rs) draws the same way, and prints the same lines.
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/hle/vehicle.h"

using namespace larp;

namespace {

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  /// 0..n.
  u64 r(u64 n) { return next() % n; }
  /// One time in n.
  bool bad(u64 n) { return next() % n == 0; }
};

u64 fnv(u64 h, const u8* p, usize n) {
  for (usize i = 0; i < n; ++i) h = (h ^ p[i]) * 0x0000'0100'0000'01b3ull;
  return h;
}

/// Zeroed storage, 16-byte aligned.
struct Block {
  explicit Block(usize bytes) : words(bytes / 8 + 3, 0), len(bytes) {}
  u8* p() { return reinterpret_cast<u8*>((reinterpret_cast<uptr>(words.data()) + 15) & ~uptr{15}); }
  u64 at() { return reinterpret_cast<u64>(p()); }
  void zero() { std::memset(p(), 0, len); }
  template <class T>
  void put(usize off, T v) {
    std::memcpy(p() + off, &v, sizeof v);
  }
  std::vector<u64> words;
  usize len;
};

// ---- input-vehicle: the seat, the cinematic camera, the weapon, the auto-centre ----

int input_vehicle_cases(u64 cases) {
  namespace vd = hle::vehicle::detail;
  using hle::vehicle::AutoCenterMode;
  constexpr usize STRIDE = 0x4d;
  constexpr usize REG = vd::GLOBAL_COMP_REGISTRY + 2 * vd::GLOBAL_COMP_REG_STRIDE;
  Block arena(vd::GLOBAL_COMP_REGISTRY + 32 * vd::GLOBAL_COMP_REG_STRIDE);
  Block peds(8 * 0x100), ped_flags(8 * 4), pool(0x38);
  Block ped_map(8 * STRIDE * 2), ped_pools(STRIDE * 16);
  Block veh_comp(2 * 0x8a0), alt_comp(2 * 0xdc0), weapon_comp(2 * 0x1930);
  Block veh(0x100), model(0x200);
  Block veh_map(8 * 8 * 2), veh_pools(16 * 8), seats(4 * 0x100);
  Block dirs(4 * 0x300);
  Block ac(0x180), hp(8), out(16);
  const uptr base = static_cast<uptr>(arena.at());
  Mix rng{0x7e41'c1e5};
  for (u64 i = 0; i < cases; ++i) {
    for (Block* b : {&peds, &ped_flags, &pool, &ped_pools, &veh_comp, &alt_comp, &weapon_comp, &veh, &model,
                     &veh_pools, &seats, &dirs}) {
      b->zero();
    }
    std::memset(ped_map.p(), 0xff, ped_map.len);
    std::memset(veh_map.p(), 0xff, veh_map.len);

    // The player, a ped of the pool.
    const u64 ped_idx = rng.r(8);
    const u64 player = peds.at() + ped_idx * 0x100;
    for (usize n = 0; n < 8; ++n) peds.put<u8>(n * 0x100 + 0x30, vd::ENTITY_TYPE_PED);
    u64 k = rng.r(16);
    arena.put<u64>(vd::LOCAL_PLAYER, k == 0 ? 0 : k == 1 ? 0x100 : k == 2 ? player + 2 : player);
    peds.put<u8>(ped_idx * 0x100 + 0x30, rng.bad(16) ? vd::ENTITY_TYPE_VEHICLE : vd::ENTITY_TYPE_PED);
    const u32 ped_type = rng.bad(16) ? 0x0008'0000u : 0x0006'0000u;
    const u32 ped_handle = ped_type | 0x0040'0000u | (rng.bad(24) ? 0x1'ffffu : static_cast<u32>(ped_idx));
    peds.put<u32>(ped_idx * 0x100 + 0x9c, ped_handle);

    // The peds' component table.
    constexpr u32 strides[4] = {STRIDE, 0, 600, vd::PED_COMP_VEHICLE};
    arena.put<u32>(vd::PED_COMP_STRIDE, strides[rng.bad(16) ? 1 + rng.r(3) : 0]);
    k = rng.r(24);
    arena.put<u64>(vd::PED_COMP_MAP, k == 0 ? 0 : k == 1 ? ped_map.at() + 1 : ped_map.at());
    k = rng.r(24);
    arena.put<u64>(vd::PED_COMP_POOLS, k == 0 ? 0 : k == 1 ? ped_pools.at() + 2 : ped_pools.at());
    struct Comp {
      usize id;
      Block* store;
      u64 elem;
    };
    const Comp comps[3] = {{vd::PED_COMP_VEHICLE, &veh_comp, 0x8a0},
                           {vd::PED_COMP_VEH_ALT, &alt_comp, 0xdc0},
                           {vd::PED_COMP_WEAPON, &weapon_comp, 0x1930}};
    for (const Comp& c : comps) {
      ped_map.put<u16>((ped_idx * STRIDE + c.id) * 2, rng.bad(12) ? u16{0xffff} : static_cast<u16>(rng.r(2)));
      ped_pools.put<u64>(c.id * 16, rng.bad(24) ? 0 : c.store->at());
      u64 elem = c.elem;
      if (rng.bad(24)) elem = rng.r(2) == 0 ? 0 : 0x5'0000;
      if (c.id == vd::PED_COMP_WEAPON && rng.bad(12)) elem = rng.r(2) == 0 ? 0x1000 : 0x1717;
      ped_pools.put<u64>(c.id * 16 + 8, elem);
    }

    // The vehicle, its model, and the components that name it.
    veh.put<u8>(0x30, rng.bad(16) ? vd::ENTITY_TYPE_PED : vd::ENTITY_TYPE_VEHICLE);
    const u64 veh_idx = rng.r(8);
    const u32 veh_type = rng.bad(16) ? 0x0006'0000u : 0x0004'0000u;
    veh.put<u32>(0x9c, veh_type | (rng.bad(24) ? 0x1'ffffu : static_cast<u32>(veh_idx)));
    k = rng.r(16);
    veh.put<u64>(0x20, k == 0 ? 0 : k == 1 ? model.at() + 2 : model.at());
    model.put<u8>(0x99, rng.bad(12) ? static_cast<u8>(rng.r(8)) : static_cast<u8>(5 | (rng.r(32) << 3)));
    model.put<u32>(0x1dc, static_cast<u32>(rng.r(9)));
    for (usize e = 0; e < 2; ++e) {
      const u32 any = static_cast<u32>(rng.next()) & ~0x20u;
      veh_comp.put<u32>(e * 0x8a0 + 0x10, any | (rng.bad(6) ? 0u : 0x20u));
      k = rng.r(16);
      veh_comp.put<u64>(e * 0x8a0 + 0x898, k == 0 ? 0 : k == 1 ? veh.at() + 1 : veh.at());
      alt_comp.put<u8>(e * 0xdc0 + 0xdb2, static_cast<u8>(rng.r(4)));
      k = rng.r(16);
      alt_comp.put<u64>(e * 0xdc0 + 0xda0, k == 0 ? 0 : k == 1 ? veh.at() + 1 : veh.at());
      weapon_comp.put<u32>(e * 0x1930 + vd::PED_WEAPON_HASH_OFF,
                           rng.bad(3) ? vd::WEAPON_UNARMED_HASH : static_cast<u32>(rng.next()));
    }

    // The vehicles' registry entry and the seat component.
    arena.put<u32>(REG + 0x14, rng.bad(16) ? (rng.r(2) == 0 ? 0u : 600u) : 8u);
    const u64 seat_comp = rng.r(8);
    arena.put<u8>(REG + vd::VEH_SEAT_COMP_SLOT_OFF,
                  rng.bad(16) ? u8{0xff} : rng.bad(16) ? u8{9} : static_cast<u8>(seat_comp));
    k = rng.r(24);
    arena.put<u64>(REG + 0x20, k == 0 ? 0 : k == 1 ? veh_map.at() + 1 : veh_map.at());
    k = rng.r(24);
    arena.put<u64>(REG + 0x30, k == 0 ? 0 : k == 1 ? veh_pools.at() + 2 : veh_pools.at());
    const u64 seat_slot = rng.r(4);
    veh_map.put<u16>((veh_idx * 8 + seat_comp) * 2, rng.bad(12) ? u16{0xffff} : static_cast<u16>(seat_slot));
    veh_pools.put<u64>(seat_comp * 16, rng.bad(24) ? 0 : seats.at());
    veh_pools.put<u64>(seat_comp * 16 + 8, rng.bad(24) ? (rng.r(2) == 0 ? 0 : 0x5'0000) : 0x100);
    const usize seat_mgr = seat_slot * 0x100 + 0x40;
    const u64 driver_seat = rng.bad(8) ? 0x10 + rng.r(0xf0) : rng.r(16);
    seats.put<u8>(seat_mgr, static_cast<u8>(driver_seat));
    const u32 gen = static_cast<u32>(1 + rng.r(1000));
    const u64 other = (ped_idx + 1) % 8;
    k = rng.r(8);
    const u32 ped_ref = k == 0   ? (gen << 17) | static_cast<u32>(other)
                        : k == 1 ? ((gen + 1) << 17) | static_cast<u32>(ped_idx)
                        : k == 2 ? (gen << 17) | 0x1'ffffu
                                 : (gen << 17) | static_cast<u32>(ped_idx);
    if (driver_seat < 16) seats.put<u32>(seat_mgr + 0x44 + driver_seat * 4, ped_ref);

    // The ped pool.
    ped_flags.put<u32>(ped_idx * 4, (gen << 17) | 3);
    ped_flags.put<u32>(other * 4, (gen << 17) | 3);
    pool.put<u64>(0x00, rng.bad(24) ? 0 : peds.at());
    pool.put<u32>(0x08, rng.bad(24) ? (rng.r(2) == 0 ? 0u : 0x5'0000u) : 0x100u);
    pool.put<u64>(0x28, rng.bad(24) ? 0 : ped_flags.at());
    constexpr u32 masks[4] = {3, 1, 0, 4};
    pool.put<u32>(0x30, masks[rng.bad(12) ? 1 + rng.r(3) : 0]);
    k = rng.r(12);
    arena.put<u64>(vd::PED_POOL, k == 0 ? 0 : k == 1 ? 0x100 : pool.at());
    arena.put<u64>(vd::ENTITY_POOL_PED, rng.bad(4) ? 0 : pool.at());

    // The camera directors.
    for (usize d = 0; d < 4; ++d) {
      dirs.put<u32>(d * 0x300 + vd::CAM_DIR_RENDER_STATE_OFF, static_cast<u32>(rng.r(5)));
      dirs.put<u8>(d * 0x300 + vd::CAM_DIR_PAUSED_OFF, rng.bad(6) ? u8{1} : u8{0});
    }
    for (const usize global : {vd::CAM_DOMINANT_DIRECTOR, vd::CAM_GAMEPLAY_DIRECTOR, vd::CAM_CINEMATIC_DIRECTOR,
                               vd::CAM_CINEMATIC_ALT_DIRECTOR}) {
      k = rng.r(6);
      arena.put<u64>(global, k == 0 ? 0 : k == 1 ? 0x100 : dirs.at() + (k - 2) * 0x300);
    }

    // The auto-centre.
    for (usize w = 0; w < 0x180 / 8; ++w) ac.put<u64>(w * 8, rng.next());
    constexpr u64 ac_flags[6] = {0, 0, 0, 1, 0x100, 0x101};
    const u64 flag = ac_flags[rng.r(6)];
    k = rng.r(12);
    ac.put<u64>(0xd8, k == 0 ? 0 : k == 1 ? hp.at() + 1 : hp.at());
    k = rng.r(12);
    ac.put<u64>(0xe0, k == 0 ? 0 : k == 1 ? hp.at() + 5 : hp.at() + 4);
    ac.put<u64>(0xe8, rng.bad(6) ? 0 : out.at());
    for (usize n = 0; n < 2; ++n) {
      k = rng.r(10);
      const float v = k == 0   ? std::numeric_limits<float>::quiet_NaN()
                      : k == 1 ? std::numeric_limits<float>::infinity()
                               : (static_cast<float>(rng.r(2001)) - 1000.0f) / 100.0f;
      hp.put<float>(n * 4, v);
    }
    for (usize n = 0; n < 4; ++n) out.put<float>(n * 4, 9.0f);
    const AutoCenterMode mode = static_cast<AutoCenterMode>(rng.r(3));
    const u64 last = rng.bad(4) ? 0 : rng.r(4'000'000);
    const u64 now = rng.r(6'000'000);

    const hle::vehicle::Seat seat = vd::seat_in(base);
    const auto cin = vd::cinematic_camera_active_in(base);
    const auto weapon = vd::equipped_weapon_hash_in(base);
    std::string line = std::to_string(i) + " seat=" + std::to_string(static_cast<unsigned>(seat)) +
                       " cin=" + (cin.first ? "1:" : "0:") + std::string(cin.second) + " weapon=";
    char text[96];
    if (weapon) {
      std::snprintf(text, sizeof text, "%08x", *weapon);
      line += text;
    } else {
      line += "-";
    }
    line += vd::should_bypass_auto_center_at(mode, last, now) ? " bypass=1 ac=" : " bypass=0 ac=";
    if (const auto followed = vd::auto_center_followed(ac.at(), flag)) {
      vd::hold(ac.at(), followed->first, followed->second);
      u64 h = fnv(0xcbf2'9ce4'8422'2325ull, ac.p(), 0xd8);
      h = fnv(h, ac.p() + 0xf0, 0x180 - 0xf0);
      h = fnv(h, out.p(), 16);
      std::snprintf(text, sizeof text, "%08x,%08x,%016llx", std::bit_cast<u32>(followed->first),
                    std::bit_cast<u32>(followed->second), static_cast<unsigned long long>(h));
      line += text;
    } else {
      line += "-";
    }
    std::printf("%s\n", line.c_str());
  }
  return 0;
}

}  // namespace

int input_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "input-vehicle") == 0)
    return input_vehicle_cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
