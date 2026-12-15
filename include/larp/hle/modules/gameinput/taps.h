// A frame hitch can hide several 8 ms input polls. Preserve digital edges
// until this pad's current reading is taken, with an up between two downs.
// Adapted from the upstream taps logic (7b047157 and a5be5808).
#pragma once

#include <algorithm>
#include <array>
#include <bit>

#include "larp/core/base.h"
#include "larp/hle/modules/gameinput.h"

namespace larp::hle::gameinput::taps {

/// The pad's buttons (14 bits) and the two triggers past half way.
[[nodiscard]] constexpr u16 bits(const PadState& p) noexcept {
  return static_cast<u16>((p.buttons & 0x3fff) | (p.left_trigger > 0.5f ? 1u << 14 : 0u) |
                          (p.right_trigger > 0.5f ? 1u << 15 : 0u));
}

inline constexpr u64 kKeep = 1'000'000;  // microseconds
inline constexpr u8 kMost = 8;

// Controls are remapped on a context change. An unread press from the old
// mapping must not emerge in a different menu, seat or capture session.
struct Context {
  u64 epoch = 0;
  u8 seat = 0;
  bool menu = false, map = false, radial = false;
  bool driving = false, flying = false, cinematic = false;
  bool system_chord = false;
  friend constexpr bool operator==(const Context&, const Context&) = default;
};

struct Sample {
  Context context{};
  // Only ordinary wheel presses, after interpreting contextual zoom.
  i32 wheel = 0;
};

struct Presses {
  std::array<u64, kMost> at{};
  u8 head = 0, count = 0;

  constexpr void pop() noexcept {
    head = static_cast<u8>((head + 1u) % kMost);
    --count;
  }

  constexpr void expire(u64 now) noexcept {
    while (count && now - at[head] >= kKeep) pop();
  }

  constexpr void push(u64 now) noexcept {
    if (count == kMost) pop();
    at[(usize{head} + count) % kMost] = now;
    ++count;
  }
};

struct Taps {
  Context context{};
  bool active = false;
  u16 previous = 0;  // held at the last poll
  u16 shown = 0;     // down in the last reading the title received
  u16 pending = 0;   // buttons with unread presses
  u16 lifted = 0;    // buttons this poll released before the next press
  std::array<Presses, 16> queues{};

  constexpr PadState poll(PadState keys, bool capture, u64 now, const Sample& sample = {},
                          u16 physical = 0) noexcept {
    if (!capture) {
      active = false;
      previous = shown = pending = lifted = 0;
      return keys;
    }
    if (!active || context != sample.context) {
      // Keep the previous hold. Merely entering a menu or changing seats
      // while a button is down does not make it a new press.
      active = true;
      context = sample.context;
      pending = lifted = 0;
    }
    const u16 down = bits(keys);
    const u16 wheel = static_cast<u16>(sample.wheel > 0 ? LEFT : sample.wheel < 0 ? RIGHT : 0);
    // Wheel pulses are independent edges even on consecutive polls. A
    // simultaneous key holding the same direction takes precedence.
    const u16 rising = static_cast<u16>(down & (~previous | wheel));
    previous = static_cast<u16>(down & ~wheel);
    // A keyboard press made during a physical hold belongs to that hold,
    // even when the title never read the pad before the physical release.
    u16 blocked = physical;
    const u16 held = static_cast<u16>(physical | down);
    if (held & LEFT) blocked |= RIGHT;
    if (held & RIGHT) blocked |= LEFT;
    if (held & UP) blocked |= DOWN;
    if (held & DOWN) blocked |= UP;
    pending = static_cast<u16>(pending & ~blocked);
    u16 check = static_cast<u16>((rising | pending) & ~blocked);
    while (check) {
      const usize i = static_cast<usize>(std::countr_zero(check));
      const u16 bit = static_cast<u16>(1u << i);
      check = static_cast<u16>(check & ~bit);
      Presses& q = queues[i];
      if (!(pending & bit)) q.count = 0;
      q.expire(now);
      if (rising & bit) {
        u8 count = 1;
        if (wheel & bit) {
          const i64 delta = sample.wheel;
          count = static_cast<u8>(std::min<i64>(kMost, ((delta < 0 ? -delta : delta) + 119) / 120));
        }
        for (u8 j = 0; j < count; ++j) q.push(now);
      }
      if (q.count) pending = static_cast<u16>(pending | bit);
      else pending = static_cast<u16>(pending & ~bit);
    }

    lifted = static_cast<u16>(pending & shown);
    const u16 press = static_cast<u16>(pending & ~shown);
    keys.buttons = (keys.buttons | static_cast<u32>(press & 0x3fff)) & ~static_cast<u32>(lifted & 0x3fff);
    if (press & (1u << 14)) keys.left_trigger = 1.0f;
    if (press & (1u << 15)) keys.right_trigger = 1.0f;
    if (lifted & (1u << 14)) keys.left_trigger = 0.0f;
    if (lifted & (1u << 15)) keys.right_trigger = 0.0f;
    return keys;
  }

  // Re-reading one sample consumes at most one press. A button still down
  // through a requested release is held by another input source.
  constexpr void read(const PadState& pad) noexcept {
    if (!active) return;
    const u16 seen = bits(pad);
    pending = static_cast<u16>(pending & ~(seen & lifted));
    u16 newly = static_cast<u16>(pending & seen & ~shown);
    while (newly) {
      const usize i = static_cast<usize>(std::countr_zero(newly));
      const u16 bit = static_cast<u16>(1u << i);
      newly = static_cast<u16>(newly & ~bit);
      queues[i].pop();
      if (!queues[i].count) pending = static_cast<u16>(pending & ~bit);
    }
    shown = seen;
  }
};

}  // namespace larp::hle::gameinput::taps
