// Diagnostics, `LARP_WATCH_PICKS`: what the view-heap slots a program picks
// by an index hold when its draws are recorded, said when it changes
// (port of larp-gpu pickwatch.rs).
//
// A program that picks a texture by an index it reads from memory (a
// material's table of slot indices, reached through the view of the whole
// graphics heap at an offset a root constant gives) names no view the
// frame's listing shows, and a slot that is empty or shows another texture
// for one frame leaves no trace. With the switch, each draw of the named
// program reads the indices where the program reads them and asks the host
// heap what each slot holds (`HostHeap::pick_key`, `describe_pick`); a line
// is logged for a pick the first time it is seen and whenever its slot, the
// view the slot was made from, the resource it holds, the view the title
// has there or its texture's state changes. As at the recording of the
// draw: a slot that waits for its texture's host copy is made at the
// submission.
//
// `LARP_WATCH_PICKS=<hash>:u<n>:s<slot>+<dword>:<offset>[,<offset>...][:s<slot>+<dword>@<byte>]`
// (numbers decimal):
// - `<hash>`: the program (a prefix of its hash);
// - `u<n>`: the user data whose value is the byte offset of the table of
//   slot indices in the heap view;
// - `s<slot>+<dword>`: the heap view, as the listing names it;
// - the byte offsets in the table of the indices the program picks with;
// - optionally a constant view or a buffer view and the byte in it of four
//   floats, said when one of them is below 1 (a stipple the program kills
//   pixels by).
//
// The glass, `b37565055f2f7d3b`: `b37565055f2f7d3b:u14:s0+672:0,4,20:s1+0@16`
// (its first kill is of the pixels of each 2 x 2 quad whose float, of the
// four at byte 16 of the buffer view at s1+0, is below 1).
//
// Not wired in yet: the reader at the draw (draw.rs's `State::watch_picks`)
// is not ported, and no `Hooks::read_title` is filled (host.rs's
// `read_title` has no C++ side). `HostHeap::pick_key` and `describe_pick`
// (descriptor/host.rs, built only with its `diagnostics` feature) are not
// ported either: the draw's reader, once ported, asks them and passes their
// numbers to `pick_changed` and `say_pick`, as the Rust does.
#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::pickwatch {

// A view as the frame's listing names it: root parameter and dword.
struct Named {
  u8 slot = 0;
  u32 dword = 0;
  friend constexpr bool operator==(const Named&, const Named&) = default;
};

// The switch, parsed.
struct Watch {
  std::string hash;
  u32 user = 0;
  Named heap_view{};
  std::vector<u32> offsets;
  std::optional<std::pair<Named, u32>> constants;
};

// `s<slot>+<dword>`.
[[nodiscard]] std::optional<Named> named(std::string_view text) noexcept;

// The switch, if `text` reads as one.
[[nodiscard]] std::optional<Watch> parse(std::string_view text);

// What this module asks of parts not ported yet. None filled: `peek` has
// nothing to read title memory with, and the draw's reader is not ported.
struct Hooks {
  // host.rs's `read_title`: reads the title's memory at `from` into `into`;
  // false if a page of it is not readable.
  bool (*read_title)(u64 from, std::span<u8> into) = nullptr;
};
void set_hooks(const Hooks& hooks) noexcept;
// A copy under the table's lock: the draw's reader may run on another thread.
[[nodiscard]] Hooks hooks() noexcept;

// A value of title memory at `at`, if it is readable.
template <class T>
[[nodiscard]] std::optional<T> peek(u64 at) {
  static_assert(std::is_trivially_copyable_v<T> && std::is_default_constructible_v<T>);
  if (at == 0) return std::nullopt;
  const Hooks& h = hooks();
  if (h.read_title == nullptr) return std::nullopt;
  T v{};
  // SAFETY: `v` is plain data of that many bytes.
  if (!h.read_title(at, std::span<u8>(reinterpret_cast<u8*>(&v), sizeof(T)))) return std::nullopt;
  return v;
}

// The numbers `HostHeap::pick_key` gives of a title slot: the view the host
// slot was made from (0 none), the resource it holds (0 none), the view the
// title's slot (`handle`) holds now (0 none of ours), and its texture's
// state if the registry's (1 its first copy drained, 2 not, 3 no entry; 0
// not the registry's; 4 for a slot past the title's or a sampler heap). All
// 0 with 4 past the title's, as the Rust's `(u64, usize, u64, u8)`.
struct Key {
  u64 made = 0;
  usize kept = 0;
  u64 title = 0;
  u8 ready = 0;
  friend constexpr bool operator==(const Key&, const Key&) = default;
};

// The switch, if it is set and reads as one. The watch lives for the run
// (tests: `detail::reset`).
[[nodiscard]] const Watch* wanted();

// The pick at byte `offset` of the table at `table` names slot `slot`,
// which is `key` now: whether that is new or changed (it is then said,
// `say_pick`).
[[nodiscard]] bool pick_changed(u64 table, u32 offset, u32 slot, const Key& key);

// A changed pick (`pick_changed`), with what its slot holds.
void say_pick(std::string_view program, u64 table, u32 offset, u32 slot, std::string_view holds);

// The four floats of the draw's constants for the table at `table`: said
// when one is below 1 and they are not those last said for it, and when
// they are all 1 or more again. Said as the Rust's `{values:?}` spells an
// exponent (`1e20`, `1e-7`: lowercase `e`, no `+`, no leading zeros), but
// not with Rust Debug's choice of fixed or scientific form: that choice
// is `std::format`'s here, so e.g. 1e7 is said `1e7` here but
// `10000000.0` by Rust Debug, and 0.0001 is said `1e-4` here but `0.0001`
// by Rust Debug.
void floats(std::string_view program, u64 table, std::array<f32, 4> values);

namespace detail {

// The most lines said (`MOST`).
inline constexpr u64 kMost = 20'000;

// `may_say`: whether another line may be said (the last one says they end).
[[nodiscard]] bool may_say() noexcept;

// `wanted()` for `text` in place of the environment's value (none: not
// set): read once, then the same answer for every call, as the Rust's
// `OnceLock` keeps it. Tests use this in place of the environment.
[[nodiscard]] const Watch* wanted_from(std::optional<std::string_view> text);

// The line `say_pick` logs, with the frame and present count given.
[[nodiscard]] std::string pick_text(u64 frame, u64 presented, std::string_view program, u64 table, u32 offset,
                                    u32 slot, std::string_view holds);

// The line `floats` logs, with the frame and present count given.
[[nodiscard]] std::string floats_text(u64 frame, u64 presented, std::string_view program, u64 table,
                                      std::array<f32, 4> values, bool below);

// What `floats` finds: whether the values are said, and whether one is below 1.
struct FloatsChange {
  bool changed = false;
  bool below = false;
};

// The floats last said for the table at `table` and whether `values` are
// said now (the state `floats` keeps, without the line).
[[nodiscard]] FloatsChange floats_change(u64 table, std::array<f32, 4> values);

// Tests: forget the switch, the picks, the floats and the lines said.
// Unlike the Rust's `OnceLock`, this clears the cached switch, so a later
// `wanted()` reads `LARP_WATCH_PICKS` again and may log its line again.
void reset() noexcept;

}  // namespace detail

}  // namespace larp::gpu::pickwatch
