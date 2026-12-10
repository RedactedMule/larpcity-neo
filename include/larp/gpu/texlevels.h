// Diagnostics: the textures behind two picture faults, named where the other
// lines only total them (port of larp-gpu texlevels.rs). Counts only; nothing
// here changes what is drawn.
//
// - Texture views stages bind (the table and list entries a stage names,
//   draw.rs's `readable`) whose host texture lacks the bytes of a level inside
//   the view's level range: for a texture of texevents.rs's registry, its
//   levels from the one its last read found all there (`bound`); for a texture
//   object whose host copy the title's events feed, whether pages were missing
//   at its last fill. By texture, most bound first. Programs that pick
//   textures by an index they compute read the heap without a bind: they are
//   not seen here.
// - Host slots made at once to show a registry texture while a list that may
//   run before its first copy was unfinished (what texevents.rs's `hold` does
//   not cover), by what the slot showed, and of them those a list of a
//   submission not finished then had bound through a table entry (`bind`,
//   `submitted`, `in_flight`): a draw that read the new texture before its
//   copy.
//
// The report is the two lines diagnostics builds write per frame (`report`).
//
// Not wired yet: the `diagnostics`-feature call sites in texevents.rs and
// draw.rs (`drawn`, `drawn_object`, `slot_made`, `hold`, the drain's
// `report`) are not ported into the C++ texevents. This module is the whole of
// texlevels.rs, with `TexlevelsHooks` standing in for `host::finished` and for
// the two `tracing` lines; a later wiring of texevents' and draw's diagnostics
// calls `bound`, `exposed`, `bind`, `reset` and `submitted`.
#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "larp/core/base.h"

namespace larp::gpu::texlevels {

// How a bound texture view stands. Registry textures: every viewed level's
// bytes there at its last read; its first copy not drained at the bind (its
// bytes read at the drain, which runs before the list); no read of it ever had
// bytes (its uploads dropped); pages of a viewed level not there at its last
// read (zeros shown). Texture objects the title's events feed: fed; fed, with
// pages not there at its last fill.
inline constexpr usize kFull = 0;
inline constexpr usize kNotDrained = 1;
inline constexpr usize kNever = 2;
inline constexpr usize kMissing = 3;
inline constexpr usize kObjFed = 4;
inline constexpr usize kObjMissing = 5;
// A texture's first level with all bytes there at its last read (texevents'
// `present`): no read of it went into a copy yet.
inline constexpr u32 kNeverRead = 0xFFFF'FFFF;
// Its last read found not even the smallest level's bytes all there.
inline constexpr u32 kNoneThere = 0xFFFF'FFFE;

// Not a kind of its own: a registry view whose first level is finer than the
// host texture holds (the view is clamped to the levels held, so the texture
// is drawn coarser than the title shows it).
inline constexpr usize kClamped = 6;
inline constexpr usize kKinds = 7;

// A texture as the line names it.
struct Tex {
  u64 address = 0;
  u64 bytes = 0;
  u64 width = 0;
  u32 height = 0;
  u32 slices = 0;
  u32 mips = 0;
  u32 format = 0;
  // A registry texture (else a texture object).
  bool registry = false;
  friend constexpr bool operator==(const Tex&, const Tex&) = default;
};

struct TexHash {
  [[nodiscard]] std::size_t operator()(const Tex& t) const noexcept {
    u64 h = t.address;
    const auto mix = [&h](u64 v) {
      h ^= v + 0x9e37'79b9'7f4a'7c15ULL + (h << 6) + (h >> 2);
    };
    mix(t.bytes);
    mix(t.width);
    mix(t.height);
    mix(t.slices);
    mix(t.mips);
    mix(t.format);
    mix(t.registry ? 1 : 0);
    return static_cast<std::size_t>(h);
  }
};

// What a stage bound: the kind (`kFull` and the others), whether the view's
// first level is finer than `held`, the texture (made only if it is named),
// the viewed levels (first, end), the first level the host texture holds, and
// the first level whose bytes were all there at the texture's last read
// (registry; `kNeverRead`, `kNoneThere`; 0 for objects).
void bound(usize kind, bool clamped, std::function<Tex()> tex, std::pair<u32, u32> viewed, u32 held, u32 present);

// What the slot showed when it was made at once from a registry record while a
// list that may run before the new texture's copy was unfinished (as
// texevents' SHOWED_ classes): the same texture, nothing, a texture with the
// record copied into the slot, another texture, the same texture at other
// levels in place, at another address (the last two are held, not made at
// once).
inline constexpr usize kClasses = 6;
inline constexpr usize kShowedSame = 0;
inline constexpr usize kShowedNothing = 1;
inline constexpr usize kShowedCopied = 2;
inline constexpr usize kShowedOther = 3;
inline constexpr usize kShowedInPlace = 4;
inline constexpr usize kShowedMoved = 5;
// For a slot that showed nothing of the registry: whether the record is the
// slot's own (the title's view slot a texture event wrote: a first appearance,
// or the slot again after its texture was released) or a record copied into
// it.
inline constexpr u8 kBeforeOwn = 0;
inline constexpr u8 kBeforeCopied = 1;
inline constexpr usize kBefores = 2;

// A host slot was made at once (`held` false) or held (`held` true) from a
// registry record while a list that may run before the new texture's copy was
// unfinished. `showed`: what it showed; `moved`: the slot's old view is the
// new one but for its address, and (the value) its old texture is still in the
// registry; `before`: for "nothing", what it was made from before;
// `in_flight`: a list of a submission not finished at the write bound the slot
// (`in_flight`). The first 16 made at once and bound in flight are named
// (`name`).
void exposed(usize showed, bool held, std::optional<bool> moved, u8 before, bool in_flight,
             std::function<std::string()> name);

// A draw of the list `list` bound the title slot `handle`, a texture view,
// through a table entry: its host slot, which the list reads when it runs. (A
// list entry is a slot of the list's own, made at the bind: a later write to
// the title's slot does not reach it.)
void bind(usize list, u64 handle);

// The list `list` was reset: its binds are forgotten.
void reset(usize list);

// The list `list` runs in submission `number`: the slots its table entries
// bound are stamped with it.
void submitted(usize list, u64 number);

// Whether a list of a submission after the last finished and before `before`
// (the first submission whose lists the new texture's copy goes ahead of)
// bound the title slot `handle`.
[[nodiscard]] bool in_flight(u64 handle, u64 before);

// The two lines, per frame.
void report(f64 frames);

struct TexlevelsHooks {
  // host::finished: the last finished submission (null: 0).
  u64 (*host_finished)() = nullptr;
  // The report's lines, at debug (null: written with log_text at Debug).
  void (*debug)(std::string_view line) = nullptr;
  // A slot made at once and bound in flight, at warn (null: log_text at Warn).
  void (*warn)(std::string_view line) = nullptr;
};
void set_texlevels_hooks(const TexlevelsHooks& hooks) noexcept;
[[nodiscard]] const TexlevelsHooks& texlevels_hooks() noexcept;

namespace detail {

// Tests: every counter and map, forgotten.
void reset();

}  // namespace detail

}  // namespace larp::gpu::texlevels
