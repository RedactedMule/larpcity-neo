// Diagnostics: who in the title writes the GPU memory we track, and who
// binds root views, by call chain, to find the engine code that knows what
// it writes and how big its buffers are (port of larp-gpu writers.rs at
// 06c7b857).
//
// A guard fault (watch.rs) is the first write to a guarded block of view
// memory since it was copied: its chain is unwound from the faulting context.
// Memory the kernel write-watches takes no fault, so its writers are unknown;
// with `LARP_WRITERS=1` (`observing`) its blocks are made read-only too after
// each refresh, only to take that fault and name the writer
// (watch::observe). Chains are kept per reservation (regions.rs), and each is
// logged at least once. A fault names the byte written exactly (the fault's
// address), so each chain's faults are counted by the creation holding that
// byte (bufobj::seen, either heap), with the buffer object there and what the
// title's events say of the byte at the fault (inside an open write lock,
// final, ended by a write of ours, outside any lock, or memory whose locks
// are not followed); and, since only a block's first write faults, how many
// faults fell in blocks other creations meet too. A chain whose nearest
// frame in the title's image or the layer's module is the layer's is marked:
// a write of the layer's that tells the write watch nothing.
//
// A root view is bound by the title calling the command list (list.rs): its
// chain is the title's frames above our method, taken with `LARP_WRITERS=1`
// only. Addresses are raw; the log's "image mapped base=..." lines turn them
// into offsets in the title's image.
//
// Not wired here: watch.rs, bufobj's diagnostics `seen` module, wcheap.rs's
// `states`, rootsize.rs and regions.rs's `base_of` are not ported yet. Their
// data comes through `Hooks` (filled by `set_hooks`); the list's root-view
// binds call `view` directly, as the Rust does. Until those modules land the
// report counts a fault's creation as none, a reservation as base 0 and a
// write-combined-heap lock as "where locks are not followed" rather than
// guessing. Guard faults and `watch::observe` need watch.rs's handler to call
// `observing` and `fault`; nothing calls them yet. `report` has no caller
// either: copystat.rs, which calls it in the Rust, is not ported.
#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/bufobj.h"

namespace larp::gpu::writers {

// Frames kept per chain.
inline constexpr usize kDepth = 6;
using Chain = std::array<u64, kDepth>;

// What the written byte was in at a fault, as the title's events say.
inline constexpr usize kAts = 5;
inline constexpr usize kAtOpen = 0;
inline constexpr usize kAtFinal = 1;
inline constexpr usize kAtOurs = 2;
inline constexpr usize kAtOutside = 3;
inline constexpr usize kAtUntracked = 4;
extern const std::array<std::string_view, kAts> kAtWords;

// The block watch::observe marks read-only.
inline constexpr usize kBlock = 64 * 1024;

// The creator's bind flags and mem_flags, and whether it was a ring member,
// as bufobj's diagnostics `seen` reads them (`None`: not read).
struct Flags {
  u16 bind = 0;
  u16 mem_flags = 0;
  bool ring = false;
  friend constexpr bool operator==(const Flags&, const Flags&) = default;
  friend constexpr auto operator<=>(const Flags&, const Flags&) = default;
};

// What became of a creation (`bufobj::seen::Verdict`).
struct Verdict {
  enum class Kind : u8 { Registered, Out, Texture, Undecided };
  Kind kind = Kind::Undecided;
  bufobj::Heap heap = bufobj::Heap::WcHeap;  // Registered
  bufobj::Out out = bufobj::Out::GpuWrite;   // Out

  [[nodiscard]] static constexpr Verdict registered(bufobj::Heap heap) noexcept {
    return Verdict{Kind::Registered, heap, bufobj::Out::GpuWrite};
  }
  [[nodiscard]] static constexpr Verdict left_out(bufobj::Out why) noexcept {
    return Verdict{Kind::Out, bufobj::Heap::WcHeap, why};
  }
  [[nodiscard]] static constexpr Verdict texture() noexcept {
    return Verdict{Kind::Texture, bufobj::Heap::WcHeap, bufobj::Out::GpuWrite};
  }
  [[nodiscard]] static constexpr Verdict undecided() noexcept {
    return Verdict{Kind::Undecided, bufobj::Heap::WcHeap, bufobj::Out::GpuWrite};
  }

  // What it became, in words.
  [[nodiscard]] std::string words(bool borrowed) const;
  friend constexpr bool operator==(const Verdict&, const Verdict&) = default;
  friend constexpr auto operator<=>(const Verdict&, const Verdict&) = default;
};

// What names a group of creations: everything but the start and size
// (`bufobj::seen::Kind`).
struct Kind {
  bool borrowed = false;
  Verdict verdict{};
  std::optional<Flags> flags;
  Chain chain{};
  friend bool operator==(const Kind&, const Kind&) = default;
  friend auto operator<=>(const Kind&, const Kind&) = default;
};

// A creation seen in the two heaps (`bufobj::seen::Desc`): its bounds, what
// became of it, its creator's flags and chain.
struct Desc {
  usize start = 0;
  usize len = 0;
  bool borrowed = false;
  Verdict verdict{};
  std::optional<Flags> flags;
  Chain chain{};

  [[nodiscard]] Kind kind() const { return Kind{borrowed, verdict, flags, chain}; }
  // Its bind, mem_flags with the GPU's kind and the readback mark, a ring
  // member, what became of it, its creator.
  [[nodiscard]] static std::string kind_words(const Kind& kind);
  // As `kind_words`, with its start and size first.
  [[nodiscard]] std::string words() const;

  friend bool operator==(const Desc&, const Desc&) = default;
  friend auto operator<=>(const Desc&, const Desc&) = default;
};

// The buffer object at a faulted byte (`bufobj::Object`), as its state there:
// in the class, whether a write lock is open, and why it left the class.
struct ObjectState {
  bool in_class = true;
  bool lock_open = false;
  // Why it left, when `!in_class`. The Rust's is `&'static str`, so this
  // must point at static storage, not at a hook's temporary.
  std::string_view left;

  // `Option<&'static str>`: none while in the class.
  [[nodiscard]] std::optional<std::string_view> left_words() const {
    return in_class ? std::nullopt : std::optional<std::string_view>(left);
  }
};

// The data writers reads from parts not ported yet. A null entry answers
// "unknown": no creation, no reservation, no creation meeting, the title's
// image unknown, no buffer object, and (for `wc_states`) a write-combined
// heap whose locks are not followed.
struct Hooks {
  // bufobj::seen::holding.
  std::optional<Desc> (*creation_at)(usize address) = nullptr;
  // bufobj::seen::meeting(from, to, 0).1: how many creations meet the range.
  usize (*meeting_count)(usize from, usize to, usize most) = nullptr;
  // bufobj::rings::in_title.
  std::optional<bool> (*in_title)(u64 frame) = nullptr;
  // regions::base_of.
  usize (*base_of)(usize address) = nullptr;
  // bufobj::holding: the object there, in the class or not.
  std::optional<ObjectState> (*object_at)(usize address) = nullptr;
  // wcheap::states([(at, end)]).first(): final, open, ours; false: none.
  bool (*wc_states)(usize at, usize end, std::array<u64, 3>& out) = nullptr;
};
void set_hooks(const Hooks& hooks) noexcept;
[[nodiscard]] Hooks hooks() noexcept;

// `LARP_WRITERS=1`: the first write to each 64 KiB block of write-watched
// title memory after a refresh took it is named too, as the writes to view
// memory are. The kernel's write watch stays what the copies go by; the
// read-only blocks only tell who writes. Each such write costs a fault and
// each refresh a protection change per block opened since, so a run with it
// says nothing about frame time. The binders of root views are named with it
// too (`view`).
[[nodiscard]] bool observing() noexcept;

// A guard fault at `at`, from the faulting thread's `context` (a CONTEXT*):
// unwinds the title's frames from it.
void fault(const void* context, usize at) noexcept;

// The title bound a root view at `address` (`compute`, root `slot`): the
// title's frames above ours. `sizeless`: the hooks in the engine's setters
// are in and none of them stored a size for this address. With `observing`
// only: the walk up the stack is made at every bind.
void view(bool compute, u32 slot, u64 address, bool sizeless) noexcept;

// The calling thread's frames outside our module, nearest first.
[[nodiscard]] Chain title_chain() noexcept;

namespace detail {
// `title_chain` from the nearest `frames` frames of the stack, ours among
// them (the template below).
[[nodiscard]] Chain chain_within(usize frames) noexcept;
}  // namespace detail

// `title_chain` from the nearest `Frames` frames of the stack, ours among
// them: for asks made deep in the layer.
template <usize Frames>
[[nodiscard]] Chain title_chain_within() noexcept {
  static_assert(Frames > 0);
  return detail::chain_within(Frames);
}

// A chain as the reports print it.
[[nodiscard]] std::string chain_text(const Chain& chain);

// The module an address lies in (its base), 0 where none.
[[nodiscard]] usize module_of(usize address) noexcept;

// Logs the chains seen since the last report, most frequent first, then
// those no report has shown yet, and starts over.
void report();

namespace detail {

// The environment's answer to a `LARP_WRITERS` value (`None`: not set).
[[nodiscard]] bool switch_is_on(std::optional<std::string_view> value) noexcept;

// The layer's own module (the program's), as writers compares frames.
[[nodiscard]] usize ours() noexcept;

// The layer's frame that made a write, if the chain's nearest frame in the
// title's image or the layer's module is the layer's: its offset.
[[nodiscard]] std::optional<u64> layers_frame(const Chain& chain);

// A chain as bufobj::rings::chain_words prints it.
[[nodiscard]] std::string chain_words(const Chain& chain);

// Counts by what the written byte was in, as the lines print them.
[[nodiscard]] std::string at_words(std::span<const u64, kAts> at);

// A buffer object's state at the last fault, as the lines print it.
[[nodiscard]] std::string object_words(const std::optional<std::optional<std::string_view>>& object);

// The bookkeeping after a fault's chain is unwound, and after a root view's
// bind (tests; `fault` and `view` capture the real stack).
void note_fault(const Chain& chain, usize at);
void note_view(const Chain& chain, bool compute, u32 slot, u64 address, bool sizeless);

// The lines `report` logs, in order, taking what it takes (tests).
[[nodiscard]] std::vector<std::string> report_lines();

// For tests: the switch's answer whatever the environment says (`None`: what
// the environment said).
void force_observing(std::optional<bool> on) noexcept;

// Forgets every chain, creation hit and shown chain, and clears a forced
// observing switch (tests).
void reset() noexcept;

}  // namespace detail

}  // namespace larp::gpu::writers
