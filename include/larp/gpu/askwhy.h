// Diagnostics: why the refreshes of host copies ask what was written
// (port of larp-gpu askwhy.rs at 06c7b857; `LARP_ASK_WHY=1`, diagnostics
// builds; off by default). Nothing here changes what the layer does.
//
// The unit is one call of `Shadow::update` (or `Shadow::take_exact`, the
// by-size path, which never asks) from the submission's batch
// (host.rs's `Batch::update`). The batch merges every refresh step of one
// copy between two flushes into one span: those steps are the unit's
// *members*. Each step carries who scheduled it and how many bytes the
// title's call declares the reader may read (`Ask`, given to
// `Shadow::refresh` by every caller); a unit's tag is its first member's.
//
// Per unit: the reservation of its span (`regions`), whether and how often
// it asked (`watch::writes`, beside `regions::asked`), the ranges it asked
// about and their time, the bytes said written (pages copied as never copied
// or written since), or why it asked nothing; the bytes asked about split by
// the members' declared bytes and by what the title's events say about them
// (the write-combined heap's buffers, from a registry kept from the hooks of
// `wcheap`; the coherent heap's by the creation holding them,
// `bufobj::seen`), and the one reason. Per host copy the same classes, and
// the creation at its start in either heap (bind, mem_flags with the GPU's
// kind and the readback mark, a ring member, what became of it, the buffer
// object there, its creator); every copy that asked about 0.1 MB a frame or
// more is listed, and every copy that asked at all by the kind of creation
// at its start. Logged in the frame lines (`report`).
//
// Not wired yet: host.rs's `Batch` (which calls `begin`/`end` around a
// copy's `update`/`take_exact`), the `diagnostics`-feature calls in
// shadow.rs (`asked`, `said`, `whole`, `busy`, `finals`) and the
// `copystat::report` call to `report` are not ported. The registries this
// module reads for its report are diagnostics-only parts of regions.rs
// (`wc_heap_parts`, `base_of`, `describe`), wcheap.rs (`registry`,
// `meeting`, `states`, `any_buffer`) and bufobj/seen.rs (`holding`,
// `meeting`), none of which is ported; `Hooks` stands in for them, and with
// its entries unfilled the report sees no write-combined buffer and no
// creation. `bufobj::at` and `regions::in_coherent` are the ported ones and
// are used directly. The header says so; nothing is faked.
#pragma once

#include <array>
#include <compare>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/bufobj.h"
#include "larp/gpu/shadow_copy.h"

namespace larp::gpu::askwhy {

// Who scheduled a refresh of a host copy.
enum class Who : u8 {
  RootSrvSized,
  RootSrv,
  RootCbv,
  RootUav,
  Vertex,
  Index,
  TableSrv,
  TableUav,
  TableCbv,
  TableOther,
  HeapViews,
  Indirect,
  CopySource,
  CopyDest,
  Fill,
  RtRange,
  RtWhole,
};

inline constexpr usize kWhos = 17;
// The classes in a few words.
inline constexpr std::array<std::string_view, kWhos> kWhoWords = {
    "root SRV with an engine size",
    "root SRV without a size",
    "root CBV",
    "root UAV",
    "vertex buffer",
    "index buffer",
    "table SRV",
    "table UAV",
    "table CBV",
    "table view of another kind",
    "view heap picked by index (declared: the span of the copy's views)",
    "indirect arguments",
    "title copy source",
    "title copy destination",
    "fill or copy on the card",
    "ray-tracing builder range",
    "ray-tracing whole copy",
};

// `u64::MAX`: unknown.
inline constexpr u64 kUnknownDeclared = ~u64{0};

// What a refresh was scheduled for: who, and the bytes from its address the
// title's call declares (none: no size is known).
struct Ask {
  Who who = Who::RootSrvSized;
  // `kUnknownDeclared`: unknown.
  u64 declared = kUnknownDeclared;

  // With `declared`, or `kUnknownDeclared` for none.
  [[nodiscard]] static constexpr Ask make(Who who, std::optional<u64> declared) noexcept {
    return Ask{who, declared.value_or(kUnknownDeclared)};
  }
  // Declaring `bytes`.
  [[nodiscard]] static constexpr Ask sized(Who who, u64 bytes) noexcept { return Ask{who, bytes}; }
  // With no size known.
  [[nodiscard]] static constexpr Ask sizeless(Who who) noexcept { return Ask{who, kUnknownDeclared}; }

  // Who asked, in words.
  [[nodiscard]] constexpr std::string_view who_words() const noexcept { return kWhoWords[static_cast<usize>(who)]; }
  // Who asked.
  [[nodiscard]] constexpr Who asked_by() const noexcept { return who; }
  // The bytes the title's call declares, if it declares any.
  [[nodiscard]] constexpr std::optional<u64> declared_bytes() const noexcept {
    return declared != kUnknownDeclared ? std::optional<u64>(declared) : std::nullopt;
  }
};

// The title's frames above a creation (writers.rs's DEPTH).
inline constexpr usize kChainDepth = 6;

// What became of a creation (bufobj/seen.rs's Verdict).
struct Verdict {
  enum class Kind : u8 { Registered, Out, Texture, Undecided };
  Kind kind = Kind::Undecided;
  // For Registered.
  bufobj::Heap heap = bufobj::Heap::WcHeap;
  // For Out.
  bufobj::Out out = bufobj::Out::GpuWrite;

  friend constexpr bool operator==(const Verdict&, const Verdict&) = default;
  friend constexpr auto operator<=>(const Verdict&, const Verdict&) = default;
};

// A creation seen in the two heaps, as the finders name it
// (bufobj/seen.rs's Desc).
struct SeenDesc {
  usize start = 0;
  usize len = 0;
  bool borrowed = false;
  Verdict verdict;
  // Bind flags, mem_flags, a ring member (false: not read).
  bool has_flags = false;
  u16 bind = 0;
  u16 mem_flags = 0;
  bool ring = false;
  std::array<u64, kChainDepth> chain{};

  friend constexpr bool operator==(const SeenDesc&, const SeenDesc&) = default;

  // What names a group of creations: everything but the start and size.
  struct Kind {
    bool borrowed = false;
    Verdict verdict;
    bool has_flags = false;
    u16 bind = 0;
    u16 mem_flags = 0;
    bool ring = false;
    std::array<u64, kChainDepth> chain{};

    friend constexpr bool operator==(const Kind&, const Kind&) = default;
    friend constexpr auto operator<=>(const Kind&, const Kind&) = default;
  };

  [[nodiscard]] Kind kind() const noexcept {
    return Kind{borrowed, verdict, has_flags, bind, mem_flags, ring, chain};
  }

  // As `kind_words`, with its start and size first.
  [[nodiscard]] std::string words() const;
  // Its bind, mem_flags with the GPU's kind and the readback mark, a ring
  // member, what became of it, its creator.
  [[nodiscard]] static std::string kind_words(const Kind& kind);
};

// A buffer the creation hook saw in the write-combined heap (wcheap.rs's
// Buf, the fields askwhy reads).
struct WcBuf {
  usize start = 0;
  usize len = 0;
  u16 bind = 0;
  bool initial_data = false;
  // Write locks opened on it.
  u64 write_locks = 0;
  // The GPU's from its creation.
  bool taken = false;
  // Of a taken buffer: write locks closed, each sending it up whole.
  u64 lock_uploads = 0;

  friend constexpr bool operator==(const WcBuf&, const WcBuf&) = default;
};

// The creations sharing a byte with a range, and the count of all of them
// (bufobj/seen.rs's `meeting`).
struct SeenMeeting {
  std::vector<SeenDesc> descs;
  usize count = 0;
};

// What this module asks of parts not ported yet. None filled: the report
// sees no write-combined heap parts or buffers, no reservation names and no
// creations, so its classes are "elsewhere", "in no buffer" and "in no
// creation seen"; `debug` unset writes through `log_text` at Debug.
struct Hooks {
  // regions.rs's `wc_heap_parts`: the parts of `[from, to)` in the
  // write-combined heap, in order.
  std::vector<std::pair<usize, usize>> (*wc_heap_parts)(usize from, usize to) = nullptr;
  // regions.rs's `base_of`: the base of the smallest reservation holding
  // `address`, 0 if none does.
  usize (*base_of)(usize address) = nullptr;
  // regions.rs's `describe`: the reservation at `base` in words.
  std::string (*describe)(usize base) = nullptr;
  // wcheap.rs's `registry`: the heap's buffers by start.
  std::vector<WcBuf> (*wcheap_buffers)() = nullptr;
  // wcheap.rs's `states`: per piece of `pieces` (in order, apart, in the
  // heap), its bytes in final ranges, inside an open lock, and ended by a
  // write of ours.
  std::vector<std::array<usize, 3>> (*wcheap_states)(std::span<const std::pair<usize, usize>> pieces) = nullptr;
  // wcheap.rs's `any_buffer`: whether the creation hook saw any buffer.
  bool (*wcheap_any_buffer)() = nullptr;
  // bufobj/seen.rs's `holding`: the innermost creation holding `address`.
  std::optional<SeenDesc> (*seen_holding)(usize address) = nullptr;
  // bufobj/seen.rs's `meeting`: the creations sharing a byte with `[from,
  // to)`, by start (at most `most`; the count of all of them).
  SeenMeeting (*seen_meeting)(usize from, usize to, usize most) = nullptr;
  // bufobj/rings.rs's `in_title`: whether `frame` is an address in the
  // title's module (null: unknown, printed without the prefix).
  std::optional<bool> (*in_title)(u64 frame) = nullptr;
  // The report's lines, at debug (null: written with log_text at Debug).
  void (*debug)(std::string_view line) = nullptr;
};
void set_hooks(const Hooks& hooks) noexcept;
// A copy under the table's lock: a hook installed while a report runs must
// not be swapped under a call in flight.
[[nodiscard]] Hooks hooks() noexcept;

// Whether the table is kept (`LARP_ASK_WHY=1`). Off, nothing here is
// reached past this test.
[[nodiscard]] bool on();

// ----- The unit in progress, per thread -----

// A unit begins on this thread (`Batch::update`, with `on`).
void begin();
// The unit asked which pages of `[first, last)` were written, in `us`.
void asked(usize first, usize last, u64 us);
// The unit copied `bytes` as never copied before or said written.
void said(usize bytes);
// The unit copied `bytes` whole, asking nothing.
void whole(usize bytes);
// The unit left `bytes` alone under shader writes.
void busy(usize bytes);
// The unit met `bytes` in final ranges.
void finals(usize bytes);

// Which path a unit took.
enum class Unit : u8 { Update, Exact };

// One refresh step the unit merged: address, bytes, and what it was asked
// for.
//
// Gap: the Rust threads a real `Ask` (`Who` plus `declared`) from every
// draw/shadow call site. The ported shadow_copy still carries only a `u32`
// tag, so the current callers would pass a zero tag; `end` would then see
// `Who::RootSrvSized` and an unknown declared size. The field is honest
// (nothing is invented here); widening shadow_copy is the missing producer.
struct Member {
  usize address = 0;
  usize len = 0;
  Ask ask;
};

// A unit of `shadow` over `[from, to)` ended (host.rs's `Batch::update`),
// its `members` the refresh steps it merged, in order. For `Unit::Update`
// what `begin` opened on this thread is closed.
void end(const shadow::Shadow& shadow, usize from, usize to, const std::vector<Member>& members, Unit unit);

// The frame lines (from copystat.rs, after the final ranges').
void report(f64 frames);

namespace detail {

// Tests: forget the counters, the unit in progress and the switch.
void reset() noexcept;

// `on` for `value` in place of the environment's (none: not set): read
// once, then the same answer for every call, as the Rust's `OnceLock` keeps
// it. Tests use this in place of the environment.
bool on_from(std::optional<std::string_view> value);

// The intervals as the Rust's private `union` leaves them: sorted, joined,
// empty ranges dropped.
[[nodiscard]] std::vector<std::pair<usize, usize>> range_union(std::vector<std::pair<usize, usize>> v);
// `a` without `b` (both sorted and joined).
[[nodiscard]] std::vector<std::pair<usize, usize>> range_minus(const std::vector<std::pair<usize, usize>>& a,
                                                               const std::vector<std::pair<usize, usize>>& b);
// Bytes of `[a, b)` inside `v` (sorted and joined).
[[nodiscard]] u64 range_over(const std::vector<std::pair<usize, usize>>& v, usize a, usize b);

}  // namespace detail

}  // namespace larp::gpu::askwhy
