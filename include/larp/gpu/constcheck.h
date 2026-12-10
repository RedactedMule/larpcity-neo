// Diagnostics: whether the constants a list reads in the heap view hold from
// its submission until the card has run it (port of larp-gpu constcheck.rs at
// 06c7b857).
//
// A table's constant view in the title's graphics heap is read by the card in
// the heap view, the fed heap's card buffer (draw's `table_constants`,
// HostHeap::heap_view, heapfeed), when the card runs the draw. A fill of the
// list's scratch memory reads the same bytes from title memory on the CPU when
// the list is submitted. What the title writes reaches the card buffer by the
// feed's copies, which the copy queue runs without waiting for lists sent
// before them. The two give a draw the same constants only if nothing writes
// the bytes in between.
//
// Each range a list names so is kept once. Its bytes are copied when the list
// is submitted (`Held::take`), where a fill reads them, and compared with the
// title's memory when the list has run (`Held::compare`), before the title is
// told so (the fence signals and bottom-of-pipe writes behind it follow). A
// range that differs then was written, by the title or by a shader, while a
// list that reads it was not yet reported run.
//
// And whether a stage reads such a view past its size (`read_past`): the
// console's view carries its size, and the host's constant buffer view that
// read it before had room up to the next 256 bytes; the heap view has no size,
// and a read past it gets the title's bytes that follow.
//
// The Rust builds all of this with its `diagnostics` feature. Every caller of
// it in that build is a host-list part that is not ported yet (the list's
// `heap_constants` field, its `take` at the submission and `compare` at the
// read-back, draw's constant-view note and its read-past check, and host's
// report line), so nothing here is wired yet: a future host-list port keeps a
// `Held` and calls `note`, `take`, `compare` and `reuse` at the same points.
//
// The parts it asks of modules not ported yet go through one narrow table,
// `ConstcheckHooks`: watch's `title_memory_reading_now` and titleviews'
// `shown` (both unported), and regions' `base_of` and `describe` (the Rust's
// diagnostics-only halves, left out of regions.h). Until those hooks are set,
// a range is not read (`readable` says no), and a differing range's log line
// names its address alone instead of the reservation that holds it.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::constcheck {

// What watch::title_memory_reading_now gives: a handle that holds the span's
// mapping still until it is let go. Its contents are not inspected.
using Reading = std::shared_ptr<void>;

// What this module asks of parts not ported yet. Null: the part is not there.
struct ConstcheckHooks {
  // watch::title_memory_reading_now(at, len): a handle that keeps `[at, at +
  // len)` mapped, or null where it cannot be read now without waiting.
  Reading (*title_memory_reading_now)(usize at, usize len) = nullptr;
  // titleviews::shown(at, len): whether the runtime's views show every byte of
  // `[at, at + len)` now.
  bool (*titleviews_shown)(usize at, usize len) = nullptr;
  // regions::base_of(at): the start of the smallest reservation that holds
  // `at` (regions.rs's diagnostics-only half).
  usize (*regions_base_of)(usize at) = nullptr;
  // regions::describe(base): the reservation at `base` in words.
  std::string (*regions_describe)(usize at) = nullptr;
};
void set_constcheck_hooks(const ConstcheckHooks& hooks) noexcept;
[[nodiscard]] ConstcheckHooks constcheck_hooks() noexcept;

// The ranges of constants a list reads in the heap view since its reset, and
// what they held when it was submitted.
class Held {
 public:
  // A bind of `pipeline` names `size` bytes of constants at `address` in the
  // heap view.
  void note(u64 address, u32 size, usize pipeline);
  // At the list's submission: the ranges' bytes as they are now.
  void take();
  // Once the list has run: each range's bytes now against those of the
  // submission.
  void compare();
  // At the list's reset.
  void reuse();

  // The first address and the end of the ranges together.
  [[nodiscard]] std::pair<u64, u64> span() const noexcept;
  // Tests: the ranges kept, (address, size, pipeline).
  [[nodiscard]] const std::vector<std::tuple<u64, u32, usize>>& ranges() const noexcept { return ranges_; }
  // Tests: the bytes taken at the submission, ranges one after another.
  [[nodiscard]] const std::vector<u8>& bytes() const noexcept { return bytes_; }
  // Tests: the frame and time of the submission, if one was taken.
  [[nodiscard]] bool taken() const noexcept { return taken_.has_value(); }

 private:
  struct SeenHash {
    [[nodiscard]] usize operator()(const std::pair<u64, u32>& key) const noexcept {
      const u64 h = static_cast<u64>(key.first) ^ (static_cast<u64>(key.second) << 32);
      return static_cast<usize>(h ^ (h >> 32));
    }
  };
  struct Taken {
    u64 frame = 0;
    std::chrono::steady_clock::time_point when{};
  };

  std::vector<std::tuple<u64, u32, usize>> ranges_;
  std::unordered_set<std::pair<u64, u32>, SeenHash> seen_;
  // The ranges' bytes at the submission, one after the other in the order of
  // `ranges_`; empty if they were not read.
  std::vector<u8> bytes_;
  // The frame and the time of the submission.
  std::optional<Taken> taken_;
};

// A bind's constant view in the heap view (`size` bytes at `address`) that its
// stage reads (`place`: the stage, the table's root parameter, the view's
// dword in the table) up to byte `end` at offsets fixed in its code and
// `computed` times at offsets the code computes (HostShader::constant_reads):
// counted, and said once per place if a read can pass the size. `program`
// names the stage.
struct Place {
  usize stage = 0;
  u8 slot = 0;
  u32 dword = 0;
  friend bool operator==(const Place&, const Place&) = default;
};
void read_past(const Place& place, u64 address, u32 size, u32 end, u32 computed,
               const std::function<std::string()>& program);

// The report's line, per frame.
void line(f64 frames);

namespace detail {

// Since the last report: ranges compared; ranges whose span of title memory
// could not be read in place (not compared); ranges that differ in the
// transient pool and elsewhere, of all of them those off 256 bytes, and their
// bytes that differ; lists with a range that differs; frames in which such a
// list was found.
enum Count : usize {
  kCompared = 0,
  kNotRead,
  kDifferentTransient,
  kDifferentElsewhere,
  kDifferentOff256,
  kDifferentBytes,
  kLists,
  kFrames,
  kCounts,
};

// Since the last report, of a bind's constant views in the heap view that its
// stage reads: views; those read at fixed offsets past their size, and of them
// past their room on 256 bytes; those read at offsets the code computes.
enum PastCount : usize { kPastViews = 0, kPastFixed, kPastRoom, kPastComputed, kPastCounts };

// One size of differing range since the start: how many differ, and how many
// were said.
struct SizeCount {
  u32 size = 0;
  bool transient = false;
  u64 n = 0;
  u32 said = 0;
};

// The counts as they stand (tests); `counts` and `past` do not reset them.
[[nodiscard]] std::array<u64, kCounts> counts() noexcept;
[[nodiscard]] std::array<u64, kPastCounts> past() noexcept;
[[nodiscard]] std::vector<SizeCount> sizes();
// The places said so far, of each of the two (read past the size; read at
// computed offsets only).
[[nodiscard]] std::array<usize, 2> past_said();
// Everything back to the start (tests). The hooks are kept.
void reset() noexcept;

}  // namespace detail

}  // namespace larp::gpu::constcheck
