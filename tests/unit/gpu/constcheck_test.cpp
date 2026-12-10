// New tests for constcheck.rs's behaviour: the ranges a list keeps (once, before its
// submission), the bytes taken there and compared after the run, the counts
// (transient pool and elsewhere, off 256 bytes, bytes, lists and frames), the
// lines said for each size, and the views read past their size.
#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/constcheck.h"
#include "larp/gpu/regions.h"

#define CK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace cc = larp::gpu::constcheck;
namespace cd = larp::gpu::constcheck::detail;
namespace rg = larp::gpu::regions;

namespace {

// Title memory these tests read: 512 bytes on a 256-byte boundary, so a range
// at its start is on 256 bytes and one at +1 is off.
alignas(256) std::array<u8, 512> g_memory{};

bool g_reading = true;
bool g_shown = true;
int g_reading_calls = 0;
int g_shown_calls = 0;
int g_base_of_calls = 0;
int g_describe_calls = 0;
int g_program_calls = 0;
usize g_span_from = 0;
usize g_span_to = 0;

u64 title() { return static_cast<u64>(reinterpret_cast<uptr>(g_memory.data())); }

std::shared_ptr<void> reading_now(usize at, usize len) {
  ++g_reading_calls;
  const usize base = static_cast<usize>(reinterpret_cast<uptr>(g_memory.data()));
  if (!g_reading || at < base || len > g_memory.size() || at - base > g_memory.size() - len) return nullptr;
  g_span_from = at;
  g_span_to = at + len;
  return std::make_shared<int>(0);
}

bool shown(usize, usize) {
  ++g_shown_calls;
  return g_shown;
}

usize base_of(usize at) {
  ++g_base_of_calls;
  return at;
}

std::string describe(usize) {
  ++g_describe_calls;
  return "the transient pool";
}

void install_hooks() {
  cc::ConstcheckHooks hooks;
  hooks.title_memory_reading_now = &reading_now;
  hooks.titleviews_shown = &shown;
  hooks.regions_base_of = &base_of;
  hooks.regions_describe = &describe;
  cc::set_constcheck_hooks(hooks);
}

void reset_all() {
  cc::detail::reset();
  rg::detail::reset();
  g_memory.fill(0);
  g_reading = true;
  g_shown = true;
  g_reading_calls = 0;
  g_shown_calls = 0;
  g_base_of_calls = 0;
  g_describe_calls = 0;
  g_program_calls = 0;
  g_span_from = 0;
  g_span_to = 0;
  install_hooks();
}

// A differing range of `size` bytes at `address`, from the bytes taken before
// the write to those after it.
void differ_one(cc::Held& held, u64 address, u32 size, u8 written) {
  held.reuse();
  held.note(address, size, 0x17);
  held.take();
  const usize at = static_cast<usize>(address - title());
  const u8 before = g_memory[at];
  g_memory[at] = written;
  held.compare();
  g_memory[at] = before;
}

}  // namespace

TEST(gpu_constcheck_note_keeps_ranges_once_before_the_submission) {
  reset_all();
  cc::Held held;
  held.note(title(), 16, 0x10);
  held.note(title(), 16, 0x11);  // the same range again, another bind
  held.note(title() + 16, 0, 0x12);  // nothing of it
  held.note(title() + 16, 8, 0x13);
  CK(held.ranges().size() == 2);
  CK(std::get<0>(held.ranges()[0]) == title() && std::get<1>(held.ranges()[0]) == 16);
  CK(std::get<0>(held.ranges()[1]) == title() + 16 && std::get<1>(held.ranges()[1]) == 8);

  // The span is the first address through the last end.
  CK(held.span() == std::pair<u64, u64>{title(), title() + 24});

  // At the submission: the bytes of each range, one after the other, read
  // over the whole span in one ask.
  g_memory[0] = 1;
  g_memory[16] = 2;
  held.take();
  CK(held.taken());
  CK(g_reading_calls == 1 && g_span_from == static_cast<usize>(title()) && g_span_to == static_cast<usize>(title()) + 24);
  CK(held.bytes().size() == 24 && held.bytes()[0] == 1 && held.bytes()[16] == 2);

  // A bind after the submission adds nothing; only the next reset does.
  held.note(title() + 24, 4, 0x14);
  CK(held.ranges().size() == 2);
  held.compare();
  CK(held.ranges().empty() && held.bytes().empty() && !held.taken());
  held.note(title() + 24, 4, 0x14);
  CK(held.ranges().size() == 1);
  held.reuse();
  CK(held.ranges().empty() && !held.taken());
  cc::detail::reset();
}

TEST(gpu_constcheck_compare_counts_unchanged_and_changed_ranges) {
  reset_all();
  cc::Held held;
  held.note(title(), 16, 0x10);
  held.note(title() + 16, 8, 0x11);
  held.take();
  g_memory[3] = 0xAB;
  held.compare();

  const auto c = cd::counts();
  CK(c[cd::kCompared] == 2 && c[cd::kNotRead] == 0);
  CK(c[cd::kDifferentTransient] == 0 && c[cd::kDifferentElsewhere] == 1);
  CK(c[cd::kDifferentOff256] == 0);  // the first address is on 256 bytes
  CK(c[cd::kDifferentBytes] == 1);
  CK(c[cd::kLists] == 1 && c[cd::kFrames] == 1);
  CK(g_base_of_calls == 1 && g_describe_calls == 1);

  // A second differing list in the same frame is not another frame.
  differ_one(held, title(), 4, 0xCD);
  const auto again = cd::counts();
  CK(again[cd::kLists] == 2 && again[cd::kFrames] == 1 && again[cd::kDifferentElsewhere] == 2);

  // An unchanged range differs in nothing.
  held.reuse();
  held.note(title(), 4, 0x17);
  held.take();
  held.compare();
  CK(cd::counts()[cd::kCompared] == 4 && cd::counts()[cd::kDifferentElsewhere] == 2);
  cc::detail::reset();
}

TEST(gpu_constcheck_not_read_is_counted_not_compared) {
  reset_all();
  cc::Held held;
  held.note(title(), 16, 0x10);
  g_shown = false;
  held.take();
  CK(held.taken() && held.bytes().empty());
  held.compare();
  CK(cd::counts()[cd::kNotRead] == 1 && cd::counts()[cd::kCompared] == 0);
  CK(cd::counts()[cd::kLists] == 0 && g_shown_calls == 1);

  // No way to read at all: the views are not asked.
  cc::detail::reset();
  held.reuse();
  held.note(title(), 16, 0x10);
  g_shown = true;
  g_reading = false;
  held.take();
  held.compare();
  CK(cd::counts()[cd::kNotRead] == 1 && g_reading_calls == 2 && g_shown_calls == 1);

  // Hooks not set: nothing is read either.
  cc::detail::reset();
  cc::set_constcheck_hooks({});
  held.reuse();
  held.note(title(), 16, 0x10);
  held.take();
  held.compare();
  CK(cd::counts()[cd::kNotRead] == 1 && held.bytes().empty());
  cc::detail::reset();
}

TEST(gpu_constcheck_transient_pool_and_off_256) {
  reset_all();
  // The range lies in a reservation marked GPU execute-read: the transient
  // pool.
  rg::reserved(static_cast<usize>(title()), 0x100, 0x2000, 0x27, 0x8000, false);
  cc::Held held;
  differ_one(held, title() + 1, 4, 0x5A);
  auto c = cd::counts();
  CK(c[cd::kDifferentTransient] == 1 && c[cd::kDifferentElsewhere] == 0);
  CK(c[cd::kDifferentOff256] == 1 && c[cd::kDifferentBytes] == 1);
  CK(cd::sizes().size() == 1 && cd::sizes()[0].transient);

  // The same address outside any reservation is elsewhere; on 256 bytes.
  rg::detail::reset();
  cc::detail::reset();
  held.reuse();
  differ_one(held, title(), 4, 0x5B);
  c = cd::counts();
  CK(c[cd::kDifferentTransient] == 0 && c[cd::kDifferentElsewhere] == 1);
  CK(c[cd::kDifferentOff256] == 0 && c[cd::kDifferentBytes] == 1);
  CK(cd::sizes().size() == 1 && !cd::sizes()[0].transient);
  cc::detail::reset();
  rg::detail::reset();
}

TEST(gpu_constcheck_lines_are_said_for_each_size_six_times_and_ninety_six_in_all) {
  reset_all();
  cc::Held held;
  // Ten differing ranges of one size: the first six are said.
  for (int i = 0; i < 10; ++i) differ_one(held, title(), 4, static_cast<u8>(i + 1));
  auto sizes = cd::sizes();
  CK(sizes.size() == 1 && sizes[0].size == 4 && sizes[0].n == 10 && sizes[0].said == 6);
  CK(cd::counts()[cd::kDifferentElsewhere] == 10);
  CK(cd::counts()[cd::kLists] == 10 && cd::counts()[cd::kFrames] == 1);

  // Seventeen more sizes, six each if there were room: 96 lines in all.
  u8 value = 0x80;
  for (int i = 0; i < 17; ++i)
    for (int j = 0; j < 6; ++j) differ_one(held, title(), 8 + 4 * static_cast<u32>(i), ++value);
  sizes = cd::sizes();
  u32 all = 0;
  for (const cd::SizeCount& s : sizes) all += s.said;
  CK(all == 96);
  const auto last = std::find_if(sizes.begin(), sizes.end(), [](const cd::SizeCount& s) { return s.size == 72; });
  CK(last != sizes.end() && last->said == 0);
  cc::detail::reset();
}

TEST(gpu_constcheck_read_past_counts_and_says_once_per_place) {
  reset_all();
  const auto program = [] {
    ++g_program_calls;
    return std::string("a program");
  };

  const cc::Place place{0x1000, 2, 7};
  // Read within the size at fixed offsets only: counted, not said.
  cc::read_past(place, title(), 64, 64, 0, program);
  CK(cd::past()[cd::kPastViews] == 1 && cd::past()[cd::kPastFixed] == 0);
  CK(cd::past()[cd::kPastRoom] == 0 && cd::past()[cd::kPastComputed] == 0);
  CK(cd::past_said() == std::array<usize, 2>{0, 0} && g_program_calls == 0);

  // Past the size, within the room on 256 bytes: said once, though asked
  // twice.
  cc::read_past(place, title(), 64, 68, 0, program);
  cc::read_past(place, title(), 64, 68, 0, program);
  CK(cd::past()[cd::kPastViews] == 3 && cd::past()[cd::kPastFixed] == 2);
  CK(cd::past()[cd::kPastRoom] == 0 && cd::past_said()[0] == 1 && g_program_calls == 1);

  // Past the room on 256 bytes.
  const cc::Place room{0x2000, 3, 9};
  cc::read_past(room, title(), 300, 600, 0, program);
  CK(cd::past()[cd::kPastFixed] == 3 && cd::past()[cd::kPastRoom] == 1);
  CK(cd::past_said()[0] == 2 && g_program_calls == 2);

  // Read at computed offsets only: the other list.
  const cc::Place computed{0x3000, 1, 2};
  cc::read_past(computed, title(), 64, 64, 3, program);
  CK(cd::past()[cd::kPastComputed] == 1 && cd::past_said()[1] == 1 && g_program_calls == 3);

  // The most said of each: 64 read past their size, 32 at computed offsets
  // only.
  for (usize i = 0; i < 70; ++i)
    cc::read_past(cc::Place{0x4000 + i, 0, 0}, title(), 4, 8, 0, program);
  CK(cd::past_said()[0] == 64);
  for (usize i = 0; i < 40; ++i)
    cc::read_past(cc::Place{0x5000 + i, 0, 0}, title(), 4, 4, 1, program);
  CK(cd::past_said()[1] == 32);
  cc::detail::reset();
  CK(cd::past_said() == std::array<usize, 2>{0, 0});
}

TEST(gpu_constcheck_line_takes_the_counts_and_past_not_the_sizes) {
  reset_all();
  cc::Held held;
  differ_one(held, title(), 4, 0x11);
  cc::read_past(cc::Place{1, 0, 0}, title(), 4, 8, 0, [] { return std::string("p"); });
  CK(cd::counts()[cd::kLists] == 1 && cd::past()[cd::kPastViews] == 1);

  cc::line(2.0);
  const auto counts = cd::counts();
  const auto past = cd::past();
  CK(std::all_of(counts.begin(), counts.end(), [](u64 n) { return n == 0; }));
  CK(std::all_of(past.begin(), past.end(), [](u64 n) { return n == 0; }));
  // Sizes are since the start and stay; the places said stay too.
  CK(cd::sizes().size() == 1 && cd::sizes()[0].n == 1 && cd::sizes()[0].said == 1);
  CK(cd::past_said()[0] == 1);

  // Nothing to say is a line too.
  cc::line(1.0);
  CK(cd::sizes().size() == 1);
  // The hooks are kept.
  CK(cc::constcheck_hooks().titleviews_shown == &shown);
  cc::detail::reset();
}
