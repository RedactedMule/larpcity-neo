// Frame pacing: the tick arithmetic exactly, and waits on a 2 ms clock.
#include <atomic>
#include <chrono>

#include "check.h"
#include "larp/gpu/frame.h"

using namespace larp;
namespace fr = larp::gpu::frame;
using std::chrono::nanoseconds;

TEST(gpu_frame_next_tick_arithmetic) {
  const nanoseconds i(1000);
  // 2.5 intervals in: the next tick is 3, half an interval away.
  auto n = fr::detail::next_tick(0, i, nanoseconds(2500), 0);
  CHECK(n.tick == 3 && n.wait == nanoseconds(500));
  // Exactly on a tick: the next one, a whole interval away.
  n = fr::detail::next_tick(0, i, nanoseconds(2000), 0);
  CHECK(n.tick == 3 && n.wait == nanoseconds(1000));
  // A wait for this kind already ended on tick 7: never the same tick again.
  n = fr::detail::next_tick(0, i, nanoseconds(2500), 7);
  CHECK(n.tick == 8 && n.wait == nanoseconds(5500));
  // Ticks go on across interval changes (`first`).
  n = fr::detail::next_tick(40, i, nanoseconds(100), 0);
  CHECK(n.tick == 41 && n.wait == nanoseconds(900));
  // A zero interval counts as 1 ns.
  n = fr::detail::next_tick(0, nanoseconds(0), nanoseconds(5), 0);
  CHECK(n.tick == 6 && n.wait == nanoseconds(1));
}

// Upstream larp #3556: the two tests of its frame.rs.
TEST(gpu_frame_the_cap_paces_in_place_of_a_stale_interval) {
  const nanoseconds sixtieth = fr::kSixtieth;
  CHECK(fr::detail::paced(sixtieth, 30) == nanoseconds(33'333'333));
  CHECK(fr::detail::paced(sixtieth, 40) == std::chrono::milliseconds(25));
  // No cap seen: the title's own.
  CHECK(fr::detail::paced(sixtieth, 0) == sixtieth);
}

TEST(gpu_frame_the_clock_keeps_to_the_cap_and_to_the_title_without_one) {
  using std::chrono::microseconds;
  using std::chrono::milliseconds;
  fr::detail::reset();
  // A cap seen before the clock is made by a wait.
  fr::set_cap(40);
  CHECK(!fr::detail::interval());
  u64 token = 0;
  (void)fr::wait(nullptr, fr::kOrigin, 0, nullptr, 0, &token);
  CHECK(fr::detail::interval() == std::optional<nanoseconds>(milliseconds(25)));
  // The title asking for another interval does not undo it.
  CHECK(fr::set_interval(nullptr, nullptr, 33'333, 0, 0) == fr::kOk);
  CHECK(fr::detail::interval() == std::optional<nanoseconds>(milliseconds(25)));
  // Another cap in the run takes effect at once.
  fr::set_cap(120);
  CHECK(fr::detail::interval() == std::optional<nanoseconds>(nanoseconds(8'333'333)));
  // The cap taken away: the title's last interval again.
  fr::set_cap(0);
  CHECK(fr::detail::interval() == std::optional<nanoseconds>(microseconds(33'333)));
  fr::detail::reset();
}

TEST(gpu_frame_repeated_intervals_keep_the_elapsed_ticks) {
  using namespace std::chrono;
  fr::detail::reset();
  CHECK(!fr::detail::clock_start());
  CHECK(fr::detail::paced(fr::kSixtieth, ~u32{0}) == fr::kSixtieth);
  CHECK(fr::set_interval(nullptr, nullptr, 0, 1, 0) == fr::kOk);
  const auto initial = fr::detail::clock_start();
  REQUIRE(initial.has_value());
  // A zero interval and an explicit sixtieth represent the same clock.
  CHECK(fr::set_interval(nullptr, nullptr, 16'667, 1, 0) == fr::kOk);
  CHECK(fr::detail::clock_start() == initial);
  fr::set_cap(40);
  const auto capped = fr::detail::clock_start();
  REQUIRE(capped.has_value());
  CHECK(fr::detail::interval() == milliseconds(25));
  // The new request matters after the cap is cleared, without moving the
  // current origin while the cap still controls the period.
  for (u32 i = 0; i != 32; ++i) {
    CHECK(fr::set_interval(nullptr, nullptr, 33'333, 1, 0) == fr::kOk);
    CHECK(fr::detail::clock_start() == capped);
  }
  fr::set_cap(0);
  CHECK(fr::detail::interval() == microseconds(33'333));
  CHECK(fr::current() == 0);
  fr::detail::reset();
}

namespace {
std::atomic<int> g_ticks{0};
void on_tick() { g_ticks.fetch_add(1); }
}  // namespace

TEST(gpu_frame_waits_hand_out_consecutive_tokens) {
  fr::detail::reset();
  fr::FrameHooks hooks;
  hooks.host_tick = on_tick;
  fr::set_frame_hooks(hooks);
  CHECK(fr::set_interval(nullptr, nullptr, 2000, 1, 0) == fr::kOk);
  u64 token = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (u64 k = 1; k <= 5; ++k) {
    CHECK(fr::wait(nullptr, fr::kOrigin, 1000, nullptr, 0, &token) == fr::kOk);
    CHECK(token == k);
  }
  // Five ticks of 2 ms: paced, and lateness does not accumulate.
  const auto took = std::chrono::steady_clock::now() - t0;
  CHECK(took >= std::chrono::milliseconds(7));
  CHECK(took < std::chrono::milliseconds(500));
  CHECK(fr::current() == 5 && g_ticks.load() == 5);
  // A flip wait keeps the title's token and counts no frame.
  token = 99;
  CHECK(fr::wait(nullptr, 2, 1000, nullptr, 0, &token) == fr::kOk);
  CHECK(token == 99 && fr::current() == 5);
  // A poll (time-out 0) times out; with "token on time-out" it still begins a frame.
  CHECK(fr::wait(nullptr, fr::kOrigin, 0, nullptr, 0, &token) == fr::kTimeout);
  CHECK(token == 99 && fr::current() == 5);
  CHECK(fr::wait(nullptr, fr::kOrigin, 0, nullptr, fr::kTokenOnTimeout, &token) == fr::kTimeout);
  CHECK(token == 6 && fr::current() == 6);
  u32 count = 7;
  CHECK(fr::statistics(nullptr, 0, 0, &count, nullptr) == fr::kOk && count == 0);
  CHECK(fr::schedule(nullptr, 0, 0, nullptr, 0) == fr::kOk);
  fr::set_frame_hooks({});
  fr::detail::reset();
}
