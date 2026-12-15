// host.rs's retirement (gpu/host_retire.h): host.rs's tests of the submit
// guards and retirement (execute_own_retirement_tests), each on a Retirement
// of its own in place of the Rust's StateGuard over the statics.
#include <atomic>
#include <barrier>
#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/host_retire.h"

using namespace larp;
namespace ho = larp::gpu::host;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct FlagOnDrop {
  std::shared_ptr<std::atomic<bool>> flag;
  explicit FlagOnDrop(std::shared_ptr<std::atomic<bool>> f) : flag(std::move(f)) {}
  FlagOnDrop(FlagOnDrop&&) noexcept = default;
  ~FlagOnDrop() {
    if (flag) flag->store(true);
  }
};

std::shared_ptr<std::atomic<bool>> flag() { return std::make_shared<std::atomic<bool>>(false); }

bool wait_for_flag(const std::atomic<bool>& f) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!f.load()) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::yield();
  }
  return true;
}

struct Fresh {
  ho::Retirement r;
  Fresh(u64 started, u64 finished) {
    ho::detail::clear_thread_hooks();
    r.started.store(started);
    r.finished.store(finished);
    r.release_held = [] { return true; };
  }
  ~Fresh() { ho::detail::clear_thread_hooks(); }
  usize active() {
    const std::scoped_lock lock(r.window_lock);
    return r.window.active.size();
  }
};

}  // namespace

TEST(gpu_host_retire_interleaved_completion_and_reentrant_drop) {
  std::vector<u64> destroyed;
  ho::Retirement r;
  r.release_held = [] { return false; };
  ho::SubmitWindow window;
  // Stamp order deliberately crosses both the ready and retained sets.
  for (u64 stamp : {8u, 2u, 6u, 1u, 9u, 3u}) {
    auto on_drop = [&r, &destroyed, stamp](int* v) {
      delete v;
      (void)r.retired_waiting();  // Takes queue locks if work remains.
      destroyed.push_back(stamp);
    };
    window.pending_release.push_back(
        {stamp, 100 + stamp, ho::Retired(std::shared_ptr<int>(new int(0), on_drop))});
  }
  auto& pending = window.pending_release;
  const auto* data = pending.data();
  CK(window.drain_ready().second.empty());
  CK(pending.data() == data && pending.size() == 6);
  window.retired_contiguous = 3;
  auto ready = window.drain_ready().second;
  REQUIRE(ready.size() == 3 && pending.size() == 3);
  CK(ready[0].bytes == 102 && ready[1].bytes == 101 && ready[2].bytes == 103);
  CK(pending[0].at == 8 && pending[1].at == 6 && pending[2].at == 9);
  CK(destroyed.empty());
  r.stamp_ready_retirements(7, {}, std::move(ready));
  window.retired_contiguous = 9;
  r.stamp_ready_retirements(10, {}, window.drain_ready().second);
  r.bury(6);
  CK(destroyed.empty() && r.retired_waiting() == 6);
  r.bury(7);
  CK(destroyed.size() == 3 && r.retired_waiting() == 3);
  r.bury(10);
  CK(destroyed.size() == 6 && r.retired_waiting() == 0);
}

TEST(gpu_host_retire_active_guard_defers_retire_until_submission_finishes) {
  Fresh s(10, 10);
  CK(s.active() == 0);
  auto idle = flag();
  s.r.retire(ho::Retired(FlagOnDrop(idle)));
  CK(idle->load());

  auto retired = flag();
  auto released = flag();
  ho::ActiveGuard guard = s.r.enter_submit_guard();
  CK(s.active() == 1);
  s.r.retire(ho::Retired(FlagOnDrop(retired)));
  s.r.retire_release(64, ho::Retired(FlagOnDrop(released)));
  CK(!retired->load());
  CK(!released->load());
  CK(std::move(guard).advance_started() == 11);
  CK(s.active() == 0);

  s.r.bury(10);
  CK(!retired->load());
  CK(!released->load());
  s.r.finished.store(11);
  s.r.bury(11);
  CK(retired->load());
  CK(wait_for_flag(*released));

  // The Rust's unwind before STARTED: the guard let go without starting.
  auto unwound = flag();
  {
    const ho::ActiveGuard g = s.r.enter_submit_guard();
    CK(s.active() == 1);
    s.r.retire(ho::Retired(FlagOnDrop(unwound)));
  }
  CK(s.active() == 0);
  CK(unwound->load());
}

TEST(gpu_host_retire_concurrent_retire_in_pre_started_window) {
  Fresh s(20, 20);
  std::barrier entered(2);
  std::barrier queued(2);
  auto retired = flag();
  auto released = flag();
  u64 number = 0;
  std::thread submitter([&] {
    ho::ActiveGuard guard = s.r.enter_submit_guard();
    entered.arrive_and_wait();
    queued.arrive_and_wait();
    number = std::move(guard).advance_started();
  });
  entered.arrive_and_wait();
  CK(s.active() == 1);
  s.r.retire(ho::Retired(FlagOnDrop(retired)));
  s.r.retire_release(128, ho::Retired(FlagOnDrop(released)));
  CK(!retired->load());
  CK(!released->load());
  queued.arrive_and_wait();
  submitter.join();
  CK(number == 21);
  CK(s.active() == 0);
  CK(s.r.started.load() == 21);
  s.r.bury(20);
  CK(!retired->load());
  CK(!released->load());
  s.r.finished.store(21);
  s.r.bury(21);
  CK(retired->load());
  CK(wait_for_flag(*released));
}

TEST(gpu_host_retire_multiple_concurrent_submitters_and_barging) {
  Fresh s(30, 30);
  std::barrier both(3);
  std::barrier go(3);
  auto retired = flag();
  auto released = flag();
  std::atomic<u64> a{0};
  std::atomic<u64> b{0};
  std::thread t1([&] {
    ho::ActiveGuard g = s.r.enter_submit_guard();
    both.arrive_and_wait();
    go.arrive_and_wait();
    a = std::move(g).advance_started();
  });
  std::thread t2([&] {
    ho::ActiveGuard g = s.r.enter_submit_guard();
    both.arrive_and_wait();
    go.arrive_and_wait();
    b = std::move(g).advance_started();
  });
  both.arrive_and_wait();
  s.r.retire(ho::Retired(FlagOnDrop(retired)));
  s.r.retire_release(128, ho::Retired(FlagOnDrop(released)));
  // A barger entering after the retire and starting first.
  ho::ActiveGuard barger = s.r.enter_submit_guard();
  CK(std::move(barger).advance_started() == 31);
  CK(!retired->load());
  go.arrive_and_wait();
  t1.join();
  t2.join();
  CK((a.load() == 32 && b.load() == 33) || (a.load() == 33 && b.load() == 32));
  s.r.finished.store(32);
  s.r.bury(32);
  CK(!retired->load());  // stamped for the last of the window, 33
  s.r.finished.store(33);
  s.r.bury(33);
  CK(retired->load());
  CK(wait_for_flag(*released));
}

TEST(gpu_host_retire_submitter_honors_retire_gate_until_idle_drop_completes) {
  Fresh s(40, 40);
  std::atomic<bool> in_drop{false};
  std::atomic<bool> let_out{false};
  std::atomic<bool> entered{false};
  struct Slow {
    std::atomic<bool>* in;
    std::atomic<bool>* out;
    Slow(std::atomic<bool>* i, std::atomic<bool>* o) : in(i), out(o) {}
    Slow(Slow&& o) noexcept : in(std::exchange(o.in, nullptr)), out(o.out) {}
    ~Slow() {
      if (in == nullptr) return;
      in->store(true);
      while (!out->load()) std::this_thread::yield();
    }
  };
  std::thread dropper([&] { s.r.retire(ho::Retired(Slow(&in_drop, &let_out))); });
  while (!in_drop.load()) std::this_thread::yield();
  CK(ho::retire_gate_count(s.r.registering.load()) == 1);
  std::thread submitter([&] {
    const ho::ActiveGuard g = s.r.enter_submit_guard();
    entered = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  CK(!entered.load());
  let_out = true;
  dropper.join();
  submitter.join();
  CK(entered.load());
  CK(s.r.registering.load() == 1);  // the token issued; no count, no gate
}

TEST(gpu_host_retire_reentrant_idle_retire_inside_drop_does_not_deadlock) {
  Fresh s(50, 50);
  auto inner = flag();
  auto deeper = flag();
  struct Nest {
    ho::Retirement* r;
    std::shared_ptr<std::atomic<bool>> a, b;
    usize depth;
    Nest(ho::Retirement* rr, std::shared_ptr<std::atomic<bool>> x, std::shared_ptr<std::atomic<bool>> y, usize d)
        : r(rr), a(std::move(x)), b(std::move(y)), depth(d) {}
    Nest(Nest&& o) noexcept : r(std::exchange(o.r, nullptr)), a(std::move(o.a)), b(std::move(o.b)), depth(o.depth) {}
    ~Nest() {
      if (r == nullptr) return;
      CK(ho::retire_gate_count(r->registering.load()) == depth);
      if (depth == 1) {
        r->retire(ho::Retired(Nest(r, b, nullptr, 2)));
        r->retire_release(8, ho::Retired(FlagOnDrop(a)));
      } else if (a) {
        a->store(true);
      }
    }
  };
  s.r.release_held = [] { return false; };
  s.r.retire(ho::Retired(Nest(&s.r, inner, deeper, 1)));
  CK(inner->load());
  CK(deeper->load());
  CK(ho::retire_gate_count(s.r.registering.load()) == 0);
  // A submitter is not held up afterwards.
  ho::ActiveGuard g = s.r.enter_submit_guard();
  CK(std::move(g).advance_started() == 51);
}

TEST(gpu_host_retire_hook_after_zero_registering_sends_retire_to_the_window) {
  // retire_defers_when_submitter_enters_after_zero_registering_observation: a
  // submitter entering between the zero observation and the gate's CAS makes
  // the CAS fail; the retire then waits for it.
  Fresh s(60, 60);
  auto retired = flag();
  std::optional<ho::ActiveGuard> guard;
  std::thread::id main_id = std::this_thread::get_id();
  ho::detail::set_retire_after_zero_reg_hook([&] {
    CK(std::this_thread::get_id() == main_id);
    std::thread t([&] { guard.emplace(s.r.enter_submit_guard()); });
    t.join();
  });
  s.r.retire(ho::Retired(FlagOnDrop(retired)));
  CK(!retired->load());
  CK(s.r.retired_waiting() == 1);
  CK(std::move(*guard).advance_started() == 61);
  guard.reset();
  s.r.finished.store(61);
  s.r.bury(61);
  CK(retired->load());
  CK(s.r.retired_waiting() == 0);
}

TEST(gpu_host_retire_concurrent_registration_and_retire_never_drops_early) {
  Fresh s(0, 0);
  constexpr int kRounds = 400;
  std::atomic<int> early{0};
  struct Check {
    ho::Retirement* r;
    u64 need;
    std::atomic<int>* early;
    Check(ho::Retirement* rr, u64 n, std::atomic<int>* e) : r(rr), need(n), early(e) {}
    Check(Check&& o) noexcept : r(std::exchange(o.r, nullptr)), need(o.need), early(o.early) {}
    ~Check() {
      if (r != nullptr && r->finished.load() < need) early->fetch_add(1);
    }
  };
  std::atomic<bool> done{false};
  std::thread submitter([&] {
    for (int i = 0; i < kRounds; ++i) {
      ho::ActiveGuard g = s.r.enter_submit_guard();
      const u64 n = std::move(g).advance_started();
      std::this_thread::yield();
      s.r.finished.store(n);
      s.r.bury(n);
    }
    done = true;
  });
  std::thread retirer([&] {
    while (!done.load()) {
      // Whatever has started and not finished when it is retired must not be let go before it finishes.
      const auto [st, fi] = s.r.submissions();
      s.r.retire(ho::Retired(Check(&s.r, st > fi ? st : 0, &early)));
      s.r.retire_release(16, ho::Retired(Check(&s.r, st > fi ? st : 0, &early)));
    }
  });
  submitter.join();
  retirer.join();
  s.r.bury(~u64{0});
  CK(early.load() == 0);
}

TEST(gpu_host_retire_stamp_ready_retirements_drops_immediately_when_finished_caught_up) {
  Fresh s(80, 80);
  auto a = flag();
  auto b = flag();
  std::vector<ho::Retired> r;
  r.emplace_back(FlagOnDrop(a));
  std::vector<ho::ReleaseEntry> l;
  l.push_back({0, 64, ho::Retired(FlagOnDrop(b))});
  s.r.stamp_ready_retirements(80, std::move(r), std::move(l));
  CK(a->load());
  CK(b->load());
  CK(s.r.retired_waiting() == 0);
}

TEST(gpu_host_retire_reaper_budget_and_trail) {
  Fresh s(5, 5);
  // Over the budget: inline.
  auto big = flag();
  s.r.reap_now(ho::REAPER_BYTE_BUDGET + 1, ho::Retired(FlagOnDrop(big)));
  CK(big->load());
  auto small = flag();
  s.r.reap_now(1024, ho::Retired(FlagOnDrop(small)));
  CK(wait_for_flag(*small));
  // The trail keeps the last TRAIL_MOST.
  ho::trail_clear();
  for (u32 i = 0; i < 100; ++i) ho::trail_at(i, 7, std::to_string(i));
  const auto t = ho::trail_entries();
  CK(t.size() == ho::TRAIL_MOST);
  CK(t.front().what == "4");
  CK(t.back().what == "99");
  ho::trail_clear();
  ho::submitting_at(2, 3, 1000);
  CK(ho::submitting_now_at(2300) == "the submitting thread is waiting for the card to run a submission (of 3 lists) for 1.3 ms");
  ho::submitting_reset();
}
