// host.rs's retirement of host objects, the trail and the submitting phase
// (gpu/host_retire.h). Line for line as the Rust; where the Rust lets a value
// go at the end of a scope (`drop(...)`), the C++ moves it to a local that
// ends at the same point, outside the locks as there.
#include "larp/gpu/host_retire.h"

#include <algorithm>
#include <format>
#include <iterator>
#include <string_view>

#include "larp/core/platform.h"
#include "larp/gpu/perf_flags.h"

namespace larp::gpu::host {

namespace {

constexpr auto SC = std::memory_order_seq_cst;
constexpr auto RX = std::memory_order_relaxed;

// Completion stamps can arrive out of order. Keep both subsequences stable.
// A poll with no completions leaves storage and owners untouched. When the
// entire batch settles, hand its allocation to the consumer in one move.
template <class T, class F>
std::vector<T> take_ready(std::vector<T>& all, F ready) {
  const usize count = static_cast<usize>(std::count_if(all.begin(), all.end(), ready));
  if (!count) return {};
  if (count == all.size()) return std::exchange(all, std::vector<T>{});
  std::vector<T> done;
  done.reserve(count);
  auto keep = all.begin();
  for (auto it = all.begin(); it != all.end(); ++it) {
    if (ready(*it)) {
      done.push_back(std::move(*it));
    } else {
      // Only assign to an already moved-from slot. No owner can be
      // destroyed while the caller holds a retirement lock.
      if (keep != it) *keep = std::move(*it);
      ++keep;
    }
  }
  all.erase(keep, all.end());
  return done;
}

// Vec::swap_remove.
void swap_remove(std::vector<u64>& v, usize pos) {
  v[pos] = v.back();
  v.pop_back();
}

struct ThreadHooks {
  std::optional<std::pair<detail::GuardHookStage, std::move_only_function<void()>>> guard;
  std::move_only_function<void()> retire_entry;
  std::move_only_function<void()> after_zero_reg;
};
thread_local ThreadHooks t_hooks;

void run_enter_submit_guard_hook(detail::GuardHookStage stage) {
  if (!t_hooks.guard || t_hooks.guard->first != stage) return;
  auto hook = std::move(t_hooks.guard->second);
  t_hooks.guard.reset();
  hook();
}
void run_retire_entry_hook() {
  if (!t_hooks.retire_entry) return;
  auto hook = std::move(t_hooks.retire_entry);
  t_hooks.retire_entry = nullptr;
  hook();
}
void run_retire_after_zero_reg_hook() {
  if (!t_hooks.after_zero_reg) return;
  auto hook = std::move(t_hooks.after_zero_reg);
  t_hooks.after_zero_reg = nullptr;
  hook();
}

// DisarmRegisteringOnDrop.
struct Disarm {
  std::atomic<u64>& registering;
  ~Disarm() { registering.fetch_sub(REG_ONE, SC); }
};

}  // namespace

#if defined(_WIN32)
namespace detail {
void reaper_below_normal() noexcept;  // host_retire_win.cpp
}
#endif

namespace detail {
void set_enter_submit_guard_hook(GuardHookStage stage, std::move_only_function<void()> hook) {
  t_hooks.guard.emplace(stage, std::move(hook));
}
void set_retire_entry_hook(std::move_only_function<void()> hook) { t_hooks.retire_entry = std::move(hook); }
void set_retire_after_zero_reg_hook(std::move_only_function<void()> hook) {
  t_hooks.after_zero_reg = std::move(hook);
}
void clear_thread_hooks() {
  t_hooks.guard.reset();
  t_hooks.retire_entry = nullptr;
  t_hooks.after_zero_reg = nullptr;
}
}  // namespace detail

// ---- SubmitWindow ----

void SubmitWindow::complete_token(u64 token) {
  for (usize i = 0; i < active.size(); ++i) {
    if (active[i] == token) {
      swap_remove(active, i);
      break;
    }
  }
  if (token == retired_contiguous + 1) {
    retired_contiguous = token;
    for (;;) {
      usize pos = retired_out_of_order.size();
      for (usize i = 0; i < retired_out_of_order.size(); ++i) {
        if (retired_out_of_order[i] == retired_contiguous + 1) {
          pos = i;
          break;
        }
      }
      if (pos == retired_out_of_order.size()) break;
      swap_remove(retired_out_of_order, pos);
      retired_contiguous += 1;
    }
  } else if (token > retired_contiguous + 1) {
    retired_out_of_order.push_back(token);
  }
}

std::pair<std::vector<Retired>, std::vector<ReleaseEntry>> SubmitWindow::drain_ready() {
  const u64 settled = retired_contiguous;
  std::vector<Retired> ready_retired;
  if (!pending_retired.empty()) {
    auto ready =
        take_ready(pending_retired, [&](const std::pair<u64, Retired>& p) { return p.first <= settled; });
    ready_retired.reserve(ready.size());
    for (auto& p : ready) ready_retired.push_back(std::move(p.second));
  }
  std::vector<ReleaseEntry> ready_release;
  if (!pending_release.empty()) {
    auto ready =
        take_ready(pending_release, [&](const ReleaseEntry& e) { return e.at <= settled; });
    ready_release = std::move(ready);
  }
  return {std::move(ready_retired), std::move(ready_release)};
}

// ---- the gates and the guards ----

IdleRetireGate::~IdleRetireGate() {
  if (r_ != nullptr) r_->registering.fetch_sub(RETIRE_GATE_ONE, SC);
}

std::optional<IdleRetireGate> Retirement::try_enter_idle_retire_gate() {
  if (started.load(SC) > finished.load(SC)) return std::nullopt;
  std::optional<IdleRetireGate> guard;
  for (;;) {
    const u64 cur = registering.load(SC);
    if (reg_count(cur) != 0 || retire_gate_count(cur) >= RETIRE_GATE_MAX) return std::nullopt;
    run_retire_after_zero_reg_hook();
    u64 expected = cur;
    if (registering.compare_exchange_strong(expected, cur + RETIRE_GATE_ONE, SC, SC)) {
      guard.emplace(*this);
      break;
    }
    std::this_thread::yield();  // spin_loop
  }
  if (started.load(SC) <= finished.load(SC)) return guard;
  guard.reset();
  return std::nullopt;
}

ActiveGuard& ActiveGuard::operator=(ActiveGuard&& o) noexcept {
  if (this != &o) {
    abandon();
    r_ = o.r_;
    token_ = std::exchange(o.token_, std::nullopt);
  }
  return *this;
}

u64 ActiveGuard::advance_started() && {
  if (!token_) fatal_message(0, "active submit guard already consumed");
  const u64 token = *std::exchange(token_, std::nullopt);
  Retirement& r = *r_;
  const Disarm disarm{r.registering};
  u64 number = 0;
  std::pair<std::vector<Retired>, std::vector<ReleaseEntry>> ready;
  {
    const std::scoped_lock win_lock(r.window_lock);
    number = r.started.fetch_add(1, SC) + 1;
    r.window.complete_token(token);
    ready = r.window.drain_ready();
  }
  r.stamp_ready_retirements(number, std::move(ready.first), std::move(ready.second));
  return number;
}

void ActiveGuard::abandon() noexcept {
  if (!token_) return;
  const u64 token = *std::exchange(token_, std::nullopt);
  Retirement& r = *r_;
  const Disarm disarm{r.registering};
  u64 stamp = 0;
  std::pair<std::vector<Retired>, std::vector<ReleaseEntry>> ready;
  {
    const std::scoped_lock win_lock(r.window_lock);
    r.window.complete_token(token);
    stamp = r.started.load(SC);
    ready = r.window.drain_ready();
  }
  if (ready.first.empty() && ready.second.empty()) return;
  if (stamp <= r.finished.load(SC)) {
    ready.first.clear();  // drop
    ready.second.clear();
  } else {
    r.stamp_ready_retirements(stamp, std::move(ready.first), std::move(ready.second));
  }
}

ActiveGuard Retirement::enter_submit_guard() {
  u32 spins = 0;
  u64 token = 0;
  for (;;) {
    const u64 cur = registering.load(SC);
    if (retire_gate_count(cur) != 0 || reg_count(cur) >= REG_COUNT_MAX) {
      if (retire_gate_count(cur) != 0) run_enter_submit_guard_hook(detail::GuardHookStage::BlockedOnRetireGate);
      if (spins < 64) {
        spins += 1;
      } else {
        std::this_thread::yield();
      }
      continue;
    }
    if ((cur & REG_TOKEN_MASK) >= REG_TOKEN_MASK) fatal_message(0, "REGISTERING token overflow");
    u64 expected = cur;
    if (registering.compare_exchange_strong(expected, cur + REG_ONE + 1, SC, SC)) {
      token = (cur & REG_TOKEN_MASK) + 1;
      break;
    }
  }
  ActiveGuard guard(*this, token);
  run_enter_submit_guard_hook(detail::GuardHookStage::BeforeLock);
  {
    const std::scoped_lock win_lock(window_lock);
    run_enter_submit_guard_hook(detail::GuardHookStage::AfterLock);
    window.active.push_back(token);
    run_enter_submit_guard_hook(detail::GuardHookStage::AfterActivePush);
  }
  return guard;
}

void Retirement::stamp_ready_retirements(u64 stamp, std::vector<Retired> ready_retired,
                                         std::vector<ReleaseEntry> ready_release) {
  if (!ready_retired.empty()) {
    std::vector<Retired> drop_now;
    {
      const std::scoped_lock lock(retired_lock);
      if (stamp <= finished.load(SC)) {
        drop_now = std::move(ready_retired);
      } else {
        const usize count = ready_retired.size();
        for (Retired& obj : ready_retired) retired.emplace_back(stamp, std::move(obj));
        ready_retired.clear();
        retired_queued.fetch_add(count, SC);
      }
    }
  }
  if (!ready_release.empty()) {
    std::vector<ReleaseEntry> drop_now;
    {
      const std::scoped_lock lock(release_lock);
      if (stamp <= finished.load(SC)) {
        drop_now = std::move(ready_release);
      } else {
        const usize count = ready_release.size();
        for (ReleaseEntry& e : ready_release) e.at = stamp;
        if (retired_release.empty()) {
          retired_release.swap(ready_release);
        } else {
          retired_release.insert(retired_release.end(), std::make_move_iterator(ready_release.begin()),
                                 std::make_move_iterator(ready_release.end()));
        }
        retired_queued.fetch_add(count, SC);
      }
    }
  }
}

// ---- retire, retire_release ----

void Retirement::retire(Retired object) {
  run_retire_entry_hook();
  if (auto gate = try_enter_idle_retire_gate()) {
    retirements[0].fetch_add(1, RX);
    object.reset();
    return;
  }
  u64 s = 0;
  {
    const std::scoped_lock win_lock(window_lock);
    const u64 last_token = registering.load(SC) & REG_TOKEN_MASK;
    if (last_token > window.retired_contiguous) {
      retirements[1].fetch_add(1, RX);
      window.pending_retired.emplace_back(last_token, std::move(object));
      return;
    }
    s = started.load(SC);
  }
  if (s <= finished.load(SC)) {
    retirements[0].fetch_add(1, RX);
    object.reset();
    return;
  }
  bool drop_now = false;
  {
    const std::scoped_lock lock(retired_lock);
    if (s <= finished.load(SC)) {
      drop_now = true;
    } else {
      retirements[1].fetch_add(1, RX);
      retired.emplace_back(s, std::move(object));
      retired_queued.fetch_add(1, SC);
    }
  }
  if (drop_now) {
    retirements[0].fetch_add(1, RX);
    object.reset();
  }
}

void Retirement::retire_release(usize bytes, Retired object) {
  run_retire_entry_hook();
  if (auto gate = try_enter_idle_retire_gate()) {
    retirements[0].fetch_add(1, RX);
    object.reset();
    return;
  }
  u64 s = 0;
  {
    const std::scoped_lock win_lock(window_lock);
    const u64 last_token = registering.load(SC) & REG_TOKEN_MASK;
    if (last_token > window.retired_contiguous) {
      retirements[1].fetch_add(1, RX);
      window.pending_release.push_back({last_token, bytes, std::move(object)});
      return;
    }
    s = started.load(SC);
  }
  if (s <= finished.load(SC)) {
    retirements[0].fetch_add(1, RX);
    object.reset();
    return;
  }
  bool drop_now = false;
  {
    const std::scoped_lock lock(release_lock);
    if (s <= finished.load(SC)) {
      drop_now = true;
    } else {
      retirements[1].fetch_add(1, RX);
      retired_release.push_back({s, bytes, std::move(object)});
      retired_queued.fetch_add(1, SC);
    }
  }
  if (drop_now) {
    retirements[0].fetch_add(1, RX);
    object.reset();
  }
}

// ---- the reaper ----

bool Retirement::held() const { return release_held != nullptr ? release_held() : perf_flags::opt_release_held(); }

Retirement::Reaper& Retirement::reaper() {
  std::call_once(reaper_once_, [this] {
    reaper_ = std::make_unique<Reaper>();
    reaper_->thread = std::thread([this] { reap(*reaper_); });
  });
  return *reaper_;
}

void Retirement::reap(Reaper& r) {
  thread::set_name("larp-reaper");
#if defined(_WIN32)
  detail::reaper_below_normal();
#endif
  for (;;) {
    std::pair<usize, std::vector<ReleaseEntry>> item;
    {
      std::unique_lock lock(r.lock);
      r.ready.wait(lock, [&] { return r.closed || !r.queue.empty(); });
      if (r.queue.empty()) return;  // closed and drained (recv's Err)
      item = std::move(r.queue.front());
      r.queue.pop_front();
    }
    item.second.clear();  // drop(batch)
    if (item.first != 0) reaper_bytes.fetch_sub(item.first, RX);
  }
}

bool Retirement::try_send(usize bytes, std::vector<ReleaseEntry>& batch) {
  Reaper& r = reaper();
  {
    const std::scoped_lock lock(r.lock);
    if (r.closed || r.queue.size() >= REAPER_PLACES) return false;
    r.queue.emplace_back(bytes, std::move(batch));
  }
  r.ready.notify_one();
  return true;
}

Retirement::~Retirement() {
  if (!reaper_) return;
  {
    const std::scoped_lock lock(reaper_->lock);
    reaper_->closed = true;
  }
  reaper_->ready.notify_one();
  if (reaper_->thread.joinable()) reaper_->thread.join();
}

void Retirement::bury(u64 fin) {
  {
    std::vector<std::pair<u64, Retired>> done;
    {
      const std::scoped_lock lock(retired_lock);
      if (!retired.empty()) {
        auto d =
            take_ready(retired, [&](const std::pair<u64, Retired>& p) { return p.first <= fin; });
        if (!d.empty()) retired_queued.fetch_sub(d.size(), SC);
        done = std::move(d);
      }
    }
  }  // drop(done)
  std::vector<ReleaseEntry> release_done;
  {
    const std::scoped_lock lock(release_lock);
    if (retired_release.empty()) return;
    auto d = take_ready(retired_release, [&](const ReleaseEntry& e) { return e.at <= fin; });
    if (!d.empty()) retired_queued.fetch_sub(d.size(), SC);
    release_done = std::move(d);
  }
  if (release_done.empty()) return;
  usize batch_bytes = 0;
  for (const ReleaseEntry& e : release_done) batch_bytes = (batch_bytes > ~usize{0} - e.bytes) ? ~usize{0} : batch_bytes + e.bytes;
  if (held() && batch_bytes <= REAPER_BYTE_BUDGET) {
    const usize prev = reaper_bytes.fetch_add(batch_bytes, RX);
    if (prev + batch_bytes <= REAPER_BYTE_BUDGET) {  // prev, batch_bytes <= budget: no overflow
      if (!try_send(batch_bytes, release_done)) {
        if (batch_bytes != 0) reaper_bytes.fetch_sub(batch_bytes, RX);
        release_done.clear();
      }
      return;
    }
    reaper_bytes.fetch_sub(batch_bytes, RX);
  }
}  // drop(release_done)

void Retirement::reap_now(usize bytes, Retired object) {
  if (held() && bytes <= REAPER_BYTE_BUDGET) {
    const usize prev = reaper_bytes.fetch_add(bytes, RX);
    if (prev + bytes <= REAPER_BYTE_BUDGET) {
      std::vector<ReleaseEntry> batch;
      batch.push_back({0, bytes, std::move(object)});
      if (!try_send(bytes, batch)) {
        if (bytes != 0) reaper_bytes.fetch_sub(bytes, RX);
        batch.clear();
      }
      return;
    }
    reaper_bytes.fetch_sub(bytes, RX);
  }
  object.reset();
}

usize Retirement::retired_waiting() {
  constexpr u64 ACTIVE_OR_TOKEN_MASK = REG_COUNT_MASK | REG_TOKEN_MASK;
  const u64 reg = registering.load(SC) & ACTIVE_OR_TOKEN_MASK;
  if (reg_count(reg) == 0 && retired_queued.load(SC) == 0 && (registering.load(SC) & ACTIVE_OR_TOKEN_MASK) == reg) {
    return 0;
  }
  usize pending = 0;
  if (!(reg_count(reg) == 0 && (registering.load(SC) & ACTIVE_OR_TOKEN_MASK) == reg)) {
    const std::scoped_lock win_lock(window_lock);
    pending = window.pending_retired.size() + window.pending_release.size();
  }
  usize r = 0;
  {
    const std::scoped_lock lock(retired_lock);
    r = retired.size();
  }
  usize release = 0;
  {
    const std::scoped_lock lock(release_lock);
    release = retired_release.size();
  }
  return r + release + pending;
}

Retirement& retirement() {
  // Never destroyed, as the Rust's statics.
  static Retirement* const r = new Retirement();
  return *r;
}

GoneHooks& gone_hooks() noexcept {
  static GoneHooks hooks;
  return hooks;
}

// ---- the trail and the submitting phase ----

namespace {
struct TrailStore {
  std::mutex lock;
  std::deque<TrailEntry> entries;
};
TrailStore& trail_store() {
  static TrailStore* const t = new TrailStore();
  return *t;
}
std::array<std::atomic<u64>, 3> g_submitting{};
}  // namespace

u64 now_us() noexcept {
  static const u64 epoch = thread::ticks();
  return static_cast<u64>(thread::ticks_to_ns(thread::ticks() - epoch) / 1000.0);
}

u32 thread_id() noexcept { return thread::current_id(); }

void trail_at(u64 at, u32 thread, std::string what) {
  TrailStore& t = trail_store();
  const std::scoped_lock lock(t.lock);
  if (t.entries.size() >= TRAIL_MOST) t.entries.pop_front();
  t.entries.push_back({at, thread, std::move(what)});
}

std::vector<TrailEntry> trail_entries() {
  TrailStore& t = trail_store();
  const std::scoped_lock lock(t.lock);
  return {t.entries.begin(), t.entries.end()};
}

void trail_clear() {
  TrailStore& t = trail_store();
  const std::scoped_lock lock(t.lock);
  t.entries.clear();
}

void submitting_at(u64 phase, usize lists, u64 now) {
  g_submitting[1].store(static_cast<u64>(lists), RX);
  g_submitting[2].store(now, RX);
  g_submitting[0].store(phase, RX);
}

Submitting submitting_state() noexcept {
  return {g_submitting[0].load(RX), g_submitting[1].load(RX), g_submitting[2].load(RX)};
}

void submitting_reset() noexcept {
  for (auto& s : g_submitting) s.store(0, RX);
}

std::string submitting_now_at(u64 now) {
  std::string_view phase;
  switch (g_submitting[0].load(RX)) {
    case 0: phase = "between submissions"; break;
    case 1: phase = "preparing a submission"; break;
    case 2: phase = "waiting for the card to run a submission"; break;
    default: phase = "copying back what a submission wrote"; break;
  }
  const u64 since = g_submitting[2].load(RX);
  const u64 lists = g_submitting[1].load(RX);
  return std::format("the submitting thread is {} (of {} lists) for {:.1f} ms", phase, lists,
                     static_cast<f64>(now > since ? now - since : 0) / 1000.0);
}

}  // namespace larp::gpu::host
