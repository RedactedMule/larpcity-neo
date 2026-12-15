// Opt-in timing of command list recording. Adapted from leixner's #227
// and mariocjun's #346 (upstream #3751). The first complete window starts
// at the first frame-rate line. Never infer the state of a partial window.
#pragma once

#include <atomic>
#include <mutex>
#include <new>
#include <optional>
#include <string_view>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::list {

// One runner per process. The guard covers normal return and unwinding.
class RecordPriorityRun {
 public:
  RecordPriorityRun();
  ~RecordPriorityRun();
  RecordPriorityRun(const RecordPriorityRun&) = delete;
  RecordPriorityRun& operator=(const RecordPriorityRun&) = delete;

 private:
  bool active_ = false;
};

void record_priority_line();

namespace detail {

enum class RecordWindow { None, Raised, Original, Invalid, RestoreFailed };

[[nodiscard]] constexpr std::string_view record_line(RecordWindow window) noexcept {
  switch (window) {
    case RecordWindow::Raised:
      return "recording threads (LARP_OPT_RECORD_PRIORITY=ab): raised over the frames of the line above, "
             "as the title made them from now";
    case RecordWindow::Original:
      return "recording threads (LARP_OPT_RECORD_PRIORITY=ab): as the title made them over the frames of "
             "the line above, raised from now";
    default: return {};
  }
}

// The meter owns phase changes and can restore an idle worker. A real handle
// survives thread ID reuse. A worker takes the mutex only once per phase.
// The operations are supplied by list_win.cpp or stand-ins in unit tests.
class RecordTiming {
  struct Saved {
    usize handle;
    int before;
  };
  std::mutex lock_;
  std::vector<Saved> saved_;
  std::atomic<u64> epoch_{0};
  bool stopped_ = false;
  bool eligible_ = false;
  bool invalid_ = false;

  template <class Ops>
  void restore(Ops& ops) {
    usize keep = 0;
    for (const Saved saved : saved_) {
      if (!ops.ended(saved.handle)) {
        const std::optional<int> current = ops.priority(saved.handle);
        if (!current || (*current == Ops::highest && !ops.set(saved.handle, saved.before))) {
          saved_[keep++] = saved;
          invalid_ = true;
          continue;
        }
        // Respect an intervening priority change made by another owner.
        if (*current != Ops::highest) invalid_ = true;
      }
      ops.close(saved.handle);
    }
    saved_.resize(keep);
  }

 public:
  template <class Ops>
  void recording(Ops& ops, u64& observed) {
    const u64 seen = epoch_.load(std::memory_order_acquire);
    if (seen == 0 || observed == seen) return;
    const std::lock_guard guard(lock_);
    const u64 phase = epoch_.load(std::memory_order_relaxed);
    if (phase == 0 || observed == phase || stopped_) return;
    observed = phase;
    const std::optional<int> priority = ops.priority(0);
    if (!priority) {
      invalid_ = true;
      return;
    }
    if (*priority >= Ops::highest) return;
    eligible_ = true;
    if ((phase & 1) == 0) return;
    // Reserve the restoration record before duplicating a handle or making
    // any priority change. There is no allocation after a successful raise.
    try {
      saved_.push_back({0, *priority});
    } catch (const std::bad_alloc&) {
      invalid_ = true;
      return;
    }
    const usize handle = ops.keep_current();
    if (!handle || !ops.set(handle, Ops::highest)) {
      invalid_ = true;
      if (handle) ops.close(handle);
      saved_.pop_back();
      return;
    }
    saved_.back().handle = handle;
  }

  template <class Ops>
  [[nodiscard]] RecordWindow advance(Ops& ops) {
    const std::lock_guard guard(lock_);
    restore(ops);
    if (!saved_.empty()) {
      // Stop assigning work a new priority. Keep the handles to retry at
      // subsequent report boundaries and again on exit.
      stopped_ = true;
      epoch_.store(0, std::memory_order_release);
      return RecordWindow::RestoreFailed;
    }
    if (stopped_) return RecordWindow::None;
    const u64 phase = epoch_.load(std::memory_order_relaxed);
    const bool valid = eligible_ && !invalid_;
    const bool failed = invalid_;
    eligible_ = invalid_ = false;
    epoch_.store(phase + 1, std::memory_order_release);
    if (!valid) return failed ? RecordWindow::Invalid : RecordWindow::None;
    return (phase & 1) != 0 ? RecordWindow::Raised : RecordWindow::Original;
  }

  template <class Ops>
  [[nodiscard]] bool finish(Ops& ops) {
    const std::lock_guard guard(lock_);
    stopped_ = true;
    epoch_.store(0, std::memory_order_release);
    restore(ops);
    if (!saved_.empty()) restore(ops);
    const bool restored = saved_.empty();
    for (const Saved saved : saved_) ops.close(saved.handle);
    saved_.clear();
    return restored;
  }
};

}  // namespace detail
}  // namespace larp::gpu::list
