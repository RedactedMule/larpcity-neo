#pragma once

#include <atomic>
#include <mutex>

#include "larp/core/base.h"

namespace larp::gpu {

// One recorder normally owns a command list. Claim a field for the duration
// of a recording call instead of caching the thread that opened the list.
// A freshly created list, a handoff, and two competing recorders all use
// the same protocol. Inspection and lifecycle operations use lock().
//
// The low bit is held by one fast recorder. Under mu_, an external caller
// sets the high bit to prevent new claims, then waits for the recorder to
// release its bit. Only that caller can be waiting on state_. The last
// release to zero publishes the field to the next successful acquisition.
// Like std::mutex this is exclusive and non-recursive.
class OwnerMutex {
 public:
  void lock() {
    mu_.lock();
    if (state_.fetch_or(kExternal, std::memory_order_acquire) & kRecording)
      state_.wait(kExternal | kRecording, std::memory_order_acquire);
  }

  void unlock() noexcept {
    state_.store(0, std::memory_order_release);
    mu_.unlock();
  }

  class OwnerGuard {
   public:
    explicit OwnerGuard(OwnerMutex& m) : m_(m) {
      u32 free = 0;
      fast_ = m_.state_.compare_exchange_strong(free, kRecording, std::memory_order_acquire,
                                               std::memory_order_relaxed);
      if (!fast_) m_.lock();
    }

    ~OwnerGuard() {
      if (!fast_) {
        m_.unlock();
      } else if (m_.state_.fetch_sub(kRecording, std::memory_order_release) & kExternal) {
        m_.state_.notify_one();
      }
    }

    OwnerGuard(const OwnerGuard&) = delete;
    OwnerGuard& operator=(const OwnerGuard&) = delete;

   private:
    OwnerMutex& m_;
    bool fast_;
  };

 private:
  static constexpr u32 kRecording = 1;
  static constexpr u32 kExternal = 2;
  std::mutex mu_;
  std::atomic<u32> state_{0};
};

}  // namespace larp::gpu
