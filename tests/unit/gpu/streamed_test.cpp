// The pager's window mapping (upstream #5538) is always from one publication.
#include <atomic>
#include <barrier>
#include <optional>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/streamed.h"

using namespace larp;
namespace sm = larp::gpu::streamed;
using sm::Windows;

#define CK(...) CHECK((__VA_ARGS__))

TEST(gpu_streamed_window_slot_publishes_once_aliases_and_clears) {
  sm::detail::WindowSlot slot;
  CK(!slot.windows().has_value() && !slot.alias(0x1000'0000).has_value());
  CK(!slot.note(Windows{0, 0, 0}) && slot.seq.load() == 0);
  const Windows w{0x1000'0000, 0x10'0000, 0x8000'0000};
  CK(slot.note(w) && !slot.note(w) && slot.seq.load() == 1);
  CK(slot.windows() == std::optional<Windows>(w));
  CK(slot.alias(0x1000'0000) == std::optional<usize>(0x8000'0000));
  CK(slot.alias(0x100f'ffff) == std::optional<usize>(0x800f'ffff));
  CK(!slot.alias(0x1010'0000).has_value() && !slot.alias(0x0fff'ffff).has_value());
  // Windows A and B the same: nothing moves.
  const Windows same{0x2000'0000, 0x1000, 0x2000'0000};
  CK(slot.note(same) && slot.windows() == std::optional<Windows>(same) && !slot.alias(0x2000'0100).has_value());
  // A size of 0 withdraws them.
  CK(slot.note(Windows{0x2000'0000, 0, 0x3000'0000}) && !slot.windows().has_value());
  CK(!slot.alias(0x2000'0100).has_value());
}

TEST(gpu_streamed_window_slot_in_progress_and_double_publication) {
  sm::detail::WindowSlot slot;
  const Windows first{0x1000, 0x100, 0x2000};
  const Windows next{0x3000, 0x200, 0x4000};
  const Windows last{0x5000, 0x300, 0x6000};
  CK(slot.note(first));
  const u64 before = slot.seq.load(std::memory_order_acquire);

  // A paused writer has filled only one field in the inactive copy.
  slot.copies[(before + 1) & 1].cpu.store(next.cpu, std::memory_order_relaxed);
  CK(slot.snapshot() == first);
  CK(slot.alias(0x1080) == 0x2080 && !slot.alias(0x3080));

  CK(slot.note(next));
  CK(slot.alias(0x3080) == 0x4080 && !slot.alias(0x1080));
  CK(slot.note(last));
  // A delayed reader at 'before' would now be looking at the same copy,
  // but at a different publication. It must retry.
  CK((slot.seq.load() & 1) == (before & 1));
  CK(!slot.read_at(before));
  CK(slot.snapshot() == last);
  CK(slot.note({}) && !slot.windows() && !slot.alias(0x5080));
}

TEST(gpu_streamed_window_slot_concurrent_updates_never_tear) {
  const Windows valid[4] = {{0x1'0000'0000, 0x1000'0000, 0x2'0000'0000},
                            {0x3'0000'0000, 0x2000'0000, 0x4'0000'0000},
                            {0x5'0000'0000, 0x3000'0000, 0x6'0000'0000},
                            {0x7'0000'0000, 0, 0x8'0000'0000}};
  sm::detail::WindowSlot slot;
  CK(slot.note(valid[0]));
  std::atomic<int> torn{0};
  std::barrier<> start(4);
  std::vector<std::thread> threads;
  for (int r = 0; r < 2; ++r) {
    threads.emplace_back([&] {
      start.arrive_and_wait();
      for (int i = 0; i < 20'000; ++i) {
        const Windows got = slot.snapshot();
        if (got != valid[0] && got != valid[1] && got != valid[2] && got != valid[3])
          torn.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (int t = 0; t < 2; ++t) {
    threads.emplace_back([&, t] {
      start.arrive_and_wait();
      for (int i = 0; i < 20'000; ++i) (void)slot.note(valid[(i + t) % 4]);
    });
  }
  for (auto& thread : threads) thread.join();
  CK(torn.load() == 0);
}
