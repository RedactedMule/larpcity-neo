// watch.rs (gpu/watch.h, watch-1): the range algebra (watch.rs's own tests' cases), read_only_why with the
// guards' lock held elsewhere, and the waits the refdiff cannot take on one thread: a read in place waits for a
// change of mapping over its bytes, a change for the reads over its bytes, and the gap handler for the change.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <latch>
#include <map>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/pagedir.h"
#include "larp/gpu/watch.h"

using namespace larp;
namespace gw = larp::gpu::watch;

#define CK(...) CHECK((__VA_ARGS__))

TEST(watch_ahead_runs_normalized_inserted_and_covered) {
  std::vector<gw::Run> a{{10, 12}, {1, 3}, {3, 5}, {20, 25}, {11, 15}};
  gw::normalize_ahead(a);
  CK(a == std::vector<gw::Run>{{1, 5}, {10, 15}, {20, 25}});
  CK(gw::ahead_covers(a, 1, 5) && gw::ahead_covers(a, 11, 14) && !gw::ahead_covers(a, 4, 6));
  CK(!gw::ahead_covers(a, 0, 1) && gw::ahead_covers(a, 20, 20) && !gw::ahead_covers(a, 25, 26));
  gw::insert_ahead_run(a, 5, 10);
  CK(a == std::vector<gw::Run>{{1, 15}, {20, 25}});
  gw::insert_ahead_run(a, 30, 31);
  gw::insert_ahead_run(a, 16, 17);
  gw::insert_ahead_run(a, 7, 7);
  CK(a == std::vector<gw::Run>{{1, 15}, {16, 17}, {20, 25}, {30, 31}});
  gw::insert_ahead_run(a, 0, 40);
  CK(a == std::vector<gw::Run>{{0, 40}});
}

TEST(watch_ask_once_uncovered_asks_each_page_run_once) {
  std::vector<gw::Run> ahead{{0, 2}};
  const usize P = gw::kPage;
  const std::vector<gw::Run> ranges{{P, 2 * P}, {4 * P, 6 * P}, {4 * P + 1, 5 * P}, {9 * P, 10 * P}, {7 * P, 7 * P},
                                    {12 * P, 13 * P}};
  u32 asks = 0;
  const auto added = gw::ask_once_uncovered(
      ahead, ranges, [](usize first) { return first == 9; },
      [&](usize first, usize) {
        ++asks;
        return first != 12;
      });
  CK(asks == 2u);
  CK(added == std::vector<gw::Run>{{4, 6}});
  CK(ahead == std::vector<gw::Run>{{0, 2}, {4, 6}});
}

TEST(watch_first_missing_and_missing_runs) {
  const std::set<usize> s{2, 3, 4, 7, 9};
  CK(gw::first_missing(s, 2, 10) == 5u && gw::first_missing(s, 2, 5) == 5u && gw::first_missing(s, 0, 4) == 0u);
  CK(gw::first_missing(s, 6, 6) == 6u);
  CK(gw::missing_runs(s, 0, 11) == std::vector<gw::Run>{{0, 2}, {5, 7}, {8, 9}, {10, 11}});
  CK(gw::missing_runs(s, 2, 5).empty() && gw::missing_runs(s, 5, 5).empty());
}

TEST(watch_read_only_why_with_the_guards_lock_held) {
  gw::detail::reset_for_tests();
  std::atomic<int> got{-1};
  {
    gw::detail::GuardsHeld held;
    std::thread t([&] { got = gw::read_only_why(0x10000, 16); });
    t.join();
  }
  CK(got.load() == 1);
  CK(gw::read_only_why(0x10000, 16) == 3 && gw::read_only_why(0x10000, 0) == 3);
}

TEST(watch_reads_and_changes_wait_for_each_other) {
  gw::detail::reset_for_tests();
  const gw::WatchCalls before = gw::watch_calls();
  gw::set_watch_calls({});
  // A change waits for the read over its bytes; a read waits for the change.
  const u64 read = gw::title_memory_reading(0x1000, 0x2000);
  std::atomic<int> step{0};
  std::thread changer([&] {
    const u64 change = gw::title_memory_remapping(0x2000, 0x100);
    step = 1;
    // Until the read over it and the gap handler both wait.
    while (gw::detail::spans_waiting() < 2) std::this_thread::yield();
    step = 2;
    gw::title_memory_remapping_done(change);
  });
  while (gw::detail::spans_waiting() < 1) std::this_thread::yield();
  CK(step.load() == 0);
  CK(!gw::title_memory_reading_now(0x2050, 1).has_value());  // the change waits: no read begins over it
  CK(gw::title_memory_reading_now(0x4000, 1).has_value());
  gw::title_memory_read_done(read);
  while (step.load() == 0) std::this_thread::yield();
  // The change is under way: a read over it waits until it ends; the gap handler on another thread too.
  std::atomic<i32> gap{0};
  std::thread faulting([&] { gap = gw::on_gap(gw::kAccessViolation, 2, 0, 0x2010); });
  const u64 again = gw::title_memory_reading(0x2000, 1);
  CK(step.load() == 2);
  faulting.join();
  CK(gap.load() == gw::kContinueExecution && gw::g_view_calls[6].load() == 1u);
  gw::title_memory_read_done(again);
  changer.join();
  CK(gw::g_remaps[0].load() == 1u);
  // The hooks' forms: ended by their range.
  gw::reading_by_range(0x8000, 16);
  gw::read_done_by_range(0x8000, 16);
  gw::read_done_by_range(0x8000, 16);
  gw::remapping_by_range(0x8000, 16);
  CK(!gw::reading_now_by_range(0x8008, 1));
  gw::remapping_done_by_range(0x8000, 16);
  CK(gw::reading_now_by_range(0x8008, 1));
  gw::read_done_by_range(0x8008, 1);
  gw::set_watch_calls(before);
  gw::detail::reset_for_tests();
}

TEST(watch_gap_queued_remap_does_not_block_existing_reader) {
  using namespace std::chrono_literals;
  gw::detail::reset_for_tests();
  const gw::WatchCalls before = gw::watch_calls();
  gw::WatchCalls calls{};
  calls.virtual_query = [](usize at, gw::Region* info) -> usize {
    *info = {};
    if (at != 0x2020) return 0;
    info->base = 0x2000;
    info->size = 0x1000;
    info->state = gw::kMemCommit;
    info->protect = gw::kPageReadOnly;
    return sizeof(gw::Region);
  };
  gw::set_watch_calls(calls);
  const u64 read = gw::title_memory_reading(0x1000, 0x2000);
  std::thread remapper([] {
    const u64 change = gw::title_memory_remapping(0x2000, 0x100);
    gw::title_memory_remapping_done(change);
  });
  const auto deadline = std::chrono::steady_clock::now() + 3s;
  while (!gw::detail::spans_waiting() && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
  const bool queued = gw::detail::spans_waiting() != 0;
  const auto overlap = gw::title_memory_reading_now(0x2050, 1);
  if (overlap) gw::title_memory_read_done(*overlap);

  // Simulate a fault in the existing read. Keep a way to release the read if the handler waits for the remapper.
  auto fault = std::async(std::launch::async, [] {
    return std::array{gw::on_gap(gw::kAccessViolation, 2, 0, 0x2010),
                      gw::on_gap(gw::kAccessViolation, 2, 0, 0x2020),
                      gw::on_gap(gw::kAccessViolation, 2, 1, 0x2020)};
  });
  const bool finished = fault.wait_for(3s) == std::future_status::ready;
  gw::title_memory_read_done(read);
  remapper.join();
  const auto result = fault.get();
  const auto waited = gw::g_view_calls[6].load();
  const auto retried = gw::g_view_calls[7].load();
  gw::set_watch_calls(before);
  gw::detail::reset_for_tests();

  CK(queued && !overlap);
  CK(finished && waited == 0 && retried == 1);
  CK(result == std::array{gw::kContinueSearch, gw::kContinueExecution, gw::kContinueSearch});
}

namespace {

struct Rng64 {
  u64 state = 0x9e37'79b9'7f4a'7c15ull;
  u64 next() noexcept {
    state += 0x9e37'79b9'7f4a'7c15ull;
    u64 z = state;
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) noexcept { return static_cast<u32>(next() % n); }
};

void set_env_epoch_watch(const char* val) {
#ifdef _WIN32
  _putenv_s("LARP_NEO_EPOCH_WATCH", val != nullptr ? val : "");
#else
  if (val != nullptr && val[0] != '\0') {
    setenv("LARP_NEO_EPOCH_WATCH", val, 1);
  } else {
    unsetenv("LARP_NEO_EPOCH_WATCH");
  }
#endif
}

bool print_bench_receipt() {
  const char* v = std::getenv("LARP_WATCH_BENCH_PRINT");
  return v != nullptr && v[0] != '\0' && v[0] != '0';
}

template <class T>
struct CountingAlloc {
  using value_type = T;
  usize* live_bytes = nullptr;

  CountingAlloc() noexcept = default;
  explicit CountingAlloc(usize* bytes) noexcept : live_bytes(bytes) {}
  template <class U>
  CountingAlloc(const CountingAlloc<U>& other) noexcept : live_bytes(other.live_bytes) {}

  T* allocate(usize n) {
    const usize bytes = n * sizeof(T);
    if (live_bytes != nullptr) *live_bytes += bytes;
    return static_cast<T*>(::operator new(bytes));
  }
  void deallocate(T* p, usize n) noexcept {
    const usize bytes = n * sizeof(T);
    if (live_bytes != nullptr) *live_bytes -= bytes;
    ::operator delete(p);
  }
  template <class U>
  bool operator==(const CountingAlloc<U>& other) const noexcept {
    return live_bytes == other.live_bytes;
  }
};

}  // namespace

TEST(watch_pagedir_two_level_40bit_radix_and_summary_bitmap) {
  static_assert(gw::PageDir::kMaxPages == (usize{1} << 24));
  static_assert(gw::PageDir::kL1Count == 1024);
  static_assert(gw::PageDir::kL2Count == 16384);
  static_assert(gw::PageDir::kLeafSummaryWords == 256);

  gw::PageDir dir;
  CK(dir.allocated_leaves() == 0u);
  CK(dir.query_range(0, gw::PageDir::kMaxPages).empty());

  // Out-of-40-bit-VA and zero-epoch stamps are rejected without allocating.
  CK(!dir.stamp(gw::PageDir::kMaxPages, 1));
  CK(!dir.stamp(gw::PageDir::kMaxPages + 99, 5));
  CK(!dir.stamp(0, 0));
  CK(dir.allocated_leaves() == 0u);

  // Boundary pages across 4 MiB summary words, 1 GiB L1 leaves, and top of 40-bit VA.
  constexpr usize kLastPage = gw::PageDir::kMaxPages - 1;
  CK(dir.stamp(0, 2));
  CK(dir.stamp(63, 4));
  CK(dir.stamp(64, 9));
  CK(dir.stamp(16383, 11));
  CK(dir.stamp(16384, 13));
  CK(dir.stamp(kLastPage, 17));
  CK(dir.allocated_leaves() == 3u);

  // Atomic max-epoch monotonicity: older epoch keeps 9; newer epoch advances to 10.
  CK(dir.stamp(64, 3));
  CK(dir.epoch_of(64) == 9u);
  CK(dir.stamp(64, 10));
  CK(dir.epoch_of(64) == 10u);

  // Advance an existing entry across the 32-bit boundary.
  constexpr u64 high = (u64{1} << 32) + 13;
  CK(dir.stamp(500, high - 14));
  CK(dir.stamp(500, high));
  CK(dir.stamp(500, high - 1));
  CK(dir.epoch_of(500) == high);

  // Sub-word, cross-word, cross-1GiB-leaf, and full-1TiB sparse range queries.
  const std::vector<std::pair<usize, u64>> sub = dir.query_range(1, 64);
  CK((sub == std::vector<std::pair<usize, u64>>{{63, 4}}));
  const std::vector<std::pair<usize, u64>> cross_word = dir.query_range(63, 65);
  CK((cross_word == std::vector<std::pair<usize, u64>>{{63, 4}, {64, 10}}));
  const std::vector<std::pair<usize, u64>> cross_leaf = dir.query_range(16383, 16385);
  CK((cross_leaf == std::vector<std::pair<usize, u64>>{{16383, 11}, {16384, 13}}));
  const std::vector<std::pair<usize, u64>> all = dir.query_range(0, gw::PageDir::kMaxPages);
  CK((all == std::vector<std::pair<usize, u64>>{
                 {0, 2}, {63, 4}, {64, 10}, {500, high}, {16383, 11}, {16384, 13}, {kLastPage, 17}}));

  dir.clear();
  CK(dir.allocated_leaves() == 0u);
  CK(dir.query_range(0, gw::PageDir::kMaxPages).empty());
}

TEST(watch_pagedir_differential_fuzz_10k_matches_legacy_map) {
  constexpr usize kTotalOps = 10'000;
  const gw::WatchCalls calls_before = gw::watch_calls();
  const gpu::neo::NeoCalls neo_before = gpu::neo::neo_calls();

  struct FuzzAnswer {
    u8 kind = 0;
    bool flag = false;
    std::optional<gw::Written> written;
    bool operator==(const FuzzAnswer&) const = default;
  };

  static bool s_epoch_arm = false;
  static Rng64 s_kernel_rng{};

  gpu::neo::NeoCalls neo_standin{};
  neo_standin.var = [](std::string_view name) -> std::optional<std::string> {
    if (name == "LARP_NEO_EPOCH_WATCH") return s_epoch_arm ? std::string("1") : std::string("0");
    return std::nullopt;
  };
  neo_standin.say = [](Level, std::string_view, std::string_view) {};
  gpu::neo::set_neo_calls(neo_standin);

  gw::WatchCalls standin{};
  standin.get_write_watch = [](u32, usize base, usize size, usize* found, usize* count, u32* gran) -> u32 {
    *gran = 4096;
    if (s_kernel_rng.below(10) == 0) return 1;
    const usize room = *count;
    const usize kernel_pages = size / gw::kKernelPage;
    if (kernel_pages == 0 || room == 0) {
      *count = 0;
      return 0;
    }
    const usize n = std::min<usize>(s_kernel_rng.below(12), room);
    std::vector<usize> addrs;
    addrs.reserve(n);
    for (usize i = 0; i < n; ++i) {
      const usize off = static_cast<usize>(s_kernel_rng.next() % kernel_pages);
      addrs.push_back(base + off * gw::kKernelPage);
    }
    std::sort(addrs.begin(), addrs.end());
    for (usize i = 0; i < n; ++i) found[i] = addrs[i];
    *count = n;
    return 0;
  };
  standin.virtual_query = [](usize at, gw::Region* info) -> usize {
    info->base = at & ~(gw::kBlock - 1);
    info->size = 4 * gw::kBlock;
    info->state = gw::kMemCommit;
    info->protect = gw::kPageReadWrite;
    info->type = (s_kernel_rng.below(4) == 0) ? gw::kMemMapped : 0x20000u;
    return sizeof(gw::Region);
  };
  standin.virtual_protect = [](usize, usize, u32, u32* old) -> bool {
    *old = gw::kPageReadWrite;
    return true;
  };
  gw::set_watch_calls(standin);

  // Three 40-bit console VA clusters: low 4 GiB, straddling a 1 GiB L1 leaf
  // boundary around 288 GiB, and near the 1 TiB 40-bit ceiling.
  constexpr std::array<usize, 3> kBases = {
      usize{0x0000'1000'0000ull},
      usize{0x0047'FF00'0000ull},
      usize{0x00FF'FE00'0000ull},
  };

  const auto run_arm = [&](bool epoch_on, std::vector<FuzzAnswer>& trace, usize* max_leaves, usize* dirty_pairs) {
    s_epoch_arm = epoch_on;
    s_kernel_rng = Rng64{0xC0DE'5EED'1234'5678ull};
    Rng64 op_rng{0xA5A5'5A5A'F00D'CAFEull};
    gw::detail::reset_for_tests();
    CK(gw::detail::epoch_watch_enabled() == epoch_on);

    trace.clear();
    trace.reserve(kTotalOps);
    *max_leaves = 0;
    *dirty_pairs = 0;

    const auto pick_span = [&]() -> gw::Run {
      const usize base = kBases[op_rng.below(static_cast<u32>(kBases.size()))];
      const usize page_off = op_rng.below(96);
      const usize byte_jit = op_rng.below(4) == 0 ? op_rng.below(4096) : 0;
      const usize start = base + page_off * gw::kPage + byte_jit;
      usize bytes = 0;
      switch (op_rng.below(5)) {
        case 0:
          bytes = static_cast<usize>(op_rng.below(4096));
          break;
        case 1:
          bytes = static_cast<usize>(1 + op_rng.below(8)) * gw::kPage;
          break;
        case 2:
          bytes = static_cast<usize>(1 + op_rng.below(48)) * gw::kPage + op_rng.below(2048);
          break;
        case 3:
          bytes = static_cast<usize>(64 + op_rng.below(128)) * gw::kPage;
          break;
        default:
          bytes = 0;
          break;
      }
      return {start, start + bytes};
    };

    for (usize step = 0; step < kTotalOps; ++step) {
      if (step > 0 && step % 1250 == 0) {
        *max_leaves = std::max(*max_leaves, gw::detail::epoch_watch_leaves());
        gw::detail::reset_for_tests();
        CK(gw::detail::epoch_watch_enabled() == epoch_on);
      }
      FuzzAnswer ans{};
      const u32 choice = op_rng.below(20);
      ans.kind = static_cast<u8>(choice);
      if (choice <= 2) {
        const u32 n = op_rng.below(7);
        std::vector<gw::Run> runs;
        runs.reserve(n);
        for (u32 i = 0; i < n; ++i) runs.push_back(pick_span());
        gw::ask_ahead(runs);
        ans.flag = gw::kept();
      } else if (choice == 3) {
        gw::ask_ahead_done();
        ans.flag = gw::kept();
      } else if (choice <= 6) {
        const u32 n = op_rng.below(7);
        std::vector<gw::Run> runs;
        runs.reserve(n);
        for (u32 i = 0; i < n; ++i) runs.push_back(pick_span());
        gw::ask_once(runs);
        ans.flag = gw::kept();
      } else if (choice == 7) {
        gw::ask_once_end();
        ans.flag = gw::kept();
      } else if (choice <= 10) {
        const auto [s, e] = pick_span();
        gw::wrote(s, e - s);
        ans.flag = gw::kept();
      } else if (choice <= 14) {
        const auto [s, e] = pick_span();
        ans.written = gw::asked(s, e);
        if (ans.written) *dirty_pairs += ans.written->second.size();
      } else if (choice <= 18) {
        const auto [s, e] = pick_span();
        ans.written = gw::writes(s, e);
        if (ans.written) *dirty_pairs += ans.written->second.size();
      } else {
        const auto [s, e] = pick_span();
        gw::title_memory_remapped(s, e - s);
        ans.flag = gw::kept();
      }
      trace.push_back(std::move(ans));
    }
    *max_leaves = std::max(*max_leaves, gw::detail::epoch_watch_leaves());
    gw::detail::reset_for_tests();
  };

  std::vector<FuzzAnswer> legacy_trace;
  std::vector<FuzzAnswer> pagedir_trace;
  usize legacy_leaves = 0;
  usize pagedir_leaves = 0;
  usize legacy_pairs = 0;
  usize pagedir_pairs = 0;

  run_arm(false, legacy_trace, &legacy_leaves, &legacy_pairs);
  run_arm(true, pagedir_trace, &pagedir_leaves, &pagedir_pairs);

  CK(legacy_trace.size() == kTotalOps && pagedir_trace.size() == kTotalOps);
  CK(legacy_leaves == 0u);
  CK(pagedir_leaves >= 3u);
  CK(legacy_pairs > 2000u && pagedir_pairs == legacy_pairs);

  usize mismatches = 0;
  for (usize i = 0; i < kTotalOps; ++i) {
    if (!(legacy_trace[i] == pagedir_trace[i])) ++mismatches;
  }
  CK(mismatches == 0u);

  gw::set_watch_calls(calls_before);
  gpu::neo::set_neo_calls(neo_before);
  gw::detail::reset_for_tests();
}

TEST(watch_epoch_switch_adheres_to_trimmed_runtime_env) {
  const gw::WatchCalls calls_before = gw::watch_calls();
  const gpu::neo::NeoCalls neo_before = gpu::neo::neo_calls();
  const char* prev = std::getenv("LARP_NEO_EPOCH_WATCH");
  const std::optional<std::string> saved_env = prev != nullptr ? std::optional<std::string>(prev) : std::nullopt;

  gpu::neo::set_neo_calls({});
  gw::WatchCalls standin{};
  standin.get_write_watch = [](u32, usize base, usize, usize* found, usize* count, u32* gran) -> u32 {
    *gran = 4096;
    if (*count >= 1) {
      found[0] = base;
      *count = 1;
    }
    return 0;
  };
  gw::set_watch_calls(standin);

  constexpr usize kBase = usize{0x2000'0000ull};
  const gw::Run kRuns[2] = {{kBase, kBase + 2 * gw::kPage}, {kBase + 4 * gw::kPage, kBase + 6 * gw::kPage}};

  // Unset, "0", and " off " keep legacy std::map (0 PageDir leaves allocated).
  for (const char* off_val : {"", "0", " off ", "false"}) {
    set_env_epoch_watch(off_val);
    gw::detail::reset_for_tests();
    CK(!gw::detail::epoch_watch_enabled());
    gw::ask_once(kRuns);
    gw::wrote(kBase + gw::kPage, gw::kPage);
    const auto ans = gw::asked(kBase, kBase + 2 * gw::kPage);
    CK(ans.has_value() && ans->second.size() == 2u);
    CK(gw::detail::epoch_watch_leaves() == 0u);
  }

  // Whitespace-padded " 1 " and "\tOn\r\n" enable PageDir and clean up on reset.
  for (const char* on_val : {" 1 ", "\tOn\r\n", "1", "ON"}) {
    set_env_epoch_watch(on_val);
    gw::detail::reset_for_tests();
    CK(gw::detail::epoch_watch_enabled());
    gw::ask_once(kRuns);
    gw::wrote(kBase + gw::kPage, gw::kPage);
    const auto ans = gw::asked(kBase, kBase + 2 * gw::kPage);
    CK(ans.has_value() && ans->second.size() == 2u);
    CK(ans && ans->second.size() == 2 && ans->second[0].first == kBase / gw::kPage &&
       ans->second[1].first == kBase / gw::kPage + 1);
    CK(gw::detail::epoch_watch_leaves() == 1u);
    gw::detail::reset_for_tests();
    CK(gw::detail::epoch_watch_leaves() == 0u);
  }

  // Each half of this write has a different backing store in epoch mode.
  constexpr usize limit = gw::PageDir::kMaxPages * gw::kPage;
  const gw::Run mixed[] = {{limit - gw::kPage, limit + gw::kPage}};
  for (const char* enabled : {"0", "1"}) {
    set_env_epoch_watch(enabled);
    gw::detail::reset_for_tests();
    gw::ask_once(mixed);
    gw::wrote(limit - gw::kPage, 2 * gw::kPage);
    const auto both = gw::asked(mixed[0].first, mixed[0].second);
    CK(both && both->second == std::vector<std::pair<usize, u64>>{
        {gw::PageDir::kMaxPages - 1, both->first}, {gw::PageDir::kMaxPages, both->first}});
    CK(gw::writes(mixed[0].first, mixed[0].second) == both);
    const auto upper = gw::asked(limit, limit + gw::kPage);
    CK(upper && upper->second == std::vector<std::pair<usize, u64>>{{gw::PageDir::kMaxPages, upper->first}});
    CK(!gw::writes(limit, limit - gw::kPage));

    // More spans than the inline snapshot can hold must use the journal.
    std::vector<gw::Run> ranges;
    for (usize i = 0; i < 65; ++i) {
      const auto base = kBase + i * (gw::kAheadGap + 2) * gw::kPage;
      ranges.emplace_back(base, base + gw::kPage);
    }
    gw::ask_once(ranges);
    const auto [first, last] = ranges.back();
    gw::wrote(first, gw::kPage);
    const auto tail = gw::asked(first, last);
    CK(tail && tail->second == std::vector<std::pair<usize, u64>>{{first / gw::kPage, tail->first}});
    CK(gw::writes(first, last) == tail);
  }

  set_env_epoch_watch(saved_env ? saved_env->c_str() : nullptr);
  gw::set_watch_calls(calls_before);
  gpu::neo::set_neo_calls(neo_before);
  gw::detail::reset_for_tests();
}

TEST(watch_pagedir_7x_abba_multi_reader_query_benchmark) {
  // Paired 7x ABBA benchmark comparing legacy std::shared_mutex + std::map (A,
  // LARP_NEO_EPOCH_WATCH=0) against lock-free AheadSnapshot + PageDir with the
  // 256-word leaf summary bitmap (B, LARP_NEO_EPOCH_WATCH=1) under 4 concurrent
  // reader threads querying shadow ranges across a 4 GiB 40-bit VA span.
  constexpr usize kBlocks = 7;
  constexpr usize kReaders = 4;
  constexpr usize kQueriesPerReader = 4'000;
  constexpr usize kSpanPages = 65'536;  // 4 GiB = four 1 GiB L1 leaves
  constexpr usize kBasePage = 16'384;   // starts at 1 GiB in 40-bit console VA

  const gw::WatchCalls calls_before = gw::watch_calls();
  const gpu::neo::NeoCalls neo_before = gpu::neo::neo_calls();

  // Precompute deterministic dirty pages: 64 active 64-page (4 MiB) buffer
  // clusters + 256 scattered single-page writes across the 4 GiB span (~4,300
  // dirty pages total), modeling static vs dynamic title-memory buffers.
  std::vector<usize> dirty_list;
  {
    std::set<usize> picked;
    Rng64 rng{0x7788'99AA'BBCC'DDEEull};
    for (usize c = 0; c < 64; ++c) {
      const usize cluster_base = kBasePage + static_cast<usize>(rng.below(static_cast<u32>(kSpanPages - 64)));
      for (usize k = 0; k < 64; ++k) picked.insert(cluster_base + k);
    }
    for (usize s = 0; s < 256; ++s) {
      picked.insert(kBasePage + rng.below(static_cast<u32>(kSpanPages)));
    }
    dirty_list.assign(picked.begin(), picked.end());
  }

  std::array<std::vector<gw::Run>, kReaders> queries;
  for (usize t = 0; t < kReaders; ++t) {
    Rng64 rng{0x1122'3344'5566'7788ull + t * 0x9e37'79b9ull};
    queries[t].reserve(kQueriesPerReader);
    for (usize q = 0; q < kQueriesPerReader; ++q) {
      const usize win_pages = 4u << rng.below(7);  // 256 KiB .. 16 MiB shadow ranges
      const usize first_page = kBasePage + rng.below(static_cast<u32>(kSpanPages - win_pages));
      queries[t].emplace_back(first_page * gw::kPage, (first_page + win_pages) * gw::kPage);
    }
  }

  static bool s_bench_epoch = false;
  static const std::vector<usize>* s_dirty_ptr = nullptr;
  s_dirty_ptr = &dirty_list;

  gpu::neo::NeoCalls neo_standin{};
  neo_standin.var = [](std::string_view name) -> std::optional<std::string> {
    if (name == "LARP_NEO_EPOCH_WATCH") return s_bench_epoch ? std::string("1") : std::string("0");
    return std::nullopt;
  };
  neo_standin.say = [](Level, std::string_view, std::string_view) {};
  gpu::neo::set_neo_calls(neo_standin);

  gw::WatchCalls standin{};
  standin.get_write_watch = [](u32, usize base, usize size, usize* found, usize* count, u32* gran) -> u32 {
    *gran = 4096;
    const usize lo = base / gw::kPage;
    const usize hi = (base + size) / gw::kPage;
    usize out = 0;
    const usize cap = *count;
    for (const usize p : *s_dirty_ptr) {
      if (p >= lo && p < hi && out < cap) found[out++] = p * gw::kPage;
    }
    *count = out;
    return 0;
  };
  gw::set_watch_calls(standin);

  const auto run_sub = [&](bool epoch_on, u64* checksum_out) -> double {
    s_bench_epoch = epoch_on;
    gw::detail::reset_for_tests();
    CK(gw::detail::epoch_watch_enabled() == epoch_on);

    const gw::Run cover[2] = {
        {kBasePage * gw::kPage, (kBasePage + kSpanPages / 2) * gw::kPage},
        {(kBasePage + kSpanPages / 2) * gw::kPage, (kBasePage + kSpanPages) * gw::kPage},
    };
    gw::ask_once(cover);
    for (usize i = 0; i < dirty_list.size(); i += 256) {
      gw::wrote(dirty_list[i] * gw::kPage, gw::kPage);
    }
    CK(gw::detail::epoch_watch_leaves() == (epoch_on ? 4u : 0u));

    std::latch ready_latch(static_cast<std::ptrdiff_t>(kReaders));
    std::latch start_latch(1);
    std::array<u64, kReaders> sums{};
    std::array<std::thread, kReaders> pool;
    for (usize t = 0; t < kReaders; ++t) {
      pool[t] = std::thread([&, t] {
        ready_latch.count_down();
        start_latch.wait();
        u64 acc = 0;
        for (const auto& [s, e] : queries[t]) {
          const auto w = gw::asked(s, e);
          if (w) {
            acc += w->first;
            for (const auto& [p, ep] : w->second) acc += (p * 1315423911ull) ^ ep;
          }
        }
        sums[t] = acc;
      });
    }
    ready_latch.wait();
    const auto t0 = std::chrono::steady_clock::now();
    start_latch.count_down();
    for (auto& th : pool) th.join();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    u64 total_sum = 0;
    for (const u64 s : sums) total_sum ^= (s + 0x9e37'79b9'7f4a'7c15ull);
    *checksum_out = total_sum;
    gw::detail::reset_for_tests();
    return ms;
  };

  // Untimed warm-up of both arms.
  u64 warm_a = 0;
  u64 warm_b = 0;
  (void)run_sub(false, &warm_a);
  (void)run_sub(true, &warm_b);
  CK(warm_a != 0u && warm_a == warm_b);

  std::array<double, kBlocks> block_a_ms{};
  std::array<double, kBlocks> block_b_ms{};
  const bool verbose = print_bench_receipt();
  if (verbose) {
    std::printf("  [7x ABBA] readers=%zu queries_per_sub=%zu span=4GiB dirty=%zu\n", kReaders,
                kReaders * kQueriesPerReader, dirty_list.size());
  }

  for (usize b = 0; b < kBlocks; ++b) {
    u64 sa1 = 0;
    u64 sb1 = 0;
    u64 sb2 = 0;
    u64 sa2 = 0;
    const double a1 = run_sub(false, &sa1);
    const double b1 = run_sub(true, &sb1);
    const double b2 = run_sub(true, &sb2);
    const double a2 = run_sub(false, &sa2);
    CK(sa1 == warm_a && sb1 == warm_a && sb2 == warm_a && sa2 == warm_a);
    block_a_ms[b] = 0.5 * (a1 + a2);
    block_b_ms[b] = 0.5 * (b1 + b2);
    if (verbose) {
      std::printf(
          "  block %zu: A1=%.3f ms  B1=%.3f ms  B2=%.3f ms  A2=%.3f ms | A_mean=%.3f ms  B_mean=%.3f ms  %.2fx\n",
          b + 1, a1, b1, b2, a2, block_a_ms[b], block_b_ms[b],
          block_b_ms[b] > 0.0 ? block_a_ms[b] / block_b_ms[b] : 0.0);
    }
  }

  auto sorted_a = block_a_ms;
  auto sorted_b = block_b_ms;
  std::sort(sorted_a.begin(), sorted_a.end());
  std::sort(sorted_b.begin(), sorted_b.end());
  const double med_a = sorted_a[kBlocks / 2];
  const double med_b = sorted_b[kBlocks / 2];
  const double iqr_a = sorted_a[5] - sorted_a[1];
  const double iqr_b = sorted_b[5] - sorted_b[1];
  if (verbose) {
    std::printf(
        "  summary (N=7 paired ABBA blocks): A(map+shared_mutex) median=%.3f ms IQR=%.3f ms [%.3f..%.3f] | "
        "B(PageDir) median=%.3f ms IQR=%.3f ms [%.3f..%.3f] | speedup=%.2fx checksum=0x%llx\n",
        med_a, iqr_a, sorted_a[1], sorted_a[5], med_b, iqr_b, sorted_b[1], sorted_b[5],
        med_b > 0.0 ? med_a / med_b : 0.0, static_cast<unsigned long long>(warm_a));
  }

  gw::set_watch_calls(calls_before);
  gpu::neo::set_neo_calls(neo_before);
  gw::detail::reset_for_tests();
}

TEST(watch_pagedir_concurrent_writer_and_readers_never_tear_snapshots) {
  constexpr usize kPages = 32;
  constexpr usize kReaders = 4;
  constexpr usize kWriterIters = 4'000;
  constexpr usize kBase = usize{0x3000'0000ull};
  constexpr usize kP0 = kBase / gw::kPage;

  const gw::WatchCalls calls_before = gw::watch_calls();
  const gpu::neo::NeoCalls neo_before = gpu::neo::neo_calls();

  gpu::neo::NeoCalls neo_standin{};
  neo_standin.var = [](std::string_view name) -> std::optional<std::string> {
    if (name == "LARP_NEO_EPOCH_WATCH") return std::string("1");
    return std::nullopt;
  };
  neo_standin.say = [](Level, std::string_view, std::string_view) {};
  gpu::neo::set_neo_calls(neo_standin);

  gw::WatchCalls standin{};
  standin.get_write_watch = [](u32, usize base, usize size, usize* found, usize* count, u32* gran) -> u32 {
    *gran = 4096;
    const usize n_pages = size / gw::kPage;
    const usize cap = *count;
    usize out = 0;
    for (usize i = 0; i < n_pages && out < cap; ++i) {
      found[out++] = base + i * gw::kPage;
    }
    *count = out;
    return 0;
  };
  gw::set_watch_calls(standin);

  gw::detail::reset_for_tests();
  CK(gw::detail::epoch_watch_enabled());

  const gw::Run cover[2] = {
      {kBase, kBase + (kPages / 2) * gw::kPage},
      {kBase + (kPages / 2) * gw::kPage, kBase + kPages * gw::kPage},
  };
  gw::ask_once(cover);

  std::latch ready_latch(static_cast<std::ptrdiff_t>(kReaders));
  std::latch start_latch(1);
  std::atomic<bool> stop{false};
  std::atomic<usize> violations{0};
  std::atomic<usize> observed{0};

  const auto check_snapshot = [&](const std::optional<gw::Written>& w) {
    if (!w) return;
    observed.fetch_add(1, std::memory_order_relaxed);
    if (w->second.size() != kPages) {
      violations.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    const u64 outer_ep = w->second[0].second;
    const u64 inner_ep = w->second[8].second;
    if (inner_ep < outer_ep) {
      violations.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    for (usize i = 0; i < kPages; ++i) {
      const auto [p, ep] = w->second[i];
      const u64 expected_band_ep = (i >= 8 && i < 24) ? inner_ep : outer_ep;
      if (p != kP0 + i || ep > w->first || ep != expected_band_ep) {
        violations.fetch_add(1, std::memory_order_relaxed);
        return;
      }
    }
  };

  // Phase 1: 4 concurrent readers calling `asked()` while writer alternates
  // 32-page `wrote()`, 16-page `wrote()`, and `ask_once()` refreshes.
  std::array<std::thread, kReaders> readers;
  for (usize t = 0; t < kReaders; ++t) {
    readers[t] = std::thread([&] {
      ready_latch.count_down();
      start_latch.wait();
      while (!stop.load(std::memory_order_acquire)) {
        check_snapshot(gw::asked(kBase, kBase + kPages * gw::kPage));
      }
    });
  }

  ready_latch.wait();
  start_latch.count_down();

  for (usize iter = 0; iter < kWriterIters; ++iter) {
    if ((iter & 63u) == 63u) {
      gw::ask_once(cover);
    } else if ((iter & 1u) == 0) {
      gw::wrote(kBase, kPages * gw::kPage);
    } else {
      gw::wrote(kBase + 8 * gw::kPage, 16 * gw::kPage);
    }
  }
  stop.store(true, std::memory_order_release);
  for (auto& th : readers) th.join();

  // Phase 2: 4 concurrent readers calling covered `writes()` while `ask_once`
  // stays active and writer alternates 32-page and 16-page `wrote()` calls.
  std::latch ready2(static_cast<std::ptrdiff_t>(kReaders));
  std::latch start2(1);
  std::atomic<bool> stop2{false};
  for (usize t = 0; t < kReaders; ++t) {
    readers[t] = std::thread([&] {
      ready2.count_down();
      start2.wait();
      do {
        check_snapshot(gw::writes(kBase, kBase + kPages * gw::kPage));
      } while (!stop2.load(std::memory_order_acquire));
    });
  }
  ready2.wait();
  start2.count_down();
  for (usize iter = 0; iter < 2'000; ++iter) {
    if ((iter & 1u) == 0) {
      gw::wrote(kBase, kPages * gw::kPage);
    } else {
      gw::wrote(kBase + 8 * gw::kPage, 16 * gw::kPage);
    }
  }
  stop2.store(true, std::memory_order_release);
  for (auto& th : readers) th.join();

  CK(observed.load() > 0u);
  CK(violations.load() == 0u);

  gw::set_watch_calls(calls_before);
  gpu::neo::set_neo_calls(neo_before);
  gw::detail::reset_for_tests();
}

TEST(watch_pagedir_standalone_memory_and_lookup_vs_map) {
  // Single-thread measurement of PageDir alone against std::map<usize, u64>
  // with no mutexes and no seqlock, reporting exact allocated bytes and lookup
  // time across sparse, crossover, dense, and wide 12 GiB dirty-page layouts.
  using TrackedMap =
      std::map<usize, u64, std::less<usize>, CountingAlloc<std::pair<const usize, u64>>>;

  struct Case {
    const char* name;
    usize base_page;
    usize span_pages;
    usize clusters;
    usize cluster_len;
    usize scattered;
  };
  constexpr std::array<Case, 4> kCases = {{
      {"sparse_4gib_64p", 16'384, 65'536, 0, 0, 64},
      {"medium_4gib_4300p", 16'384, 65'536, 64, 64, 256},
      {"dense_4gib_24576p", 16'384, 65'536, 384, 64, 512},
      {"wide_12gib_512p", 16'384, 196'608, 12, 32, 128},
  }};
  constexpr usize kBlocks = 7;
  constexpr usize kQueries = 8'000;

  const bool verbose = print_bench_receipt();
  if (verbose) {
    std::printf("  [PageDir standalone] sizeof(PageDir)=%zu B, sizeof(Leaf)=%zu B\n", sizeof(gw::PageDir),
                sizeof(gw::PageDir::Leaf));
  }

  for (usize ci = 0; ci < kCases.size(); ++ci) {
    const Case& c = kCases[ci];
    std::vector<std::pair<usize, u64>> stamps;
    {
      std::map<usize, u64> uniq;
      Rng64 rng{0x2468'ACE0'1357'9BDFull + ci * 0x9e37'79b9ull};
      u64 ep = 1;
      for (usize cl = 0; cl < c.clusters; ++cl) {
        const usize start = c.base_page + rng.below(static_cast<u32>(c.span_pages - c.cluster_len));
        for (usize k = 0; k < c.cluster_len; ++k) uniq[start + k] = ++ep;
      }
      for (usize s = 0; s < c.scattered; ++s) {
        uniq[c.base_page + rng.below(static_cast<u32>(c.span_pages))] = ++ep;
      }
      stamps.assign(uniq.begin(), uniq.end());
    }

    usize map_heap_bytes = 0;
    {
      TrackedMap m{std::less<usize>{}, CountingAlloc<std::pair<const usize, u64>>{&map_heap_bytes}};
      gw::PageDir dir;
      CK(dir.resident_bytes() == sizeof(gw::PageDir));
      for (const auto& [p, ep] : stamps) {
        m[p] = ep;
        CK(dir.stamp(p, ep));
      }
      const usize map_total_bytes = sizeof(m) + map_heap_bytes;
      const usize dir_total_bytes = dir.resident_bytes();
      CK(dir_total_bytes == sizeof(gw::PageDir) + dir.allocated_leaves() * sizeof(gw::PageDir::Leaf));

      std::vector<std::pair<usize, usize>> queries;
      queries.reserve(kQueries);
      Rng64 qrng{0x55AA'33CC'77EE'1199ull + ci};
      for (usize q = 0; q < kQueries; ++q) {
        const usize win = usize{1} << qrng.below(9);  // 64 KiB .. 16 MiB
        const usize lo = c.base_page + qrng.below(static_cast<u32>(c.span_pages - win));
        queries.emplace_back(lo, lo + win);
      }

      // Exact output equivalence check across all 8,000 range queries.
      std::vector<std::pair<usize, u64>> out_map;
      std::vector<std::pair<usize, u64>> out_dir;
      for (const auto& [lo, hi] : queries) {
        out_map.clear();
        for (auto it = m.lower_bound(lo); it != m.end() && it->first < hi; ++it) out_map.emplace_back(*it);
        out_dir.clear();
        dir.append_range(lo, hi, out_dir);
        CK(out_map == out_dir);
      }

      const auto run_map = [&](u64* sum_out) -> double {
        std::vector<std::pair<usize, u64>> buf;
        u64 acc = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (const auto& [lo, hi] : queries) {
          buf.clear();
          for (auto it = m.lower_bound(lo); it != m.end() && it->first < hi; ++it) buf.emplace_back(*it);
          acc += buf.size();
          if (!buf.empty()) acc ^= (buf.front().first * 1315423911ull) + buf.back().second;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        *sum_out = acc;
        return ms;
      };

      const auto run_dir = [&](u64* sum_out) -> double {
        std::vector<std::pair<usize, u64>> buf;
        u64 acc = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (const auto& [lo, hi] : queries) {
          buf.clear();
          dir.append_range(lo, hi, buf);
          acc += buf.size();
          if (!buf.empty()) acc ^= (buf.front().first * 1315423911ull) + buf.back().second;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        *sum_out = acc;
        return ms;
      };

      u64 wm = 0;
      u64 wd = 0;
      (void)run_map(&wm);
      (void)run_dir(&wd);
      CK(wm == wd);

      std::array<double, kBlocks> a_ms{};
      std::array<double, kBlocks> b_ms{};
      for (usize b = 0; b < kBlocks; ++b) {
        u64 s1 = 0, s2 = 0, s3 = 0, s4 = 0;
        const double a1 = run_map(&s1);
        const double b1 = run_dir(&s2);
        const double b2 = run_dir(&s3);
        const double a2 = run_map(&s4);
        CK(s1 == wm && s2 == wm && s3 == wm && s4 == wm);
        a_ms[b] = 0.5 * (a1 + a2);
        b_ms[b] = 0.5 * (b1 + b2);
      }
      std::sort(a_ms.begin(), a_ms.end());
      std::sort(b_ms.begin(), b_ms.end());
      const double med_a = a_ms[kBlocks / 2];
      const double med_b = b_ms[kBlocks / 2];
      if (verbose) {
        std::printf(
            "  case %-18s dirty=%5zu leaves=%2zu | map_bytes=%8zu dir_bytes=%8zu | "
            "map=%.3f ms (%.1f ns/q) dir=%.3f ms (%.1f ns/q) speedup=%.2fx\n",
            c.name, stamps.size(), dir.allocated_leaves(), map_total_bytes, dir_total_bytes, med_a,
            (med_a * 1e6) / static_cast<double>(kQueries), med_b, (med_b * 1e6) / static_cast<double>(kQueries),
            med_b > 0.0 ? med_a / med_b : 0.0);
      }
    }
    CK(map_heap_bytes == 0u);
  }
}
