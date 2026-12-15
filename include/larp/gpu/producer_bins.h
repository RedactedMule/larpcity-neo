#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <format>
#include <string>
#include "larp/gpu/framewaits.h"

namespace larp::gpu::framewaits::detail {

// Each recording thread writes a separate row. Keep rows for the process
// lifetime so that a report never races a thread exit or a slot reassignment.
// After the cap, still count every event but never guess its origin.
struct ProducerBins {
  static_assert(kSlices == 48);
  static constexpr usize kWorkers = 64;
  static constexpr usize kBuckets = 9;
  static constexpr usize kCells = 53; // 0..46 ms and six later ranges
  static constexpr auto rx = std::memory_order_relaxed;
  using Histogram = std::array<u64, kSlices>;
  using Parts = std::array<std::array<u64, kBuckets>, 2>;
  struct alignas(64) Row {
    std::atomic<u32> id{};
    std::array<std::array<std::atomic<u64>, kCells>, 2> values{};
    void add(Then kind, u64 ms) noexcept {
      values[static_cast<usize>(kind)][cell(ms)].fetch_add(1, rx);
    }
  };
  std::atomic<usize> issued{};
  std::array<Row, kWorkers + 1> rows{};

  static constexpr usize cell(u64 ms) noexcept {
    return ms < 47 ? static_cast<usize>(ms) : ms < 56 ? 47 : ms < 64 ? 48 :
           ms < 80 ? 49 : ms < 96 ? 50 : ms < 128 ? 51 : 52;
  }
  static constexpr usize bucket(usize i) noexcept {
    return i < 16 ? 0 : i < 33 ? 1 : i < 47 ? 2 : i - 44;
  }
  Row& acquire(u32 id) noexcept {
    const auto index = issued.fetch_add(1, rx);
    if (index >= kWorkers) return rows[kWorkers];
    rows[index].id.store(id, std::memory_order_release);
    return rows[index];
  }
  template<class Visit>
  void take(Histogram& draws, Histogram& executes, Visit&& visit) {
    const usize count = std::min(issued.load(rx), kWorkers + 1);
    for (usize index = 0; index < count; ++index) {
      auto& row = rows[index];
      const auto id = row.id.load(std::memory_order_acquire);
      if (!id && index != kWorkers) continue; // reservation not published yet
      Parts parts{};
      bool seen = false;
      for (usize what = 0; what < 2; ++what) {
        auto& sums = what ? executes : draws;
        for (usize i = 0; i < kCells; ++i) {
          const auto value = row.values[what][i].exchange(0, rx);
          sums[std::min(i, kSlices - 1)] += value;
          parts[what][bucket(i)] += value;
          seen |= value != 0;
        }
      }
      if (seen) visit(index, id, parts);
    }
  }
  u64 total(Then what) const noexcept {
    u64 n = 0;
    for (const auto& row : rows)
      for (const auto& v : row.values[static_cast<usize>(what)]) n += v.load(rx);
    return n;
  }
  void clear_counts() noexcept {
    for (auto& row : rows)
      for (auto& values : row.values)
        for (auto& v : values) v.store(0, rx);
  }
  static std::string line(f64 frames, usize index, u32 id, const Parts& parts) {
    auto text = std::format("producer counts over {:.0f} frames slot={} tid={} ms=0,16,33,47,56,64,80,96,128", frames, index, id);
    for (usize k = 0; k < 2; ++k) {
      text += k ? " executes=" : " draws=";
      for (usize i = 0; i < kBuckets; ++i) {
        if (i) text += ',';
        text += std::to_string(parts[k][i]);
      }
    }
    return text;
  }
};
}  // namespace larp::gpu::framewaits::detail
