// larp core: IntervalMap, overlapping [begin, end) ranges with values
// (design §7: finals, creations, nested buffers). Replaces RwLock<BTreeMap>
// range scans.
//
// A flat vector sorted by begin, plus a running maximum of `end` over the
// prefix. A stabbing query (which ranges hold address x?) binary-searches
// the last range starting at or before x, then walks left while the prefix
// maximum still reaches past x: O(log n + k) for well-behaved sets, and
// cache-friendly. Updates rebuild the prefix array: O(n), meant for sets
// that are read per draw and changed rarely (readers can be given an
// immutable snapshot for RCU-style publication).
#pragma once

#include <algorithm>
#include <vector>

#include "larp/core/base.h"

namespace larp {

template <class V>
class IntervalMap {
 public:
  struct Range {
    u64 begin, end;  // [begin, end), begin < end
    V value;
  };

  [[nodiscard]] usize size() const noexcept { return ranges_.size(); }
  [[nodiscard]] bool empty() const noexcept { return ranges_.empty(); }
  [[nodiscard]] const std::vector<Range>& ranges() const noexcept { return ranges_; }

  void insert(u64 begin, u64 end, V value) {
    LARP_ASSERT(begin < end);
    auto at = std::upper_bound(ranges_.begin(), ranges_.end(), begin,
                               [](u64 b, const Range& r) { return b < r.begin; });
    ranges_.insert(at, Range{begin, end, std::move(value)});
    rebuild();
  }

  // Removes every range for which pred(range) is true. Returns how many.
  template <class P>
  usize erase_if(P&& pred) {
    const auto it = std::remove_if(ranges_.begin(), ranges_.end(), pred);
    const usize n = static_cast<usize>(ranges_.end() - it);
    ranges_.erase(it, ranges_.end());
    if (n) rebuild();
    return n;
  }

  // Calls f(range) for every range containing x (in descending begin order).
  template <class F>
  void stab(u64 x, F&& f) const {
    auto it = std::upper_bound(ranges_.begin(), ranges_.end(), x,
                               [](u64 v, const Range& r) { return v < r.begin; });
    for (usize i = static_cast<usize>(it - ranges_.begin()); i-- > 0;) {
      if (max_end_[i] <= x) break;  // nothing at or before i reaches x
      if (ranges_[i].end > x) f(ranges_[i]);
    }
  }

  // Calls f(range) for every range overlapping [begin, end).
  template <class F>
  void overlaps(u64 begin, u64 end, F&& f) const {
    if (begin >= end) return;
    auto it = std::lower_bound(ranges_.begin(), ranges_.end(), end,
                               [](const Range& r, u64 v) { return r.begin < v; });
    for (usize i = static_cast<usize>(it - ranges_.begin()); i-- > 0;) {
      if (max_end_[i] <= begin) break;
      if (ranges_[i].end > begin) f(ranges_[i]);
    }
  }

  // The innermost (latest-starting) range holding x, or nullptr.
  [[nodiscard]] const Range* innermost(u64 x) const {
    const Range* best = nullptr;
    stab(x, [&](const Range& r) {
      if (!best) best = &r;
    });
    return best;
  }

 private:
  void rebuild() {
    max_end_.resize(ranges_.size());
    u64 m = 0;
    for (usize i = 0; i < ranges_.size(); ++i) {
      m = ranges_[i].end > m ? ranges_[i].end : m;
      max_end_[i] = m;
    }
  }

  std::vector<Range> ranges_;
  std::vector<u64> max_end_;
};

}  // namespace larp
