// Batch slot lookup for mip uploads (Elliot Mason, #376, larp #5399).
#pragma once

#include <span>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/containers/flat_map.h"

namespace larp::gpu::texevents {

// Snapshot the distinct title slots in first-seen order under one registry lock.
[[nodiscard]] std::vector<u64> slots_showing_batch(std::span<const u64> addresses);

namespace detail {
template <class Map>
[[nodiscard]] std::vector<u64> collect_slots_showing(std::span<const u64> addresses, const Map& by_address) {
  FlatMap<u64, u8> seen_addresses, seen_slots;
  std::vector<u64> out;
  for (const u64 address : addresses) {
    if (!seen_addresses.try_emplace(address).second) continue;
    if (const auto entries = by_address.find(address); entries != by_address.end())
      for (const auto& entry : entries->second)
        if (seen_slots.try_emplace(entry.first).second) out.push_back(entry.first);
  }
  return out;
}
}  // namespace detail
}  // namespace larp::gpu::texevents
