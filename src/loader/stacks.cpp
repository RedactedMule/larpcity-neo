// The parts of stacks.h that do not depend on the system: the LARP_STACKS time list and the schedule loop
// (moved from stacks_win.cpp as they were).
#include <algorithm>
#include <charconv>
#include <cmath>
#include <string_view>
#include <system_error>
#include <thread>
#include <chrono>
#include <optional>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/platform.h"
#include "larp/loader/stacks.h"

namespace larp::stacks {
namespace {

// A time as Rust's f64 parse reads it (after trimming); nullopt otherwise.
std::optional<double> parse_seconds(std::string_view s) noexcept {
  const auto space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
  while (!s.empty() && space(s.front())) s.remove_prefix(1);
  while (!s.empty() && space(s.back())) s.remove_suffix(1);
  if (!s.empty() && s.front() == '+') {
    s.remove_prefix(1);
    if (s.empty() || s.front() == '+' || s.front() == '-') return std::nullopt;
  }
  if (s.empty()) return std::nullopt;
  double value = 0.0;
  const char* end = s.data() + s.size();
  const auto [p, ec] = std::from_chars(s.data(), end, value);
  if (ec != std::errc{} || p != end) return std::nullopt;
  return value;
}

}  // namespace

namespace detail {

std::vector<u64> parse_times(std::string_view list) {
  std::vector<u64> times;
  std::string_view rest = list;
  for (;;) {
    const usize comma = rest.find(',');
    if (const auto t = parse_seconds(rest.substr(0, comma))) {
      const double v = *t;
      u64 ns;
      if (!std::isfinite(v)) {
        ns = kNever;
      } else if (v <= 0.0) {
        ns = 0;
      } else if (v >= 18446744073709551616.0) {  // u64::MAX as f64
        ns = kNever;
      } else {
        // Duration::from_secs_f64 holds it; as nanoseconds a u64 holds 584
        // years of it, and what is beyond never comes.
        const double as_ns = v * 1e9;
        ns = as_ns >= 18446744073709551615.0 ? kNever - 1 : static_cast<u64>(as_ns);
      }
      times.push_back(ns);
    }
    if (comma == std::string_view::npos) break;
    rest.remove_prefix(comma + 1);
  }
  std::sort(times.begin(), times.end());
  return times;
}

void run_schedule(const std::vector<u64>& times, u64 start_ns) {
  for (const u64 at : times) {
    for (;;) {
      const u64 elapsed = thread::now_ns() - start_ns;
      if (at != kNever && elapsed >= at) break;
      // kNever: sleeps for good, as the Rust thread does on Duration::MAX.
      const u64 ms = at == kNever ? 0x7fffffffu : (at - elapsed + 999'999) / 1'000'000;
      std::this_thread::sleep_for(std::chrono::milliseconds(ms >= 0x7fffffffu ? 0x7fffffffu : ms));
    }
    dump_stacks();
  }
}

}  // namespace detail

}  // namespace larp::stacks
