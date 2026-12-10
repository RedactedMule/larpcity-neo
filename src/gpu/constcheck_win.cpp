#include "larp/gpu/constcheck.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <string_view>

#include "larp/core/log.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/regions.h"

namespace larp::gpu::constcheck {
namespace {

constexpr std::string_view kModule = "larp_gpu::constcheck";

// Since the start: the ranges that differ, counted by their size and by
// whether they lie in the transient pool (the size names the title's
// allocation site), and the lines said about them.
constexpr u32 kSaidPerSize = 6;
constexpr u32 kSaidInAll = 96;

// The most views `read_past` says, of each of the two.
constexpr std::array<usize, 2> kPastSaidMost{64, 32};

std::array<std::atomic<u64>, detail::kCounts> g_counts{};
std::array<std::atomic<u64>, detail::kPastCounts> g_past{};
std::array<std::mutex, 2> g_past_said_lock{};
std::array<std::vector<Place>, 2> g_past_said{};
std::atomic<u64> g_last_frame{u64{0} - 1};
std::mutex g_sizes_lock;
std::vector<detail::SizeCount> g_sizes;

std::mutex g_hooks_lock;
ConstcheckHooks g_hooks;

void add(usize i, u64 n) { g_counts[i].fetch_add(n, std::memory_order_relaxed); }

ConstcheckHooks hooks_copy() noexcept {
  const std::lock_guard guard(g_hooks_lock);
  return g_hooks;
}

// Title memory `[from, to)` read on the CPU: what holds its mapping still, if
// views the runtime mapped show every byte of it now.
std::optional<Reading> readable(u64 from, u64 to) {
  const ConstcheckHooks hooks = hooks_copy();
  if (hooks.title_memory_reading_now == nullptr || hooks.titleviews_shown == nullptr) return std::nullopt;
  const usize at = static_cast<usize>(from);
  const usize len = static_cast<usize>(to - from);
  Reading held = hooks.title_memory_reading_now(at, len);
  if (!held) return std::nullopt;
  if (!hooks.titleviews_shown(at, len)) return std::nullopt;
  return held;
}

// Appends the `len` bytes of title memory at `address` to `to`. The bytes are
// mapped and stay so for the call (`readable`).
void append(std::vector<u8>& to, u64 address, usize len) {
  const usize old = to.size();
  to.resize(old + len);
  std::memcpy(to.data() + old, reinterpret_cast<const void*>(static_cast<uptr>(address)), len);
}

std::string join(const std::vector<std::string>& parts, std::string_view sep) {
  std::string out;
  for (usize i = 0; i < parts.size(); ++i) {
    if (i != 0) out += sep;
    out += parts[i];
  }
  return out;
}

// regions::describe(regions::base_of(address)), or the address alone where
// those diagnostics-only halves of regions.rs are not hooked.
std::string described(u64 address) {
  const ConstcheckHooks hooks = hooks_copy();
  const usize at = static_cast<usize>(address);
  // The two regions halves are all-or-nothing: a describe without a base
  // would name the address itself as the reservation.
  if (hooks.regions_base_of != nullptr && hooks.regions_describe != nullptr) {
    return hooks.regions_describe(hooks.regions_base_of(at));
  }
  return std::format("{:#x}", at);
}

// The first four dwords from `first` on, little-endian, as `{:08x}`.
std::string dwords(const std::vector<u8>& bytes, usize first) {
  std::vector<std::string> out;
  for (usize at = first; at + 4 <= bytes.size() && out.size() < 4; at += 4) {
    const u32 word = static_cast<u32>(bytes[at]) | (static_cast<u32>(bytes[at + 1]) << 8) |
                     (static_cast<u32>(bytes[at + 2]) << 16) | (static_cast<u32>(bytes[at + 3]) << 24);
    out.push_back(std::format("{:08x}", word));
  }
  return join(out, " ");
}

// Counts a range of `size` bytes that differs; whether a line is said about
// it.
bool said(u32 size, bool transient) {
  const std::lock_guard guard(g_sizes_lock);
  u32 all = 0;
  for (const detail::SizeCount& s : g_sizes) all += s.said;
  usize at = 0;
  bool found = false;
  for (usize i = 0; i < g_sizes.size(); ++i) {
    if (g_sizes[i].size == size && g_sizes[i].transient == transient) {
      at = i;
      found = true;
      break;
    }
  }
  if (!found) {
    g_sizes.push_back(detail::SizeCount{size, transient, 0, 0});
    at = g_sizes.size() - 1;
  }
  detail::SizeCount& entry = g_sizes[at];
  entry.n += 1;
  const bool say = entry.said < kSaidPerSize && all < kSaidInAll;
  entry.said += say ? 1 : 0;
  return say;
}

// The `size` bytes of constants at `address`, named by a bind of `pipeline`,
// held `then` at their list's submission (in `frame`, at `when`) and hold
// `now`, which differs: counted, and said for the first of each size.
void differs(u64 address, u32 size, usize pipeline, const std::vector<u8>& then, const std::vector<u8>& now, u64 frame,
             std::chrono::steady_clock::time_point when) {
  u64 differ = 0;
  usize first = 0;
  for (usize i = 0; i < then.size() && i < now.size(); ++i) {
    if (then[i] != now[i]) {
      if (differ == 0) first = i;
      ++differ;
    }
  }
  first &= ~usize{3};
  const bool transient = regions::in_execute_read(static_cast<usize>(address), static_cast<usize>(size));
  add(transient ? detail::kDifferentTransient : detail::kDifferentElsewhere, 1);
  add(detail::kDifferentOff256, address % 256 != 0 ? 1 : 0);
  add(detail::kDifferentBytes, differ);
  if (!said(size, transient)) return;
  const f64 ms = std::chrono::duration<f64>(std::chrono::steady_clock::now() - when).count() * 1e3;
  log_text(Level::Warn, kModule,
           std::format("table constants: those read in the heap view changed between their list's submission and "
                       "its run: {:#x}+{:#x} ({} 256 bytes; {}), named by a bind of pipeline {:#x}; {} bytes differ, "
                       "from +{:#x}: {} at the submission, {} now; submitted in frame {}, {:.1f} ms ago, now frame {}",
                       address, size, address % 256 == 0 ? "on" : "off", described(address), pipeline, differ, first,
                       dwords(then, first), dwords(now, first), frame, ms, frame::current()));
}

}  // namespace

void set_constcheck_hooks(const ConstcheckHooks& hooks) noexcept {
  const std::lock_guard guard(g_hooks_lock);
  g_hooks = hooks;
}

ConstcheckHooks constcheck_hooks() noexcept { return hooks_copy(); }

void Held::note(u64 address, u32 size, usize pipeline) {
  if (size != 0 && !taken_.has_value() && seen_.insert({address, size}).second) {
    ranges_.emplace_back(address, size, pipeline);
  }
}

std::pair<u64, u64> Held::span() const noexcept {
  std::pair<u64, u64> out{u64{0} - 1, 0};
  for (const auto& [address, size, pipeline] : ranges_) {
    (void)pipeline;
    out.first = std::min(out.first, address);
    out.second = std::max(out.second, address + static_cast<u64>(size));
  }
  return out;
}

void Held::take() {
  if (ranges_.empty() || taken_.has_value()) return;
  taken_ = Taken{frame::current(), std::chrono::steady_clock::now()};
  bytes_.clear();
  const auto [from, to] = span();
  const std::optional<Reading> held = readable(from, to);
  if (!held.has_value()) return;
  for (const auto& [address, size, pipeline] : ranges_) {
    (void)pipeline;
    append(bytes_, address, static_cast<usize>(size));
  }
}

void Held::compare() {
  if (!taken_.has_value()) return;
  const Taken taken = *taken_;
  taken_.reset();
  const auto [from, to] = span();
  const std::optional<Reading> held = bytes_.empty() ? std::nullopt : readable(from, to);
  if (!held.has_value()) {
    add(detail::kNotRead, static_cast<u64>(ranges_.size()));
  } else {
    add(detail::kCompared, static_cast<u64>(ranges_.size()));
    usize offset = 0;
    bool any = false;
    std::vector<u8> now;
    for (const auto& [address, size, pipeline] : ranges_) {
      const u8* const then_at = bytes_.data() + offset;
      const std::vector<u8> then(then_at, then_at + static_cast<usize>(size));
      offset += static_cast<usize>(size);
      now.clear();
      append(now, address, static_cast<usize>(size));
      if (then == now) continue;
      any = true;
      differs(address, size, pipeline, then, now, taken.frame, taken.when);
    }
    if (any) {
      add(detail::kLists, 1);
      if (g_last_frame.exchange(taken.frame, std::memory_order_relaxed) != taken.frame) add(detail::kFrames, 1);
    }
  }
  ranges_.clear();
  seen_.clear();
  bytes_.clear();
}

void Held::reuse() {
  ranges_.clear();
  seen_.clear();
  bytes_.clear();
  taken_.reset();
}

void read_past(const Place& place, u64 address, u32 size, u32 end, u32 computed,
               const std::function<std::string()>& program) {
  g_past[detail::kPastViews].fetch_add(1, std::memory_order_relaxed);
  const bool past = end > size;
  // Rust's u32::next_multiple_of(256) panics above 0xFFFFFF00; the widened
  // form keeps a line instead of aborting on an implausible size.
  const u64 room = (static_cast<u64>(size) + 255) & ~u64{255};
  const bool past_room = static_cast<u64>(end) > room;
  g_past[detail::kPastFixed].fetch_add(past ? 1 : 0, std::memory_order_relaxed);
  g_past[detail::kPastRoom].fetch_add(past_room ? 1 : 0, std::memory_order_relaxed);
  g_past[detail::kPastComputed].fetch_add(computed != 0 ? 1 : 0, std::memory_order_relaxed);
  if (!past && computed == 0) return;
  const usize which = past ? 0 : 1;
  {
    const std::lock_guard guard(g_past_said_lock[which]);
    std::vector<Place>& said_places = g_past_said[which];
    if (said_places.size() >= kPastSaidMost[which] ||
        std::find(said_places.begin(), said_places.end(), place) != said_places.end())
      return;
    said_places.push_back(place);
  }
  log_text(Level::Debug, kModule,
           std::format("table constants: a stage reads them in the heap view at offsets that can pass their size: "
                       "program {} table s{}+{}, {} bytes at {:#x} ({} 256 bytes), read to byte {} at fixed "
                       "offsets{}, {} reads at offsets the code computes",
                       program(), static_cast<u32>(place.slot), place.dword, size, address,
                       address % 256 == 0 ? "on" : "off", end,
                       past_room ? " (past the room on 256 bytes)" : past ? " (past the size)" : "", computed));
}

void line(f64 frames) {
  std::array<u64, detail::kCounts> c{};
  for (usize i = 0; i < c.size(); ++i) c[i] = g_counts[i].exchange(0, std::memory_order_relaxed);
  const auto f = [&](usize i) { return static_cast<f64>(c[i]) / frames; };
  std::vector<detail::SizeCount> sizes = detail::sizes();
  std::sort(sizes.begin(), sizes.end(), [](const detail::SizeCount& a, const detail::SizeCount& b) { return a.n > b.n; });
  std::vector<std::string> by_size;
  for (usize i = 0; i < sizes.size() && i < 16; ++i) {
    const detail::SizeCount& s = sizes[i];
    by_size.push_back(std::format("{} of {} bytes {}", s.n, s.size,
                                  s.transient ? "in the transient pool" : "elsewhere"));
  }
  log_text(Level::Debug, kModule,
           std::format("  constants read in the heap view, their bytes at the list's submission against those when "
                       "it has run, per frame: {:.0f} ranges compared, {:.0f} not read; {:.2f} differ in the "
                       "transient pool, {:.2f} elsewhere ({:.2f} of both off 256 bytes, {:.0f} bytes); {:.2f} lists "
                       "with one; since the last line {} frames with such a list; ranges that differ since the "
                       "start, by size: {}",
                       f(detail::kCompared), f(detail::kNotRead), f(detail::kDifferentTransient),
                       f(detail::kDifferentElsewhere), f(detail::kDifferentOff256), f(detail::kDifferentBytes),
                       f(detail::kLists), c[detail::kFrames],
                       by_size.empty() ? std::string("none") : join(by_size, ", ")));
  std::array<f64, detail::kPastCounts> p{};
  for (usize i = 0; i < p.size(); ++i)
    p[i] = static_cast<f64>(g_past[i].exchange(0, std::memory_order_relaxed)) / frames;
  usize past_said_read = 0;
  usize past_said_computed = 0;
  {
    const std::lock_guard guard(g_past_said_lock[0]);
    past_said_read = g_past_said[0].size();
  }
  {
    const std::lock_guard guard(g_past_said_lock[1]);
    past_said_computed = g_past_said[1].size();
  }
  log_text(Level::Debug, kModule,
           std::format("  constant views in the heap view that binds' stages read, per frame: {:.0f}; read at fixed "
                       "offsets past their size {:.1f}, {:.1f} of them past their room on 256 bytes; read at offsets "
                       "the code computes {:.1f}; places said since the start: {} read past their size, {} read at "
                       "computed offsets only",
                       p[detail::kPastViews], p[detail::kPastFixed], p[detail::kPastRoom], p[detail::kPastComputed],
                       past_said_read, past_said_computed));
}

namespace detail {

std::array<u64, kCounts> counts() noexcept {
  std::array<u64, kCounts> out{};
  for (usize i = 0; i < out.size(); ++i) out[i] = g_counts[i].load(std::memory_order_relaxed);
  return out;
}

std::array<u64, kPastCounts> past() noexcept {
  std::array<u64, kPastCounts> out{};
  for (usize i = 0; i < out.size(); ++i) out[i] = g_past[i].load(std::memory_order_relaxed);
  return out;
}

std::vector<SizeCount> sizes() {
  const std::lock_guard guard(g_sizes_lock);
  return g_sizes;
}

std::array<usize, 2> past_said() {
  std::array<usize, 2> out{};
  for (usize i = 0; i < out.size(); ++i) {
    const std::lock_guard guard(g_past_said_lock[i]);
    out[i] = g_past_said[i].size();
  }
  return out;
}

void reset() noexcept {
  for (auto& c : g_counts) c.store(0, std::memory_order_relaxed);
  for (auto& p : g_past) p.store(0, std::memory_order_relaxed);
  {
    const std::lock_guard guard(g_sizes_lock);
    g_sizes.clear();
  }
  for (usize i = 0; i < g_past_said.size(); ++i) {
    const std::lock_guard guard(g_past_said_lock[i]);
    g_past_said[i].clear();
  }
  g_last_frame.store(u64{0} - 1, std::memory_order_relaxed);
}

}  // namespace detail

}  // namespace larp::gpu::constcheck
