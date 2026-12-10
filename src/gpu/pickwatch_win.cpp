#include "larp/gpu/pickwatch.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <format>
#include <functional>
#include <mutex>
#include <unordered_map>

#include "env_win.h"
#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/queue.h"

namespace larp::gpu::pickwatch {
namespace {

constexpr std::string_view kModule = "larp_gpu::pickwatch";

// A decimal number of at most `max`, as Rust's `parse` of that width reads
// it: digits, with an optional leading '+', and nothing else.
std::optional<u32> number(std::string_view text, u32 max) noexcept {
  if (text.starts_with('+')) text.remove_prefix(1);
  if (text.empty()) return std::nullopt;
  u64 v = 0;
  for (const char c : text) {
    if (c < '0' || c > '9') return std::nullopt;
    v = v * 10 + static_cast<u64>(c - '0');
    if (v > max) return std::nullopt;
  }
  return static_cast<u32>(v);
}

std::string offsets_text(const std::vector<u32>& offsets) {
  std::string text = "[";
  for (usize i = 0; i < offsets.size(); ++i) {
    if (i != 0) text += ", ";
    text += std::to_string(offsets[i]);
  }
  text += "]";
  return text;
}

// Rust's `{:?}` of one float: the shortest form, `NaN` for a NaN. The
// exponent is spelled as Rust spells it (`1e7`, `1e-7`): lowercase `e`, no
// `+`, no leading zeros (one zero kept). Whether a value is written fixed
// or scientific is still `std::format`'s choice, not Rust Debug's (see
// pickwatch.h).
std::string float_text(f32 v) {
  if (std::isnan(v)) return "NaN";
  std::string text = std::format("{}", v);
  if (std::isfinite(v) && text.find_first_of(".eE") == std::string::npos) text += ".0";
  const usize e = text.find_first_of("eE");
  if (e == std::string::npos) return text;
  usize digits = e + 1;
  bool negative = false;
  if (digits < text.size() && (text[digits] == '+' || text[digits] == '-')) {
    negative = text[digits] == '-';
    ++digits;
  }
  if (digits >= text.size()) return text;
  for (const char c : text.substr(digits)) {
    if (c < '0' || c > '9') return text;
  }
  while (digits + 1 < text.size() && text[digits] == '0') ++digits;
  return text.substr(0, e) + "e" + (negative ? "-" : "") + text.substr(digits);
}

std::string values_text(std::array<f32, 4> values) {
  return std::format("[{}, {}, {}, {}]", float_text(values[0]), float_text(values[1]), float_text(values[2]),
                     float_text(values[3]));
}

// The switch, if `text` reads as one, said as `wanted` says it.
std::optional<Watch> read(std::optional<std::string_view> text) {
  if (!text) return std::nullopt;
  std::optional<Watch> watch = parse(switches::detail::trimmed(*text));
  if (watch) {
    log_text(Level::Debug, kModule,
             std::format("picks watch (LARP_WATCH_PICKS): the slots this program's draws pick by index, and what each "
                         "holds at the draw's recording, are logged when they change program={} user={} offsets={}",
                         watch->hash, watch->user, offsets_text(watch->offsets)));
  } else {
    log_text(Level::Warn, kModule,
             std::format("LARP_WATCH_PICKS: is "
                         "<hash>:u<n>:s<slot>+<dword>:<offset>[,<offset>...][:s<slot>+<dword>@<byte>] (numbers "
                         "decimal): not watched text=\"{}\"",
                         *text));
  }
  return watch;
}

// The switch, read once (`OnceLock`).
std::mutex g_watch_mutex;
bool g_watch_read = false;
std::optional<Watch> g_watch;

// What a pick was at its last sight: the slot's index and `pick_key` of it.
struct Seen {
  u32 slot = 0;
  Key key;
  friend constexpr bool operator==(const Seen&, const Seen&) = default;
};
struct PickHash {
  usize operator()(const std::pair<u64, u32>& p) const noexcept {
    return std::hash<u64>{}(p.first) ^ (std::hash<u32>{}(p.second) * usize{0x9e37'79b9});
  }
};

// Per table of indices (its title address) and offset in it.
std::mutex g_picks_mutex;
std::unordered_map<std::pair<u64, u32>, Seen, PickHash> g_picks;
// Per table of indices: the floats last said.
std::mutex g_floats_mutex;
std::unordered_map<u64, std::array<u32, 4>> g_floats;
// Lines said.
std::atomic<u64> g_said{0};

std::mutex g_hooks_mutex;
Hooks g_hooks;

}  // namespace

std::optional<Named> named(std::string_view text) noexcept {
  if (!text.starts_with('s')) return std::nullopt;
  text.remove_prefix(1);
  const usize plus = text.find('+');
  if (plus == std::string_view::npos) return std::nullopt;
  const std::optional<u32> slot = number(text.substr(0, plus), 0xFF);
  const std::optional<u32> dword = number(text.substr(plus + 1), 0xFFFF'FFFF);
  if (!slot || !dword) return std::nullopt;
  return Named{static_cast<u8>(*slot), *dword};
}

std::optional<Watch> parse(std::string_view text) {
  std::vector<std::string_view> parts;
  usize start = 0;
  for (;;) {
    const usize colon = text.find(':', start);
    if (colon == std::string_view::npos) {
      parts.push_back(text.substr(start));
      break;
    }
    parts.push_back(text.substr(start, colon - start));
    start = colon + 1;
  }
  if (parts.size() < 4 || parts.size() > 5) return std::nullopt;
  if (parts[0].empty()) return std::nullopt;
  Watch watch;
  watch.hash.assign(parts[0]);
  for (char& c : watch.hash) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  if (!parts[1].starts_with('u')) return std::nullopt;
  const std::optional<u32> user = number(parts[1].substr(1), 0xFFFF'FFFF);
  if (!user) return std::nullopt;
  watch.user = *user;
  const std::optional<Named> heap_view = named(parts[2]);
  if (!heap_view) return std::nullopt;
  watch.heap_view = *heap_view;
  start = 0;
  for (;;) {
    const usize comma = parts[3].find(',', start);
    const std::string_view offset =
        comma == std::string_view::npos ? parts[3].substr(start) : parts[3].substr(start, comma - start);
    const std::optional<u32> at = number(offset, 0xFFFF'FFFF);
    if (!at) return std::nullopt;
    watch.offsets.push_back(*at);
    if (comma == std::string_view::npos) break;
    start = comma + 1;
  }
  if (parts.size() == 5) {
    const std::string_view constants = parts[4];
    const usize at = constants.find('@');
    if (at == std::string_view::npos) return std::nullopt;
    const std::optional<Named> view = named(constants.substr(0, at));
    const std::optional<u32> byte = number(constants.substr(at + 1), 0xFFFF'FFFF);
    if (!view || !byte) return std::nullopt;
    watch.constants = std::pair<Named, u32>{*view, *byte};
  }
  if (watch.offsets.empty()) return std::nullopt;
  return watch;
}

void set_hooks(const Hooks& hooks) noexcept {
  const std::lock_guard lock(g_hooks_mutex);
  g_hooks = hooks;
}

Hooks hooks() noexcept {
  const std::lock_guard lock(g_hooks_mutex);
  return g_hooks;
}

const Watch* wanted() {
  std::lock_guard lock(g_watch_mutex);
  if (!g_watch_read) {
    const std::optional<std::string> text = env::var(L"LARP_WATCH_PICKS");
    g_watch = read(text ? std::optional<std::string_view>(*text) : std::nullopt);
    g_watch_read = true;
  }
  return g_watch ? &*g_watch : nullptr;
}

bool pick_changed(u64 table, u32 offset, u32 slot, const Key& key) {
  std::lock_guard lock(g_picks_mutex);
  const std::pair<u64, u32> at{table, offset};
  const auto it = g_picks.find(at);
  if (it == g_picks.end()) {
    g_picks.emplace(at, Seen{slot, key});
    return true;
  }
  const bool changed = !(it->second == Seen{slot, key});
  it->second = Seen{slot, key};
  return changed;
}

void say_pick(std::string_view program, u64 table, u32 offset, u32 slot, std::string_view holds) {
  if (!detail::may_say()) return;
  if (log_cap() < Level::Debug) return;
  log_text(Level::Debug, kModule,
           detail::pick_text(frame::current(), queue::presented(), program, table, offset, slot, holds));
}

void floats(std::string_view program, u64 table, std::array<f32, 4> values) {
  const detail::FloatsChange change = detail::floats_change(table, values);
  if (!change.changed) return;
  if (!detail::may_say()) return;
  if (log_cap() < Level::Debug) return;
  log_text(Level::Debug, kModule,
           detail::floats_text(frame::current(), queue::presented(), program, table, values, change.below));
}

namespace detail {

bool may_say() noexcept {
  const u64 n = g_said.fetch_add(1, std::memory_order_relaxed);
  if (n == kMost) {
    if (log_cap() >= Level::Debug)
      log_text(Level::Debug, kModule, std::format("picks watch: {} lines said, no more", kMost));
  }
  return n < kMost;
}

const Watch* wanted_from(std::optional<std::string_view> text) {
  std::lock_guard lock(g_watch_mutex);
  if (!g_watch_read) {
    g_watch = read(text);
    g_watch_read = true;
  }
  return g_watch ? &*g_watch : nullptr;
}

std::string pick_text(u64 frame, u64 presented, std::string_view program, u64 table, u32 offset, u32 slot,
                      std::string_view holds) {
  return std::format("picks watch: {} frame={} presented={} program=\"{}\" table={:#x} offset={} slot={}", holds, frame,
                     presented, program, table, offset, slot);
}

std::string floats_text(u64 frame, u64 presented, std::string_view program, u64 table, std::array<f32, 4> values,
                        bool below) {
  // The Rust's suffix is part of the message, so it follows the values; the
  // program field is a string, which tracing prints Debug-quoted.
  return std::format("picks watch: the draw's four floats are {}{} frame={} presented={} program=\"{}\" table={:#x}",
                     values_text(values), below ? " (one below 1)" : " (all 1 or more again)", frame, presented,
                     program, table);
}

FloatsChange floats_change(u64 table, std::array<f32, 4> values) {
  const std::array<u32, 4> bits = std::bit_cast<std::array<u32, 4>>(values);
  const bool below = std::any_of(values.begin(), values.end(), [](f32 v) { return !(v >= 1.0f); });
  std::lock_guard lock(g_floats_mutex);
  const auto it = g_floats.find(table);
  const bool changed = below ? (it == g_floats.end() || it->second != bits) : (it != g_floats.end());
  if (!changed) return FloatsChange{false, below};
  if (below) {
    g_floats[table] = bits;
  } else {
    g_floats.erase(table);
  }
  return FloatsChange{true, below};
}

void reset() noexcept {
  {
    std::lock_guard lock(g_watch_mutex);
    g_watch.reset();
    g_watch_read = false;
  }
  {
    std::lock_guard lock(g_picks_mutex);
    g_picks.clear();
  }
  {
    std::lock_guard lock(g_floats_mutex);
    g_floats.clear();
  }
  g_said.store(0, std::memory_order_relaxed);
}

}  // namespace detail

}  // namespace larp::gpu::pickwatch
