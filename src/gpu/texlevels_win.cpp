#include "larp/gpu/texlevels.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <format>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "larp/core/log.h"

namespace larp::gpu::texlevels {
namespace {

constexpr std::string_view kModule = "larp_gpu::texlevels";

constexpr std::array<std::string_view, kKinds> kKindNames = {
    "all there",
    "first copy not drained",
    "no bytes ever copied",
    "pages of a viewed level not there at its read",
    "fed",
    "fed, pages not there at its last fill",
    "viewed finer than held",
};
constexpr std::array<std::string_view, kClasses> kClassNames = {
    "the same texture",
    "nothing",
    "a texture, the record copied",
    "another texture",
    "the same texture at other levels in place",
    "at another address",
};
constexpr std::array<std::string_view, kBefores> kBeforeNames = {
    "the slot's own record (an event's)",
    "a record copied into it",
};

// Whether a bind of this kind names its texture in the line's table.
constexpr bool lacking(usize kind) noexcept {
  return kind == kNever || kind == kMissing || kind == kObjMissing;
}

// What the binds of one texture found, since the last line.
struct Row {
  std::array<u64, kKinds> binds{};
  // The last bind's viewed levels (first, end), the first level the host
  // texture holds, and the first whose bytes were there (registry;
  // `kNeverRead`, `kNoneThere`).
  std::pair<u32, u32> viewed{};
  u32 held = 0;
  u32 present = 0;
};

std::array<std::atomic<u64>, kKinds> g_bound{};
std::mutex g_rows_mu;
std::unordered_map<Tex, Row, TexHash> g_rows;

// Since the last line: makings at once while exposed, by class, and of them
// bound by a list in flight ([0], [1]); holds begun while exposed, and of them
// bound in flight (the reads the hold kept on the old texture); of "another
// texture", those whose view is the slot's old one but for its address (the
// same description and first level: a fresh range's swap-in or drop as the
// title writes it), and of those the ones whose old texture is still in the
// registry (it could have stood in); of "nothing", by what the slot was made
// from before.
std::array<std::array<std::atomic<u64>, 2>, kClasses> g_at_once{};
std::array<std::atomic<u64>, 2> g_held{};
// Of the holds begun so exposed, those of a slot whose old view is the new one
// but for its address (a fresh range's swap-in), and of them bound in flight.
std::array<std::atomic<u64>, 2> g_held_same_levels{};
std::array<std::array<std::atomic<u64>, 2>, 2> g_moved{};
std::array<std::array<std::atomic<u64>, 2>, kBefores> g_nothing_before{};
// Since the start: makings at once bound in flight, for the first named.
std::atomic<u64> g_named{0};

// By title slot (its record's handle): the last two submissions whose lists
// bound it through a table entry, newest first.
std::mutex g_stamps_mu;
std::map<u64, std::array<u64, 2>> g_stamps;
// By host list (its address): the title slots of texture views its table
// entries bound since its reset.
std::mutex g_binds_mu;
std::map<usize, std::vector<u64>> g_binds;

TexlevelsHooks g_hooks;

void debug_line(std::string_view line) {
  if (g_hooks.debug != nullptr)
    g_hooks.debug(line);
  else
    log_text(Level::Debug, kModule, line);
}

void warn_line(std::string_view line) {
  if (g_hooks.warn != nullptr)
    g_hooks.warn(line);
  else
    log_text(Level::Warn, kModule, line);
}

template <class T>
std::string join(const std::vector<T>& parts, std::string_view sep) {
  std::string out;
  for (usize i = 0; i < parts.size(); ++i) {
    if (i != 0) out += sep;
    out += parts[i];
  }
  return out;
}

}  // namespace

void set_texlevels_hooks(const TexlevelsHooks& hooks) noexcept { g_hooks = hooks; }
const TexlevelsHooks& texlevels_hooks() noexcept { return g_hooks; }

void bound(usize kind, bool clamped, std::function<Tex()> tex, std::pair<u32, u32> viewed, u32 held, u32 present) {
  const usize k = std::min(kind, kKinds - 1);
  g_bound[k].fetch_add(1, std::memory_order_relaxed);
  if (clamped) g_bound[kClamped].fetch_add(1, std::memory_order_relaxed);
  if (!lacking(kind) && !clamped) return;
  const Tex t = tex();
  const std::lock_guard lock(g_rows_mu);
  Row& row = g_rows[t];
  row.binds[k] += 1;
  if (clamped) row.binds[kClamped] += 1;
  row.viewed = viewed;
  row.held = held;
  row.present = present;
}

void exposed(usize showed, bool held, std::optional<bool> moved, u8 before, bool in_flight,
             std::function<std::string()> name) {
  const usize i = in_flight ? 1 : 0;
  if (held) {
    g_held[0].fetch_add(1, std::memory_order_relaxed);
    g_held[1].fetch_add(i, std::memory_order_relaxed);
    if (moved.has_value()) {
      g_held_same_levels[0].fetch_add(1, std::memory_order_relaxed);
      g_held_same_levels[1].fetch_add(i, std::memory_order_relaxed);
    }
    return;
  }
  const usize cls = std::min(showed, kClasses - 1);
  g_at_once[cls][0].fetch_add(1, std::memory_order_relaxed);
  g_at_once[cls][1].fetch_add(i, std::memory_order_relaxed);
  if (moved.has_value()) {
    g_moved[0][0].fetch_add(1, std::memory_order_relaxed);
    g_moved[0][1].fetch_add(i, std::memory_order_relaxed);
    if (*moved) {
      g_moved[1][0].fetch_add(1, std::memory_order_relaxed);
      g_moved[1][1].fetch_add(i, std::memory_order_relaxed);
    }
  }
  if (cls == 1) {
    const usize b = std::min<usize>(before, kBefores - 1);
    g_nothing_before[b][0].fetch_add(1, std::memory_order_relaxed);
    g_nothing_before[b][1].fetch_add(i, std::memory_order_relaxed);
  }
  if (in_flight && g_named.fetch_add(1, std::memory_order_relaxed) < 16) {
    warn_line(std::format(
        "texture events: a slot was made at once to show a texture whose copy had not run, and a list of a "
        "submission not finished then had bound it (a draw read the texture before its bytes) showed=\"{}\" "
        "texture={}",
        kClassNames[cls], name()));
  }
}

void bind(usize list, u64 handle) {
  const std::lock_guard lock(g_binds_mu);
  std::vector<u64>& v = g_binds[list];
  if (v.empty() || v.back() != handle) v.push_back(handle);
}

void reset(usize list) {
  const std::lock_guard lock(g_binds_mu);
  g_binds.erase(list);
}

void submitted(usize list, u64 number) {
  std::vector<u64> handles;
  {
    const std::lock_guard lock(g_binds_mu);
    const auto found = g_binds.find(list);
    if (found == g_binds.end() || found->second.empty()) return;
    handles = found->second;
  }
  const std::lock_guard lock(g_stamps_mu);
  for (const u64 h : handles) {
    std::array<u64, 2>& s = g_stamps[h];
    if (s[0] != number) s = {number, s[0]};
  }
}

bool in_flight(u64 handle, u64 before) {
  const u64 finished = g_hooks.host_finished != nullptr ? g_hooks.host_finished() : 0;
  const std::lock_guard lock(g_stamps_mu);
  const auto found = g_stamps.find(handle);
  if (found == g_stamps.end()) return false;
  for (const u64 n : found->second)
    if (n > finished && n < before) return true;
  return false;
}

void report(f64 frames) {
  // Rust's `{:.1}`/`{:.2}` spelling for a ratio: `NaN`/`inf`, not `nan`/`inf`.
  const auto per_text = [frames](u64 n, int decimals) -> std::string {
    const double value = static_cast<double>(n) / frames;
    if (std::isnan(value)) return "NaN";
    if (std::isinf(value)) return value > 0 ? "inf" : "-inf";
    return std::format("{:.{}f}", value, decimals);
  };
  std::array<u64, kKinds> b{};
  for (usize i = 0; i < kKinds; ++i) b[i] = g_bound[i].exchange(0, std::memory_order_relaxed);
  std::unordered_map<Tex, Row, TexHash> taken;
  {
    const std::lock_guard lock(g_rows_mu);
    taken.swap(g_rows);
  }
  std::vector<std::pair<Tex, Row>> rows(taken.begin(), taken.end());
  const auto total = [](const Row& r) {
    u64 sum = 0;
    for (const u64 n : r.binds) sum += n;
    return sum;
  };
  std::sort(rows.begin(), rows.end(), [&total](const auto& a, const auto& b) {
    const u64 ta = total(a.second);
    const u64 tb = total(b.second);
    if (ta != tb) return tb < ta;
    return a.first.address < b.first.address;
  });
  const auto level = [](u32 l) -> std::string {
    if (l == kNeverRead) return "(no read copied)";
    if (l == kNoneThere) return "none";
    return std::to_string(l);
  };
  std::vector<std::string> top;
  const usize shown_rows = std::min<usize>(rows.size(), 16);
  top.reserve(shown_rows);
  for (usize i = 0; i < shown_rows; ++i) {
    const Tex& t = rows[i].first;
    const Row& r = rows[i].second;
    std::vector<std::string> why;
    for (usize k = 0; k < kKinds; ++k)
      if (r.binds[k] > 0 && (lacking(k) || k == kClamped))
        why.push_back(std::format("{} {}", kKindNames[k], per_text(r.binds[k], 1)));
    top.push_back(std::format(
        "{} {:#x}+{:#x} {}x{}x{} format {} levels {}: viewed {}-{}, held from {}, bytes there from {}: {}",
        t.registry ? "placed" : "object", t.address, t.bytes, t.width, t.height, t.slices, t.format, t.mips,
        r.viewed.first, r.viewed.second == 0 ? u32{0} : r.viewed.second - 1, r.held, level(r.present),
        join(why, ", ")));
  }
  debug_line(std::format(
      "  texture views stages bound lacking levels, per frame (table and list entries a stage names; programs that "
      "pick textures by index are not seen): registry textures with every viewed level's bytes there {}, their "
      "first copy not drained at the bind (it runs before the list) {}; lacking the bytes of a viewed level: no "
      "bytes ever copied (uploads dropped) {}, pages of a viewed level not there at the last read (zeros) "
      "{}; viewed from a level finer than the host texture holds (clamped, drawn coarser) {}; texture "
      "objects fed by the title's events {}, fed with pages not there at the last fill {}; by texture, most "
      "bound first ({} textures) [{}]",
      per_text(b[kFull], 1), per_text(b[kNotDrained], 1), per_text(b[kNever], 2), per_text(b[kMissing], 2),
      per_text(b[kClamped], 2), per_text(b[kObjFed], 1), per_text(b[kObjMissing], 2), rows.size(),
      join(top, "; ")));

  const auto two = [&per_text](std::array<std::atomic<u64>, 2>& a) {
    const u64 n = a[0].exchange(0, std::memory_order_relaxed);
    const u64 f = a[1].exchange(0, std::memory_order_relaxed);
    return std::format("{} ({})", per_text(n, 2), per_text(f, 2));
  };
  std::vector<std::string> at_once;
  for (usize c = 0; c < kClasses; ++c)
    at_once.push_back(std::format("{} {}", kClassNames[c], two(g_at_once[c])));
  std::vector<std::string> before;
  for (usize c = 0; c < kBefores; ++c)
    before.push_back(std::format("{} {}", kBeforeNames[c], two(g_nothing_before[c])));
  debug_line(std::format(
      "  texture events per frame, slots made at once to show a registry texture while a list that may run before "
      "its copy was unfinished (what holds do not cover), and in brackets of them those a list of a submission not "
      "finished at the write had bound through a table entry (a draw read the texture before its copy; programs "
      "that pick by index are not seen), by what the slot showed: [{}]; of \"another texture\", the slot's old view "
      "but for its address (same description and first level: a fresh range's swap-in, held now, so 0) {}, of them "
      "with the old texture still in the registry {}; of \"nothing\", by whose the record is: [{}]; holds begun "
      "while so exposed {} (in brackets: reads the hold kept on the old texture), of them of the slot's old view "
      "but for its address {}",
      join(at_once, ", "), two(g_moved[0]), two(g_moved[1]), join(before, ", "), two(g_held),
      two(g_held_same_levels)));
}

namespace detail {

void reset() {
  for (auto& n : g_bound) n.store(0, std::memory_order_relaxed);
  {
    const std::lock_guard lock(g_rows_mu);
    g_rows.clear();
  }
  for (auto& cls : g_at_once)
    for (auto& n : cls) n.store(0, std::memory_order_relaxed);
  for (auto& n : g_held) n.store(0, std::memory_order_relaxed);
  for (auto& n : g_held_same_levels) n.store(0, std::memory_order_relaxed);
  for (auto& m : g_moved)
    for (auto& n : m) n.store(0, std::memory_order_relaxed);
  for (auto& b : g_nothing_before)
    for (auto& n : b) n.store(0, std::memory_order_relaxed);
  g_named.store(0, std::memory_order_relaxed);
  {
    const std::lock_guard lock(g_stamps_mu);
    g_stamps.clear();
  }
  {
    const std::lock_guard lock(g_binds_mu);
    g_binds.clear();
  }
}

}  // namespace detail

}  // namespace larp::gpu::texlevels
