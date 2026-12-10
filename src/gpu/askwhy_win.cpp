#include "larp/gpu/askwhy.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <map>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "env_win.h"
#include "larp/core/log.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/regions.h"

namespace larp::gpu::askwhy {
namespace {

constexpr std::string_view kModule = "larp_gpu::askwhy";

// ----- Intervals -----

std::vector<std::pair<usize, usize>> join(std::vector<std::pair<usize, usize>> v) {
  v.erase(std::remove_if(v.begin(), v.end(), [](const auto& r) { return !(r.first < r.second); }), v.end());
  std::sort(v.begin(), v.end());
  std::vector<std::pair<usize, usize>> out;
  out.reserve(v.size());
  for (const auto& [a, b] : v) {
    if (!out.empty() && a <= out.back().second) {
      out.back().second = std::max(out.back().second, b);
    } else {
      out.emplace_back(a, b);
    }
  }
  return out;
}

// `a` without `b` (both sorted and joined).
std::vector<std::pair<usize, usize>> subtract(const std::vector<std::pair<usize, usize>>& a,
                                              const std::vector<std::pair<usize, usize>>& b) {
  std::vector<std::pair<usize, usize>> out;
  for (const auto& [x, y] : a) {
    usize at = x;
    usize i = 0;
    while (i < b.size() && b[i].second <= x) ++i;
    for (; i < b.size() && b[i].first < y; ++i) {
      const auto& [p, q] = b[i];
      if (p > at) out.emplace_back(at, p);
      at = std::max(at, q);
    }
    if (at < y) out.emplace_back(at, y);
  }
  return out;
}

// Bytes of `[a, b)` inside `v` (sorted and joined).
u64 over(const std::vector<std::pair<usize, usize>>& v, usize a, usize b) {
  const auto first = std::partition_point(v.begin(), v.end(), [a](const auto& r) { return r.second <= a; });
  u64 bytes = 0;
  for (auto it = first; it != v.end() && it->first < b; ++it) {
    bytes += static_cast<u64>(std::min(it->second, b) - std::max(it->first, a));
  }
  return bytes;
}

// ----- The write-combined heap's buffers -----

// The buffers of `map` sharing a byte with `[from, to)`, by memory
// (wcheap.rs's `meeting`).
std::vector<std::pair<usize, const WcBuf*>> wc_meeting(const std::vector<WcBuf>& map, usize from, usize to) {
  std::vector<std::pair<usize, const WcBuf*>> out;
  auto it = std::lower_bound(map.begin(), map.end(), from, [](const WcBuf& b, usize v) { return b.start < v; });
  if (it != map.begin()) {
    const WcBuf& before = *(it - 1);
    if (before.start + before.len > from) out.emplace_back(before.start, &before);
  }
  for (; it != map.end() && it->start < to; ++it) out.emplace_back(it->start, &*it);
  return out;
}

// ----- Classes -----

constexpr usize kEvents = 17;
constexpr usize kNeverUav = 0;
constexpr usize kNever = 1;
constexpr usize kInit = 2;
constexpr usize kInitOurs = 3;
constexpr usize kOpen = 4;
constexpr usize kFinal = 5;
constexpr usize kLockedOurs = 6;
constexpr usize kLockedOther = 7;
constexpr usize kNoBuffer = 8;
constexpr usize kElsewhere = 9;
constexpr usize kCohObject = 10;
constexpr usize kCohLeft = 11;
constexpr usize kCohGpu = 12;
constexpr usize kCohReadback = 13;
constexpr usize kCohOther = 14;
constexpr usize kCohNone = 15;
constexpr usize kCohRbObject = 16;

constexpr std::array<std::string_view, kEvents> kEventWords = {
    "no CPU write since creation, GPU-write bind",
    "no CPU write since creation",
    "initial data only",
    "initial data only, ended by a write of ours",
    "inside an open lock",
    "final",
    "write-locked, ended by a write of ours",
    "write-locked, other",
    "in no heap buffer the creation hook saw",
    "elsewhere",
    "coherent heap, in a buffer object of the class",
    "coherent heap, in a buffer object that left the class",
    "coherent heap, in a creation left out for a GPU-write bind",
    "coherent heap, in a creation left out for the readback mark",
    "coherent heap, in another creation",
    "coherent heap, in no creation seen",
    "coherent heap, in a readback object",
};

// Why a unit asked nothing.
constexpr usize kNoneCount = 8;
constexpr std::array<std::string_view, kNoneCount> kNoneWords = {
    "owned by the GPU",
    "by size (copied whole)",
    "nothing of the copy",
    "not watched (copied whole)",
    "wholly final",
    "wholly under shader writes",
    "final and under shader writes",
    "other",
};

// The one reason of a unit that asked.
constexpr usize kReasons = 6;
constexpr std::array<std::string_view, kReasons> kReasonWords = {
    "only beyond its declared bytes",
    "only buffers with no CPU write seen since creation",
    "only bytes ended by a write of ours",
    "only bytes in no known buffer or chunk",
    "only inside an open lock",
    "mixed",
};

// What a mixed one holds.
constexpr usize kMixCount = 6;
constexpr std::array<std::string_view, kMixCount> kMixWords = {
    "beyond declared", "no CPU write", "ended by ours", "no buffer or chunk", "open lock", "other"};

// What became of a creation, in words.
std::string verdict_words(const Verdict& verdict, bool borrowed) {
  std::string what;
  switch (verdict.kind) {
    case Verdict::Kind::Registered:
      what = verdict.heap == bufobj::Heap::WcHeap ? "registered (write-combined heap)" : "registered (coherent heap)";
      break;
    case Verdict::Kind::Out: {
      constexpr std::array<std::string_view, 6> out_words = {
          "a GPU-write bind",
          "the readback mark",
          "memory partly outside the two heaps",
          "over memory another registered buffer holds",
          "an API resource made for it",
          "a readback object (the GPU's, copied back behind its writers)",
      };
      what = out_words[static_cast<usize>(verdict.out)];
      break;
    }
    case Verdict::Kind::Texture:
      what = "no class (a texture)";
      break;
    case Verdict::Kind::Undecided:
      what = "no class (not decided)";
      break;
  }
  return borrowed ? "borrowed memory, " + what : what;
}

// A chain as the reports print it (writers.rs's `chain_text`).
std::string chain_text(const std::array<u64, kChainDepth>& chain) {
  std::string text;
  for (const u64 f : chain) {
    if (f == 0) break;
    if (!text.empty()) text += " < ";
    text += std::format("{:#x}", f);
  }
  return text;
}

// A chain as bufobj::rings::chain_words prints it (askwhy.rs's `kind_words`
// calls this, not the bare `chain_text`).
std::string chain_words(const std::array<u64, kChainDepth>& chain) {
  if (chain[0] == 0) return "(no frame outside the layer)";
  const Hooks h = hooks();
  if (h.in_title != nullptr && h.in_title(chain[0]) == std::optional<bool>(false)) {
    return "(nearest frame not the title's) " + chain_text(chain);
  }
  return chain_text(chain);
}

// Why a buffer object left the class (bufobj.rs's LEAVE_WORDS).
std::optional<std::string_view> leave_words(bufobj::Leave why) noexcept {
  switch (why) {
    case bufobj::Leave::ReadLock:
      return "a read lock";
    case bufobj::Leave::ShaderWrites:
      return "shader writes declared";
    case bufobj::Leave::CopyDest:
      return "a copy's destination";
    case bufobj::Leave::LayerWrite:
      return "a write of the layer's";
  }
  return std::nullopt;
}

// The class in the coherent heap of bytes the creation `d` holds.
usize coherent_class(const std::optional<SeenDesc>& d) {
  if (!d) return kCohNone;
  if (d->verdict.kind == Verdict::Kind::Registered) {
    const bufobj::ObjectRef object = bufobj::at(d->start);
    if (!object || object->len != d->len) return kCohOther;
    return object->in_class() ? kCohObject : kCohLeft;
  }
  if (d->verdict.kind == Verdict::Kind::Out) {
    switch (d->verdict.out) {
      case bufobj::Out::GpuWrite:
        return kCohGpu;
      case bufobj::Out::Readback:
        return kCohReadback;
      case bufobj::Out::ReadbackObject:
        return kCohRbObject;
      default:
        return kCohOther;
    }
  }
  return kCohOther;
}

// Bytes of `[from, to)` by the innermost creation holding each (none: in
// none), in address order. Only the 64 creations meeting it that start
// highest are looked at: bytes of any others count as in none
// (bufobj/seen.rs's `pieces`).
std::vector<std::pair<usize, std::pair<usize, std::optional<SeenDesc>>>> seen_pieces(usize from, usize to) {
  SeenMeeting meet;
  if (const Hooks& h = hooks(); h.seen_meeting != nullptr) meet = h.seen_meeting(from, to, 64);
  if (meet.descs.empty()) return {{from, {to, std::nullopt}}};
  std::vector<usize> cuts{from, to};
  for (const SeenDesc& d : meet.descs) {
    cuts.push_back(std::clamp(d.start, from, to));
    cuts.push_back(std::clamp(d.start + d.len, from, to));
  }
  std::sort(cuts.begin(), cuts.end());
  cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
  std::vector<std::pair<usize, std::pair<usize, std::optional<SeenDesc>>>> out;
  for (usize i = 0; i + 1 < cuts.size(); ++i) {
    const usize a = cuts[i];
    const usize b = cuts[i + 1];
    std::optional<SeenDesc> d;
    for (const SeenDesc& candidate : meet.descs) {
      if (candidate.start <= a && b <= candidate.start + candidate.len &&
          (!d || candidate.len < d->len)) {
        d = candidate;
      }
    }
    if (!out.empty() && out.back().second.first == a && out.back().second.second == d) {
      out.back().second.first = b;
    } else {
      out.emplace_back(a, std::pair<usize, std::optional<SeenDesc>>{b, d});
    }
  }
  return out;
}

// Bytes of `[a, b)` by `kEvents`.
void events(usize a, usize b, std::array<u64, kEvents>& out) {
  std::vector<std::pair<usize, usize>> wc;
  if (const Hooks& h = hooks(); h.wc_heap_parts != nullptr) wc = h.wc_heap_parts(a, b);
  usize in_wc = 0;
  for (const auto& r : wc) in_wc += r.second - r.first;
  const usize rest_us = b - a - in_wc;
  if (rest_us > 0) {
    const u64 rest = static_cast<u64>(rest_us);
    const auto others = subtract({{a, b}}, wc);
    std::vector<std::pair<usize, usize>> coherent;
    for (const auto& [p, q] : others) {
      if (regions::in_coherent(p, q - p)) coherent.emplace_back(p, q);
    }
    if (!coherent.empty()) {
      u64 in_coherent = 0;
      for (const auto& [p, q] : coherent) {
        for (const auto& piece : seen_pieces(p, q)) {
          const usize x = piece.first;
          const usize y = piece.second.first;
          const auto& d = piece.second.second;
          out[coherent_class(d)] += static_cast<u64>(y - x);
          in_coherent += static_cast<u64>(y - x);
        }
      }
      out[kElsewhere] += rest - std::min(in_coherent, rest);
    } else {
      out[kElsewhere] += rest;
    }
  }
  if (wc.empty()) return;
  // The pieces of the heap's parts, each with its buffer's class: 0 none
  // seen, 1 never written (GPU-write bind), 2 never written, 3 initial data
  // only, 4 write-locked.
  std::vector<std::pair<usize, usize>> pieces;
  std::vector<u8> kinds;
  const std::vector<WcBuf> map = hooks().wcheap_buffers != nullptr ? hooks().wcheap_buffers() : std::vector<WcBuf>();
  for (const auto& [x, y] : wc) {
    usize at = x;
    for (const auto& [m, buf] : wc_meeting(map, x, y)) {
      const usize p = std::max(m, x);
      const usize q = std::min(m + buf->len, y);
      if (p > at) {
        pieces.emplace_back(at, p);
        kinds.push_back(0);
      }
      pieces.emplace_back(p, q);
      if (buf->write_locks == 0 && !buf->initial_data && (buf->bind & 0x80) != 0) {
        kinds.push_back(1);
      } else if (buf->write_locks == 0 && !buf->initial_data) {
        kinds.push_back(2);
      } else if (buf->write_locks == 0 && buf->initial_data) {
        kinds.push_back(3);
      } else {
        kinds.push_back(4);
      }
      at = q;
    }
    if (at < y) {
      pieces.emplace_back(at, y);
      kinds.push_back(0);
    }
  }
  std::vector<std::array<usize, 3>> states;
  if (const Hooks& h = hooks(); h.wcheap_states != nullptr) {
    states = h.wcheap_states(pieces);
  } else {
    // No heap registry: the pieces are still classified with zero states,
    // as the all-hooks-null case documents.
    states.assign(pieces.size(), std::array<usize, 3>{0, 0, 0});
  }
  // The Rust zips pieces with states, so a short answer drops the pieces it
  // does not describe instead of zero-filling them.
  const usize counted = std::min(pieces.size(), states.size());
  for (usize i = 0; i < counted; ++i) {
    const auto& [p, q] = pieces[i];
    const usize n = q - p;
    const auto& [fin, open, ours] = states[i];
    switch (kinds[i]) {
      case 0:
        out[kNoBuffer] += static_cast<u64>(n);
        break;
      case 1:
        out[kNeverUav] += static_cast<u64>(n);
        break;
      case 2:
        out[kNever] += static_cast<u64>(n);
        break;
      case 3: {
        const usize mine = std::min(ours, n);
        out[kInitOurs] += static_cast<u64>(mine);
        out[kInit] += static_cast<u64>(n - mine);
        break;
      }
      default: {
        const usize inside_open = std::min(open, n);
        const usize inside_final = std::min(fin, n - inside_open);
        const usize mine = std::min(ours, n - inside_open - inside_final);
        out[kOpen] += static_cast<u64>(inside_open);
        out[kFinal] += static_cast<u64>(inside_final);
        out[kLockedOurs] += static_cast<u64>(mine);
        out[kLockedOther] += static_cast<u64>(n - inside_open - inside_final - mine);
        break;
      }
    }
  }
}

// ----- Counts -----

// Per (reservation, who).
struct Row {
  u64 units = 0;
  u64 asking = 0;
  u64 askings = 0;
  u64 ask_us = 0;
  u64 refreshed = 0;
  u64 declared = 0;
  u64 unknown_units = 0;
  // Asked bytes: inside the declared, size unknown, beyond the declared
  // inside a member, between the members.
  std::array<u64, 4> asked{};
  u64 repeats = 0;
  u64 repeats_asked = 0;
  u64 repeats_nothing = 0;
  u64 merged = 0;
  u64 merged_mixed = 0;
};

// Per reservation.
struct Res {
  u64 units = 0;
  // Distinct copies per frame, summed over frames.
  u64 copies = 0;
  std::array<u64, kNoneCount> nones{};
  std::array<u64, kEvents> events{};
  std::array<u64, kReasons> reasons{};
  std::array<u64, kMixCount> mix{};
};

struct RowHash {
  usize operator()(const std::pair<usize, Who>& p) const noexcept {
    const u64 h = std::hash<u64>{}(static_cast<u64>(p.first));
    return static_cast<usize>(h ^ (std::hash<u8>{}(static_cast<u8>(p.second)) * usize{0x9e37'79b9}));
  }
};

struct RangeHash {
  usize operator()(const std::pair<u64, std::pair<usize, usize>>& p) const noexcept {
    u64 h = std::hash<u64>{}(p.first);
    h ^= std::hash<u64>{}(static_cast<u64>(p.second.first)) + 0x9e37'79b9'7f4a'7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<u64>{}(static_cast<u64>(p.second.second)) + 0x9e37'79b9'7f4a'7c15ULL + (h << 6) + (h >> 2);
    return static_cast<usize>(h);
  }
};

struct SeenHash {
  usize operator()(const std::pair<usize, u64>& p) const noexcept {
    return static_cast<usize>(std::hash<u64>{}(static_cast<u64>(p.first)) ^ (std::hash<u64>{}(p.second) * usize{0x9e37'79b9}));
  }
};

// Per host copy.
struct CopyRow {
  u64 start = 0;
  u64 len = 0;
  bool window = false;
  usize base = 0;
  u64 units = 0;
  u64 askings = 0;
  // Distinct ranges per frame, summed over frames.
  u64 ranges = 0;
  u64 asked = 0;
  u64 said = 0;
  std::array<u64, kWhos> who{};
  // Bytes asked about by `kEvents`.
  std::array<u64, kEvents> events{};
  // The creation at its start when first seen in the report's span, and the
  // creations meeting it.
  std::optional<std::optional<SeenDesc>> at_start;
  usize creations = 0;
};

struct Stats {
  std::unordered_map<std::pair<usize, Who>, Row, RowHash> rows;
  std::unordered_map<usize, Res> res;
  std::unordered_map<u64, CopyRow> copies;
  // The frame the sets are of, and (copy, from, to) and (reservation, copy)
  // seen in it.
  u64 frame = 0;
  std::unordered_set<std::pair<u64, std::pair<usize, usize>>, RangeHash> ranges;
  std::unordered_set<std::pair<usize, u64>, SeenHash> seen;
  // Since the start: units, units that asked, askings, asking us, bytes
  // asked, repeats that asked for nothing.
  std::array<u64, 6> ever{};
};

std::mutex g_stats_mutex;
std::optional<Stats> g_stats;

Stats& stats() {
  if (!g_stats) g_stats.emplace();
  return *g_stats;
}

// What one unit did, noted while it runs on this thread.
struct Record {
  bool open = false;
  // The ranges passed to `asked`.
  std::vector<std::pair<usize, usize>> asked;
  u64 ask_us = 0;
  // Bytes copied as never copied or said written.
  u64 said = 0;
  // Bytes copied whole with nothing asked (not watched).
  u64 whole = 0;
  // Bytes left alone under shader writes.
  u64 busy = 0;
  // Bytes in final ranges (held or copied once).
  u64 finals = 0;
};

thread_local Record g_record;

template <class F>
void note(F&& f) {
  if (g_record.open) f(g_record);
}

// ----- Formatting -----

f64 mb(u64 bytes, f64 frames) { return static_cast<f64>(bytes) / 1e6 / frames; }

void emit(std::string_view line) {
  if (const Hooks& h = hooks(); h.debug != nullptr) {
    h.debug(line);
  } else {
    log_text(Level::Debug, kModule, line);
  }
}

std::string object_words(const SeenDesc& d) {
  const bufobj::ObjectRef object = bufobj::at(d.start);
  if (!object || object->len != d.len) return {};
  const std::optional<bufobj::Leave> left = object->left();
  if (!left) return "; a buffer object in the class";
  return std::format("; a buffer object that left the class by {}", leave_words(*left).value_or("?"));
}

// ----- The switch -----

std::mutex g_on_mutex;
std::atomic<u8> g_on_state{0};  // 0: not read, 1: on, 2: off

bool compute_on(std::optional<std::string_view> value) {
  const bool on = value && *value == "1";
  if (on) {
    emit("why refreshes ask (LARP_ASK_WHY=1): every refresh of a host copy is classified by who asked for it, its "
         "declared bytes and the title's events over the bytes it asks about (diagnostics)");
  }
  return on;
}

}  // namespace

// ----- The classes' words -----

std::string SeenDesc::words() const {
  return std::format("{} B at {:#x}, {}", len, start, kind_words(kind()));
}

std::string SeenDesc::kind_words(const Kind& kind) {
  std::string flags;
  if (kind.has_flags) {
    flags = std::format("bind {:#x}, mem_flags {:#x} (CPU's kind {}, GPU's kind {}{}){}", kind.bind, kind.mem_flags,
                        kind.mem_flags & 3, (kind.mem_flags >> 3) & 3,
                        ((kind.mem_flags >> 3) & 2) != 0 ? ", the readback mark" : "",
                        kind.ring ? ", a ring member" : "");
  } else {
    flags = "flags not read";
  }
  return std::format("{}, {}, created by {}", flags, verdict_words(kind.verdict, kind.borrowed),
                     chain_words(kind.chain));
}

// ----- Hooks -----

namespace {

std::mutex g_hooks_mutex;
Hooks g_hooks;

}  // namespace

void set_hooks(const Hooks& hooks) noexcept {
  const std::lock_guard lock(g_hooks_mutex);
  g_hooks = hooks;
}

Hooks hooks() noexcept {
  const std::lock_guard lock(g_hooks_mutex);
  return g_hooks;
}

// ----- The switch -----

bool on() {
  const u8 state = g_on_state.load(std::memory_order_acquire);
  if (state != 0) return state == 1;
  const std::lock_guard lock(g_on_mutex);
  if (g_on_state.load(std::memory_order_relaxed) != 0) return g_on_state.load(std::memory_order_relaxed) == 1;
  const std::optional<std::string> value = env::var(L"LARP_ASK_WHY");
  const bool enabled = compute_on(value ? std::optional<std::string_view>(*value) : std::nullopt);
  g_on_state.store(enabled ? 1 : 2, std::memory_order_release);
  return enabled;
}

// ----- The unit in progress -----

void begin() {
  g_record.asked.clear();
  g_record.ask_us = 0;
  g_record.said = 0;
  g_record.whole = 0;
  g_record.busy = 0;
  g_record.finals = 0;
  g_record.open = true;
}

void asked(usize first, usize last, u64 us) {
  if (!on()) return;
  note([&](Record& r) {
    r.asked.emplace_back(first, last);
    r.ask_us += us;
  });
}

void said(usize bytes) {
  if (!on()) return;
  note([&](Record& r) { r.said += static_cast<u64>(bytes); });
}

void whole(usize bytes) {
  if (!on()) return;
  note([&](Record& r) { r.whole += static_cast<u64>(bytes); });
}

void busy(usize bytes) {
  if (!on()) return;
  note([&](Record& r) { r.busy += static_cast<u64>(bytes); });
}

void finals(usize bytes) {
  if (!on()) return;
  note([&](Record& r) { r.finals += static_cast<u64>(bytes); });
}

// ----- The unit ended -----

void end(const shadow::Shadow& shadow, usize from, usize to, const std::vector<Member>& members, Unit unit) {
  Record record;
  if (unit == Unit::Update) {
    g_record.open = false;
    record = std::move(g_record);
    g_record = Record{};
  }
  const auto [start, len] = shadow.span();
  from = std::max(from, static_cast<usize>(start));
  to = std::min(to, static_cast<usize>(start + len));
  if (members.empty()) return;
  const Who who = members.front().ask.who;
  const usize base = hooks().base_of != nullptr ? hooks().base_of(from) : 0;
  // The members' declared bytes, the bytes of those without a size, and all
  // their bytes.
  std::vector<std::pair<usize, usize>> known;
  std::vector<std::pair<usize, usize>> unknown;
  std::vector<std::pair<usize, usize>> all;
  for (const Member& m : members) {
    // The Rust adds (`m.0 + m.1`); unsigned wrap is its release behaviour.
    const usize end_at = m.address + m.len;
    all.emplace_back(m.address, end_at);
    if (m.ask.declared != kUnknownDeclared) {
      const usize declared = static_cast<usize>(std::min(m.ask.declared, static_cast<u64>(~usize{0})));
      const usize declared_end = m.address > ~usize{0} - declared ? ~usize{0} : m.address + declared;
      known.emplace_back(m.address, declared_end);
    } else {
      unknown.emplace_back(m.address, end_at);
    }
  }
  const auto known_joined = join(std::move(known));
  auto unknown_joined = join(std::move(unknown));
  unknown_joined = subtract(unknown_joined, known_joined);
  auto all_joined = join(std::move(all));
  for (const auto& r : known_joined) all_joined.push_back(r);
  all_joined = join(std::move(all_joined));
  std::array<u64, 4> split{};
  std::array<u64, kEvents> by_event{};
  u64 asked_bytes = 0;
  for (const auto& [a, b] : record.asked) {
    const u64 n = static_cast<u64>(b - a);
    asked_bytes += n;
    const u64 inside = over(known_joined, a, b);
    const u64 sizeless = over(unknown_joined, a, b);
    const u64 between = n - std::min(over(all_joined, a, b), n);
    split[0] += inside;
    split[1] += sizeless;
    split[3] += between;
    split[2] += n > inside + sizeless + between ? n - (inside + sizeless + between) : 0;
    events(a, b, by_event);
  }
  const bool asked_any = !record.asked.empty();
  std::optional<usize> none;
  if (!asked_any) {
    if (shadow.owned()) {
      none = 0;
    } else if (unit == Unit::Exact) {
      none = 1;
    } else if (from >= to) {
      none = 2;
    } else if (record.whole > 0) {
      none = 3;
    } else if (record.finals > 0 && record.busy > 0) {
      none = 6;
    } else if (record.finals > 0) {
      none = 4;
    } else if (record.busy > 0) {
      none = 5;
    } else {
      none = 7;
    }
  }
  std::optional<std::pair<usize, std::array<bool, kMixCount>>> reason;
  if (asked_any) {
    const u64 beyond = split[2] + split[3];
    const u64 never = by_event[kNeverUav] + by_event[kNever];
    const u64 ours = by_event[kInitOurs] + by_event[kLockedOurs];
    const u64 nothing = by_event[kNoBuffer] + by_event[kCohNone];
    const u64 open = by_event[kOpen];
    const u64 other = asked_bytes > never + ours + nothing + open ? asked_bytes - (never + ours + nothing + open) : 0;
    const u64 all_bytes = asked_bytes;
    std::optional<usize> only;
    const std::array<u64, 5> counts{beyond, never, ours, nothing, open};
    for (usize i = 0; i < counts.size(); ++i) {
      if (counts[i] >= all_bytes && all_bytes > 0) {
        only = i;
        break;
      }
    }
    reason = std::pair<usize, std::array<bool, kMixCount>>{
        only.value_or(5), std::array<bool, kMixCount>{beyond > 0, never > 0, ours > 0, nothing > 0, open > 0,
                                                      other > 0}};
  }
  const bool merged = members.size() > 1;
  bool mixed = false;
  for (const Member& m : members) mixed = mixed || m.ask.who != who;
  const u64 declared = over(known_joined, from, to);
  bool unknown_size = false;
  for (const Member& m : members) unknown_size = unknown_size || m.ask.declared == kUnknownDeclared;
  const u64 frame = queue::presented();
  const std::lock_guard lock(g_stats_mutex);
  Stats& s = stats();
  if (s.frame != frame) {
    s.frame = frame;
    s.ranges.clear();
    s.seen.clear();
  }
  const bool repeat = !s.ranges.insert({shadow.id, {from, to}}).second;
  const bool new_copy = s.seen.insert({base, shadow.id}).second;
  Row& row = s.rows[{base, who}];
  row.units += 1;
  row.asking += asked_any ? u64{1} : u64{0};
  row.askings += static_cast<u64>(record.asked.size());
  row.ask_us += record.ask_us;
  row.refreshed += static_cast<u64>(to >= from ? to - from : 0);
  row.declared += declared;
  row.unknown_units += unknown_size ? u64{1} : u64{0};
  for (usize i = 0; i < row.asked.size(); ++i) row.asked[i] += split[i];
  if (repeat) {
    row.repeats += 1;
    if (asked_any) {
      row.repeats_asked += 1;
      if (record.said == 0) {
        row.repeats_nothing += 1;
        s.ever[5] += 1;
      }
    }
  }
  row.merged += merged ? u64{1} : u64{0};
  row.merged_mixed += mixed ? u64{1} : u64{0};
  Res& res = s.res[base];
  res.units += 1;
  res.copies += new_copy ? u64{1} : u64{0};
  if (none) res.nones[*none] += 1;
  for (usize i = 0; i < res.events.size(); ++i) res.events[i] += by_event[i];
  if (reason) {
    res.reasons[reason->first] += 1;
    if (reason->first == 5) {
      for (usize i = 0; i < res.mix.size(); ++i) res.mix[i] += reason->second[i] ? u64{1} : u64{0};
    }
  }
  CopyRow& c = s.copies[shadow.id];
  c.start = start;
  c.len = len;
  c.window = shadow.window;
  c.base = base;
  if (!c.at_start) {
    c.at_start = hooks().seen_holding != nullptr ? hooks().seen_holding(static_cast<usize>(start))
                                                 : std::optional<SeenDesc>();
    c.creations = hooks().seen_meeting != nullptr
                      ? hooks().seen_meeting(static_cast<usize>(start), static_cast<usize>(start + len), 0).count
                      : 0;
  }
  for (usize i = 0; i < c.events.size(); ++i) c.events[i] += by_event[i];
  c.units += 1;
  c.askings += static_cast<u64>(record.asked.size());
  c.ranges += repeat ? u64{0} : u64{1};
  c.asked += asked_bytes;
  c.said += record.said;
  c.who[static_cast<usize>(who)] += 1;
  const std::array<u64, 5> ever_add{1, asked_any ? 1u : 0u, static_cast<u64>(record.asked.size()), record.ask_us,
                                    asked_bytes};
  for (usize i = 0; i < ever_add.size(); ++i) s.ever[i] += ever_add[i];
}

// ----- The report -----

void report(f64 frames) {
  if (!on()) return;
  std::unordered_map<std::pair<usize, Who>, Row, RowHash> rows;
  std::unordered_map<usize, Res> res;
  std::unordered_map<u64, CopyRow> copies;
  std::array<u64, 6> ever{};
  {
    const std::lock_guard lock(g_stats_mutex);
    Stats& s = stats();
    rows = std::move(s.rows);
    res = std::move(s.res);
    copies = std::move(s.copies);
    ever = s.ever;
    s.rows.clear();
    s.res.clear();
    s.copies.clear();
  }
  const auto per = [frames](u64 n) { return static_cast<f64>(n) / frames; };
  u64 units = 0;
  for (const auto& entry : res) units += entry.second.units;
  u64 distinct = 0;
  for (const auto& entry : res) distinct += entry.second.copies;
  const auto sum = [&rows](u64 (*f)(const Row&)) {
    u64 n = 0;
    for (const auto& entry : rows) n += f(entry.second);
    return n;
  };
  std::unordered_map<usize, std::string> names;
  // By value, as the Rust clones: a second lookup in the same format call
  // must not invalidate the first string.
  const auto name = [&names](usize base) -> std::string {
    auto it = names.find(base);
    if (it == names.end()) {
      std::string text = hooks().describe != nullptr ? hooks().describe(base) : "memory in no reservation";
      it = names.emplace(base, std::move(text)).first;
    }
    return it->second;
  };

  u64 asked_total = 0;
  for (const auto& entry : rows)
    for (const u64 v : entry.second.asked) asked_total += v;
  emit(std::format(
      "  why refreshes ask (LARP_ASK_WHY), per frame: {:.0f} refreshes (calls of Shadow::update and take_exact, "
      "each the merged steps of one copy) of {:.0f} distinct host copies ({:.1f} a copy), {:.0f} asked what was "
      "written in {:.0f} askings, {:.1f} ms, about {:.1f} MB; {:.0f} repeat a (copy, range) refreshed earlier in the "
      "frame, {:.0f} of those asked, {:.0f} of those found nothing written (asked for nothing); since the start "
      "{} refreshes, {} that asked, {} askings in {:.0f} ms about {:.0f} MB, {} repeats asked for nothing",
      per(units), per(distinct), distinct > 0 ? static_cast<f64>(units) / static_cast<f64>(distinct) : 0.0,
      per(sum([](const Row& r) { return r.asking; })), per(sum([](const Row& r) { return r.askings; })),
      static_cast<f64>(sum([](const Row& r) { return r.ask_us; })) / 1e3 / frames, mb(asked_total, frames),
      per(sum([](const Row& r) { return r.repeats; })), per(sum([](const Row& r) { return r.repeats_asked; })),
      per(sum([](const Row& r) { return r.repeats_nothing; })), ever[0], ever[1], ever[2],
      static_cast<f64>(ever[3]) / 1e3, static_cast<f64>(ever[4]) / 1e6, ever[5]));
  if (hooks().wcheap_any_buffer == nullptr || !hooks().wcheap_any_buffer()) {
    emit("  why refreshes ask: no creation of a write-combined heap buffer was seen (the hooks may not be placed "
         "for this build): its bytes count as in no buffer");
  }

  // Rows by (reservation, who), most asking time first.
  std::vector<std::pair<std::pair<usize, Who>, Row>> sorted_rows(rows.begin(), rows.end());
  std::stable_sort(sorted_rows.begin(), sorted_rows.end(), [](const auto& a, const auto& b) {
    if (a.second.ask_us != b.second.ask_us) return a.second.ask_us > b.second.ask_us;
    return a.second.units > b.second.units;
  });
  for (const auto& [key, r] : sorted_rows) {
    emit(std::format(
        "  ask-why {} | {}: {:.1f} refreshes, {:.1f} asking ({:.1f} askings, {:.2f} ms); {:.2f} MB refreshed, {:.2f} "
        "MB declared, {:.1f} with a size unknown; asked about {:.2f} MB inside the declared, {:.2f} MB beyond it in "
        "its refreshes, {:.2f} MB between merged refreshes, {:.2f} MB with the size unknown; {:.1f} repeats in the "
        "frame ({:.1f} asked, {:.1f} for nothing); {:.1f} merged from several refreshes ({:.1f} with other askers)",
        name(key.first), kWhoWords[static_cast<usize>(key.second)], per(r.units), per(r.asking), per(r.askings),
        static_cast<f64>(r.ask_us) / 1e3 / frames, mb(r.refreshed, frames), mb(r.declared, frames),
        per(r.unknown_units), mb(r.asked[0], frames), mb(r.asked[2], frames), mb(r.asked[3], frames),
        mb(r.asked[1], frames), per(r.repeats), per(r.repeats_asked), per(r.repeats_nothing), per(r.merged),
        per(r.merged_mixed)));
  }

  // Per reservation, most refreshes first.
  std::vector<std::pair<usize, Res>> sorted_res(res.begin(), res.end());
  std::stable_sort(sorted_res.begin(), sorted_res.end(),
                   [](const auto& a, const auto& b) { return a.second.units > b.second.units; });
  const auto list = [&per](std::span<const std::string_view> words, std::span<const u64> v) {
    std::string text;
    for (usize i = 0; i < words.size() && i < v.size(); ++i) {
      if (v[i] == 0) continue;
      if (!text.empty()) text += ", ";
      text += std::format("{} {:.1f}", words[i], per(v[i]));
    }
    return text.empty() ? std::string("none") : text;
  };
  for (const auto& [base, r] : sorted_res) {
    const auto e = [&r, frames](usize i) { return mb(r.events[i], frames); };
    std::string mixed;
    if (r.reasons[5] > 0) mixed = std::format(" (mixed holding: {})", list(kMixWords, r.mix));
    emit(std::format(
        "  ask-why {}: {:.1f} refreshes of {:.1f} distinct copies a frame; asked nothing: {}; the one reason of those "
        "that asked: {}{}",
        name(base), per(r.units), per(r.copies), list(kNoneWords, r.nones), list(kReasonWords, r.reasons), mixed));
    bool any_event = false;
    for (const u64 n : r.events) any_event = any_event || n > 0;
    if (any_event) {
      emit(std::format(
          "  ask-why {}: MB asked about by the title's events: write-combined heap: no CPU write since creation, "
          "GPU-write bind {:.2f}, without it {:.2f}; initial data only, never locked {:.2f} (and ended by a write of "
          "ours {:.2f}); write-locked: inside an open lock {:.2f}, final {:.2f}, ended by a write of ours {:.2f}, "
          "other {:.2f}; in no buffer the creation hook saw {:.2f}; coherent heap: in a buffer object of the class "
          "{:.2f}, in one that left it {:.2f}, in a creation left out for a GPU-write bind {:.2f}, for the readback "
          "mark {:.2f}, in a readback object {:.2f}, in another creation {:.2f}, in no creation seen {:.2f}; elsewhere "
          "{:.2f}",
          name(base), e(kNeverUav), e(kNever), e(kInit), e(kInitOurs), e(kOpen), e(kFinal), e(kLockedOurs),
          e(kLockedOther), e(kNoBuffer), e(kCohObject), e(kCohLeft), e(kCohGpu), e(kCohReadback), e(kCohRbObject),
          e(kCohOther), e(kCohNone), e(kElsewhere)));
    }
  }

  // Every copy that asked about 0.1 MB a frame or more, most bytes first,
  // with the creation at its start and its bytes by class.
  const auto class_words = [frames](const std::array<u64, kEvents>& v) {
    std::string text;
    for (usize i = 0; i < kEventWords.size(); ++i) {
      if (v[i] == 0) continue;
      if (!text.empty()) text += ", ";
      text += std::format("{} {:.3f}", kEventWords[i], mb(v[i], frames));
    }
    return text.empty() ? std::string("none") : text;
  };
  std::vector<std::pair<u64, CopyRow>> sorted_copies;
  for (auto& entry : copies) {
    if (entry.second.askings > 0) sorted_copies.push_back(std::move(entry));
  }
  std::stable_sort(sorted_copies.begin(), sorted_copies.end(), [](const auto& a, const auto& b) {
    if (a.second.asked != b.second.asked) return a.second.asked > b.second.asked;
    return a.second.askings > b.second.askings;
  });
  usize listed = 0;
  for (const auto& c : sorted_copies) listed += mb(c.second.asked, frames) >= 0.1 ? usize{1} : usize{0};
  emit(std::format("  ask-why copies: {} host copies asked; the {} that asked about 0.1 MB a frame or more follow, "
                   "then every copy that asked by the creation at its start",
                   sorted_copies.size(), listed));
  const std::vector<WcBuf> map = hooks().wcheap_buffers != nullptr ? hooks().wcheap_buffers() : std::vector<WcBuf>();
  for (usize index = 0; index < listed; ++index) {
    const auto& [id, c] = sorted_copies[index];
    usize top = 0;
    u64 top_n = 0;
    for (usize i = 0; i < c.who.size(); ++i) {
      if (c.who[i] >= top_n) {
        top = i;
        top_n = c.who[i];
      }
    }
    const usize start = static_cast<usize>(c.start);
    std::string creation;
    const std::optional<SeenDesc> at_start = c.at_start.value_or(std::nullopt);
    if (at_start) {
      const SeenDesc& d = *at_start;
      creation = std::format("; the creation at its start: {}{}", d.words(), object_words(d));
      const auto meet = wc_meeting(map, start, start + 1);
      if (!meet.empty() && meet.front().first == d.start) {
        const WcBuf& b = *meet.front().second;
        creation += std::format("; in the heap's registry: initial data {}, {} write locks",
                                b.initial_data ? "yes" : "no", b.write_locks);
        if (b.taken) creation += std::format(", the GPU's ({} sent up at unlocks)", b.lock_uploads);
      }
    } else {
      creation = "; no creation seen at its start";
    }
    emit(std::format(
        "  ask-why copy {} {:#x}+{:#x} ({}, in {}): per frame {:.1f} refreshes, {:.1f} askings, {:.1f} distinct "
        "ranges, {:.2f} MB asked about, {:.3f} MB said written; asked for most by {} ({:.0f}%); MB asked about by "
        "class: {}{}; {} creations meet the copy",
        id, c.start, c.len, c.window ? "a window outside buffers" : "a buffer", name(c.base), per(c.units),
        per(c.askings), per(c.ranges), mb(c.asked, frames), mb(c.said, frames), kWhoWords[top],
        c.units > 0 ? static_cast<f64>(top_n) * 100.0 / static_cast<f64>(c.units) : 0.0, class_words(c.events),
        creation, c.creations));
  }

  // Every copy that asked, by the kind of creation at its start (alike but
  // for start and size) and reservation.
  struct Group {
    u64 copies = 0;
    u64 units = 0;
    u64 askings = 0;
    u64 asked = 0;
    u64 said = 0;
    std::array<u64, kEvents> events{};
    std::array<u64, kWhos> who{};
    std::pair<u64, u64> len{0, 0};
    // Copies whose span holds more than the creation at its start.
    u64 wider = 0;
    u64 in_class = 0;
    std::map<std::string, u64> left;
  };
  std::map<std::pair<usize, std::optional<SeenDesc::Kind>>, Group> groups;
  for (const auto& entry : sorted_copies) {
    const auto& c = entry.second;
    const std::optional<SeenDesc> d = c.at_start.value_or(std::nullopt);
    Group& g = groups[{c.base, d ? std::optional<SeenDesc::Kind>(d->kind()) : std::nullopt}];
    if (g.copies == 0) g.len = {~u64{0}, 0};
    g.copies += 1;
    g.units += c.units;
    g.askings += c.askings;
    g.asked += c.asked;
    g.said += c.said;
    for (usize i = 0; i < g.events.size(); ++i) g.events[i] += c.events[i];
    for (usize i = 0; i < g.who.size(); ++i) g.who[i] += c.who[i];
    g.len = {std::min(g.len.first, c.len), std::max(g.len.second, c.len)};
    if (d) {
      g.wider += c.start < d->start || c.start + c.len > d->start + d->len ? u64{1} : u64{0};
      const bufobj::ObjectRef object = bufobj::at(d->start);
      if (object && object->len == d->len) {
        const std::optional<bufobj::Leave> left = object->left();
        if (left) {
          g.left[std::string(leave_words(*left).value_or("?"))] += 1;
        } else {
          g.in_class += 1;
        }
      }
    }
  }
  std::vector<std::pair<std::pair<usize, std::optional<SeenDesc::Kind>>, Group>> sorted_groups(groups.begin(),
                                                                                              groups.end());
  std::stable_sort(sorted_groups.begin(), sorted_groups.end(), [](const auto& a, const auto& b) {
    if (a.second.askings != b.second.askings) return a.second.askings > b.second.askings;
    return a.second.asked > b.second.asked;
  });
  for (const auto& [key, g] : sorted_groups) {
    usize top = 0;
    u64 top_n = 0;
    for (usize i = 0; i < g.who.size(); ++i) {
      if (g.who[i] >= top_n) {
        top = i;
        top_n = g.who[i];
      }
    }
    std::string objects;
    u64 left_count = 0;
    for (const auto& entry : g.left) left_count += entry.second;
    if (g.in_class + left_count != 0) {
      objects = std::format("; buffer objects: {} in the class", g.in_class);
      if (!g.left.empty()) {
        objects += ", ";
        bool first = true;
        for (const auto& [word, n] : g.left) {
          if (!first) objects += ", ";
          objects += std::format("{} that left it by {}", n, word);
          first = false;
        }
      }
    }
    const std::string size = g.len.first == g.len.second ? std::format("{} B", g.len.first)
                                                         : std::format("{} to {} B", g.len.first, g.len.second);
    const std::string kind = key.second ? std::format("the creation at their start: {}", SeenDesc::kind_words(*key.second))
                                        : "no creation seen at their start";
    emit(std::format(
        "  ask-why by creation, in {}: {} copies of {} asked, per frame {:.1f} refreshes, {:.1f} askings, {:.2f} MB "
        "asked about, {:.3f} MB said written; asked for most by {} ({:.0f}%); MB asked about by class: {}; {}{} ({} "
        "copies span more than it)",
        name(key.first), g.copies, size, per(g.units), per(g.askings), mb(g.asked, frames), mb(g.said, frames),
        kWhoWords[top], g.units > 0 ? static_cast<f64>(top_n) * 100.0 / static_cast<f64>(g.units) : 0.0,
        class_words(g.events), kind, objects, g.wider));
  }
}

namespace detail {

std::vector<std::pair<usize, usize>> range_union(std::vector<std::pair<usize, usize>> v) { return join(std::move(v)); }

std::vector<std::pair<usize, usize>> range_minus(const std::vector<std::pair<usize, usize>>& a,
                                                 const std::vector<std::pair<usize, usize>>& b) {
  return subtract(a, b);
}

u64 range_over(const std::vector<std::pair<usize, usize>>& v, usize a, usize b) { return over(v, a, b); }

bool on_from(std::optional<std::string_view> value) {
  const std::lock_guard lock(g_on_mutex);
  if (g_on_state.load(std::memory_order_relaxed) == 0) {
    const bool enabled = compute_on(value);
    g_on_state.store(enabled ? 1 : 2, std::memory_order_release);
  }
  return g_on_state.load(std::memory_order_relaxed) == 1;
}

void reset() noexcept {
  {
    const std::lock_guard lock(g_on_mutex);
    g_on_state.store(0, std::memory_order_release);
  }
  {
    const std::lock_guard lock(g_stats_mutex);
    g_stats.reset();
  }
  g_record = Record{};
}

}  // namespace detail

}  // namespace larp::gpu::askwhy
