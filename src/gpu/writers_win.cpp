// larp_gpu writers.rs: who in the title writes the GPU memory we track, and
// who binds root views (see writers.h).
#include "larp/gpu/writers.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <format>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "env_win.h"
#include "larp/core/log.h"
#include "larp/gpu/regions.h"

namespace larp::gpu::writers {
namespace {

constexpr std::string_view kModule = "larp_gpu::writers";

// What became of a creation, in the two heaps.
constexpr std::array<std::string_view, 6> kOutWords = {
    "a GPU-write bind",
    "the readback mark",
    "memory partly outside the two heaps",
    "over memory another registered buffer holds",
    "an API resource made for it",
    "a readback object (the GPU's, copied back behind its writers)",
};

// Counts of an address: how many, and its lowest and highest.
struct Seen {
  u64 count = 0;
  u64 lowest = 0;
  u64 highest = 0;

  void note(u64 address) noexcept {
    if (count == 0) {
      lowest = address;
      highest = address;
    }
    count += 1;
    lowest = std::min(lowest, address);
    highest = std::max(highest, address);
  }
};

// The faults of one chain into one creation (or into none).
struct Hit {
  u64 count = 0;
  u64 lowest = 0;
  u64 highest = 0;
  std::array<u64, kAts> at{};
  // Of them, into a 64 KiB block that another creation meets too.
  u64 shared = 0;
  // The buffer object there at the last fault: `Some(None)` in the class,
  // `Some(Some(why))` left it.
  std::optional<std::optional<std::string_view>> object;
};

// The faults of one chain into one reservation.
struct Writes {
  Seen seen;
  std::array<u64, kAts> at{};
  // Faults into a 64 KiB block that another creation meets too.
  u64 shared = 0;
  // By the innermost creation holding the written address (`None`: in none).
  std::map<std::optional<Desc>, Hit> hits;
};

// By chain and the base of the reservation written (0: in none).
struct FaultKey {
  Chain chain{};
  usize base = 0;
  friend auto operator<=>(const FaultKey&, const FaultKey&) = default;
};

// By chain and the root-view slot (bit 7: compute).
struct ViewKey {
  Chain chain{};
  u8 slot = 0;
  friend auto operator<=>(const ViewKey&, const ViewKey&) = default;
};

struct GroupKey {
  usize base = 0;
  std::optional<Kind> kind;
  friend auto operator<=>(const GroupKey&, const GroupKey&) = default;
};

std::mutex g_mutex;
std::optional<std::map<FaultKey, Writes>> g_faults;
// The chains a report has shown.
std::optional<std::set<FaultKey>> g_shown;
std::optional<std::map<ViewKey, Seen>> g_views;
// Those of them the engine's setters gave no size for (`rootsize`).
std::optional<std::map<ViewKey, Seen>> g_sizeless;

// -1: the environment's answer; 0/1: a test's.
std::atomic<i8> g_force_observing{-1};

std::mutex g_hooks_mutex;
Hooks g_hooks{};

[[nodiscard]] Hooks current_hooks() noexcept {
  const std::lock_guard lock(g_hooks_mutex);
  return g_hooks;
}

[[nodiscard]] std::string out_words(bufobj::Out why) noexcept {
  const auto i = static_cast<usize>(why);
  return i < kOutWords.size() ? std::string(kOutWords[i]) : std::string();
}

std::string join(const std::vector<std::string>& parts, std::string_view between) {
  std::string out;
  for (usize i = 0; i < parts.size(); ++i) {
    if (i != 0) out += between;
    out += parts[i];
  }
  return out;
}

// A chain as bufobj::rings::chain_words prints it.
std::string chain_words_impl(const Chain& chain) {
  if (chain[0] == 0) return "(no frame outside the layer)";
  const Hooks h = current_hooks();
  if (h.in_title != nullptr && h.in_title(chain[0]) == std::optional<bool>(false)) {
    return "(nearest frame not the title's) " + chain_text(chain);
  }
  return chain_text(chain);
}

[[nodiscard]] std::string at_words_impl(std::span<const u64, kAts> at) {
  std::vector<std::string> parts;
  for (usize i = 0; i < kAts; ++i) {
    if (at[i] > 0) parts.push_back(std::format("{} {}", kAtWords[i], at[i]));
  }
  return parts.empty() ? std::string("none") : join(parts, ", ");
}

[[nodiscard]] std::string object_words_impl(
    const std::optional<std::optional<std::string_view>>& object) {
  if (!object) return std::string();
  if (!*object) return " (a buffer object in the class)";
  return std::format(" (a buffer object that left the class: {})", **object);
}

// Whether this report is the first to name `key`.
[[nodiscard]] bool first_shown(const FaultKey& key) {
  const std::lock_guard lock(g_mutex);
  if (!g_shown) g_shown.emplace();
  return g_shown->insert(key).second;
}

// One group of the second table, by what was written.
struct Group {
  u64 faults = 0;
  std::set<usize> creations;
  std::set<Chain> chains;
  u64 layers = 0;
  std::array<u64, kAts> at{};
  u64 shared = 0;
  std::pair<usize, usize> len{~usize{0}, 0};
  std::pair<u64, u64> span{~u64{0}, 0};
  std::map<std::string, u64> left;
  u64 in_class = 0;
};

}  // namespace

const std::array<std::string_view, kAts> kAtWords = {
    "inside an open write lock",
    "in a final range",
    "in bytes a write of ours ended",
    "outside any open lock",
    "where locks are not followed",
};

std::string Verdict::words(bool borrowed) const {
  std::string what;
  switch (kind) {
    case Kind::Registered:
      what = heap == bufobj::Heap::WcHeap ? "registered (write-combined heap)" : "registered (coherent heap)";
      break;
    case Kind::Out:
      what = out_words(out);
      break;
    case Kind::Texture:
      what = "no class (a texture)";
      break;
    case Kind::Undecided:
      what = "no class (not decided)";
      break;
  }
  return borrowed ? "borrowed memory, " + what : what;
}

std::string Desc::kind_words(const Kind& kind) {
  std::string flags;
  if (kind.flags) {
    const u16 mem_flags = kind.flags->mem_flags;
    flags = std::format("bind {:#x}, mem_flags {:#x} (CPU's kind {}, GPU's kind {}{}){}", kind.flags->bind,
                        mem_flags, mem_flags & 3, (mem_flags >> 3) & 3,
                        ((mem_flags >> 3) & 2) != 0 ? ", the readback mark" : "",
                        kind.flags->ring ? ", a ring member" : "");
  } else {
    flags = "flags not read";
  }
  return std::format("{}, {}, created by {}", flags, kind.verdict.words(kind.borrowed),
                     chain_words_impl(kind.chain));
}

std::string Desc::words() const { return std::format("{} B at {:#x}, {}", len, start, kind_words(kind())); }

void set_hooks(const Hooks& hooks) noexcept {
  const std::lock_guard lock(g_hooks_mutex);
  g_hooks = hooks;
}

Hooks hooks() noexcept { return current_hooks(); }

namespace detail {

bool switch_is_on(std::optional<std::string_view> value) noexcept { return value && *value == "1"; }

usize ours() noexcept {
  static const usize ours = reinterpret_cast<usize>(GetModuleHandleW(nullptr));
  return ours;
}

Chain chain_within(usize frames) noexcept {
  std::vector<void*> stack(frames);
  const USHORT n = RtlCaptureStackBackTrace(1, static_cast<DWORD>(stack.size()), stack.data(), nullptr);
  const usize own = ours();
  Chain chain{};
  usize slot = 0;
  for (usize i = 0; i < n && slot < kDepth; ++i) {
    if (module_of(reinterpret_cast<usize>(stack[i])) != own) chain[slot++] = reinterpret_cast<u64>(stack[i]);
  }
  return chain;
}

std::optional<u64> layers_frame(const Chain& chain) {
  const usize own = ours();
  const Hooks h = current_hooks();
  for (const u64 f : chain) {
    if (f == 0) break;
    if (module_of(static_cast<usize>(f)) == own) return f - own;
    if (h.in_title == nullptr || h.in_title(f) != std::optional<bool>(false)) return std::nullopt;
  }
  return std::nullopt;
}

std::string chain_words(const Chain& chain) { return chain_words_impl(chain); }

std::string at_words(std::span<const u64, kAts> at) { return at_words_impl(at); }

std::string object_words(const std::optional<std::optional<std::string_view>>& object) {
  return object_words_impl(object);
}

void note_fault(const Chain& chain, usize at) {
  const Hooks h = current_hooks();
  const std::optional<Desc> desc = h.creation_at != nullptr ? h.creation_at(at) : std::nullopt;
  const std::optional<ObjectState> object = h.object_at != nullptr ? h.object_at(at) : std::nullopt;
  // What the written byte is in now: the creation holding it, the buffer
  // object there, whether a write lock is open over it.
  usize class_at = kAtUntracked;
  if (object && object->in_class && object->lock_open) {
    class_at = kAtOpen;
  } else if (object && object->in_class) {
    class_at = kAtOutside;
  } else if (regions::in_wc_heap(at, 1)) {
    std::array<u64, 3> state{};
    if (h.wc_states != nullptr && h.wc_states(at, at + 1, state)) {
      if (state[1] > 0) {
        class_at = kAtOpen;
      } else if (state[0] > 0) {
        class_at = kAtFinal;
      } else if (state[2] > 0) {
        class_at = kAtOurs;
      } else {
        class_at = kAtOutside;
      }
    }
  }
  const usize block = at & ~(kBlock - 1);
  const bool shared = h.meeting_count != nullptr && h.meeting_count(block, block + kBlock, 0) > 1;
  std::optional<std::optional<std::string_view>> state;
  if (object) state = object->left_words();
  const FaultKey key{chain, h.base_of != nullptr ? h.base_of(at) : 0};
  const u64 address = static_cast<u64>(at);

  const std::lock_guard lock(g_mutex);
  if (!g_faults) g_faults.emplace();
  Writes& w = (*g_faults)[key];
  w.seen.note(address);
  w.at[class_at] += 1;
  w.shared += shared ? 1 : 0;
  auto [it, inserted] = w.hits.try_emplace(desc);
  Hit& hit = it->second;
  if (inserted) {
    hit.lowest = address;
    hit.highest = address;
  }
  hit.count += 1;
  hit.lowest = std::min(hit.lowest, address);
  hit.highest = std::max(hit.highest, address);
  hit.at[class_at] += 1;
  hit.shared += shared ? 1 : 0;
  hit.object = state;
}

void note_view(const Chain& chain, bool compute, u32 slot, u64 address, bool sizeless) {
  if (!observing()) return;
  const ViewKey key{chain, static_cast<u8>(static_cast<u8>(slot) | (compute ? 0x80 : 0))};
  const std::lock_guard lock(g_mutex);
  if (!g_views) g_views.emplace();
  (*g_views)[key].note(address);
  if (sizeless) {
    if (!g_sizeless) g_sizeless.emplace();
    (*g_sizeless)[key].note(address);
  }
}

std::vector<std::string> report_lines() {
  std::vector<std::string> out;
  std::map<FaultKey, Writes> faults;
  {
    const std::lock_guard lock(g_mutex);
    if (g_faults) {
      faults = std::move(*g_faults);
      g_faults.reset();
    }
  }
  u64 total = 0;
  for (const auto& [key, w] : faults) total += w.seen.count;
  std::vector<std::pair<FaultKey, Writes>> list;
  list.reserve(faults.size());
  for (auto& [key, w] : faults) list.emplace_back(key, std::move(w));
  std::stable_sort(list.begin(), list.end(),
                   [](const auto& a, const auto& b) { return a.second.seen.count > b.second.seen.count; });
  u64 layers = 0;
  for (const auto& [key, w] : list) {
    if (layers_frame(key.chain)) layers += w.seen.count;
  }
  out.push_back(std::format(
      "  writers: {} guard faults in {} chains ({} of them by chains whose writing frame is the layer's); the most "
      "frequent follow, each with what the written bytes were in at the fault and the creations they lie in (each "
      "fault's own address; only the first write to a 64 KiB block after a refresh marked it faults)",
      total, list.size(), layers));
  for (usize i = 0; i < list.size(); ++i) {
    const auto& [key, w] = list[i];
    const bool is_new = first_shown(key);
    if (i >= 25 && !is_new) continue;
    const Seen& s = w.seen;
    std::vector<const std::pair<const std::optional<Desc>, Hit>*> hits;
    hits.reserve(w.hits.size());
    for (const auto& hit : w.hits) hits.push_back(&hit);
    std::stable_sort(hits.begin(), hits.end(),
                     [](const auto* a, const auto* b) { return a->second.count > b->second.count; });
    std::vector<std::string> named;
    for (usize j = 0; j < hits.size() && j < 3; ++j) {
      const auto& [desc, hit] = *hits[j];
      if (desc) {
        named.push_back(std::format("{}x {}{}", hit.count, desc->words(), object_words_impl(hit.object)));
      } else {
        named.push_back(std::format("{}x in no creation seen, at {:#x}..={:#x}", hit.count, hit.lowest,
                                    hit.highest));
      }
    }
    std::string layer;
    if (const std::optional<u64> off = layers_frame(key.chain)) {
      layer = std::format(" (the layer's write, at larp.exe+{:#x})", *off);
    }
    out.push_back(std::format(
        "  writer {}x in {:#x} at {:#x}..={:#x}: {}{}; at the fault: {}; {} in 64 KiB blocks other creations meet "
        "too; written in {} creations{}: {}{}",
        s.count, key.base, s.lowest, s.highest, chain_text(key.chain), layer, at_words_impl(w.at), w.shared,
        w.hits.contains(std::nullopt) ? std::count_if(w.hits.begin(), w.hits.end(),
                                                      [](const auto& h) { return h.first.has_value(); })
                                      : w.hits.size(),
        w.hits.contains(std::nullopt) ? " and in none" : "", join(named, "; "),
        hits.size() > 3 ? std::format("; and {} more", hits.size() - 3) : std::string()));
  }

  // By what was written: every kind of creation (all but start and size) and
  // the bytes in none, per reservation.
  std::map<GroupKey, Group> groups;
  for (const auto& [key, w] : list) {
    const bool layer = layers_frame(key.chain).has_value();
    for (const auto& [desc, hit] : w.hits) {
      Group& g = groups[GroupKey{key.base, desc ? std::optional<Kind>(desc->kind()) : std::nullopt}];
      if (g.faults == 0) {
        g.len = {~usize{0}, 0};
        g.span = {~u64{0}, 0};
      }
      g.faults += hit.count;
      g.chains.insert(key.chain);
      g.layers += layer ? hit.count : 0;
      for (usize i = 0; i < kAts; ++i) g.at[i] += hit.at[i];
      if (desc) {
        g.creations.insert(desc->start);
        g.len = {std::min(g.len.first, desc->len), std::max(g.len.second, desc->len)};
      }
      g.span = {std::min(g.span.first, hit.lowest), std::max(g.span.second, hit.highest)};
      g.shared += hit.shared;
      if (hit.object) {
        if (*hit.object) {
          g.left[std::string(**hit.object)] += hit.count;
        } else {
          g.in_class += hit.count;
        }
      }
    }
  }
  std::vector<std::pair<GroupKey, Group>> sorted;
  sorted.reserve(groups.size());
  for (auto& [key, g] : groups) sorted.emplace_back(key, std::move(g));
  std::stable_sort(sorted.begin(), sorted.end(),
                   [](const auto& a, const auto& b) { return a.second.faults > b.second.faults; });
  out.push_back(std::format(
      "  writers by what they wrote: {} kinds of creation (alike but for start and size) and memory in none, by "
      "reservation; each with its faults, creations, writer chains, what the bytes were in at the fault",
      sorted.size()));
  for (const auto& [key, g] : sorted) {
    u64 left_sum = 0;
    for (const auto& [why, n] : g.left) left_sum += n;
    std::string objects;
    if (g.in_class + left_sum != 0) {
      std::vector<std::string> left;
      for (const auto& [why, n] : g.left) left.push_back(std::format("{} in one that left it by {}", n, why));
      objects = std::format("; buffer objects: {} faults in one in the class{}{}", g.in_class,
                            left.empty() ? "" : ", ", join(left, ", "));
    }
    std::string what;
    if (key.kind) {
      const std::string len =
          g.len.first == g.len.second ? std::format("{} B", g.len.first)
                                      : std::format("{} to {} B", g.len.first, g.len.second);
      what = std::format("{} creations of {}, {}", g.creations.size(), len, Desc::kind_words(*key.kind));
    } else {
      what = "in no creation seen";
    }
    out.push_back(std::format(
        "  written in {:#x}: {}x at {:#x}..={:#x}, by {} chains ({} faults by the layer's writes); at the fault: "
        "{}; {} in 64 KiB blocks other creations meet too{}; {}",
        key.base, g.faults, g.span.first, g.span.second, g.chains.size(), g.layers, at_words_impl(g.at),
        g.shared, objects, what));
  }
  if (!observing()) return out;

  std::map<ViewKey, Seen> views;
  {
    const std::lock_guard lock(g_mutex);
    if (g_views) {
      views = std::move(*g_views);
      g_views.reset();
    }
  }
  u64 binds = 0;
  for (const auto& [key, s] : views) binds += s.count;
  std::vector<std::pair<ViewKey, Seen>> view_list;
  view_list.reserve(views.size());
  for (auto& [key, s] : views) view_list.emplace_back(key, s);
  std::stable_sort(view_list.begin(), view_list.end(),
                   [](const auto& a, const auto& b) { return a.second.count > b.second.count; });
  out.push_back(std::format("  root view binders: {} binds in {} chains; the most frequent follow", binds,
                            view_list.size()));
  for (usize i = 0; i < view_list.size() && i < 25; ++i) {
    const auto& [key, s] = view_list[i];
    const char* kind = key.slot & 0x80 ? "compute" : "graphics";
    out.push_back(std::format("  binder {}x {} slot {} at {:#x}..={:#x}: {}", s.count, kind,
                              static_cast<u32>(key.slot & 0x7f), s.lowest, s.highest, chain_text(key.chain)));
  }

  // With the hooks in only: the binds they do not cover.
  std::optional<std::map<ViewKey, Seen>> sizeless;
  {
    const std::lock_guard lock(g_mutex);
    sizeless = std::move(g_sizeless);
    g_sizeless.reset();
  }
  if (!sizeless) return out;
  u64 sizeless_binds = 0;
  for (const auto& [key, s] : *sizeless) sizeless_binds += s.count;
  std::vector<std::pair<ViewKey, Seen>> sizeless_list;
  sizeless_list.reserve(sizeless->size());
  for (auto& [key, s] : *sizeless) sizeless_list.emplace_back(key, s);
  std::stable_sort(sizeless_list.begin(), sizeless_list.end(),
                   [](const auto& a, const auto& b) { return a.second.count > b.second.count; });
  out.push_back(std::format(
      "  root view binders without an engine size: {} binds in {} chains; the most frequent follow",
      sizeless_binds, sizeless_list.size()));
  for (usize i = 0; i < sizeless_list.size() && i < 25; ++i) {
    const auto& [key, s] = sizeless_list[i];
    const char* kind = key.slot & 0x80 ? "compute" : "graphics";
    out.push_back(std::format("  sizeless binder {}x {} slot {} at {:#x}..={:#x}: {}", s.count, kind,
                              static_cast<u32>(key.slot & 0x7f), s.lowest, s.highest, chain_text(key.chain)));
  }
  return out;
}

void force_observing(std::optional<bool> on) noexcept {
  g_force_observing.store(on ? (*on ? 1 : 0) : -1, std::memory_order_relaxed);
}

void reset() noexcept {
  const std::lock_guard lock(g_mutex);
  g_force_observing.store(-1, std::memory_order_relaxed);
  g_faults.reset();
  g_shown.reset();
  g_views.reset();
  g_sizeless.reset();
}

}  // namespace detail

bool observing() noexcept {
  const i8 forced = g_force_observing.load(std::memory_order_relaxed);
  if (forced >= 0) return forced != 0;
  static const bool on = [] {
    const std::optional<std::string> value = env::var(L"LARP_WRITERS");
    return detail::switch_is_on(value ? std::optional<std::string_view>(*value) : std::nullopt);
  }();
  return on;
}

void fault(const void* context, usize at) noexcept {
  if (context == nullptr) return;
  Chain chain{};
  CONTEXT ctx = *static_cast<const CONTEXT*>(context);
  for (u64& slot : chain) {
    const u64 pc = ctx.Rip;
    if (pc == 0) break;
    slot = pc;
    DWORD64 base = 0;
    const PRUNTIME_FUNCTION entry = RtlLookupFunctionEntry(pc, &base, nullptr);
    if (entry == nullptr) {
      // A leaf: its return address is on top of the stack.
      ctx.Rip = *reinterpret_cast<const u64*>(ctx.Rsp);
      ctx.Rsp += 8;
    } else {
      void* data = nullptr;
      DWORD64 frame = 0;
      RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, pc, entry, &ctx, &data, &frame, nullptr);
    }
  }
  detail::note_fault(chain, at);
}

void view(bool compute, u32 slot, u64 address, bool sizeless) noexcept {
  if (!observing()) return;
  detail::note_view(title_chain(), compute, slot, address, sizeless);
}

Chain title_chain() noexcept { return detail::chain_within(16); }

std::string chain_text(const Chain& chain) {
  std::string out;
  for (const u64 f : chain) {
    if (f == 0) break;
    if (!out.empty()) out += " < ";
    out += std::format("{:#x}", f);
  }
  return out;
}

usize module_of(usize address) noexcept {
  HMODULE module = nullptr;
  GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                     reinterpret_cast<LPCWSTR>(address), &module);
  return reinterpret_cast<usize>(module);
}

void report() {
  for (const std::string& line : detail::report_lines()) log_text(Level::Debug, kModule, line);
}

}  // namespace larp::gpu::writers
