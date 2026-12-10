// larp_gpu shows.rs: what each host descriptor shows, and the descriptors
// that show an object the host destroyed (see shows.h).
#include "larp/gpu/shows.h"

#include <d3d12.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <format>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/present_hooks.h"

namespace larp::gpu::shows {
namespace {

constexpr std::string_view kModule = "larp_gpu::shows";

// The lines said of each kind.
constexpr u64 kSaidMost = 600;

struct Shown {
  usize object = 0;
  // The Rust's `&'static str`; stored by value here so a caller's text need
  // not outlive the call.
  std::string by;
  u64 frame = 0;
};

struct Stale {
  std::string shape;
  std::string by;
  std::array<u64, 2> frames{};
  bool said = false;
};

struct HeapInfo {
  usize cpu = 0;
  u32 step = 0;
  std::array<u32, 3> ends{};
};

struct Record {
  std::unordered_map<usize, Shown> shown;
  std::unordered_map<usize, u32> objects;
  std::unordered_map<usize, Stale> stale;
  std::vector<HeapInfo> heaps;
};

std::mutex g_mutex;
Record g_record;
std::atomic<usize> g_stale{0};
std::atomic<u64> g_n[4]{};
// The lines said at most (per kind); reset with the record so a long test
// process can assert later lines.
std::atomic<u64> g_known_gone{0};
std::atomic<u64> g_known_listed{0};

constexpr usize kNObjects = 0, kNSlots = 1, kNRewritten = 2, kNListed = 3;

std::string place(const Record& record, usize at) {
  for (const HeapInfo& heap : record.heaps) {
    if (at < heap.cpu) continue;
    const u64 index = (at - heap.cpu) / std::max<u64>(heap.step, 1);
    if (index >= heap.ends[2]) continue;
    const u32 i = static_cast<u32>(index);
    const char* region = i < heap.ends[0] ? "a title slot" : i < heap.ends[1] ? "a single slot of a list's" : "a staged view's slot";
    return std::format("slot {} ({})", i, region);
  }
  return std::format("a descriptor of another heap at {:#x}", at);
}

std::string shape_of(ID3D12Resource* object, usize raw) {
  const D3D12_RESOURCE_DESC d = object->GetDesc();
  return std::format("{}x{}x{} levels={} format={} flags={:#x} dimension={}, object {:#x}", d.Width, d.Height,
                     d.DepthOrArraySize, d.MipLevels, static_cast<u32>(d.Format), static_cast<u32>(d.Flags),
                     static_cast<u32>(d.Dimension), raw);
}

// The record of a write; `shape` is built only for an object's first
// descriptor, by `make_shape`.
template <class MakeShape>
void wrote_at(usize cpu, usize object, const char* what, u64 frame, MakeShape&& make_shape) {
  bool first = false;
  {
    const std::lock_guard lock(g_mutex);
    Record& r = g_record;
    if (r.stale.erase(cpu) != 0) {
      g_stale.store(r.stale.size(), std::memory_order_relaxed);
      g_n[kNRewritten].fetch_add(1, std::memory_order_relaxed);
    }
    std::optional<Shown> old;
    if (object == 0) {
      const auto at = r.shown.find(cpu);
      if (at != r.shown.end()) {
        old = at->second;
        r.shown.erase(at);
      }
    } else {
      const auto at = r.shown.find(cpu);
      if (at != r.shown.end()) {
        old = at->second;
        at->second = Shown{object, std::string(what != nullptr ? what : ""), frame};
      } else {
        r.shown.emplace(cpu, Shown{object, std::string(what != nullptr ? what : ""), frame});
      }
    }
    if (old && old->object == object) return;
    if (old) {
      const auto count = r.objects.find(old->object);
      if (count != r.objects.end()) count->second = count->second > 0 ? count->second - 1 : 0;
    }
    if (object == 0) return;
    const auto count = r.objects.find(object);
    if (count != r.objects.end()) {
      ++count->second;
    } else {
      r.objects.emplace(object, 1);
      first = true;
    }
  }
  // The object's first descriptor: its end is told from here on.
  if (first) {
    if (const auto watch = host::gone_hooks().watch_shown) watch(reinterpret_cast<ID3D12Resource*>(object), make_shape());
  }
}

void gone_at(usize object, std::string_view shape, u64 frame) {
  std::vector<std::string> said;
  usize n = 0;
  {
    const std::lock_guard lock(g_mutex);
    Record& r = g_record;
    const auto count = r.objects.find(object);
    if (count == r.objects.end()) return;
    const u32 shown = count->second;
    r.objects.erase(count);
    if (shown == 0) return;
    std::vector<usize> at;
    at.reserve(shown);
    for (const auto& [cpu, s] : r.shown)
      if (s.object == object) at.push_back(cpu);
    if (at.empty()) return;
    n = at.size();
    g_n[kNObjects].fetch_add(1, std::memory_order_relaxed);
    g_n[kNSlots].fetch_add(n, std::memory_order_relaxed);
    for (const usize cpu : at) {
      const Shown s = r.shown.at(cpu);
      r.shown.erase(cpu);
      said.push_back(std::format("{}, written {} in frame {}", place(r, cpu), s.by, s.frame));
      r.stale.insert_or_assign(cpu, Stale{std::string(shape), s.by, {s.frame, frame}, false});
    }
    g_stale.store(r.stale.size(), std::memory_order_relaxed);
  }
  if (g_known_gone.fetch_add(1, std::memory_order_relaxed) >= kSaidMost) return;
  std::string joined;
  for (usize i = 0; i < said.size() && i < 12; ++i) {
    if (i != 0) joined += "; ";
    joined += said[i];
  }
  log_text(Level::Error, kModule,
           std::format("descriptors of destroyed objects: the host destroyed {} in frame {} while {} descriptor(s) showed "
                       "it: {}",
                       shape, frame, n, joined));
}

}  // namespace

namespace detail {

void reset() {
  const std::lock_guard lock(g_mutex);
  g_record = Record{};
  g_stale.store(0, std::memory_order_relaxed);
  for (auto& n : g_n) n.store(0, std::memory_order_relaxed);
  g_known_gone.store(0, std::memory_order_relaxed);
  g_known_listed.store(0, std::memory_order_relaxed);
}

void wrote_at(usize cpu, usize object, std::string_view shape, const char* what, u64 frame) {
  const std::string stored(shape);
  shows::wrote_at(cpu, object, what, frame, [&] { return stored; });
}

void gone_at(usize object, std::string_view shape, u64 frame) { shows::gone_at(object, shape, frame); }

std::string line_text() {
  const std::array<u64, 4> n = {g_n[kNObjects].load(std::memory_order_relaxed), g_n[kNSlots].load(std::memory_order_relaxed),
                                g_n[kNRewritten].load(std::memory_order_relaxed),
                                g_n[kNListed].load(std::memory_order_relaxed)};
  if (n[kNObjects] == 0) return {};
  const std::lock_guard lock(g_mutex);
  const Record& r = g_record;
  std::map<std::pair<std::string, std::string>, u32> kinds;
  for (const auto& [cpu, s] : r.stale) {
    std::string where = place(r, cpu);
    std::string region = where;
    if (const usize open = where.find('('); open != std::string::npos) {
      region = where.substr(open + 1);
      if (!region.empty() && region.back() == ')') region.pop_back();
    }
    ++kinds[{region, s.by}];
  }
  std::string list;
  for (const auto& [key, count] : kinds) {
    if (!list.empty()) list += ", ";
    list += std::format("{} {} written {}", count, key.first, key.second);
  }
  return std::format(
      "  descriptors of destroyed objects (must be 0): since the start {} objects destroyed while {} descriptors showed "
      "them, {} of those written again since, {} binds whose list of slots named one; now {}: {}",
      n[kNObjects], n[kNSlots], n[kNRewritten], n[kNListed], r.stale.size(),
      kinds.empty() ? std::string("none") : list);
}

}  // namespace detail

void heap(usize cpu, u32 step, std::array<u32, 3> ends) {
  const std::lock_guard lock(g_mutex);
  Record& r = g_record;
  const u64 end = cpu + static_cast<u64>(step) * ends[2];
  for (auto at = r.shown.begin(); at != r.shown.end();) {
    if (at->first >= cpu && at->first < end) {
      const auto count = r.objects.find(at->second.object);
      if (count != r.objects.end() && count->second > 0) --count->second;
      at = r.shown.erase(at);
    } else {
      ++at;
    }
  }
  for (auto at = r.stale.begin(); at != r.stale.end();) {
    at = at->first >= cpu && at->first < end ? r.stale.erase(at) : std::next(at);
  }
  r.heaps.erase(std::remove_if(r.heaps.begin(), r.heaps.end(),
                               [&](const HeapInfo& h) { return h.cpu >= cpu && h.cpu < end; }),
                r.heaps.end());
  r.heaps.push_back(HeapInfo{cpu, step, ends});
  g_stale.store(r.stale.size(), std::memory_order_relaxed);
}

void wrote(usize cpu, ID3D12Resource* object, const char* what) {
  const usize raw = reinterpret_cast<usize>(object);
  shows::wrote_at(cpu, raw, what, frame::current(), [&] { return shape_of(object, raw); });
}

void gone(usize object, std::string_view shape) { gone_at(object, shape, frame::current()); }

bool stale_any() noexcept { return g_stale.load(std::memory_order_relaxed) != 0; }

void listed(std::span<const u32> words, const std::function<usize(u32)>& cpu_at,
            const std::function<std::string()>& program) {
  if (!stale_any()) return;
  const u64 frame = frame::current();
  std::vector<std::string> said;
  usize named = 0;
  {
    const std::lock_guard lock(g_mutex);
    Record& r = g_record;
    for (usize k = 0; k < words.size(); ++k) {
      const u32 word = words[k];
      if ((word & (1u << 31)) != 0) continue;
      const usize at = cpu_at(word);
      const auto found = r.stale.find(at);
      if (found == r.stale.end()) continue;
      ++named;
      if (found->second.said) continue;
      found->second.said = true;
      said.push_back(std::format("entry {}: {} shows {}, written {} in frame {}, destroyed in frame {}", k, place(r, at),
                                 found->second.shape, found->second.by, found->second.frames[0],
                                 found->second.frames[1]));
    }
  }
  if (named == 0) return;
  g_n[kNListed].fetch_add(1, std::memory_order_relaxed);
  if (said.empty() || g_known_listed.fetch_add(1, std::memory_order_relaxed) >= kSaidMost) return;
  std::string joined;
  for (usize i = 0; i < said.size(); ++i) {
    if (i != 0) joined += "; ";
    joined += said[i];
  }
  log_text(Level::Error, kModule,
           std::format("descriptors of destroyed objects: in frame {} a bind of program {} reads a list of slots that "
                       "names {} of them (each said at its first bind): {}",
                       frame, program(), named, joined));
}

void line() {
  const std::string text = detail::line_text();
  if (!text.empty()) log_text(Level::Debug, kModule, text);
}

void install() {
  present::PresentHooks p = present::present_hooks();
  p.shows_wrote = [](usize cpu, ID3D12Resource* resource, const char* what) { wrote(cpu, resource, what); };
  present::set_present_hooks(p);
}

}  // namespace larp::gpu::shows
