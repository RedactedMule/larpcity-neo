// refdiff gpu-draw-entries <n>: draw.rs's entries of a table's list made at
// a bind (gpu/draw_entries.h, gpu-draw-7a) against the Rust's lines
// (refdiff-rs src/gpu_draw_entries.rs: list_entry, view_entry, twin_entry,
// null_constants, single verbatim). Both sides run the same stand-ins, each
// saying what it is asked: staged_record " sr", quick " qk", numbered " nb",
// Seen's named test/set " nt"/" ns", ready " rd", made_ready " mr", take
// " tk", is_texture_view " it", readable " rb", descriptor::view " vw",
// table_constants " tc", the host heap's title_null " nl", dynamic " dy",
// make_null_for " mn", make_held " mh", raw_at " ra", null_raw_at " nr",
// tablefill::add " +", halves::add " h", the warning once " once". Their
// answers are the call's world, drawn before each call.
// A case: Seen's named bits, the free dynamic slots, then 1-8 calls (heap 1
// or 2) of list_entry, view_entry, twin_entry, null_constants or single.
// After each its answer; after the case the singles, the dynamic slots
// taken, the list views (sorted), the held resources, the named bits.
// Never two draws in one expression.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/gpu/draw.h"
#include "larp/gpu/draw_entries.h"

using namespace larp;
namespace dr = larp::gpu::draw;
using Kind = larp::gpu::descriptor::stage::Got::Kind;

namespace {

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

constexpr u64 kBase = 0x7000'0000;
std::string g_said;

// The stand-in view: constant (address, size), shader (k), unordered (k).
struct V {
  char kind = 'S';
  u64 a = 0;
  u32 s = 0;
};
std::string vc(const V& v) {
  if (v.kind == 'C') return std::format("C{:x}.{}", v.a, v.s);
  return std::format("{}{}", v.kind, v.a);
}

// The world of one call.
struct W {
  bool rec = false;
  bool quick = false;
  u32 qidx = 0;
  bool qtex = false;
  bool qcar = false;
  u32 got = 0;
  u32 tidx = 0;
  bool tmade = false;
  u32 tfound = 0;
  std::optional<V> view;
  u32 tc = 0;
  u32 tcu = 0;
  u64 tcb = 0;
  u64 tco = 0;
  u32 rdbl = 0;
  u32 rsalt = 0;
  u32 hsalt = 0;
  u32 free = 0;
  u32 next = 0;
} g_w;

char kc(dr::ViewKind k) {
  switch (k) {
    case dr::ViewKind::Srv: return 's';
    case dr::ViewKind::Uav: return 'u';
    case dr::ViewKind::Cbv: return 'c';
    default: return 'p';
  }
}

std::string sc(const dr::Steady& s) {
  switch (s.kind) {
    case dr::Steady::Kind::Read: return "r";
    case dr::Steady::Kind::Any: return "a";
    case dr::Steady::Kind::Held: return std::format("h{}", s.writes ? 1 : 0);
    case dr::Steady::Kind::Object: return "o";
    default: return "t";
  }
}

struct Record {
  u64 k = 0;
};
struct Quick {
  u32 index = 0;
  bool texture = false;
  bool carried = false;
};
struct Taken {
  bool made = false;
  u32 found = 0;
  u32 idx = 0;
  V v;
  [[nodiscard]] u32 index() const { return idx; }
  [[nodiscard]] const V& view() const { return v; }
};
struct Got {
  Kind kind = Kind::Gone;
  std::optional<Taken> taken;
  std::optional<V> view;
};
struct Placed {
  dr::Constants::Kind kind = dr::Constants::Kind::At;
  u32 units = 0;
  u64 buffer = 0;
  u64 offset = 0;
};

struct Named {
  u64 bits = 0;
  bool test(usize n) const {
    g_said += std::format(" nt{}", n);
    return ((bits >> n) & 1) != 0;
  }
  void set(usize n) {
    g_said += std::format(" ns{}", n);
    bits |= u64{1} << n;
  }
};
struct Seen {
  Named named;
  std::vector<std::pair<usize, dr::Steady>> made;
  std::optional<dr::Lasts> ready(const dr::HostList*, usize n, dr::ViewKind kind, bool texture) {
    g_said += std::format(" rd{}{}{}", n, kc(kind), texture ? 1 : 0);
    for (auto it = made.rbegin(); it != made.rend(); ++it) {
      if (it->first == n) return it->second.lasts();
    }
    switch ((static_cast<u32>(n) + g_w.rsalt) % 5) {
      case 0: return dr::Lasts::Counts;
      case 1: return dr::Lasts::Opening;
      case 2: return dr::Lasts::List;
      default: return std::nullopt;
    }
  }
  void made_ready(const dr::HostList*, usize n, dr::Steady steady) {
    g_said += std::format(" mr{}{}", n, sc(steady));
    made.emplace_back(n, steady);
  }
};

struct St {
  Seen seen;
  std::pair<usize, std::vector<u32>> singles;
  std::vector<std::tuple<usize, u32, u32>> dynamic;
  dr::ListViews list_views;
  std::vector<u64> held;
};

struct A {
  St* st = nullptr;
  usize heap_key = 0;

  std::optional<u32> dynamic(u32 n) const {
    g_said += std::format(" dy{}", n);
    if (g_w.free < n) return std::nullopt;
    const u32 first = g_w.next;
    g_w.next += n;
    g_w.free -= n;
    return first;
  }
  std::optional<u32> single() const { return dr::single_by(*this, st->singles, st->dynamic, heap_key); }
  std::optional<u32> null_constants() const { return dr::null_constants_by(*this, st->list_views, heap_key); }
  static void null_raw_at(u32 index) { g_said += std::format(" nr{}", index); }
  static u32 title_null() {
    g_said += " nl";
    return 0x3ff;
  }
  static std::optional<Record> staged_record(u64 h) {
    const u64 k = (h - kBase) / 32;
    g_said += std::format(" sr{}", k);
    if (!g_w.rec) return std::nullopt;
    return Record{k};
  }
  static std::optional<Quick> quick(const Record& r) {
    g_said += std::format(" qk{}", r.k);
    if (!g_w.quick) return std::nullopt;
    return Quick{g_w.qidx, g_w.qtex, g_w.qcar};
  }
  static std::optional<usize> numbered(u32 word) {
    g_said += std::format(" nb{:x}", word);
    if (word % 7 == 3) return std::nullopt;
    return static_cast<usize>(word & 0x3f);
  }
  static Got take(const Record& r) {
    g_said += std::format(" tk{}", r.k);
    const V v = g_w.view.value_or(V{'S', r.k, 0});
    Got g;
    switch (g_w.got) {
      case 0:
        g.kind = Kind::Staged;
        g.taken = Taken{g_w.tmade, g_w.tfound, g_w.tidx, v};
        break;
      case 1: g.kind = Kind::Direct; g.view = v; break;
      case 2: g.kind = Kind::Other; g.view = v; break;
      case 3: g.kind = Kind::Refused; g.view = v; break;
      default: g.kind = Kind::Gone; break;
    }
    return g;
  }
  static bool is_texture_view(const V& v) {
    g_said += std::format(" it{}", vc(v));
    return v.kind == 'S' && v.a % 2 == 1;
  }
  static std::optional<dr::Steady> answer() {
    switch (g_w.rdbl) {
      case 0: return std::nullopt;
      case 1: return dr::Steady{dr::Steady::Kind::Read, false};
      case 2: return dr::Steady{dr::Steady::Kind::Any, false};
      case 3: return dr::Steady{dr::Steady::Kind::Held, true};
      case 4: return dr::Steady{dr::Steady::Kind::Object, false};
      default: return dr::Steady{dr::Steady::Kind::Texture, false};
    }
  }
  static std::optional<dr::Steady> readable(dr::ViewKind kind, const V& v) {
    g_said += std::format(" rb{}{}:-", kc(kind), vc(v));
    return answer();
  }
  static std::optional<dr::Steady> readable_taken(dr::ViewKind kind, const Taken& t) {
    g_said += std::format(" rb{}{}:{}", kc(kind), vc(t.view()), t.index());
    return answer();
  }
  static void make_null_for(u32 index, const V& v) { g_said += std::format(" mn{}:{}", index, vc(v)); }
  void make_held(u32 index, const V& v) const {
    g_said += std::format(" mh{}:{}", index, vc(v));
    if ((index + g_w.hsalt) % 3 != 0) st->held.push_back(0x8000 + u64{index});
  }
  static std::optional<V> view(u64 h) {
    g_said += std::format(" vw{}", (h - kBase) / 32);
    return g_w.view;
  }
  static std::optional<std::pair<u64, u32>> constant(const V& v) {
    if (v.kind != 'C') return std::nullopt;
    return std::pair<u64, u32>{v.a, v.s};
  }
  static std::optional<Placed> table_constants(u64 address, u32 size) {
    g_said += std::format(" tc{:x}.{}", address, size);
    switch (g_w.tc) {
      case 0: return std::nullopt;
      case 1: return Placed{dr::Constants::Kind::InHeap, g_w.tcu, 0, 0};
      default: return Placed{dr::Constants::Kind::At, 0, g_w.tcb, g_w.tco};
    }
  }
  static void raw_at(u32 index, u64 buffer, u64 offset, u64 len) {
    g_said += std::format(" ra{}:{:x}+{}+{}", index, buffer, offset, len);
  }
  static void add(u32 counter, u64 by) { g_said += std::format(" +{}:{}", counter, by); }
  static void halves_add(u32 counter, u64 by) { g_said += std::format(" h{}:{}", counter, by); }
  static void no_view() { g_said += " once"; }
};

dr::ViewKind kind_of(u32 n) {
  switch (n) {
    case 0: return dr::ViewKind::Srv;
    case 1: return dr::ViewKind::Uav;
    case 2: return dr::ViewKind::Cbv;
    default: return dr::ViewKind::Sampler;
  }
}

std::string opt(std::optional<u32> v) { return v ? std::format("{:x}", *v) : std::string("-"); }

void one_case(Mix& m) {
  const u64 a = m.next();
  const u64 b = m.next();
  const u32 nm = m.below(3);
  St st;
  st.seen.named.bits = nm == 0 ? (a & b) : nm == 1 ? (a | b) : 0;
  const u32 free = m.below(40);
  const u32 next = 100 + 16 * m.below(50);
  g_w.free = free;
  g_w.next = next;
  const u32 calls = 1 + m.below(8);
  for (u32 c = 0; c < calls; ++c) {
    const usize heap_key = 1 + m.below(2);
    const u32 op = m.below(12);
    const u32 k = m.below(64);
    const u32 t = m.below(8);
    const u32 sh = m.below(4);
    const u32 kd = m.below(4);
    const u32 rd = m.below(3);
    const u32 kcode = m.below(6);
    const u32 kw = m.below(256);
    const u32 rec = m.below(5);
    const u32 qc = m.below(4);
    const u32 qidx = 0x100 + m.below(80);
    const u32 qtex = m.below(2);
    const u32 qcar = m.below(2);
    const u32 got = m.below(5);
    const u32 tidx = 0x100 + m.below(80);
    const u32 tmade = m.below(2);
    const u32 tfound = m.below(3);
    const u32 vcode = m.below(7);
    const u32 va = m.below(1024);
    const u32 vs = m.below(20);
    const u32 vk = m.below(64);
    const u32 tc = m.below(4);
    const u32 rdbl = m.below(6);
    const u32 rsalt = m.below(5);
    const u32 hsalt = m.below(3);
    const u32 refill = m.below(6);
    std::optional<V> view;
    switch (vcode) {
      case 0: break;
      case 1: view = V{'C', 0, 16 + 16 * vs}; break;
      case 2: view = V{'C', 0x10000 + 16 * u64{va}, 0}; break;
      case 3:
      case 4: view = V{'C', 0x10000 + 16 * u64{va}, 4 + 28 * vs}; break;
      case 5: view = V{'S', vk, 0}; break;
      default: view = V{'U', vk, 0}; break;
    }
    g_w.rec = rec != 0;
    g_w.quick = qc != 0;
    g_w.qidx = qidx;
    g_w.qtex = qtex != 0;
    g_w.qcar = qcar != 0;
    g_w.got = got;
    g_w.tidx = tidx;
    g_w.tmade = tmade != 0;
    g_w.tfound = tfound;
    g_w.view = view;
    g_w.tc = tc;
    g_w.tcu = va & 0xfff;
    g_w.tcb = 0xb00 + u64{vk};
    g_w.tco = 256 * u64{vs};
    g_w.rdbl = rdbl;
    g_w.rsalt = rsalt;
    g_w.hsalt = hsalt;
    if (refill == 0) g_w.free += 17;
    const u64 handle = kBase + 32 * u64{k};
    const std::optional<u32> title = t != 0 ? std::optional<u32>(200 + t) : std::nullopt;
    const dr::ViewKind kind = kind_of(kd);
    std::optional<std::pair<dr::Own, u32>> kept;
    if (kcode == 0) kept = std::pair{dr::Own::View, 0x2000 + kw};
    if (kcode == 1) kept = std::pair{dr::Own::Refused, 0x2000 + kw};
    if (kcode == 2) kept = std::pair{dr::Own::Place, 0x2000 + kw};
    g_said += std::format(" |{}h{}", op, heap_key);
    A ask{&st, heap_key};
    switch (op) {
      case 7: {
        const std::optional<u32> r = dr::view_entry_by(ask, handle, kind);
        g_said += std::format(" ={}", opt(r));
        break;
      }
      case 8: {
        const V v = view.value_or(V{'S', vk, 0});
        const V twin{'U', u64{vk} + 100, 0};
        const std::optional<u32> r = dr::twin_entry_by(ask, v, twin, kind);
        g_said += std::format(" ={}", opt(r));
        break;
      }
      case 9: {
        const std::optional<u32> r = ask.null_constants();
        g_said += std::format(" ={}", opt(r));
        break;
      }
      case 10: {
        const std::optional<u32> r = ask.single();
        g_said += std::format(" ={}", opt(r));
        break;
      }
      default: {
        const std::optional<dr::Entry> r =
            dr::list_entry_by(ask, st.seen, nullptr, title, sh != 0, handle, kind, rd != 0, kept);
        if (r) {
          g_said += std::format(" ={:x}.{}{}{}", r->word, r->owed ? 1 : 0, static_cast<u32>(r->lasts),
                                static_cast<u32>(r->own));
        } else {
          g_said += " =-";
        }
        break;
      }
    }
  }
  std::string s = std::format(" S{}[", st.singles.first);
  for (const u32 i : st.singles.second) s += std::format("{},", i);
  s += "] D[";
  for (const auto& [h, f, n] : st.dynamic) s += std::format("{}.{}.{},", h, f, n);
  s += "] V[";
  std::vector<std::tuple<u64, u64, u32>> views;
  st.list_views.for_each([&](const auto& key, u32 v) { views.emplace_back(key.first, key.second, v); });
  std::sort(views.begin(), views.end());
  for (const auto& [h, ch, v] : views) s += std::format("{}.{}:{},", h, ch, v);
  s += "] H[";
  for (const u64 h : st.held) s += std::format("{:x},", h);
  s += std::format("] N{:x} R{}", st.seen.named.bits, st.seen.made.size());
  g_said += s;
}

}  // namespace

int gpu_draw_entries_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-draw-entries") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  Mix m{0x7a3e'51c9};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case(m);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  return 0;
}
