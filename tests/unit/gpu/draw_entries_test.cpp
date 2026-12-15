// draw.rs's entries of a table's list made at a bind (gpu/draw_entries.h,
// gpu-draw-7a): single's slots taken sixteen at a time and given back in
// order, one at a time where sixteen are not free, a fresh run at another
// heap; null_constants kept; list_entry's null slot, a view made at a single
// slot, a kept word, a constant view's place in the heap. Through the
// templates with a stand-in of what they ask. The refdiff mode
// gpu-draw-entries runs them against the Rust's lines.
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw_entries.h"

using namespace larp;
namespace dr = larp::gpu::draw;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

using Kind = larp::gpu::descriptor::stage::Got::Kind;

struct V {
  bool constant = false;
  u64 address = 0;
  u32 size = 0;
};
struct Taken {
  u32 index() const { return 0; }
  const V& view() const { return v; }
  V v;
};
struct Got {
  Kind kind = Kind::Gone;
  std::optional<Taken> taken;
  std::optional<V> view;
};
struct Placed {
  dr::Constants::Kind kind = dr::Constants::Kind::InHeap;
  u32 units = 0;
  int buffer = 0;
  u64 offset = 0;
};
struct Q {
  u32 index = 0;
  bool texture = false;
};
struct Named {
  bool test(usize) const { return false; }
  void set(usize) {}
};
struct Seen {
  Named named;
  std::optional<dr::Lasts> ready(const dr::HostList*, usize, dr::ViewKind, bool) { return std::nullopt; }
  void made_ready(const dr::HostList*, usize, dr::Steady) {}
};

struct Fake {
  u32 free = 20;
  u32 next = 100;
  std::pair<usize, std::vector<u32>> singles;
  std::vector<std::tuple<usize, u32, u32>> dynamic_taken;
  dr::ListViews list_views;
  std::optional<V> the_view;
  std::vector<u32> held;
  usize heap_key = 1;
  int nulls = 0;

  std::optional<u32> dynamic(u32 n) {
    if (free < n) return std::nullopt;
    free -= n;
    const u32 first = next;
    next += n;
    return first;
  }
  std::optional<u32> single() { return dr::single_by(*this, singles, dynamic_taken, heap_key); }
  std::optional<u32> null_constants() { return dr::null_constants_by(*this, list_views, heap_key); }
  void null_raw_at(u32) { ++nulls; }
  static u32 title_null() { return 0x3ff; }
  static std::optional<int> staged_record(u64) { return std::nullopt; }
  static std::optional<Q> quick(int) { return std::nullopt; }
  static std::optional<usize> numbered(u32) { return std::nullopt; }
  static Got take(int) { return {}; }
  static bool is_texture_view(const V&) { return false; }
  static std::optional<dr::Steady> readable(dr::ViewKind, const V&) { return dr::Steady{}; }
  static std::optional<dr::Steady> readable_taken(dr::ViewKind, const Taken&) { return dr::Steady{}; }
  static void make_null_for(u32, const V&) {}
  void make_held(u32 index, const V&) { held.push_back(index); }
  std::optional<V> view(u64) const { return the_view; }
  static std::optional<std::pair<u64, u32>> constant(const V& v) {
    if (!v.constant) return std::nullopt;
    return std::pair<u64, u32>{v.address, v.size};
  }
  static std::optional<Placed> table_constants(u64 address, u32) {
    return Placed{dr::Constants::Kind::InHeap, static_cast<u32>(address / 16), 0, 0};
  }
  static void raw_at(u32, int, u64, u64) {}
  static void no_view() {}
};

}  // namespace

TEST(draw_entries_single) {
  Fake f;
  CK(f.single() == 100u);
  CK(f.single() == 101u);
  CK(f.singles.second.size() == 14u);
  CK(f.dynamic_taken.size() == 1u && std::get<2>(f.dynamic_taken[0]) == 16u);
  // Another heap: a fresh run; only 4 free: one at a time.
  f.heap_key = 2;
  CK(f.single() == 116u);
  CK(std::get<2>(f.dynamic_taken[1]) == 1u);
  CK(f.singles.first == 2u && f.singles.second.empty());
  f.free = 0;
  CK(!f.single().has_value());
  f.free = 1;
  CK(f.null_constants() == 117u);
  CK(f.null_constants() == 117u);
  CK(f.nulls == 1);
}

TEST(draw_entries_list_entry) {
  Fake f;
  Seen seen;
  // Past the heap's end: the null slot.
  auto e = dr::list_entry_by(f, seen, nullptr, std::nullopt, true, 0, dr::ViewKind::Srv, true, std::nullopt);
  CK(e && e->word == 0x3ffu && e->own == dr::Own::None && e->lasts == dr::Lasts::List);
  // A view made at a single slot, held.
  f.the_view = V{};
  e = dr::list_entry_by(f, seen, nullptr, 3u, true, 0, dr::ViewKind::Srv, true, std::nullopt);
  CK(e && e->word == 100u && e->own == dr::Own::View && !e->owed && f.held.size() == 1u);
  // Kept: the same word, nothing made.
  e = dr::list_entry_by(f, seen, nullptr, 3u, true, 0, dr::ViewKind::Srv, false,
                        std::pair{dr::Own::View, 0x55u});
  CK(e && e->word == 0x55u && e->owed && f.held.size() == 1u);
  // A constant view's place in the heap.
  f.the_view = V{true, 0x40, 64};
  e = dr::list_entry_by(f, seen, nullptr, 3u, true, 0, dr::ViewKind::Cbv, true, std::nullopt);
  CK(e && e->word == (larp::shader::emit::shader::kConstantsInHeap | 4u) && e->own == dr::Own::Place);
  // The null constant view: the raw view of zeros.
  f.the_view = V{true, 0, 64};
  e = dr::list_entry_by(f, seen, nullptr, 3u, true, 0, dr::ViewKind::Cbv, true, std::nullopt);
  CK(e && e->word == 101u && f.nulls == 1);
}
