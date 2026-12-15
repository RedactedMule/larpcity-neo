// draw.rs's views made ready before a draw (gpu/draw_ready.h, gpu-draw-5b):
// readable's answers for buffer and texture views, half_twins' entries and
// bytes_word's word, through the templates with a stand-in of what they ask.
// The refdiff mode gpu-draw-ready runs them against the Rust's lines.
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "check.h"
#include "larp/gpu/draw_ready.h"
#include "larp/gpu/shadow_copy.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace de = larp::gpu::descriptor;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

// A copy: (only held, writes stay, uploaded); a texture's host copy: its flags.
struct Copy {
  bool held = false;
  bool stay = false;
  bool up = false;
};
struct Side {
  bool cast = false;
  std::shared_ptr<u32> copy;
  std::shared_ptr<int> twin;
  std::optional<usize> alias;
};
struct Kept {
  std::optional<de::View> placed;
  Side side;
};

struct Fake {
  std::string said;
  std::optional<std::tuple<Copy, u64, u64>> buffer;
  Side texture;
  std::optional<de::View> placed;

  std::optional<de::View> placed_texture(const de::View&) { return placed; }
  std::optional<std::tuple<Copy, u64, u64>> buffer_copy(const de::View&) { return buffer; }
  void used_again(const Copy&) { said += " again"; }
  bool writes_stay(const Copy& c) { return c.stay; }
  bool only_held(const Copy& c) { return c.held; }
  bool uploaded(const Copy& c) { return c.up; }
  bool owned_use(const Copy&, const dr::HostList*, u64, u64 l) { said += " owned" + std::to_string(l); return true; }
  void refresh(const Copy&, const dr::HostList*, u64, u64 l) { said += " refresh" + std::to_string(l); }
  void gpu_writes(const Copy&, const dr::HostList*, u64, u64) { said += " writes"; }
  Side side(const de::View&, bool) { return texture; }
  u32 flags(const std::shared_ptr<u32>& c) { return *c; }
  bool alias(const dr::HostList*, usize, usize) { said += " alias"; return true; }
  void uses(const dr::HostList*, usize r, const std::shared_ptr<u32>&, u32 s) {
    said += " uses" + std::to_string(r) + ":" + std::to_string(s);
  }
  void holds_twin(const dr::HostList*, const std::shared_ptr<int>&) { said += " twin"; }
  // half_twins, bytes_word
  bool in_heap(u64 h) { return h < 0x1000; }
  std::optional<de::View> staged_view(u64 h) {
    if (h % 64 == 0) return de::View{de::Shader{h, std::nullopt}};
    return std::nullopt;
  }
  std::optional<de::View> view(u64 h) { return de::View{de::Unordered{h, 0, std::nullopt}}; }
  std::optional<de::View> looked(const de::View* v) {
    if (v == nullptr || !std::holds_alternative<de::Shader>(*v)) return std::nullopt;
    return de::View{de::Shader{1, std::nullopt}};
  }
  std::optional<std::pair<u64, u32>> carried_bytes(u64 h) {
    return h == 7 ? std::nullopt : std::optional<std::pair<u64, u32>>({h * 16, 32});
  }
  std::optional<u32> heap_view(u64 at, u32) { return at == 32 ? std::nullopt : std::optional<u32>(u32(at / 16)); }
  std::optional<Copy> copy_holding(u64 at, u64) { return at == 48 ? std::nullopt : std::optional<Copy>(Copy{}); }
  void refresh(const std::optional<Copy>&, const dr::HostList*, u64, u64 l) { said += " fed" + std::to_string(l); }
};

const dr::HostList* const kList = nullptr;
using Ans = std::optional<std::tuple<Copy, u64, u64>>;

}  // namespace

TEST(draw_ready_shadow_borrows_until_first_hold_and_reuses_the_owner) {
  using dr::detail::BindShadow;
  std::shared_ptr<const void> source;
  CK(!BindShadow(nullptr) && !BindShadow(&source));
  const auto make_copy = [](u64 at) {
    auto copy = std::make_shared<gpu::shadow::Shadow>();
    copy->start = at;
    return copy;
  };
  source = make_copy(0x20000);
  std::weak_ptr<const void> lifetime = source;
  {
    BindShadow borrowed(&source);
    CK(borrowed && borrowed->start == 0x20000 && source.use_count() == 1);
    const auto& first = borrowed.materialize();
    CK(first.get() == source.get() && source.use_count() == 2);
    source.reset();
    CK(&borrowed.materialize() == &first && first.use_count() == 1);
    CK(borrowed.get() == first.get());
  }
  CK(lifetime.expired());

  // The non-staged fallback owns its answer even after the lookup goes
  // out of scope. Neither a refresh nor a second use needs another owner.
  source = make_copy(0x30000);
  lifetime = source;
  {
    BindShadow owned(std::move(source));
    CK(!source && owned && owned->start == 0x30000);
    const auto& first = owned.materialize();
    const auto& second = owned.materialize();
    CK(&first == &second && first.use_count() == 1);
  }
  CK(lifetime.expired());
}

TEST(draw_ready_buffer_views) {
  dr::stores() = true;
  const de::View buf = de::View{de::Shader{5, std::array<u32, 10>{}}};
  Fake f;
  f.buffer = std::tuple<Copy, u64, u64>{Copy{false, false, false}, 0x100, 16};
  auto s = dr::readable_by(f, kList, dr::ViewKind::Srv, buf, static_cast<const Kept*>(nullptr), Ans{});
  CK(s && s->kind == dr::Steady::Kind::Read);
  // A refreshed copy through unordered access: declared at every use, written back.
  s = dr::readable_by(f, kList, dr::ViewKind::Uav, buf, static_cast<const Kept*>(nullptr), Ans{});
  CK(!s);
  CK(f.said == " refresh16 refresh16 writes");
  // A held copy: the fed heap's (writes stay), an upload's, any other.
  f.said.clear();
  Ans held = std::tuple<Copy, u64, u64>{Copy{true, true, false}, 0x100, 8};
  s = dr::readable_by(f, kList, dr::ViewKind::Uav, buf, static_cast<const Kept*>(nullptr), held);
  CK(s && s->kind == dr::Steady::Kind::Held && s->writes);
  held = std::tuple<Copy, u64, u64>{Copy{true, false, true}, 0x100, 8};
  s = dr::readable_by(f, kList, dr::ViewKind::Srv, buf, static_cast<const Kept*>(nullptr), held);
  CK(s && s->kind == dr::Steady::Kind::Object);
  CK(f.said == " again owned8 writes again owned8");
  // A shader that stores nothing: no writes back.
  dr::stores() = false;
  f.said.clear();
  (void)dr::readable_by(f, kList, dr::ViewKind::Uav, buf, static_cast<const Kept*>(nullptr), Ans{});
  CK(f.said == " refresh16");
  dr::stores() = true;
  // A view of nothing.
  s = dr::readable_by(f, kList, dr::ViewKind::Srv, de::View{de::Shader{0, std::nullopt}},
                      static_cast<const Kept*>(nullptr), Ans{});
  CK(s && s->kind == dr::Steady::Kind::Any);
}

TEST(draw_ready_texture_views) {
  dr::cast_use().clear();
  Fake f;
  f.texture.copy = std::make_shared<u32>(0);
  const de::View tex = de::View{de::Shader{9, std::nullopt}};
  auto s = dr::readable_by(f, kList, dr::ViewKind::Srv, tex, static_cast<const Kept*>(nullptr), Ans{});
  CK(s && s->kind == dr::Steady::Kind::Texture);
  // A depth texture is asked at every use; so is an alias's copy.
  *f.texture.copy = 2;
  CK(!dr::readable_by(f, kList, dr::ViewKind::Srv, tex, static_cast<const Kept*>(nullptr), Ans{}));
  *f.texture.copy = 0;
  f.texture.alias = 4;
  CK(!dr::readable_by(f, kList, dr::ViewKind::Srv, tex, static_cast<const Kept*>(nullptr), Ans{}));
  CK(f.said == " uses9:192 uses9:192 alias uses9:192");
  // Unordered: written (cast use), then read through a cast view: no read noted.
  f.said.clear();
  f.texture.alias.reset();
  (void)dr::readable_by(f, kList, dr::ViewKind::Uav, de::View{de::Unordered{9, 0, std::nullopt}},
                        static_cast<const Kept*>(nullptr), Ans{});
  f.texture.cast = true;
  (void)dr::readable_by(f, kList, dr::ViewKind::Srv, tex, static_cast<const Kept*>(nullptr), Ans{});
  f.texture.twin = std::make_shared<int>(1);
  (void)dr::readable_by(f, kList, dr::ViewKind::Uav, de::View{de::Unordered{3, 0, std::nullopt}},
                        static_cast<const Kept*>(nullptr), Ans{});
  CK(f.said == " uses9:8 uses3:8 twin");
  CK(dr::cast_use().written == std::vector<usize>{9});
  // A kept resolution: its side, no lookups.
  Kept k;
  k.side.copy = std::make_shared<u32>(0);
  f.said.clear();
  s = dr::readable_by(f, kList, dr::ViewKind::Srv, tex, &k, Ans{});
  CK(s && s->kind == dr::Steady::Kind::Texture);
  CK(f.said == " uses9:192");
  dr::cast_use().clear();
}

TEST(draw_ready_half_twins_bytes_word) {
  Fake f;
  const std::vector<u32> halves = {0, 3, 8 * 2, 8 * 64, 8 * 200};
  const auto t = dr::half_twins_by(f, 0, halves);
  // Entry 0 once (dwords 0 and 3), 2 and 64 (staged shader views); 200 lies past the heap.
  CK(t.size() == 3 && t[0].entry == 0 && t[1].entry == 2 && t[2].entry == 64);
  const auto t2 = dr::half_twins_by(f, 0x800, std::vector<u32>{8 * 2, 8 * 2});
  CK(t2.size() == 1 && t2[0].entry == 2);
  CK(dr::bytes_word_by(f, kList, 7, 0x8000'0000u) == std::nullopt);
  CK(dr::bytes_word_by(f, kList, 2, 0x8000'0000u) == std::nullopt);
  CK(dr::bytes_word_by(f, kList, 3, 0x8000'0000u) == std::nullopt);
  CK(dr::bytes_word_by(f, kList, 5, 0x8000'0000u) == 0x8000'0005u);
  CK(f.said == " fed32");
}
