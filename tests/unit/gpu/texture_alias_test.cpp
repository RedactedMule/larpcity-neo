// texture.rs's alias (gpu/texture.h, gpu-mods-a-4): the copy buffer made once per view and its commands in order,
// nothing recorded where the list neither first reads the view nor used the source another way since, the refusals
// (no host copy, parts that differ, layouts that differ), and the buffer let go of when the view is forgotten. The
// refdiff mode gpu-texture-alias runs alias against the Rust's lines.
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/texture.h"

using namespace larp;
namespace tx = larp::gpu::texture;
using larp::gpu::resource::ResourceDesc;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_did;
bool g_first = true, g_used = false, g_offset_differs = false;
u16 g_to_mips = 2;
u16 g_mips = 2, g_layers = 1;  // of every texture but the view's levels
u32 g_width = 64;

ID3D12Resource* res(usize n) { return reinterpret_cast<ID3D12Resource*>(n); }
usize id(ID3D12Resource* p) { return reinterpret_cast<usize>(p); }

tx::AliasCalls calls() {
  tx::AliasCalls c;
  c.host_resource = [](usize r) { return r == 99 ? nullptr : res(r); };
  c.host_present = [] { return true; };
  c.desc = [](ID3D12Resource* r) {
    ResourceDesc d{};
    d.dimension = 3;
    d.width = g_width;
    d.height = 32;
    d.depth_or_array_size = g_layers;
    d.mip_levels = id(r) == 1 ? g_to_mips : g_mips;
    d.format = static_cast<u32>(id(r));
    return d;
  };
  c.footprints = [](const ResourceDesc& d, u32 parts, tx::Footprint* rows, u64* bytes) {
    for (u32 i = 0; i < parts; ++i)
      rows[i] = tx::Footprint{u64{i} * 0x2000 + (g_offset_differs && d.format == 1 ? 0x100 : 0), d.format, 64, 32, 1, 256};
    *bytes = u64{parts} * 0x2000;
  };
  c.uav_buffer = [](u64) { return res(500); };
  c.let_go = [](ID3D12Resource* b) { g_did.push_back("rl" + std::to_string(id(b))); };
  c.name = [](ID3D12Resource*, const std::string& text) { g_did.push_back(text); };
  c.say = [](usize, usize, const ResourceDesc&, u32, const ResourceDesc&) { g_did.push_back("L"); };
  c.first_use = [](const gpu::list::HostList*, usize) { return g_first; };
  c.source_used = [](const gpu::list::HostList*, usize, u32 wanted) { return g_used && wanted == tx::kStateCopySource; };
  c.list_uses = [](const gpu::list::HostList*, usize r, u32 state) {
    g_did.push_back("lu" + std::to_string(r) + "." + std::to_string(state));
  };
  c.barrier = [](const gpu::list::HostList*, ID3D12Resource* b, u32 before, u32 after) {
    g_did.push_back("br" + std::to_string(id(b)) + "." + std::to_string(before) + "." + std::to_string(after));
  };
  c.copy = [](const gpu::list::HostList*, const tx::CopyPlace& dst, const tx::CopyPlace& src) {
    const auto side = [](const tx::CopyPlace& p) {
      return (p.placed ? "f" + std::to_string(p.at.offset) : "s" + std::to_string(p.index)) + "@" +
             std::to_string(id(p.resource));
    };
    g_did.push_back("ct" + side(dst) + "<" + side(src));
  };
  c.keep = [](const gpu::list::HostList*, ID3D12Resource* b) { g_did.push_back("kp" + std::to_string(id(b))); };
  return c;
}

}  // namespace

TEST(texture_alias_copies) {
  const tx::AliasCalls c = calls();
  tx::Held h;
  const auto* list = reinterpret_cast<const gpu::list::HostList*>(usize{0x10});
  g_did.clear();
  // View 1 placed in texture 2's memory: two levels through buffer 500.
  CK(tx::alias_with(c, h, list, 1, 2));
  CK((g_did == std::vector<std::string>{"alias copy 64x32 f2 to f1", "L", "lu1.1024", "br500.0.1024",
                                        "ctf0@500<s0@2", "ctf8192@500<s1@2", "br500.1024.2048", "cts0@1<f0@500",
                                        "cts1@1<f8192@500", "br500.2048.0", "kp500"}));
  CK(h.through.size() == 1 && h.through.at(1)->parts.size() == 2);
  // Not the first read, the source not used another way since: nothing recorded, the buffer as it was.
  g_did.clear();
  g_first = false;
  CK(tx::alias_with(c, h, list, 1, 2) && g_did.empty());
  // The source written since: copied again with the buffer made before.
  g_used = true;
  CK(tx::alias_with(c, h, list, 1, 2) && g_did.size() == 9 && g_did.front() == "lu1.1024");
  g_first = true;
  g_used = false;
  // Forgotten: the buffer let go of.
  g_did.clear();
  tx::forget_by(h, 1);
  CK((g_did == std::vector<std::string>{"rl500"}) && h.through.empty());
  // Refusals: no host copy; levels that differ; layouts that differ.
  CK(!tx::alias_with(c, h, list, 99, 2) && !tx::alias_with(c, h, list, 1, 99));
  g_to_mips = 3;
  CK(!tx::alias_with(c, h, list, 1, 2));
  g_to_mips = 2;
  g_offset_differs = true;
  CK(!tx::alias_with(c, h, list, 1, 2));
  g_offset_differs = false;
  CK(h.through.empty() && g_did.size() == 1);
}

// Layouts kept for textures that are others since are made again (upstream larp #1998).
TEST(texture_alias_layouts_follow_the_textures) {
  const tx::AliasCalls c = calls();
  tx::Held h;
  const auto* list = reinterpret_cast<const gpu::list::HostList*>(usize{0x10});
  const auto made = [] {
    usize n = 0;
    for (const std::string& s : g_did) n += s == "L" ? 1 : 0;
    return n;
  };
  const auto let_go = [] {
    usize n = 0;
    for (const std::string& s : g_did) n += s == "rl500" ? 1 : 0;
    return n;
  };
  g_first = true;
  g_did.clear();
  CK(tx::alias_with(c, h, list, 1, 2) && tx::alias_with(c, h, list, 1, 2) && made() == 1 && let_go() == 0);
  // The view read from another texture: one of another format.
  CK(tx::alias_with(c, h, list, 1, 3) && made() == 2 && let_go() == 1 && h.through.at(1)->written.format == 3);
  // Both of another width.
  g_width = 128;
  CK(tx::alias_with(c, h, list, 1, 3) && made() == 3 && let_go() == 2);
  // As many parts, split otherwise: one level of two layers for two levels of one.
  g_mips = g_to_mips = 1;
  g_layers = 2;
  CK(tx::alias_with(c, h, list, 1, 3) && made() == 4 && let_go() == 3 && h.through.at(1)->read.mip_levels == 1);
  CK(tx::alias_with(c, h, list, 1, 3) && made() == 4 && let_go() == 3);
  // No copy can be made between them now: the old layouts are not used.
  g_to_mips = 3;
  CK(!tx::alias_with(c, h, list, 1, 3) && let_go() == 4 && h.through.empty());
  g_mips = g_to_mips = 2;
  g_layers = 1;
  g_width = 64;
}

TEST(texture_alias_refreshes_a_replaced_layout_in_the_same_list) {
  const tx::AliasCalls c = calls();
  tx::Held h;
  const auto* list = reinterpret_cast<const gpu::list::HostList*>(usize{0x10});
  g_width = 64;
  g_first = true;
  g_used = false;
  g_did.clear();
  REQUIRE(tx::alias_with(c, h, list, 1, 2));
  auto prior = h.through.at(1);
  g_did.clear();
  g_first = false;
  g_width = 128;
  CK(tx::alias_with(c, h, list, 1, 2));
  CK(h.through.at(1) != prior && prior->read.width == 64 && h.through.at(1)->read.width == 128);
  CK(!g_did.empty() && g_did.back() == "kp500");
  g_did.clear();
  prior.reset();
  CK((g_did == std::vector<std::string>{"rl500"}));
  g_did.clear();
  CK(tx::alias_with(c, h, list, 1, 2) && g_did.empty());
  g_first = true;
  g_width = 64;
}
