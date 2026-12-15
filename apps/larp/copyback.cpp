// Port of apps/larp copyback.rs: the title's functions that make its CPU's
// view of a texture the card writes, replaced whole at their boundary, the
// title's lines in the title's order, with the texture's readback buffer of
// the layer's where the title took the texture's own memory
// (larp_gpu::copyback::buffers).
//
// On the console the card and the CPU share the texture's memory, and the
// title's readers read it in place two frames or more after the card wrote
// it. Here the card writes a host texture: what reaches the CPU is a copy
// into a readback buffer, so where the title asked for the texture's memory
// (`tex_cpu_address_of_q`) the functions below ask for the buffer, and the
// readers stand as they are:
// - `tex_rtgt_cpu_view_init_q`: an ocean region map's CPU view;
// - `tex_water_query_cpu_views_setup_q`: the query's views of the region
//   maps (its fallbacks when a view has no address);
// - `tex_water_uav_target_create_cpu_view_q`: a water set A or B target's
//   CPU pointer;
// - `tex_water_targets_a_clear_cpu_q`: set A's ten targets zeroed through
//   their pointers; replaced by nothing, a buffer is zeros until its first
//   copy;
// - `tex_water_query_item_create`: a water query item, whose target has its
//   buffer from its making;
// - the query step's one call of `tex_cpu_address_of_q`, retargeted.
//
// A readback item over a texture the card writes gets a block of the
// layer's (hooks.cpp `readback_dest`), which these replace around:
// - `gctx_copy_from_texture_memory_q`: the copy into the item's block is
//   recorded in the title's list where the title records its copy;
// - `tex_readback_item_free_copy_dest_q`: the block is given back.
//
// A buffer the layer cannot make is said and stops the process: there is no
// memory of the title's behind these addresses to fall back on. The Rust's
// diagnostics builds also judge the buffers the water's samplers and the
// query step read; those detours are not here.
#include <algorithm>
#include <atomic>
#include <cstdlib>

#include "hooks.h"
#include "larp/loader/crash.h"
#include "title.h"

namespace larp::app::title_hooks::copyback {

namespace {

using game::hooks::Function;
using layer::Case;
using title::address_of;
using title::fn;
using title::get;
using title::put;
using title::say;
using title::why;

// The layer could not give a texture or an item what the title reads: said
// in the log and the crash log (`abort` runs no handler that writes it), then
// the process stops.
[[noreturn]] void stop(std::string_view what, std::string_view reason) {
  const std::string text = std::format("copies back: {}: {}; stopping", what, reason);
  say(Level::Error, "{}", text);
  crash::log_crash(std::format("larp: {}", text));
  log_flush();
  std::abort();
}

// The table of the build and where the image is.
struct At {
  game::hooks::CopyBack c{};
  uptr base = 0;

  [[nodiscard]] uptr f(usize rva) const noexcept { return base + rva; }
  [[nodiscard]] uptr g(usize rva) const noexcept { return base + rva; }
  // `rva` is a title function of no argument / of this argument.
  u64 call0(usize rva) const { return fn<u64 (*)()>(f(rva))(); }
  u64 call1(usize rva, u64 a) const { return fn<u64 (*)(u64)>(f(rva))(a); }
  // `d3dx_format_bits_per_element_q(format) -> bits`.
  [[nodiscard]] u32 bits(u8 format) const { return static_cast<u32>(call1(c.calls.bits_per_element, format)); }
  // The calling thread's id as the title keeps it in its thread-local block
  // (set when its flag is 1), made at the first ask as the title makes it:
  // the flag set, then the title's function (the thread id).
  [[nodiscard]] u64 thread_id() const {
    const game::hooks::CopyBackGlobals& gl = c.globals;
    const uptr block = title_tls_block();
    if (get<u8>(block + gl.tls_thread_id_set) != 1) {
      put<u8>(block + gl.tls_thread_id_set, 1);
      const u64 id = call0(c.calls.thread_id);
      put<u64>(block + gl.tls_thread_id, id);
    }
    return get<u64>(block + gl.tls_thread_id);
  }
};

At g_at;

constexpr std::string_view case_name(Case which) noexcept {
  switch (which) {
    case Case::RegionMap: return "RegionMap";
    case Case::QueryTarget: return "QueryTarget";
    case Case::WaterTarget: return "WaterTarget";
    case Case::Item: return "Item";
    case Case::ReadMap: return "ReadMap";
  }
  return "?";
}

// The readback buffer of the texture whose resource object is `resource`,
// where the title asked `tex_cpu_address_of_q` for the texture's memory.
u64 buffer_of(uptr resource, Case which) {
  const layer::Address a = layer::copyback_texture_buffer(resource, which);
  if (!a.ok)
    stop(std::format("no readback buffer for a texture the CPU reads by address ({})", case_name(which)), a.why);
  return a.at;
}

// In place of `tex_rtgt_cpu_view_init_q(view, rtgt, _)`: the view of an
// ocean region map (rtgt +8 the texture, +0x12 its level << 1) is +0 the
// rtgt, +8 the texture's readback buffer, +0x10 bytes per texel, +0x14 and
// +0x18 the level's width and height. Only caller
// `tex_water_region_map_create_q`.
u64 view_init(u64 view, u64 rtgt, u64 /*c*/) {
  const At& t = g_at;
  const u64 id = t.thread_id();
  if (rtgt == 0 || id == ~u64{0}) return id;
  const uptr texture = get<uptr>(rtgt + 8);
  put<u64>(view, rtgt);
  put<u32>(view + 0x10, t.bits(get<u8>(texture + 0x3F)) >> 3);
  const u8 level = (get<u8>(rtgt + 0x12) >> 1) & 0xF;
  put<u32>(view + 0x14, std::max<u32>(u32{get<u16>(texture + 0x38)} >> level, 1));
  put<u32>(view + 0x18, std::max<u32>(u32{get<u16>(texture + 0x3A)} >> level, 1));
  const u64 address = buffer_of(get<uptr>(texture + 0x20), Case::RegionMap);
  put<u64>(view + 8, address);
  return address;
}

// In place of `tex_water_query_cpu_views_setup_q(query, slots, a, b, c)`:
// the three sampler views filled, then for each of the query's three views
// the current (slots +0x50) and previous (+0x68) region map views'
// addresses, sizes and layout, while every view has an address. A view with
// no address takes its texture's readback buffer, where the title took the
// texture's memory. Its one caller drops the result.
u64 views_setup(u64 query, u64 slots, float a, float b, float c) {
  const At& t = g_at;
  const game::hooks::CopyBackCalls& calls = t.c.calls;
  const game::hooks::CopyBackGlobals& g = t.c.globals;
  t.call0(calls.fill_watersystemheightmap);
  const bool first = get<u64>(t.g(g.views[0])) != 0;
  t.call0(calls.fill_heightmap_bc7);
  const bool both = get<u64>(t.g(g.views[1])) != 0 && first;
  t.call0(calls.fill_rgba8_256x128);
  put<u32>(query + 0xC, 3);
  bool ok = get<u64>(t.g(g.views[2])) != 0 && both;
  usize k = 0;
  for (;;) {
    if (!ok || get<u32>(slots + 8 + 16 * k) == 0) return 0;
    const uptr previous = get<uptr>(slots + 0x68 + 8 * k);
    const uptr current = get<uptr>(slots + 0x50 + 8 * k);
    if (current == 0 || previous == 0) return 0;
    const uptr at = query + 32 * k;
    uptr texture = get<uptr>(get<uptr>(current + 0x10) + 8);
    if (texture != 0) {
      put<u64>(at + 0x28, get<u64>(t.g(g.region_map_layout)));
      put<u64>(at + 0x20, u64{get<u16>(texture + 0x3A)} << 32 | u64{get<u16>(texture + 0x38)});
      u64 address = get<u64>(current + 0x18);
      if (address == 0) address = buffer_of(get<uptr>(texture + 0x20), Case::RegionMap);
      put<u64>(at + 0x18, address);
    }
    texture = get<uptr>(get<uptr>(previous + 0x10) + 8);
    u64 address = 0;
    if (texture == 0) {
      address = get<u64>(at + 0x78);
    } else {
      put<u64>(at + 0x88, get<u64>(t.g(g.region_map_layout)));
      put<u64>(at + 0x80, u64{get<u16>(texture + 0x3A)} << 32 | u64{get<u16>(texture + 0x38)});
      address = get<u64>(previous + 0x18);
      if (address == 0) address = buffer_of(get<uptr>(texture + 0x20), Case::RegionMap);
      put<u64>(at + 0x78, address);
    }
    ok = address != 0 && get<u64>(at + 0x18) != 0;
    ++k;
    if (k >= get<u32>(query + 0xC)) break;
  }
  if (ok) {
    put<float>(query + 4, a);
    put<float>(query + 8, b);
    put<float>(query, c);
    put<u64>(query + 0xD0, t.g(g.query_sampler));
    put<float>(query + 0xD8, get<float>(t.g(g.query_scale)));
  }
  return ok ? 1 : 0;
}

// In place of `tex_water_uav_target_create_cpu_view_q(object, format, width,
// height, cpu)`: the target made (`tex_water_uav_target_create_q(object,
// format, width, height, 0, cpu, 0)`), then, unless it has one, its CPU
// pointer (+0x10) is the texture's readback buffer. The result is dropped.
u64 target_create(u64 object, u64 format, u64 width, u64 height, u64 cpu) {
  const At& t = g_at;
  // The title's function of seven arguments, as the title passes them on
  // (the fifth a qword 0, the sixth the byte, the seventh a dword 0).
  fn<u64 (*)(u64, u64, u64, u64, u64, u64, u64)>(t.f(t.c.calls.uav_target_create))(object, format, width, height, 0,
                                                                                  cpu & 0xFF, 0);
  if (get<u64>(object + 0x10) != 0) return 0;
  if (t.thread_id() == ~u64{0}) return 0;
  const layer::Address a = water_target_buffer(get<uptr>(object), layer::copyback_texture_buffer);
  if (!a.ok)
    stop("no readback buffer for a texture the CPU reads by address (WaterTarget)",
         std::format("{} ({}x{}, format {:#x}, cpu {})", a.why, static_cast<u32>(width), static_cast<u32>(height),
                     static_cast<u32>(format), cpu & 0xFF));
  put<u64>(object + 0x10, a.at);
  return 0;
}

// In place of `tex_water_targets_a_clear_cpu_q()`: nothing. The title zeroes
// set A's ten targets through their CPU pointers once, when it has made
// them; those pointers are readback buffers, zeros until their first copy.
u64 targets_a_clear() { return 0; }

// In place of `tex_water_query_item_create(item, layout)`: the item's two
// fields and two plain buffers (+0, +0x18), its target
// (`tex_water_uav_target_create_square_q(item + 0x278, 0x32, 64, 0, 0)`) and
// the target's texture at +0x288, as the title makes them; and the texture's
// readback buffer, made here so that every dispatch into the target is
// followed by its copy: made at the step's first read, the buffer would hold
// zeros for that read, the dispatch it reads sent before the ask.
u64 query_item_create(u64 item, u64 layout) {
  const At& t = g_at;
  put<u32>(item + 0x38, 0);
  put<u32>(item + 0x30, 2);
  const auto buffer = fn<u64 (*)(u64, u64)>(t.f(t.c.calls.query_item_buffer));
  buffer(item, layout);
  buffer(item + 0x18, layout);
  fn<u64 (*)(u64, u64, u64, u64, u64)>(t.f(t.c.calls.uav_target_create_square))(item + 0x278, 0x32, 0x40, 0, 0);
  const uptr texture = get<uptr>(get<uptr>(item + 0x278) + 8);
  put<u64>(item + 0x288, texture);
  (void)buffer_of(get<uptr>(texture + 0x20), Case::QueryTarget);
  return texture;
}

// In place of the call of `tex_cpu_address_of_q(memory, resource)` in
// `tex_water_query_readback_step_q` (state 3): the query target's readback
// buffer, which the step reads right after.
u64 query_target(u64 /*memory*/, u64 resource) { return buffer_of(resource, Case::QueryTarget); }

// In place of `gctx_copy_from_texture_memory_q(context, item)`: nothing when
// the item has no copy destination (+0x50); else the context's list (begun
// if it has none), and in it the copy into the destination. A block of the
// layer's (an item over a texture the card writes) gets the copy of the
// item's level, rows in order at the item's pitch; any other destination,
// the title's copy of the texture's memory (`CopyMemoryToMemoryX`, list
// vt+0x1F0, of the texture's GPU address, item+0x24 bytes).
u64 copy_from_texture(u64 context, u64 item) {
  const At& t = g_at;
  const game::hooks::CopyBackGlobals& g = t.c.globals;
  u64 destination = get<u64>(item + 0x50);
  if (destination == 0) return 0;
  uptr list = get<uptr>(context + g.context_list);
  if (list == 0) {
    t.call1(t.c.calls.cmdlist_begin, context + g.context_begin);
    list = get<uptr>(context + g.context_list);
  }
  if (layer::copyback_item_copy(list, destination)) return 0;
  const u64 size = get<u32>(item + 0x24);
  const u64 source = t.call1(t.c.calls.gpu_address, get<u64>(item + 0x30));
  destination = get<u64>(item + 0x50);
  fn<u64 (*)(uptr, u64, u64, u64, u32)>(get<uptr>(get<uptr>(list) + 0x1F0))(list, destination, source, size, 0);
  return 0;
}

// In place of `tex_readback_item_free_copy_dest_q(item)`: the item's copy
// destination (+0x50), if any, freed and cleared; a block of the layer's
// goes back to it, any other to the title's allocator.
u64 free_copy_dest(u64 item) {
  const At& t = g_at;
  const u64 destination = get<u64>(item + 0x50);
  if (destination != 0) {
    if (!layer::copyback_item_free(destination)) t.call1(t.c.calls.free, destination);
    put<u64>(item + 0x50, 0);
  }
  return 0;
}

// Whether an item of a card-written texture was said.
std::atomic<bool> g_item_said{false};

}  // namespace

layer::Address water_target_buffer(uptr target, layer::Address (*lookup)(uptr, layer::Case)) {
  // A missing link is different from a non-null object refused by the layer.
  // Neither has a CPU address we can substitute for the readback buffer.
  if (target == 0) return {false, 0, "water target creation returned no target"};
  const uptr texture = get<uptr>(target + 8);
  if (texture == 0) return {false, 0, "the water target has no texture"};
  const uptr resource = get<uptr>(texture + 0x20);
  if (resource == 0) return {false, 0, "the water target texture has no resource object"};
  return lookup(resource, Case::WaterTarget);
}

bool card_written(uptr resource) { return layer::copyback_card_written(resource); }

// An item over a texture the card writes (its resource object `resource`),
// the title's `layout` object (the getter) made for the item's description
// in the plain layout. Its block of the item's level at the item's row
// pitch (+0x58), as large as the layout says the item is (layout vt+56), is
// the copy's destination (+0x50) and the CPU's source (+0x18); +0x24 the
// layout's size. The layout's offset of the element at (0, 1, 0) (vt+16)
// must be the pitch: said once if not. Returns the size.
u64 item_block(uptr item, uptr resource, uptr layout) {
  if (layout == 0)
    stop("no block for a readback item of a texture the card writes", "the title made no layout for its description");
  const uptr methods = get<uptr>(layout);
  const auto size = fn<u64 (*)(uptr)>(get<uptr>(methods + 56));
  const auto offset = fn<u64 (*)(uptr, u32, u32, u32, u32)>(get<uptr>(methods + 16));
  const u32 pitch = get<u32>(item + 0x58);
  const u64 layout_size = size(layout) & 0xFFFF'FFFF;
  const u64 row = offset(layout, 0, 1, 0, 0);
  if (row != pitch) {
    static std::atomic<bool> said{false};
    if (!said.exchange(true, std::memory_order_relaxed)) {
      say(Level::Warn,
          "copies back: a readback item's plain layout has rows {} bytes apart, its pitch is {}; its reader finds "
          "texels where the block does not hold them",
          row, pitch);
    }
  }
  const u32 level = get<u32>(item + 0x40);
  const u32 slice = get<u32>(item + 0x44);
  const u64 rows = get<u32>(item + 0x24);
  const u32 want = static_cast<u32>(std::max(layout_size, rows));
  const layer::Address block = layer::copyback_item_block(resource, level, slice, pitch, want);
  if (!block.ok) stop("no block for a readback item of a texture the card writes", block.why);
  put<u64>(item + 0x50, block.at);
  put<u64>(item + 0x18, block.at);
  put<u32>(item + 0x24, static_cast<u32>(layout_size));
  if (!g_item_said.exchange(true, std::memory_order_relaxed)) {
    say(Level::Debug,
        "copies back: the first readback item of a texture the card writes: {}x{} format {:#x} level {}, pitch {}, "
        "{} bytes, in a block of the layer's",
        get<u16>(item + 8), get<u16>(item + 0xA), get<u8>(item + 0xF), level, pitch, layout_size);
  }
  return layout_size;
}

// Replaces the functions above. All or none: every entry and the call site
// are compared before the first is written. The textures the card writes
// and the CPU reads by address are served only through their readback
// buffers, so a build with no table, or an image whose entries are not the
// code the table names, is an error that stops the run.
std::optional<std::string> install(std::string_view blake3_hex, uptr base) {
  const game::hooks::Hooks* const h = game::hooks::hooks(blake3_hex);
  if (h == nullptr || !h->copy_back) {
    return "no table of the copies back's functions for this build (copies back): the textures the card writes and "
           "the CPU reads by address are served only through their readback buffers";
  }
  const game::hooks::CopyBack& c = *h->copy_back;
  struct Replacement {
    const char* name;
    const Function* f;
    uptr hook;
  };
  const Replacement replacements[] = {
      {"tex_water_query_item_create", &c.query_item_create, address_of(&query_item_create)},
      {"tex_rtgt_cpu_view_init_q", &c.view_init, address_of(&view_init)},
      {"tex_water_query_cpu_views_setup_q", &c.views_setup, address_of(&views_setup)},
      {"tex_water_uav_target_create_cpu_view_q", &c.target_create, address_of(&target_create)},
      {"tex_water_targets_a_clear_cpu_q", &c.targets_a_clear, address_of(&targets_a_clear)},
      {"gctx_copy_from_texture_memory_q", &c.copy_from_texture, address_of(&copy_from_texture)},
      {"tex_readback_item_free_copy_dest_q", &c.free_copy_dest, address_of(&free_copy_dest)},
  };
  for (const Replacement& r : replacements) {
    if (!title::same(base, *r.f)) {
      return std::format(
          "{} at title+{:#x} is not the code the table names (copies back): the textures the card writes and the CPU "
          "reads by address are served only through their readback buffers",
          r.name, r.f->rva);
    }
  }
  const game::hooks::CallSite& site = c.query_read;
  if (!title::same(base + site.rva, site.bytes)) {
    return std::format(
        "the water query step's call of tex_cpu_address_of_q at title+{:#x} is not the code the table names (copies "
        "back)",
        site.rva);
  }
  g_at = At{.c = c, .base = base};
  if (const auto r = detour::call_site(base + site.rva, site.bytes, address_of(&query_target)); r) {
    say(Level::Debug,
        "hook: the water query step's call of tex_cpu_address_of_q at title+{:#x} calls the layer (copies back)",
        site.rva);
  } else {
    return std::format("the water query step's call at title+{:#x} not changed after it was compared: {}", site.rva,
                       why(r.error()));
  }
  for (const Replacement& r : replacements) {
    if (const auto done = title::replace_at(base, *r.f, r.hook); done) {
      say(Level::Debug, "hook: {} at title+{:#x} replaced (copies back)", r.name, r.f->rva);
    } else {
      return std::format(
          "{} at title+{:#x} not replaced after its entry was compared: {}; the copies back would be half replaced",
          r.name, r.f->rva, why(done.error()));
    }
  }
  return std::nullopt;
}

}  // namespace larp::app::title_hooks::copyback
