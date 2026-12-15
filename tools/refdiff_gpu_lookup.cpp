// `refdiff gpu-shadow-lookup <n>` (gpu-shadow's harness gpu_shadow_lookup.rs:
// shadow.rs's lookup of title buffers' copies, the makers, the windows outside
// buffers, the uploads of owned copies, let_go_idle and memory_line, as they
// stand, with staging.rs and the table). Per case the answers of host and of
// the modules the lookup reaches are drawn first; then 6 to 31 operations
// (register, objects, unregister, finds, let_go_idle, the uploads taken by a
// submission, closes, memory_line, near, trims) run, each printing what it
// was given and the trail of calls it made to the stand-ins, in order. The
// counts, the windows and the table end the line; then everything is let go
// and the copies still counted are printed. Host buffers are numbers from 1
// each case (GPU address: the number's 1 TiB); upload memory is real.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include "larp/gpu/bufobj.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"
#include "larp/gpu/shadow_table.h"
#include "larp/gpu/staging.h"

using namespace larp;

namespace {

namespace sh = larp::gpu::shadow;
namespace bo = larp::gpu::bufobj;
namespace st = larp::gpu::staging;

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

// The case's answers.
struct Cfg {
  bool card_ready = false, host_ram_ok = false, may_place = false, vram_tight = false;
  bool shared_ok = false, uav_ok = false, uav_heap_ok = false, owned_ok = false, mapped_ok = false;
  bool upload_ok = false, read_ok = false;
  u64 owned_mask = 0, taken_mask = 0, heap_mask = 0, long_ago_mask = 0;
  u32 references = 0;
  u64 idle_ms = 0, now_ms = 0, moment = 0;
  bool feed_on = false, feeding = false, feed_made = false, feed_fill = false, pool_buffer = false;
  bool pool_hold = false, slab_place = false, pieces = false, readback = false;
  u64 frame = 0, finished = 0;
};

Cfg g_cfg;
std::string g_log;
u64 g_next_buffer = 1;
u64 g_next_readback = 1;
std::vector<void*> g_blocks;
sh::ShadowRef g_fed;
sh::Registered g_class;
bool g_class_set = false;

// The changes told to descriptor::stage (by the table, the lookup and bufobj's leave) since the last logged
// call, oldest first: the Rust logs them where they are told; here they are fetched before the next entry.
u64 g_stage_seen = 0;
void stage_drain() {
  const u64 now = larp::gpu::descriptor::stage::seq();
  if (now == g_stage_seen) return;
  const auto told = larp::gpu::descriptor::stage::changes_in(g_stage_seen, now);
  g_stage_seen = now;
  if (!told) {
    g_log += " stage(lost)";
    return;
  }
  for (auto it = told->rbegin(); it != told->rend(); ++it)
    g_log += std::format(" stage({:x},{:x})", it->first, it->second);
}
template <class... A>
void lg(std::format_string<A...> f, A&&... a) {
  stage_drain();
  g_log += std::format(f, std::forward<A>(a)...);
}
bool bit(u64 mask, u64 at) { return ((mask >> ((at >> 20) & 7)) & 1) != 0; }
u64 hash(std::span<const u8> bytes) {
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  for (const u8 b : bytes) h = (h ^ b) * 0x100'0000'01b3ull;
  return h;
}
struct StandInBuffer {
  u64 n = 0;
  void* held = nullptr;
  ~StandInBuffer() {
    if (held != nullptr) (*static_cast<const sh::com::UnknownVtbl* const*>(held))->release(held);
  }
};
u64 num(const sh::HostRef& buffer) { return buffer ? std::static_pointer_cast<StandInBuffer>(buffer)->n : 0; }
sh::HostRef made(bool ok) {
  if (!ok) {
    lg("=-");
    return nullptr;
  }
  const u64 n = g_next_buffer++;
  lg("={}", n);
  auto b = std::make_shared<StandInBuffer>();
  b->n = n;
  return b;
}
u64 heap_num(const void* heap) { return static_cast<u64>(reinterpret_cast<uptr>(heap)); }

sh::LookupHooks lookup_hooks() {
  sh::LookupHooks h;
  h.shared_buffer = [](u64 size) {
    lg(" shared({:x})", size);
    return sh::Made{made(g_cfg.shared_ok), nullptr};
  };
  h.uav_buffer = [](u64 size) {
    lg(" uav({:x})", size);
    return made(g_cfg.uav_ok);
  };
  h.uav_buffer_in_heap = [](u64 size, u64 lead, sh::HostRef* heap) {
    lg(" uavh({:x},{:x})", size, lead);
    sh::HostRef b = made(g_cfg.uav_heap_ok);
    if (b) *heap = std::make_shared<u64>(5);
    return b;
  };
  h.owned_title_buffer = [](u64 size, void* heap, u64 offset) {
    lg(" otb({:x},{},{:x})", size, heap_num(heap), offset);
    return made(g_cfg.owned_ok);
  };
  h.card_mapped_buffer = [](u64 size) {
    lg(" mapped({:x})", size);
    return sh::Made{made(g_cfg.mapped_ok), nullptr};
  };
  h.card_ready = [] {
    lg(" ready");
    return g_cfg.card_ready;
  };
  h.host_ram_ok = [] {
    lg(" ram_ok");
    return g_cfg.host_ram_ok;
  };
  h.name = [](const sh::HostRef&, const std::string& text) { lg(" name({})", text); };
  h.gpu_address = [](const sh::HostRef& buffer) { return num(buffer) << 40; };
  h.note_used = [](std::atomic<u64>& used) {
    const u64 was = used.load(std::memory_order_relaxed);
    lg(" used({})", was);
    used.store(was + 1, std::memory_order_relaxed);
  };
  h.retire = [](sh::ShadowRef copy) { lg(" retire({})", num(copy->buffer)); };
  h.retire_release = [](usize bytes, sh::ShadowRef copy) { lg(" release({:x},{})", bytes, num(copy->buffer)); };
  h.references = [](const sh::HostRef& buffer) {
    lg(" refs({})", num(buffer));
    return g_cfg.references;
  };
  h.long_ago = [](u64 used, u64 limit_ms, u64 frames) {
    lg(" long_ago({},{},{})", used, limit_ms, frames);
    return ((g_cfg.long_ago_mask >> (used & 7)) & 1) != 0;
  };
  h.ram_idle_ms = [] {
    lg(" idle_ms");
    return g_cfg.idle_ms;
  };
  h.now_ms = [] {
    lg(" now");
    return g_cfg.now_ms;
  };
  h.private_resident = [](u64*) {
    lg(" resident");
    return u64{3} << 30;
  };
  h.submissions = [] {
    lg(" subs");
    return std::pair<u64, u64>{9, 7};
  };
  h.retired_waiting = [] {
    lg(" waiting");
    return u64{4};
  };
  h.trail = [](const std::string& text) { lg(" trail({})", text); };
  h.say = [](const std::string& text) { lg(" say({})", text); };
  h.read_title = [](u64 start, std::span<u8> into) {
    lg(" read({:x},{:x})", start, into.size());
    if (!g_cfg.read_ok) return false;
    for (usize i = 0; i < into.size(); ++i) into[i] = static_cast<u8>(static_cast<u8>(start + i) ^ 0x5a);
    return true;
  };
  h.pieces_holds = [](u64 address, u64 len) {
    const bool held = g_cfg.pieces && address >= 0x7000'0000;
    if (held) lg(" pieces({:x},{:x})", address, len);
    return held;
  };
  h.pieces_answer = [](u64 address) -> sh::ShadowRef {
    lg(" answer({:x})", address);
    return nullptr;
  };
  h.readback_of = [](usize start, usize len) -> std::shared_ptr<void> {
    lg(" rb_of({:x},{:x})", start, len);
    std::shared_ptr<u64> rb;
    if (g_cfg.readback) rb = std::make_shared<u64>(g_next_readback++);
    lg("={}", rb ? *rb : 0);
    return rb;
  };
  h.readback_copy_made = [](const std::shared_ptr<void>& rb, const sh::ShadowRef& copy) {
    lg(" rb_made({},{})", *std::static_pointer_cast<u64>(rb), num(copy->buffer));
  };
  h.readback_sent_up = [](const std::shared_ptr<void>& rb, std::span<const u8> bytes) {
    lg(" rb_up({},{:x})", *std::static_pointer_cast<u64>(rb), hash(bytes));
  };
  h.memory_held = [] {
    lg(" mheld");
    return std::array<u64, 6>{5, u64{6} << 20, 2, u64{3} << 20, 1, u64{9} << 20};
  };
  h.placed_textures = [] {
    lg(" placed");
    return u64{11};
  };
  h.owned = [](usize at, usize len) {
    lg(" owned({:x},{:x})", at, len);
    return bit(g_cfg.owned_mask, at);
  };
  h.in_taken = [](usize at, usize len) {
    lg(" in_taken({:x},{:x})", at, len);
    return bit(g_cfg.taken_mask, at);
  };
  h.touches_taken = [](usize at, usize len) {
    lg(" touches({:x},{:x})", at, len);
    return bit(g_cfg.taken_mask, at) || bit(g_cfg.taken_mask, at + len);
  };
  h.in_graphics_heap = [](usize at, usize end) {
    lg(" in_heap({:x},{:x})", at, end);
    return larp::gpu::regions::in_graphics_heap(at, end);
  };
  h.ask_reaches_taken = [](usize address, usize bytes, usize start, usize len) {
    lg(" reaches({:x},{:x},{:x},{:x})", address, bytes, start, len);
  };
  h.window_over_taken = [](usize address, usize bytes, usize start, usize len) {
    lg(" over({:x},{:x},{:x},{:x})", address, bytes, start, len);
  };
  h.refused_window = [](usize at, usize len) { lg(" refused({:x},{:x})", at, len); };
  h.feed_on = [] {
    lg(" feed_on");
    return g_cfg.feed_on;
  };
  h.feeding = [](u64 start, u64 len) {
    lg(" feeding({:x},{:x})", start, len);
    return g_cfg.feeding;
  };
  h.feed_made = [] {
    lg(" feed_made");
    return g_cfg.feed_made;
  };
  h.feed_beside = [](u64 start, u64 len) { lg(" beside({:x},{:x})", start, len); };
  h.feed_refused = [](u64 start, u64 len, const char* why) { lg(" feed_refused({:x},{:x},{})", start, len, why); };
  h.feed_holding = [](u64 start, u64 len) {
    lg(" holding({:x},{:x})={}", start, len, g_fed ? num(g_fed->buffer) : 0);
    return g_fed;
  };
  h.feed_fill = [](const sh::ShadowRef& fed) {
    lg(" fill({})", num(fed->buffer));
    if (g_cfg.feed_fill) g_fed = fed;
    return g_cfg.feed_fill;
  };
  h.may_place = [](u64 bytes) {
    lg(" may({:x})", bytes);
    return g_cfg.may_place;
  };
  h.vram_tight = [] {
    lg(" vram");
    return g_cfg.vram_tight;
  };
  h.pool_buffer = [](usize start, u64 size, void** heap, u64* offset) {
    lg(" pool({:x},{:x})", start, size);
    if (!g_cfg.pool_buffer) return false;
    *heap = reinterpret_cast<void*>(uptr{7});
    *offset = u64{start} & 0xff'0000;
    return true;
  };
  h.pool_hold = [](const sh::HostRef& buffer, void* heap) {
    lg(" hold({},{})", num(buffer), heap_num(heap));
    return g_cfg.pool_hold;
  };
  h.pool_refused = [] { lg(" pool_refused"); };
  h.slab_place = [](u64 size, void** heap, u64* at, larp::gpu::ownedslab::Placed* placed) {
    lg(" slab({:x})", size);
    if (!g_cfg.slab_place) return false;
    *heap = reinterpret_cast<void*>(uptr{9});
    *at = size * 3;
    *placed = {};
    return true;
  };
  h.slab_hold = [](const sh::HostRef& buffer, void* unknown) {
    if (!buffer || unknown == nullptr) return false;
    (*static_cast<const sh::com::UnknownVtbl* const*>(unknown))->add_ref(unknown);
    std::static_pointer_cast<StandInBuffer>(buffer)->held = unknown;
    return true;
  };
  h.object_sent = [](const bo::Object& object, bool first, std::span<const u8> bytes) {
    lg(" sent({:x},{},{:x})", object.start, first ? 1 : 0, hash(bytes));
  };
  h.object_no_upload = [] { lg(" no_upload"); };
  h.stage_changed = [](u64 start, u64 end) { larp::gpu::descriptor::stage::changed(start, end); };
  h.frame_current = [] {
    lg(" frame");
    return g_cfg.frame;
  };
  return h;
}

void set_hooks() {
  sh::set_lookup_hooks(lookup_hooks());
  sh::ShadowHooks t;
  t.registering = [](usize, usize) {
    sh::Registered r = g_class_set ? std::move(g_class) : sh::Registered{};
    g_class = {};
    g_class_set = false;
    return r;
  };
  t.stale_entry = [](bool had) { lg(" stale({})", had ? 1 : 0); };
  t.retire = [](sh::ShadowRef copy) { lg(" retire({})", num(copy->buffer)); };
  t.owned_upload = [](const sh::ShadowRef& copy, sh::Upload why) { sh::owned_upload(copy, why); };
  t.windows_over = [](u64 start, u64 end) { return sh::windows_over(start, end); };
  sh::set_shadow_hooks(t);
  sh::CopyHooks c;
  c.moment = [] {
    lg(" moment");
    return g_cfg.moment;
  };
  c.note_used = lookup_hooks().note_used;
  sh::set_copy_hooks(c);
  st::StagingHooks s;
  s.host_finished = [] {
    lg(" finished");
    return g_cfg.finished;
  };
  s.host_upload_buffer = [](u64 bytes, ID3D12Resource** buffer, u8** data) {
    lg(" upbuf({:x})", bytes);
    if (!made(g_cfg.upload_ok)) return false;
    *buffer = nullptr;
    *data = static_cast<u8*>(std::calloc(static_cast<usize>(bytes), 1));
    g_blocks.push_back(*data);
    return *data != nullptr;
  };
  s.host_name = [](ID3D12Resource*, std::string_view text) { lg(" name({})", text); };
  st::set_staging_hooks(s);
}

std::string describe(const sh::Shadow& s) {
  return std::format("{}:{:x}+{:x}:{}{}{}{}{}{}{}{}:{}/{:x}-{:x}/{}", num(s.buffer), s.start, s.len, s.window ? 1 : 0,
                     s.mapped ? 1 : 0, s.owned_memory ? 1 : 0, s.fed_heap ? 1 : 0, s.taken ? 1 : 0, s.uploaded ? 1 : 0,
                     s.card ? 1 : 0, s.readback_object ? 1 : 0, s.used.load(), s.asked[0].load(), s.asked[1].load(),
                     s.unsized_asks.load());
}

void take_log(std::string& out) {
  stage_drain();
  out += g_log;
  g_log.clear();
}

int cases(u64 n) {
  constexpr u64 kBase = 0x1000'0000;
  constexpr std::array<u64, 7> kLens{0x100, 0x8000, 0x1'0000, 0x2'0040, 0x10'0000, 0x18'0000, 0x50'0000};
  constexpr std::array<u64, 7> kAsks{0, 1, 0x10, 0x100, 0x1000, 0x1'0000, 0x20'0000};
  Mix m{0x5eed'100c};
  std::string lines;
  for (u64 c = 0; c < n; ++c) {
    Cfg f;
    f.card_ready = m.below(4) != 0;
    f.host_ram_ok = m.below(8) != 0;
    f.may_place = m.below(4) != 0;
    f.vram_tight = m.below(2) == 0;
    f.shared_ok = m.below(8) != 0;
    f.uav_ok = m.below(8) != 0;
    f.uav_heap_ok = m.below(4) != 0;
    f.owned_ok = m.below(8) != 0;
    f.mapped_ok = m.below(4) != 0;
    f.upload_ok = m.below(6) != 0;
    f.read_ok = m.below(4) != 0;
    const u64 owned_a = m.below(256);
    const u64 owned_b = m.below(256);
    f.owned_mask = owned_a & owned_b;
    f.taken_mask = m.below(256);
    const u64 heap_a = m.below(256);
    const u64 heap_b = m.below(256);
    f.heap_mask = heap_a & heap_b;
    f.long_ago_mask = m.below(256);
    f.references = 1 + m.below(4) / 3;
    f.idle_ms = m.below(10'000);
    f.now_ms = c * 20'000 + m.below(1'000);
    f.moment = m.below(8);
    f.feed_on = m.below(2) == 0;
    f.feeding = m.below(3) != 0;
    f.feed_made = m.below(4) == 0;
    f.feed_fill = m.below(3) != 0;
    f.pool_buffer = m.below(2) == 0;
    f.pool_hold = m.below(3) != 0;
    f.slab_place = m.below(2) == 0;
    f.pieces = m.below(4) == 0;
    f.readback = m.below(2) == 0;
    f.frame = m.below(3);
    f.finished = m.below(4);
    g_cfg = f;
    set_hooks();
    // The graphics heap: the 1 MiB slots k of 16 from kBase with bit k & 7 of the heap mask.
    larp::gpu::regions::detail::reset();
    for (u64 k = 0; k < 16; ++k)
      if (bit(f.heap_mask, kBase + (k << 20)))
        larp::gpu::regions::reserved(static_cast<usize>(kBase + (k << 20)), usize{1} << 20, 0x2040'2000, 0x27, 0x2404,
                                     false);
    g_stage_seen = larp::gpu::descriptor::stage::seq();
    std::string out = std::format("{}:", c);
    std::vector<sh::ShadowRef> held;
    std::vector<bo::ObjectRef> objects;
    const u32 ops = 6 + m.below(26);
    for (u32 i = 0; i < ops; ++i) {
      const u32 op = m.below(20);
      const u64 slot = m.below(16);
      const u64 sub = m.below(4);
      const usize li = m.below(7);
      const u32 kind = m.below(8);
      const u64 lo = m.below(24);
      const u64 off = m.below(1024);
      const usize ai = m.below(7);
      const usize resource = usize{m.below(3)} + 1;
      const usize pick = m.below(64);
      const bool flag = m.below(2) == 0;
      const u64 start = kBase + slot * 0x10'0000 + sub * 0x1000;
      const u64 len = kLens[li];
      const u64 address = kind == 0   ? off * 0x40
                          : kind == 1 ? 0x7000'0000 + off * 0x40
                          : kind == 2 ? 0x1'0000 + off * 0x100
                                      : kBase + lo * 0x10'0000 + off * 0x100;
      const u64 ask = kAsks[ai];
      if (op <= 2) {
        out += std::format(" r{:x}+{:x}/{}", start, len, resource);
        sh::register_buffer(resource, start, len);
      } else if (op == 3) {
        out += std::format(" t{:x}+{:x}/{}/{}", start, len, resource, flag ? 1 : 0);
        g_class = sh::Registered{sh::Registered::Kind::Taken, flag, nullptr};
        g_class_set = true;
        sh::register_buffer(resource, start, len);
      } else if (op == 4) {
        out += std::format(" o{:x}+{:x}/{}/{}", start, len, resource, flag ? 1 : 0);
        bo::ObjectRef object =
            bo::Object::make(static_cast<usize>(start), static_cast<usize>(len), 1, 0, bo::Heap::WcHeap, false, false);
        if (flag) {
          g_class = sh::Registered{sh::Registered::Kind::Uploaded, false, object};
          g_class_set = true;
          sh::register_buffer(resource, start, len);
        } else {
          sh::register_object(object);
        }
        objects.push_back(std::move(object));
      } else if (op == 5) {
        out += std::format(" u{:x}/{}", start, resource);
        sh::unregister(resource, start);
      } else if (op <= 10) {
        out += std::format(" f{:x}+{:x}", address, ask);
        sh::ShadowRef copy = sh::find(address, ask);
        take_log(out);
        out += copy ? " =" + describe(*copy) : std::string(" =-");
        if (flag && copy) held.push_back(std::move(copy));
      } else if (op == 11) {
        out += " lg";
        sh::let_go_idle();
      } else if (op == 12) {
        out += std::format(" os{}", pick);
        std::vector<sh::OwnedSend> sends = sh::owned_sends(pick);
        take_log(out);
        for (const sh::OwnedSend& s : sends)
          out += std::format(" ={}/{:x}/{:x}/{}", num(s.copy->buffer), s.offset, s.len,
                             s.arena ? static_cast<i64>(*s.arena) : i64{-1});
      } else if (op == 13) {
        if (!objects.empty()) {
          const bo::ObjectRef object = objects[pick % objects.size()];
          if (flag) {
            out += std::format(" ow{:x}", object->start);
            const bo::Closed closed = sh::object_written(object);
            take_log(out);
            out += std::format(" ={}", closed == bo::Closed::Sent ? 0 : 1);
          } else {
            out += std::format(" ol{:x}", object->start);
            object->leave(bo::Leave::CopyDest);
          }
        }
      } else if (op == 14) {
        if (flag) {
          out += std::format(" tw{:x}", start);
          const std::optional<bool> r = sh::taken_written(start);
          take_log(out);
          out += std::format(" ={}", r ? (*r ? 1 : 0) : 2);
        } else {
          out += std::format(" rw{:x}", start);
          const bool r = sh::readback_written(start);
          take_log(out);
          out += std::format(" ={}", r ? 1 : 0);
        }
      } else if (op == 15) {
        if (flag) {
          out += std::format(" tg{:x}", start);
          const bool r = sh::let_go_taken(start);
          take_log(out);
          out += std::format(" ={}", r ? 1 : 0);
        } else if (!objects.empty()) {
          const bo::ObjectRef object = objects[pick % objects.size()];
          out += std::format(" og{:x}", object->start);
          sh::let_go_object(object);
        }
      } else if (op == 16) {
        out += " ml";
        sh::memory_line();
      } else if (op == 17) {
        const u64 va = ((u64{pick} % 8 + 1) << 40) | (off * 0x100);
        out += std::format(" n{:x}", va);
        const std::string text = sh::near(va);
        take_log(out);
        out += " =" + text;
      } else if (op == 18) {
        out += " hc";
        held.clear();
      } else {
        out += std::format(" tr{}", pick % 4);
        sh::trim_uploads(u64{pick} % 4, off * 10);
        take_log(out);
        out += std::format(" ={}", sh::owned_sends_waiting() ? 1 : 0);
      }
      take_log(out);
    }
    auto& k = sh::counters();
    const auto ld = [](const std::atomic<u64>& a) { return a.load(std::memory_order_relaxed); };
    const std::array<u64, 2> let_go = sh::let_go();
    const std::array<u64, 5> up = sh::owned_uploads();
    out +=
        std::format(" | live {} {:x} small {} {} {} card {:x} {:x} mapped {:x} {} {} owned {} {:x} {} taken {} {:x}",
                    ld(k.live[0]), ld(k.live[1]), ld(k.small[0]), ld(k.small[1]), ld(k.small[2]), ld(k.card_bytes[0]),
                    ld(k.card_bytes[1]), ld(k.mapped[0]), ld(k.mapped[1]), ld(k.mapped[2]), ld(k.owned_live[0]),
                    ld(k.owned_live[1]), ld(k.owned_live[2]), ld(k.taken_live[0]), ld(k.taken_live[1]));
    out += std::format(" uploaded {} {:x} let_go {} {:x} null {} uploads {} {:x} {} {:x} {} waiting {} |",
                       ld(k.uploaded_live[0]), ld(k.uploaded_live[1]), let_go[0], let_go[1], sh::null_asks(), up[0],
                       up[1], up[2], up[3], up[4], sh::owned_sends_waiting() ? 1 : 0);
    for (const auto& [key, s] : sh::windows_alive())
      out += std::format(" w{:x}+{:x}={}", key.first, key.second, num(s->buffer));
    {
      const auto table = sh::detail::buffers();
      for (const auto& [key, e] : table.map)
        out += std::format(" b{:x}/{}-{:x}:{}{}{}={}", key.first, key.second, e.end, e.taken ? 1 : 0, e.upload ? 1 : 0,
                           e.object ? 1 : 0, e.shadow ? num(e.shadow->buffer) : 0);
    }
    take_log(out);
    // The case's end: everything let go, the counts started again.
    held.clear();
    objects.clear();
    {
      const auto table = sh::detail::buffers_mut();
      table.map.clear();
    }
    sh::detail::lookup_reset();
    sh::detail::reset();
    g_fed.reset();
    for (void* block : g_blocks) std::free(block);
    g_blocks.clear();
    out += std::format(" after {} {:x}", ld(k.live[0]), ld(k.live[1]));
    sh::detail::copy_reset();
    g_next_buffer = 1;
    g_next_readback = 1;
    g_class = {};
    g_class_set = false;
    g_log.clear();
    lines += out;
    lines += '\n';
    if (lines.size() > (usize{1} << 20)) {
      std::fwrite(lines.data(), 1, lines.size(), stdout);
      lines.clear();
    }
  }
  std::fwrite(lines.data(), 1, lines.size(), stdout);
  return 0;
}

}  // namespace

// The mode gpu-shadow-lookup; -1 for another mode.
int gpu_lookup_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-shadow-lookup") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
