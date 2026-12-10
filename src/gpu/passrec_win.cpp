// The pass recorder (port of larp-gpu passrec.rs, release 06c7b857).
#include "larp/gpu/passrec.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <system_error>
#include <thread>

#include "larp/core/log.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/queue.h"

namespace larp::gpu::passrec {

namespace {

using Buffer = std::shared_ptr<ID3D12Resource>;
using detail::Config;
using detail::Watch;

constexpr const char* kModule = "larp_gpu::passrec";

// ---- Config helpers -------------------------------------------------------

std::string_view trim(std::string_view s) {
  usize a = 0, b = s.size();
  const auto space = [](char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
  };
  while (a < b && space(s[a])) ++a;
  while (b > a && space(s[b - 1])) --b;
  return s.substr(a, b - a);
}

template <class T>
bool parse_int(std::string_view s, T& out) {
  if (s.empty()) return false;
  if (s[0] == '+') s.remove_prefix(1);
  if (s.empty()) return false;
  T v{};
  const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
  if (r.ec != std::errc{} || r.ptr != s.data() + s.size()) return false;
  out = v;
  return true;
}

bool parse_f32(std::string_view s, f32& out) {
  if (s.empty()) return false;
  std::string tmp(s);
  char* end = nullptr;
  const float v = std::strtof(tmp.c_str(), &end);
  if (end != tmp.c_str() + tmp.size()) return false;
  out = v;
  return true;
}

u64 var_u64(const char* name, u64 def) {
  const char* raw = std::getenv(name);
  if (raw == nullptr) return def;
  u64 v = 0;
  return parse_int(trim(raw), v) ? v : def;
}

u32 var_u32(const char* name, u32 def) {
  const char* raw = std::getenv(name);
  if (raw == nullptr) return def;
  u32 v = 0;
  return parse_int(trim(raw), v) ? v : def;
}

// The Rust `{:?}` of a string: quotes, and the usual escapes.
std::string quoted(std::string_view s) {
  std::string out = "\"";
  for (const char c : s) {
    switch (c) {
      case '\\': out += "\\\\"; break;
      case '"': out += "\\\""; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          out += std::format("\\u{{{:x}}}", static_cast<unsigned>(static_cast<unsigned char>(c)));
        } else {
          out += c;
        }
    }
  }
  out += '"';
  return out;
}

// A float as Rust's Debug writes it: shortest round-trip, with `.0` on an
// integer value.
std::string float_debug(f32 v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  char buf[64];
  const auto r = std::to_chars(buf, buf + sizeof buf, v);
  std::string out(buf, r.ptr);
  if (const usize e = out.find_first_of("eE"); e != std::string::npos) {
    // Rust's exponent: `e`, a `-` if negative, and no leading zeros
    // (`1e+20` -> `1e20`, `1e-07` -> `1e-7`).
    std::string_view exp = std::string_view(out).substr(e + 1);
    const bool neg = exp.starts_with('-');
    if (neg || exp.starts_with('+')) exp.remove_prefix(1);
    while (exp.size() > 1 && exp.front() == '0') exp.remove_prefix(1);
    const std::string digits(exp);
    out.resize(e + 1);
    out[e] = 'e';
    if (neg) out += '-';
    out += digits;
  }
  if (out.find_first_of(".eE") == std::string::npos) out += ".0";
  return out;
}

// A float as Rust's `{:.N}` prints it: `NaN`, `inf` and `-inf` take no
// decimals (`std::format` prints `nan`).
std::string fixed(f64 v, int decimals) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  switch (decimals) {
    case 1: return std::format("{:.1f}", v);
    case 2: return std::format("{:.2f}", v);
    case 3: return std::format("{:.3f}", v);
    default: return std::format("{:.{}f}", v, decimals);
  }
}

std::string fixed(f32 v, int decimals) { return fixed(static_cast<f64>(v), decimals); }

std::string debug_crop(const std::array<f32, 4>& f) {
  return std::format("[{}, {}, {}, {}]", float_debug(f[0]), float_debug(f[1]), float_debug(f[2]),
                     float_debug(f[3]));
}

std::string watched_text(const Config& c) {
  std::string out;
  bool first = true;
  for (const Watch& w : c.watch) {
    if (!first) out += ", ";
    first = false;
    out += w.prefix;
    if (!w.textures) out += ":c";
  }
  return out;
}

std::string watched_spaces(const Config& c) {
  std::string out;
  bool first = true;
  for (const Watch& w : c.watch) {
    if (!first) out += ' ';
    first = false;
    out += w.prefix;
    if (!w.textures) out += ":c";
  }
  return out;
}

}  // namespace

namespace detail {

u64 next_multiple_of(u64 x, u64 n) noexcept {
  const u64 r = x % n;
  return r == 0 ? x : x + (n - r);
}

std::optional<Config> read_config() {
  const char* list = std::getenv("LARP_RECORD");
  if (list == nullptr) return std::nullopt;
  Config c;
  std::string_view all(list);
  usize start = 0;
  while (start <= all.size()) {
    const usize comma = all.find(',', start);
    const std::string_view raw = comma == std::string_view::npos ? all.substr(start) : all.substr(start, comma - start);
    start = comma == std::string_view::npos ? all.size() + 1 : comma + 1;
    const std::string_view entry = trim(raw);
    if (entry.empty()) continue;
    std::string_view hash = entry;
    std::string_view mode;
    const usize colon = entry.find(':');
    if (colon != std::string_view::npos) {
      hash = entry.substr(0, colon);
      mode = entry.substr(colon + 1);
    }
    hash = trim(hash);
    while (hash.size() >= 2 && hash[0] == '0' && hash[1] == 'x') hash.remove_prefix(2);
    std::string prefix(hash);
    for (char& ch : prefix) {
      if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
    }
    mode = trim(mode);
    const bool hex = std::all_of(prefix.begin(), prefix.end(), [](char ch) {
      return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
    });
    if (!(prefix.size() == 8 || prefix.size() == 16) || !hex || !(mode.empty() || mode == "c")) {
      log_text(Level::Warn, kModule,
               std::format("LARP_RECORD: {} is not 8 or 16 hex digits with an optional :c; left out",
                           quoted(entry)));
      continue;
    }
    c.watch.push_back(Watch{prefix, mode != "c"});
  }
  if (c.watch.empty()) {
    log_text(Level::Warn, kModule, "LARP_RECORD: names no program, the pass recorder is off");
    return std::nullopt;
  }
  if (const char* raw = std::getenv("LARP_RECORD_CROP")) {
    const std::string_view v(raw);
    std::vector<f32> f;
    usize at = 0;
    while (at <= v.size()) {
      const usize comma = v.find(',', at);
      const std::string_view piece = comma == std::string_view::npos ? v.substr(at) : v.substr(at, comma - at);
      f32 x = 0;
      if (parse_f32(trim(piece), x)) f.push_back(x);
      at = comma == std::string_view::npos ? v.size() + 1 : comma + 1;
    }
    bool ok = f.size() == 4;
    if (ok) {
      for (const f32 x : f) ok = ok && x >= 0.0f && x <= 1.0f;
      ok = ok && f[2] > 0.0f && f[3] > 0.0f && f[0] + f[2] <= 1.0f + 1e-6f && f[1] + f[3] <= 1.0f + 1e-6f;
    }
    if (!ok) {
      log_text(Level::Warn, kModule,
               std::format("LARP_RECORD_CROP: {} is not x,y,w,h in fractions of a texture, textures are copied whole",
                           quoted(v)));
    } else {
      c.crop = std::array<f32, 4>{f[0], f[1], f[2], f[3]};
    }
  }
  const auto mb = [](const char* name, u64 def) { return std::max<u64>(var_u64(name, def), 1) << 20; };
  c.first = std::max<u32>(var_u32("LARP_RECORD_FIRST", 4), 1);
  c.copies = var_u32("LARP_RECORD_COPIES", 64);
  c.consts = var_u32("LARP_RECORD_CONSTANTS", 512);
  c.ring = mb("LARP_RECORD_RING_MB", 2048);
  const char* flash = std::getenv("LARP_RECORD_FLASH");
  c.flash = flash != nullptr && std::string_view(flash) == "1";
  c.depth = var_u32("LARP_RECORD_DEPTH", 1) != 0;
  c.pool = mb("LARP_RECORD_POOL_MB", 1024);
  c.chunk = mb("LARP_RECORD_CHUNK_MB", 128);
  c.backlog = mb("LARP_RECORD_BACKLOG_MB", 1536);
  c.session_cap = std::max<u64>(var_u64("LARP_RECORD_TOGGLE_GB", 40), 1) << 30;
  log_text(Level::Debug, kModule, config_line(c));
  return c;
}

std::string config_line(const Config& c) {
  std::string flash;
  if (c.flash) {
    flash = std::format(
        "on ({} rows, {} columns, a block jumps by more than {} from both neighbours that agree within {}, {} block(s))",
        kFlashRows, kFlashColumns, float_debug(kJump), float_debug(kAgree), kFlashBlocks);
  } else {
    flash = "off";
  }
  const std::string crop = c.crop ? std::format("{} (textures of {} texels or more a side)", debug_crop(*c.crop),
                                                kCropMin)
                                  : "none";
  return std::format(
      "pass recorder (LARP_RECORD): watching {}; the first {} executions of each a frame in full; {} frames kept, "
      "ring {} MiB, at most {} texture copies and {} constant ranges ({} bytes each) a frame; flash detector {}; "
      "{} saves at most, {} frames apart; toggle pool {} MiB in chunks of {} MiB, backlog {} MiB, {} GiB a session; "
      "crop {}, depth textures {}; F8 starts and stops continuous recording",
      watched_text(c), c.first, kRingFrames, c.ring >> 20, c.copies, c.consts, kConstMax, flash, kMostSaves, kRearm,
      c.pool >> 20, c.chunk >> 20, c.backlog >> 20, c.session_cap >> 30, crop,
      c.depth ? "copied whole" : "left out");
}

namespace {

std::mutex g_config_mu;
// The Rust's OnceLock<Option<Config>>: none until read, then the config or none.
std::optional<std::optional<Config>> g_config;

}  // namespace

const Config* config() {
  const std::lock_guard lock(g_config_mu);
  if (!g_config) g_config = read_config();
  return g_config->has_value() ? &**g_config : nullptr;
}

std::string file_word(std::string_view place) {
  std::string out;
  out.reserve(place.size());
  for (const char ch : place) {
    const bool alnum = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
    out += alnum ? ch : '-';
  }
  return out;
}

bool compressed(u32 format) noexcept { return (format >= 70 && format <= 84) || (format >= 94 && format <= 99); }

std::array<u32, 4> crop_box(const Config& c, u32 w, u32 h, bool block, bool depth_stencil) noexcept {
  if (!c.crop) return {0, 0, w, h};
  if (depth_stencil || w < kCropMin || h < kCropMin) return {0, 0, w, h};
  const auto& f = *c.crop;
  u32 x = std::min(static_cast<u32>(f[0] * static_cast<f32>(w)), w - 1);
  u32 y = std::min(static_cast<u32>(f[1] * static_cast<f32>(h)), h - 1);
  u32 bw = std::clamp(static_cast<u32>(std::ceil(f[2] * static_cast<f32>(w))), 1u, w - x);
  u32 bh = std::clamp(static_cast<u32>(std::ceil(f[3] * static_cast<f32>(h))), 1u, h - y);
  if (block) {
    x &= ~3u;
    y &= ~3u;
    bw = std::min(static_cast<u32>(next_multiple_of(bw, 4)), w - x);
    bh = std::min(static_cast<u32>(next_multiple_of(bh, 4)), h - y);
  }
  return {x, y, bw, bh};
}

f32 half(u16 h) noexcept {
  const u32 sign = h >> 15;
  const u32 exp = (h >> 10) & 0x1f;
  const u32 man = h & 0x3ff;
  f32 magnitude;
  if (exp == 0) {
    magnitude = static_cast<f32>(man) / 1024.0f / 16384.0f;
  } else if (exp == 31) {
    magnitude = std::numeric_limits<f32>::infinity();
  } else {
    const u32 bits = ((exp + 112) << 23) | (man << 13);
    std::memcpy(&magnitude, &bits, sizeof magnitude);
  }
  return sign == 1 ? -magnitude : magnitude;
}

f32 luma(u32 format, std::span<const u8> p) noexcept {
  switch (format) {
    case 28:
    case 29:
      return (0.2126f * static_cast<f32>(p[0]) + 0.7152f * static_cast<f32>(p[1]) +
              0.0722f * static_cast<f32>(p[2])) /
             255.0f;
    case 87:
    case 91:
      return (0.2126f * static_cast<f32>(p[2]) + 0.7152f * static_cast<f32>(p[1]) +
              0.0722f * static_cast<f32>(p[0])) /
             255.0f;
    case 24: {
      const u32 v = static_cast<u32>(p[0]) | (static_cast<u32>(p[1]) << 8) | (static_cast<u32>(p[2]) << 16) |
                    (static_cast<u32>(p[3]) << 24);
      const auto ch = [v](u32 s) { return static_cast<f32>((v >> s) & 0x3ff) / 1023.0f; };
      return 0.2126f * ch(0) + 0.7152f * ch(10) + 0.0722f * ch(20);
    }
    case 10: {
      const auto h = [&p](usize i) {
        return half(static_cast<u16>(static_cast<u16>(p[2 * i]) | (static_cast<u16>(p[2 * i + 1]) << 8)));
      };
      return 0.2126f * h(0) + 0.7152f * h(1) + 0.0722f * h(2);
    }
    default: return 0.0f;
  }
}

std::string TexCopy::tail(u64 exec) const {
  return std::format("e{}-{}-{}.prb", exec, role, file_word(place));
}

std::array<u32, 5> TexCopy::header() const {
  return {boxed[2], boxed[3], footprint, pitch, rows};
}

}  // namespace detail

namespace {

using detail::Config;
using detail::Dest;
using detail::Exec;
using detail::Frame;
using detail::Outcome;
using detail::TexCopy;

// ---- Counts ---------------------------------------------------------------

namespace at {
enum : usize {
  WATCHED = 0,
  FULL,
  COUNTED,
  COPIES,
  COPY_BYTES,
  CAP,
  ROOM,
  FROZEN,
  STATE,
  KIND,
  DROPPED,
  SAME,
  ASSET,
  CONSTS,
  CONSTS_CAP,
  CONSTS_CUT,
  CARD,
  CARD_NONE,
  PENDING_LOST,
  ROWS,
  ROWS_BUSY,
  TOGGLE_FRAMES,
  TOGGLE_DROPPED,
  QUEUED_BYTES,
  WRITTEN_BYTES,
  LOST,
  RING_BYTES,
  N,
};
}  // namespace at

std::array<std::atomic<u64>, at::N> g_counts{};
// Since the start: flashes found, triggers that were not saved (no saves left,
// not re-armed, the toggle on), saves written.
std::array<std::atomic<u64>, 3> g_triggers{};
std::atomic<u64> g_queued{0};
// The largest flash score since the last report (f32 bits).
std::atomic<u32> g_best{0};

// Keys, triggers and the toggle's session (used before their sections below).
std::atomic<bool> g_toggle_asked{false};
std::atomic<bool> g_toggle{false};
std::atomic<u64> g_present_at{0};
struct Saves {
  u32 written = 0;
  u64 armed_at = 0;
};
std::mutex g_saves_mu;
Saves g_saves;
struct Session {
  std::filesystem::path folder;
  u64 first = 0;
};
std::mutex g_session_mu;
std::optional<Session> g_session;
std::atomic<u64> g_session_written{0};

void add(usize i, u64 n) { g_counts[i].fetch_add(n, std::memory_order_relaxed); }

// ---- Hooks ----------------------------------------------------------------

std::mutex g_hooks_mu;
PassrecHooks g_hooks;

PassrecHooks use_hooks() {
  const std::lock_guard lock(g_hooks_mu);
  return g_hooks;
}

// ---- Records --------------------------------------------------------------

struct Frames {
  std::deque<Frame> ring;
  std::deque<Frame> toggle;
};

std::mutex g_frames_mu;
Frames g_frames;
std::mutex g_pending_mu;
std::optional<std::unordered_map<u64, std::vector<Exec>>> g_pending;
std::atomic<u64> g_next{1};
std::mutex g_firsts_mu;
std::vector<std::pair<u64, u32>> g_firsts;

Frame& frame_in(std::deque<Frame>& frames, u64 frame) {
  for (usize i = frames.size(); i-- > 0;) {
    if (frames[i].frame == frame) return frames[i];
  }
  usize at = 0;
  for (usize i = frames.size(); i-- > 0;) {
    if (frames[i].frame < frame) {
      at = i + 1;
      break;
    }
  }
  frames.insert(frames.begin() + static_cast<std::ptrdiff_t>(at), Frame{});
  frames[at].frame = frame;
  return frames[at];
}

// ---- The card's side: the ring and the pool -------------------------------

struct Ring {
  Buffer buffer;
  u64 cap = 0;
  u64 head = 0;
};

struct Entry {
  u64 offset = 0;
  u64 len = 0;
  u64 record_frame = 0;
  std::string tail;
  std::optional<std::array<u32, 5>> head;
  std::optional<u64> ordinal;
  std::optional<std::filesystem::path> path;
  bool dropped = false;
};

struct Chunk {
  Buffer buffer;
  u64 used = 0;
  // Taken from the free chunks, and not given back yet.
  bool busy = false;
  // The frame it was sealed at (no copy goes in after).
  std::optional<u64> sealed;
  bool writing = false;
  std::vector<Entry> entries;
};

struct AllocState {
  // The frame (at recording) the per-frame caps count.
  u64 frame = 0;
  u32 copies = 0;
  u32 consts = 0;
  // Host textures copied as inputs this frame: the execution and place.
  std::unordered_map<usize, std::pair<u64, std::string>> inputs;
  std::optional<Ring> ring;
  bool ring_failed = false;
  bool frozen = false;
  std::vector<Chunk> chunks;
  std::optional<usize> current;
  // The current frame's toggle copies are dropped.
  bool dropped_now = false;
  // Frames (at recording) whose toggle copies were dropped.
  std::vector<u64> dropped;
  // Asset textures copied this session: (resource, host texture).
  std::map<std::pair<usize, usize>, std::pair<u64, std::string>> assets;
};

std::mutex g_alloc_mu;
std::optional<AllocState> g_alloc;

template <class F>
auto with_alloc(F&& f) -> decltype(f(std::declval<AllocState&>())) {
  const std::lock_guard lock(g_alloc_mu);
  if (!g_alloc) g_alloc.emplace();
  return f(*g_alloc);
}

void seal(AllocState& a) {
  if (a.current) {
    a.chunks[*a.current].sealed = queue::presented();
    a.current.reset();
  }
}

// The caps, the inputs copied and the toggle's chunk are a frame's; a thread
// still recording for the frame before (lists straddle a present) counts into
// the newer one.
void frame_turn(AllocState& a, u64 frame) {
  if (frame <= a.frame) return;
  a.frame = frame;
  a.copies = 0;
  a.consts = 0;
  a.inputs.clear();
  a.dropped_now = false;
  seal(a);
}

void drop_frame(AllocState& a, u64 record_frame) {
  a.dropped_now = true;
  if (std::find(a.dropped.begin(), a.dropped.end(), record_frame) == a.dropped.end()) {
    a.dropped.push_back(record_frame);
    add(at::TOGGLE_DROPPED, 1);
  }
  for (Chunk& ch : a.chunks) {
    if (!ch.busy) continue;
    for (Entry& e : ch.entries) {
      if (e.record_frame == record_frame) e.dropped = true;
    }
  }
}

Buffer make_buffer(D3D12_HEAP_TYPE kind, u64 size, D3D12_RESOURCE_STATES state) {
  host::Host* h = host::host();
  if (h == nullptr || h->device == nullptr) return {};
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = kind;
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = size;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.SampleDesc.Quality = 0;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  ID3D12Resource* made = nullptr;
  const HRESULT hr = h->device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                                        __uuidof(ID3D12Resource), reinterpret_cast<void**>(&made));
  if (FAILED(hr) || made == nullptr) return {};
  hostmem::committed(hostmem::Pool::Diagnostics, heap, made);
  return Buffer(made, [](ID3D12Resource* r) { r->Release(); });
}

struct Allocated {
  Buffer buffer;
  u64 offset = 0;
  Dest dest;
};

using AllocResult = std::expected<Allocated, const char*>;

// Room for `len` bytes of a copy recorded at `record_frame`: the buffer and
// the byte the copy goes to, and where that is.
AllocResult alloc(AllocState& a, u64 len, u64 record_frame, std::string tail,
                  std::optional<std::array<u32, 5>> head) {
  const Config* c = detail::config();
  if (c == nullptr) return std::unexpected("off");
  if (a.frozen) return std::unexpected("the ring was being saved");
  if (g_toggle.load(std::memory_order_relaxed)) {
    if (a.dropped_now) return std::unexpected("the frame's copies were dropped");
    if (len > c->chunk) return std::unexpected("larger than a chunk of the pool");
    u64 waiting = 0;
    for (const Chunk& ch : a.chunks) {
      if (ch.busy && ch.sealed) waiting += ch.used;
    }
    const bool fits =
        a.current.has_value() && detail::next_multiple_of(a.chunks[*a.current].used, kAlign) + len <= c->chunk;
    const bool behind = waiting + g_queued.load(std::memory_order_relaxed) > c->backlog;
    if (!fits) {
      seal(a);
      std::optional<usize> free;
      if (!behind) {
        for (usize i = 0; i < a.chunks.size(); ++i) {
          if (!a.chunks[i].busy) {
            free = i;
            break;
          }
        }
      }
      if (free) {
        a.chunks[*free].busy = true;
        a.chunks[*free].used = 0;
        a.current = *free;
      } else {
        drop_frame(a, record_frame);
        return std::unexpected(behind ? "the writer was behind" : "the pool was empty");
      }
    } else if (behind) {
      drop_frame(a, record_frame);
      return std::unexpected("the writer was behind");
    }
    if (!a.current) return std::unexpected("no chunk");
    const usize i = *a.current;
    Chunk& ch = a.chunks[i];
    const u64 offset = detail::next_multiple_of(ch.used, kAlign);
    ch.used = offset + len;
    Entry entry;
    entry.offset = offset;
    entry.len = len;
    entry.record_frame = record_frame;
    entry.tail = std::move(tail);
    entry.head = head;
    ch.entries.push_back(std::move(entry));
    Dest d;
    d.kind = Dest::Kind::Pool;
    d.chunk = i;
    d.offset = offset;
    return Allocated{ch.buffer, offset, d};
  }
  if (!a.ring && !a.ring_failed) {
    Buffer made = make_buffer(D3D12_HEAP_TYPE_DEFAULT, c->ring, D3D12_RESOURCE_STATE_COMMON);
    if (made) {
      a.ring = Ring{std::move(made), c->ring, 0};
    } else {
      a.ring_failed = true;
      log_text(Level::Warn, kModule,
               std::format("pass recorder: no ring of {} MiB on the card; nothing is recorded into it", c->ring >> 20));
    }
  }
  if (!a.ring) return std::unexpected("no ring");
  Ring& ring = *a.ring;
  if (len > ring.cap / 2) return std::unexpected("larger than half the ring");
  u64 pos = detail::next_multiple_of(ring.head, kAlign);
  if (pos % ring.cap + len > ring.cap) pos = detail::next_multiple_of(pos, ring.cap);
  ring.head = pos + len;
  add(at::RING_BYTES, len);
  Dest d;
  d.kind = Dest::Kind::Ring;
  d.pos = pos;
  d.len = len;
  return Allocated{ring.buffer, pos % ring.cap, d};
}

}  // namespace

void set_passrec_hooks(const PassrecHooks& hooks) noexcept {
  const std::lock_guard lock(g_hooks_mu);
  g_hooks = hooks;
}

PassrecHooks passrec_hooks() noexcept { return use_hooks(); }

namespace {

// ---- Recording, on the title's recording threads --------------------------

std::optional<std::tuple<usize, bool>> watched(const pipeline::HostPipeline& p) {
  const Config* c = detail::config();
  if (c == nullptr) return std::nullopt;
  std::optional<usize> found;
  bool textures = false;
  for (const pipeline::Stage& s : p.stages) {
    if (!s.shader) continue;
    const std::string& hash = s.shader->hash;
    for (usize i = 0; i < c->watch.size(); ++i) {
      const detail::Watch& w = c->watch[i];
      if (hash.size() < w.prefix.size()) continue;
      bool same = true;
      for (usize j = 0; j < w.prefix.size(); ++j) {
        char a = hash[j], b = w.prefix[j];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a + ('a' - 'A'));
        if (b >= 'A' && b <= 'Z') b = static_cast<char>(b + ('a' - 'A'));
        if (a != b) {
          same = false;
          break;
        }
      }
      if (same) {
        if (!found) found = i;
        textures = textures || w.textures;
      }
    }
  }
  if (!found) return std::nullopt;
  return std::tuple<usize, bool>{*found, textures};
}

std::optional<std::pair<usize, bool>> texture_of(const descriptor::View& view) {
  const std::optional<descriptor::View> placed = descriptor::host::placed_texture(view);
  const descriptor::View& v = placed ? *placed : view;
  const auto is_texture = [](usize r) {
    return !resource::buffer_bytes(reinterpret_cast<object::This>(r)).has_value();
  };
  if (const auto* s = std::get_if<descriptor::Shader>(&v)) {
    if (is_texture(s->resource)) return std::pair<usize, bool>{s->resource, false};
  } else if (const auto* u = std::get_if<descriptor::Unordered>(&v)) {
    if (is_texture(u->resource)) return std::pair<usize, bool>{u->resource, true};
  }
  return std::nullopt;
}

std::shared_ptr<resource::HostTexture> host_texture(usize resource, bool uav) {
  constexpr u32 kDepthStencil = 0x2;
  std::shared_ptr<resource::HostTexture> copy =
      resource::host_copy_made(reinterpret_cast<object::This>(resource));
  if (!copy) return {};
  if (uav && (copy->flags() & kDepthStencil) != 0) {
    const resource::Made made = resource::host_side(reinterpret_cast<object::This>(resource));
    if (made.twin && made.twin->colour) return made.twin->colour;
  }
  return copy;
}

// Diagnostics (the pass recorder's copies inside a title list): the two
// barriers around a copy out of the first subresource of a title texture where
// the list's last use of it needs another layout (barriers.rs's `read_first`,
// which the release builds only with `diagnostics`).
std::optional<std::array<barriers::Texture, 2>> read_first(ID3D12Resource* texture, u32 last, bool depth) {
  u32 layout = 0;
  switch (last) {
    case 0x4: layout = barriers::kLayoutRenderTarget; break;
    case 0x8:
      if (depth) return std::nullopt;
      layout = barriers::kLayoutUnorderedAccess;
      break;
    case 0x10: layout = barriers::kLayoutDepthStencilWrite; break;
    default: return std::nullopt;
  }
  return barriers::around(texture, std::array<u32, 6>{0, 0, 0, 0, 0, 0}, layout, barriers::kAccessCopySource);
}

// A table's constant view of `size` bytes at `address`: the title's bytes now,
// and the card's as the execution reads them if the view is in the fed heap.
std::expected<Dest, const char*> card_constants(const list::HostList& list, const Exec& exec, usize k, u64 address,
                                                u32 len, bool& waited) {
  if (len == 0) return std::unexpected("no bytes");
  const std::shared_ptr<const void> shadow = heapfeed::holding(address, static_cast<u64>(len));
  if (!shadow) return std::unexpected("not in the fed heap");
  const PassrecHooks h = use_hooks();
  const std::optional<u64> offset =
      h.shadow_offset != nullptr ? h.shadow_offset(shadow, address) : std::nullopt;
  if (!offset) return std::unexpected("not in the fed heap's card buffer");
  const u64 left = h.shadow_left != nullptr ? h.shadow_left(shadow, address) : 0;
  if (left < static_cast<u64>(len)) return std::unexpected("past the fed heap's card buffer");
  // The list and the fed buffer must be there before anything is allocated
  // or waited on: with a hook unset the part is not there, and the function
  // does nothing that needs it.
  ID3D12Resource* src = h.shadow_buffer != nullptr ? h.shadow_buffer(shadow) : nullptr;
  ID3D12GraphicsCommandList* commands = h.list_commands != nullptr ? h.list_commands(&list) : nullptr;
  if (src == nullptr || commands == nullptr) return std::unexpected("not in the fed heap's card buffer");
  const std::string tail = std::format("e{}-c{}-card.bin", exec.id, k);
  const auto got = with_alloc([&](AllocState& a) -> AllocResult {
    return alloc(a, static_cast<u64>(len), exec.record_frame, tail, std::nullopt);
  });
  if (!got) return std::unexpected(got.error());
  if (!waited) {
    // Whatever wrote the bytes before, done before the copy reads them. The
    // release's diagnostics-only `Wait::Dump` is the same global barrier as
    // CopyBefore (ALL/COMMON to COPY/COMMON).
    barriers::wait(&list, list::Wait::CopyBefore);
    waited = true;
  }
  commands->CopyBufferRegion(got->buffer.get(), got->offset, src, *offset, static_cast<u64>(len));
  return got->dest;
}

void constants(const list::HostList& list, const Config& c, Exec& exec, std::string place, u64 address, u32 size,
               bool& waited) {
  const bool fits = with_alloc([&](AllocState& a) {
    frame_turn(a, exec.record_frame);
    if (a.consts >= c.consts) return false;
    a.consts += 1;
    return true;
  });
  if (!fits) {
    add(at::CONSTS_CAP, 1);
    return;
  }
  add(at::CONSTS, 1);
  const u32 kept = std::min(size, kConstMax);
  add(at::CONSTS_CUT, kept < size ? 1 : 0);
  std::vector<u8> bind(kept, 0);
  const PassrecHooks h = use_hooks();
  if (h.host_read_title == nullptr || !h.host_read_title(address, std::span<u8>(bind))) bind.clear();
  const usize k = exec.consts.size();
  std::expected<Dest, const char*> card = card_constants(list, exec, k, address, kept, waited);
  if (card) {
    add(at::CARD, 1);
  } else {
    add(at::CARD_NONE, 1);
  }
  detail::ConstRange range;
  range.place = std::move(place);
  range.address = address;
  range.size = kept;
  range.view = size;
  range.bind = std::move(bind);
  range.card = std::move(card);
  exec.consts.push_back(std::move(range));
}

// Records a copy of subresource 0 of `tex` (in the layout the list's last use
// of it needs) on `list`, into the ring or the pool.
TexCopy texture(const list::HostList& list, const Config& c, const std::shared_ptr<resource::HostTexture>& tex,
                const char* role, std::string place, usize resource, u64 exec, u64 record_frame) {
  const usize host_key = reinterpret_cast<usize>(tex.get());
  const D3D12_RESOURCE_DESC d = tex->texture->GetDesc();
  const bool three = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
  const u32 depth = three ? static_cast<u32>(d.DepthOrArraySize) : 1;
  TexCopy copy;
  copy.role = role;
  copy.place = std::move(place);
  copy.resource = resource;
  copy.host = host_key;
  copy.format = static_cast<u32>(d.Format);
  copy.size = {static_cast<u32>(d.Width), d.Height, static_cast<u32>(d.DepthOrArraySize)};
  copy.boxed = {0, 0, static_cast<u32>(d.Width), d.Height};
  copy.outcome.kind = Outcome::Kind::Refused;
  copy.outcome.why = "not copied";
  const auto refuse = [](TexCopy cp, const char* why, usize counter) {
    add(counter, 1);
    cp.outcome.kind = Outcome::Kind::Refused;
    cp.outcome.why = why;
    return cp;
  };
  if (d.SampleDesc.Count > 1 || d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
    return refuse(copy, "multisampled or a buffer", at::KIND);
  }
  const PassrecHooks h = use_hooks();
  const std::optional<u32> state =
      h.list_last_use != nullptr ? h.list_last_use(&list, tex) : std::nullopt;
  if (!state) return refuse(copy, "the list has no use of it", at::STATE);
  copy.state = *state;
  const bool toggle = g_toggle.load(std::memory_order_relaxed);
  // Copied once a frame as an input, once a session as an asset texture (one
  // the host neither renders to nor writes) in the toggle.
  const bool asset = toggle && (tex->flags() & 0x7u) == 0;
  {
    const auto earlier = with_alloc([&](AllocState& a)
                                        -> std::optional<std::pair<std::pair<u64, std::string>, bool>> {
      frame_turn(a, record_frame);
      if (asset) {
        const auto it = a.assets.find({resource, host_key});
        if (it != a.assets.end()) return std::make_pair(it->second, true);
      }
      if (std::string_view(role) == "in") {
        const auto it = a.inputs.find(host_key);
        if (it != a.inputs.end()) return std::make_pair(it->second, false);
      }
      return std::nullopt;
    });
    if (earlier) {
      add(earlier->second ? at::ASSET : at::SAME, 1);
      copy.outcome.kind = Outcome::Kind::Same;
      copy.outcome.same_exec = earlier->first.first;
      copy.outcome.same_place = earlier->first.second;
      return copy;
    }
  }
  constexpr u32 kDepthStencil = 0x2;
  const bool depth_stencil = (static_cast<u32>(d.Flags) & kDepthStencil) != 0;
  // A depth texture is copied whole (the crop cannot take a box of one): tens
  // of megabytes a copy, left out with `LARP_RECORD_DEPTH=0`.
  if (depth_stencil && !c.depth) return refuse(copy, "depth textures are left out", at::KIND);
  copy.boxed = detail::crop_box(c, static_cast<u32>(d.Width), d.Height, detail::compressed(copy.format),
                                depth_stencil);
  const bool whole =
      copy.boxed == std::array<u32, 4>{0, 0, static_cast<u32>(d.Width), d.Height};
  host::Host* host_device = host::host();
  if (host_device == nullptr) return refuse(copy, "no host", at::KIND);
  D3D12_RESOURCE_DESC shape = d;
  shape.Width = copy.boxed[2];
  shape.Height = copy.boxed[3];
  shape.DepthOrArraySize = three ? d.DepthOrArraySize : 1;
  shape.MipLevels = 1;
  shape.Alignment = 0;
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
  u32 rows = 0;
  u64 row_bytes = 0;
  u64 total = 0;
  host_device->device->GetCopyableFootprints(&shape, 0, 1, 0, &fp, &rows, &row_bytes, &total);
  if (total == 0 || total == std::numeric_limits<u64>::max() || rows == 0) {
    return refuse(copy, "no footprint", at::KIND);
  }
  copy.footprint = static_cast<u32>(fp.Footprint.Format);
  copy.pitch = fp.Footprint.RowPitch;
  copy.rows = rows * depth;
  const u64 len = static_cast<u64>(copy.pitch) * copy.rows;
  const std::string tail = copy.tail(exec);
  const std::array<u32, 5> header = copy.header();
  // The list must be there before anything is allocated for the copy: with
  // no list hook the part is not there, and nothing is allocated for it.
  ID3D12GraphicsCommandList* commands = h.list_commands != nullptr ? h.list_commands(&list) : nullptr;
  if (commands == nullptr) return refuse(copy, "no list", at::ROOM);
  struct GotError {
    const char* why;
    usize counter;
  };
  const auto got = with_alloc([&](AllocState& a) -> std::expected<Allocated, GotError> {
    frame_turn(a, record_frame);
    if (a.copies >= c.copies) {
      return std::unexpected(GotError{"the frame's copies were at the cap", at::CAP});
    }
    AllocResult made = alloc(a, len, record_frame, tail, std::optional<std::array<u32, 5>>(header));
    if (!made) {
      const std::string_view why = made.error();
      const usize counter =
          why == "the ring was being saved"
              ? at::FROZEN
              : (why == "the frame's copies were dropped" || why == "the writer was behind" ||
                 why == "the pool was empty")
                    ? at::DROPPED
                    : at::ROOM;
      return std::unexpected(GotError{made.error(), counter});
    }
    a.copies += 1;
    // An input is copied again after a watched execution wrote it.
    if (std::string_view(role) == "in") {
      a.inputs[host_key] = {exec, copy.place};
    } else {
      a.inputs.erase(host_key);
    }
    if (asset) a.assets[{resource, host_key}] = {exec, copy.place};
    return *std::move(made);
  });
  if (!got) return refuse(copy, got.error().why, got.error().counter);
  const Buffer into = got->buffer;
  const u64 offset = got->offset;
  const Dest dest = got->dest;
  fp.Offset = offset;
  const D3D12_BOX boxed{static_cast<UINT>(copy.boxed[0]), static_cast<UINT>(copy.boxed[1]), 0,
                        static_cast<UINT>(copy.boxed[0] + copy.boxed[2]),
                        static_cast<UINT>(copy.boxed[1] + copy.boxed[3]), depth};
  const std::optional<std::array<barriers::Texture, 2>> moved = read_first(tex->texture, *state, depth_stencil);
  if (moved) barriers::record_textures(commands, std::span<const barriers::Texture>(&(*moved)[0], 1));
  D3D12_TEXTURE_COPY_LOCATION to{};
  to.pResource = into.get();
  to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  to.PlacedFootprint = fp;
  D3D12_TEXTURE_COPY_LOCATION from{};
  from.pResource = tex->texture;
  from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  from.SubresourceIndex = 0;
  commands->CopyTextureRegion(&to, 0, 0, 0, &from, whole ? nullptr : &boxed);
  if (moved) barriers::record_textures(commands, std::span<const barriers::Texture>(&(*moved)[1], 1));
  add(at::COPIES, 1);
  add(at::COPY_BYTES, len);
  copy.outcome.kind = Outcome::Kind::Copied;
  copy.outcome.dest = dest;
  return copy;
}

// Forward declarations for the parts defined further down.
void save(u64 frame, u64 named, u32 n, const std::string& why);
void constant_files(const std::filesystem::path& folder, const Frame& f);
std::optional<std::filesystem::path> session_folder();
void trigger(u64 frame, std::string why, u64 named);
void toggle_on(const Config& c, u64 frame);
void toggle_off(u64 frame, const std::string& why);
void close_toggle_frames(u64 upto);
std::optional<std::tuple<u64, u32, f32>> flash_poll();

}  // namespace

std::optional<Token> before(const list::HostList& list, const pipeline::HostPipeline& p,
                            std::function<std::string()> what, std::function<std::vector<Named>()> views,
                            std::span<const usize> targets, std::optional<std::pair<usize, bool>> depth) {
  const Config* c = detail::config();
  if (c == nullptr) return std::nullopt;
  const auto found = watched(p);
  if (!found) return std::nullopt;
  const usize entry = std::get<0>(*found);
  const bool textures = std::get<1>(*found);
  const PassrecHooks h = use_hooks();
  if (h.list_id == nullptr) return std::nullopt;
  add(at::WATCHED, 1);
  const u64 record_frame = queue::presented() + 1;
  bool full = false;
  {
    const std::lock_guard lock(g_firsts_mu);
    if (g_firsts.size() < c->watch.size()) g_firsts.resize(c->watch.size(), {0, 0});
    std::pair<u64, u32>& f = g_firsts[entry];
    if (f.first < record_frame) f = {record_frame, 0};
    f.second += 1;
    full = f.second <= c->first;
  }
  const u64 id = g_next.fetch_add(1, std::memory_order_relaxed);
  const u64 list_id = h.list_id(&list);
  std::string program;
  {
    bool first = true;
    for (const pipeline::Stage& s : p.stages) {
      if (!s.shader) continue;
      if (!first) program += ',';
      first = false;
      program += s.shader->stage;
      program += ':';
      program += s.shader->hash;
    }
  }
  const bool toggle = g_toggle.load(std::memory_order_relaxed);
  Exec exec;
  exec.id = id;
  exec.program = program;
  exec.what = what();
  exec.list = list_id;
  exec.record_frame = record_frame;
  exec.toggle = toggle;
  exec.full = full;
  std::vector<std::tuple<std::shared_ptr<resource::HostTexture>, std::string, usize>> outputs;
  if (full) {
    add(at::FULL, 1);
    const std::vector<Named> named = views();
    bool waited = false;
    std::vector<std::pair<u64, u32>> seen;
    for (const Named& n : named) {
      const auto* constant = std::get_if<descriptor::Constant>(&n.view);
      if (constant == nullptr) continue;
      const std::pair<u64, u32> key{constant->address, constant->size};
      if (std::find(seen.begin(), seen.end(), key) != seen.end()) continue;
      seen.push_back(key);
      const std::string place =
          std::format("{} t{}+{} cbv", n.stage, static_cast<u32>(n.slot), n.entry);
      constants(list, *c, exec, place, constant->address, constant->size, waited);
    }
    if (waited) {
      // The copies' reads done before the execution may write the bytes.
      barriers::wait(&list, list::Wait::CopyAfter);
    }
    if (textures) {
      using Out = std::tuple<std::shared_ptr<resource::HostTexture>, std::string, usize>;
      std::vector<Out> inputs;
      const auto named_twice = [](const std::vector<Out>& list,
                                  const std::shared_ptr<resource::HostTexture>& tex) {
        for (const Out& t : list) {
          if (std::get<0>(t).get() == tex.get()) return true;
        }
        return false;
      };
      for (const Named& n : named) {
        const auto t = texture_of(n.view);
        if (!t) continue;
        const auto tex = host_texture(t->first, t->second);
        if (!tex) continue;
        const std::string place = std::format("{} t{}+{} {}", n.stage, static_cast<u32>(n.slot), n.entry,
                                              t->second ? "uav" : "srv");
        if (!named_twice(inputs, tex)) inputs.emplace_back(tex, place, t->first);
        if (t->second && !named_twice(outputs, tex)) outputs.emplace_back(tex, place, t->first);
      }
      for (usize i = 0; i < targets.size(); ++i) {
        const usize t = targets[i];
        if (t == 0) continue;
        if (std::shared_ptr<resource::HostTexture> tex =
                resource::host_copy_made(reinterpret_cast<object::This>(t))) {
          outputs.emplace_back(std::move(tex), std::format("target {}", i), t);
        }
      }
      if (depth && depth->first != 0) {
        if (std::shared_ptr<resource::HostTexture> tex =
                resource::host_copy_made(reinterpret_cast<object::This>(depth->first))) {
          if (depth->second) {
            outputs.emplace_back(std::move(tex), std::string("depth"), depth->first);
          } else {
            inputs.emplace_back(std::move(tex), std::string("depth (tested)"), depth->first);
          }
        }
      }
      for (const Out& in : inputs) {
        exec.copies.push_back(texture(list, *c, std::get<0>(in), "in", std::get<1>(in), std::get<2>(in), id,
                                     record_frame));
      }
    }
  } else {
    add(at::COUNTED, 1);
  }
  {
    const std::lock_guard lock(g_pending_mu);
    auto& execs = g_pending.emplace()[list_id];
    exec.pos = static_cast<u32>(execs.size());
    execs.push_back(std::move(exec));
  }
  return Token{list_id, id, record_frame, std::move(outputs)};
}

void clear(const list::HostList& list, usize resource, std::function<std::string()> what) {
  if (detail::config() == nullptr) return;
  const PassrecHooks h = use_hooks();
  if (h.list_id == nullptr) return;
  const u64 list_id = h.list_id(&list);
  Exec exec;
  exec.id = g_next.fetch_add(1, std::memory_order_relaxed);
  exec.program = std::format("clear:{:#x}", resource);
  exec.what = what();
  exec.list = list_id;
  exec.record_frame = queue::presented() + 1;
  exec.toggle = g_toggle.load(std::memory_order_relaxed);
  exec.full = true;
  const std::lock_guard lock(g_pending_mu);
  auto& execs = g_pending.emplace()[list_id];
  exec.pos = static_cast<u32>(execs.size());
  execs.push_back(std::move(exec));
}

void after(const list::HostList& list, std::optional<Token> token) {
  if (!token) return;
  const Config* c = detail::config();
  if (c == nullptr) return;
  if (token->outputs.empty()) return;
  std::vector<TexCopy> copies;
  copies.reserve(token->outputs.size());
  for (const auto& out : token->outputs) {
    copies.push_back(texture(list, *c, std::get<0>(out), "out", std::get<1>(out), std::get<2>(out), token->id,
                             token->record_frame));
  }
  const std::lock_guard lock(g_pending_mu);
  if (!g_pending) return;
  auto it = g_pending->find(token->list);
  if (it == g_pending->end()) return;
  for (auto e = it->second.rbegin(); e != it->second.rend(); ++e) {
    if (e->id == token->id) {
      e->copies.insert(e->copies.end(), std::make_move_iterator(copies.begin()),
                       std::make_move_iterator(copies.end()));
      return;
    }
  }
}

namespace {

// ---------------------------------------------------------------------------
// The submit thread

std::mutex g_in_submission_mu;
std::pair<u64, u32> g_in_submission{0, 0};

}  // namespace

void submitted(const list::HostList& list) {
  if (!on()) return;
  const PassrecHooks h = use_hooks();
  if (h.list_id == nullptr) return;
  const u64 ordinal = host::started();
  u32 in_submission = 0;
  {
    const std::lock_guard lock(g_in_submission_mu);
    if (g_in_submission.first != ordinal) g_in_submission = {ordinal, 0};
    g_in_submission.second += 1;
    in_submission = g_in_submission.second - 1;
  }
  std::optional<std::vector<Exec>> taken;
  {
    const std::lock_guard lock(g_pending_mu);
    if (g_pending) {
      auto it = g_pending->find(h.list_id(&list));
      if (it != g_pending->end()) {
        taken = std::move(it->second);
        g_pending->erase(it);
      }
    }
  }
  if (!taken) return;
  const u64 frame = queue::presented() + 1;
  const std::optional<std::filesystem::path> folder = session_folder();
  for (Exec& e : *taken) {
    e.submission = ordinal;
    e.in_submission = in_submission;
    e.frame = frame;
    for (detail::ConstRange& k : e.consts) {
      std::vector<u8> now(k.size, 0);
      if (h.host_read_title != nullptr && h.host_read_title(k.address, std::span<u8>(now))) {
        k.submit = std::move(now);
      } else {
        k.submit.reset();
      }
    }
    // A toggle's execution after its session ended goes with the ring's.
    e.toggle = e.toggle && folder.has_value();
  }
  if (folder) {
    with_alloc([&](AllocState& a) {
      const auto set = [&](const Dest& dest) {
        if (dest.kind != Dest::Kind::Pool) return;
        if (dest.chunk >= a.chunks.size()) return;
        Chunk& ch = a.chunks[dest.chunk];
        for (Entry& entry : ch.entries) {
          if (entry.offset == dest.offset) {
            entry.ordinal = ordinal;
            entry.path = *folder / std::format("f{}-{}", frame, entry.tail);
            return;
          }
        }
      };
      for (const Exec& e : *taken) {
        for (const TexCopy& t : e.copies) {
          if (t.outcome.kind == Outcome::Kind::Copied) set(t.outcome.dest);
        }
        for (const detail::ConstRange& k : e.consts) {
          if (k.card) set(*k.card);
        }
      }
    });
  }
  {
    const std::lock_guard lock(g_frames_mu);
    for (Exec& e : *taken) {
      std::deque<Frame>& into =
          e.toggle ? g_frames.toggle : g_frames.ring;
      Frame& f = frame_in(into, frame);
      if (e.full) {
        f.execs.push_back(std::move(e));
      } else {
        bool found = false;
        for (auto& c : f.counted) {
          if (std::get<0>(c) == e.program) {
            std::get<1>(c) += 1;
            std::get<3>(c) = ordinal;
            found = true;
            break;
          }
        }
        if (!found) f.counted.emplace_back(e.program, 1, ordinal, ordinal);
      }
    }
    while (g_frames.ring.size() > kRingFrames + 1) g_frames.ring.pop_front();
  }
}

void flip() {
  if (!on()) return;
  const u64 ordinal = host::started();
  const u64 frame = queue::presented() + 1;
  const std::lock_guard lock(g_frames_mu);
  std::deque<Frame>& into = g_toggle.load(std::memory_order_relaxed) ? g_frames.toggle : g_frames.ring;
  frame_in(into, frame).flips.push_back(ordinal);
}

void present_begins() {
  if (on()) g_present_at.store(host::started(), std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Keys and triggers

void key() { g_toggle_asked.store(true, std::memory_order_relaxed); }

void presented(u64 frame) {
  const Config* c = detail::config();
  if (c == nullptr) return;
  const u64 host_present = host::started();
  {
    const std::lock_guard lock(g_frames_mu);
    std::deque<Frame>& into = g_toggle.load(std::memory_order_relaxed) ? g_frames.toggle : g_frames.ring;
    Frame& f = frame_in(into, frame);
    f.present = g_present_at.load(std::memory_order_relaxed);
    f.host_present = host_present;
    // Also where no watched execution is submitted (`submitted` trims too):
    // the ring holds the frames kept and the one in hand.
    while (g_frames.ring.size() > kRingFrames + 1) g_frames.ring.pop_front();
  }
  // What was left on lists never submitted.
  {
    const std::lock_guard lock(g_pending_mu);
    if (g_pending) {
      u64 lost = 0;
      for (auto it = g_pending->begin(); it != g_pending->end();) {
        const bool old = it->second.empty() || it->second.back().record_frame + kGiveUp < frame;
        if (old) {
          lost += it->second.size();
          it = g_pending->erase(it);
        } else {
          ++it;
        }
      }
      add(at::PENDING_LOST, lost);
    }
  }
  if (g_toggle_asked.exchange(false, std::memory_order_relaxed)) {
    if (g_toggle.load(std::memory_order_relaxed)) {
      toggle_off(frame, "F8");
    } else {
      toggle_on(*c, frame);
    }
  }
  const std::optional<std::tuple<u64, u32, f32>> flash = c->flash ? flash_poll() : std::nullopt;
  if (flash) {
    g_triggers[0].fetch_add(1, std::memory_order_relaxed);
    const u64 at_frame = std::get<0>(*flash);
    trigger(frame,
            std::format("a flash in frame {} ({} blocks, score {}), found at the present of frame {}", at_frame,
                        std::get<1>(*flash), fixed(std::get<2>(*flash), 3), frame),
            at_frame);
  }
  if (g_toggle.load(std::memory_order_relaxed)) {
    close_toggle_frames(frame);
    const u64 written = g_session_written.load(std::memory_order_relaxed);
    if (written > c->session_cap) {
      toggle_off(frame, "the session's bytes on disk reached LARP_RECORD_TOGGLE_GB");
    }
  }
}

namespace {

void trigger(u64 frame, std::string why, u64 named) {
  std::optional<u32> allowed;
  {
    const std::lock_guard lock(g_saves_mu);
    const bool ok = !g_toggle.load(std::memory_order_relaxed) && g_saves.written < kMostSaves &&
                    frame >= g_saves.armed_at;
    if (ok) {
      g_saves.written += 1;
      g_saves.armed_at = frame + kRearm;
      allowed = g_saves.written;
    }
  }
  if (allowed) {
    save(frame, named, *allowed, why);
  } else {
    if (g_triggers[1].fetch_add(1, std::memory_order_relaxed) < 16) {
      log_text(Level::Debug, kModule,
               std::format("pass recorder: {}; not saved (no saves left, not re-armed, or continuous recording on)",
                           why));
    }
  }
}

// The folder records go under: the run's capture folder, else the data
// folder, else the working folder.
std::filesystem::path base() {
  const PassrecHooks h = use_hooks();
  if (h.capture_folder != nullptr) {
    if (auto folder = h.capture_folder()) return *folder;
  }
  if (const char* data = std::getenv("LARP_DATA_DIR")) return std::filesystem::path(data);
  return std::filesystem::path(".");
}

// ---------------------------------------------------------------------------
// The writer

struct Job {
  bool append = false;
  std::filesystem::path path;
  std::optional<std::array<u32, 5>> head;
  std::vector<u8> bytes;
  std::string text;

  [[nodiscard]] u64 size() const noexcept { return append ? text.size() : bytes.size(); }
};

struct Writer {
  std::mutex mu;
  std::condition_variable cv;
  std::deque<Job> jobs;
  // No thread runs (its spawn failed): `send` drops its jobs, as the Rust's
  // disconnected channel does.
  std::atomic<bool> failed{false};
};

void write_chunks();

void run_job(Job& job) {
  if (job.append) {
    detail::append(job.path, job.text);
  } else {
    (void)detail::write_file(job.path, job.head, job.bytes);
  }
}

void write_loop(Writer& w) {
  for (;;) {
    Job job;
    bool any = false;
    {
      std::unique_lock lock(w.mu);
      w.cv.wait_for(lock, std::chrono::milliseconds(4), [&] { return !w.jobs.empty(); });
      if (!w.jobs.empty()) {
        job = std::move(w.jobs.front());
        w.jobs.pop_front();
        any = true;
      }
    }
    if (any) {
      run_job(job);
      g_queued.fetch_sub(job.size(), std::memory_order_relaxed);
      for (;;) {
        Job next;
        {
          const std::lock_guard lock(w.mu);
          if (w.jobs.empty()) break;
          next = std::move(w.jobs.front());
          w.jobs.pop_front();
        }
        run_job(next);
        g_queued.fetch_sub(next.size(), std::memory_order_relaxed);
      }
    }
    write_chunks();
  }
}

Writer& writer() {
  static Writer* w = [] {
    auto* p = new Writer();
    try {
      std::thread([p] { write_loop(*p); }).detach();
    } catch (const std::system_error& e) {
      p->failed.store(true, std::memory_order_relaxed);
      log_text(Level::Warn, kModule,
               std::format("pass recorder: no writer thread; nothing is saved (error {})", e.what()));
    }
    return p;
  }();
  return *w;
}

void send(Job job) {
  const u64 bytes = job.size();
  g_queued.fetch_add(bytes, std::memory_order_relaxed);
  add(at::QUEUED_BYTES, bytes);
  Writer& w = writer();
  if (w.failed.load(std::memory_order_relaxed)) {
    // No thread will ever take it: drop it and give the bytes back.
    g_queued.fetch_sub(bytes, std::memory_order_relaxed);
    return;
  }
  {
    const std::lock_guard lock(w.mu);
    w.jobs.push_back(std::move(job));
  }
  w.cv.notify_one();
}

}  // namespace

namespace detail {

u64 write_file(const std::filesystem::path& path, std::optional<std::array<u32, 5>> head,
               std::span<const u8> bytes) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  bool ok = static_cast<bool>(f);
  if (ok && head) {
    f.write("PRB1", 4);
    for (const u32 w : *head) {
      const u8 b[4] = {static_cast<u8>(w), static_cast<u8>(w >> 8), static_cast<u8>(w >> 16),
                       static_cast<u8>(w >> 24)};
      f.write(reinterpret_cast<const char*>(b), 4);
    }
    ok = static_cast<bool>(f);
  }
  if (ok && !bytes.empty()) {
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    ok = static_cast<bool>(f);
  }
  if (!ok) {
    static std::atomic<u32> said{0};
    if (said.fetch_add(1, std::memory_order_relaxed) < 8) {
      log_text(Level::Warn, kModule, std::format("pass recorder: a file was not written (path {})", path.string()));
    }
    return 0;
  }
  const u64 n = bytes.size() + (head ? 24 : 0);
  add(at::WRITTEN_BYTES, n);
  g_session_written.fetch_add(n, std::memory_order_relaxed);
  return n;
}

void append(const std::filesystem::path& path, std::string_view text) {
  std::ofstream f(path, std::ios::binary | std::ios::app);
  if (!f) return;
  f.write(text.data(), static_cast<std::streamsize>(text.size()));
}

u64 queued_bytes() { return g_queued.load(std::memory_order_relaxed); }

u64 counted(u32 index) { return g_counts[index].load(std::memory_order_relaxed); }

}  // namespace detail

namespace {

// The toggle's chunks whose copies have all run on the card (or whose lists
// were never submitted): written out and given back to the pool.
void write_chunks() {
  static std::atomic<u64> packs{0};
  const u64 finished = host::finished();
  const u64 now = queue::presented();
  std::vector<std::tuple<usize, Buffer, u64, std::vector<Entry>>> ready;
  with_alloc([&](AllocState& a) {
    for (usize i = 0; i < a.chunks.size(); ++i) {
      Chunk& ch = a.chunks[i];
      if (!ch.sealed) continue;
      if (!ch.busy || ch.writing) continue;
      const bool given_up = now > *ch.sealed + kGiveUp;
      // A dropped copy is still the card's to write until its list ran.
      bool done = true;
      for (const Entry& e : ch.entries) {
        if (!(e.ordinal ? *e.ordinal <= finished : given_up)) {
          done = false;
          break;
        }
      }
      if (done) {
        ch.writing = true;
        ready.emplace_back(i, ch.buffer, ch.used, std::move(ch.entries));
        ch.entries.clear();
      }
    }
  });
  for (auto& [i, buffer, used, entries] : ready) {
    void* data = nullptr;
    const D3D12_RANGE range{0, static_cast<SIZE_T>(used)};
    const bool mapped = buffer && SUCCEEDED(buffer->Map(0, &range, &data)) && data != nullptr;
    const std::string pack = std::format("pack-{}.bin", packs.fetch_add(1, std::memory_order_relaxed));
    std::string lines;
    std::optional<std::filesystem::path> folder;
    for (const Entry& e : entries) {
      const bool written = e.path && mapped && !e.dropped && e.ordinal && *e.ordinal <= finished;
      if (written) {
        const std::string name = e.path->filename().string();
        lines += std::format("{} {} {} {}", name, pack, e.offset, e.len);
        if (e.head) {
          for (const u32 w : *e.head) lines += std::format(" {}", w);
        }
        lines += '\n';
        if (!folder) folder = e.path->parent_path();
      } else {
        add(at::LOST, e.dropped ? 0 : 1);
      }
    }
    if (folder) {
      const auto bytes =
          std::span<const u8>(static_cast<const u8*>(data), static_cast<usize>(used));
      if (detail::write_file(*folder / pack, std::nullopt, bytes) > 0) {
        detail::append(*folder / "packs.txt", lines);
      }
    }
    if (mapped) {
      const D3D12_RANGE empty{0, 0};
      buffer->Unmap(0, &empty);
    }
    with_alloc([&](AllocState& a) {
      Chunk& ch = a.chunks[i];
      ch.used = 0;
      ch.busy = false;
      ch.sealed.reset();
      ch.writing = false;
    });
  }
}

// ---------------------------------------------------------------------------
// The ring's save

struct Saver {
  list::HostList* list = nullptr;
  Buffer staging;
};

std::mutex g_saver_mu;
std::optional<Saver> g_saver;

struct Read {
  u64 pos = 0;
  u64 len = 0;
  std::filesystem::path path;
  std::optional<std::array<u32, 5>> head;
};

usize read_back(const Buffer& ring, const std::vector<Read>& reads) {
  host::Host* host_dev = host::host();
  if (host_dev == nullptr) return 0;
  const PassrecHooks h = use_hooks();
  const std::lock_guard lock(g_saver_mu);
  if (!g_saver) {
    list::HostList* list = h.host_new_closed_list != nullptr ? h.host_new_closed_list() : nullptr;
    Buffer staging = make_buffer(D3D12_HEAP_TYPE_READBACK, kStaging, D3D12_RESOURCE_STATE_COPY_DEST);
    if (list != nullptr && staging) {
      g_saver = Saver{list, std::move(staging)};
    } else if (list != nullptr && h.list_drop != nullptr) {
      h.list_drop(list);
    }
  }
  if (!g_saver) {
    log_text(Level::Warn, kModule, "pass recorder: no list or read-back buffer for a save");
    return 0;
  }
  Saver& s = *g_saver;
  if (h.list_reset == nullptr || h.list_close == nullptr || h.list_commands == nullptr ||
      h.host_execute == nullptr) {
    log_text(Level::Warn, kModule, "pass recorder: no list or read-back buffer for a save");
    return 0;
  }
  usize done = 0;
  usize i = 0;
  while (i < reads.size()) {
    // A batch: what fits the staging buffer; a copy larger than it alone,
    // through a buffer of its own.
    usize end = i;
    u64 used = 0;
    while (end < reads.size() && detail::next_multiple_of(used, kAlign) + reads[end].len <= kStaging) {
      used = detail::next_multiple_of(used, kAlign) + reads[end].len;
      end += 1;
    }
    Buffer own;
    bool own_used = false;
    if (end == i) {
      own = make_buffer(D3D12_HEAP_TYPE_READBACK, reads[i].len, D3D12_RESOURCE_STATE_COPY_DEST);
      own_used = true;
      end = i + 1;
      if (!own) {
        i = end;
        continue;
      }
    }
    const Buffer& into = own_used ? own : s.staging;
    h.list_reset(s.list);
    ID3D12GraphicsCommandList* commands = h.list_commands(s.list);
    if (commands == nullptr) {
      i = end;
      continue;
    }
    std::vector<u64> at;
    at.reserve(end - i);
    u64 offset = 0;
    for (usize r = i; r < end; ++r) {
      offset = detail::next_multiple_of(offset, kAlign);
      commands->CopyBufferRegion(into.get(), offset, ring.get(), reads[r].pos, reads[r].len);
      at.push_back(offset);
      offset += reads[r].len;
    }
    h.list_close(s.list);
    const list::HostList* single = s.list;
    h.host_execute(std::span<const list::HostList*>(&single, 1));
    void* data = nullptr;
    const D3D12_RANGE range{0, static_cast<SIZE_T>(offset)};
    if (SUCCEEDED(into->Map(0, &range, &data)) && data != nullptr) {
      for (usize r = i; r < end; ++r) {
        const auto* p = static_cast<const u8*>(data) + at[r - i];
        std::vector<u8> bytes(p, p + reads[r].len);
        Job job;
        job.path = reads[r].path;
        job.head = reads[r].head;
        job.bytes = std::move(bytes);
        send(std::move(job));
        done += 1;
      }
      const D3D12_RANGE empty{0, 0};
      into->Unmap(0, &empty);
    }
    i = end;
  }
  return done;
}

void save(u64 frame, u64 named, u32 n, const std::string& why) {
  const auto started = std::chrono::steady_clock::now();
  std::vector<Frame> frames;
  {
    const std::lock_guard lock(g_frames_mu);
    usize count = 0;
    while (count < g_frames.ring.size() && g_frames.ring[count].frame <= frame) ++count;
    frames.reserve(count);
    for (usize i = 0; i < count; ++i) {
      frames.push_back(std::move(g_frames.ring.front()));
      g_frames.ring.pop_front();
    }
  }
  u64 head = 0, cap = 0;
  Buffer ring;
  {
    const bool any = with_alloc([&](AllocState& a) {
      a.frozen = true;
      if (a.ring) {
        ring = a.ring->buffer;
        head = a.ring->head;
        cap = a.ring->cap;
        return true;
      }
      return false;
    });
    if (!any) {
      with_alloc([](AllocState& a) { a.frozen = false; });
      log_text(Level::Debug, kModule, std::format("pass recorder: {}; nothing in the ring to save", why));
      return;
    }
  }
  const std::filesystem::path folder = base() / std::format("record-{}-{}", named, n);
  std::error_code ec;
  std::filesystem::create_directories(folder, ec);
  if (ec) {
    with_alloc([](AllocState& a) { a.frozen = false; });
    log_text(Level::Warn, kModule,
             std::format("pass recorder: no folder for the save (folder {})", folder.string()));
    return;
  }
  const auto valid = [head, cap](u64 pos) { return head <= pos + cap; };
  std::vector<Read> reads;
  for (const Frame& f : frames) {
    for (const Exec& e : f.execs) {
      for (const TexCopy& t : e.copies) {
        if (t.outcome.kind == Outcome::Kind::Copied && t.outcome.dest.kind == Dest::Kind::Ring &&
            valid(t.outcome.dest.pos)) {
          reads.push_back(Read{t.outcome.dest.pos % cap, t.outcome.dest.len,
                               folder / std::format("f{}-{}", e.frame, t.tail(e.id)), t.header()});
        }
      }
      for (usize k = 0; k < e.consts.size(); ++k) {
        const auto& card = e.consts[k].card;
        if (card && card->kind == Dest::Kind::Ring && valid(card->pos)) {
          reads.push_back(Read{card->pos % cap, card->len,
                               folder / std::format("f{}-e{}-c{}-card.bin", e.frame, e.id, k), std::nullopt});
        }
      }
    }
  }
  u64 total = 0;
  for (const Read& r : reads) total += r.len;
  const usize read = read_back(ring, reads);
  with_alloc([](AllocState& a) { a.frozen = false; });
  const std::function<bool(u64)> valid_fn = valid;
  const std::string index = detail::index_text(frames, "ring save", why, &valid_fn, {});
  Job job;
  job.path = folder / "index.txt";
  job.bytes.assign(index.begin(), index.end());
  send(std::move(job));
  for (const Frame& f : frames) constant_files(folder, f);
  g_triggers[2].fetch_add(1, std::memory_order_relaxed);
  const double held =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  log_text(Level::Debug, kModule,
           std::format(
               "pass recorder: {}: saved {} frames ({}..{}) to {}: {} of {} copies read back from the ring ({} MiB), "
               "the title held {:.1f} ms",
               why, frames.size(), frames.empty() ? 0 : frames.front().frame,
               frames.empty() ? 0 : frames.back().frame, folder.string(), read, reads.size(), total >> 20, held));
}

void constant_files(const std::filesystem::path& folder, const Frame& f) {
  auto [bytes, lines] = detail::constant_pack(f);
  if (bytes.empty()) return;
  Job write;
  write.path = folder / std::format("f{}-consts.bin", f.frame);
  write.bytes = std::move(bytes);
  send(std::move(write));
  Job add;
  add.append = true;
  add.path = folder / "packs.txt";
  add.text = std::move(lines);
  send(std::move(add));
}

}  // namespace

namespace detail {

std::string index_text(const std::vector<Frame>& frames, std::string_view kind, std::string_view why,
                       const std::function<bool(u64)>* valid, std::span<const u64> dropped) {
  std::string t;
  if (!kind.empty()) {
    t += std::format("# pass record: {}; {}\n", kind, why);
    const Config* c = config();
    t += std::format("# watched: {}\n", c != nullptr ? watched_spaces(*c) : std::string());
    t +=
        "# lines: frame <n> flips <ordinals> present <ordinal> host-present <ordinal>; exec <id> frame <n> submission "
        "<ordinal> list-in-submission <k> list <id> pos <p> recorded-at-frame <n> program <stage:hash,...> what "
        "<command> (a clear by the title: program clear:<title resource>, what its value); copy (file <name>|same-as "
        "exec <id> place <place>|refused <why>) role in|out place <place> resource <title> host <host texture> format "
        "<texture format> footprint <format> size <w>x<h>x<d> box <x>,<y>,<w>,<h> pitch <p> rows <r> state <hex>; "
        "constants place <place> address <hex> bytes <kept> view <size> bind <file|-> submission <file|-> card "
        "(<file>|- <why>); counted <program> <count> submissions <first>..<last>\n";
    t +=
        "# files: a name that is no file of the folder is a line of packs.txt: <name> <file> <first byte> <bytes>, and "
        "for a texture <box w> <box h> <footprint format> <pitch> <rows>\n";
  }
  const auto name = [valid, dropped](const Exec& e, const Dest& d, const std::string& tail) -> std::string {
    const bool there = valid != nullptr ? (d.kind == Dest::Kind::Ring ? (*valid)(d.pos) : false) : true;
    const bool dropped_here = std::find(dropped.begin(), dropped.end(), e.record_frame) != dropped.end();
    if (dropped_here) return "- dropped (the frame's copies were dropped)";
    if (there) return std::format("f{}-{}", e.frame, tail);
    return "- lost (overwritten in the ring, or recorded for continuous recording that had ended)";
  };
  for (const Frame& f : frames) {
    std::string flips;
    if (f.flips.empty()) {
      flips = "-";
    } else {
      for (usize i = 0; i < f.flips.size(); ++i) {
        if (i != 0) flips += ',';
        flips += std::format("{}", f.flips[i]);
      }
    }
    t += std::format("frame {} flips {} present {} host-present {}\n", f.frame, flips,
                     f.present ? std::format("{}", *f.present) : std::string("-"),
                     f.host_present ? std::format("{}", *f.host_present) : std::string("-"));
    std::vector<const Exec*> execs;
    execs.reserve(f.execs.size());
    for (const Exec& e : f.execs) execs.push_back(&e);
    std::stable_sort(execs.begin(), execs.end(), [](const Exec* a, const Exec* b) {
      return std::tuple(a->submission, a->in_submission, a->pos) <
             std::tuple(b->submission, b->in_submission, b->pos);
    });
    for (const Exec* e : execs) {
      t += std::format(
          "exec {} frame {} submission {} list-in-submission {} list {} pos {} recorded-at-frame {} program {} what {}\n",
          e->id, e->frame, e->submission, e->in_submission, e->list, e->pos, e->record_frame, e->program, e->what);
      for (const TexCopy& c : e->copies) {
        std::string file;
        if (c.outcome.kind == Outcome::Kind::Copied) {
          const std::string n = name(*e, c.outcome.dest, c.tail(e->id));
          file = n.starts_with('-') ? n : "file " + n;
        } else if (c.outcome.kind == Outcome::Kind::Same) {
          file = std::format("same-as exec {} place {}", c.outcome.same_exec, c.outcome.same_place);
        } else {
          file = std::format("refused {}", c.outcome.why);
        }
        t += std::format(
            "  copy {} role {} place {} resource {:#x} host {:#x} format {} footprint {} size {}x{}x{} box "
            "{},{},{},{} pitch {} rows {} state {:#x}\n",
            file, c.role, c.place, c.resource, c.host, c.format, c.footprint, c.size[0], c.size[1], c.size[2],
            c.boxed[0], c.boxed[1], c.boxed[2], c.boxed[3], c.pitch, c.rows, c.state);
      }
      for (usize k = 0; k < e->consts.size(); ++k) {
        const ConstRange& c = e->consts[k];
        std::string card;
        if (c.card) {
          card = name(*e, *c.card, std::format("e{}-c{}-card.bin", e->id, k));
        } else {
          card = std::format("- {}", c.card.error());
        }
        const std::string bind =
            c.bind.empty() ? "- (not readable)" : std::format("f{}-e{}-c{}-bind.bin", e->frame, e->id, k);
        const std::string submit =
            c.submit ? std::format("f{}-e{}-c{}-submit.bin", e->frame, e->id, k) : "- (not readable)";
        t += std::format("  constants place {} address {:#x} bytes {} view {} bind {} submission {} card {}\n",
                         c.place, c.address, c.size, c.view, bind, submit, card);
      }
    }
    for (const auto& [program, n, first, last] : f.counted) {
      t += std::format("counted {} {} submissions {}..{}\n", program, n, first, last);
    }
  }
  return t;
}

std::pair<std::vector<u8>, std::string> constant_pack(const Frame& f) {
  const std::string pack = std::format("f{}-consts.bin", f.frame);
  std::vector<u8> bytes;
  std::string lines;
  const auto put = [&](const std::string& name, std::span<const u8> b) {
    lines += std::format("{} {} {} {}\n", name, pack, bytes.size(), b.size());
    bytes.insert(bytes.end(), b.begin(), b.end());
  };
  for (const Exec& e : f.execs) {
    for (usize k = 0; k < e.consts.size(); ++k) {
      const ConstRange& c = e.consts[k];
      if (!c.bind.empty()) put(std::format("f{}-e{}-c{}-bind.bin", e.frame, e.id, k), c.bind);
      if (c.submit) put(std::format("f{}-e{}-c{}-submit.bin", e.frame, e.id, k), *c.submit);
    }
  }
  return {std::move(bytes), std::move(lines)};
}

std::optional<std::tuple<u64, u32, f32>> flash_step(std::deque<std::pair<u64, std::vector<f32>>>& history, u64 frame,
                                                    std::vector<f32> means, f32& best) {
  if (!history.empty() &&
      (history.back().first + 1 != frame || history.back().second.size() != means.size())) {
    history.clear();
  }
  history.emplace_back(frame, std::move(means));
  while (history.size() > 3) history.pop_front();
  if (history.size() < 3) return std::nullopt;
  const std::vector<f32>& a = history[0].second;
  const std::vector<f32>& b = history[1].second;
  const std::vector<f32>& c = history[2].second;
  u32 blocks = 0;
  f32 local_best = 0.0f;
  for (usize i = 0; i < b.size(); ++i) {
    const f32 d1 = std::abs(b[i] - a[i]);
    const f32 d2 = std::abs(b[i] - c[i]);
    const f32 d3 = std::abs(a[i] - c[i]);
    if (d3 < kAgree) {
      const f32 score = std::min(d1, d2);
      local_best = std::max(local_best, score);
      if (d1 > kJump && d2 > kJump) blocks += 1;
    }
  }
  if (local_best > best) best = local_best;
  if (blocks >= kFlashBlocks) return std::tuple<u64, u32, f32>{history[1].first, blocks, local_best};
  return std::nullopt;
}

}  // namespace detail

namespace {

// ---------------------------------------------------------------------------
// The toggle

std::optional<std::filesystem::path> session_folder() {
  const std::lock_guard lock(g_session_mu);
  if (!g_session) return std::nullopt;
  return g_session->folder;
}

void toggle_on(const Config& c, u64 frame) {
  const u64 first = frame + 1;
  const std::filesystem::path folder = base() / std::format("record-toggle-{}", first);
  std::error_code ec;
  std::filesystem::create_directories(folder, ec);
  if (ec) {
    log_text(Level::Warn, kModule,
             std::format("pass recorder: no folder for continuous recording (folder {})", folder.string()));
    return;
  }
  const usize made = with_alloc([&](AllocState& a) {
    const usize want = static_cast<usize>(std::max<u64>(c.pool / c.chunk, 2));
    while (a.chunks.size() < want) {
      Buffer buffer = make_buffer(D3D12_HEAP_TYPE_READBACK, c.chunk, D3D12_RESOURCE_STATE_COPY_DEST);
      if (!buffer) break;
      Chunk chunk;
      chunk.buffer = std::move(buffer);
      a.chunks.push_back(std::move(chunk));
    }
    a.assets.clear();
    a.dropped.clear();
    a.dropped_now = false;
    return a.chunks.size();
  });
  if (made == 0) {
    log_text(Level::Warn, kModule, "pass recorder: no read-back buffers for continuous recording");
    return;
  }
  g_session_written.store(0, std::memory_order_relaxed);
  const std::string header =
      detail::index_text({}, "continuous recording", std::format("from frame {}", first), nullptr, {});
  Job job;
  job.path = folder / "index.txt";
  job.bytes.assign(header.begin(), header.end());
  send(std::move(job));
  {
    const std::lock_guard lock(g_session_mu);
    g_session = Session{folder, first};
  }
  // Writer started before any chunk is sealed.
  (void)writer();
  g_toggle.store(true, std::memory_order_relaxed);
  log_text(Level::Debug, kModule,
           std::format("pass recorder: continuous recording on from frame {} into {} ({} read-back chunks of {} MiB)",
                       first, folder.string(), made, c.chunk >> 20));
}

void close_toggle_frames(u64 upto);

void toggle_off(u64 frame, const std::string& why) {
  g_toggle.store(false, std::memory_order_relaxed);
  with_alloc([](AllocState& a) { seal(a); });
  // The frames left: closed as they are (their executions were recorded before
  // the toggle went off).
  close_toggle_frames(std::numeric_limits<u64>::max());
  std::optional<Session> s;
  {
    const std::lock_guard lock(g_session_mu);
    s = std::move(g_session);
    g_session.reset();
  }
  if (s) {
    log_text(Level::Debug, kModule,
             std::format(
                 "pass recorder: continuous recording off at frame {} ({}): frames {}..{} in {}, {} MiB written so far "
                 "(the writer finishes the rest)",
                 frame, why, s->first, frame, s->folder.string(),
                 g_session_written.load(std::memory_order_relaxed) >> 20));
  }
}

void close_toggle_frames(u64 upto) {
  const auto folder = session_folder();
  if (!folder) return;
  std::vector<Frame> closing;
  {
    const std::lock_guard lock(g_frames_mu);
    usize count = 0;
    while (count < g_frames.toggle.size() && g_frames.toggle[count].frame <= upto) ++count;
    closing.reserve(count);
    for (usize i = 0; i < count; ++i) {
      closing.push_back(std::move(g_frames.toggle.front()));
      g_frames.toggle.pop_front();
    }
  }
  if (closing.empty()) return;
  add(at::TOGGLE_FRAMES, closing.size());
  std::vector<u64> dropped = with_alloc([](AllocState& a) { return a.dropped; });
  const std::string text = detail::index_text(closing, "", "", nullptr, dropped);
  Job job;
  job.append = true;
  job.path = *folder / "index.txt";
  job.text = text;
  send(std::move(job));
  for (const Frame& f : closing) constant_files(*folder, f);
}

// ---------------------------------------------------------------------------
// The flash detector

struct Slot {
  Buffer buffer;
  u64 bytes = 0;
  u64 frame = 0;
  // The submission that copies the rows (0: not sent yet).
  u64 ordinal = 0;
  bool pending = false;
  u32 width = 0;
  u32 format = 0;
  u64 stride = 0;
};

struct Rows {
  std::vector<Slot> slots;
  // The slot the present in hand recorded into.
  std::optional<usize> last;
  // Block means of the latest frames read, in frame order.
  std::deque<std::pair<u64, std::vector<f32>>> history;
  bool said = false;
};

std::mutex g_rows_mu;
std::optional<Rows> g_rows;

std::optional<u64> bytes_per_texel(u32 format) {
  switch (format) {
    case 24:
    case 28:
    case 29:
    case 87:
    case 91: return 4;
    case 10: return 8;
    default: return std::nullopt;
  }
}

std::optional<std::tuple<u64, u32, f32>> flash_poll() {
  const u64 finished = host::finished();
  const std::lock_guard lock(g_rows_mu);
  if (!g_rows) return std::nullopt;
  Rows& r = *g_rows;
  std::vector<std::pair<u64, std::vector<f32>>> read;
  for (Slot& s : r.slots) {
    if (!(s.pending && s.ordinal != 0 && s.ordinal <= finished)) continue;
    s.pending = false;
    const auto bpp = bytes_per_texel(s.format);
    if (!bpp) continue;
    void* data = nullptr;
    const u64 len = s.stride * kFlashRows;
    const D3D12_RANGE range{0, static_cast<SIZE_T>(len)};
    if (!s.buffer || FAILED(s.buffer->Map(0, &range, &data)) || data == nullptr) continue;
    const auto* bytes = static_cast<const u8*>(data);
    const usize columns = kFlashColumns;
    const usize bands = kFlashRows / 4;
    std::vector<f32> sums(bands * columns, 0.0f);
    std::vector<u32> counts(bands * columns, 0);
    for (usize row = 0; row < kFlashRows; ++row) {
      const u8* line = bytes + row * s.stride;
      for (usize x = 0; x < s.width; ++x) {
        const usize b = (row / 4) * columns + x * columns / s.width;
        sums[b] += detail::luma(s.format, std::span<const u8>(line + x * *bpp, static_cast<usize>(*bpp)));
        counts[b] += 1;
      }
    }
    const D3D12_RANGE empty{0, 0};
    s.buffer->Unmap(0, &empty);
    std::vector<f32> means(bands * columns, 0.0f);
    for (usize i = 0; i < means.size(); ++i) means[i] = sums[i] / static_cast<f32>(std::max<u32>(counts[i], 1));
    read.emplace_back(s.frame, std::move(means));
  }
  std::stable_sort(read.begin(), read.end(),
                   [](const auto& a, const auto& b) { return a.first < b.first; });
  std::optional<std::tuple<u64, u32, f32>> found;
  f32 best = std::bit_cast<f32>(g_best.load(std::memory_order_relaxed));
  for (auto& [frame, means] : read) {
    auto hit = detail::flash_step(r.history, frame, std::move(means), best);
    if (hit && !found) found = hit;
  }
  g_best.store(std::bit_cast<u32>(best), std::memory_order_relaxed);
  return found;
}

}  // namespace

bool rows(ID3D12GraphicsCommandList* list, ID3D12Resource* texture, u64 frame) {
  const Config* c = detail::config();
  if (c == nullptr || !c->flash) return false;
  if (texture == nullptr || list == nullptr) return false;
  const D3D12_RESOURCE_DESC d = texture->GetDesc();
  const u32 format = static_cast<u32>(d.Format);
  const std::lock_guard lock(g_rows_mu);
  if (!g_rows) g_rows.emplace();
  Rows& r = *g_rows;
  r.last.reset();
  const auto bpp = bytes_per_texel(format);
  if (!bpp) {
    if (!r.said) {
      r.said = true;
      log_text(Level::Warn, kModule,
               std::format("pass recorder: the flash detector does not read this presented format; it is off (format {})",
                           format));
    }
    return false;
  }
  const u32 width = static_cast<u32>(d.Width);
  const u32 height = d.Height;
  if (height < kFlashRows) return false;
  const u64 stride = detail::next_multiple_of(static_cast<u64>(width) * *bpp, kAlign);
  const u64 bytes = stride * kFlashRows;
  std::optional<usize> fitting;
  for (usize i = 0; i < r.slots.size(); ++i) {
    if (!r.slots[i].pending && r.slots[i].bytes >= bytes) {
      fitting = i;
      break;
    }
  }
  usize at = 0;
  if (fitting) {
    at = *fitting;
  } else {
    std::optional<usize> room;
    if (r.slots.size() < kSlots) {
      room = r.slots.size();
    } else {
      for (usize i = 0; i < r.slots.size(); ++i) {
        if (!r.slots[i].pending) {
          room = i;
          break;
        }
      }
    }
    if (!room) {
      add(at::ROWS_BUSY, 1);
      return false;
    }
    Buffer buffer = make_buffer(D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!buffer) return false;
    Slot slot;
    slot.buffer = std::move(buffer);
    slot.bytes = bytes;
    slot.frame = frame;
    slot.width = width;
    slot.format = format;
    slot.stride = stride;
    if (*room == r.slots.size()) {
      r.slots.push_back(std::move(slot));
    } else {
      r.slots[*room] = std::move(slot);
    }
    at = *room;
  }
  Slot& s = r.slots[at];
  s.frame = frame;
  s.ordinal = 0;
  s.pending = true;
  s.width = width;
  s.format = format;
  s.stride = stride;
  for (u32 i = 0; i < kFlashRows; ++i) {
    const u32 y = (2 * i + 1) * height / (2 * kFlashRows);
    D3D12_TEXTURE_COPY_LOCATION to{};
    to.pResource = s.buffer.get();
    to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    to.PlacedFootprint.Offset = stride * static_cast<u64>(i);
    to.PlacedFootprint.Footprint.Format = d.Format;
    to.PlacedFootprint.Footprint.Width = width;
    to.PlacedFootprint.Footprint.Height = 1;
    to.PlacedFootprint.Footprint.Depth = 1;
    to.PlacedFootprint.Footprint.RowPitch = static_cast<u32>(stride);
    D3D12_TEXTURE_COPY_LOCATION from{};
    from.pResource = texture;
    from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    from.SubresourceIndex = 0;
    const D3D12_BOX row{0, static_cast<UINT>(y), 0, width, y + 1, 1};
    list->CopyTextureRegion(&to, 0, 0, 0, &from, &row);
  }
  r.last = at;
  add(at::ROWS, 1);
  return true;
}

void rows_sent(bool recorded, u64 flown) {
  if (!recorded) return;
  const std::lock_guard lock(g_rows_mu);
  if (!g_rows) return;
  if (!g_rows->last) return;
  const usize at = *g_rows->last;
  g_rows->last.reset();
  g_rows->slots[at].ordinal = flown != 0 ? flown : std::max<u64>(host::started(), 1);
}

// ---------------------------------------------------------------------------
// The report

void line(f64 frames) {
  if (!on()) return;
  std::array<u64, at::N> n{};
  for (usize i = 0; i < at::N; ++i) n[i] = g_counts[i].exchange(0, std::memory_order_relaxed);
  const auto f = [&n, frames](usize i) { return static_cast<f64>(n[i]) / frames; };
  const u64 waiting = with_alloc([](AllocState& a) {
    u64 sum = 0;
    for (const Chunk& ch : a.chunks) {
      if (ch.busy && ch.sealed) sum += ch.used;
    }
    return sum;
  });
  const Config* c = detail::config();
  const u64 ring_mib = c != nullptr ? c->ring >> 20 : 0;
  log_text(Level::Debug, kModule,
           std::format(
               "  pass recorder, per frame: {} watched executions, {} in full, {} counted only; texture "
               "copies {} ({} MiB), refused {} at the frame's cap, {} for room, {} while saving, "
               "{} the list had no use of, {} multisampled or other, {} dropped with their frame; {} "
               "inputs copied before this frame, {} asset textures copied before this session; constant ranges "
               "{} ({} over the cap, {} cut short), {} read on the card, {} not; ring {} MiB a "
               "frame of {} MiB; {} executions on lists never submitted; flash detector: {} frames read, "
               "{} with no free slot, largest score {}; triggers since the start: {} flashes, {} not saved, "
               "{} saves written; toggle {}: {} frames closed, {} dropped, {} MiB queued to the writer and "
               "{} written, backlog {} MiB, {} copies lost",
               fixed(f(at::WATCHED), 1), fixed(f(at::FULL), 1), fixed(f(at::COUNTED), 1), fixed(f(at::COPIES), 1),
               fixed(f(at::COPY_BYTES) / static_cast<f64>(1 << 20), 1), fixed(f(at::CAP), 2),
               fixed(f(at::ROOM), 2), fixed(f(at::FROZEN), 2), fixed(f(at::STATE), 2), fixed(f(at::KIND), 2),
               fixed(f(at::DROPPED), 2), fixed(f(at::SAME), 1), fixed(f(at::ASSET), 1), fixed(f(at::CONSTS), 1),
               fixed(f(at::CONSTS_CAP), 2), fixed(f(at::CONSTS_CUT), 2), fixed(f(at::CARD), 1),
               fixed(f(at::CARD_NONE), 1), fixed(f(at::RING_BYTES) / static_cast<f64>(1 << 20), 1), ring_mib,
               fixed(f(at::PENDING_LOST), 2), fixed(f(at::ROWS), 2), fixed(f(at::ROWS_BUSY), 2),
               fixed(std::bit_cast<f32>(g_best.exchange(0, std::memory_order_relaxed)), 3),
               g_triggers[0].load(std::memory_order_relaxed), g_triggers[1].load(std::memory_order_relaxed),
               g_triggers[2].load(std::memory_order_relaxed),
               g_toggle.load(std::memory_order_relaxed) ? "on" : "off", fixed(f(at::TOGGLE_FRAMES), 2),
               n[at::TOGGLE_DROPPED], fixed(f(at::QUEUED_BYTES) / static_cast<f64>(1 << 20), 1),
               fixed(f(at::WRITTEN_BYTES) / static_cast<f64>(1 << 20), 1),
               fixed(static_cast<f64>(g_queued.load(std::memory_order_relaxed) + waiting) /
                         static_cast<f64>(1 << 20),
                     1),
               fixed(f(at::LOST), 2)));
}

bool on() { return detail::config() != nullptr; }

namespace detail {

void reset() noexcept {
  {
    const std::lock_guard lock(g_config_mu);
    g_config.reset();
  }
  for (auto& c : g_counts) c.store(0, std::memory_order_relaxed);
  for (auto& t : g_triggers) t.store(0, std::memory_order_relaxed);
  // `g_queued` is not zeroed: the detached writer may still subtract for the
  // jobs it holds, and a zero here would underflow it.
  g_best.store(0, std::memory_order_relaxed);
  {
    const std::lock_guard lock(g_frames_mu);
    g_frames.ring.clear();
    g_frames.toggle.clear();
  }
  {
    const std::lock_guard lock(g_pending_mu);
    g_pending.reset();
  }
  g_next.store(1, std::memory_order_relaxed);
  {
    const std::lock_guard lock(g_firsts_mu);
    g_firsts.clear();
  }
  {
    const std::lock_guard lock(g_alloc_mu);
    g_alloc.reset();
  }
  {
    const std::lock_guard lock(g_session_mu);
    g_session.reset();
  }
  g_session_written.store(0, std::memory_order_relaxed);
  {
    const std::lock_guard lock(g_saves_mu);
    g_saves = Saves{};
  }
  {
    const std::lock_guard lock(g_in_submission_mu);
    g_in_submission = {0, 0};
  }
  g_toggle_asked.store(false, std::memory_order_relaxed);
  g_toggle.store(false, std::memory_order_relaxed);
  g_present_at.store(0, std::memory_order_relaxed);
  {
    const std::lock_guard lock(g_rows_mu);
    g_rows.reset();
  }
  {
    const std::lock_guard lock(g_saver_mu);
    if (g_saver && g_saver->list != nullptr) {
      const PassrecHooks h = use_hooks();
      if (h.list_drop != nullptr) h.list_drop(g_saver->list);
    }
    g_saver.reset();
  }
}

}  // namespace detail

}  // namespace larp::gpu::passrec
