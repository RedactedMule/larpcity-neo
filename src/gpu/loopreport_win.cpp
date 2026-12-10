// larp_gpu loopreport.rs: the loop report (see loopreport.h).
#include "larp/gpu/loopreport.h"

#include <array>
#include <format>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/hostmem.h"
#include "larp/shader/emit/emit.h"

namespace larp::gpu::loopreport {
namespace detail {

std::string named_line(u32 slot) {
  return std::format(
      "loop report: translated loops stopped by the iteration limit are named (LARP_LOOP_REPORT) slot={}", slot);
}

std::string misplaced_line(u32 first_dynamic, u32 slot) {
  return std::format("loop report: not shown in a view heap whose slots lie elsewhere first_dynamic={} slot={}",
                     first_dynamic, slot);
}

std::string first_said(u64 hash, u32 offset) {
  return std::format(
      "loop report: a translated loop was stopped by the iteration limit (said once per loop) hash={:016x} "
      "loop_at={:#x}",
      hash, offset);
}

std::string summary_line(u64 loops, u64 programs, u64 again, u64 torn) {
  return std::format(
      "  loop report: loops stopped by the iteration limit since the start, their programs, those found again "
      "since the last report, entries read in the middle of a store loops={} programs={} stopped_again={} "
      "torn_entries={}",
      loops, programs, again, torn);
}

}  // namespace detail

namespace {

constexpr std::string_view kModule = "larp_gpu::loopreport";

// The Rust's OnceLock<Option<Made>>: decided once, and a host absent then is
// absent for good.
struct State {
  std::mutex lock;
  bool decided = false;
  std::optional<Made> made;
};
State g_state;

// The loops found so far, by program and loop offset: the reports that found
// each (the Rust's FOUND).
std::mutex g_found_lock;
std::map<std::pair<u64, u32>, u64> g_found;

Hooks g_hooks;

void say(Level level, std::string text) {
  if (g_hooks.log != nullptr) {
    g_hooks.log(level, kModule, text);
    return;
  }
  log_text(level, kModule, text);
}

// The installed `Hooks::shared_buffer`: the process host's shared buffer
// (`made_once` asks with Pool::Diagnostics and kBytes), or an empty Made
// when there is no host or no buffer. `Host::shared_buffer` returns the
// caller's reference and the Host keeps no copy, so the first buffer made
// is retained here for the process and never released, as the Rust's MADE
// holds its Made (loopreport.rs); later calls give the same buffer back
// without asking the host again. Runs under g_state.lock (made_once holds
// it while calling the hook): it must not call back into this module.
// host()'s creation callbacks do not (no call site reaches this module
// from host creation today).
Made host_shared_buffer(hostmem::Pool pool, u64 bytes) {
  static std::mutex lock;
  static std::optional<host::MappedBuffer> retained;
  const std::lock_guard guard(lock);
  if (retained) return detail::from_mapped(retained->buffer, retained->data);
  host::Host* h = host::host();
  if (h == nullptr) return {};
  const std::optional<host::MappedBuffer> made = h->shared_buffer(pool, bytes);
  if (!made) return {};
  retained = made;
  return detail::from_mapped(retained->buffer, retained->data);
}

// The buffer if it was made (the Rust's MADE.get()); no making here.
const Made* existing_made() {
  const std::lock_guard lock(g_state.lock);
  return g_state.made ? &*g_state.made : nullptr;
}

// The buffer, made once (the Rust's made()).
const Made* made_once() {
  const std::lock_guard lock(g_state.lock);
  if (!g_state.decided) {
    g_state.decided = true;
    if (g_hooks.shared_buffer != nullptr) {
      const Made made = g_hooks.shared_buffer(hostmem::Pool::Diagnostics, kBytes);
      if (made.buffer != nullptr && made.data != nullptr) {
        host::name(made.buffer, [] { return std::string("loop report"); });
        say(Level::Debug, detail::named_line(::larp::shader::emit::shader::loop_report_slot()));
        g_state.made = made;
      }
    }
  }
  return g_state.made ? &*g_state.made : nullptr;
}

}  // namespace

const Hooks& hooks() noexcept { return g_hooks; }
void set_hooks(const Hooks& hooks) noexcept { g_hooks = hooks; }

void install() {
  Hooks current = hooks();
  if (current.shared_buffer == &host_shared_buffer) return;
  current.shared_buffer = &host_shared_buffer;
  set_hooks(current);
}

void show(descriptor::host::HostHeap& heap, u32 first_dynamic) {
  if (!::larp::shader::emit::loop_report()) return;
  detail::show_in(
      first_dynamic,
      [](void* context, u32 slot, ID3D12Resource* buffer, u64 bytes) {
        static_cast<descriptor::host::HostHeap*>(context)->raw_uav_at(slot, buffer, 0, bytes);
      },
      &heap);
}

namespace detail {

const Made* made() { return made_once(); }

Made from_mapped(ID3D12Resource* buffer, u8* data) {
  if (buffer == nullptr || data == nullptr) return {};
  return {buffer, reinterpret_cast<u32*>(data)};
}

void show_in(u32 first_dynamic, ShowPut put, void* context) {
  const u32 slot = ::larp::shader::emit::shader::loop_report_slot();
  if (first_dynamic + 1 != slot) {
    say(Level::Warn, misplaced_line(first_dynamic, slot));
    return;
  }
  if (const Made* made = made_once(); made != nullptr && put != nullptr) {
    put(context, slot, made->buffer, kBytes);
  }
}

void reset() {
  {
    const std::lock_guard lock(g_state.lock);
    g_state.decided = false;
    g_state.made.reset();
  }
  {
    const std::lock_guard lock(g_found_lock);
    g_found.clear();
  }
}

}  // namespace detail

void report() {
  const Made* made = existing_made();
  if (made == nullptr || made->data == nullptr) return;
  volatile u32* const data = made->data;
  const std::lock_guard lock(g_found_lock);
  u64 again = 0, torn = 0;
  for (u32 entry = 0; entry < kEntries; ++entry) {
    // Shaders store into the mapping while it is read and cleared: an entry
    // read or cleared in the middle of a store is told by its mark, and its
    // loop stores again on its next stop.
    std::array<u32, 4> d{};
    for (u32 i = 0; i < 4; ++i) d[i] = data[entry * 4 + i];
    if (d == (std::array<u32, 4>{})) continue;
    for (u32 i = 0; i < 4; ++i) data[entry * 4 + i] = 0;
    const std::optional<std::pair<u64, u32>> read = ::larp::shader::emit::shader::loop_report_read(d);
    if (!read) {
      ++torn;
      continue;
    }
    const auto [hash, offset] = *read;
    u64& reports = g_found[{hash, offset}];
    ++reports;
    if (reports == 1) {
      say(Level::Warn, detail::first_said(hash, offset));
    } else {
      ++again;
    }
  }
  u64 programs = 0;
  bool first = true;
  u64 before = 0;
  for (const auto& [key, count] : g_found) {
    if (first || key.first != before) {
      ++programs;
      before = key.first;
      first = false;
    }
  }
  say(Level::Debug, detail::summary_line(static_cast<u64>(g_found.size()), programs, again, torn));
}

}  // namespace larp::gpu::loopreport
