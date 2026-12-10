// The loop report (diagnostics builds, `LARP_LOOP_REPORT=1`): which
// translated loops end at the translator's iteration limit and not by
// their own test (`larp_shader::emit::loop_report`): port of larp-gpu
// loopreport.rs at 06c7b857.
//
// A translation made with the switch stores, where the limit stops a lane,
// its program's hash and the loop header's console offset into a buffer
// every view heap shows at one slot (`larp::shader::emit::shader::
// loop_report_slot`, `show`). The buffer lies in memory the CPU maps:
// `report`, with the diagnostics report, says each loop the first time its
// entry is found, and clears what it read, so an entry two loops share
// shows both in turn.
//
// host.rs's `Host::shared_buffer` exists on main (`host_shared.cpp`), and
// `install()` fills `Hooks::shared_buffer` from it: the adapter calls
// `host()->shared_buffer(Pool::Diagnostics, kBytes)` (the pool and size
// `made_once` asks with), or returns an empty `Made` when there is no host
// or the buffer cannot be made, as the Rust's `host()?` being None. Until
// `install()` is called `Hooks::shared_buffer` is unset, no buffer is made
// and `show` and `report` do nothing. Nothing here fakes the host: the
// buffer is never made without that seam.
//
// Retention: `Host::shared_buffer` returns the caller's reference (a plain
// `MappedBuffer` of pointers; the `Host` keeps no copy), so the installed
// adapter retains the `MappedBuffer` it was given in static storage for the
// process and never releases it, as the Rust's `Made` in `MADE`
// (`loopreport.rs`) holds its `ID3D12Resource` for the process. `Made`
// itself still does not own the resource: the hook must keep the buffer
// alive for the process. `detail::made()` pointers are valid until
// `detail::reset()` (tests; that forgets only the made-once decision, the
// retained buffer is not released).
//
// Not wired: the Rust calls `show` from `descriptor/host.rs:585`
// (`HostHeap::create`) and `report` from `copystat.rs:1385`; neither C++
// call site exists, so this module is reached by tests only. `install()`
// has no production caller yet either (as `host::fill_host_hooks` has none
// in the running program today); the wiring that adds those call sites
// will call it. The C++ `HostHeap::create` also reserves one fixed dynamic
// slot where the Rust reserves two when `loop_report()` is on, so the
// shader's slot can name an ordinary view until
// `descriptor_host_win.cpp` (open PR #76) is updated.
#pragma once

#include <string>
#include <string_view>

#include "larp/core/base.h"
#include "larp/core/log.h"
#include "larp/shader/emit/shader.h"

struct ID3D12Resource;

namespace larp::gpu::hostmem {
enum class Pool : usize;
}  // namespace larp::gpu::hostmem

namespace larp::gpu::descriptor::host {
class HostHeap;
}  // namespace larp::gpu::descriptor::host

namespace larp::gpu::loopreport {

// Entries of the buffer, and its dwords: four an entry.
inline constexpr u32 kEntries = shader::emit::shader::kLoopReportEntries;
inline constexpr usize kDwords = usize{kEntries} * 4;
inline constexpr u64 kBytes = u64{kDwords} * 4;

// A buffer the host made and its CPU mapping (the Rust's `Made`: the
// resource and `data`, a persistent mapping of `kDwords` dwords).
struct Made {
  ID3D12Resource* buffer = nullptr;
  u32* data = nullptr;
};

// What the module asks of the host, and of the log.
struct Hooks {
  // host.rs's `Host::shared_buffer(Pool::Diagnostics, kBytes)`: a buffer of
  // the PC's memory, mapped for the CPU (null: `install()` not called, or no
  // host; the hook keeps the buffer alive for the process).
  Made (*shared_buffer)(hostmem::Pool pool, u64 bytes) = nullptr;
  // larp::log_text, for tests; unset: log_text.
  void (*log)(Level level, std::string_view module, std::string_view text) = nullptr;
};
[[nodiscard]] const Hooks& hooks() noexcept;
void set_hooks(const Hooks& hooks) noexcept;

// Fills `Hooks::shared_buffer` from the process host (see above), keeping
// every other hook, the log hook included. Idempotent: calling it again
// leaves the installed adapter (and its retained buffer) as it is. No
// production caller yet; the wiring PR will call it.
void install();

// Shows the report's buffer in view heap `heap` at the slot shaders store
// through, if the switch is on and `first_dynamic`, the heap's first
// dynamic slot, puts that slot where shaders know it.
void show(descriptor::host::HostHeap& heap, u32 first_dynamic);

// Says the loops stopped by the limit since the last report.
void report();

namespace detail {

// For tests: forgets the made buffer and the loops found.
void reset();

// The buffer made once, if the host had one (the Rust's `made`).
[[nodiscard]] const Made* made();

// The host's mapped buffer as a `Made`: empty when either pointer is null
// (the installed adapter's conversion; for tests).
[[nodiscard]] Made from_mapped(ID3D12Resource* buffer, u8* data);

// show's part after the switch: checks the slot, says a heap whose slots
// lie elsewhere, then gives the buffer to `put` (the heap's raw UAV view).
using ShowPut = void (*)(void* context, u32 slot, ID3D12Resource* buffer, u64 bytes);
void show_in(u32 first_dynamic, ShowPut put, void* context);

// The log lines, in the Rust's words and fields (for the log and tests).
[[nodiscard]] std::string named_line(u32 slot);
[[nodiscard]] std::string misplaced_line(u32 first_dynamic, u32 slot);
[[nodiscard]] std::string first_said(u64 hash, u32 offset);
[[nodiscard]] std::string summary_line(u64 loops, u64 programs, u64 again, u64 torn);

}  // namespace detail

}  // namespace larp::gpu::loopreport
