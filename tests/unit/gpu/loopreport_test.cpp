// larp_gpu loopreport.rs: the buffer made from the host's shared buffer, the
// view heap's slot, and the report's reading, clearing and first-said lines
// (see loopreport.h).
#include <algorithm>
#include <array>
#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/loopreport.h"
#include "larp/shader/emit/shader.h"

using namespace larp;
namespace lr = larp::gpu::loopreport;
namespace sh = larp::shader::emit::shader;

namespace {

struct Line {
  Level level;
  std::string module;
  std::string text;
};

std::vector<Line> g_log;
std::vector<u32> g_data;
std::vector<std::u16string> g_names;
u32 g_made_calls = 0, g_released = 0;
gpu::hostmem::Pool g_pool{};
u64 g_bytes = 0;
ID3D12Resource* g_buffer = nullptr;

void capture(Level level, std::string_view module, std::string_view text) {
  g_log.push_back({level, std::string(module), std::string(text)});
}

lr::Made make_shared(gpu::hostmem::Pool pool, u64 bytes) {
  ++g_made_calls;
  g_pool = pool;
  g_bytes = bytes;
  return {g_buffer, g_data.data()};
}

struct Saved {
  gpu::host::BufferCalls buffers = gpu::host::buffer_calls();
  gpu::host::DeviceCalls devices = gpu::host::device_calls();
  gpu::host::CreateCalls create = gpu::host::create_calls();
  ~Saved() {
    lr::set_hooks({});
    lr::detail::reset();
    gpu::host::set_buffer_calls(buffers);
    gpu::host::set_device_calls(devices);
    gpu::host::set_create_calls(create);
    gpu::host::detail::reset_buffer_switches();
  }
};

// Stands in for the host: names are on, and a name made is kept.
void stand_in_host() {
  gpu::host::DeviceCalls devices;
  devices.release = [](void*) { ++g_released; };
  gpu::host::set_device_calls(devices);
  gpu::host::CreateCalls create = gpu::host::create_calls();
  create.dred_on = [] { return false; };
  gpu::host::set_create_calls(create);
  gpu::host::BufferCalls buffers;
  buffers.name_objects = [] { return true; };
  buffers.as_object = [](void* object) { return object; };
  buffers.set_name = [](void*, std::u16string_view name) { g_names.emplace_back(name); };
  gpu::host::set_buffer_calls(buffers);
  gpu::host::detail::reset_buffer_switches();
}

void begin(bool with_buffer) {
  g_data.assign(lr::kDwords, 0);
  g_names.clear();
  g_log.clear();
  g_buffer = reinterpret_cast<ID3D12Resource*>(uptr{0x1000});
  g_made_calls = 0;
  g_released = 0;
  g_pool = gpu::hostmem::Pool::Upload;
  g_bytes = 0;
  lr::detail::reset();
  stand_in_host();
  lr::Hooks hooks;
  if (with_buffer) hooks.shared_buffer = &make_shared;
  hooks.log = &capture;
  lr::set_hooks(hooks);
}

void put_entry(u32* data, u32 entry, std::array<u32, 4> d) {
  for (u32 i = 0; i < 4; ++i) data[entry * 4 + i] = d[i];
}

bool zero_entry(const u32* data, u32 entry) {
  for (u32 i = 0; i < 4; ++i)
    if (data[entry * 4 + i] != 0) return false;
  return true;
}

struct PutState {
  u32 puts = 0, slot = 0;
  ID3D12Resource* buffer = nullptr;
  u64 bytes = 0;
};

void put(void* context, u32 slot, ID3D12Resource* buffer, u64 bytes) {
  auto& state = *static_cast<PutState*>(context);
  ++state.puts;
  state.slot = slot;
  state.buffer = buffer;
  state.bytes = bytes;
}

}  // namespace

TEST(gpu_loopreport_lines_are_the_rust_words) {
  static_assert(lr::kEntries == sh::kLoopReportEntries);
  static_assert(lr::kDwords == usize{lr::kEntries} * 4);
  static_assert(lr::kBytes == 1048576);
  CHECK(lr::detail::named_line(3) ==
        "loop report: translated loops stopped by the iteration limit are named (LARP_LOOP_REPORT) slot=3");
  CHECK(lr::detail::misplaced_line(4, 5) ==
        "loop report: not shown in a view heap whose slots lie elsewhere first_dynamic=4 slot=5");
  CHECK(lr::detail::first_said(0xABCDEF0123456789ull, 0x1234) ==
        "loop report: a translated loop was stopped by the iteration limit (said once per loop) "
        "hash=abcdef0123456789 loop_at=0x1234");
  CHECK(lr::detail::summary_line(3, 2, 1, 4) ==
        "  loop report: loops stopped by the iteration limit since the start, their programs, those found again "
        "since the last report, entries read in the middle of a store loops=3 programs=2 stopped_again=1 "
        "torn_entries=4");
}

TEST(gpu_loopreport_makes_the_buffer_once_from_the_host_hook) {
  Saved saved;
  begin(true);
  const lr::Made* made = lr::detail::made();
  REQUIRE(made != nullptr);
  CHECK(g_made_calls == 1);
  CHECK(g_pool == gpu::hostmem::Pool::Diagnostics);
  CHECK(g_bytes == lr::kBytes);
  CHECK(made->buffer == g_buffer);
  CHECK(made->data == g_data.data());
  CHECK(g_names == std::vector<std::u16string>{u"loop report"});
  CHECK(g_released == 1);
  REQUIRE(g_log.size() == 1);
  CHECK(g_log[0].level == Level::Debug);
  CHECK(g_log[0].module == "larp_gpu::loopreport");
  CHECK(g_log[0].text == lr::detail::named_line(sh::loop_report_slot()));
  // Once: the hook is not asked again, and the same buffer comes back.
  CHECK(lr::detail::made() == made);
  CHECK(g_made_calls == 1);
}

TEST(gpu_loopreport_makes_nothing_without_the_host_hook) {
  Saved saved;
  begin(false);
  CHECK(lr::detail::made() == nullptr);
  CHECK(g_log.empty());
  // The decision is made once: a hook set after it makes nothing.
  lr::Hooks hooks;
  hooks.shared_buffer = &make_shared;
  hooks.log = &capture;
  lr::set_hooks(hooks);
  CHECK(lr::detail::made() == nullptr);
  CHECK(g_made_calls == 0);
}

TEST(gpu_loopreport_show_in_checks_the_slot_and_puts_the_buffer) {
  Saved saved;
  begin(true);
  const u32 slot = sh::loop_report_slot();
  PutState state;

  // The heap's first dynamic slot puts the report's slot elsewhere: said,
  // and nothing is put.
  lr::detail::show_in(slot + 3, &put, &state);
  CHECK(state.puts == 0);
  REQUIRE(g_log.size() == 1);
  CHECK(g_log[0].level == Level::Warn);
  CHECK(g_log[0].text == lr::detail::misplaced_line(slot + 3, slot));

  // At the slot: the buffer is put there, whole.
  g_log.clear();
  lr::detail::show_in(slot - 1, &put, &state);
  CHECK(state.puts == 1);
  CHECK(state.slot == slot);
  CHECK(state.buffer == g_buffer);
  CHECK(state.bytes == lr::kBytes);
  // The first making says its named line.
  REQUIRE(g_log.size() == 1);
  CHECK(g_log[0].level == Level::Debug);
  CHECK(g_log[0].text == lr::detail::named_line(slot));
}

TEST(gpu_loopreport_report_reads_clears_and_says_each_loop_once) {
  Saved saved;
  begin(true);
  const lr::Made* made = lr::detail::made();
  REQUIRE(made != nullptr);
  g_log.clear();
  u32* const data = made->data;

  const u64 h1 = 0x1122334455667788ull;
  const u64 h2 = 0x99aabbccddeeff00ull;
  const auto [e1, d1] = sh::loop_report_entry(h1, 0x10);
  const auto [e2, d2] = sh::loop_report_entry(h1, 0x20);
  const auto [e3, d3] = sh::loop_report_entry(h2, 0x30);
  REQUIRE(e1 != e2);
  REQUIRE(e1 != e3);
  REQUIRE(e2 != e3);
  u32 torn = 0;
  while (torn == e1 || torn == e2 || torn == e3) ++torn;

  put_entry(data, e1, d1);
  put_entry(data, e2, d2);
  put_entry(data, e3, d3);
  put_entry(data, torn, {1, 2, 3, 4});  // not whole

  lr::report();
  CHECK(zero_entry(data, e1));
  CHECK(zero_entry(data, e2));
  CHECK(zero_entry(data, e3));
  CHECK(zero_entry(data, torn));

  // Each loop said once, in entry order, then the summary.
  std::array<std::pair<u32, std::pair<u64, u32>>, 3> seen = {
      std::pair{e1, std::pair{h1, 0x10u}}, std::pair{e2, std::pair{h1, 0x20u}}, std::pair{e3, std::pair{h2, 0x30u}}};
  std::sort(seen.begin(), seen.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  REQUIRE(g_log.size() == 4);
  for (usize i = 0; i < seen.size(); ++i) {
    CHECK(g_log[i].level == Level::Warn);
    CHECK(g_log[i].text == lr::detail::first_said(seen[i].second.first, seen[i].second.second));
  }
  CHECK(g_log[3].level == Level::Debug);
  CHECK(g_log[3].text == lr::detail::summary_line(3, 2, 0, 1));

  // A loop found again: no first-said line, and the summary counts it.
  g_log.clear();
  put_entry(data, e1, d1);
  lr::report();
  CHECK(zero_entry(data, e1));
  REQUIRE(g_log.size() == 1);
  CHECK(g_log[0].level == Level::Debug);
  CHECK(g_log[0].text == lr::detail::summary_line(3, 2, 1, 0));
}

TEST(gpu_loopreport_report_does_nothing_before_the_buffer_is_made) {
  Saved saved;
  begin(true);
  lr::report();
  CHECK(g_made_calls == 0);
  CHECK(g_log.empty());
}

TEST(gpu_loopreport_report_with_no_buffer_is_quiet) {
  Saved saved;
  begin(false);
  lr::report();
  CHECK(g_log.empty());
}

TEST(gpu_loopreport_from_mapped_converts_and_empties) {
  std::array<u8, 16> bytes{};
  ID3D12Resource* const buffer = reinterpret_cast<ID3D12Resource*>(uptr{0x1000});
  const lr::Made made = lr::detail::from_mapped(buffer, bytes.data());
  CHECK(made.buffer == buffer);
  CHECK(made.data == reinterpret_cast<u32*>(bytes.data()));
  // Either pointer null: an empty Made (no host, or no buffer made).
  CHECK(lr::detail::from_mapped(nullptr, bytes.data()).buffer == nullptr);
  CHECK(lr::detail::from_mapped(nullptr, bytes.data()).data == nullptr);
  CHECK(lr::detail::from_mapped(buffer, nullptr).buffer == nullptr);
  CHECK(lr::detail::from_mapped(buffer, nullptr).data == nullptr);
  CHECK(lr::detail::from_mapped(nullptr, nullptr).buffer == nullptr);
}

TEST(gpu_loopreport_install_preserves_the_log_hook_and_is_idempotent) {
  Saved saved;
  begin(true);
  // install() itself asks no host and makes no buffer: the adapter it sets
  // is not invoked here (invoking it would make the real host).
  lr::install();
  const auto installed = lr::hooks().shared_buffer;
  REQUIRE(installed != nullptr);
  CHECK(installed != &make_shared);
  CHECK(lr::hooks().log == &capture);
  CHECK(g_made_calls == 0);
  // Idempotent: a second install leaves the adapter (and, in the adapter,
  // its retained buffer) as it is, and still keeps the log hook.
  lr::install();
  CHECK(lr::hooks().shared_buffer == installed);
  CHECK(lr::hooks().log == &capture);
}
