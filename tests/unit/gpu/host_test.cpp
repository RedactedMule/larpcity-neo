// host.rs's Host, create() and host() on stand-ins (gpu/host.h). The Rust has no tests for this section.
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/queues.h"

using namespace larp;
namespace ho = larp::gpu::host;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

// Objects are numbers; the log of calls and releases.
std::vector<std::string> g_said;
uptr g_next = 0;
i32 g_fail_fence = -1;  // the fence call (0-3) that fails, or none
int g_fences = 0;
int g_creates = 0;
bool g_device_ok = true;

void* obj() { return reinterpret_cast<void*>(++g_next); }
std::string n(const void* o) { return std::to_string(reinterpret_cast<uptr>(o)); }

// A fake device must never survive until another test installs real device calls.
struct RestoreHost {
  ho::CreateCalls create = ho::create_calls();
  ho::DeviceCalls device = ho::device_calls();
  ~RestoreHost() {
    { auto old = ho::detail::reset_host_cell(); }
    ho::set_create_calls(create);
    ho::set_device_calls(device);
  }
};

void stand_in() {
  g_said.clear();
  g_next = 0;
  g_fences = 0;
  g_creates = 0;
  ho::DeviceCalls d;
  d.release = [](void* o) { g_said.push_back("drop " + n(o)); };
  d.check_feature = [](ID3D12Device*, ho::Feature, ho::Features* io) -> i32 {
    io->wave_max = 32;
    return 0;
  };
  d.adapter_luid = [](ID3D12Device*) { return ho::Luid{}; };
  d.log = [](Level, std::string_view text) { g_said.push_back(std::string(text)); };
  ho::set_device_calls(d);
  ho::CreateCalls c;
  c.prepare_host = [] {};
  c.pix_load = [] {};
  c.pix_capturing = [] { return false; };
  c.pix_mark_attached = [] {};
  c.debug_on = [] { return false; };
  c.gbv_on = [] { return false; };
  c.dred_on = [] { return false; };
  c.debug_interface = [](ho::DebugInterface, void** out) -> i32 {
    *out = nullptr;
    return -1;
  };
  c.enable_debug_layer = [](void*) {};
  c.debug_cast = [](void*, u32, void** out) -> i32 {
    *out = nullptr;
    return -1;
  };
  c.set_gbv = [](void*, bool) {};
  c.set_gbv_flags = [](void*, u32) {};
  c.dred_breadcrumbs = [](void*, i32) {};
  c.dred_page_faults = [](void*, i32) {};
  c.streamline = [] { return false; };
  c.slfg_init = [] {};
  c.slfg_device_made = [](ID3D12Device*) -> void* { return nullptr; };
  c.build_name = []() -> std::string_view { return "dev"; };
  c.on_wine = [] { return true; };
  c.module_loaded = [](const wchar_t*) { return false; };
  c.host_device = []() -> std::expected<ID3D12Device*, ho::WinError> {
    ++g_creates;
    if (!g_device_ok) return std::unexpected(ho::error_from_hresult(static_cast<i32>(0x887A'0004u)));
    return static_cast<ID3D12Device*>(obj());
  };
  c.samplers_prime = [](ID3D12Device*) {};
  c.tdr_log = [] {};
  c.set_host_max_wave = [](u32) {};
  c.info_queue = [](ID3D12Device*, void** out) -> i32 {
    *out = obj();
    return 0;
  };
  c.create_queue = [](ID3D12Device*, i32, void** out) -> i32 {
    *out = obj();
    return 0;
  };
  c.create_fence = [](ID3D12Device*, u64, void** out) -> i32 {
    if (g_fences++ == g_fail_fence) {
      *out = nullptr;
      return static_cast<i32>(0x8007'000Eu);
    }
    *out = obj();
    return 0;
  };
  c.create_event = [](void** out) -> i32 {
    *out = reinterpret_cast<void*>(uptr{0x77});
    return 0;
  };
  c.rtv_size = [](ID3D12Device*) -> u32 { return 32; };
  c.factory4 = [](void** out) -> i32 {
    *out = obj();
    return 0;
  };
  c.adapter_by_luid = [](void*, ho::Luid, void** out) -> i32 {
    *out = obj();
    return 0;
  };
  c.pipeline_identity = [](void*, bool) -> ho::WindowsIdentity* { return nullptr; };
  c.set_windows_identity = [](ho::WindowsIdentity*) {};
  c.require_shader_caps = [](ID3D12Device* d) { g_said.push_back("caps " + n(d)); };
  c.require_ray_queries = [](ID3D12Device* d) { g_said.push_back("rays " + n(d)); };
  ho::set_create_calls(c);
}

std::vector<std::string> drops() {
  std::vector<std::string> out;
  for (const auto& s : g_said)
    if (s.starts_with("drop ")) out.push_back(s.substr(5));
  return out;
}

}  // namespace

TEST(gpu_host_create_makes_and_lets_go_in_field_order) {
  g_fail_fence = -1;
  g_device_ok = true;
  const RestoreHost saved;
  stand_in();
  auto made = ho::create();
  CK(made.has_value());
  ho::Host& h = **made;
  // device 1, queues 2-3, fences 4-5, copy queue 6, copy fence 7, tiles fence 8, factory 9 (let go), adapter 10.
  CK(drops() == std::vector<std::string>{"9"});
  CK(h.rtv_size == 32 && h.messages == nullptr && n(h.adapter) == "10" && n(h.tiles_fence) == "8");
  g_said.clear();
  made->reset();
  CK(drops() == std::vector<std::string>{"1", "2", "3", "4", "5", "6", "7", "8", "10"});
}

TEST(gpu_host_create_failure_lets_go_of_what_was_made_in_reverse) {
  g_fail_fence = 2;  // the copy queue's fence... the third fence: copy_fence
  g_device_ok = true;
  const RestoreHost saved;
  stand_in();
  auto made = ho::create();
  CK(!made.has_value());
  CK(made.error().code() == static_cast<i32>(0x8007'000Eu));
  // device 1, queues 2-3, fences 4-5, copy queue 6; the third fence fails.
  CK(drops() == std::vector<std::string>{"6", "5", "4", "3", "2", "1"});
  g_fail_fence = -1;
}

TEST(gpu_host_host_is_made_once_and_checked) {
  g_fail_fence = -1;
  g_device_ok = true;
  const RestoreHost saved;
  stand_in();
  { auto old = ho::detail::reset_host_cell(); }
  g_said.clear();
  CK(ho::host_if_initialized() == nullptr);
  ho::Host* h = ho::host();
  CK(h != nullptr && ho::host() == h && ho::host_if_initialized() == h && g_creates == 1);
  bool caps = false, rays = false;
  for (const auto& s : g_said) {
    caps = caps || s == "caps 1";
    rays = rays || s == "rays 1";
  }
  CK(caps && rays);
  { auto old = ho::detail::reset_host_cell(); }
}

TEST(gpu_host_host_without_device_says_once_and_stays_none) {
  g_fail_fence = -1;
  g_device_ok = false;
  const RestoreHost saved;
  stand_in();
  { auto old = ho::detail::reset_host_cell(); }
  g_said.clear();
  CK(ho::host() == nullptr && ho::host() == nullptr && g_creates == 1);
  int lines = 0;
  for (const auto& s : g_said)
    lines += s.starts_with("host device: no D3D12 device; command lists will not run error=") ? 1 : 0;
  CK(lines == 1);
  CK(ho::host_if_initialized() == nullptr);
  { auto old = ho::detail::reset_host_cell(); }
  g_device_ok = true;
}

TEST(gpu_graphics_submissions_exclude_present_but_not_other_queues) {
  g_fail_fence = -1;
  g_device_ok = true;
  const RestoreHost saved;
  stand_in();
  { auto old = ho::detail::reset_host_cell(); }
  CHECK(!ho::lock_if_graphics(nullptr).owns_lock());
  CHECK(ho::host_if_initialized() == nullptr);
  ho::Host* h = ho::host();
  REQUIRE(h != nullptr);
  CHECK(!ho::lock_if_graphics(h->queues[gpu::queues::kCompute]).owns_lock());
  CHECK(!ho::lock_if_graphics(h->copy_queue).owns_lock());
  {
    const auto submit = ho::lock_if_graphics(h->queues[gpu::queues::kGraphics]);
    CHECK(submit.owns_lock());
    CHECK(submit.mutex() == &ho::graphics_queue_lock());
    // A second thread is essential. A mutex cannot be probed by its owner.
    bool interleaved = false;
    std::thread pacer([&] {
      const std::unique_lock present(ho::graphics_queue_lock(), std::try_to_lock);
      interleaved = present.owns_lock();
    });
    pacer.join();
    CHECK(!interleaved);
  }
  {
    const std::lock_guard present(ho::graphics_queue_lock());
  }
  { auto old = ho::detail::reset_host_cell(); }
}

TEST(gpu_graphics_queue_failure_is_checked_after_unlock) {
  g_fail_fence = -1;
  g_device_ok = true;
  const RestoreHost saved;
  stand_in();
  { auto old = ho::detail::reset_host_cell(); }
  ho::Host* h = ho::host();
  REQUIRE(h != nullptr);

  // Probe from a different thread. A blocking probe would hang on regression.
  const auto can_present = [] {
    bool locked = false;
    std::thread pacer([&] {
      for (int i = 0; i < 16 && !locked; ++i) {
        const std::unique_lock present(ho::graphics_queue_lock(), std::try_to_lock);
        locked = present.owns_lock();
      }
    });
    pacer.join();
    return locked;
  };
  const auto check_scope = [&](void* queue, bool graphics, i32 hr) {
    bool during = false, after = false;
    int calls = 0;
    const auto operation = [&] {
      ++calls;
      during = can_present();
      return hr;
    };
    const auto inspect = [&](i32 result) {
      after = can_present();
      return result;
    };
    const i32 result = ho::checked_queue_call(queue, operation, inspect);
    CHECK(calls == 1);
    CHECK(result == hr);
    CHECK(during == !graphics);
    CHECK(after);
  };
  check_scope(h->queues[gpu::queues::kGraphics], true, static_cast<i32>(0x887A'0005u));
  check_scope(h->queues[gpu::queues::kGraphics], true, 0);
  check_scope(h->copy_queue, false, -1);
}
