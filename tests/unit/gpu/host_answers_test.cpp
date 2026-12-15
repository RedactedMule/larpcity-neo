// host.rs's Host answers asked once and the hooks fill_host_hooks fills (gpu/host.h, host_answers.cpp), on stand-ins.
// The Rust has no tests for these. Every test puts back the hook tables it changed.
#include <algorithm>
#include <array>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_adapter.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/texheap.h"

using namespace larp;
namespace ho = larp::gpu::host;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

int g_features = 0, g_casts = 0, g_descs = 0, g_umds = 0;
i32 g_removed = 0;
std::vector<uptr> g_released;

constexpr i64 kUmd = (i64{32} << 48) | (i64{15} << 32) | (i64{16664} << 16) | 1;

ID3D12Device* fake_device() { return reinterpret_cast<ID3D12Device*>(uptr{0x100}); }

struct RestoreCalls {
  ho::CreateCalls create = ho::create_calls();
  ho::DeviceCalls device = ho::device_calls();
  ho::AdapterCalls adapter = ho::adapter_calls();
  ~RestoreCalls() {
    ho::set_create_calls(create);
    ho::set_adapter_calls(adapter);
    ho::set_device_calls(device);
  }
};

void stand_in() {
  g_features = g_casts = g_descs = g_umds = 0;
  g_released.clear();
  ho::DeviceCalls d;
  d.check_feature = [](ID3D12Device*, ho::Feature, ho::Features* io) -> i32 {
    ++g_features;
    io->mesh_tier = 1;
    io->shader_model = ho::kShaderModel66;
    io->relaxed_casting = true;
    io->depth_bounds = true;
    return 0;
  };
  d.device10 = [](ID3D12Device*, ID3D12Device10** out) -> i32 {
    ++g_casts;
    *out = reinterpret_cast<ID3D12Device10*>(uptr{0x200} + static_cast<uptr>(g_casts));
    return 0;
  };
  d.removed_reason = [](ID3D12Device*) { return g_removed; };
  d.release = [](void* o) { g_released.push_back(reinterpret_cast<uptr>(o)); };
  d.log = [](Level, std::string_view) {};
  ho::set_device_calls(d);
  ho::AdapterCalls a;
  a.desc = [](void*, ho::AdapterInfo* out) -> i32 {
    ++g_descs;
    out->vendor = 0x10de;
    const std::u16string_view name = u"NVIDIA GeForce RTX 5070";
    std::copy(name.begin(), name.end(), out->description.begin());
    return 0;
  };
  a.umd_version = [](void*, i64* out) -> i32 {
    ++g_umds;
    *out = kUmd;
    return 0;
  };
  ho::set_adapter_calls(a);
  ho::CreateCalls c;
  c.on_wine = [] { return false; };
  ho::set_create_calls(c);
}

// Take this snapshot before stand_in so fake adapters never reach the next test.
struct Saved {
  RestoreCalls restore;
  ho::ReportHooks report = ho::report_hooks();
  gpu::hostmem::HostmemHooks hostmem = gpu::hostmem::hostmem_hooks();
  gpu::cardmem::CardmemHooks cardmem = gpu::cardmem::cardmem_hooks();
  gpu::texheap::TexheapHooks texheap = gpu::texheap::texheap_hooks();
  gpu::draw::DrawHooks draw = gpu::draw::draw_hooks();
  ~Saved() {
    ho::report_hooks() = report;
    gpu::hostmem::set_hostmem_hooks(hostmem);
    gpu::cardmem::set_cardmem_hooks(cardmem);
    gpu::texheap::set_texheap_hooks(texheap);
    gpu::draw::set_draw_hooks(draw);
  }
};

}  // namespace

TEST(gpu_host_answers_anisotropic_point_mips_are_device_local) {
  ho::Host::Answers older, newer;
  int queries = 0;
  const auto unavailable = [&] { ++queries; return false; };
  const auto available = [&] { ++queries; return true; };
  CK(!older.aniso_point_mip(unavailable));
  CK(newer.aniso_point_mip(available));
  CK(!older.aniso_point_mip(available));
  CK(newer.aniso_point_mip(unavailable));
  CK(queries == 2);
}

TEST(gpu_host_answers_are_asked_once_and_let_go_last) {
  const Saved saved;
  stand_in();
  {
    ho::Host h;
    h.device = fake_device();
    h.adapter = reinterpret_cast<void*>(uptr{0x300});
    for (int i = 0; i < 2; ++i) {
      CK(h.mesh_shaders() && h.depth_bounds());
      const ho::Casting c = h.format_casting();
      CK(c.relaxed && c.device10 && c.device == reinterpret_cast<ID3D12Device10*>(uptr{0x201}));
      CK(h.device10() == reinterpret_cast<ID3D12Device10*>(uptr{0x202}));
      CK(h.is_nvidia_blackwell() == ho::is_nvidia_blackwell_description("NVIDIA GeForce RTX 5070"));
      const u32 version = ho::nvidia_driver_version_from_umd(static_cast<u64>(kUmd));
      CK(h.nvidia_driver_version() == std::optional<u32>(version));
    }
    // mesh: Options7 + shader model; depth bounds: Options2; casting: Options12. One cast each for casting and
    // device10; one description each for blackwell and the version.
    CK(g_features == 4 && g_casts == 2 && g_descs == 2 && g_umds == 1);
  }
  CK(g_released.size() >= 4);
  CK(g_released[g_released.size() - 2] == 0x201 && g_released.back() == 0x202);
}

TEST(gpu_host_fill_hooks_keeps_the_tables_other_entries) {
  const Saved saved;
  ho::ReportHooks& r = ho::report_hooks();
  r.now = [] { return u64{7}; };
  auto hm = gpu::hostmem::hostmem_hooks();
  hm.i18n_lookup = [](std::string_view) { return std::string_view("x"); };
  gpu::hostmem::set_hostmem_hooks(hm);
  auto cm = gpu::cardmem::cardmem_hooks();
  cm.i18n_text = [](std::string_view) { return std::string_view("y"); };
  gpu::cardmem::set_cardmem_hooks(cm);
  auto th = gpu::texheap::texheap_hooks();
  th.made_at = [](const char*, u64, const std::source_location&) {};
  gpu::texheap::set_texheap_hooks(th);
  auto dh = gpu::draw::draw_hooks();
  dh.host_list_id = [](const gpu::draw::HostList*) { return u64{9}; };
  gpu::draw::set_draw_hooks(dh);
  ho::fill_host_hooks();
  CK(ho::report_hooks().now != nullptr && ho::report_hooks().host_present != nullptr &&
     ho::report_hooks().removed_reason != nullptr && ho::report_hooks().has_messages != nullptr);
  CK(gpu::hostmem::hostmem_hooks().i18n_lookup != nullptr && gpu::hostmem::hostmem_hooks().host_device != nullptr &&
     gpu::hostmem::hostmem_hooks().host_video_memory_groups != nullptr);
  CK(gpu::cardmem::cardmem_hooks().i18n_text != nullptr && gpu::cardmem::cardmem_hooks().host_initialized != nullptr &&
     gpu::cardmem::cardmem_hooks().host_video_memory != nullptr);
  CK(gpu::texheap::texheap_hooks().made_at != nullptr && gpu::texheap::texheap_hooks().host_device != nullptr);
  CK(gpu::draw::draw_hooks().host_list_id != nullptr && gpu::draw::draw_hooks().host_present != nullptr &&
     gpu::draw::draw_hooks().host_depth_bounds != nullptr);
}

TEST(gpu_host_dred_switch_reaches_early_reports_and_list_markers) {
  const Saved saved;
  const auto markers_on = ho::real_host_list_calls().dred_on;
  REQUIRE(markers_on != nullptr);
  for (const bool enabled : {false, true}) {
    auto create = saved.restore.create;
    create.dred_on = enabled ? +[] { return true; } : +[] { return false; };
    ho::set_create_calls(create);
    ho::report_hooks().dred_on = nullptr;
    ho::fill_host_hooks();
    const auto reports_on = ho::report_hooks().dred_on;
    REQUIRE(reports_on != nullptr);
    CK(reports_on() == enabled);
    CK(markers_on() == enabled);
  }
}

TEST(gpu_host_hooks_answer_from_the_cell) {
  const Saved saved;
  stand_in();
  ho::fill_host_hooks();
  { auto old = ho::detail::reset_host_cell(); }
  // Not made: what must not make one says none.
  CK(!gpu::cardmem::cardmem_hooks().host_initialized());
  {
    ho::HostCell& cell = ho::host_cell();
    const std::lock_guard<std::mutex> hold(cell.lock);
    cell.host = std::make_unique<ho::Host>();
    cell.host->device = fake_device();
    cell.done.store(true);
  }
  CK(ho::report_hooks().host_present() && gpu::draw::draw_hooks().host_present());
  CK(gpu::cardmem::cardmem_hooks().host_initialized());
  CK(gpu::hostmem::hostmem_hooks().host_device() == fake_device() &&
     gpu::texheap::texheap_hooks().host_device() == fake_device());
  CK(!ho::report_hooks().has_messages());
  g_removed = 0;
  CK(!ho::report_hooks().removed_reason().has_value());
  g_removed = static_cast<i32>(0x887A'0005u);
  const std::optional<std::string> removed = ho::report_hooks().removed_reason();
  CK(removed.has_value() && removed->find("887A0005") != std::string::npos);
  g_removed = 0;
  CK(gpu::draw::draw_hooks().host_depth_bounds());
  // No adapter: no figures.
  std::array<u64, 4> v{};
  CK(!gpu::cardmem::cardmem_hooks().host_video_memory(&v));
  { auto old = ho::detail::reset_host_cell(); }
}
