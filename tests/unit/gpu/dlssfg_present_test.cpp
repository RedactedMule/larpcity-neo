// dlssfg.rs part 3d2, the title's present, the report and the install wiring, on stand-ins: NGX evaluated on a
// fake core, FSR and MVFG generated through fake contexts (no generation is faked where it fails: refusals and
// failures count and give the generator up), the aside counters, and report()'s lines from the counters. The
// calls tables saved and restored.
#include <d3d12.h>

#include <array>
#include <chrono>
#include <deque>
#include <expected>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/fsr.h"
#include "larp/gpu/fsrfg.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_show.h"
#include "larp/gpu/hudless.h"
#include "larp/gpu/list.h"
#include "larp/gpu/mvfg.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/resource.h"

using namespace larp;
namespace fg = larp::gpu::dlssfg;
namespace dl = larp::gpu::dlss;
namespace rs = larp::gpu::resource;
namespace ffx = larp::gpu::ffx;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_log;
std::vector<std::string> g_ops;
u64 g_completed = 999'999;
u32 g_next_tex = 1000;
u32 g_next_obj = 10;
u64 g_clock = 0;
u32 g_pacers = 0;
usize g_hudless = 0;  // resource id hudless_presented hands out (0: none)
u32 g_hudless_calls = 0;
u32 g_eval_result = 1;
u32 g_eval_calls = 0;
bool g_fsr_ok = true;
bool g_fsr_make_ok = true;
u32 g_fsr_make_calls = 0;
u32 g_fsr_make_flags = 0;
u32 g_fsr_calls = 0;
usize g_fsr_picture = 0;
usize g_fsr_hudless = 0;
usize g_fsr_output = 0;
bool g_mvfg_ok = true;
u32 g_mvfg_calls = 0;
usize g_mvfg_outputs = 0;
std::array<u32, 2> g_mvfg_render{};
bool g_interface_ready = false;
u32 g_interface_back_calls = 0;
bool g_interface_back_ok = true;
u32 g_frames_generated = 0;
bool g_run_ok = true;
bool g_create_ok = true;
std::map<usize, fg::TextureKey> g_descs;

template <class T = void>
T* ptr(usize i) {
  return reinterpret_cast<T*>(i);
}
usize id_of(const void* p) { return reinterpret_cast<usize>(p); }
ID3D12Resource* res(usize i) { return ptr<ID3D12Resource>(i); }

bool has_op(const std::string& s) {
  for (const std::string& o : g_ops) {
    if (o == s) return true;
  }
  return false;
}
bool ops_contain(const std::string& s) {
  for (const std::string& o : g_ops) {
    if (o.contains(s)) return true;
  }
  return false;
}
u32 ops_count(const std::string& s) {
  u32 n = 0;
  for (const std::string& o : g_ops) {
    if (o.contains(s)) ++n;
  }
  return n;
}
u32 log_count(const std::string& s) {
  u32 n = 0;
  for (const std::string& o : g_log) {
    if (o.contains(s)) ++n;
  }
  return n;
}

// NGX on a fake core (dlssfg_feature_test's vtable).
void set_u32(dl::Params*, const char* name, u32 v) {
  g_ops.push_back("set " + std::string(name) + "=" + std::to_string(v));
}
void set_f32(dl::Params*, const char*, f32) {}
void set_resource(dl::Params*, const char* name, void* v) {
  g_ops.push_back("set " + std::string(name) + "=" + std::to_string(id_of(v)));
}
void set_pointer(dl::Params*, const char*, const void*) {}
std::array<usize, 17> g_vtable{};
dl::Params g_params{};
u32 allocate(dl::Params** out) {
  *out = &g_params;
  return 1;
}
u32 destroy(dl::Params*) { return 1; }
u32 create(void*, i32, dl::Params*, void** handle) {
  *handle = ptr(0x77);
  return 1;
}
u32 evaluate_ngx(void*, const void*, const dl::Params*, const void*) {
  ++g_eval_calls;
  return g_eval_result;
}
u32 release_ngx(void*) { return 1; }
dl::Ngx g_ngx{};

std::expected<void, std::string> fake_fsr_generate(const void*, ID3D12GraphicsCommandList*, const larp::gpu::fsrfg::Frame& f) {
  ++g_fsr_calls;
  g_fsr_picture = id_of(f.picture);
  g_fsr_hudless = id_of(f.hudless);
  g_fsr_output = id_of(f.output);
  g_ops.push_back(std::format("fsrgen picture={} hudless={}", g_fsr_picture, g_fsr_hudless));
  if (!g_fsr_ok) return std::unexpected(std::string("fsr refused"));
  return {};
}
std::expected<void, std::string> fake_mvfg_generate(const void*, ID3D12GraphicsCommandList*, const larp::gpu::mvfg::Frame& f) {
  ++g_mvfg_calls;
  g_mvfg_outputs = f.outputs.size();
  g_mvfg_render = f.render;
  g_ops.push_back(std::format("mvgen outputs={}", g_mvfg_outputs));
  if (!g_mvfg_ok) return std::unexpected(std::string("mvfg refused"));
  return {};
}

struct Calls {
  fg::DlssfgCalls before = fg::dlssfg_calls();
  Calls() {
    g_log.clear();
    g_ops.clear();
    g_completed = 999'999;
    g_next_tex = 1000;
    g_next_obj = 10;
    g_clock = 0;
    g_pacers = 0;
    g_hudless = 0;
    g_hudless_calls = 0;
    g_eval_result = 1;
    g_eval_calls = 0;
    g_fsr_ok = true;
    g_fsr_make_ok = true;
    g_fsr_make_calls = 0;
    g_fsr_make_flags = 0;
    g_fsr_calls = 0;
    g_fsr_picture = 0;
    g_fsr_hudless = 0;
    g_fsr_output = 0;
    g_mvfg_ok = true;
    g_mvfg_calls = 0;
    g_mvfg_outputs = 0;
    g_mvfg_render = {};
    g_interface_ready = false;
    g_interface_back_calls = 0;
    g_interface_back_ok = true;
    g_frames_generated = 0;
    g_run_ok = true;
    g_create_ok = true;
    g_descs.clear();
    const dl::Layout& layout = dl::kLayouts[1];
    g_vtable[layout.set_u32] = reinterpret_cast<usize>(&set_u32);
    g_vtable[layout.set_f32] = reinterpret_cast<usize>(&set_f32);
    g_vtable[layout.set_d3d12] = reinterpret_cast<usize>(&set_resource);
    g_vtable[layout.set_pointer] = reinterpret_cast<usize>(&set_pointer);
    g_params.vtable = g_vtable.data();
    g_ngx = dl::Ngx{};
    g_ngx.allocate = allocate;
    g_ngx.destroy = destroy;
    g_ngx.create = create;
    g_ngx.evaluate = evaluate_ngx;
    g_ngx.release = release_ngx;
    g_ngx.layout = layout;
    fg::DlssfgCalls c;
    c.log = [](int level, const std::string& text) { g_log.push_back(std::to_string(level) + " " + text); };
    c.ngx = []() -> const dl::Ngx* { return &g_ngx; };
    c.unlock_loaded_providers = [] {};
    c.log_video_memory = [](const char*) {};
    c.model_folder_named = [] { return false; };
    c.create_texture = [](const D3D12_RESOURCE_DESC*, i32) -> std::optional<std::expected<ID3D12Resource*, std::string>> {
      if (!g_create_ok) return std::unexpected(std::string("refused"));
      return res(g_next_tex++);
    };
    c.release = [](ID3D12Resource* t) { g_ops.push_back("rel " + std::to_string(id_of(t))); };
    c.release_object = [](void* o) { g_ops.push_back("obj " + std::to_string(id_of(o))); };
    c.desc = [](ID3D12Resource* t, D3D12_RESOURCE_DESC* out) {
      *out = D3D12_RESOURCE_DESC{};
      out->Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
      out->Width = 64;
      out->Height = 64;
      out->DepthOrArraySize = 1;
      out->MipLevels = 1;
      out->Format = DXGI_FORMAT_R8G8B8A8_UNORM;
      out->SampleDesc.Count = 1;
      if (const auto it = g_descs.find(id_of(t)); it != g_descs.end()) {
        out->Width = it->second.width;
        out->Height = it->second.height;
        out->Format = static_cast<DXGI_FORMAT>(it->second.format);
      }
    };
    c.create_fence = []() -> void* { return ptr(7); };
    c.fence_completed = [](void*) { return g_completed; };
    c.add_ref_object = [](void* o) { g_ops.push_back("ar " + std::to_string(id_of(o))); };
    c.create_allocator = []() -> std::expected<ID3D12CommandAllocator*, std::string> { return ptr<ID3D12CommandAllocator>(g_next_obj++); };
    c.create_list = [](ID3D12CommandAllocator*) -> std::expected<ID3D12GraphicsCommandList*, std::string> {
      return ptr<ID3D12GraphicsCommandList>(g_next_obj++);
    };
    c.close_list = [](ID3D12GraphicsCommandList*) -> std::expected<void, std::string> { return {}; };
    c.reset_allocator = [](ID3D12CommandAllocator*) -> std::expected<void, std::string> { return {}; };
    c.reset_list = [](ID3D12GraphicsCommandList*, ID3D12CommandAllocator*) -> std::expected<void, std::string> { return {}; };
    c.run_own = [](ID3D12GraphicsCommandList* l, void*, u64 value) -> std::expected<void, std::string> {
      g_ops.push_back("run " + std::to_string(id_of(l)) + " " + std::to_string(value));
      if (!g_run_ok) return std::unexpected(std::string("no run"));
      return {};
    };
    c.back_buffer = [](void*) -> std::expected<ID3D12Resource*, std::string> { return res(9); };
    c.barrier = [](ID3D12GraphicsCommandList*, ID3D12Resource* r, i32 before, i32 after) {
      g_ops.push_back("barrier " + std::to_string(id_of(r)) + " " + std::to_string(before) + ">" + std::to_string(after));
    };
    c.copy_whole = [](ID3D12GraphicsCommandList*, ID3D12Resource* to, ID3D12Resource* from) {
      g_ops.push_back("copy " + std::to_string(id_of(to)) + "<" + std::to_string(id_of(from)));
    };
    c.present = [](void* sc, u32) -> i32 {
      g_ops.push_back("present " + std::to_string(id_of(sc)));
      return 0;
    };
    c.presented = [](i32) {};
    c.card_times = [] { return false; };
    c.zones_begin = [](gpu::cardzones::OwnerLanded&, ID3D12GraphicsCommandList*, const char*) {};
    c.zones_close = [](gpu::cardzones::OwnerLanded&, ID3D12GraphicsCommandList*) {};
    c.zones_not_sent = [](gpu::cardzones::OwnerLanded&) {};
    c.zones_landed = [](gpu::cardzones::OwnerLanded&) {};
    c.zones_mark = [](gpu::cardzones::OwnerLanded&, ID3D12GraphicsCommandList*, const char* name) {
      g_ops.push_back(std::string("mark ") + name);
    };
    c.now = [] { return fg::Instant(fg::Nanos(static_cast<i64>(g_clock))); };
    c.sleep = [](std::chrono::nanoseconds d) { g_clock += static_cast<u64>(d.count()); };
    c.start_pacer = [] { ++g_pacers; };
    c.has_host = [] { return true; };
    c.hudless_presented = [](ID3D12Resource*) {
      ++g_hudless_calls;
      return g_hudless != 0 ? res(g_hudless) : nullptr;
    };
    c.bracket = [](const rs::HostTexture& t, u32) {
      using gpu::barriers::Texture;
      Texture one{};
      one.resource = t.texture;
      return std::pair{std::vector<Texture>{one}, std::vector<Texture>{one}};
    };
    c.record_textures = [](ID3D12GraphicsCommandList*, std::span<const gpu::barriers::Texture> ts) {
      g_ops.push_back("rectex " + std::to_string(ts.size()));
    };
    c.frames_generated = [] { ++g_frames_generated; };
    c.mvfg_interface_ready = [] { return g_interface_ready; };
    c.mvfg_interface_back = [](ID3D12GraphicsCommandList*, ID3D12Resource* picture, ID3D12Resource* hudless,
                               std::span<ID3D12Resource* const> outputs, std::array<u32, 2>, i32)
        -> std::expected<void, std::string> {
      ++g_interface_back_calls;
      g_ops.push_back(std::format("ifaceback picture={} hudless={} outputs={}", id_of(picture), id_of(hudless),
                                  outputs.size()));
      if (!g_interface_back_ok) return std::unexpected(std::string("no interface"));
      return std::expected<void, std::string>{};
    };
    c.fsrfg_make = [](ffx::Library library, std::array<u32, 2>, i32, std::array<u32, 2>, u32 flags)
        -> std::expected<fg::FsrfgContext, std::string> {
      ++g_fsr_make_calls;
      g_fsr_make_flags = flags;
      if (!g_fsr_make_ok) return std::unexpected(std::string("no context"));
      fg::FsrfgContext context;
      context.context = std::shared_ptr<void>(ptr(1), [](void*) { g_ops.emplace_back("fsrctx drop"); });
      context.provider = "fake provider";
      context.memory = u64{1} << 20;
      context.library = library;
      context.generate = fake_fsr_generate;
      return context;
    };
    c.mvfg_make = [](std::array<u32, 2>, i32, std::array<u32, 2>) -> std::expected<fg::MvfgContext, std::string> {
      fg::MvfgContext context;
      context.context = std::shared_ptr<void>(ptr(1), [](void*) { g_ops.emplace_back("mvctx drop"); });
      context.memory = u64{2} << 20;
      context.generate = fake_mvfg_generate;
      return context;
    };
    fg::set_dlssfg_calls(c);
    fg::detail::reset_for_tests();
    fg::detail::reset_presenting_for_tests();
    fg::detail::reset_features_for_tests();
  }
  ~Calls() {
    fg::detail::reset_presenting_for_tests();
    fg::detail::reset_for_tests();
    fg::detail::reset_features_for_tests();
    fg::set_dlssfg_calls(before);
  }
  Calls(const Calls&) = delete;
  Calls& operator=(const Calls&) = delete;
};

// A texture whose resource is never touched (host_show_test's Plain).
class Plain final : public ID3D12Resource {
 public:
  HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void** out) override {
    *out = nullptr;
    return E_NOINTERFACE;
  }
  ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
  ULONG STDMETHODCALLTYPE Release() override {
    const ULONG left = --refs_;
    if (left == 0) delete this;
    return left;
  }
  HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID, UINT*, void*) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID, UINT, const void*) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID, const IUnknown*) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE SetName(LPCWSTR) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE GetDevice(REFIID, void** out) override {
    *out = nullptr;
    return E_NOINTERFACE;
  }
  HRESULT STDMETHODCALLTYPE Map(UINT, const D3D12_RANGE*, void**) override { return E_NOTIMPL; }
  void STDMETHODCALLTYPE Unmap(UINT, const D3D12_RANGE*) override {}
  D3D12_RESOURCE_DESC STDMETHODCALLTYPE GetDesc() override {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = 64;
    d.Height = 64;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    d.SampleDesc.Count = 1;
    return d;
  }
  D3D12_GPU_VIRTUAL_ADDRESS STDMETHODCALLTYPE GetGPUVirtualAddress() override { return 0; }
  HRESULT STDMETHODCALLTYPE WriteToSubresource(UINT, const D3D12_BOX*, const void*, UINT, UINT) override {
    return E_NOTIMPL;
  }
  HRESULT STDMETHODCALLTYPE ReadFromSubresource(void*, UINT, UINT, UINT, const D3D12_BOX*) override {
    return E_NOTIMPL;
  }
  HRESULT STDMETHODCALLTYPE GetHeapProperties(D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS*) override { return E_NOTIMPL; }

 private:
  ~Plain() = default;
  ULONG refs_ = 1;
};

std::shared_ptr<rs::HostTexture> shown_texture() {
  return rs::detail::texture_for_tests(new Plain(), 0, std::nullopt);
}

fg::Camera valid_camera() {
  fg::Camera camera;
  camera.matrix = {{{1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}}};
  camera.near_plane = 0.1f;
  camera.far_plane = 100.0f;
  camera.fov_degrees = 57.29577951308232f;  // 1 radian
  camera.aspect = 1.0f;
  return camera;
}

void offer(fg::Generator g, u32 most) {
  fg::detail::state().offered[fg::index(g)].set(std::expected<u32, std::string>(most));
}

void submit_inputs(bool with_camera = true) {
  fg::Inputs inputs;
  inputs.copies = std::make_shared<fg::InputCopies>();
  inputs.copies->depth = res(60);
  inputs.copies->vectors = res(61);
  inputs.render = {32, 32};
  inputs.vectors_size = {16, 16};
  inputs.vectors_scale = {1.0f, 1.0f};
  inputs.jitter = {0.0f, 0.0f};
  inputs.reset = false;
  inputs.planes = {0.1f, 100.0f};
  inputs.fov = 1.0f;
  inputs.depth_inverted = false;
  inputs.vectors_jittered = false;
  inputs.vectors_at_output = false;
  if (with_camera) inputs.camera = valid_camera();
  fg::detail::InputState& in = fg::detail::inputs_state();
  std::lock_guard held(in.submitted_lock);
  in.submitted = std::move(inputs);
}

bool present_once(const rs::HostTexture& shown, bool plain = false) {
  return fg::present(ptr(5), shown, {}, {64, 64}, {64, 64}, 28, plain);
}

// Turning a generator on forgets the inputs of frames before it (the Rust's switch), so a generation test
// turns it on first and submits the frame's inputs after.
void prime(fg::Generator generator, u32 count) {
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  std::lock_guard held(s.lock);
  CK(fg::switch_to(s.presenting, ptr(5), {64, 64}, 28, generator, count) == count);
}

}  // namespace

TEST(dlssfg_present_off_consumes_the_hudless_copy) {
  Calls calls;
  const auto shown = shown_texture();
  g_hudless = 555;
  CK(!present_once(*shown));
  CK(g_hudless_calls == 1);
  CK(has_op("rel 555"));  // let go at the return, never taken for a later frame
  CK(fg::detail::state().title_frames.load() == 0);
}

TEST(dlssfg_present_plain_and_no_inputs_step_aside) {
  Calls calls;
  offer(fg::Generator::Dlss, 1);
  CK(fg::ask(1) == 1);
  const auto shown = shown_texture();
  // Read back at once: stepped aside, nothing generated, our side on.
  CK(!present_once(*shown, true));
  CK(fg::detail::state().stepped_aside.load() == 1);
  CK(fg::generated_each() == 1 && fg::detail::presenting_state().presenting.has_value());
  // No dispatch submitted since: no inputs.
  CK(!present_once(*shown));
  CK(fg::detail::state().no_inputs.load() == 1);
  CK(g_eval_calls == 0 && g_frames_generated == 0);
}

// Regression for the empty-deque assertion: take_due on an empty waiting deque is none (the Rust's
// front() Option), and turning a generator on at a present forgets that frame's inputs (the Rust's
// switch), leaving nothing waiting -- checked with empty(), never a front() on an empty deque.
TEST(dlssfg_present_turning_on_forgets_prior_inputs_and_empty_waiting_is_safe) {
  Calls calls;
  std::deque<std::pair<fg::Instant, fg::Shown>> waiting;
  CK(!fg::take_due(waiting, fg::Instant{}).has_value());
  offer(fg::Generator::Dlss, 1);
  CK(fg::ask(1) == 1);
  const auto shown = shown_texture();
  submit_inputs();
  CK(!present_once(*shown));
  CK(fg::detail::state().no_inputs.load() == 1);
  CK(g_eval_calls == 0);
  {
    fg::detail::PresentingState& s = fg::detail::presenting_state();
    std::lock_guard held(s.lock);
    CK(s.presenting.has_value() && s.presenting->waiting.empty());
  }
  submit_inputs();
  CK(present_once(*shown));
  CK(g_eval_calls == 1);
}

TEST(dlssfg_present_no_camera_steps_aside_said_once) {
  Calls calls;
  offer(fg::Generator::Dlss, 1);
  CK(fg::ask(1) == 1);
  prime(fg::Generator::Dlss, 1);
  const auto shown = shown_texture();
  submit_inputs(false);
  CK(!present_once(*shown));
  CK(fg::detail::state().no_camera.load() == 1);
  submit_inputs(false);
  CK(!present_once(*shown));
  CK(fg::detail::state().no_camera.load() == 2);
  CK(log_count("not the camera of its upscaler dispatch") == 1);
  CK(g_eval_calls == 0);
}

TEST(dlssfg_present_ngx_generates_queues_and_reuses_the_feature) {
  Calls calls;
  offer(fg::Generator::Dlss, 1);
  CK(fg::ask(1) == 1);
  prime(fg::Generator::Dlss, 1);
  g_hudless = 555;
  const auto shown = shown_texture();
  submit_inputs();
  CK(present_once(*shown));
  CK(g_eval_calls == 1);
  CK(has_op("set DLSSG.HUDLess=555"));
  CK(fg::detail::state().generated[fg::index(fg::Generator::Dlss)].load() == 1);
  CK(fg::detail::state().resets.load() == 1);
  CK(fg::detail::state().title_frames.load() == 1);
  CK(g_frames_generated == 1);
  CK(fg::features_made(fg::Generator::Dlss) == 1);
  CK(ops_contain(std::format(" {}>{}", fg::kPictureRest, 0x400)));  // kept, picture rest to copy dest
  CK(ops_contain("rectex 1"));
  CK(ops_contain("mark layer: DLSS frame generation"));
  CK(ops_contain("present 5"));  // the first generated picture shown
  {
    fg::detail::PresentingState& s = fg::detail::presenting_state();
    std::lock_guard held(s.lock);
    CK(s.presenting.has_value() && s.presenting->waiting.size() == 1);
    if (s.presenting && s.presenting->waiting.size() == 1) {
      CK(s.presenting->waiting.front().second == fg::Shown{true, 0});
    }
    CK(s.presenting->anchor.has_value());
    CK(!s.presenting->anew && s.presenting->earlier.has_value());
  }
  // The next frame: the feature in use is kept, no reset (not anew, earlier there).
  g_clock += 10'000'000;
  submit_inputs();
  CK(present_once(*shown));
  CK(g_eval_calls == 2);
  CK(fg::features_made(fg::Generator::Dlss) == 1);
  CK(fg::detail::state().resets.load() == 1);
  CK(fg::detail::state().generated[fg::index(fg::Generator::Dlss)].load() == 2);
}

TEST(dlssfg_present_ngx_evaluation_failure_shows_the_title_picture) {
  Calls calls;
  offer(fg::Generator::Dlss, 1);
  CK(fg::ask(1) == 1);
  prime(fg::Generator::Dlss, 1);
  g_eval_result = 0xBAD0'0000u;
  const auto shown = shown_texture();
  submit_inputs();
  CK(present_once(*shown));  // the title's picture in ours, shown once
  CK(fg::detail::state().failed[fg::index(fg::Generator::Dlss)].load() == 1);
  CK(fg::detail::state().generated[fg::index(fg::Generator::Dlss)].load() == 0);
  CK(log_count("an evaluation returned") == 1);
  CK(ops_contain("present 5"));
  CK(g_frames_generated == 0);
}

TEST(dlssfg_present_fsr_generates_with_its_flags) {
  Calls calls;
  offer(fg::Generator::Fsr, 1);
  CK(fg::ask(1) == 1);
  CK(fg::chosen() == fg::Generator::Fsr);
  prime(fg::Generator::Fsr, 1);
  g_hudless = 555;
  const auto shown = shown_texture();
  submit_inputs();
  {
    fg::detail::InputState& in = fg::detail::inputs_state();
    std::lock_guard held(in.submitted_lock);
    in.submitted->depth_inverted = true;
    in.submitted->vectors_jittered = true;
    in.submitted->vectors_at_output = true;
  }
  CK(present_once(*shown));
  CK(g_fsr_make_calls == 1);
  CK(g_fsr_make_flags == larp::gpu::fsrfg::flags(true, true, true, 28));
  CK(g_fsr_calls == 1);
  CK(g_fsr_picture == 1000);  // kept: FSR is given the title's picture, not the bare one
  CK(g_fsr_hudless == 555);
  CK(g_fsr_output == 1001);
  CK(g_interface_back_calls == 0);
  CK(fg::detail::state().generated[fg::index(fg::Generator::Fsr)].load() == 1);
}

TEST(dlssfg_present_ditto_generates_from_the_bare_picture_and_puts_the_interface_back) {
  Calls calls;
  offer(fg::Generator::Ditto, 1);
  fg::ask_generator(4);
  CK(fg::ask(1) == 1);
  prime(fg::Generator::Ditto, 1);
  g_hudless = 555;
  g_interface_ready = true;
  g_descs[555] = fg::TextureKey{64, 64, 28};
  g_descs[1000] = fg::TextureKey{64, 64, 28};
  const auto shown = shown_texture();
  submit_inputs();
  CK(present_once(*shown));
  CK(g_fsr_calls == 1);
  CK(g_fsr_picture == 555);  // the bare picture
  CK(g_interface_back_calls == 1);
  CK(ops_contain("ifaceback picture=1000 hudless=555 outputs=1"));
  CK(fg::detail::state().generated[fg::index(fg::Generator::Ditto)].load() == 1);
}

TEST(dlssfg_present_mvfg_generates_its_frames) {
  Calls calls;
  offer(fg::Generator::Mvfg, 2);
  fg::ask_generator(3);
  CK(fg::ask(2) == 2);
  prime(fg::Generator::Mvfg, 2);
  const auto shown = shown_texture();
  submit_inputs();
  CK(present_once(*shown));
  CK(g_mvfg_calls == 1);
  CK(g_mvfg_outputs == 2);
  CK(g_mvfg_render == std::array<u32, 2>{16, 16});  // the vectors' size, as the Rust passes it
  CK(fg::detail::state().generated[fg::index(fg::Generator::Mvfg)].load() == 2);
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  std::lock_guard held(s.lock);
  CK(s.presenting.has_value() && s.presenting->waiting.size() == 2);
  if (s.presenting && s.presenting->waiting.size() == 2) {
    CK(s.presenting->waiting.front().second == fg::Shown{false, 1});
    CK(s.presenting->waiting.back().second == fg::Shown{true, 0});
  }
}

TEST(dlssfg_present_fsr_failures_count_show_kept_and_give_up_at_eight) {
  Calls calls;
  offer(fg::Generator::Fsr, 1);
  CK(fg::ask(1) == 1);
  prime(fg::Generator::Fsr, 1);
  g_fsr_ok = false;
  const auto shown = shown_texture();
  const u32 before = ops_count("present 5");
  for (u32 n = 1; n <= 8; ++n) {
    submit_inputs();
    CK(present_once(*shown));
    CK(fg::detail::state().failed[fg::index(fg::Generator::Fsr)].load() == n);
    CK(fg::detail::state().generated[fg::index(fg::Generator::Fsr)].load() == 0);
  }
  CK(ops_count("present 5") == before + 8);  // the title's picture shown each time
  CK(log_count("presented as it is (said once; counted)") == 1);
  CK(log_count("8 generations failed in a row") == 1);
  CK(fg::detail::state().gave_up[fg::index(fg::Generator::Fsr)].get() != nullptr);
  CK(g_frames_generated == 0);
}

TEST(dlssfg_present_a_refused_feature_is_not_asked_again) {
  Calls calls;
  offer(fg::Generator::Fsr, 1);
  CK(fg::ask(1) == 1);
  prime(fg::Generator::Fsr, 1);
  g_fsr_make_ok = false;
  const auto shown = shown_texture();
  submit_inputs();
  CK(present_once(*shown));  // ran, no feature: the title's picture shown
  CK(g_fsr_make_calls == 1 && g_fsr_calls == 0);
  CK(fg::detail::state().failed[fg::index(fg::Generator::Fsr)].load() == 1);
  submit_inputs();
  CK(!present_once(*shown));  // refused: stepped aside with the failure counted
  CK(g_fsr_make_calls == 1);
  CK(fg::detail::state().failed[fg::index(fg::Generator::Fsr)].load() == 2);
}

TEST(dlssfg_present_a_list_of_ours_that_did_not_run_gives_up) {
  Calls calls;
  offer(fg::Generator::Fsr, 1);
  CK(fg::ask(1) == 1);
  prime(fg::Generator::Fsr, 1);
  g_run_ok = false;
  const auto shown = shown_texture();
  submit_inputs();
  CK(!present_once(*shown));
  CK(fg::detail::state().failed[fg::index(fg::Generator::Fsr)].load() == 1);
  CK(fg::detail::state().gave_up[fg::index(fg::Generator::Fsr)].get() != nullptr);
  CK(log_count("a list of ours did not run") >= 1);
}

TEST(dlssfg_present_no_textures_gives_up) {
  Calls calls;
  offer(fg::Generator::Fsr, 1);
  CK(fg::ask(1) == 1);
  prime(fg::Generator::Fsr, 1);
  g_create_ok = false;
  const auto shown = shown_texture();
  submit_inputs();
  CK(!present_once(*shown));
  CK(fg::detail::state().failed[fg::index(fg::Generator::Fsr)].load() == 1);
  CK(fg::detail::state().gave_up[fg::index(fg::Generator::Fsr)].get() != nullptr);
  CK(log_count("no textures for the generated frames") == 1);
}

TEST(dlssfg_report_takes_the_counters_and_says_them) {
  Calls calls;
  fg::detail::State& st = fg::detail::state();
  // Off all through and no title frames: no lines.
  fg::report(20.0);
  CK(g_log.empty());
  st.title_frames.store(10);
  st.generated[fg::index(fg::Generator::Dlss)].store(120);
  st.generated[fg::index(fg::Generator::Fsr)].store(60);
  st.generated[fg::index(fg::Generator::Mvfg)].store(30);
  st.generated[fg::index(fg::Generator::Ditto)].store(15);
  st.failed[fg::index(fg::Generator::Dlss)].store(5);
  st.failed[fg::index(fg::Generator::Fsr)].store(2);
  st.failed[fg::index(fg::Generator::Mvfg)].store(1);
  st.resets.store(3);
  st.no_inputs.store(4);
  st.no_camera.store(1);
  st.stepped_aside.store(2);
  fg::detail::inputs_state().copied.store(7);
  fg::detail::inputs_state().unsubmitted.store(9);
  fg::detail::inputs_state().copies_made.store(11);
  fg::detail::presenting_state().presented.store(90);
  fg::detail::presenting_state().late.store(2);
  fg::detail::presenting_state().dropped.store(3);
  CK(fg::ask(1) == 0);  // nothing offered for the asked generator: still off, but title frames were counted
  fg::report(20.0);     // first report: no seconds yet, per-second figures 0.0
  CK(g_log.size() == 3);
  CK(g_log[0].contains("frame generation by MVFG: per second 0.0 frames generated; per frame of the title 0.05 failed"));
  CK(g_log[1].contains("frame generation by DittoSR: per second 0.0"));
  CK(g_log[2].contains("frame generation off: per second 0.0 frames generated by DLSS and 0.0 by FSR"));
  CK(st.generated[fg::index(fg::Generator::Dlss)].load() == 0);
  CK(fg::detail::inputs_state().copies_made.load() == 11);  // since the start: not taken
  // A second stretch, two seconds on: per-second figures over it.
  g_clock += 2'000'000'000;
  st.title_frames.store(20);
  st.generated[fg::index(fg::Generator::Dlss)].store(120);
  st.generated[fg::index(fg::Generator::Fsr)].store(60);
  st.generated[fg::index(fg::Generator::Mvfg)].store(30);
  st.failed[fg::index(fg::Generator::Dlss)].store(4);
  fg::detail::presenting_state().presented.store(90);
  fg::detail::inputs_state().copied.store(7);
  fg::detail::inputs_state().unsubmitted.store(9);
  g_log.clear();
  fg::report(20.0);
  CK(g_log.size() == 3);
  CK(g_log[0].contains("by MVFG: per second 15.0 frames generated"));
  CK(g_log[2].contains("per second 60.0 frames generated by DLSS and 30.0 by FSR, 45.0 presented by it, 10.0 of the title's frames"));
  CK(g_log[2].contains("0.35 input copies"));
  CK(g_log[2].contains("9 inputs of lists never submitted"));
  CK(g_log[2].contains("11 input copy pairs"));
  CK(fg::detail::inputs_state().unsubmitted.load() == 0);
}

TEST(dlssfg_install_fills_the_tables_dlssfg_answers) {
  Calls calls;
  const fg::DlssfgCalls dlssfg_before = fg::dlssfg_calls();
  const larp::gpu::fsr::FsrCalls fsr_before = larp::gpu::fsr::fsr_calls();
  const dl::NgxCalls ngx_before = dl::ngx_calls();
  const larp::gpu::hudless::HudlessHooks hudless_before = larp::gpu::hudless::hudless_hooks();
  const larp::gpu::host::ShowCalls show_before = larp::gpu::host::show_calls();
  const larp::gpu::present::PresentHooks present_before = larp::gpu::present::present_hooks();
  const larp::gpu::mvfg::MvfgCalls mvfg_before = larp::gpu::mvfg::mvfg_calls();
  const larp::gpu::list::ListHooks list_before = larp::gpu::list::list_hooks();
  const larp::gpu::queue::QueueHooks queue_before = larp::gpu::queue::queue_hooks();
  fg::install();
  CK(larp::gpu::fsr::fsr_calls().dlssfg_dispatched != nullptr);
  CK(dl::ngx_calls().dlssfg_dispatched != nullptr);
  // The dispatched adapters reach dlssfg::dispatched (nothing copied with no host resource).
  {
    larp::gpu::fsr::Dispatched d;
    larp::gpu::fsr::fsr_calls().dlssfg_dispatched(nullptr, nullptr, d);
    CK(fg::detail::inputs_state().copied.load() == 0);
  }
  const auto hudless_hooks = larp::gpu::hudless::hudless_hooks();
  CK(hudless_hooks.dlssfg_generated_each != nullptr);
  CK(hudless_hooks.dlssfg_generated_each() == fg::generated_each());
  CK(hudless_hooks.dlssfg_texture != nullptr);  // install_inputs()' entry kept
  const larp::gpu::host::ShowCalls show = larp::gpu::host::show_calls();
  CK(show.dlssfg_present != nullptr && show.dlssfg_before_resize != nullptr);
  show.dlssfg_before_resize();
  {
    larp::gpu::host::Host host;
    const auto shown = shown_texture();
    g_hudless = 555;
    const u32 before = g_hudless_calls;
    CK(!show.dlssfg_present(host, ptr(5), *shown, {}, {64, 64}, {64, 64}, 28, false));
    CK(g_hudless_calls == before + 1);  // the adapter reaches present(), which consumes the hudless copy
  }
  const larp::gpu::present::PresentHooks ph = larp::gpu::present::present_hooks();
  CK(ph.dlssfg_running != nullptr && !ph.dlssfg_running().has_value());
  CK(ph.dlssfg_generated_each != nullptr && ph.dlssfg_generated_each() == fg::generated_each());
  CK(ph.dlssfg_asked_count != nullptr && ph.dlssfg_asked_count() == fg::asked_count());
  CK(ph.slfg_live != nullptr && !ph.slfg_live());
  // Put every table back.
  larp::gpu::fsr::set_fsr_calls(fsr_before);
  dl::set_ngx_calls(ngx_before);
  larp::gpu::hudless::set_hudless_hooks(hudless_before);
  larp::gpu::host::set_show_calls(show_before);
  larp::gpu::present::set_present_hooks(present_before);
  larp::gpu::mvfg::set_mvfg_calls(mvfg_before);
  larp::gpu::list::set_list_hooks(list_before);
  larp::gpu::queue::set_queue_hooks(queue_before);
  fg::set_dlssfg_calls(dlssfg_before);
}
