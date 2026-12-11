// slfg.rs part 2: before_present (the constants and tags of a frame, and the switch to the count asked for),
// after_present, resizing, shown_per_frame, status and line, on stand-in Streamline exports and stand-in calls
// (part 1's slfg_test.cpp harness, widened): SL's exports record what they are given and answer by the knobs
// below; dlssfg's asked count and inputs, mfg's unlocker calls are the SlfgCalls stand-ins. The real
// dlssfg::for_streamline provider is not ported yet, so its stand-in here is the whole of that side.
// shader_replace.h first: windows.h (through host_device.h) defines `interface`, a name it uses.
#include "larp/gpu/shader_replace.h"
#include "larp/gpu/slfg.h"

#include <map>
#include <optional>
#include <string>
#include <vector>

#include "check.h"

using namespace larp;
namespace sl = larp::gpu::slfg;
namespace abi = larp::gpu::slfg::abi;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_seen;
std::map<void*, int> g_refs;
usize g_next = 0x100;
abi::ApiErrorCallback g_error_cb = nullptr;
std::vector<std::weak_ptr<void>> g_keeps;

void* made() {
  void* p = reinterpret_cast<void*>((g_next++) << 4);
  g_refs[p] = 1;
  return p;
}

struct Cfg {
  bool files_ok = true;
  u32 wanted = 2;
  bool give_inputs = true;
  std::array<u32, 2> render{1280, 720};
  std::array<u32, 2> vectors_size{640, 360};
  i32 constants_code = 0;
  i32 tag_code = 0;
  u32 token_mode = 0;  // 0 ok, 1 failing code, 2 null token
  i32 probe_code = 0;
  u32 probe_max = 3;
  i32 after_code = 0;
  u32 actually_presented = 3;
  u32 status_code = 0;
  u32 effective = 3;
  bool gate = false;
  std::optional<std::string> note;
  std::map<u32, i32> set_fail_by_gen;
  u32 unlocks = 0;
  u32 keeps_made = 0;
};
Cfg g_cfg;

i32 t_zero() { return 0; }

i32 t_ok2(const void*) { return 0; }

i32 t_init(const abi::Preferences*, u64) { return 0; }
i32 t_supported(u32, const abi::AdapterInfo*) { return 0; }
i32 t_requirements(u32, abi::FeatureRequirements* r) {
  *r = abi::FeatureRequirements{};
  return 0;
}
i32 t_version(u32, abi::FeatureVersion* v) {
  *v = abi::FeatureVersion{};
  return 0;
}
i32 t_upgrade(void** raw) {
  *raw = made();
  return 0;
}
i32 t_native(void*, void** native) {
  *native = made();
  return 0;
}
i32 t_set_constants(const abi::Constants* c, const abi::FrameToken* token, const abi::ViewportHandle* vp) {
  g_seen.push_back(std::format("constants reset={} depthinv={} near={} token={} vp={}", c->reset, c->depth_inverted,
                               c->camera_near, reinterpret_cast<usize>(token), vp->value));
  return g_cfg.constants_code;
}
i32 t_set_tag(const abi::FrameToken* token, const abi::ViewportHandle* vp, const abi::ResourceTag* tags, u32 count,
              void*) {
  std::string s = std::format("tags token={} vp={} n={}", reinterpret_cast<usize>(token), vp->value, count);
  for (u32 i = 0; i < count; ++i) {
    const abi::ResourceTag& t = tags[i];
    s += std::format(" [k={} l={} res={} st={} ext={}x{}]", t.kind, t.lifecycle,
                     t.resource ? std::format("{:x}", reinterpret_cast<usize>(t.resource->native)) : std::string("-"),
                     t.resource ? t.resource->state : 999u, t.extent.width, t.extent.height);
  }
  g_seen.push_back(s);
  return g_cfg.tag_code;
}
i32 t_token(abi::FrameToken** token, const u32* index) {
  if (g_cfg.token_mode == 1) {
    *token = nullptr;
    return 5;
  }
  if (g_cfg.token_mode == 2) {
    *token = nullptr;
    return 0;
  }
  *token = reinterpret_cast<abi::FrameToken*>(static_cast<usize>(*index) * 2);
  return 0;
}
i32 t_dlssg_set(const abi::ViewportHandle* vp, const abi::DlssgOptions* o) {
  g_error_cb = o->on_error_callback;
  g_seen.push_back(std::format("set mode={} gen={} flags={} buffers={} color={}x{} cb={} vp={}", o->mode,
                               o->num_frames_to_generate, o->flags, o->num_back_buffers, o->color_width,
                               o->color_height, o->on_error_callback ? 1 : 0, vp->value));
  const auto it = g_cfg.set_fail_by_gen.find(o->num_frames_to_generate);
  return it == g_cfg.set_fail_by_gen.end() ? 0 : it->second;
}
i32 t_dlssg_get(const abi::ViewportHandle* vp, abi::DlssgState* s, const abi::DlssgOptions* o) {
  if (o != nullptr) {
    g_seen.push_back(std::format("probe vp={} mode={} buffers={} color={}x{} max={}", vp->value, o->mode,
                                 o->num_back_buffers, o->color_width, o->color_height, g_cfg.probe_max));
    if (g_cfg.probe_code == 0) s->num_frames_to_generate_max = g_cfg.probe_max;
    return g_cfg.probe_code;
  }
  g_seen.push_back(std::format("getstate vp={}", vp->value));
  if (g_cfg.after_code == 0) {
    s->num_frames_actually_presented = g_cfg.actually_presented;
    s->status = g_cfg.status_code;
  }
  return g_cfg.after_code;
}
i32 t_feature(u32, const char* name, void** out) {
  const std::string n = name;
  *out = n == "slDLSSGSetOptions"    ? reinterpret_cast<void*>(&t_dlssg_set)
         : n == "slDLSSGGetState"    ? reinterpret_cast<void*>(&t_dlssg_get)
         : n == "slReflexSetOptions" ? reinterpret_cast<void*>(&t_zero)
         : n == "slReflexSleep"      ? reinterpret_cast<void*>(&t_zero)
         : n == "slPCLSetMarker"     ? reinterpret_cast<void*>(&t_zero)
                                     : reinterpret_cast<void*>(&t_zero);
  return 0;
}

sl::SlfgCalls stand_ins() {
  sl::SlfgCalls c;
  c.env = [](std::string_view name) -> std::optional<std::string> {
    if (name == "LARP_FG_BACKEND") return std::string("sl");
    if (name == "LARP_STREAMLINE_DIR") return std::string("C:\\sl");
    if (name == "LARP_STREAMLINE_VERIFY") return std::string("0");
    if (name == "LARP_SL_BUFFERS") return std::string("3");
    return std::nullopt;
  };
  c.is_file = [](const std::string&) { return g_cfg.files_ok; };
  c.is_dir = [](const std::string&) { return false; };
  c.load_library = [](const std::u16string&) -> std::expected<void*, std::string> { return reinterpret_cast<void*>(0x5000); };
  c.get_proc = [](void*, const char* name) -> void* {
    const std::string n = name;
    if (n == "slInit") return reinterpret_cast<void*>(&t_init);
    if (n == "slIsFeatureSupported") return reinterpret_cast<void*>(&t_supported);
    if (n == "slGetFeatureRequirements") return reinterpret_cast<void*>(&t_requirements);
    if (n == "slGetFeatureVersion") return reinterpret_cast<void*>(&t_version);
    if (n == "slUpgradeInterface") return reinterpret_cast<void*>(&t_upgrade);
    if (n == "slGetNativeInterface") return reinterpret_cast<void*>(&t_native);
    if (n == "slGetFeatureFunction") return reinterpret_cast<void*>(&t_feature);
    if (n == "slGetNewFrameToken") return reinterpret_cast<void*>(&t_token);
    if (n == "slSetD3DDevice") return reinterpret_cast<void*>(&t_ok2);
    if (n == "slSetConstants") return reinterpret_cast<void*>(&t_set_constants);
    if (n == "slSetTagForFrame") return reinterpret_cast<void*>(&t_set_tag);
    return reinterpret_cast<void*>(&t_zero);
  };
  c.free_library = [](void*) {};
  c.adapters_by_preference = []() -> std::optional<std::vector<std::optional<sl::AdapterDesc>>> {
    return std::vector<std::optional<sl::AdapterDesc>>{sl::AdapterDesc{u"card", 0, sl::Luid{7, 0}}};
  };
  c.adapter_luid = [](ID3D12Device*) { return sl::Luid{7, 0}; };
  c.create_queue = [](void*) -> std::expected<void*, sl::WinError> { return made(); };
  c.add_ref = [](void* o) { ++g_refs[o]; };
  c.release = [](void* o) { --g_refs[o]; };
  c.log = [](int level, std::string_view target, const std::string& text) {
    g_seen.push_back(std::to_string(level) + (target.empty() ? "" : " " + std::string(target)) + " " + text);
  };
  c.dlssfg_asked_count = []() -> u32 {
    g_seen.push_back("asked");
    return g_cfg.wanted;
  };
  c.dlssfg_for_streamline = [](bool enabled) -> std::optional<sl::StreamlineInputs> {
    g_seen.push_back(std::format("for_streamline enabled={}", enabled ? 1 : 0));
    if (!enabled || !g_cfg.give_inputs) return std::nullopt;
    sl::StreamlineInputs in;
    in.depth = reinterpret_cast<void*>(0xD001);
    in.vectors = reinterpret_cast<void*>(0xD002);
    in.render = g_cfg.render;
    in.vectors_size = g_cfg.vectors_size;
    in.constants.camera_near = 0.5f;
    in.constants.camera_far = 100.0f;
    in.constants.camera_fov = 1.0f;
    in.constants.depth_inverted = abi::kTrue;
    in.constants.jitter_offset = {0.25f, -0.5f};
    in.constants.mvec_scale = {2.0f, 3.0f};
    in.keep = std::shared_ptr<void>(new int(static_cast<int>(++g_cfg.keeps_made)));
    g_keeps.push_back(in.keep);
    return in;
  };
  c.mfg_try_unlock_loaded_providers = [] {
    ++g_cfg.unlocks;
    g_seen.push_back("unlock");
  };
  c.mfg_effective_max_generated = [](u32 raw) {
    g_seen.push_back(std::format("effective raw={}", raw));
    return g_cfg.effective;
  };
  c.mfg_gate_patched = [] { return g_cfg.gate; };
  c.mfg_status_note = []() -> std::optional<std::string> { return g_cfg.note; };
  return c;
}

bool contains(const std::string& text) {
  for (const std::string& s : g_seen) {
    if (s.find(text) != std::string::npos) return true;
  }
  return false;
}
usize count_of(const std::string& text) {
  usize n = 0;
  for (const std::string& s : g_seen) {
    if (s.find(text) != std::string::npos) ++n;
  }
  return n;
}

struct Session {
  sl::SlfgCalls before;
  Session() : before(sl::slfg_calls()) {
    sl::detail::reset_for_tests();
    g_seen.clear();
    g_keeps.clear();
    g_error_cb = nullptr;
    g_cfg = Cfg{};
    sl::set_slfg_calls(stand_ins());
  }
  ~Session() {
    sl::detail::reset_for_tests();
    sl::set_slfg_calls(before);
    g_seen.clear();
  }
};

bool make_live() {
  CK(sl::backend_streamline());
  sl::init();
  void* device = made();
  CK(sl::device_made(static_cast<ID3D12Device*>(device)) != nullptr);
  void* factory = made();
  CK(sl::swap_chain_factory(factory).has_value());
  sl::swap_chain_made(true, nullptr);
  CK(sl::live());
  g_seen.clear();
  return sl::live();
}

}  // namespace

TEST(slfg_status_and_shown_before_streamline_is_in) {
  {
    Session s;
    sl::set_slfg_calls(sl::SlfgCalls{});
    CK(!sl::backend_streamline());
    CK(!sl::status().has_value());
    CK(sl::shown_per_frame() == 1);
    CK(sl::status() == std::nullopt);
  }
  {
    Session s;
    g_cfg.files_ok = false;
    CK(sl::backend_streamline());
    sl::init();
    const auto said = sl::status();
    CK(said && said->find("Streamline: no sl.interposer.dll in") != std::string::npos);
    CK(said && said->ends_with("."));
    CK(sl::shown_per_frame() == 1);
  }
  {
    Session s;
    CK(sl::backend_streamline());
    sl::init();
    CK(!sl::live());
    CK(sl::status() == std::optional<std::string>("Streamline: not in (see the log)."));
  }
}

TEST(slfg_before_present_tags_and_switches_on) {
  Session s;
  g_cfg.note = std::string("MFG Unlocker: external DLL active.");
  REQUIRE(make_live());
  sl::before_present(7, {1920, 1080});
  CK(contains("for_streamline enabled=1"));
  CK(contains("constants reset=1 depthinv=1 near=0.5 token=14 vp=0"));
  CK(contains("tags token=14 vp=0 n=2 [k=0 l=1 res=d001 st=64 ext=1280x720] [k=1 l=1 res=d002 st=64 ext=640x360]"));
  CK(contains("the first frame with depth and motion vectors tagged render=[1280, 720] motion_vectors=[640, 360] "
              "back_buffer=[1920, 1080] near=0.5 far=100 fov=1 depth_inverted=1 jitter=[0.25, -0.5] mvec_scale=[2, 3]"));
  CK(count_of("probe") == 1);
  CK(contains("set mode=1 gen=2 flags=8 buffers=3 color=1920x1080 cb=1 vp=0"));
  CK(contains("switched on=true times=3"));
  CK(g_cfg.unlocks == 5);
  CK(sl::status() == std::optional<std::string>(
                         "DLSS-G through Streamline: 3x (shown 1x). MFG Unlocker: external DLL active."));
  // The same sizes again: no reset, no probe, no switch.
  sl::before_present(8, {1920, 1080});
  CK(count_of("constants reset=0") == 1);
  CK(count_of("probe") == 1);
  CK(count_of("set mode=") == 1);
  CK(g_cfg.unlocks == 5);
  // Other sizes: reset again, still no switch.
  g_cfg.render = {1024, 720};
  g_cfg.vectors_size = {512, 360};
  sl::before_present(9, {1920, 1080});
  CK(count_of("constants reset=1") == 2);
  CK(count_of("set mode=") == 1);
  // after_present: shown count and the status change said once.
  sl::after_present();
  CK(sl::shown_per_frame() == 3);
  CK(!contains("status changed"));
  g_cfg.status_code = 4;
  sl::after_present();
  CK(contains("status changed (0 ok, 1 output too small, 2 Reflex not seen, 4 HDR format, 8 constants invalid, "
              "16 back buffer index not asked) status=0x4"));
  sl::after_present();
  CK(count_of("status changed") == 1);
  // The report's line takes the counters: 3 presents, 3 tagged, 9 shown.
  sl::line(10.0);
  CK(contains("Streamline frame generation: 3 presents (0.30 per title frame), 3 tagged, 0 without inputs, 9 frames "
              "shown by DLSS-G, status 0x4"));
  const usize seen_at_line = g_seen.size();
  sl::line(10.0);
  CK(g_seen.size() == seen_at_line);
  // Resizing: generation off, the shown count back to 1, and the next tagged frame resets again.
  sl::resizing();
  CK(contains("set mode=0 gen=1 flags=0 buffers=0 color=0x0 cb=0"));
  CK(sl::shown_per_frame() == 1);
  CK(sl::status() == std::optional<std::string>(
                         "DLSS-G through Streamline: off (on at the next frame with the upscaler's inputs). "
                         "MFG Unlocker: external DLL active."));
  const usize probes = count_of("probe");
  sl::before_present(10, {1920, 1080});
  CK(count_of("constants reset=1") == 3);
  CK(count_of("probe") == probes);
  CK(count_of("set mode=1") == 2);
}

TEST(slfg_before_present_without_inputs_or_frame_number_switches_off) {
  Session s;
  REQUIRE(make_live());
  sl::before_present(7, {1920, 1080});
  CK(contains("set mode=1"));
  // No inputs (a menu or a load): the previous tags are invalidated with null tags, generation off.
  g_cfg.give_inputs = false;
  sl::before_present(8, {1920, 1080});
  CK(contains("tags token=16 vp=0 n=2 [k=0 l=1 res=- st=999 ext=1920x1080] [k=1 l=1 res=- st=999 ext=1920x1080]"));
  CK(contains("set mode=0 gen=1 flags=8 buffers=3 color=1920x1080 cb=1"));
  CK(sl::shown_per_frame() == 1);
  // On again, then a present without a Reflex frame number: inputs taken disabled, said once, off.
  g_cfg.give_inputs = true;
  sl::before_present(9, {1920, 1080});
  CK(contains("set mode=1"));
  sl::before_present(0, {1920, 1080});
  CK(contains("for_streamline enabled=0"));
  CK(count_of("a present without a Reflex frame number") == 1);
  sl::before_present(0, {1920, 1080});
  CK(count_of("a present without a Reflex frame number") == 1);
  CK(count_of("constants") == 2);
  // On again, then no frame token (failing code, then a null token): said once, off, nothing tagged.
  sl::before_present(11, {1920, 1080});
  CK(contains("set mode=1"));
  g_cfg.token_mode = 1;
  const usize constants_seen = count_of("constants reset=");
  sl::before_present(12, {1920, 1080});
  CK(count_of("no frame token frame=12") == 1);
  CK(count_of("constants reset=") == constants_seen);
  g_cfg.token_mode = 2;
  sl::before_present(13, {1920, 1080});
  CK(count_of("no frame token") == 1);
}

TEST(slfg_before_present_tagging_failures_and_present_error) {
  Session s;
  REQUIRE(make_live());
  g_cfg.constants_code = 26;
  sl::before_present(7, {1920, 1080});
  CK(count_of("slSetConstants: missing constants (26)") == 1);
  CK(count_of("tags ") == 0);
  sl::before_present(8, {1920, 1080});
  CK(count_of("slSetConstants: missing constants (26)") == 1);
  g_cfg.constants_code = 0;
  g_cfg.tag_code = 32;
  sl::before_present(9, {1920, 1080});
  CK(count_of("slSetTagForFrame: feature not supported (32)") == 1);
  CK(!contains("first frame with depth"));
  // A successful switch's error callback: said once, with the code as hex; a null error reads 0.
  g_cfg.tag_code = 0;
  sl::before_present(10, {1920, 1080});
  CK(contains("set mode=1"));
  REQUIRE(g_error_cb != nullptr);
  const i32 hr = static_cast<i32>(0x887a0005u);
  g_error_cb(&hr);
  CK(count_of("a present failed hresult=0x887a0005") == 1);
  g_error_cb(&hr);
  g_error_cb(nullptr);
  CK(count_of("a present failed") == 1);
}

TEST(slfg_switch_steps_down_when_the_count_is_rejected) {
  Session s;
  g_cfg.wanted = 5;
  g_cfg.probe_max = 2;
  g_cfg.effective = 5;
  g_cfg.set_fail_by_gen = {{5, 32}};
  REQUIRE(make_live());
  sl::before_present(7, {1920, 1080});
  CK(contains("set mode=1 gen=5"));
  CK(contains("stepped down generated frames requested_times=6 fallback_times=3 code=0"));
  CK(contains("set mode=1 gen=2"));
  CK(sl::status() == std::optional<std::string>("DLSS-G through Streamline: 3x (shown 1x)."));
  // Stepped down: the unlocker's most is not refreshed on later presents, and nothing is switched again.
  const usize sets = count_of("set mode=");
  sl::before_present(8, {1920, 1080});
  CK(count_of("set mode=") == sets);
  CK(count_of("effective raw=2") == 1);
}

TEST(slfg_switch_probe_failure_means_one_native) {
  Session s;
  g_cfg.wanted = 3;
  g_cfg.probe_code = 7;
  g_cfg.effective = 4;
  REQUIRE(make_live());
  sl::before_present(7, {1920, 1080});
  CK(contains("most frames generated to each on this card most=4 native_most=1 code=7"));
  CK(contains("set mode=1 gen=3"));
  CK(sl::status() == std::optional<std::string>("DLSS-G through Streamline: 4x (shown 1x)."));
}

TEST(slfg_resizing_and_after_present_when_generation_is_off) {
  Session s;
  REQUIRE(make_live());
  CK(!contains("asked"));
  sl::resizing();
  CK(count_of("set mode=") == 0);
  sl::after_present();
  CK(count_of("getstate") == 0);
  sl::before_present(7, {1920, 1080});
  sl::after_present();
  CK(count_of("getstate") == 1);
  CK(sl::shown_per_frame() == 3);
  // Off the Streamline swap chain, the shown count reads 1 again.
  sl::swap_chain_made(false, nullptr);
  CK(!sl::live());
  CK(sl::shown_per_frame() == 1);
  g_seen.clear();
  sl::before_present(8, {1920, 1080});
  sl::after_present();
  sl::resizing();
  CK(!contains("asked"));
  CK(!contains("constants"));
  CK(!contains("set mode="));
}

TEST(slfg_kept_inputs_hold_the_last_four) {
  Session s;
  REQUIRE(make_live());
  for (u64 frame = 1; frame <= 5; ++frame) sl::before_present(frame, {1920, 1080});
  CK(g_keeps.size() == 5);
  CK(g_keeps[0].expired());
  for (usize i = 1; i < g_keeps.size(); ++i) CK(!g_keeps[i].expired());
  CK(count_of("constants reset=") == 5);
}
