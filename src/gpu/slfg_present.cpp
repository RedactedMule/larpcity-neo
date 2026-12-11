// slfg.rs part 2 (frame generation f6b): frame generation at the present (before_present and its switch,
// after_present, resizing), the frames shown per frame, the menu's status line and the report's line. See
// gpu/slfg.h. The frame's inputs come through SlfgCalls (dlssfg::for_streamline's provider is not ported yet).
// shader_replace.h first: windows.h (through host_device.h) defines `interface`, a name it uses.
#include "larp/gpu/shader_replace.h"
#include "larp/gpu/slfg.h"

#include <algorithm>
#include <atomic>
#include <deque>
#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/log.h"

namespace larp::gpu::slfg {

namespace {

constexpr std::string_view kModule = "larp_gpu::slfg";
constexpr auto kRelaxed = std::memory_order_relaxed;

const SlfgCalls& calls() { return slfg_calls(); }

void say(int level, std::string_view target, const std::string& text) {
  if (calls().log) {
    calls().log(level, target, text);
    return;
  }
  const Level l = level >= 3 ? Level::Error : level == 2 ? Level::Warn : level == 1 ? Level::Info : Level::Debug;
  log_text(l, target.empty() ? kModule : target, text);
}
void info(const std::string& text) { say(1, "", text); }
void warn(const std::string& text) { say(2, "", text); }

// dlssfg::asked_count and for_streamline, mfg's unlocker calls (SlfgCalls; unset fallbacks as slfg.h says).
u32 asked_count() { return calls().dlssfg_asked_count ? calls().dlssfg_asked_count() : 0; }
std::optional<StreamlineInputs> for_streamline(bool enabled) {
  return calls().dlssfg_for_streamline ? calls().dlssfg_for_streamline(enabled) : std::nullopt;
}
void try_unlock() {
  if (calls().mfg_try_unlock_loaded_providers) calls().mfg_try_unlock_loaded_providers();
}
u32 effective_max_generated(u32 raw) {
  return calls().mfg_effective_max_generated ? calls().mfg_effective_max_generated(raw) : raw;
}
bool gate_patched() { return calls().mfg_gate_patched && calls().mfg_gate_patched(); }
std::optional<std::string> mfg_status_note() {
  return calls().mfg_status_note ? calls().mfg_status_note() : std::nullopt;
}

u32 clamp_1_5(u32 v) noexcept { return std::clamp(v, 1u, 5u); }

// The Rust's process statics of the present side, forgettable by detail::reset_present_for_tests.
struct State {
  bool on = false;
  u32 generated = 0;
  u32 native_most = 0;
  u32 most = 0;
  bool stepped_down = false;
  std::deque<std::shared_ptr<void>> kept;
  std::optional<std::array<std::array<u32, 2>, 3>> previous_sizes;
};

std::mutex g_state_lock;
std::optional<State> g_state;
std::atomic<u32> g_fg_per{1};
std::atomic<u32> g_fg_status{0};
std::atomic<u64> g_tagged{0};
std::atomic<u64> g_untagged{0};
std::atomic<u64> g_shown{0};
std::atomic<u64> g_presents{0};

// The Rust's once! sites: true the first time each is reached.
std::atomic<bool> g_once_no_reflex{false};
std::atomic<bool> g_once_no_token{false};
std::atomic<bool> g_once_set_constants{false};
std::atomic<bool> g_once_set_tag{false};
std::atomic<bool> g_once_first_tagged{false};
std::atomic<bool> g_once_present_error{false};

bool once(std::atomic<bool>& flag) noexcept { return !flag.exchange(true, kRelaxed); }

std::optional<abi::FrameToken*> frame_token(abi::SlGetNewFrameToken get_token, u32 index) {
  if (get_token == nullptr) return std::nullopt;
  abi::FrameToken* token = nullptr;
  const i32 code = get_token(&token, &index);
  if (code == 0 && token != nullptr) return token;
  return std::nullopt;
}

void present_error(const i32* error) {
  const i32 code = error != nullptr ? *error : 0;
  if (once(g_once_present_error)) {
    warn(std::format("Streamline: DLSS Frame Generation: a present failed hresult={:#x}", static_cast<u32>(code)));
  }
}

void switch_generation(const detail::PresentApi& api, State& state, bool on, u32 wanted, std::array<u32, 2> size) {
  if (api.dlssg_set_options == nullptr) return;
  const abi::ViewportHandle viewport = abi::ViewportHandle::make(kViewportFg);
  on = on && wanted != 0;
  if (on && state.native_most == 0) {
    try_unlock();
    abi::DlssgOptions options = abi::DlssgOptions::make(abi::kDlssgOn);
    options.num_back_buffers = buffers();
    options.color_width = size[0];
    options.color_height = size[1];
    abi::DlssgState s{};
    const i32 code = api.dlssg_get_state ? api.dlssg_get_state(&viewport, &s, &options) : -1;
    try_unlock();
    const u32 native_most = code == 0 ? clamp_1_5(s.num_frames_to_generate_max) : 1;
    state.native_most = native_most;
    state.most = clamp_1_5(effective_max_generated(native_most));
    info(std::format("Streamline: DLSS Frame Generation: most frames generated to each on this card most={} "
                     "native_most={} code={}",
                     state.most, native_most, code));
  } else if (on && state.native_most != 0 && !state.stepped_down) {
    const u32 refreshed = clamp_1_5(effective_max_generated(state.native_most));
    if (refreshed != state.most) state.most = refreshed;
  }
  const u32 generated = on ? std::min(wanted, std::max(state.most, 1u)) : 0;
  if (on == state.on && generated == state.generated) return;
  if (on) try_unlock();
  const auto try_set = [&](bool enable, u32 gen_count) -> i32 {
    abi::DlssgOptions options = abi::DlssgOptions::make(enable ? abi::kDlssgOn : abi::kDlssgOff);
    options.num_frames_to_generate = std::max(gen_count, 1u);
    options.flags = abi::kDlssgRetainResourcesWhenOff;
    options.num_back_buffers = buffers();
    options.color_width = size[0];
    options.color_height = size[1];
    options.on_error_callback = &present_error;
    return api.dlssg_set_options(&viewport, &options);
  };
  const bool was_on = state.on;
  const i32 code = try_set(on, generated);
  info(std::format("Streamline: DLSS Frame Generation switched on={} times={} code={} result={}", on,
                   on ? generated + 1 : 1, code, abi::result_name(code)));
  if (code == abi::kResultOk || code == abi::kResultWarnOutOfVram) {
    if (on && !was_on) try_unlock();
    state.on = on;
    state.generated = generated;
    if (on && !gate_patched()) {
      try_unlock();
      const u32 unlocked = clamp_1_5(effective_max_generated(std::max(state.native_most, 1u)));
      if (unlocked > state.most) {
        state.most = unlocked;
        info(std::format("Streamline: DLSS Frame Generation: Ada MFG gate unlocked after provider load most={}",
                         state.most));
      }
    }
    if (!on) g_fg_per.store(1, kRelaxed);
    return;
  }
  if (on && generated > 1) {
    std::vector<u32> fallbacks;
    const u32 native = clamp_1_5(state.native_most);
    if (generated > native) fallbacks.push_back(native);
    const u32 last = fallbacks.empty() ? generated : fallbacks.back();
    if (last > 1) fallbacks.push_back(1);
    for (const u32 fallback : fallbacks) {
      const i32 fallback_code = try_set(true, fallback);
      warn(std::format("Streamline: slDLSSGSetOptions stepped down generated frames requested_times={} "
                       "fallback_times={} code={} result={}",
                       generated + 1, fallback + 1, fallback_code, abi::result_name(fallback_code)));
      if (fallback_code == abi::kResultOk || fallback_code == abi::kResultWarnOutOfVram) {
        state.on = true;
        state.generated = fallback;
        state.most = std::min(state.most, fallback);
        state.stepped_down = true;
        return;
      }
    }
  }
}

}  // namespace

void before_present(u64 frame, std::array<u32, 2> size) {
  if (!live()) return;
  const std::optional<detail::PresentApi> api = detail::present_api();
  if (!api) return;
  g_presents.fetch_add(1, kRelaxed);
  const u32 wanted = asked_count();
  std::lock_guard held(g_state_lock);
  if (!g_state) g_state = State{};
  State& state = *g_state;
  std::optional<StreamlineInputs> inputs = for_streamline(wanted != 0 && frame != 0);
  const std::optional<std::array<std::array<u32, 2>, 3>> previous_sizes = state.previous_sizes;
  state.previous_sizes.reset();
  if (frame == 0) {
    // Reflex is not active: no frame number, no markers, no generation.
    if (wanted != 0 && once(g_once_no_reflex)) {
      warn("Streamline: a present without a Reflex frame number (Reflex refused?): frame generation needs Reflex");
    }
    switch_generation(*api, state, false, wanted, size);
    return;
  }
  const std::optional<abi::FrameToken*> token = frame_token(api->get_new_frame_token, detail::index(frame));
  if (!token) {
    if (once(g_once_no_token)) warn(std::format("Streamline: no frame token frame={}", frame));
    switch_generation(*api, state, false, wanted, size);
    return;
  }
  const abi::ViewportHandle viewport = abi::ViewportHandle::make(kViewportFg);
  std::optional<std::array<std::array<u32, 2>, 3>> sizes;
  if (inputs) sizes = std::array<std::array<u32, 2>, 3>{{inputs->render, inputs->vectors_size, size}};
  bool tagged = false;
  if (inputs) {
    abi::Constants constants = inputs->constants;
    if (previous_sizes != sizes) constants.reset = abi::kTrue;
    const i32 code = api->set_constants ? api->set_constants(&constants, *token, &viewport) : -1;
    if (code != 0) {
      if (once(g_once_set_constants)) {
        warn(std::format("Streamline: slSetConstants: {} ({})", abi::result_name(code), code));
      }
    } else {
      abi::Resource depth = abi::Resource::texture(inputs->depth, kInputState);
      abi::Resource vectors = abi::Resource::texture(inputs->vectors, kInputState);
      const abi::ResourceTag tags[2] = {
          abi::ResourceTag::make(&depth, abi::kBufferDepth, abi::kValidUntilPresent,
                                 abi::Extent::sized(inputs->render)),
          abi::ResourceTag::make(&vectors, abi::kBufferMotionVectors, abi::kValidUntilPresent,
                                 abi::Extent::sized(inputs->vectors_size)),
      };
      const i32 tag_code = api->set_tag_for_frame ? api->set_tag_for_frame(*token, &viewport, tags, 2, nullptr) : -1;
      if (tag_code != 0) {
        if (once(g_once_set_tag)) {
          warn(std::format("Streamline: slSetTagForFrame: {} ({})", abi::result_name(tag_code), tag_code));
        }
      } else {
        if (once(g_once_first_tagged)) {
          info(std::format("Streamline: the first frame with depth and motion vectors tagged render=[{}, {}] "
                           "motion_vectors=[{}, {}] back_buffer=[{}, {}] near={} far={} fov={} depth_inverted={} "
                           "jitter=[{}, {}] mvec_scale=[{}, {}]",
                           inputs->render[0], inputs->render[1], inputs->vectors_size[0], inputs->vectors_size[1],
                           size[0], size[1], constants.camera_near, constants.camera_far, constants.camera_fov,
                           static_cast<unsigned>(constants.depth_inverted), constants.jitter_offset[0],
                           constants.jitter_offset[1], constants.mvec_scale[0], constants.mvec_scale[1]));
        }
        tagged = true;
      }
    }
  }
  if (!tagged && state.on) {
    // A menu, load or rejected input invalidates the previous tags.
    const abi::ResourceTag tags[2] = {
        abi::ResourceTag::make(nullptr, abi::kBufferDepth, abi::kValidUntilPresent, abi::Extent::sized(size)),
        abi::ResourceTag::make(nullptr, abi::kBufferMotionVectors, abi::kValidUntilPresent,
                               abi::Extent::sized(size)),
    };
    if (api->set_tag_for_frame) api->set_tag_for_frame(*token, &viewport, tags, 2, nullptr);
  }
  if (tagged) {
    g_tagged.fetch_add(1, kRelaxed);
  } else {
    g_untagged.fetch_add(1, kRelaxed);
  }
  if (inputs) {
    state.kept.push_back(std::move(inputs->keep));
    if (state.kept.size() > 4) state.kept.pop_front();
  }
  switch_generation(*api, state, tagged, wanted, size);
  if (tagged && state.on) state.previous_sizes = sizes;
}

void after_present() {
  if (!live()) return;
  const std::optional<detail::PresentApi> api = detail::present_api();
  if (!api || api->dlssg_get_state == nullptr) return;
  bool on = false;
  {
    std::lock_guard held(g_state_lock);
    on = g_state && g_state->on;
  }
  if (!on) return;
  abi::DlssgState state{};
  const abi::ViewportHandle viewport = abi::ViewportHandle::make(kViewportFg);
  const i32 code = api->dlssg_get_state(&viewport, &state, nullptr);
  if (code != 0) return;
  g_fg_per.store(std::max(state.num_frames_actually_presented, 1u), kRelaxed);
  g_shown.fetch_add(state.num_frames_actually_presented, kRelaxed);
  const u32 before = g_fg_status.exchange(state.status, kRelaxed);
  if (state.status != before) {
    warn(std::format("Streamline: DLSS Frame Generation status changed (0 ok, 1 output too small, 2 Reflex not "
                     "seen, 4 HDR format, 8 constants invalid, 16 back buffer index not asked) status={:#x}",
                     state.status));
  }
}

void resizing() {
  if (!live()) return;
  const std::optional<detail::PresentApi> api = detail::present_api();
  if (!api || api->dlssg_set_options == nullptr) return;
  std::lock_guard held(g_state_lock);
  if (g_state && g_state->on) {
    abi::DlssgOptions options = abi::DlssgOptions::make(abi::kDlssgOff);
    const abi::ViewportHandle viewport = abi::ViewportHandle::make(kViewportFg);
    api->dlssg_set_options(&viewport, &options);
    g_state->on = false;
    g_state->generated = 0;
    g_state->previous_sizes.reset();
    g_fg_per.store(1, kRelaxed);
  }
}

u32 shown_per_frame() noexcept { return live() ? g_fg_per.load(kRelaxed) : 1; }

std::optional<std::string> status() {
  if (!backend_streamline()) return std::nullopt;
  if (const std::optional<std::string> why = detail::why_not_text()) {
    return std::format("Streamline: {}.", *why);
  }
  if (!live()) return std::string("Streamline: not in (see the log).");
  std::string said;
  {
    std::lock_guard held(g_state_lock);
    if (g_state && g_state->on) {
      said = std::format("DLSS-G through Streamline: {}x (shown {}x).", g_state->generated + 1,
                         g_fg_per.load(kRelaxed));
    } else {
      said = "DLSS-G through Streamline: off (on at the next frame with the upscaler's inputs).";
    }
  }
  if (const std::optional<std::string> note = mfg_status_note()) {
    said += ' ';
    said += *note;
  }
  return said;
}

void line(f64 frames) {
  if (!live()) return;
  const u64 presents = g_presents.exchange(0, kRelaxed);
  if (presents == 0) return;
  const u64 tagged = g_tagged.exchange(0, kRelaxed);
  const u64 untagged = g_untagged.exchange(0, kRelaxed);
  const u64 shown = g_shown.exchange(0, kRelaxed);
  const f64 per = static_cast<f64>(presents) / (frames >= 1.0 ? frames : 1.0);
  say(0, "",
      std::format("  Streamline frame generation: {} presents ({:.2f} per title frame), {} tagged, {} without "
                  "inputs, {} frames shown by DLSS-G, status {:#x}",
                  presents, per, tagged, untagged, shown, g_fg_status.load(kRelaxed)));
}

namespace detail {

void reset_present_for_tests() {
  {
    std::lock_guard held(g_state_lock);
    g_state.reset();
  }
  g_fg_per.store(1, kRelaxed);
  g_fg_status.store(0, kRelaxed);
  g_tagged.store(0, kRelaxed);
  g_untagged.store(0, kRelaxed);
  g_shown.store(0, kRelaxed);
  g_presents.store(0, kRelaxed);
  g_once_no_reflex.store(false, kRelaxed);
  g_once_no_token.store(false, kRelaxed);
  g_once_set_constants.store(false, kRelaxed);
  g_once_set_tag.store(false, kRelaxed);
  g_once_first_tagged.store(false, kRelaxed);
  g_once_present_error.store(false, kRelaxed);
}

}  // namespace detail

}  // namespace larp::gpu::slfg
