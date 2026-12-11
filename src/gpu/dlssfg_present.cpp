// dlssfg.rs (larp-gpu 06c7b857), part 3d2: the title's present (2016-2355), the report (2457-2506) and the
// install wiring. See dlssfg.h.
#include <d3d12.h>

#include <array>
#include <atomic>
#include <chrono>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/fsr.h"
#include "larp/gpu/fsrfg.h"
#include "larp/gpu/host_present.h"
#include "larp/gpu/host_show.h"
#include "larp/gpu/hudless.h"
#include "larp/gpu/mvfg.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/slfg.h"

namespace larp::gpu::dlssfg {

namespace {

constexpr std::string_view kModule = "larp_gpu::dlssfg";
constexpr auto kRelaxed = std::memory_order_relaxed;
// D3D12_RESOURCE_STATE_COPY_DEST, UNORDERED_ACCESS.
constexpr i32 kCopyDest = 0x400;
constexpr i32 kUnorderedAccess = 0x8;
// D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE (kInputRest).
constexpr i32 kNonPixelShader = kInputRest;

const DlssfgCalls& calls() { return dlssfg_calls(); }

void say(int level, const std::string& text) {
  if (calls().log) {
    calls().log(level, text);
    return;
  }
  const Level l = level >= 3 ? Level::Error : level == 2 ? Level::Warn : level == 1 ? Level::Info : Level::Debug;
  log_text(l, kModule, text);
}

Instant now_instant() { return calls().now ? calls().now() : std::chrono::steady_clock::now(); }

void release_res(ID3D12Resource* r) {
  if (r != nullptr && calls().release) calls().release(r);
}

void barrier(ID3D12GraphicsCommandList* list, ID3D12Resource* r, i32 before, i32 after) {
  if (calls().barrier) calls().barrier(list, r, before, after);
}

void copy_whole(ID3D12GraphicsCommandList* list, ID3D12Resource* to, ID3D12Resource* from) {
  if (calls().copy_whole) calls().copy_whole(list, to, from);
}

// hudless::presented; the reference it gives is the caller's to let go.
ID3D12Resource* hudless_presented(ID3D12Resource* shown) {
  return calls().hudless_presented ? calls().hudless_presented(shown) : hudless::presented(shown);
}

std::pair<std::vector<barriers::Texture>, std::vector<barriers::Texture>> bracket_of(
    const resource::HostTexture& texture, u32 access) {
  return calls().bracket ? calls().bracket(texture, access) : barriers::bracket(texture, access);
}

void record_bracket(ID3D12GraphicsCommandList* list, std::span<const barriers::Texture> textures) {
  if (calls().record_textures) calls().record_textures(list, textures);
}

void zones_mark(cardzones::OwnerLanded& zones, ID3D12GraphicsCommandList* list, const char* name) {
  if (calls().zones_mark) {
    calls().zones_mark(zones, list, name);
  } else {
    zones.mark(list, name);
  }
}

void frames_generated() {
  if (calls().frames_generated) {
    calls().frames_generated();
  } else {
    host::frames_generated();
  }
}

bool mvfg_interface_ready() {
  return calls().mvfg_interface_ready ? calls().mvfg_interface_ready() : mvfg::interface_ready();
}

std::expected<void, std::string> mvfg_interface_back(ID3D12GraphicsCommandList* list, ID3D12Resource* picture,
                                                    ID3D12Resource* hudless,
                                                    std::span<ID3D12Resource* const> outputs,
                                                    std::array<u32, 2> size, i32 format) {
  if (calls().mvfg_interface_back) return calls().mvfg_interface_back(list, picture, hudless, outputs, size, format);
  return mvfg::interface_back(list, picture, hudless, outputs, size, format);
}

// ID3D12Resource::GetDesc and its key.
TextureKey describe_key(ID3D12Resource* texture) {
  D3D12_RESOURCE_DESC desc{};
  if (calls().desc) calls().desc(texture, &desc);
  return TextureKey{desc.Width, desc.Height, static_cast<i32>(desc.Format)};
}

// The colour without the interface, held until the list that reads it has run (let go at once where it is not
// taken).
struct HudlessRef {
  ID3D12Resource* p = nullptr;
  ~HudlessRef() { release_res(std::exchange(p, nullptr)); }
  void drop_now() { release_res(std::exchange(p, nullptr)); }
  ID3D12Resource* take() noexcept { return std::exchange(p, nullptr); }
};

// What the list that kept a frame names, until it has run.
struct Held {
  std::shared_ptr<Pictures> pictures;
  std::shared_ptr<InputCopies> copies;
  std::shared_ptr<Feature> feature;
  std::shared_ptr<void> hudless;
};

std::mutex g_report_lock;
std::optional<Instant> g_report_last;

}  // namespace

namespace detail {
void reset_present_for_tests() {
  std::lock_guard held(g_report_lock);
  g_report_last.reset();
}
}  // namespace detail

bool present(void* swap_chain, const resource::HostTexture& shown, std::span<const PresentedOver> over,
             std::array<u32, 2> size, std::array<u32, 2> window, i32 format, bool plain) {
  // Consumed whether or not this frame is generated.
  HudlessRef hudless_ref{hudless_presented(shown.texture)};
  detail::State& st = detail::state();
  const auto [generator, wanted_count] = wanted();
  if (wanted_count == 0 && generated_each() == 0) return false;  // off, and nothing of ours is left

  detail::PresentingState& ps = detail::presenting_state();
  std::lock_guard held(ps.lock);
  std::optional<Presenting>& presenting = ps.presenting;
  const u32 each = switch_to(presenting, swap_chain, window, format, generator, wanted_count);
  if (each == 0) return false;
  if (!presenting) return false;
  Presenting& p = *presenting;
  if (p.swap_chain != swap_chain) {
    if (swap_chain != nullptr && calls().add_ref_object) calls().add_ref_object(swap_chain);
    if (p.swap_chain != nullptr && calls().release_object) calls().release_object(p.swap_chain);
    p.swap_chain = swap_chain;
  }
  p.land();
  p.catch_up();
  p.window_size = window;
  p.window_format = format;
  st.title_frames.fetch_add(1, kRelaxed);
  const Instant now = now_instant();
  if (std::optional<Instant> last = std::exchange(p.last, now)) {
    p.step = std::chrono::duration_cast<Nanos>(now - *last);
    p.interval = (p.interval + clamp_step(p.step)) / 2;
  }
  std::optional<Inputs> taken_inputs;
  {
    detail::InputState& in = detail::inputs_state();
    std::lock_guard held_submitted(in.submitted_lock);
    taken_inputs = std::exchange(in.submitted, std::nullopt);
  }
  const auto aside = [&p](std::atomic<u64>& counter) {
    counter.fetch_add(1, kRelaxed);
    p.anew = true;
    p.earlier.reset();
    return false;
  };
  if (plain) return aside(st.stepped_aside);
  if (!taken_inputs) return aside(st.no_inputs);
  Inputs inputs = std::move(*taken_inputs);
  std::optional<View> view = inputs.camera ? View::of(*inputs.camera, inputs.view_inputs()) : std::nullopt;
  if (!view) {
    if (!st.no_camera_said.exchange(true, kRelaxed)) {
      say(2, std::format("frame generation: the title's viewport record is not the camera of its upscaler dispatch "
                         "(no record, axes not of length one and at right angles, or other planes or field of "
                         "view); such frames are presented as they are (said once; counted) camera={} planes={} {} "
                         "fov={}",
                         inputs.camera ? "present" : "none", inputs.planes[0], inputs.planes[1], inputs.fov));
    }
    return aside(st.no_camera);
  }
  if (!st.first_frame_said.exchange(true, kRelaxed)) {
    say(0, std::format("frame generation: the first frame with inputs render={}x{} motion_vectors={}x{} scale {} {} "
                       "jitter {} {} depth_inverted={} picture={}x{} format {} window={}x{} planes_over={}",
                       inputs.render[0], inputs.render[1], inputs.vectors_size[0], inputs.vectors_size[1],
                       inputs.vectors_scale[0], inputs.vectors_scale[1], inputs.jitter[0], inputs.jitter[1],
                       inputs.depth_inverted ? 1 : 0, size[0], size[1], format, window[0], window[1], over.size()));
  }
  std::atomic<u64>& failed = st.failed[index(generator)];
  const Made wanted_made{generator,
                         PictureKey{size[0], size[1], format},
                         inputs.render,
                         generator == Generator::Fsr || generator == Generator::Ditto
                             ? fsrfg::flags(inputs.depth_inverted, inputs.vectors_jittered, inputs.vectors_at_output,
                                            format)
                             : 0u};
  if (p.refused && *p.refused == wanted_made) return aside(failed);

  std::vector<PlaneOver> planes_over;
  planes_over.reserve(over.size());
  for (const PresentedOver& o : over) planes_over.emplace_back(o.first->texture, o.second);
  std::shared_ptr<Pictures> pictures = p.pictures_for(size, format, each, planes_over);
  if (!pictures) {
    give_up(generator, "no textures for the generated frames", [] { return std::optional<std::string>(); });
    return aside(failed);
  }
  const bool reset = p.anew || inputs.reset || !p.earlier.has_value();
  const View earlier_view = p.earlier.value_or(*view);
  std::shared_ptr<Feature> feature;
  if (p.feature && p.feature->made_for == wanted_made) feature = p.feature;
  std::shared_ptr<Feature> made_feature;
  bool made_attempted = false;
  std::optional<std::string> failure;
  const f32 frame_ms = static_cast<f32>(std::chrono::duration<f32>(p.step).count() * 1000.0);
  // The colour without the interface is only wanted where the interface is no plane of the present.
  ID3D12Resource* hudless_opt = nullptr;
  if (over.empty()) {
    hudless_opt = hudless_ref.p;
  } else {
    hudless_ref.drop_now();
  }
  void* swap_chain_raw = p.swap_chain;
  const bool ran = p.run(kCardKept.data(), [&](ID3D12GraphicsCommandList* list, cardzones::OwnerLanded& zones) {
    if (!feature) {
      made_attempted = true;
      if (std::optional<Feature> made = make_feature(list, wanted_made)) {
        feature = std::make_shared<Feature>(std::move(*made));
        made_feature = feature;
      }
    }
    auto [read, unread] = bracket_of(shown, barriers::kAccessCopySource);
    for (const PresentedOver& plane : over) {
      auto [there, from] = bracket_of(*plane.first, barriers::kAccessCopySource);
      read.insert(read.end(), there.begin(), there.end());
      unread.insert(unread.end(), from.begin(), from.end());
    }
    record_bracket(list, read);
    barrier(list, pictures->kept, kPictureRest, kCopyDest);
    copy_whole(list, pictures->kept, shown.texture);
    for (usize i = 0; i < pictures->over.size() && i < over.size(); ++i) {
      ID3D12Resource* ours = pictures->over[i].first;
      barrier(list, ours, kOverRest, kCopyDest);
      copy_whole(list, ours, over[i].first->texture);
      barrier(list, ours, kCopyDest, kOverRest);
    }
    record_bracket(list, unread);
    barrier(list, pictures->kept, kCopyDest, kNonPixelShader);
    if (feature) {
      for (ID3D12Resource* g : pictures->generated) barrier(list, g, kPictureRest, kUnorderedAccess);
      if (hudless_opt != nullptr) barrier(list, hudless_opt, kCopyDest, kNonPixelShader);
      zones_mark(zones, list, card_name(feature->made_for.generator).data());
      if (feature->of.index() == 0) {
        const NgxFeature& ngx_feature = std::get<0>(feature->of);
        const Evaluation evaluation{&ngx_feature,
                                    pictures.get(),
                                    &inputs,
                                    &*view,
                                    single(view->clip_to_clip_of(earlier_view)),
                                    single(earlier_view.clip_to_clip_of(*view)),
                                    reset,
                                    each,
                                    hudless_opt};
        for (u32 index1 = 1; index1 <= each; ++index1) {
          const u32 result = evaluate(list, evaluation, index1);
          if (!dlss::succeeded(result)) {
            failure = evaluation_failure(result);
            break;
          }
        }
      } else if (feature->of.index() == 1) {
        const FsrfgContext& context = std::get<1>(feature->of);
        const bool bare_wanted = hudless_opt != nullptr && context.library == ffx::Library::Ditto &&
                                 mvfg_interface_ready() &&
                                 describe_key(hudless_opt) == describe_key(pictures->kept);
        ID3D12Resource* bare = bare_wanted ? hudless_opt : nullptr;
        const auto [right, up, forward, position] = view->axes();
        const fsrfg::Frame frame{swap_chain_raw,
                                 inputs.copies->depth,
                                 inputs.copies->vectors,
                                 bare != nullptr ? bare : pictures->kept,
                                 pictures->generated[0],
                                 size,
                                 format,
                                 inputs.render,
                                 inputs.jitter,
                                 inputs.vectors_scale,
                                 inputs.planes,
                                 inputs.fov,
                                 frame_ms,
                                 reset,
                                 position,
                                 up,
                                 right,
                                 forward,
                                 hudless_opt};
        if (context.generate == nullptr) {
          failure = std::string(kNotInThisBuild);
        } else if (std::expected<void, std::string> r = context.generate(context.context.get(), list, frame); !r) {
          failure = r.error();
        }
        if (!failure && bare != nullptr) {
          std::span<ID3D12Resource* const> generated{pictures->generated.data(), usize{1}};
          if (std::expected<void, std::string> r =
                  mvfg_interface_back(list, pictures->kept, bare, generated, size, format);
              !r && !st.ditto_interface_said.exchange(true, kRelaxed)) {
            say(2, std::format("DittoSR frame generation: the interface not put back ({})", r.error()));
          }
        }
      } else {
        const MvfgContext& context = std::get<2>(feature->of);
        const mvfg::Frame frame{inputs.copies->depth,
                                inputs.copies->vectors,
                                pictures->kept,
                                std::span<ID3D12Resource* const>(pictures->generated),
                                size,
                                format,
                                inputs.vectors_size,
                                inputs.vectors_scale,
                                inputs.planes,
                                inputs.depth_inverted,
                                reset};
        if (context.generate == nullptr) {
          failure = std::string(kNotInThisBuild);
        } else if (std::expected<void, std::string> r = context.generate(context.context.get(), list, frame); !r) {
          failure = r.error();
        }
      }
      for (ID3D12Resource* g : pictures->generated) barrier(list, g, kUnorderedAccess, kPictureRest);
      if (hudless_opt != nullptr) barrier(list, hudless_opt, kNonPixelShader, kCopyDest);
    }
    barrier(list, pictures->kept, kNonPixelShader, kPictureRest);
  });
  // What the list names, until it has run.
  {
    auto held_frame = std::make_shared<Held>();
    held_frame->pictures = pictures;
    held_frame->copies = inputs.copies;
    held_frame->feature = feature;
    if (ID3D12Resource* taken = hudless_ref.take(); taken != nullptr) {
      held_frame->hudless = std::shared_ptr<void>(taken, [](void* ptr) {
        release_res(static_cast<ID3D12Resource*>(ptr));
      });
    }
    p.retire(std::shared_ptr<void>(std::move(held_frame)));
  }
  if (made_attempted) {
    if (made_feature) {
      if (std::shared_ptr<Feature> old = std::exchange(p.feature, made_feature)) {
        p.retire(std::shared_ptr<void>(std::move(old)));
      }
    } else {
      p.refused = wanted_made;
    }
  }
  if (!ran) {
    give_up(generator, "a list of ours did not run", [] { return std::optional<std::string>(); });
    return aside(failed);
  }
  if (!feature || failure) {
    failed.fetch_add(1, kRelaxed);
    if (failure) {
      if (!st.failure_said[index(generator)].exchange(true, kRelaxed)) {
        say(3, std::format("{} frame generation: {}; the frame is presented as it is (said once; counted)",
                           name(generator), *failure));
      }
      p.failures += 1;
      if (gives_up(p.failures)) {
        const std::string why = failures_in_a_row(*failure);
        give_up(generator, why, [generator] {
          const bool folder_named = calls().model_folder_named && calls().model_folder_named();
          return to_try(generator, folder_named, [] { return dlssg_version(); });
        });
      }
    }
    p.anew = true;
    p.earlier.reset();
    p.show(Shown{true, 0});
    return true;
  }
  p.failures = 0;
  p.anew = false;
  p.earlier = *view;
  if (reset) st.resets.fetch_add(1, kRelaxed);
  st.generated[index(generator)].fetch_add(each, kRelaxed);
  frames_generated();
  p.show(Shown{false, 0});
  p.anchor = pace_from_made() ? std::optional<std::pair<u64, Instant>>{std::pair{p.sent, now}} : std::nullopt;
  const Nanos step = p.interval / static_cast<i64>(each + 1);
  for (u32 k = 1; k < each; ++k) {
    p.waiting.emplace_back(now + step * static_cast<i64>(k), Shown{false, k});
  }
  p.waiting.emplace_back(now + step * static_cast<i64>(each), Shown{true, 0});
  ps.waiting.notify_one();
  return true;
}

void report(f64 frames) {
  double seconds = 0.0;
  {
    std::lock_guard held(g_report_lock);
    const Instant now = now_instant();
    if (g_report_last) seconds = std::chrono::duration<f64>(now - *g_report_last).count();
    g_report_last = now;
  }
  detail::State& st = detail::state();
  if (generated_each() == 0 && st.title_frames.load(kRelaxed) == 0) return;
  const auto take = [](std::atomic<u64>& v) { return static_cast<f64>(v.exchange(0, kRelaxed)); };
  const auto per_second = [&](f64 v) { return seconds > 0.0 ? v / seconds : 0.0; };
  const auto gen_name = [](Generator g) { return name(g); };
  for (const Generator g : {Generator::Mvfg, Generator::Ditto}) {
    const usize at = index(g);
    say(0, std::format("  frame generation by {}: per second {:.1f} frames generated; per frame of the title {:.2f} "
                       "failed; since the start {} contexts made",
                       name(g), per_second(take(st.generated[at])), take(st.failed[at]) / frames,
                       features_made(g)));
  }
  const f64 presented = take(detail::presenting_state().presented);
  const f64 title = take(st.title_frames);
  const std::optional<Generator> running_now = running();
  const u32 each_now = generated_each();
  const std::string state_word = running_now && each_now != 0
                                     ? std::format("{} {}x", gen_name(*running_now), each_now + 1)
                                     : std::string("off");
  say(0, std::format("  frame generation {}: per second {:.1f} frames generated by DLSS and {:.1f} by FSR, {:.1f} "
                     "presented by it, {:.1f} of the title's frames; per frame of the title {:.2f} input copies, "
                     "{:.2f} presented as they are for no submitted dispatch, {:.2f} for no camera, {:.2f} read back "
                     "at once, {:.2f} failed with DLSS and {:.2f} with FSR (generation, feature or list), {:.2f} "
                     "resets, {:.2f} of its own pictures shown late (the next frame was there), {:.2f} generated "
                     "pictures let go; {} inputs of lists never submitted; since the start {} DLSS features and {} "
                     "FSR contexts made, {} input copy pairs",
                     state_word, per_second(take(st.generated[index(Generator::Dlss)])),
                     per_second(take(st.generated[index(Generator::Fsr)])), per_second(presented), per_second(title),
                     take(detail::inputs_state().copied) / frames, take(st.no_inputs) / frames,
                     take(st.no_camera) / frames, take(st.stepped_aside) / frames,
                     take(st.failed[index(Generator::Dlss)]) / frames, take(st.failed[index(Generator::Fsr)]) / frames,
                     take(st.resets) / frames, take(detail::presenting_state().late) / frames,
                     take(detail::presenting_state().dropped) / frames,
                     detail::inputs_state().unsubmitted.exchange(0, kRelaxed),
                     features_made(Generator::Dlss), features_made(Generator::Fsr),
                     detail::inputs_state().copies_made.load(kRelaxed)));
}

void install() noexcept {
  install_inputs();
  fsr::FsrCalls f = fsr::fsr_calls();
  f.dlssfg_dispatched = [](const list::HostList* list, object::This title_list, const fsr::Dispatched& d) {
    dispatched(list, title_list, d);
  };
  fsr::set_fsr_calls(f);
  dlss::NgxCalls n = dlss::ngx_calls();
  n.dlssfg_dispatched = [](const list::HostList* list, object::This title_list, const fsr::Dispatched& d) {
    dispatched(list, title_list, d);
  };
  dlss::set_ngx_calls(n);
  hudless::HudlessHooks h = hudless::hudless_hooks();
  h.dlssfg_generated_each = [] { return generated_each(); };
  hudless::set_hudless_hooks(h);
  host::ShowCalls s = host::show_calls();
  s.dlssfg_present = [](const host::Host&, void* swap_chain, const resource::HostTexture& shown,
                        std::span<const host::Laid> over, std::array<u32, 2> size, std::array<u32, 2> window,
                        i32 format, bool plain) {
    return present(swap_chain, shown, over, size, window, format, plain);
  };
  s.dlssfg_before_resize = [] { before_resize(); };
  host::set_show_calls(s);
  present::PresentHooks ph = present::present_hooks();
  ph.dlssfg_running = []() -> std::optional<present::PresentHooks::Generator> {
    const std::optional<Generator> g = running();
    if (!g) return std::nullopt;
    return present::PresentHooks::Generator{name(*g), *g == Generator::Fsr || *g == Generator::Ditto};
  };
  ph.dlssfg_generated_each = [] { return generated_each(); };
  ph.dlssfg_asked_count = [] { return asked_count(); };
  ph.slfg_live = [] { return slfg::live(); };
  present::set_present_hooks(ph);
  mvfg::install();
}

}  // namespace larp::gpu::dlssfg
