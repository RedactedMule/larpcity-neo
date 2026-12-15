// dlssfg.rs (larp-gpu 06c7b857), part 3c: the presenting side (Presenting, PRESENTING, WAITING). See dlssfg.h.
#include <d3d12.h>

#include <array>
#include <chrono>
#include <deque>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/host_present.h"

namespace larp::gpu::dlssfg {

namespace {

constexpr std::string_view kModule = "larp_gpu::dlssfg";
// D3D12_RESOURCE_STATE_PRESENT, RENDER_TARGET, COPY_DEST.
constexpr i32 kStatePresent = 0;
constexpr i32 kStateRenderTarget = 0x4;
constexpr i32 kStateCopyDest = 0x400;

const DlssfgCalls& calls() { return dlssfg_calls(); }

void warn(const std::string& text) {
  if (calls().log) {
    calls().log(2, text);
    return;
  }
  log_text(Level::Warn, kModule, text);
}

std::unexpected<std::string> no_device() { return std::unexpected(std::string(kNoHostDevice)); }

void release(ID3D12Resource* r) {
  if (r != nullptr && calls().release) calls().release(r);
}
void release_object(void* o) {
  if (o != nullptr && calls().release_object) calls().release_object(o);
}
u64 completed(void* fence) { return calls().fence_completed ? calls().fence_completed(fence) : ~u64{0}; }
Instant now() { return calls().now ? calls().now() : std::chrono::steady_clock::now(); }
void sleep(Nanos d) {
  if (calls().sleep) {
    calls().sleep(d);
  } else {
    std::this_thread::sleep_for(d);
  }
}
bool card_times() { return calls().card_times ? calls().card_times() : cardzones::times(); }
void barrier(ID3D12GraphicsCommandList* list, ID3D12Resource* r, i32 before, i32 after) {
  if (calls().barrier) calls().barrier(list, r, before, after);
}
void planes_record(ID3D12GraphicsCommandList* list, ID3D12Resource* back, std::array<u32, 2> size, i32 format,
                   ID3D12Resource* plane, i32 viewed, bool blend) {
  if (calls().planes_record) calls().planes_record(list, back, size, format, plane, viewed, blend);
}

// The card's time in a list of ours (cardzones' OwnerLanded).
void zones_begin(cardzones::OwnerLanded& z, ID3D12GraphicsCommandList* list, const char* name) {
  if (calls().zones_begin) {
    calls().zones_begin(z, list, name);
  } else {
    z.begin(list, name);
  }
}
void zones_close(cardzones::OwnerLanded& z, ID3D12GraphicsCommandList* list) {
  if (calls().zones_close) {
    calls().zones_close(z, list);
  } else {
    z.close(list);
  }
}
void zones_not_sent(cardzones::OwnerLanded& z) {
  if (calls().zones_not_sent) {
    calls().zones_not_sent(z);
  } else {
    z.not_sent();
  }
}
void zones_landed(cardzones::OwnerLanded& z) {
  if (calls().zones_landed) {
    calls().zones_landed(z);
  } else {
    z.landed();
  }
}

// ID3D12Resource::GetDesc and its width, height and format.
std::pair<D3D12_RESOURCE_DESC, TextureKey> describe(ID3D12Resource* texture) {
  D3D12_RESOURCE_DESC d{};
  if (calls().desc) calls().desc(texture, &d);
  return {d, TextureKey{d.Width, d.Height, static_cast<i32>(d.Format)}};
}

}  // namespace

std::optional<Presenting> Presenting::make(void* swap_chain, std::array<u32, 2> size, i32 format) {
  void* fence = calls().create_fence ? calls().create_fence() : nullptr;
  if (fence == nullptr) return std::nullopt;
  if (calls().add_ref_object) calls().add_ref_object(swap_chain);
  Presenting p;
  p.swap_chain = swap_chain;
  p.window_size = size;
  p.window_format = format;
  p.fence = fence;
  return p;
}

Presenting::Presenting(Presenting&& o) noexcept
    : swap_chain(std::exchange(o.swap_chain, nullptr)),
      window_size(o.window_size),
      window_format(o.window_format),
      fence(std::exchange(o.fence, nullptr)),
      sent(o.sent),
      lists(std::move(o.lists)),
      pictures(std::move(o.pictures)),
      feature(std::move(o.feature)),
      refused(o.refused),
      retiring(std::move(o.retiring)),
      retained(std::move(o.retained)),
      retained_back(std::exchange(o.retained_back, nullptr)),
      waiting(std::move(o.waiting)),
      last(o.last),
      interval(o.interval),
      earlier(o.earlier),
      anew(o.anew),
      step(o.step),
      failures(o.failures),
      anchor(o.anchor) {
  o.lists.clear();
  o.retiring.clear();
  o.waiting.clear();
}

Presenting& Presenting::operator=(Presenting&& o) noexcept {
  if (this != &o) {
    let_go();
    swap_chain = std::exchange(o.swap_chain, nullptr);
    window_size = o.window_size;
    window_format = o.window_format;
    fence = std::exchange(o.fence, nullptr);
    sent = o.sent;
    lists = std::move(o.lists);
    pictures = std::move(o.pictures);
    feature = std::move(o.feature);
    refused = o.refused;
    retiring = std::move(o.retiring);
    retained = std::move(o.retained);
    retained_back = std::exchange(o.retained_back, nullptr);
    waiting = std::move(o.waiting);
    last = o.last;
    interval = o.interval;
    earlier = o.earlier;
    anew = o.anew;
    step = o.step;
    failures = o.failures;
    anchor = o.anchor;
    o.lists.clear();
    o.retiring.clear();
    o.waiting.clear();
  }
  return *this;
}

Presenting::~Presenting() { let_go(); }

// The Rust's drop: the fields in their order, each vector's elements in theirs.
void Presenting::let_go(std::unique_lock<std::mutex>* held) noexcept {
  // Detach while locked. Moving the whole presenter would move its deque,
  // which can allocate even when empty. A draining owner cannot be reused.
  auto* const back = std::exchange(retained_back, nullptr);
  auto capture = std::move(retained);
  void* const chain = std::exchange(swap_chain, nullptr);
  void* const done = std::exchange(fence, nullptr);
  auto commands = std::move(lists);
  auto pics = std::move(pictures);
  auto generator = std::move(feature);
  auto pending = std::move(retiring);
  refused.reset();
  waiting.clear();
  if (held) held->unlock();
  release(back);
  capture.reset();
  release_object(chain);
  release_object(done);
  for (OwnList& l : commands) {
    OwnList gone = std::move(l);
  }
  commands.clear();
  pics.reset();
  generator.reset();
  for (auto& r : pending) r.second.reset();
  if (held) held->lock();
}

void Presenting::land() {
  if (!card_times()) return;
  const u64 finished = completed(fence);
  if (calls().fence_completed && finished == ~u64{0}) return;
  std::vector<u64> sents;
  sents.reserve(lists.size());
  for (const OwnList& l : lists) sents.push_back(l.sent);
  for (const usize place : ran_in_order(sents, finished)) zones_landed(*lists[place].zones);
}

bool Presenting::run(const char* name,
                     const std::function<void(ID3D12GraphicsCommandList*, cardzones::OwnerLanded&)>& record) {
  auto& state = detail::presenting_state();
  if (state.draining.load(std::memory_order_relaxed)) return false;
  const u64 finished = completed(fence);
  if ((calls().fence_completed && finished == ~u64{0}) || (!calls().fence_completed && sent)) {
    defer_release(DeferredReason::Fence);
    return false;
  }
  {
    // Compact in place. A growing temporary could drop retained resources
    // on allocation failure partway through the transfer.
    usize kept = 0;
    for (usize i = 0; i < retiring.size(); ++i) {
      if (retiring[i].first <= finished) {
        retiring[i].second.reset();
      } else {
        if (kept != i) retiring[kept] = std::move(retiring[i]);
        ++kept;
      }
    }
    retiring.resize(kept);
    // Reserve before Execute for the captures and a replaced feature (or a panel).
    retiring.reserve(kept + 2);
  }
  // (Behind the fence's reading: the list taken below has landed.)
  land();
  std::optional<usize> index;
  for (usize i = 0; i < lists.size(); ++i) {
    if (lists[i].sent <= finished) {
      index = i;
      break;
    }
  }
  if (!index) {
    auto made = [&]() -> std::expected<OwnList, std::string> {
      const std::expected<ID3D12CommandAllocator*, std::string> allocator =
          calls().create_allocator ? calls().create_allocator() : no_device();
      if (!allocator) return std::unexpected(allocator.error());
      const std::expected<ID3D12GraphicsCommandList*, std::string> list =
          calls().create_list ? calls().create_list(*allocator) : no_device();
      if (!list) {
        release_object(*allocator);
        return std::unexpected(list.error());
      }
      const std::expected<void, std::string> closed = calls().close_list ? calls().close_list(*list) : no_device();
      if (!closed) {
        release_object(*list);
        release_object(*allocator);
        return std::unexpected(closed.error());
      }
      OwnList own;
      own.allocator = *allocator;
      own.list = *list;
      return own;
    }();
    if (!made) {
      warn(std::format("frame generation: no host list error={}", made.error()));
      return false;
    }
    lists.push_back(std::move(*made));
    index = lists.size() - 1;
  }
  OwnList& own = lists[*index];
  DeferredReason uncertain = DeferredReason::None;
  i32 signal_hr = 0;
  const std::expected<void, std::string> ran = [&]() -> std::expected<void, std::string> {
    if (std::expected<void, std::string> r = calls().reset_allocator ? calls().reset_allocator(own.allocator)
                                                                     : no_device();
        !r) {
      return r;
    }
    if (std::expected<void, std::string> r = calls().reset_list ? calls().reset_list(own.list, own.allocator)
                                                                : no_device();
        !r) {
      return r;
    }
    zones_begin(*own.zones, own.list, name);
    record(own.list, *own.zones);
    zones_close(*own.zones, own.list);
    if (std::expected<void, std::string> r = calls().close_list ? calls().close_list(own.list) : no_device(); !r) {
      return r;
    }
    if (!calls().run_own) return no_device();
    try {
      RunResult result = calls().run_own(own.list, fence, sent + 1);
      if (result.clock_failed) ++state.recovery_errors;
      if (result.state == Submission::NotSubmitted) return std::unexpected(std::move(result.error));
      if (result.state == Submission::Uncertain) {
        uncertain = DeferredReason::Signal;
        signal_hr = result.signal_hr;
      }
    } catch (const std::bad_alloc&) {
      // A callback can allocate after Execute but before Signal.
      // We cannot prove this command list was never submitted.
      uncertain = DeferredReason::Allocation;
    }
    return {};
  }();
  if (ran) {
    own.sent = ++sent;
    if (uncertain == DeferredReason::None) return true;
    ++state.uncertain_submissions;
    defer_release(uncertain, signal_hr);
    return false;
  }
  zones_not_sent(*own.zones);
  warn(std::format("frame generation: a list of ours did not run error={}", ran.error()));
  return false;
}

void Presenting::retire(std::shared_ptr<void> thing) { retiring.emplace_back(sent, std::move(thing)); }

void Presenting::show(Shown shown) {
  if (detail::presenting_state().draining.load(std::memory_order_relaxed)) return;
  std::shared_ptr<Pictures> pics = pictures;
  if (!pics) return;
  ID3D12Resource* source = shown.kept ? pics->kept : pics->generated[shown.generated];
  const std::expected<ID3D12Resource*, std::string> got =
      calls().back_buffer ? calls().back_buffer(swap_chain) : no_device();
  if (!got) return;
  std::unique_ptr<ID3D12Resource, decltype(&release)> acquired(*got, &release);
  ID3D12Resource* const back = acquired.get();
  const std::array<u32, 2> size = window_size;
  const i32 format = window_format;
  // Copied where it has the window's size, drawn stretched where not.
  const bool whole = std::array<u32, 2>{pics->made_for.width, pics->made_for.height} == size &&
                     !(calls().exposure_active && calls().exposure_active()) &&
                     !(calls().aspect_viewport && calls().aspect_viewport(size));
  // The layer's panel over the picture, if one shows: what its copies read.
  std::shared_ptr<void> panel;
  const bool ran = run(kCardShown.data(), [&](ID3D12GraphicsCommandList* list, cardzones::OwnerLanded&) {
    i32 state = kStatePresent;
    const auto to = [&](i32 next) {
      if (state != next) {
        barrier(list, back, state, next);
        state = next;
      }
    };
    if (whole) {
      to(kStateCopyDest);
      if (calls().copy_whole) calls().copy_whole(list, back, source);
    }
    if (!whole || !pics->over.empty()) {
      to(kStateRenderTarget);
      if (!whole) planes_record(list, back, size, format, source, pics->made_for.format, false);
      for (const PlaneOver& o : pics->over) planes_record(list, back, size, format, o.first, o.second, true);
    }
    if (calls().overlay_shown && calls().overlay_shown()) {
      to(kStateCopyDest);
      panel = calls().overlay_record ? calls().overlay_record(list, back, format, size[0], size[1]) : nullptr;
    }
    to(kStatePresent);
  });
  if (!ran && detail::presenting_state().draining.load(std::memory_order_relaxed)) {
    retained = std::move(panel);
    retained_back = acquired.release();
    return;
  }
  if (panel) retire(std::move(panel));
  if (ran) present();
}

void Presenting::present() {
  const i32 result = calls().present ? calls().present(swap_chain, host::present_flags()) : 0;
  if (calls().presented) calls().presented(result);
  detail::presenting_state().presented.fetch_add(1, std::memory_order_relaxed);
}

void Presenting::catch_up() {
  anchor.reset();
  std::deque<std::pair<Instant, Shown>> was = std::exchange(waiting, {});
  for (const std::pair<Instant, Shown>& w : was) {
    if (!w.second.kept) {
      detail::presenting_state().dropped.fetch_add(1, std::memory_order_relaxed);
    } else {
      detail::presenting_state().late.fetch_add(1, std::memory_order_relaxed);
      show(Shown{true, 0});
    }
  }
}

bool Presenting::wait() {
  const Instant until = now() + std::chrono::seconds(2);
  for (;;) {
    const u64 value = completed(fence);
    if (sent == 0) return true;
    if (value == ~u64{0}) return false;
    if (value >= sent) return true;
    if (now() >= until) return false;
    sleep(std::chrono::microseconds(200));
  }
}

void Presenting::defer_release(DeferredReason why, i32 hr) noexcept {
  // No formatting, hooks or allocation between Execute and capturing the
  // submission's resources in show() or present(). Report at the host poll.
  auto& s = detail::presenting_state();
  s.reason = why;
  s.signal_hr = hr;
  s.retry_signal = why != DeferredReason::Fence;
  s.dropped.fetch_add(waiting.size(), std::memory_order_relaxed);
  waiting.clear();
  anchor.reset();
  detail::state().generated_each.store(0, std::memory_order_relaxed);
  detail::state().running.store(0, std::memory_order_relaxed);
  s.draining.store(true, std::memory_order_release);
}

std::shared_ptr<Pictures> Presenting::pictures_for(std::array<u32, 2> size, i32 format, usize count,
                                                   std::span<const PlaneOver> over) {
  if (detail::presenting_state().draining.load(std::memory_order_relaxed)) return {};
  const PictureKey key{size[0], size[1], format};
  std::vector<D3D12_RESOURCE_DESC> over_descs;
  std::vector<TextureKey> over_for;
  for (const PlaneOver& plane : over) {
    const std::pair<D3D12_RESOURCE_DESC, TextureKey> d = describe(plane.first);
    over_descs.push_back(d.first);
    over_for.push_back(d.second);
  }
  if (pictures && pictures->made_for == key && pictures->generated.size() == count && pictures->over_for == over_for) {
    return pictures;
  }
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  desc.Width = u64{size[0]};
  desc.Height = size[1];
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.Format = static_cast<DXGI_FORMAT>(format);
  desc.SampleDesc.Count = 1;
  desc.SampleDesc.Quality = 0;
  desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  ID3D12Resource* kept = texture(desc, kPictureRest);
  if (kept == nullptr) return nullptr;
  std::vector<ID3D12Resource*> generated;
  for (usize i = 0; i < count; ++i) {
    ID3D12Resource* g = texture(desc, kPictureRest);
    if (g == nullptr) {
      for (ID3D12Resource* x : generated) release(x);
      release(kept);
      return nullptr;
    }
    generated.push_back(g);
  }
  // As the title's, less what only its own use needs: a copy is written by copies and read by the draw.
  std::vector<PlaneOver> ours;
  for (usize i = 0; i < over_descs.size(); ++i) {
    D3D12_RESOURCE_DESC d = over_descs[i];
    d.Alignment = 0;
    d.Flags = D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource* t = texture(d, kOverRest);
    if (t == nullptr) {
      for (const PlaneOver& o : ours) release(o.first);
      for (ID3D12Resource* x : generated) release(x);
      release(kept);
      return nullptr;
    }
    ours.emplace_back(t, over[i].second);
  }
  auto made = std::make_shared<Pictures>();
  made->kept = kept;
  made->generated = std::move(generated);
  made->over = std::move(ours);
  made->made_for = key;
  made->over_for = std::move(over_for);
  if (pictures) retiring.reserve(retiring.size() + 1);
  if (std::shared_ptr<Pictures> old = std::exchange(pictures, made)) retire(std::shared_ptr<void>(std::move(old)));
  return made;
}

namespace detail {
PresentingState& presenting_state() noexcept {
  static PresentingState* const s = new PresentingState();
  return *s;
}
void reset_presenting_for_tests() {
  PresentingState& s = presenting_state();
  {
    std::lock_guard held(s.lock);
    s.presenting.reset();
    s.draining.store(false, std::memory_order_relaxed);
    s.polling = s.retry_signal = s.device_lost = false;
    s.reason = DeferredReason::None;
    s.signal_hr = 0;
    s.uncertain_submissions = s.deferred_released = s.recovery_errors = 0;
  }
  s.presented.store(0, std::memory_order_relaxed);
  s.late.store(0, std::memory_order_relaxed);
  s.dropped.store(0, std::memory_order_relaxed);
  s.pacer_started.store(false, std::memory_order_relaxed);
  for (std::atomic<u64>* c : {&s.title_frames, &s.no_inputs, &s.no_camera, &s.stepped_aside, &s.resets}) {
    c->store(0, std::memory_order_relaxed);
  }
  for (usize g = 0; g < 4; ++g) {
    s.failed[g].store(0, std::memory_order_relaxed);
    s.generated[g].store(0, std::memory_order_relaxed);
    s.error_said[g].store(false, std::memory_order_relaxed);
  }
  s.camera_said.store(false, std::memory_order_relaxed);
  s.first_inputs_said.store(false, std::memory_order_relaxed);
  s.interface_said.store(false, std::memory_order_relaxed);
}
}  // namespace detail

}  // namespace larp::gpu::dlssfg
