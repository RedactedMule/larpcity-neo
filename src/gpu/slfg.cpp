// slfg.rs part 1 (frame generation f6a): the backend's choice, Streamline's folder and files, its load and slInit with
// the adapter checks, the device hand-over and its proxies, frame tokens and Reflex. See gpu/slfg.h.
// shader_replace.h first: windows.h (through host_device.h) defines `interface`, a name it uses.
#include "larp/gpu/shader_replace.h"
#include "larp/gpu/slfg.h"

#include <atomic>
#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/host_planes.h"

namespace larp::gpu::slfg {

namespace wpath = shader_replace::wpath;

namespace {

constexpr std::string_view kModule = "larp_gpu::slfg";

std::mutex g_calls_lock;
SlfgCalls g_calls;
const SlfgCalls& calls() { return g_calls; }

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

// The Streamline exports slfg calls (Sl in the Rust); `library` is the module LoadLibraryExW gave.
struct Sl {
  void* library = nullptr;
  abi::SlInit init = nullptr;
  abi::SlIsFeatureSupported is_feature_supported = nullptr;
  abi::SlSetTagForFrame set_tag_for_frame = nullptr;
  abi::SlGetFeatureRequirements get_feature_requirements = nullptr;
  abi::SlGetFeatureVersion get_feature_version = nullptr;
  abi::SlUpgradeInterface upgrade_interface = nullptr;
  abi::SlSetConstants set_constants = nullptr;
  abi::SlGetNativeInterface get_native_interface = nullptr;
  abi::SlGetFeatureFunction get_feature_function = nullptr;
  abi::SlGetNewFrameToken get_new_frame_token = nullptr;
  abi::SlSetD3dDevice set_d3d_device = nullptr;
};

struct Functions {
  abi::SlDlssgSetOptions dlssg_set_options = nullptr;
  abi::SlDlssgGetState dlssg_get_state = nullptr;
  abi::SlReflexSetOptions reflex_set_options = nullptr;
  abi::SlReflexSleep reflex_sleep = nullptr;
  abi::SlPclSetMarker pcl_set_marker = nullptr;
};

struct Proxies {
  void* device = nullptr;
  void* queue = nullptr;
};

// The Rust's process statics (OnceLocks set once; atomics), forgettable by detail::reset_for_tests.
struct Statics {
  std::mutex lock;
  std::optional<bool> backend_on;      // backend_streamline's ON
  std::optional<u32> buffers;          // buffers' N
  bool init_done = false;              // init's ONCE
  std::optional<Sl> sl;                // SL
  std::optional<Functions> functions;  // FUNCTIONS
  std::optional<std::string> why_not;  // WHY_NOT
  std::optional<Luid> checked_on;      // CHECKED_ON
  std::optional<Proxies> proxies;      // PROXIES
};
Statics& statics() {
  static Statics s;
  return s;
}

std::atomic<bool> g_preferred{false};
std::atomic<bool> g_supported{false};
std::atomic<bool> g_fg_ready{false};
std::atomic<bool> g_reflex_ready{false};
std::atomic<bool> g_swap_chain_proxied{false};
std::atomic<u64> g_log_said{0};

std::optional<std::string> env(std::string_view name) { return calls().env ? calls().env(name) : std::nullopt; }
// var_os(name).filter(|v| !v.is_empty()).
std::optional<std::string> env_set(std::string_view name) {
  auto v = env(name);
  if (v && v->empty()) v.reset();
  return v;
}
bool is_file(const std::string& p) { return calls().is_file && calls().is_file(p); }
bool is_dir(const std::string& p) { return calls().is_dir && calls().is_dir(p); }
std::expected<std::string, std::string> absolute(const std::string& p) {
  if (calls().absolute) return calls().absolute(p);
  return p;
}
std::optional<std::string> canonicalize(const std::string& p) {
  return calls().canonicalize ? calls().canonicalize(p) : std::nullopt;
}

// Rust's str::trim_end over Unicode's White_Space.
std::string_view trim_end(std::string_view text) {
  constexpr std::string_view spaces[] = {
      " ",            "\t",           "\n",           "\v",           "\f",           "\r",
      "\xC2\x85",     "\xC2\xA0",     "\xE1\x9A\x80", "\xE2\x80\x80", "\xE2\x80\x81", "\xE2\x80\x82",
      "\xE2\x80\x83", "\xE2\x80\x84", "\xE2\x80\x85", "\xE2\x80\x86", "\xE2\x80\x87", "\xE2\x80\x88",
      "\xE2\x80\x89", "\xE2\x80\x8A", "\xE2\x80\xA8", "\xE2\x80\xA9", "\xE2\x80\xAF", "\xE2\x81\x9F",
      "\xE3\x80\x80",
  };
  for (bool again = true; again;) {
    again = false;
    for (const std::string_view space : spaces) {
      if (text.ends_with(space)) {
        text.remove_suffix(space.size());
        again = true;
      }
    }
  }
  return text;
}

// OsStr::encode_wide of WTF-8 text, NUL-terminated (`wide` in the Rust).
std::u16string wide(std::string_view p) {
  std::u16string out;
  for (usize i = 0; i < p.size();) {
    const auto b = static_cast<unsigned char>(p[i]);
    u32 c = b;
    usize n = 1;
    if (b >= 0xF0 && i + 3 < p.size()) {
      c = ((b & 0x07u) << 18) | ((static_cast<u32>(p[i + 1]) & 0x3Fu) << 12) |
          ((static_cast<u32>(p[i + 2]) & 0x3Fu) << 6) | (static_cast<u32>(p[i + 3]) & 0x3Fu);
      n = 4;
    } else if (b >= 0xE0 && i + 2 < p.size()) {
      c = ((b & 0x0Fu) << 12) | ((static_cast<u32>(p[i + 1]) & 0x3Fu) << 6) | (static_cast<u32>(p[i + 2]) & 0x3Fu);
      n = 3;
    } else if (b >= 0xC0 && i + 1 < p.size()) {
      c = ((b & 0x1Fu) << 6) | (static_cast<u32>(p[i + 1]) & 0x3Fu);
      n = 2;
    }
    if (c >= 0x10000) {
      c -= 0x10000;
      out += static_cast<char16_t>(0xD800 + (c >> 10));
      out += static_cast<char16_t>(0xDC00 + (c & 0x3FF));
    } else {
      out += static_cast<char16_t>(c);
    }
    i += n;
  }
  out += u'\0';
  return out;
}

// String::from_utf16_lossy.
std::string utf16_lossy(std::u16string_view s) {
  std::string out;
  const auto put = [&](u32 c) {
    if (c < 0x80) {
      out += static_cast<char>(c);
    } else if (c < 0x800) {
      out += static_cast<char>(0xC0 | (c >> 6));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      out += static_cast<char>(0xE0 | (c >> 12));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (c >> 18));
      out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    }
  };
  for (usize i = 0; i < s.size(); ++i) {
    const u32 u = s[i];
    if (u >= 0xD800 && u < 0xDC00 && i + 1 < s.size() && s[i + 1] >= 0xDC00 && s[i + 1] < 0xE000) {
      put(0x10000 + ((u - 0xD800) << 10) + (static_cast<u32>(s[i + 1]) - 0xDC00));
      ++i;
    } else if (u >= 0xD800 && u < 0xE000) {
      put(0xFFFD);
    } else {
      put(u);
    }
  }
  return out;
}

std::string version_text(const abi::Version& v) { return std::format("{}.{}.{}", v.major, v.minor, v.build); }

// The usual places of Streamline's folder, in the order they are tried.
std::vector<std::string> usual_dirs() {
  std::vector<std::string> candidates;
  if (const auto exe_dir = calls().exe_dir ? calls().exe_dir() : std::nullopt) {
    candidates.push_back(wpath::join(*exe_dir, "streamline"));
    candidates.push_back(wpath::join(*exe_dir, "dlss"));
  }
  if (auto dlss = env_set("LARP_DLSS_PATH")) candidates.push_back(std::move(*dlss));
  return candidates;
}

std::string requirements(const Sl& sl, u32 feature) {
  abi::FeatureRequirements r{};
  r.base = abi::BaseStructure::make(abi::kFeatureRequirements, 2);
  if (sl.get_feature_requirements(feature, &r) != 0) return "?";
  return std::format("OS {} (needs {}), driver {} (needs {}){}{}", version_text(r.os_version_detected),
                     version_text(r.os_version_required), version_text(r.driver_version_detected),
                     version_text(r.driver_version_required),
                     (r.flags & abi::kRequiresHardwareScheduling) != 0 ? ", hardware GPU scheduling" : "",
                     (r.flags & abi::kRequiresVsyncOff) != 0 ? ", v-sync off" : "");
}

// The card the host device is made on first: the first hardware card of DXGI's high-performance order, else DXGI's
// first card.
std::optional<std::pair<std::string, Luid>> default_adapter() {
  std::vector<std::optional<AdapterDesc>> listed;
  if (calls().adapters_by_preference) {
    if (auto got = calls().adapters_by_preference()) listed = std::move(*got);
  }
  std::optional<AdapterDesc> desc;
  if (const auto at = detail::first_tried(listed)) {
    // A card without a description is tried there too; it has no LUID to check here.
    if (!listed[*at]) return std::nullopt;
    desc = listed[*at];
  } else {
    desc = calls().first_adapter ? calls().first_adapter() : std::nullopt;
    if (!desc) return std::nullopt;
  }
  std::u16string_view text(desc->description);
  if (const usize nul = text.find(u'\0'); nul != std::u16string_view::npos) text = text.substr(0, nul);
  return std::pair{utf16_lossy(text), desc->luid};
}

// The interposer is NVIDIA's, by its Authenticode signature.
std::expected<void, std::string> verify_signature(const std::string& path) {
  const i32 code = calls().verify_trust ? calls().verify_trust(wide(path)) : 0;
  if (code == 0) return {};
  return std::unexpected(std::format("{} is not validly signed ({:#x}; LARP_STREAMLINE_VERIFY=0 skips the check)",
                                     wpath::display(path), static_cast<u32>(code)));
}

std::expected<Sl, std::string> load(const std::string& path) {
  std::expected<void*, std::string> module = std::unexpected(std::string("no loader"));
  if (calls().load_library) module = calls().load_library(wide(path));
  if (!module) return std::unexpected(std::format("{} did not load ({})", kInterposer, module.error()));
  Sl sl;
  sl.library = *module;
  std::string missing;
  const auto find = [&](const char* name) -> void* {
    if (!missing.empty()) return nullptr;
    void* f = calls().get_proc ? calls().get_proc(sl.library, name) : nullptr;
    if (f == nullptr) missing = std::format("{} has no {}", kInterposer, name);
    return f;
  };
  // In the Rust's order; the first missing export ends it and frees the library.
  sl.init = reinterpret_cast<abi::SlInit>(find("slInit"));
  sl.is_feature_supported = reinterpret_cast<abi::SlIsFeatureSupported>(find("slIsFeatureSupported"));
  sl.set_tag_for_frame = reinterpret_cast<abi::SlSetTagForFrame>(find("slSetTagForFrame"));
  sl.get_feature_requirements = reinterpret_cast<abi::SlGetFeatureRequirements>(find("slGetFeatureRequirements"));
  sl.get_feature_version = reinterpret_cast<abi::SlGetFeatureVersion>(find("slGetFeatureVersion"));
  sl.upgrade_interface = reinterpret_cast<abi::SlUpgradeInterface>(find("slUpgradeInterface"));
  sl.set_constants = reinterpret_cast<abi::SlSetConstants>(find("slSetConstants"));
  sl.get_native_interface = reinterpret_cast<abi::SlGetNativeInterface>(find("slGetNativeInterface"));
  sl.get_feature_function = reinterpret_cast<abi::SlGetFeatureFunction>(find("slGetFeatureFunction"));
  sl.get_new_frame_token = reinterpret_cast<abi::SlGetNewFrameToken>(find("slGetNewFrameToken"));
  sl.set_d3d_device = reinterpret_cast<abi::SlSetD3dDevice>(find("slSetD3DDevice"));
  if (!missing.empty()) {
    if (calls().free_library) calls().free_library(sl.library);
    return std::unexpected(std::move(missing));
  }
  return sl;
}

void log_version(const Sl& sl, u32 feature, std::string_view name) {
  abi::FeatureVersion version{};
  version.base = abi::BaseStructure::make(abi::kFeatureVersion, 1);
  if (sl.get_feature_version(feature, &version) == 0) {
    info(std::format("Streamline: {} loaded streamline={} ngx={}", name, version_text(version.version_sl),
                     version_text(version.version_ngx)));
  }
}

std::expected<void, std::string> load_and_init() {
  const auto dir_found = dir();
  if (!dir_found) {
    return std::unexpected(
        std::format("no {} found (LARP_STREAMLINE_DIR, <exe>\\streamline, <exe>\\dlss)", kInterposer));
  }
  const std::string& d = *dir_found;
  auto path = absolute(wpath::join(d, kInterposer));
  if (!path) return std::unexpected(path.error());
  if (!is_file(*path)) return std::unexpected(std::format("no {} in {}", kInterposer, wpath::display(d)));
  const auto verify = env("LARP_STREAMLINE_VERIFY");
  if (verify && wpath::is_str(*verify) && switches::detail::trimmed(*verify) == "0") {
    warn("Streamline: the interposer's signature is not checked (LARP_STREAMLINE_VERIFY=0)");
  } else if (auto checked = verify_signature(*path); !checked) {
    return std::unexpected(checked.error());
  }
  auto loaded = load(*path);
  if (!loaded) return std::unexpected(loaded.error());
  Statics& st = statics();
  {
    std::lock_guard g(st.lock);
    if (!st.sl) {
      st.sl = *loaded;
    } else if (calls().free_library) {
      calls().free_library(loaded->library);
    }
  }
  const Sl sl = *st.sl;
  std::optional<std::string> dlss_dir = calls().model_folder ? calls().model_folder() : std::nullopt;
  if (dlss_dir && !is_dir(*dlss_dir)) dlss_dir.reset();
  const std::vector<std::string> search_dirs = detail::plugin_search_paths(d, dlss_dir);
  std::vector<std::u16string> wide_dirs;
  for (const std::string& p : search_dirs) wide_dirs.push_back(wide(p));
  std::vector<const u16*> paths;
  for (const std::u16string& w : wide_dirs) paths.push_back(reinterpret_cast<const u16*>(w.c_str()));
  std::optional<std::string> log_dir = env("LARP_STREAMLINE_LOG");
  if (log_dir && (log_dir->empty() || *log_dir == "0")) log_dir.reset();
  const std::optional<std::u16string> log_wide = log_dir ? std::optional(wide(*log_dir)) : std::nullopt;
  const std::array<u32, 3> features{abi::kFeatureDlssG, abi::kFeatureReflex, abi::kFeaturePcl};
  abi::Preferences preferences{};
  preferences.base = abi::BaseStructure::make(abi::kPreferences, 1);
  preferences.show_console = false;
  preferences.log_level = log_dir ? abi::kLogVerbose : abi::kLogDefault;
  preferences.paths_to_plugins = paths.data();
  preferences.num_paths_to_plugins = static_cast<u32>(paths.size());
  preferences.path_to_logs_and_data = log_wide ? reinterpret_cast<const u16*>(log_wide->c_str()) : nullptr;
  preferences.log_message_callback = &detail::log_message;
  // No downloads (OTA): only what is in the folder runs.
  preferences.flags = abi::kDisableClStateTracking | abi::kDisableDebugText | abi::kUseManualHooking |
                      abi::kUseDxgiFactoryProxy | abi::kUseFrameBasedResourceTagging;
  preferences.features_to_load = features.data();
  preferences.num_features_to_load = static_cast<u32>(features.size());
  preferences.application_id = 0;
  preferences.engine = abi::kEngineCustom;
  preferences.engine_version = kEngineVersion;
  preferences.project_id = kProjectId;
  preferences.render_api = abi::kRenderApiD3d12;
  if (const i32 code = sl.init(&preferences, abi::kSdkVersion); code != 0) {
    return std::unexpected(std::format("slInit failed: {} ({})", abi::result_name(code), code));
  }
  const auto adapter = default_adapter();
  const std::optional<Luid> luid = adapter ? std::optional(adapter->second) : std::nullopt;
  if (luid) {
    std::lock_guard g(st.lock);
    if (!st.checked_on) st.checked_on = *luid;
  }
  const auto supported = [&](u32 feature, std::string_view name) -> bool {
    if (!luid) return false;
    abi::AdapterInfo adapter_info{};
    adapter_info.base = abi::BaseStructure::make(abi::kAdapterInfo, 1);
    adapter_info.device_luid = reinterpret_cast<const u8*>(&*luid);
    adapter_info.device_luid_size = static_cast<u32>(sizeof(Luid));
    adapter_info.vk_physical_device = nullptr;
    const i32 code = sl.is_feature_supported(feature, &adapter_info);
    const std::string needs = requirements(sl, feature);
    if (code == abi::kResultOk) {
      info(std::format("Streamline: {} is supported on this GPU requirements={}", name, needs));
      return true;
    }
    warn(std::format("Streamline: {} is not supported here: {} ({}) requirements={}", name, abi::result_name(code),
                     code, needs));
    return false;
  };
  const bool framegen = supported(abi::kFeatureDlssG, "DLSS Frame Generation");
  const bool reflex = supported(abi::kFeatureReflex, "Reflex");
  info(std::format("Streamline loaded (manual hooking, no downloads) library={} adapter={} framegen={} reflex={}",
                   wpath::display(*path), adapter ? std::string_view(adapter->first) : std::string_view("?"),
                   framegen, reflex));
  if (!(framegen && reflex)) {
    return std::unexpected(std::string("DLSS Frame Generation or Reflex is not supported on this adapter (see above)"));
  }
  g_supported.store(true, std::memory_order_release);
  return {};
}

void set_why_not(std::string why) {
  Statics& st = statics();
  std::lock_guard g(st.lock);
  if (!st.why_not) st.why_not = std::move(why);
}

std::optional<Sl> sl_of() {
  Statics& st = statics();
  std::lock_guard g(st.lock);
  return st.sl;
}
std::optional<Functions> functions_of() {
  Statics& st = statics();
  std::lock_guard g(st.lock);
  return st.functions;
}

void release(void* object) {
  if (object != nullptr && calls().release) calls().release(object);
}

void* proxied_queue(const Sl& sl, ID3D12Device* device) {
  void* raw = device;
  const i32 code = sl.upgrade_interface(&raw);
  if (code != 0 || raw == nullptr || raw == static_cast<void*>(device)) {
    warn(std::format("Streamline: the device was not upgraded: {} ({})", abi::result_name(code), code));
    return nullptr;
  }
  // The proxy's one reference, now ours.
  void* proxy_device = raw;
  std::expected<void*, WinError> made = std::unexpected(WinError{});
  if (calls().create_queue) made = calls().create_queue(proxy_device);
  if (!made) {
    warn(std::format("Streamline: no queue from the device proxy error={}", host::error_text(made.error())));
    release(proxy_device);
    return nullptr;
  }
  void* proxy_queue = *made;
  void* native = nullptr;
  const i32 got = sl.get_native_interface(proxy_queue, &native);
  if (got != 0 || native == nullptr) {
    warn(std::format("Streamline: no native queue behind the proxy: {} ({})", abi::result_name(got), got));
    release(proxy_queue);
    release(proxy_device);
    return nullptr;
  }
  info("Streamline: the direct queue was made through the device proxy (frame generation)");
  Statics& st = statics();
  bool kept = false;
  {
    std::lock_guard g(st.lock);
    if (!st.proxies) {
      st.proxies = Proxies{proxy_device, proxy_queue};
      kept = true;
    }
  }
  if (!kept) {
    // Already set: this pair is let go, its fields in order.
    release(proxy_device);
    release(proxy_queue);
  }
  return native;
}

std::optional<abi::FrameToken*> frame_token(const Sl& sl, u32 index) {
  abi::FrameToken* token = nullptr;
  const i32 code = sl.get_new_frame_token(&token, &index);
  if (code == 0 && token != nullptr) return token;
  return std::nullopt;
}

}  // namespace

void set_slfg_calls(const SlfgCalls& c) noexcept {
  std::lock_guard g(g_calls_lock);
  g_calls = c;
}
const SlfgCalls& slfg_calls() noexcept { return g_calls; }

bool asks_streamline(std::optional<std::string_view> value) {
  static constexpr std::array<std::string_view, 3> kBackends{"ngx", "streamline", "sl"};
  const auto backend = switches::word_in("LARP_FG_BACKEND", value, kBackends);
  return backend && (*backend == "streamline" || *backend == "sl");
}

bool backend_streamline() {
  Statics& st = statics();
  {
    std::lock_guard g(st.lock);
    if (st.backend_on) return *st.backend_on;
  }
  const auto value = env("LARP_FG_BACKEND");
  const bool on = asks_streamline(value ? std::optional<std::string_view>(*value) : std::nullopt);
  if (on) info("frame generation: Streamline backend asked for (LARP_FG_BACKEND=streamline)");
  const bool answer = on || g_preferred.load(std::memory_order_acquire);
  std::lock_guard g(st.lock);
  if (!st.backend_on) st.backend_on = answer;
  return *st.backend_on;
}

void prefer() noexcept { g_preferred.store(true, std::memory_order_release); }

bool live() noexcept {
  return g_fg_ready.load(std::memory_order_acquire) && g_swap_chain_proxied.load(std::memory_order_acquire);
}
bool ready() noexcept { return g_fg_ready.load(std::memory_order_acquire); }
bool reflex_ready() noexcept { return g_reflex_ready.load(std::memory_order_acquire); }

u32 buffers() {
  Statics& st = statics();
  {
    std::lock_guard g(st.lock);
    if (st.buffers) return *st.buffers;
  }
  // std::env::var (UTF-8 only), trimmed, parsed as a u32, within 2..=8.
  u32 n = 4;
  if (const auto v = env("LARP_SL_BUFFERS"); v && wpath::is_str(*v)) {
    std::string_view t = switches::detail::trimmed(*v);
    if (t.starts_with('+')) t.remove_prefix(1);
    u64 value = 0;
    bool ok = !t.empty();
    for (const char c : t) {
      if (c < '0' || c > '9') {
        ok = false;
        break;
      }
      value = value * 10 + static_cast<u64>(c - '0');
      if (value > 0xFFFF'FFFFull) {
        ok = false;
        break;
      }
    }
    if (ok && value >= 2 && value <= 8) n = static_cast<u32>(value);
  }
  std::lock_guard g(st.lock);
  if (!st.buffers) st.buffers = n;
  return *st.buffers;
}

std::optional<std::string> dir() {
  if (auto v = env_set("LARP_STREAMLINE_DIR")) return v;
  for (std::string& d : usual_dirs()) {
    if (is_file(wpath::join(d, kInterposer))) return std::move(d);
  }
  return std::nullopt;
}

std::expected<std::string, MissingFile> find_runtime() {
  auto found = dir();
  if (found && !is_file(wpath::join(*found, kInterposer))) found.reset();
  if (!found) {
    std::vector<std::string> searched;
    if (auto v = env_set("LARP_STREAMLINE_DIR")) {
      searched.push_back(std::move(*v));
    } else {
      searched = usual_dirs();
    }
    return std::unexpected(MissingFile{kInterposer, std::move(searched)});
  }
  for (const std::string_view file : kPlugins) {
    if (!is_file(wpath::join(*found, file))) return std::unexpected(MissingFile{file, {*found}});
  }
  return std::move(*found);
}

void init() {
  Statics& st = statics();
  {
    std::lock_guard g(st.lock);
    if (st.init_done) return;
    st.init_done = true;
  }
  if (!backend_streamline()) return;
  if (auto done = load_and_init(); !done) {
    warn(std::format("Streamline frame generation (LARP_FG_BACKEND=streamline): {}; larp's own present stays",
                     done.error()));
    set_why_not(done.error());
  }
}

void* device_made(ID3D12Device* device) {
  if (!g_supported.load(std::memory_order_acquire)) return nullptr;
  const Luid made = calls().adapter_luid ? calls().adapter_luid(device) : Luid{};
  std::optional<Luid> checked;
  {
    Statics& st = statics();
    std::lock_guard g(st.lock);
    checked = st.checked_on;
  }
  if (auto why = detail::another_card(checked, made)) {
    g_supported.store(false, std::memory_order_release);
    warn(std::format("Streamline frame generation: {}; larp's own present stays", *why));
    set_why_not(std::move(*why));
    return nullptr;
  }
  const auto sl = sl_of();
  if (!sl) return nullptr;
  if (const i32 code = sl->set_d3d_device(device); code != 0) {
    warn(std::format("Streamline: slSetD3DDevice failed: {} ({}); frame generation through it stays off",
                     abi::result_name(code), code));
    return nullptr;
  }
  const auto function = [&](u32 feature, const char* name) -> void* {
    void* f = nullptr;
    const i32 code = sl->get_feature_function(feature, name, &f);
    if (code != 0 || f == nullptr) {
      warn(std::format("Streamline: no {} ({}, {})", name, abi::result_name(code), code));
      return nullptr;
    }
    return f;
  };
  Functions functions;
  functions.dlssg_set_options =
      reinterpret_cast<abi::SlDlssgSetOptions>(function(abi::kFeatureDlssG, "slDLSSGSetOptions"));
  functions.dlssg_get_state = reinterpret_cast<abi::SlDlssgGetState>(function(abi::kFeatureDlssG, "slDLSSGGetState"));
  functions.reflex_set_options =
      reinterpret_cast<abi::SlReflexSetOptions>(function(abi::kFeatureReflex, "slReflexSetOptions"));
  functions.reflex_sleep = reinterpret_cast<abi::SlReflexSleep>(function(abi::kFeatureReflex, "slReflexSleep"));
  functions.pcl_set_marker = reinterpret_cast<abi::SlPclSetMarker>(function(abi::kFeaturePcl, "slPCLSetMarker"));
  log_version(*sl, abi::kFeatureDlssG, "DLSS Frame Generation");
  log_version(*sl, abi::kFeatureReflex, "Reflex");
  const bool reflex = functions.reflex_set_options != nullptr && functions.reflex_sleep != nullptr &&
                      functions.pcl_set_marker != nullptr;
  const bool have = reflex && functions.dlssg_set_options != nullptr && functions.dlssg_get_state != nullptr;
  {
    Statics& st = statics();
    std::lock_guard g(st.lock);
    if (!st.functions) st.functions = functions;
  }
  g_reflex_ready.store(reflex, std::memory_order_release);
  void* queue = have ? proxied_queue(*sl, device) : nullptr;
  g_fg_ready.store(queue != nullptr, std::memory_order_release);
  if (queue == nullptr) warn("Streamline: DLSS Frame Generation stays off: the device hand-over did not complete");
  return queue;
}

std::optional<std::pair<void*, void*>> swap_chain_factory(void* factory) {
  if (!g_fg_ready.load(std::memory_order_acquire)) return std::nullopt;
  const auto sl = sl_of();
  if (!sl) return std::nullopt;
  void* queue = nullptr;
  {
    Statics& st = statics();
    std::lock_guard g(st.lock);
    if (!st.proxies) return std::nullopt;
    queue = st.proxies->queue;
  }
  if (calls().add_ref) calls().add_ref(queue);
  void* raw = factory;
  const i32 code = sl->upgrade_interface(&raw);
  if (code != 0 || raw == nullptr || raw == factory) {
    warn(std::format("Streamline: the DXGI factory was not upgraded: {} ({})", abi::result_name(code), code));
    g_fg_ready.store(false, std::memory_order_release);
    release(queue);
    return std::nullopt;
  }
  return std::pair{raw, queue};
}

void swap_chain_made(bool proxied, const WinError* error) {
  g_swap_chain_proxied.store(proxied, std::memory_order_release);
  if (proxied) {
    const u32 n = buffers();
    info(std::format(
        "Streamline: our swap chain is Streamline's proxy; DLSS Frame Generation runs on its presents buffers={}", n));
  } else {
    g_fg_ready.store(false, std::memory_order_release);
    warn(std::format("Streamline: the swap chain could not be made through the proxy; made as before, frame "
                     "generation off error={}",
                     error != nullptr ? host::error_text(*error) : std::string()));
  }
}

i32 reflex_set(u32 mode) {
  const auto functions = functions_of();
  if (!functions || functions->reflex_set_options == nullptr) return -1;
  abi::ReflexOptions options{};
  options.base = abi::BaseStructure::make(abi::kReflexOptions, 1);
  options.mode = mode;
  options.frame_limit_us = 0;
  options.use_markers_to_optimize = false;
  options.virtual_key = 0;
  options.id_thread = 0;
  return functions->reflex_set_options(&options);
}

i32 reflex_sleep(u64 frame) {
  const auto sl = sl_of();
  const auto functions = functions_of();
  if (!sl || !functions || functions->reflex_sleep == nullptr) return -1;
  const auto token = frame_token(*sl, detail::index(frame));
  if (!token) return -1;
  return functions->reflex_sleep(*token);
}

i32 pcl_marker(u64 frame, u32 kind) {
  const auto sl = sl_of();
  const auto functions = functions_of();
  if (!sl || !functions || functions->pcl_set_marker == nullptr) return -1;
  const auto token = frame_token(*sl, detail::index(frame));
  if (!token) return -1;
  return functions->pcl_set_marker(kind, *token);
}

namespace detail {

std::optional<usize> first_tried(const std::vector<std::optional<AdapterDesc>>& listed) {
  for (usize i = 0; i < listed.size(); ++i) {
    if (!listed[i] || (listed[i]->flags & kAdapterFlagSoftware) == 0) return i;
  }
  return std::nullopt;
}

std::optional<std::string> another_card(std::optional<Luid> checked, Luid made) {
  if (!checked) return std::nullopt;
  if (*checked != made) return std::string("the device was made on a different card from the one checked");
  return std::nullopt;
}

std::vector<std::string> plugin_search_paths(const std::string& streamline_dir,
                                             const std::optional<std::string>& dlss_dir) {
  const std::string primary = absolute(streamline_dir).value_or(streamline_dir);
  std::vector<std::string> dirs{primary};
  if (dlss_dir) {
    const std::string secondary = absolute(*dlss_dir).value_or(*dlss_dir);
    if (!same_path(primary, secondary)) dirs.push_back(secondary);
  }
  return dirs;
}

bool same_path(const std::string& a, const std::string& b) {
  // Both asked, as the Rust's tuple does.
  const auto ca = canonicalize(a);
  const auto cb = canonicalize(b);
  if (ca && cb) return wpath::same(*ca, *cb);
  const auto norm = [](const std::string& p) {
    std::string t = wpath::display(p);
    while (!t.empty() && (t.back() == '\\' || t.back() == '/')) t.pop_back();
    for (char& c : t) {
      if (c == '/') c = '\\';
      if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
    }
    return t;
  };
  return norm(a) == norm(b);
}

void log_message(u32 kind, const char* message) {
  if (message == nullptr) return;
  const std::string lossy = host::detail::utf8_lossy(std::string_view(message));
  const std::string text(trim_end(lossy));
  // (Every plugin in the folder that was not asked for says so.)
  if (text.find("since it is was not requested by the host") != std::string::npos) return;
  if (kind == abi::kLogError || kind == abi::kLogWarn) {
    // A bound: Streamline repeats itself every frame when unhappy.
    const u64 n = g_log_said.fetch_add(1, std::memory_order_relaxed);
    if (n < 200 || n % 1000 == 0) say(kind == abi::kLogError ? 3 : 2, "streamline", text);
  } else {
    say(0, "streamline", text);
  }
}

std::optional<PresentApi> present_api() {
  const auto sl = sl_of();
  const auto functions = functions_of();
  if (!sl || !functions) return std::nullopt;
  return PresentApi{sl->get_new_frame_token, sl->set_constants, sl->set_tag_for_frame, functions->dlssg_set_options,
                    functions->dlssg_get_state};
}

std::optional<std::string> why_not_text() {
  Statics& st = statics();
  std::lock_guard g(st.lock);
  return st.why_not;
}

void reset_for_tests() {
  reset_present_for_tests();
  Statics& st = statics();
  {
    std::lock_guard g(st.lock);
    st.backend_on.reset();
    st.buffers.reset();
    st.init_done = false;
    st.sl.reset();
    st.functions.reset();
    st.why_not.reset();
    st.checked_on.reset();
    st.proxies.reset();
  }
  g_preferred = false;
  g_supported = false;
  g_fg_ready = false;
  g_reflex_ready = false;
  g_swap_chain_proxied = false;
  g_log_said = 0;
}

}  // namespace detail

}  // namespace larp::gpu::slfg
