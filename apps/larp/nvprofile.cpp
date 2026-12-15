#include "nvprofile.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <format>
#include <memory>
#include <utility>

#include <windows.h>

namespace larp::app::nvprofile {

namespace {

std::unexpected<std::string> fail(std::string text) { return std::unexpected<std::string>(std::move(text)); }

// `text` (UTF-8) as a whole NvAPI_UnicodeString: at most 2047 units of it,
// the rest zero.
void unicode(std::string_view text, Unicode& out) {
  std::memset(out, 0, sizeof(Unicode));
  if (text.empty()) return;
  const int len = static_cast<int>(std::min<usize>(text.size(), 4 * kUnicodeLen));
  std::wstring wide(static_cast<usize>(len), L'\0');
  const int n = MultiByteToWideChar(CP_UTF8, 0, text.data(), len, wide.data(), len);
  if (n <= 0) return;
  std::memcpy(out, wide.data(), std::min<usize>(static_cast<usize>(n), kUnicodeLen - 1) * sizeof(char16_t));
}

// One on the heap.
struct Text {
  Unicode units;
};

// The text of an NvAPI_UnicodeString up to its first zero, as UTF-8.
std::string from_unicode(const Unicode& text) {
  usize len = 0;
  while (len < kUnicodeLen && text[len] != 0) ++len;
  if (len == 0) return {};
  const wchar_t* const wide = reinterpret_cast<const wchar_t*>(text);
  const int n = WideCharToMultiByte(CP_UTF8, 0, wide, static_cast<int>(len), nullptr, 0, nullptr, nullptr);
  std::string out(n > 0 ? static_cast<usize>(n) : 0, '\0');
  if (n > 0) WideCharToMultiByte(CP_UTF8, 0, wide, static_cast<int>(len), out.data(), n, nullptr, nullptr);
  return out;
}

// A structure of the driver's, all zero but its version; on the heap, as
// each is some kilobytes.
template <class T>
std::unique_ptr<T> zeroed() {
  auto out = std::make_unique<T>();
  out->version = version_of<T>();
  return out;
}

constexpr char lower(char c) noexcept { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + ('a' - 'A')) : c; }

bool equals_ignore_ascii_case(std::string_view a, std::string_view b) noexcept {
  return a.size() == b.size() &&
         std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) { return lower(x) == lower(y); });
}

// A session of the driver's settings, loaded; given back when this goes.
class Drs {
 public:
  explicit Drs(const Api& api) noexcept : api_(api) {}
  Drs(const Drs&) = delete;
  Drs& operator=(const Drs&) = delete;
  ~Drs() {
    if (session_ != nullptr) api_.destroy_session(session_);
  }

  std::expected<void, std::string> open() {
    Session session = nullptr;
    if (const i32 code = api_.create_session(&session); code != kOk)
      return fail(std::format("NvAPI_DRS_CreateSession failed ({})", code));
    session_ = session;
    if (const i32 code = api_.load_settings(session_); code != kOk)
      return fail(std::format("NvAPI_DRS_LoadSettings failed ({})", code));
    return {};
  }

  // The profile of that name; none when the driver has none.
  std::expected<std::optional<Handle>, std::string> find_profile(std::string_view name) {
    const auto wide = std::make_unique<Text>();
    unicode(name, wide->units);
    Handle handle = nullptr;
    const i32 code = api_.find_profile(session_, wide->units, &handle);
    if (code == kOk) return std::optional<Handle>(handle);
    if (code == kProfileNotFound) return std::optional<Handle>();
    return fail(std::format("NvAPI_DRS_FindProfileByName failed ({})", code));
  }

  // Only an explicit status request needs the driver's application name.
  std::expected<Handle, std::string> application(std::string_view exe, std::string* matched = nullptr) {
    const auto wide = std::make_unique<Text>();
    unicode(exe, wide->units);
    Handle handle = nullptr;
    const auto app = zeroed<Application>();
    const i32 code = api_.find_application(session_, wide->units, &handle, app.get());
    if (code == kExecutableNotFound) return nullptr;
    if (code != kOk) return fail(std::format("NvAPI_DRS_FindApplicationByName({}) failed ({})", exe, code));
    if (!handle) return fail("NvAPI_DRS_FindApplicationByName returned no profile handle");
    if (matched) *matched = from_unicode(app->app_name);
    return handle;
  }

  struct Found {
    Handle profile;
    std::string name;
  };
  // Installation still identifies our profile by its name.
  std::expected<std::optional<Found>, std::string> profile_of(std::string_view exe) {
    const auto handle = application(exe);
    if (!handle) return fail(handle.error());
    if (!*handle) return std::optional<Found>();
    auto name = profile_name(*handle);
    if (!name) return fail(std::move(name.error()));
    return std::optional<Found>(Found{*handle, std::move(*name)});
  }

  std::expected<std::string, std::string> profile_name(Handle profile) {
    const auto info = zeroed<Profile>();
    if (const i32 code = api_.get_profile_info(session_, profile, info.get()); code != kOk)
      return fail(std::format("NvAPI_DRS_GetProfileInfo failed ({})", code));
    return from_unicode(info->name);
  }

  // The shader heap's size in the profile, bytes; none when it is not set there.
  std::expected<std::optional<u32>, std::string> heap(Handle profile) {
    const auto setting = zeroed<Setting>();
    const i32 code = api_.get_setting(session_, profile, kShaderHeapSetting, setting.get());
    if (code == kSettingNotFound) return std::optional<u32>();
    if (code != kOk) return fail(std::format("NvAPI_DRS_GetSetting failed ({})", code));
    u32 bytes = 0;
    std::memcpy(&bytes, setting->current, sizeof bytes);
    return std::optional<u32>(bytes);
  }

  std::expected<void, std::string> set_heap(Handle profile, u32 bytes) {
    const auto setting = zeroed<Setting>();
    setting->id = kShaderHeapSetting;
    setting->kind = 0;  // NVDRS_DWORD_TYPE
    std::memcpy(setting->current, &bytes, sizeof bytes);
    if (const i32 code = api_.set_setting(session_, profile, setting.get()); code != kOk)
      return fail(write_failed("NvAPI_DRS_SetSetting", code));
    return {};
  }

  std::expected<Handle, std::string> create_profile(std::string_view name) {
    const auto info = zeroed<Profile>();
    unicode(name, info->name);
    Handle handle = nullptr;
    if (const i32 code = api_.create_profile(session_, info.get(), &handle); code != kOk)
      return fail(write_failed("NvAPI_DRS_CreateProfile", code));
    return handle;
  }

  std::expected<void, std::string> add_app(Handle profile, std::string_view exe) {
    const auto app = zeroed<Application>();
    unicode(exe, app->app_name);
    unicode(exe, app->friendly_name);
    if (const i32 code = api_.create_application(session_, profile, app.get()); code != kOk)
      return fail(write_failed(std::format("NvAPI_DRS_CreateApplication({})", exe), code));
    return {};
  }

  std::expected<void, std::string> delete_profile(Handle profile) {
    if (const i32 code = api_.delete_profile(session_, profile); code != kOk)
      return fail(write_failed("NvAPI_DRS_DeleteProfile", code));
    return {};
  }

  std::expected<void, std::string> save() {
    if (const i32 code = api_.save_settings(session_); code != kOk)
      return fail(write_failed("NvAPI_DRS_SaveSettings", code));
    return {};
  }

 private:
  const Api& api_;
  Session session_ = nullptr;
};

std::string describe(std::optional<u32> bytes) {
  if (!bytes) return "not set (the driver's 512 MiB)";
  return std::format("{} MiB (0x{:08X})", *bytes >> 20, *bytes);
}

bool has_exe_suffix(std::string_view name) {
  return name.size() >= 4 && equals_ignore_ascii_case(name.substr(name.size() - 4), ".exe");
}

// Removing a verbatim prefix must not turn a file into a DOS device or change any path component.
bool stable_component(std::string_view part) {
  if (part.empty() || part.ends_with(' ') || part.ends_with('.') ||
      part.find_first_of("<>:\"|?*") != std::string_view::npos ||
      std::any_of(part.begin(), part.end(), [](unsigned char c) { return c < 32; }))
    return false;
  auto stem = part.substr(0, part.find('.'));
  while (stem.ends_with(' ')) stem.remove_suffix(1);
  for (const auto device : {"CON", "CONIN$", "CONOUT$", "NUL", "PRN", "AUX"})
    if (equals_ignore_ascii_case(stem, device)) return false;
  if (equals_ignore_ascii_case(stem.substr(0, 3), "COM") || equals_ignore_ascii_case(stem.substr(0, 3), "LPT")) {
    const auto number = stem.substr(3);
    if ((number.size() == 1 && number.front() >= '1' && number.front() <= '9') ||
        number == "\xC2\xB9" || number == "\xC2\xB2" || number == "\xC2\xB3")
      return false;
  }
  return true;
}

// Read the path first, including its heap. A secondary search by name can fail or select a different
// profile. It affects only whether --mb is safe to suggest. Keep driver strings out of startup logs.
std::expected<StartHeap, std::string> read_heap(Drs& drs, std::string_view key, std::string* status) {
  std::string matched;
  const auto effective = drs.application(key, status ? &matched : nullptr);
  if (!effective) return fail(effective.error());
  std::optional<u32> mb;
  if (*effective) {
    const auto bytes = drs.heap(*effective);
    if (!bytes) return fail(bytes.error());
    if (*bytes) mb = **bytes >> 20;
    if (status) {
      const auto name = drs.profile_name(*effective);
      if (!name) return fail(name.error());
      *status += std::format("{}: profile \"{}\", matched application \"{}\", shader heap {}\n", key, *name,
                             matched, describe(*bytes));
    }
  } else if (status) {
    *status += std::format("{}: in no profile, shader heap not set (the driver's 512 MiB)\n", key);
  }
  bool same = true;
  if (const usize slash = key.rfind('\\'); slash != std::string_view::npos) {
    const auto file = key.substr(slash + 1);
    // exe_names trims blanks and adds .exe. Do not advise a write to a changed name.
    same = false;
    if (has_exe_suffix(file) && !file.starts_with(' ')) {
      const auto bare = drs.application(file);
      same = bare && *bare == *effective;
    }
  }
  return StartHeap{HeapRead(mb), same};
}

}  // namespace

std::string write_failed(std::string_view call, i32 code) {
  if (code == kInvalidUserPrivilege)
    return std::format("{}: the driver refused the change ({}): run this from an administrator prompt (right-click "
                       "Terminal or PowerShell, Run as administrator)",
                       call, code);
  return std::format("{} failed ({})", call, code);
}

std::vector<std::string> exe_names(std::optional<std::string_view> own, std::span<const std::string> extra) {
  std::vector<std::string> names;
  const auto add = [&names](std::string_view name) {
    if (const usize slash = name.find_last_of("\\/"); slash != std::string_view::npos) name.remove_prefix(slash + 1);
    const auto blank = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
    while (!name.empty() && blank(name.front())) name.remove_prefix(1);
    while (!name.empty() && blank(name.back())) name.remove_suffix(1);
    if (name.empty()) return;
    std::string full(name);
    if (full.size() < 4 || !equals_ignore_ascii_case(std::string_view(full).substr(full.size() - 4), ".exe"))
      full += ".exe";
    for (const std::string& have : names)
      if (equals_ignore_ascii_case(have, full)) return;
    names.push_back(std::move(full));
  };
  add("larp.exe");
  if (own) add(*own);
  for (const std::string& name : extra) add(name);
  return names;
}

std::string own_name() {
  std::wstring exe(32768, L'\0');
  const DWORD n = GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
  if (n == 0 || n >= exe.size()) return "larp.exe";
  exe.resize(n);
  if (const usize slash = exe.find_last_of(L"\\/"); slash != std::wstring::npos) exe.erase(0, slash + 1);
  const int len = WideCharToMultiByte(CP_UTF8, 0, exe.data(), static_cast<int>(exe.size()), nullptr, 0, nullptr, nullptr);
  if (len <= 0) return "larp.exe";
  std::string out(static_cast<usize>(len), '\0');
  WideCharToMultiByte(CP_UTF8, 0, exe.data(), static_cast<int>(exe.size()), out.data(), len, nullptr, nullptr);
  return out;
}

std::expected<std::string, std::string> lookup_name(std::string_view exe) {
  if (exe.empty() || exe.size() > 4 * kUnicodeLen + 8 || exe.find('\0') != std::string_view::npos)
    return fail("invalid or oversized driver lookup key");
  std::string key(exe);
  std::replace(key.begin(), key.end(), '/', '\\');
  const bool verbatim = key.starts_with("\\\\?\\");
  if (verbatim) {
    if (exe.find('/') != std::string_view::npos) return fail("invalid separator in verbatim path");
    if (equals_ignore_ascii_case(std::string_view(key).substr(4, 4), "UNC\\")) {
      key.replace(0, 8, "\\\\");
    } else {
      key.erase(0, 4);
      if (key.starts_with("\\\\")) return fail("invalid verbatim path");
    }
  }
  const bool drive = key.size() >= 3 && lower(key[0]) >= 'a' && lower(key[0]) <= 'z' &&
                     key[1] == ':' && key[2] == '\\';
  const bool unc = key.starts_with("\\\\");
  const bool bare = !drive && !unc;
  if (bare && (verbatim || key.find_first_of("\\:") != std::string::npos))
    return fail("use a full DOS or UNC path or a bare executable name");

  usize parts = 0;
  for (usize begin = drive ? 3 : unc ? 2 : 0;;) {
    const usize end = key.find('\\', begin);
    if (!stable_component(std::string_view(key).substr(begin, end - begin)))
      return fail("invalid or unstable executable path component");
    ++parts;
    if (end == std::string::npos) break;
    begin = end + 1;
  }
  if (unc && parts < 3) return fail("a UNC path must include a server, share and executable");
  if (bare && !has_exe_suffix(key)) key += ".exe";
  const int units = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, key.data(), static_cast<int>(key.size()),
                                        nullptr, 0);
  if (units <= 0) return fail("executable name is not valid UTF-8");
  if (static_cast<usize>(units) >= kUnicodeLen)
    return fail(std::format("executable name does not fit the driver's {}-unit NUL-terminated string", kUnicodeLen));
  return key;
}

std::expected<std::string, std::string> own_path() {
  std::wstring exe(32768, L'\0');
  const DWORD n = GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
  if (n == 0 || n >= exe.size()) return fail("this program's path cannot be told");
  const int len = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, exe.data(), static_cast<int>(n), nullptr, 0,
                                      nullptr, nullptr);
  if (len <= 0) return fail("executable path is not valid Unicode");
  std::string out(static_cast<usize>(len), '\0');
  if (WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, exe.data(), static_cast<int>(n), out.data(), len, nullptr,
                          nullptr) != len || out.find_first_of("\\/") == std::string::npos)
    return fail("this program's full path is unavailable");
  return lookup_name(out);
}

std::expected<std::vector<std::string>, std::string> status_names(std::string_view own,
                                                                  std::span<const std::string> extra) {
  std::vector<std::string> names;
  auto first = lookup_name(own);
  if (!first) return fail(std::move(first.error()));
  names.push_back(std::move(*first));
  for (const std::string& exe : extra) {
    auto name = lookup_name(exe);
    if (!name) return fail(std::move(name.error()));
    if (std::none_of(names.begin(), names.end(),
                     [&](const std::string& have) { return equals_ignore_ascii_case(have, *name); }))
      names.push_back(std::move(*name));
  }
  return names;
}

std::expected<void, std::string> status(const Api& api, std::string_view own, std::span<const std::string> extra,
                                        std::string& out, std::string& warn) {
  const auto names = status_names(own, extra);
  if (!names) return fail(names.error());
  Drs drs(api);
  if (auto ok = drs.open(); !ok) return ok;
  for (const std::string& key : *names) {
    const auto heap = read_heap(drs, key, &out);
    if (!heap) return fail(heap.error());
    if (!heap->same_profile)
      warn += std::format("{}: the file name used by --mb could not be matched to the same profile.\n", key);
  }
  return {};
}

std::expected<void, std::string> install(const Api& api, u32 mb, std::span<const std::string> exes, std::string& out) {
  if (std::find(kSizesMb.begin(), kSizesMb.end(), mb) == kSizesMb.end())
    return fail(std::format("--mb {}: use 1024 or 2048", mb));
  const u32 bytes = mb << 20;
  Drs drs(api);
  if (auto ok = drs.open(); !ok) return ok;
  const auto existing = drs.find_profile(kProfile);
  if (!existing) return fail(existing.error());
  Handle ours = nullptr;
  if (*existing) {
    ours = **existing;
  } else {
    const auto made = drs.create_profile(kProfile);
    if (!made) return fail(made.error());
    ours = *made;
  }
  if (auto ok = drs.set_heap(ours, bytes); !ok) return ok;
  for (const std::string& exe : exes) {
    const auto found = drs.profile_of(exe);
    if (!found) return fail(found.error());
    if (!*found) {
      if (auto ok = drs.add_app(ours, exe); !ok) return ok;
      out += std::format("{}: added to \"{}\"\n", exe, kProfile);
    } else if ((*found)->name == kProfile) {
      // Ours by its name: the driver need not give one profile the same handle twice.
      out += std::format("{}: already in \"{}\"\n", exe, kProfile);
    } else {
      if (auto ok = drs.set_heap((*found)->profile, bytes); !ok) return ok;
      out += std::format("{}: is in the profile \"{}\"; the shader heap is set there (remove will not undo that one)\n",
                         exe, (*found)->name);
    }
  }
  if (auto ok = drs.save(); !ok) return ok;
  out += std::format("shader heap set to {} MiB. Start the game again for it to apply; `larp nv-profile --remove` "
                     "takes it away.\n",
                     mb);
  return {};
}

std::expected<void, std::string> remove(const Api& api, std::string& out) {
  Drs drs(api);
  if (auto ok = drs.open(); !ok) return ok;
  const auto ours = drs.find_profile(kProfile);
  if (!ours) return fail(ours.error());
  if (!*ours) {
    out += std::format("there is no profile \"{}\": nothing to remove\n", kProfile);
    return {};
  }
  if (auto ok = drs.delete_profile(**ours); !ok) return ok;
  if (auto ok = drs.save(); !ok) return ok;
  out += std::format("removed the profile \"{}\"; the driver's own settings apply again\n", kProfile);
  return {};
}

std::expected<Api, std::string> load_driver() {
  const HMODULE module = LoadLibraryExW(L"nvapi64.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return fail("nvapi64.dll is not on this PC: no NVIDIA driver, nothing to do");
  using Query = void* (*)(u32 id);
  const Query query = reinterpret_cast<Query>(reinterpret_cast<void*>(GetProcAddress(module, "nvapi_QueryInterface")));
  if (query == nullptr) return fail("nvapi64.dll has no nvapi_QueryInterface");
  std::optional<std::string> missing;
  // Function IDs of NVIDIA's nvapi_interface.h.
  const auto get = [&](u32 id, std::string_view what) -> void* {
    void* const f = query(id);
    if (f == nullptr && !missing) missing = std::format("this NVIDIA driver does not give {}", what);
    return f;
  };
  using Initialize = i32 (*)();
  const Initialize initialize = reinterpret_cast<Initialize>(get(0x0150'E828, "NvAPI_Initialize"));
  if (missing) return fail(std::move(*missing));
  if (const i32 code = initialize(); code != kOk)
    return fail(std::format("NvAPI_Initialize failed ({}): no NVIDIA card in use?", code));
  Api api;
  const auto take = [&](auto& slot, u32 id, std::string_view what) {
    slot = reinterpret_cast<std::remove_reference_t<decltype(slot)>>(get(id, what));
  };
  take(api.create_session, 0x0694'D52E, "NvAPI_DRS_CreateSession");
  take(api.destroy_session, 0xDAD9'CFF8, "NvAPI_DRS_DestroySession");
  take(api.load_settings, 0x375D'BD6B, "NvAPI_DRS_LoadSettings");
  take(api.save_settings, 0xFCBC'7E14, "NvAPI_DRS_SaveSettings");
  take(api.find_profile, 0x7E4A'9A0B, "NvAPI_DRS_FindProfileByName");
  take(api.create_profile, 0xCC17'6068, "NvAPI_DRS_CreateProfile");
  take(api.delete_profile, 0x1709'3206, "NvAPI_DRS_DeleteProfile");
  take(api.create_application, 0x4347'A9DE, "NvAPI_DRS_CreateApplication");
  take(api.find_application, 0xEEE5'66B2, "NvAPI_DRS_FindApplicationByName");
  take(api.set_setting, 0x577D'D202, "NvAPI_DRS_SetSetting");
  take(api.get_setting, 0x73BF'8338, "NvAPI_DRS_GetSetting");
  take(api.get_profile_info, 0x61CD'6FD6, "NvAPI_DRS_GetProfileInfo");
  if (missing) return fail(std::move(*missing));
  return api;
}

StartHeap startup_heap(const Api& api, const std::expected<std::string, std::string>& own, std::string& out,
                       std::string& warn) {
  const auto unknown = [&]() {
    warn += "nvidia         effective shader heap unknown\n";
    return StartHeap{};
  };
  if (!own) return unknown();
  const auto key = lookup_name(*own);
  if (!key || key->find('\\') == std::string::npos) return unknown();
  Drs drs(api);
  if (!drs.open()) return {};
  const auto heap = read_heap(drs, *key, nullptr);
  if (!heap) return unknown();
  if (const auto line = heap_line(heap->read)) out += std::format("nvidia         {}\n", *line);
  if (!heap->same_profile)
    warn += "nvidia         the path and file name could not be matched to the same profile.\n";
  return *heap;
}

std::optional<std::string> heap_line(HeapRead read) {
  if (!read) return std::nullopt;
  if (!*read) return std::string("shader heap: 512 MiB, the driver's default");
  return std::format("shader heap: {} MiB, from the driver profile", **read);
}

std::string heap_advice(HeapRead read, std::optional<std::string_view> no_advisor) {
  if (no_advisor) {
    std::string_view value = *no_advisor;
    const auto blank = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
    while (!value.empty() && blank(value.front())) value.remove_prefix(1);
    while (!value.empty() && blank(value.back())) value.remove_suffix(1);
    if (value == "1") return {};
  }
  if (!read || (*read && **read >= 1024)) return {};
  const auto size = *read ? std::format("{} MiB", **read) : std::string("default 512 MiB");
  return std::format("[advisor] NVIDIA shader heap is at {} (can cause 0x887A0005 Device Lost crashes).\n"
                     "[advisor] From an Administrator PowerShell run larp.exe nv-profile --mb 2048\n", size);
}

StartHeap read_at_start(const std::expected<std::string, std::string>& own) {
  const auto api = load_driver();
  if (!api) return {};
  std::string out, warn;
  const auto heap = startup_heap(*api, own, out, warn);
  std::fputs(out.c_str(), stdout);
  std::fflush(stdout);
  std::fputs(warn.c_str(), stderr);
  return heap;
}

std::string heap_advice(const StartHeap& heap, std::optional<std::string_view> no_advisor) {
  return heap.same_profile ? heap_advice(heap.read, no_advisor) : std::string{};
}

void advise_at_start(const StartHeap& heap) {
  char value[16] = {};
  const DWORD n = GetEnvironmentVariableA("LARP_NO_ADVISOR", value, sizeof value);
  // A longer value is not `1`.
  const std::string advice =
      heap_advice(heap, n == 0 ? std::nullopt
                               : std::optional<std::string_view>(n < sizeof value ? std::string_view(value, n) : "long"));
  std::fputs(advice.c_str(), stderr);
}

int run(const NvProfileArgs& args) {
  const std::expected<Api, std::string> api = load_driver();
  std::string out, warn;
  std::expected<void, std::string> done;
  if (!api) {
    done = fail(api.error());
  } else if (args.remove) {
    done = remove(*api, out);
  } else if (args.mb) {
    // Written by bare name, as before: the driver's profiles name applications so.
    done = install(*api, *args.mb, exe_names(own_name(), args.exes), out);
  } else {
    const auto own = own_path();
    done = own ? status(*api, *own, args.exes, out, warn) : fail(own.error());
  }
  std::fputs(out.c_str(), stdout);
  std::fputs(warn.c_str(), stderr);
  if (!done) {
    std::fprintf(stderr, "Error: %s\n", done.error().c_str());
    return 1;
  }
  return 0;
}

}  // namespace larp::app::nvprofile
