// larp_gpu aftermath.rs: NVIDIA's Aftermath crash dumps (see aftermath.h).
#include "larp/gpu/aftermath.h"

#include <windows.h>
#include <d3d12.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_report.h"

namespace larp::gpu::aftermath {
namespace {

constexpr std::string_view kModule = "larp_gpu::aftermath";

// GFSDK_Aftermath_Version_API: the library refuses another.
constexpr u32 kApi = 0x21B;
constexpr wchar_t kDll[] = L"GFSDK_Aftermath_Lib.x64.dll";

// GFSDK_Aftermath_GpuCrashDumpWatchedApiFlags_DX,
// GFSDK_Aftermath_GpuCrashDumpFeatureFlags_DeferDebugInfoCallbacks,
// EnableResourceTracking | GenerateShaderDebugInfo.
constexpr u32 kWatchedApis = 0x1;
constexpr u32 kDeferDebugInfo = 0x1;
constexpr u32 kFeatures = 0x2 | 0x8;
// ALL_INFO without SHADER_MAPPING_INFO.
constexpr u32 kDecode = 0x3FFF & ~0x100u;
constexpr u32 kKeyApplication = 0x1;

constexpr u32 kNotStarted = 0;
constexpr u32 kCollectingFailed = 2;
constexpr u32 kFinished = 4;
constexpr u32 kUnknown = 5;

// How long after a dump the run is ended if nothing else ended it.
constexpr u64 kEndS = 15;

using DataCb = void (*)(const void*, u32, void*);
using AddDescription = void (*)(u32, const char*);
using DescriptionCb = void (*)(AddDescription, void*);
using Initialize = u32 (*)(u32, u32, void*);
using Status = u32 (*)(u32*);
using Identifier = u32 (*)(u32, const void*, u32, std::array<u64, 2>*);
using CreateDecoder = u32 (*)(u32, const void*, u32, void**);
using DestroyDecoder = u32 (*)(void*);
using GenerateJson = u32 (*)(void*, u32, u32, const void*, const void*, const void*, void*, u32*);
using GetJson = u32 (*)(void*, u32, char*);

struct Lib {
  std::filesystem::path folder;
  Initialize initialize = nullptr;
  Status status = nullptr;
  Identifier identifier = nullptr;
  CreateDecoder create_decoder = nullptr;
  DestroyDecoder destroy_decoder = nullptr;
  GenerateJson generate_json = nullptr;
  GetJson get_json = nullptr;
};

std::mutex g_mutex;
std::optional<std::filesystem::path> g_folder;
bool g_folder_read = false;
std::optional<Lib> g_lib;

void say(Level level, std::string text) { log_text(level, kModule, text); }

// A path as the Rust's `display()` prints it: lossy UTF-8, never throwing.
std::string path_text(const std::filesystem::path& path) {
  const std::wstring wide = path.wstring();
  if (wide.empty()) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0, nullptr, nullptr);
  if (n <= 0) return {};
  std::string out(static_cast<usize>(n), '\0');
  WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), out.data(), n, nullptr, nullptr);
  return out;
}

// A Win32 error as the Rust's `io::Error` prints it.
std::string os_error_text(DWORD error) {
  return std::format("{} (os error {})", std::system_category().message(static_cast<int>(error)), error);
}

// The error an iostream left in errno, in words.
std::string file_error_text() {
  const int error = errno;
  return error != 0 ? std::strerror(error) : std::string("the stream failed");
}

std::optional<std::filesystem::path> folder() {
  const std::lock_guard lock(g_mutex);
  if (!g_folder_read) {
    g_folder_read = true;
    const auto raw = []() -> std::optional<std::wstring> {
      std::wstring wide(64, L'\0');
      for (;;) {
        const DWORD n = GetEnvironmentVariableW(L"LARP_AFTERMATH", wide.data(), static_cast<DWORD>(wide.size()));
        if (n == 0) return std::nullopt;
        if (n < wide.size()) {
          wide.resize(n);
          return wide;
        }
        wide.resize(n);
      }
    }();
    if (!raw || raw->empty()) return std::nullopt;
    const host::CreateCalls& calls = host::create_calls();
    if (calls.on_wine != nullptr && calls.on_wine()) {
      say(Level::Warn, "Aftermath (LARP_AFTERMATH): not under Wine; off");
      return std::nullopt;
    }
    g_folder = std::filesystem::path(*raw);
  }
  return g_folder;
}

// The dump decoded as JSON, or why not.
std::optional<std::string> json(const Lib& lib, const void* dump, u32 size, std::string* why) {
  void* decoder = nullptr;
  u32 result = lib.create_decoder(kApi, dump, size, &decoder);
  if (!detail::ok(result)) {
    *why = detail::said(result);
    return std::nullopt;
  }
  u32 length = 0;
  result = lib.generate_json(decoder, kDecode, 0, nullptr, nullptr, nullptr, nullptr, &length);
  std::string text(length, '\0');
  if (detail::ok(result) && length > 0) result = lib.get_json(decoder, length, text.data());
  if (lib.destroy_decoder != nullptr) lib.destroy_decoder(decoder);
  if (!detail::ok(result)) {
    *why = detail::said(result);
    return std::nullopt;
  }
  while (!text.empty() && text.back() == '\0') text.pop_back();
  return text;
}

// The driver's dump of a fault, on a thread of the driver's: written to the
// folder, and decoded beside it.
void on_dump(const void* dump, u32 size, void*) {
  if (dump == nullptr) return;
  std::optional<Lib> lib;
  {
    const std::lock_guard lock(g_mutex);
    lib = g_lib;
  }
  if (!lib) return;
  const std::filesystem::path path =
      lib->folder / std::format("larp-{}-{}.nv-gpudmp", GetCurrentProcessId(), detail::stamp());
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (out) out.write(static_cast<const char*>(dump), static_cast<std::streamsize>(size));
    if (out && out.flush()) {
      say(Level::Error,
          std::format("Aftermath: the card driver's dump of a fault path={} bytes={}", path_text(path), size));
    } else {
      say(Level::Error,
          std::format("Aftermath: the dump could not be written path={} error={}", path_text(path), file_error_text()));
    }
  }
  std::string why;
  if (const auto text = json(*lib, dump, size, &why)) {
    std::filesystem::path decoded = path;
    decoded.replace_extension(".json");
    std::ofstream out(decoded, std::ios::binary | std::ios::trunc);
    if (out) out.write(text->data(), static_cast<std::streamsize>(text->size()));
    if (out && out.flush()) {
      say(Level::Error, std::format("Aftermath: the dump decoded path={}", path_text(decoded)));
    } else {
      say(Level::Error, std::format("Aftermath: the decoded dump could not be written path={} error={}",
                                    path_text(decoded), file_error_text()));
    }
  } else {
    say(Level::Error, std::format("Aftermath: the dump was not decoded: {}", why));
  }
  std::thread([] {
    std::this_thread::sleep_for(std::chrono::seconds(kEndS));
    host::fail(std::format("the card driver wrote a fault's dump (Aftermath) {} s ago and the run did not end", kEndS));
  }).detach();
}

// The driver's line tables of one shader in a dump.
void on_debug_info(const void* data, u32 size, void*) {
  if (data == nullptr) return;
  std::optional<Lib> lib;
  {
    const std::lock_guard lock(g_mutex);
    lib = g_lib;
  }
  if (!lib || lib->identifier == nullptr) return;
  std::array<u64, 2> id{};
  const u32 result = lib->identifier(kApi, data, size, &id);
  if (!detail::ok(result)) {
    say(Level::Error, std::format("Aftermath: a shader's debug information has no identifier: {}", detail::said(result)));
    return;
  }
  const std::filesystem::path path =
      lib->folder / std::format("shader-{:016x}-{:016x}.nvdbg", id[0], id[1]);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (out) out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
  if (!out || !out.flush()) {
    say(Level::Error, std::format("Aftermath: a shader's debug information could not be written path={} error={}",
                                  path_text(path), file_error_text()));
  }
}

// What the dump says of the program that made it.
void on_description(AddDescription add, void*) {
  if (add != nullptr) add(kKeyApplication, "larp");
}

}  // namespace

namespace detail {

bool ok(u32 result) noexcept { return (result & 0xFFF0'0000u) != 0xBAD0'0000u; }

std::string said(u32 result) {
  const char* name = nullptr;
  switch (result) {
    case 0xBAD0'0001u: name = "the library is of another API version"; break;
    case 0xBAD0'0003u: name = "not an NVIDIA card"; break;
    case 0xBAD0'0007u: name = "the driver's NvAPI is too old"; break;
    case 0xBAD0'0009u: name = "already initialised"; break;
    case 0xBAD0'000Bu: name = "the driver failed to initialise it"; break;
    case 0xBAD0'000Cu: name = "the driver is too old"; break;
    case 0xBAD0'0014u: name = "this D3D12 runtime is not supported"; break;
    case 0xBAD0'0015u: name = "a tool that intercepts D3D12 is in the process (PIX)"; break;
    case 0xBAD0'0016u:
      name = "forced off for this user (registry, NVIDIA Corporation\\Nsight Aftermath\\ForceOff)";
      break;
    default: break;
  }
  return name != nullptr ? std::format("{} (result {:#x})", name, result) : std::format("result {:#x}", result);
}

std::string stamp() {
  SYSTEMTIME t{};
  GetLocalTime(&t);
  return std::format("{:04}{:02}{:02}_{:02}{:02}{:02}", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
}

std::string folder_text() {
  const std::lock_guard lock(g_mutex);
  return g_folder ? g_folder->string() : std::string();
}

void reset() {
  const std::lock_guard lock(g_mutex);
  g_folder.reset();
  g_folder_read = false;
  g_lib.reset();
}

}  // namespace detail

bool wanted() { return folder().has_value(); }

void enable() {
  auto dir = folder();
  if (!dir) return;
  std::error_code error;
  std::filesystem::create_directories(*dir, error);
  if (error) {
    say(Level::Warn, std::format("Aftermath: the dumps' folder cannot be made; off folder={} error={}",
                                 path_text(*dir), error.message()));
    return;
  }
  std::filesystem::path path(kDll);
  if (const auto env = []() -> std::optional<std::wstring> {
        std::wstring wide(64, L'\0');
        for (;;) {
          const DWORD n = GetEnvironmentVariableW(L"LARP_AFTERMATH_PATH", wide.data(), static_cast<DWORD>(wide.size()));
          if (n == 0) return std::nullopt;
          if (n < wide.size()) {
            wide.resize(n);
            return wide;
          }
          wide.resize(n);
        }
      }();
      env && !env->empty())
    path = std::filesystem::path(*env) / kDll;
  const HMODULE module = LoadLibraryW(path.c_str());
  if (module == nullptr) {
    const DWORD load_error = GetLastError();
    say(Level::Warn, std::format(
                         "Aftermath: the library did not load (LARP_AFTERMATH_PATH names its folder, else it lies "
                         "beside the program); off path={} error={}",
                         path_text(path), os_error_text(load_error)));
    return;
  }
  const auto get = [&](const char* name) -> void* { return reinterpret_cast<void*>(GetProcAddress(module, name)); };
  using Enable = u32 (*)(u32, u32, u32, DataCb, DataCb, DescriptionCb, const void*, void*);
  const auto enable_dumps = reinterpret_cast<Enable>(get("GFSDK_Aftermath_EnableGpuCrashDumps"));
  Lib lib;
  lib.folder = *dir;
  lib.initialize = reinterpret_cast<Initialize>(get("GFSDK_Aftermath_DX12_Initialize"));
  lib.status = reinterpret_cast<Status>(get("GFSDK_Aftermath_GetCrashDumpStatus"));
  lib.identifier = reinterpret_cast<Identifier>(get("GFSDK_Aftermath_GetShaderDebugInfoIdentifier"));
  lib.create_decoder = reinterpret_cast<CreateDecoder>(get("GFSDK_Aftermath_GpuCrashDump_CreateDecoder"));
  lib.destroy_decoder = reinterpret_cast<DestroyDecoder>(get("GFSDK_Aftermath_GpuCrashDump_DestroyDecoder"));
  lib.generate_json = reinterpret_cast<GenerateJson>(get("GFSDK_Aftermath_GpuCrashDump_GenerateJSON"));
  lib.get_json = reinterpret_cast<GetJson>(get("GFSDK_Aftermath_GpuCrashDump_GetJSON"));
  const std::array<std::pair<const char*, const void*>, 8> exports = {{
      {"GFSDK_Aftermath_EnableGpuCrashDumps", reinterpret_cast<const void*>(enable_dumps)},
      {"GFSDK_Aftermath_DX12_Initialize", reinterpret_cast<const void*>(lib.initialize)},
      {"GFSDK_Aftermath_GetCrashDumpStatus", reinterpret_cast<const void*>(lib.status)},
      {"GFSDK_Aftermath_GetShaderDebugInfoIdentifier", reinterpret_cast<const void*>(lib.identifier)},
      {"GFSDK_Aftermath_GpuCrashDump_CreateDecoder", reinterpret_cast<const void*>(lib.create_decoder)},
      {"GFSDK_Aftermath_GpuCrashDump_DestroyDecoder", reinterpret_cast<const void*>(lib.destroy_decoder)},
      {"GFSDK_Aftermath_GpuCrashDump_GenerateJSON", reinterpret_cast<const void*>(lib.generate_json)},
      {"GFSDK_Aftermath_GpuCrashDump_GetJSON", reinterpret_cast<const void*>(lib.get_json)},
  }};
  for (const auto& [name, value] : exports) {
    if (value == nullptr) {
      say(Level::Warn,
          std::format("Aftermath: the library has no {}; off path={}", name, path_text(path)));
      return;
    }
  }
  const u32 result = enable_dumps(
      kApi, kWatchedApis, kDeferDebugInfo, on_dump, on_debug_info,
      on_description, nullptr, nullptr);
  if (!detail::ok(result)) {
    say(Level::Warn, std::format("Aftermath: crash dumps were not enabled: {}; off", detail::said(result)));
    return;
  }
  const std::lock_guard lock(g_mutex);
  // The Rust's `LIB.set`: the first library wins.
  if (!g_lib) g_lib = lib;
}

void initialize(ID3D12Device* device) {
  std::optional<Lib> lib;
  {
    const std::lock_guard lock(g_mutex);
    lib = g_lib;
  }
  if (!lib || device == nullptr) return;
  const u32 result = lib->initialize(kApi, kFeatures, device);
  if (detail::ok(result)) {
    say(Level::Debug,
        std::format("Aftermath: on; the driver tracks resources and keeps the shaders' debug information, and a "
                    "fault's dump goes to the folder folder={}",
                    path_text(lib->folder)));
  } else {
    say(Level::Warn, std::format("Aftermath: the device did not take it: {}; a dump, if one comes, has the fault "
                                 "alone",
                                 detail::said(result)));
  }
}

void wait_dump() {
  std::optional<Lib> lib;
  {
    const std::lock_guard lock(g_mutex);
    lib = g_lib;
  }
  if (!lib || lib->status == nullptr) return;
  const auto began = std::chrono::steady_clock::now();
  u32 status = kUnknown;
  for (;;) {
    const u32 result = lib->status(&status);
    if (!detail::ok(result)) {
      say(Level::Error, std::format("Aftermath: the dump's state was not said: {}", detail::said(result)));
      return;
    }
    const u64 limit = status == kNotStarted || status == kUnknown ? 10 : 30;
    if (status == kFinished || status == kCollectingFailed ||
        std::chrono::steady_clock::now() - began > std::chrono::seconds(limit))
      break;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  if (status == kCollectingFailed) {
    say(Level::Error, "Aftermath: the driver could not collect its dump");
  } else if (status == kNotStarted || status == kUnknown) {
    say(Level::Error, "Aftermath: no dump, the driver named no fault of the card in 10 s");
  } else if (status != kFinished) {
    say(Level::Error, std::format("Aftermath: the dump was not whole after 30 s (state {})", status));
  }
}

void install() { host::report_hooks().aftermath_wait_dump = [] { wait_dump(); }; }

}  // namespace larp::gpu::aftermath
