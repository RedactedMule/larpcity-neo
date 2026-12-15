// kernel.cpp's host functions on Windows (kernel_host.h): the calls its
// overrides made before it became platform-neutral, and the
// unhandled-exception filter.
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <string_view>

#include "kernel_host.h"
#include "larp/loader/crash.h"

#if defined(_MSC_VER)
#define LARP_HLE_NOINLINE __declspec(noinline)
#else
#define LARP_HLE_NOINLINE [[gnu::noinline]]
#endif

namespace larp::hle::kernel::host {

namespace {

std::atomic<uptr> g_title_filter{0};

LONG WINAPI report_unhandled(EXCEPTION_POINTERS* info) {
  crash::report_unhandled(info);
  const uptr filter = g_title_filter.load(std::memory_order_acquire);
  if (filter == 0) return EXCEPTION_CONTINUE_SEARCH;
  // The title registered this filter.
  return reinterpret_cast<LPTOP_LEVEL_EXCEPTION_FILTER>(filter)(info);
}

}  // namespace

std::string path_utf8(const Path& path) { return crash::detail::utf8(path.native()); }
std::wstring path_wide(const Path& path) { return path.native(); }

void set_last_error(u32 code) noexcept { ::SetLastError(code); }

LARP_HLE_NOINLINE usize capture_stack(u32 skip, void** frames, usize count) noexcept {
  // One frame more: this function's own.
  return ::RtlCaptureStackBackTrace(skip + 1, static_cast<DWORD>(count), frames, nullptr);
}

std::string module_path(void* handle) {
  wchar_t wide[260] = {};
  const usize len = ::GetModuleFileNameW(static_cast<HMODULE>(handle), wide, static_cast<DWORD>(std::size(wide)));
  return crash::detail::utf8(std::wstring_view(wide, std::min(len, std::size(wide))));
}

std::string thread_name() {
  using Describe = HRESULT(WINAPI*)(HANDLE, PWSTR*);
  const HMODULE kernel32 = ::GetModuleHandleW(L"kernel32.dll");
  const Describe describe =
      kernel32 ? reinterpret_cast<Describe>(::GetProcAddress(kernel32, "GetThreadDescription")) : nullptr;
  std::string name;
  PWSTR wide = nullptr;
  if (describe != nullptr && SUCCEEDED(describe(::GetCurrentThread(), &wide)) && wide != nullptr) {
    name = crash::detail::utf8(std::wstring_view(wide));
    ::LocalFree(wide);
  }
  if (name.empty()) name = "unnamed";
  return name;
}

void* get_module_handle(const wchar_t* name) { return ::GetModuleHandleW(name); }

void* get_module_handle(const char* name) { return ::GetModuleHandleA(name); }

u32 get_module_file_name(void* handle, wchar_t* out, u32 size) {
  return ::GetModuleFileNameW(static_cast<HMODULE>(handle), out, size);
}

u32 get_module_file_name(void* handle, char* out, u32 size) {
  return ::GetModuleFileNameA(static_cast<HMODULE>(handle), out, size);
}

void* load_library(const char* name, void* file, u32 flags) {
  return ::LoadLibraryExA(name, static_cast<HANDLE>(file), flags);
}

void* load_library(const wchar_t* name, void* file, u32 flags) {
  return ::LoadLibraryExW(name, static_cast<HANDLE>(file), flags);
}

void* get_proc_address(void* handle, const char* name) {
  return reinterpret_cast<void*>(::GetProcAddress(static_cast<HMODULE>(handle), name));
}

i32 free_library(void* handle) { return ::FreeLibrary(static_cast<HMODULE>(handle)); }

i32 disable_thread_library_calls(void* handle) { return ::DisableThreadLibraryCalls(static_cast<HMODULE>(handle)); }

i32 terminate_process(void* process, u32 code) { return ::TerminateProcess(static_cast<HANDLE>(process), code); }

uptr set_unhandled_filter(uptr filter) {
  ::SetUnhandledExceptionFilter(&report_unhandled);
  return g_title_filter.exchange(filter, std::memory_order_acq_rel);
}

}  // namespace larp::hle::kernel::host
