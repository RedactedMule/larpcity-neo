// The host functions kernel.cpp's overrides pass through to, one per platform
// (kernel_win.cpp on Windows); not part of the module's interface. Each takes
// and returns what the host function of the same name does.
#pragma once

#include <string>

#include "larp/core/base.h"
#include "larp/core/platform.h"

namespace larp::hle::kernel::host {

[[nodiscard]] std::string path_utf8(const Path& path);
[[nodiscard]] std::wstring path_wide(const Path& path);
void set_last_error(u32 code) noexcept;
// The return addresses of the caller's stack, from the caller's frame `skip`
// up (0: the caller itself), into `frames`; how many there were.
usize capture_stack(u32 skip, void** frames, usize count) noexcept;
// The file of a host module, as UTF-8 (at most MAX_PATH characters).
[[nodiscard]] std::string module_path(void* handle);
// The calling thread's description, or "unnamed".
[[nodiscard]] std::string thread_name();

void* get_module_handle(const wchar_t* name);
void* get_module_handle(const char* name);
u32 get_module_file_name(void* handle, wchar_t* out, u32 size);
u32 get_module_file_name(void* handle, char* out, u32 size);
void* load_library(const char* name, void* file, u32 flags);
void* load_library(const wchar_t* name, void* file, u32 flags);
void* get_proc_address(void* handle, const char* name);
i32 free_library(void* handle);
i32 disable_thread_library_calls(void* handle);
i32 terminate_process(void* process, u32 code);
// Puts our unhandled-exception filter in place (the crash report first, then
// the title's filter) and makes `filter` the title's; the title's previous
// one.
uptr set_unhandled_filter(uptr filter);

}  // namespace larp::hle::kernel::host
