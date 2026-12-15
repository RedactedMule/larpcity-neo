// The stub block's memory and the debugger check on Windows (thunks_host.h);
// the stubs themselves are thunks.cpp.
#include <windows.h>

#include "thunks_host.h"

namespace larp::thunks::host {

Res<void*> allocate(usize len) noexcept {
  void* base = VirtualAlloc(nullptr, len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (base == nullptr) return std::unexpected(Error{Errc::Alloc, static_cast<u32>(GetLastError())});
  return base;
}

Res<> seal(void* base, usize len) noexcept {
  DWORD old = 0;
  if (VirtualProtect(base, len, PAGE_EXECUTE_READ, &old) == 0) {
    return std::unexpected(Error{Errc::Protect, static_cast<u32>(GetLastError())});
  }
  FlushInstructionCache(GetCurrentProcess(), base, len);
  return {};
}

void break_if_debugged() noexcept {
  if (IsDebuggerPresent() != 0) DebugBreak();
}

}  // namespace larp::thunks::host
