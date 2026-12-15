// Port of larp-loader callhook.rs: the pages of the hook thunks and the writes to the title's code on Windows.
#include <cstring>

#include <windows.h>

#include "callhook_internal.h"
#include "larp/core/log.h"
#include "larp/loader/tls.h"

namespace larp::callhook::detail {

// Our code on a fresh page near `near_to`, made executable.
Result<uptr> place(uptr near_to, std::span<const u8> code) noexcept {
  if (code.size() > 4096) {
    LARP_LOG(Error, "callhook", "hook thunk too large");
    return err(Errc::Unsupported);
  }
  LARP_TRY_LET(page, tls::near_block(near_to, 0, 4096));
  // A fresh writable page of ours, 4096 bytes.
  std::memcpy(page, code.data(), code.size());
  DWORD old = 0;
  if (VirtualProtect(page, 4096, PAGE_EXECUTE_READ, &old) == 0) {
    const DWORD os = GetLastError();
    LARP_LOG(Error, "callhook", "VirtualProtect(hook thunk) failed", LARP_KV(os));
    return err(Errc::Platform, static_cast<i32>(os));
  }
  // The page now holds executable code: make the thunk visible to the CPU.
  FlushInstructionCache(GetCurrentProcess(), page, code.size());
  return reinterpret_cast<uptr>(page);
}

// Writes `bytes` over the code at `at`: mapped code no thread is running.
Result<void> write_code(uptr at, std::span<const u8> bytes) noexcept {
  void* const where = reinterpret_cast<void*>(at);
  DWORD old = 0;
  if (VirtualProtect(where, bytes.size(), PAGE_EXECUTE_READWRITE, &old) == 0) {
    const DWORD os = GetLastError();
    LARP_LOG(Error, "callhook", "VirtualProtect(code) failed", LARP_KV(os));
    return err(Errc::Platform, static_cast<i32>(os));
  }
  std::memcpy(where, bytes.data(), bytes.size());
  VirtualProtect(where, bytes.size(), old, &old);
  FlushInstructionCache(GetCurrentProcess(), where, bytes.size());
  return {};
}

}  // namespace larp::callhook::detail
