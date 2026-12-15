// Port of larp-loader after.rs: the stub page and the call patch on Windows.
#include <cstring>

#include <windows.h>

#include "after_internal.h"

namespace larp::after::detail {

detour::Res<> redirect_to_stub(uptr target, std::span<const u8, 5> old, std::span<const u8, kStub> code) noexcept {
  // A fresh allocation of ours, written and then made executable; the call
  // is replaced as `call_site` requires, by contract.
  void* const stub = VirtualAlloc(nullptr, kStub, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (stub == nullptr) return std::unexpected(detour::Error{detour::Errc::NoRoom, target});
  std::memcpy(stub, code.data(), kStub);
  DWORD was = 0;
  VirtualProtect(stub, kStub, PAGE_EXECUTE_READ, &was);
  FlushInstructionCache(GetCurrentProcess(), stub, kStub);
  return detour::call_site(target, old, reinterpret_cast<uptr>(stub));
}

}  // namespace larp::after::detail
