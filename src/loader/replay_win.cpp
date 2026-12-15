// Port of larp-loader replay.rs, the Windows part: the TLS block through the TEB, the stubs and the thunk's
// declaration. The thunk (larp_replay_thunk) is in replay_thunk.asm; the rest is replay.cpp.
#include <cstring>

#include <intrin.h>
#include <windows.h>

#include "larp/loader/replay.h"
#include "replay_internal.h"

namespace larp::replay {

namespace detail {

void mark_dirty(uptr address, u32 bits) noexcept {
  static_assert(sizeof(long) == sizeof(u32));
  _InterlockedOr(reinterpret_cast<volatile long*>(address), static_cast<long>(bits));
}

uptr block() noexcept {
  // The TEB's pointer to the calling thread's TLS array, which has a slot
  // for every TLS index of the process.
  const uptr array = static_cast<uptr>(__readgsqword(0x58));
  uptr value = 0;
  std::memcpy(&value, reinterpret_cast<const void*>(array + larp_replay_tls_slot.load(std::memory_order_relaxed)),
              sizeof value);
  return value;
}

}  // namespace detail

std::vector<std::pair<uptr, detour::Error>> replay_install(std::span<const Function> functions) {
  // One stub per function: `mov r11, entry; mov rax, thunk; jmp rax`.
  constexpr usize kStub = 24;
  // Leaked: the stubs and the thunk hold their addresses for good.
  detail::Entry* const entries = new detail::Entry[functions.size()];
  for (usize i = 0; i < functions.size(); ++i) entries[i].dirty = functions[i].dirty;
  const usize bytes = functions.size() * kStub > 1 ? functions.size() * kStub : 1;
  u8* const stubs = static_cast<u8*>(VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
  std::vector<std::pair<uptr, detour::Error>> failed;
  if (stubs == nullptr) {
    for (const Function& f : functions) failed.emplace_back(f.start, detour::Error{detour::Errc::NoRoom, f.start});
    return failed;
  }
  for (usize i = 0; i < functions.size(); ++i) {
    u8 code[kStub];
    std::memset(code, 0xCC, sizeof code);
    code[0] = 0x49;
    code[1] = 0xBB;
    const u64 entry = reinterpret_cast<u64>(&entries[i]);
    std::memcpy(code + 2, &entry, 8);
    code[10] = 0x48;
    code[11] = 0xB8;
    const u64 thunk = reinterpret_cast<u64>(&larp_replay_thunk);
    std::memcpy(code + 12, &thunk, 8);
    code[20] = 0xFF;
    code[21] = 0xE0;
    // Inside the allocation above, still writable.
    std::memcpy(stubs + i * kStub, code, kStub);
  }
  DWORD old = 0;
  VirtualProtect(stubs, bytes, PAGE_EXECUTE_READ, &old);
  FlushInstructionCache(GetCurrentProcess(), stubs, bytes);
  for (usize i = 0; i < functions.size(); ++i) {
    // A whole function of mapped code, by contract; the detour displaces
    // whole instructions with no branch among them and none into them,
    // found by decoding.
    const detour::Res<> placed = detour_found(functions[i].start, functions[i].end,
                                              reinterpret_cast<uptr>(stubs + i * kStub), entries[i].original);
    if (!placed) failed.emplace_back(functions[i].start, placed.error());
  }
  return failed;
}

}  // namespace larp::replay
