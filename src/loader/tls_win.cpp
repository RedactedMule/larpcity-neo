#include <windows.h>

#include <atomic>
#include <cstring>

#include "larp/loader/tls.h"
#include "larp/pe/image.h"

namespace larp::tls {
namespace {

constexpr u32 kScnMemExecute = 0x20000000u;
constexpr usize kTls64AddressOfIndex = 16;
std::atomic<u32> g_title_index{~u32{0}};

}  // namespace

std::optional<u32> title_tls_index() noexcept {
  const u32 i = g_title_index.load(std::memory_order_relaxed);
  if (i == ~u32{0}) return std::nullopt;
  return i;
}

Result<u8*> near_block(uptr base, usize size, usize len) noexcept {
  constexpr usize kGranule = 0x10000;
  // The search spans 1 GiB each side, so every call site stays in reach.
  if (size >= (usize{1} << 30)) return err(Errc::Policy);
  auto round_up = [](usize v) { return (v + kGranule - 1) / kGranule * kGranule; };
  const usize above = round_up(base + size);
  const usize below_step = round_up(len);
  for (usize k = 0; k < (usize{1} << 14); ++k) {
    const usize down = below_step + k * kGranule;
    const uptr hints[2] = {base >= down ? base - down : 0, above + k * kGranule};
    const bool have[2] = {base >= down, true};
    for (int h = 0; h < 2; ++h) {
      if (!have[h]) continue;
      void* p = VirtualAlloc(reinterpret_cast<void*>(hints[h]), len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
      if (p != nullptr) return static_cast<u8*>(p);
    }
  }
  return err(Errc::OutOfMemory);
}

Result<usize> redirect(uptr base, const pe::ImageInfo& info) noexcept {
  if (!info.tls) return usize{0};
  // The OS relocated the index pointer and wrote the index.
  u32* index_at;
  std::memcpy(&index_at, reinterpret_cast<const void*>(base + info.tls->directory_rva + kTls64AddressOfIndex),
              sizeof index_at);
  const u32 index = *index_at;
  g_title_index.store(index, std::memory_order_relaxed);
  if (index == 0) return usize{0};
  LARP_TRY_LET(block, near_block(base, info.size_of_image, 4096));
  const auto page = thunk_page(index);
  std::memcpy(block, page.data(), page.size());
  DWORD old = 0;
  if (VirtualProtect(block, 4096, PAGE_EXECUTE_READ, &old) == 0)
    return err(Errc::Platform, static_cast<i32>(GetLastError()));
  // The block now holds executable code; flush it before the first call.
  FlushInstructionCache(GetCurrentProcess(), block, 4096);
  const uptr thunks = reinterpret_cast<uptr>(block);
  usize patched = 0;
  for (const auto& s : info.sections) {
    if ((s.characteristics & kScnMemExecute) == 0) continue;
    void* start = reinterpret_cast<void*>(base + s.rva);
    const usize len = s.virtual_size;
    if (VirtualProtect(start, len, PAGE_EXECUTE_READWRITE, &old) == 0)
      return err(Errc::Platform, static_cast<i32>(GetLastError()));
    const Result<usize> here = patch(std::span<u8>(static_cast<u8*>(start), len), base + s.rva, thunks);
    VirtualProtect(start, len, old, &old);
    FlushInstructionCache(GetCurrentProcess(), start, len);
    if (!here) return std::unexpected(here.error());
    patched += *here;
  }
  *index_at = 0;  // .data is writable
  return patched;
}

}  // namespace larp::tls
