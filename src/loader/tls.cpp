// The byte work of the TLS redirect, which is platform-neutral: rewriting the title's TLS-array loads as thunk
// calls, and the thunks themselves. near_block, redirect and title_tls_index are in tls_win.cpp.
#include "larp/loader/tls.h"

#include <cstdint>
#include <cstring>

namespace larp::tls {

Result<usize> patch(std::span<u8> code, uptr at, uptr thunks) noexcept {
  usize count = 0;
  usize i = 0;
  while (i + kLoadLen <= code.size()) {
    const u8* c = code.data() + i;
    const u8 rex = c[1];
    const usize reg = static_cast<usize>((c[3] >> 3) & 7) | ((rex & 4) != 0 ? 8 : 0);
    if (c[0] == 0x65 && (rex == 0x48 || rex == 0x4C) && c[2] == 0x8B && (c[3] & 0xC7) == 0x04 && c[4] == 0x25 &&
        c[5] == 0x58 && c[6] == 0 && c[7] == 0 && c[8] == 0 && reg != 4) {
      const i64 rel = static_cast<i64>(thunks + reg * kThunkSize) - static_cast<i64>(at + i + 5);
      if (rel < INT32_MIN || rel > INT32_MAX) return err(Errc::OutOfRange);  // "TLS thunk out of rel32 reach"
      const i32 rel32 = static_cast<i32>(rel);
      code[i] = 0xE8;
      std::memcpy(code.data() + i + 1, &rel32, 4);
      const u8 nop4[4] = {0x0F, 0x1F, 0x40, 0x00};
      std::memcpy(code.data() + i + 5, nop4, 4);
      ++count;
      i += kLoadLen;
    } else {
      ++i;
    }
  }
  return count;
}

std::array<u8, 16 * kThunkSize> thunk_page(u32 index) noexcept {
  std::array<u8, 16 * kThunkSize> page{};
  const u32 disp = index * 8;
  for (u8 reg = 0; reg < 16; ++reg) {
    const u8 r = reg >> 3, low = reg & 7;
    u8* o = page.data() + usize{reg} * kThunkSize;
    usize n = 0;
    const u8 load[9] = {0x65, static_cast<u8>(0x48 | (r << 2)), 0x8B, static_cast<u8>((low << 3) | 4),
                        0x25, 0x58, 0, 0, 0};
    std::memcpy(o, load, 9);
    n = 9;
    o[n++] = static_cast<u8>(0x48 | (r << 2) | r);
    o[n++] = 0x8D;
    o[n++] = static_cast<u8>(0x80 | (low << 3) | low);
    if (low == 4) o[n++] = 0x24;  // SIB: [r12 + disp32]
    std::memcpy(o + n, &disp, 4);
    n += 4;
    o[n] = 0xC3;
  }
  return page;
}

}  // namespace larp::tls
