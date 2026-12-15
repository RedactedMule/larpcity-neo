// Detours (port of larp-loader detour.rs). Making code writable, restoring
// it and flushing the instruction cache is vm::patch_code alone
// (platform_win.cpp); the relay pages are tls::near_block's.
#include "larp/loader/detour.h"

#include <cstring>
#include <mutex>
#include <vector>

#include "larp/core/platform.h"
#include "larp/loader/tls.h"

namespace larp::detour {
namespace {

constexpr u8 kJump[6] = {0xFF, 0x25, 0, 0, 0, 0};  // jmp [rip+0], then the address
constexpr usize kJumpLen = sizeof kJump + 8;
constexpr usize kSlot = (kJumpLen + kMaxDisplaced + kJumpLen + 15) / 16 * 16;
constexpr usize kPage = 0x1000;
// How far a page of an earlier detour may lie from a function to serve it:
// a new page is within 1 GiB, a rel32 reaches 2; the rest is for what the
// displaced instructions address.
constexpr usize kReach = 0x6000'0000;

struct Pages {
  std::mutex mu;
  std::vector<std::pair<uptr, usize>> pages;  // page, bytes used
};
Pages& pages() {
  static Pages* p = new Pages;  // never destroyed: code in them runs to the end
  return *p;
}

[[nodiscard]] uptr distance(uptr a, uptr b) noexcept { return a > b ? a - b : b - a; }

// A slot of `kSlot` bytes in a page near `target` (caller holds the lock).
Res<std::pair<usize, uptr>> slot_near(Pages& p, uptr target) noexcept {
  for (usize i = 0; i < p.pages.size(); ++i) {
    const auto [page, used] = p.pages[i];
    if (distance(page, target) <= kReach && used + kSlot <= kPage) return std::pair{i, page + used};
  }
  auto page = tls::near_block(target, 0, kPage);
  if (!page) return std::unexpected(Error{Errc::NoRoom, target});
  p.pages.emplace_back(reinterpret_cast<uptr>(*page), 0);
  return std::pair{p.pages.size() - 1, reinterpret_cast<uptr>(*page)};
}

Res<> write_ours(uptr page_of, uptr at, std::span<const u8> code) noexcept {
  void* page = reinterpret_cast<void*>(page_of & ~uptr{kPage - 1});
  // Our relay pages start read-write; after a write they are executable.
  if (auto r = vm::patch_code(
          page, kPage, [&] { std::memcpy(reinterpret_cast<void*>(at), code.data(), code.size()); }, vm::Prot::RX);
      !r)
    return std::unexpected(Error{Errc::Protect, reinterpret_cast<uptr>(page)});
  return {};
}

[[nodiscard]] bool same(uptr target, std::span<const u8> bytes) noexcept {
  return std::memcmp(reinterpret_cast<const void*>(target), bytes.data(), bytes.size()) == 0;
}

[[nodiscard]] std::optional<i32> rel32(uptr to, uptr from_end) noexcept {
  const i64 d = static_cast<i64>(to) - static_cast<i64>(from_end);
  if (d < INT32_MIN || d > INT32_MAX) return std::nullopt;
  return static_cast<i32>(d);
}

// The jump and traps over the rest of the last instruction.
Res<> write_entry(uptr target, usize len, i32 jump) noexcept {
  u8* e = reinterpret_cast<u8*>(target);
  if (auto r = vm::patch_code(reinterpret_cast<void*>(target), len,
                              [&] {
                                e[0] = 0xE9;
                                std::memcpy(e + 1, &jump, 4);
                                std::memset(e + 5, 0xCC, len - 5);
                              });
      !r)
    return std::unexpected(Error{Errc::Protect, target});
  return {};
}

// To `hook` directly where a rel32 at `target` reaches it, else via a relay.
Res<i32> reach(uptr target, uptr hook) noexcept {
  if (auto j = rel32(hook, target + 5)) return *j;
  Pages& p = pages();
  std::lock_guard lock(p.mu);
  auto s = slot_near(p, target);
  if (!s) return std::unexpected(s.error());
  const auto [index, relay] = *s;
  const auto j = rel32(relay, target + 5);
  if (!j) return std::unexpected(Error{Errc::Reach, relay});
  u8 code[kJumpLen];
  std::memcpy(code, kJump, sizeof kJump);
  const u64 h = hook;
  std::memcpy(code + sizeof kJump, &h, 8);
  if (auto w = write_ours(relay, relay, code); !w) return std::unexpected(w.error());
  p.pages[index].second += kSlot;
  return *j;
}

}  // namespace

Res<> detour(uptr target, std::span<const u8> displaced, std::span<const usize> rip_relative, uptr hook,
             std::atomic<uptr>& original) noexcept {
  const usize len = displaced.size();
  if (len < 5 || len > kMaxDisplaced) return std::unexpected(Error{Errc::Length, len});
  for (const usize at : rip_relative)
    if (at + 4 > len) return std::unexpected(Error{Errc::Displacement, at});
  if (!same(target, displaced)) return std::unexpected(Error{Errc::OtherCode, target});
  Pages& p = pages();
  std::lock_guard lock(p.mu);
  auto s = slot_near(p, target);
  if (!s) return std::unexpected(s.error());
  const auto [index, relay] = *s;
  const uptr copy = relay + kJumpLen;

  std::vector<u8> code(kJump, kJump + sizeof kJump);
  const u64 h = hook;
  code.insert(code.end(), reinterpret_cast<const u8*>(&h), reinterpret_cast<const u8*>(&h) + 8);
  code.insert(code.end(), displaced.begin(), displaced.end());
  for (const usize at : rip_relative) {
    // The operand is where it was; the instruction is not.
    const usize field = kJumpLen + at;
    i32 old;
    std::memcpy(&old, code.data() + field, 4);
    const uptr aimed = target + at + 4 + static_cast<uptr>(static_cast<i64>(old));
    const auto now = rel32(aimed, copy + at + 4);
    if (!now) return std::unexpected(Error{Errc::Reach, aimed});
    std::memcpy(code.data() + field, &*now, 4);
  }
  code.insert(code.end(), kJump, kJump + sizeof kJump);
  const u64 back = target + len;
  code.insert(code.end(), reinterpret_cast<const u8*>(&back), reinterpret_cast<const u8*>(&back) + 8);
  const auto jump = rel32(relay, target + 5);
  if (!jump) return std::unexpected(Error{Errc::Reach, relay});

  // The function's first bytes are made writable before anything is
  // written: when that fails, no relay slot is used and `original` is as it
  // was. The relay is written and `original` published while the entry is
  // still writable, and before the entry itself is patched.
  void* const entry = reinterpret_cast<void*>(target);
  u8* const e = static_cast<u8*>(entry);
  std::optional<Error> relay_error;
  if (auto r = vm::patch_code(entry, len,
                              [&] {
                                if (auto w = write_ours(relay, relay, code); !w) {
                                  relay_error = w.error();
                                  return;
                                }
                                // The slot is taken and `original` published once both protections
                                // succeeded, and before the entry is patched.
                                p.pages[index].second += kSlot;
                                original.store(copy, std::memory_order_release);
                                // The jump, and traps over what is left of the last instruction.
                                e[0] = 0xE9;
                                std::memcpy(e + 1, &*jump, 4);
                                std::memset(e + 5, 0xCC, len - 5);
                              });
      !r)
    return std::unexpected(Error{Errc::Protect, target});
  if (relay_error) return std::unexpected(*relay_error);
  return {};
}

Res<> replace(uptr target, std::span<const u8> entry, uptr hook) noexcept {
  const usize len = entry.size();
  if (len < 5 || len > kMaxDisplaced) return std::unexpected(Error{Errc::Length, len});
  if (!same(target, entry)) return std::unexpected(Error{Errc::OtherCode, target});
  auto jump = reach(target, hook);
  if (!jump) return std::unexpected(jump.error());
  return write_entry(target, len, *jump);
}

Res<> call_site(uptr target, std::span<const u8, 5> old, uptr hook) noexcept {
  if (old[0] != 0xE8 || !same(target, old)) return std::unexpected(Error{Errc::OtherCode, target});
  auto to = reach(target, hook);
  if (!to) return std::unexpected(to.error());
  u8 now[5] = {0xE8};
  std::memcpy(now + 1, &*to, 4);
  return patch(target, old, now);
}

Res<uptr> near_data(uptr target, usize len) noexcept {
  auto p = tls::near_block(target, 0, len);
  if (!p) return std::unexpected(Error{Errc::NoRoom, target});
  return reinterpret_cast<uptr>(*p);
}

Res<> patch(uptr target, std::span<const u8> old, std::span<const u8> new_bytes) noexcept {
  const usize len = old.size();
  if (len == 0 || new_bytes.size() != len) return std::unexpected(Error{Errc::Length, new_bytes.size()});
  if (!same(target, old)) return std::unexpected(Error{Errc::OtherCode, target});
  void* t = reinterpret_cast<void*>(target);
  const u8* bytes = new_bytes.data();
  if (auto r = vm::patch_code(t, len, [&] { std::memcpy(t, bytes, len); }); !r)
    return std::unexpected(Error{Errc::Protect, target});
  return {};
}

Res<> call_stub(uptr target, std::span<const u8> old, std::span<const u8> stub) noexcept {
  if (old.size() < 5 || old.size() > kMaxDisplaced) return std::unexpected(Error{Errc::Length, old.size()});
  if (stub.size() > kSlot) return std::unexpected(Error{Errc::Length, stub.size()});
  uptr at;
  {
    Pages& p = pages();
    std::lock_guard lock(p.mu);
    auto s = slot_near(p, target);
    if (!s) return std::unexpected(s.error());
    at = s->second;
    if (auto w = write_ours(at, at, stub); !w) return std::unexpected(w.error());
    p.pages[s->first].second += kSlot;
  }
  const auto to = rel32(at, target + 5);
  if (!to) return std::unexpected(Error{Errc::Reach, at});
  std::vector<u8> now(old.size(), 0x90);
  now[0] = 0xE8;
  std::memcpy(now.data() + 1, &*to, 4);
  return patch(target, old, now);
}

}  // namespace larp::detour
