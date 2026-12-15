// Port of larp-loader callhook.rs. The byte builders and the logic; the pages (place, write_code) are
// callhook_win.cpp.
#include "larp/loader/callhook.h"

#include <array>
#include <atomic>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <string>
#include <utility>

#include "callhook_internal.h"
#include "larp/core/log.h"

namespace larp::callhook {

namespace {

LogArg hex(const char* name, u64 value) noexcept {
  LogArg a;
  a.tag = ArgTag::Hex;
  a.name = name;
  a.bits = value;
  return a;
}

// Rust's `{:02x?}` of a byte slice: `[e8, 00, 10]`.
std::string hex_bytes(std::span<const u8> bytes) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string out = "[";
  for (usize i = 0; i < bytes.size(); ++i) {
    if (i != 0) out += ", ";
    out += kDigits[bytes[i] >> 4];
    out += kDigits[bytes[i] & 15];
  }
  out += ']';
  return out;
}

void put(std::vector<u8>& c, std::initializer_list<u8> bytes) { c.insert(c.end(), bytes.begin(), bytes.end()); }

void put_u64(std::vector<u8>& c, u64 v) {
  for (int i = 0; i < 8; ++i) c.push_back(static_cast<u8>(v >> (8 * i)));
}

Result<std::array<u8, 4>> rel32(uptr from_end, uptr to) noexcept {
  const i64 rel = static_cast<i64>(to) - static_cast<i64>(from_end);
  if (rel < INT32_MIN || rel > INT32_MAX) {
    LARP_LOG(Error, "callhook", "hook thunk out of rel32 reach");
    return err(Errc::Unsupported);
  }
  const u32 r = static_cast<u32>(static_cast<i32>(rel));
  return std::array<u8, 4>{static_cast<u8>(r), static_cast<u8>(r >> 8), static_cast<u8>(r >> 16),
                           static_cast<u8>(r >> 24)};
}

}  // namespace

namespace detail {

std::vector<u8> before_thunk(uptr before, std::span<const u8> replaced, uptr resume) {
  // pushfq; push rax, rcx, rdx, r8, r9, r10, r11
  std::vector<u8> c{0x9C, 0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53};
  put(c, {0x48, 0x81, 0xEC, 0x88, 0, 0, 0});  // sub rsp, 0x88
  for (u8 x = 0; x < 6; ++x) {
    // movdqu [rsp+..], xmmN
    put(c, {0xF3, 0x0F, 0x7F, static_cast<u8>(0x44 | (x << 3)), 0x24, static_cast<u8>(0x20 + 0x10 * x)});
  }
  put(c, {0x48, 0x8D, 0x8C, 0x24, 0x88, 0, 0, 0});  // lea rcx, [rsp+0x88]: the saved registers
  put(c, {0x48, 0xB8});
  put_u64(c, before);  // mov rax, before
  put(c, {0xFF, 0xD0});  // call rax
  for (u8 x = 0; x < 6; ++x) {
    // movdqu xmmN, [rsp+..]
    put(c, {0xF3, 0x0F, 0x6F, static_cast<u8>(0x44 | (x << 3)), 0x24, static_cast<u8>(0x20 + 0x10 * x)});
  }
  put(c, {0x48, 0x81, 0xC4, 0x88, 0, 0, 0});  // add rsp, 0x88
  put(c, {0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0x58, 0x9D});
  c.insert(c.end(), replaced.begin(), replaced.end());
  put(c, {0xFF, 0x25, 0, 0, 0, 0});  // jmp [rip]
  put_u64(c, resume);
  return c;
}

std::vector<u8> after_code(uptr after) {
  std::vector<u8> c{0x48, 0x83, 0xEC, 0x08, 0x50, 0x48, 0x83, 0xEC, 0x30};  // sub rsp,8; push rax; sub rsp,0x30
  put(c, {0xF3, 0x0F, 0x7F, 0x44, 0x24, 0x20});              // movdqu [rsp+0x20], xmm0
  put(c, {0x48, 0x89, 0xC1, 0x48, 0x8D, 0x54, 0x24, 0x38});  // mov rcx, rax; lea rdx, [rsp+0x38]
  put(c, {0x48, 0xB8});
  put_u64(c, after);
  put(c, {0xFF, 0xD0});                          // call rax
  put(c, {0xF3, 0x0F, 0x6F, 0x44, 0x24, 0x20});  // movdqu xmm0, [rsp+0x20]
  put(c, {0x48, 0x83, 0xC4, 0x30, 0x58, 0xC3});  // add rsp,0x30; pop rax; ret
  return c;
}

}  // namespace detail

bool is_call_to(std::span<const u8> code, uptr site, uptr target) noexcept {
  if (code.size() < 5 || code[0] != 0xE8) return false;
  i32 rel = 0;
  std::memcpy(&rel, code.data() + 1, 4);
  return static_cast<uptr>(static_cast<i64>(site) + 5 + static_cast<i64>(rel)) == target;
}

Result<void> redirect_call(uptr site, uptr target, Before before) noexcept {
  // The caller's mapped code.
  const std::span<const u8> found(reinterpret_cast<const u8*>(site), 5);
  if (!is_call_to(found, site, target)) {
    const std::string found_text = hex_bytes(found);
    LARP_LOG(Error, "callhook", "bytes at the site are not a call to the target", hex("site", site),
             log_arg("found", found_text), hex("target", target));
    return err(Errc::Unsupported);
  }
  LARP_TRY_LET(thunk, detail::place(site, detail::before_thunk(reinterpret_cast<uptr>(before), {}, target)));
  LARP_TRY_LET(rel, rel32(site + 5, thunk));
  const u8 call[5] = {0xE8, rel[0], rel[1], rel[2], rel[3]};
  return detail::write_code(site, call);
}

Result<void> hook_entry(uptr entry, std::span<const u8> prologue, Before before) noexcept {
  if (prologue.size() < 5) {
    const usize bytes = prologue.size();
    LARP_LOG(Error, "callhook", "a prologue this short has no room for a jump", LARP_KV(bytes));
    return err(Errc::Unsupported);
  }
  // The caller's mapped code.
  const std::span<const u8> found(reinterpret_cast<const u8*>(entry), prologue.size());
  if (std::memcmp(found.data(), prologue.data(), prologue.size()) != 0) {
    const std::string found_text = hex_bytes(found);
    const std::string expected_text = hex_bytes(prologue);
    LARP_LOG(Error, "callhook", "bytes at the entry are not the expected ones", hex("entry", entry),
             log_arg("found", found_text), log_arg("expected", expected_text));
    return err(Errc::Unsupported);
  }
  LARP_TRY_LET(thunk, detail::place(entry, detail::before_thunk(reinterpret_cast<uptr>(before), prologue,
                                                                entry + prologue.size())));
  LARP_TRY_LET(rel, rel32(entry + 5, thunk));
  // The jump, then nops over the rest of the prologue.
  std::vector<u8> jump{0xE9, rel[0], rel[1], rel[2], rel[3]};
  jump.resize(prologue.size(), 0x90);
  return detail::write_code(entry, jump);
}

Result<void> patch_bytes(uptr at, std::span<const u8> expected, std::span<const u8> new_bytes) noexcept {
  // The caller's mapped code.
  const std::span<const u8> found(reinterpret_cast<const u8*>(at), expected.size());
  if (!expected.empty() && std::memcmp(found.data(), expected.data(), expected.size()) != 0) {
    const std::string found_text = hex_bytes(found);
    const std::string expected_text = hex_bytes(expected);
    LARP_LOG(Error, "callhook", "bytes at the address are not the expected ones", hex("at", at),
             log_arg("found", found_text), log_arg("expected", expected_text));
    return err(Errc::Unsupported);
  }
  return detail::write_code(at, new_bytes);
}

Result<uptr> after_stub(After after) noexcept {
  struct Made {
    std::mutex lock;
    std::vector<std::pair<uptr, uptr>> stubs;
  };
  static Made* const made = new Made;
  static std::atomic<uptr> near_to_last{0};
  const uptr routine = reinterpret_cast<uptr>(after);
  const std::lock_guard<std::mutex> guard(made->lock);
  for (const auto& [of, stub] : made->stubs) {
    if (of == routine) return stub;
  }
  // Anywhere does: the stub is reached by a return, not a rel32.
  uptr near_to = near_to_last.load(std::memory_order_relaxed);
  if (near_to == 0) near_to = routine;
  LARP_TRY_LET(stub, detail::place(near_to, detail::after_code(routine)));
  near_to_last.store(stub, std::memory_order_relaxed);
  made->stubs.emplace_back(routine, stub);
  return stub;
}

}  // namespace larp::callhook
