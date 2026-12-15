// Port of larp-loader after.rs. The thunk itself (larp_after_thunk) is in replay_thunk.asm with the loader's
// other assembly; the stub page and the call patch are the platform's (after_win.cpp).
#include "larp/loader/after.h"

#include <cstring>
#include <mutex>
#include <vector>

#include "after_internal.h"
#include "larp/core/base.h"

extern "C" {
void larp_after_thunk();
larp::uptr larp_after_enter(larp::uptr site, larp::uptr back, larp::uptr first);
larp::uptr larp_after_leave();
}

namespace larp::after {

namespace {

// A site: the function its call named, and what runs after it (with the
// call's rcx and the site's cookie).
struct Site {
  uptr callee;
  void (*after)(uptr, uptr);
  uptr cookie;
};

// Never destroyed: title threads may still be in a call when the process ends.
struct Sites {
  std::mutex lock;
  std::vector<Site> sites;
};

Sites& sites() noexcept {
  static Sites* const s = new Sites;
  return *s;
}

struct Call {
  uptr site, back, first;
};

// The calls under way on this thread: site, return address, rcx.
thread_local std::vector<Call> t_under_way;

}  // namespace

detour::Res<> call_after(uptr target, std::span<const u8, 5> old, void (*after)(uptr, uptr), uptr cookie) noexcept {
  i32 rel = 0;
  std::memcpy(&rel, old.data() + 1, 4);
  const uptr callee = target + 5 + static_cast<uptr>(static_cast<i64>(rel));
  usize site = 0;
  {
    Sites& s = sites();
    const std::lock_guard<std::mutex> guard(s.lock);
    s.sites.push_back(Site{callee, after, cookie});
    site = s.sites.size() - 1;
  }
  // `mov r11, site; mov rax, thunk; jmp rax`.
  u8 code[detail::kStub];
  std::memset(code, 0xCC, sizeof code);
  code[0] = 0x49;
  code[1] = 0xBB;
  const u64 site64 = site;
  std::memcpy(code + 2, &site64, 8);
  code[10] = 0x48;
  code[11] = 0xB8;
  const u64 thunk = reinterpret_cast<u64>(&larp_after_thunk);
  std::memcpy(code + 12, &thunk, 8);
  code[20] = 0xFF;
  code[21] = 0xE0;
  return detail::redirect_to_stub(target, old, code);
}

}  // namespace larp::after

// Called by the thunk: notes the call, returns the function to jump to.
extern "C" larp::uptr larp_after_enter(larp::uptr site, larp::uptr back, larp::uptr first) {
  using namespace larp::after;
  t_under_way.push_back(Call{site, back, first});
  Sites& s = sites();
  const std::lock_guard<std::mutex> guard(s.lock);
  return s.sites[site].callee;
}

// Called by the thunk when the function returned: runs what was asked for,
// returns the address to go back to.
extern "C" larp::uptr larp_after_leave() {
  using namespace larp::after;
  if (t_under_way.empty()) larp::fatal_message(0, "a call that was entered");
  const Call call = t_under_way.back();
  t_under_way.pop_back();
  Site site{};
  {
    Sites& s = sites();
    const std::lock_guard<std::mutex> guard(s.lock);
    site = s.sites[call.site];
  }
  site.after(call.first, site.cookie);
  return call.back;
}
