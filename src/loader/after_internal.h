// What after.cpp takes from the platform (after_win.cpp).
#pragma once

#include <span>

#include "larp/core/base.h"
#include "larp/loader/detour.h"

namespace larp::after::detail {

// The size of a site's stub: `mov r11, site; mov rax, thunk; jmp rax`, padded with int3.
inline constexpr usize kStub = 24;

// Puts `code` (a site's stub) where the call at `target` (the bytes `old`) reaches it, and makes that call go
// there.
[[nodiscard]] detour::Res<> redirect_to_stub(uptr target, std::span<const u8, 5> old,
                                             std::span<const u8, kStub> code) noexcept;

}  // namespace larp::after::detail
