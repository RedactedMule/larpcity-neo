// What callhook.cpp and after.cpp take from the platform (callhook_win.cpp): pages of our code and writes to
// the title's code.
#pragma once

#include <span>

#include "larp/core/base.h"

namespace larp::callhook::detail {

// Our code on a fresh page near `near_to` (within rel32 reach of it), made executable; the address of the code.
[[nodiscard]] Result<uptr> place(uptr near_to, std::span<const u8> code) noexcept;
// Writes `bytes` over the code at `at`: mapped code no thread is running.
[[nodiscard]] Result<void> write_code(uptr at, std::span<const u8> bytes) noexcept;

}  // namespace larp::callhook::detail
