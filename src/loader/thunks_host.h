// What thunks.cpp takes from the platform: the stub block's memory and the
// debugger check (thunks_win.cpp on Windows); not part of the module's
// interface.
#pragma once

#include "larp/loader/thunks.h"

namespace larp::thunks::host {

// A fresh anonymous read-write allocation of `len` bytes; no existing memory
// is touched.
[[nodiscard]] Res<void*> allocate(usize len) noexcept;
// Makes the block read-only and executable and flushes the instruction cache.
[[nodiscard]] Res<> seal(void* base, usize len) noexcept;
// Breaks into an attached debugger; nothing without one.
void break_if_debugged() noexcept;

}  // namespace larp::thunks::host
