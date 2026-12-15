// The host calls of apu.cpp, one per platform (apu_win.cpp on Windows); not
// part of the module's interface.
#pragma once

#include "larp/core/base.h"

namespace larp::hle::apu::host {

// The calling thread (a connection's worker) at the highest normal priority.
void raise_worker_priority() noexcept;
// Gives up the rest of the thread's time slice.
void yield() noexcept;
// A plain auto-reset event without a name, initially not signalled, that the
// title waits on; null when none could be made.
[[nodiscard]] void* create_auto_reset_event() noexcept;
void set_event(void* event) noexcept;
void close_event(void* event) noexcept;
// `size` bytes aligned to `alignment`; null when there is no memory. Freed
// with aligned_free.
[[nodiscard]] void* aligned_alloc(usize size, usize alignment) noexcept;
void aligned_free(void* memory) noexcept;

}  // namespace larp::hle::apu::host
