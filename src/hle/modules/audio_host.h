// The host calls of audio.cpp, one per platform (audio_win.cpp on Windows);
// not part of the module's interface.
#pragma once

#include "larp/core/base.h"

namespace larp::hle::audio::host {

[[nodiscard]] inline usize saturating_add(usize a, usize b) noexcept { return a > ~usize{0} - b ? ~usize{0} : a + b; }
[[nodiscard]] inline usize saturating_mul2(usize a) noexcept { return a > ~usize{0} / 2 ? ~usize{0} : a * 2; }

// Keeps a heap block of `size` bytes in the working set: grows the quota by
// at least twice the block (64 MiB at least), then locks its pages. False
// when the host refused the lock.
[[nodiscard]] bool lock_pages(u8* ptr, usize size) noexcept;
// A block lock_pages held.
void unlock_pages(u8* ptr, usize size) noexcept;
// A detached thread that runs `main`; false when none could be started.
[[nodiscard]] bool start_thread(void (*main)()) noexcept;
// The calling thread's priority, from -2 (lowest) to 2 (highest).
void set_thread_priority(int priority) noexcept;
void sleep_ms(u32 ms) noexcept;

}  // namespace larp::hle::audio::host
