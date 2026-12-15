// audio.cpp's host calls on Windows (audio_host.h), as they were before it
// became platform-neutral.
#include <windows.h>

#include <algorithm>

#include "audio_host.h"

namespace larp::hle::audio::host {

namespace {

DWORD WINAPI thread_main(void* main) {
  reinterpret_cast<void (*)()>(main)();
  return 0;
}

}  // namespace

bool lock_pages(u8* ptr, usize size) noexcept {
  // Grow the working-set quota so VirtualLock can keep these pages.
  const HANDLE process = ::GetCurrentProcess();
  SIZE_T min = 0;
  SIZE_T max = 0;
  if (::GetProcessWorkingSetSize(process, &min, &max) != 0) {
    const usize need = std::max<usize>(saturating_mul2(size), usize{64} << 20);
    const usize new_min = saturating_add(min, need);
    const usize new_max = saturating_add(std::max<usize>(max, new_min), need);
    // This process; the sizes are the current quota plus the block.
    ::SetProcessWorkingSetSize(process, new_min, new_max);
  }
  return ::VirtualLock(ptr, size) != 0;
}

void unlock_pages(u8* ptr, usize size) noexcept { ::VirtualUnlock(ptr, size); }

bool start_thread(void (*main)()) noexcept {
  const HANDLE h = ::CreateThread(nullptr, 0, &thread_main, reinterpret_cast<void*>(main), 0, nullptr);
  if (h != nullptr) ::CloseHandle(h);
  return h != nullptr;
}

void set_thread_priority(int priority) noexcept { ::SetThreadPriority(::GetCurrentThread(), priority); }

void sleep_ms(u32 ms) noexcept { ::Sleep(ms); }

}  // namespace larp::hle::audio::host
