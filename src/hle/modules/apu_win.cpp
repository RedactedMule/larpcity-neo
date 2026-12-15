// apu.cpp's host calls on Windows (apu_host.h), as they were before it
// became platform-neutral.
#include <malloc.h>
#include <windows.h>

#include "apu_host.h"

namespace larp::hle::apu::host {

void raise_worker_priority() noexcept { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST); }

void yield() noexcept { Sleep(0); }

void* create_auto_reset_event() noexcept { return CreateEventW(nullptr, FALSE, FALSE, nullptr); }

void set_event(void* event) noexcept { SetEvent(event); }

void close_event(void* event) noexcept { CloseHandle(event); }

void* aligned_alloc(usize size, usize alignment) noexcept { return _aligned_malloc(size, alignment); }

void aligned_free(void* memory) noexcept { _aligned_free(memory); }

}  // namespace larp::hle::apu::host
