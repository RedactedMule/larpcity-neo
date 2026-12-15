#include "larp/loader/stacks.h"

#include <windows.h>

#include <tlhelp32.h>
#include <winternl.h>

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <format>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/platform.h"
#include "larp/loader/crash.h"

namespace larp::stacks {
namespace {

void eprintln(const std::string& text) noexcept {
  std::fwrite(text.data(), 1, text.size(), stderr);
  std::fputc('\n', stderr);
  std::fflush(stderr);
}

// THREAD_BASIC_INFORMATION (ntddk).
struct BasicInfo {
  i32 exit_status;
  const uptr* teb;
  uptr client_id[2];
  uptr affinity;
  i32 priority;
  i32 base_priority;
};

constexpr THREADINFOCLASS kThreadBasicInformation = static_cast<THREADINFOCLASS>(0);
constexpr THREADINFOCLASS kThreadQuerySetWin32StartAddress = static_cast<THREADINFOCLASS>(9);

// The most of a stack copied for a walk (frames_of), and the zeros after.
constexpr usize kCopyBytes = usize{512} << 10;
constexpr usize kCopySlack = usize{64} << 10;

struct Frames {
  std::vector<u64> frames;
  i32 priority = 0;
  i32 base = 0;
};

// The thread's frames and its current and base scheduling priority (0-31).
Frames frames_of(HANDLE th) {
  Frames out;
  out.frames.reserve(crash::kMaxFrames);
  // The copy's buffer is made now, before the suspend below (a suspended
  // thread may hold the heap's lock).
  thread_local std::vector<u8> copy(kCopyBytes + kCopySlack);
  BasicInfo info{};
  // Writes `info`, whose layout and size are the system's.
  const NTSTATUS status =
      NtQueryInformationThread(th, kThreadBasicInformation, &info, static_cast<ULONG>(sizeof info), nullptr);
  if (status != 0 || info.teb == nullptr) return out;
  // The TEB of a live thread of this process: its NT_TIB holds the stack
  // base at +8 and the stack limit at +0x10.
  const uptr high = info.teb[1];
  const uptr low = info.teb[2];
  // GetThreadContext wants a 16-byte aligned context.
  alignas(16) CONTEXT context{};
  context.ContextFlags = CONTEXT_FULL;
  out.priority = info.priority;
  out.base = info.base_priority;
  // The stack is copied while the thread is suspended and unwound after the
  // resume, in the copy (crash::unwind_copy): unwinding the live stack can
  // read pages the thread never committed and fault. The read goes through
  // the kernel, which fails where memory is missing instead of faulting; the
  // buffer was made before the suspend.
  std::optional<usize> got;
  // Suspends, reads and resumes a thread that is not this one; nothing
  // between suspend and resume allocates or takes a lock the thread could
  // hold.
  if (SuspendThread(th) == static_cast<DWORD>(-1)) return out;
  if (GetThreadContext(th, &context) != 0) {
    const uptr rsp = static_cast<uptr>(context.Rsp);
    const usize want = std::min<usize>(high > rsp ? high - rsp : 0, kCopyBytes);
    SIZE_T read = 0;
    const bool ok = rsp >= low && want > 0 &&
                    ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(rsp), copy.data(), want,
                                      &read) != 0;
    got = ok ? want : static_cast<usize>(read);
  }
  ResumeThread(th);
  if (got) {
    std::fill(copy.begin() + static_cast<std::ptrdiff_t>(*got), copy.end(), u8{0});
    crash::unwind_copy(context, copy, *got, out.frames);
  }
  return out;
}

uptr start_of(HANDLE th) noexcept {
  uptr start = 0;
  // Writes one pointer-sized start address.
  NtQueryInformationThread(th, kThreadQuerySetWin32StartAddress, &start, static_cast<ULONG>(sizeof start), nullptr);
  return start;
}

std::string name_of(HANDLE th) {
  PWSTR name = nullptr;
  // The system allocates the string; we free it with LocalFree.
  if (GetThreadDescription(th, &name) < 0 || name == nullptr) return {};
  std::string text = crash::detail::utf8(std::wstring_view(name));
  LocalFree(name);
  return text;
}

struct Schedule {
  std::vector<u64> times;  // nanoseconds from the start
  u64 start_ns = 0;
};

DWORD WINAPI run_schedule(void* param) {
  Schedule* schedule = static_cast<Schedule*>(param);
  detail::run_schedule(schedule->times, schedule->start_ns);
  delete schedule;
  return 0;
}

}  // namespace


void dump_stacks_on_schedule() {
  const DWORD need = GetEnvironmentVariableA("LARP_STACKS", nullptr, 0);
  if (need == 0) return;
  std::string list(need, '\0');
  const DWORD got = GetEnvironmentVariableA("LARP_STACKS", list.data(), need);
  if (got >= need) return;
  list.resize(got);

  Schedule* schedule = new (std::nothrow) Schedule;
  if (schedule == nullptr) return;
  schedule->times = detail::parse_times(list);
  schedule->start_ns = thread::now_ns();
  const HANDLE th = CreateThread(nullptr, 0, &run_schedule, schedule, 0, nullptr);
  if (th == nullptr) {
    delete schedule;
    return;
  }
  CloseHandle(th);
}

void dump_stacks() {
  // Plain queries and a snapshot of this process's threads.
  const DWORD me = GetCurrentThreadId();
  const DWORD process = GetCurrentProcessId();
  const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
  if (snapshot == INVALID_HANDLE_VALUE) return;
  std::vector<DWORD> ids;
  THREADENTRY32 entry{};
  entry.dwSize = static_cast<DWORD>(sizeof entry);
  for (BOOL more = Thread32First(snapshot, &entry); more != 0; more = Thread32Next(snapshot, &entry)) {
    if (entry.th32OwnerProcessID == process && entry.th32ThreadID != me) ids.push_back(entry.th32ThreadID);
  }
  CloseHandle(snapshot);
  eprintln(std::format("larp: stacks of {} threads", ids.size()));
  for (const DWORD id : ids) {
    // Opens a thread of our own process.
    const HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, id);
    if (th == nullptr) continue;
    const Frames f = frames_of(th);
    eprintln(std::format("  thread {} \"{}\" start {} priority {} (base {})", static_cast<u32>(id), name_of(th),
                         crash::locate(start_of(th)), f.priority, f.base));
    for (usize i = 0; i < f.frames.size(); ++i) {
      eprintln(std::format("    #{:<2} {}", i, crash::locate(static_cast<uptr>(f.frames[i]))));
    }
    CloseHandle(th);
  }
}

}  // namespace larp::stacks
