#include <windows.h>

#include <synchapi.h>

#include <cstring>

#include "larp/core/platform.h"

#pragma comment(lib, "synchronization.lib")

namespace larp {

namespace {

DWORD win_prot(vm::Prot p) noexcept {
  switch (p) {
    case vm::Prot::None:
      return PAGE_NOACCESS;
    case vm::Prot::R:
      return PAGE_READONLY;
    case vm::Prot::RW:
      return PAGE_READWRITE;
    case vm::Prot::RX:
      return PAGE_EXECUTE_READ;
    case vm::Prot::RWX:
      return PAGE_EXECUTE_READWRITE;
  }
  return PAGE_NOACCESS;
}

vm::Prot from_win(DWORD p) noexcept {
  switch (p & 0xFF) {
    case PAGE_READONLY:
      return vm::Prot::R;
    case PAGE_READWRITE:
    case PAGE_WRITECOPY:
      return vm::Prot::RW;
    case PAGE_EXECUTE_READ:
    case PAGE_EXECUTE:
      return vm::Prot::RX;
    case PAGE_EXECUTE_READWRITE:
    case PAGE_EXECUTE_WRITECOPY:
      return vm::Prot::RWX;
    default:
      return vm::Prot::None;
  }
}

Error last_error() noexcept { return Error{Errc::Platform, static_cast<i32>(GetLastError()), 0}; }

const SYSTEM_INFO& sysinfo() noexcept {
  static const SYSTEM_INFO si = [] {
    SYSTEM_INFO s;
    GetSystemInfo(&s);
    return s;
  }();
  return si;
}

}  // namespace

namespace vm {

usize page_size() noexcept { return sysinfo().dwPageSize; }
usize granularity() noexcept { return sysinfo().dwAllocationGranularity; }

Result<void*> reserve(usize size, void* at, u32 flags) noexcept {
  DWORD type = MEM_RESERVE;
  if (flags & kWriteWatch) type |= MEM_WRITE_WATCH;
  if (flags & kTopDown) type |= MEM_TOP_DOWN;
  void* p = VirtualAlloc(at, size, type, PAGE_NOACCESS);
  if (!p) return std::unexpected(last_error());
  if (at && p != at) {
    VirtualFree(p, 0, MEM_RELEASE);
    return err(Errc::OutOfRange);
  }
  return p;
}

Result<void*> reserve_near(uptr target, usize size, usize reach) noexcept {
  const usize g = granularity();
  const uptr lo_bound = reinterpret_cast<uptr>(sysinfo().lpMinimumApplicationAddress);
  const uptr hi_bound = reinterpret_cast<uptr>(sysinfo().lpMaximumApplicationAddress);
  const uptr lo = target > reach + lo_bound ? target - reach : lo_bound;
  const uptr hi = target + reach < hi_bound ? target + reach : hi_bound;
  // Walk free regions outward from the target: the nearest fit wins, so
  // patch pages stay close to the code they serve.
  for (uptr step = 0; step <= reach; step += g) {
    for (int side = 0; side < 2; ++side) {
      const uptr cand = align_up(side ? target + step : (target > step ? target - step : 0), g);
      if (cand < lo || cand + size > hi) continue;
      MEMORY_BASIC_INFORMATION mbi;
      if (!VirtualQuery(reinterpret_cast<void*>(cand), &mbi, sizeof mbi)) continue;
      if (mbi.State != MEM_FREE) {
        // Skip the whole occupied region in one step on this side.
        continue;
      }
      const uptr region_end = reinterpret_cast<uptr>(mbi.BaseAddress) + mbi.RegionSize;
      if (cand + size > region_end) continue;
      if (void* p = VirtualAlloc(reinterpret_cast<void*>(cand), size, MEM_RESERVE, PAGE_NOACCESS)) return p;
    }
  }
  return err(Errc::NotFound);
}

Result<void> commit(void* at, usize size, Prot prot) noexcept {
  if (!VirtualAlloc(at, size, MEM_COMMIT, win_prot(prot))) return std::unexpected(last_error());
  return {};
}

Result<void> protect(void* at, usize size, Prot prot, Prot* old) noexcept {
  DWORD was = 0;
  if (!VirtualProtect(at, size, win_prot(prot), &was)) return std::unexpected(last_error());
  if (old) *old = from_win(was);
  return {};
}

Result<void> patch_code(void* at, usize len, FunctionRef<void()> write, std::optional<Prot> after) noexcept {
  if (len == 0) return {};
  DWORD was = 0;
  if (VirtualProtect(at, len, PAGE_EXECUTE_READWRITE, &was) == 0) return std::unexpected(last_error());
  write();
  DWORD ignored = 0;
  VirtualProtect(at, len, after ? win_prot(*after) : was, &ignored);
  FlushInstructionCache(GetCurrentProcess(), at, len);
  return {};
}

void decommit(void* at, usize size) noexcept {
#pragma warning(suppress : 6250)  // decommit without release is intended
  VirtualFree(at, size, MEM_DECOMMIT);
}

void release(void* at) noexcept { VirtualFree(at, 0, MEM_RELEASE); }

Result<usize> written(void* base, usize size, std::span<void*> pages_out, bool reset, bool* more) noexcept {
  ULONG_PTR count = pages_out.size();
  DWORD gran = 0;
  const UINT r = GetWriteWatch(reset ? WRITE_WATCH_FLAG_RESET : 0, base, size, pages_out.data(), &count, &gran);
  if (r != 0) return std::unexpected(last_error());
  if (more) *more = count == pages_out.size();
  return static_cast<usize>(count);
}

}  // namespace vm

namespace thread {

u32 current_id() noexcept { return GetCurrentThreadId(); }

void set_name(std::string_view name) noexcept {
  wchar_t w[64];
  const int n = MultiByteToWideChar(CP_UTF8, 0, name.data(), static_cast<int>(name.size() < 63 ? name.size() : 63), w, 63);
  w[n > 0 ? n : 0] = 0;
  SetThreadDescription(GetCurrentThread(), w);
}

void wait_on(const std::atomic<u32>& a, u32 expected, u32 timeout_ms) noexcept {
  WaitOnAddress(const_cast<std::atomic<u32>*>(&a), &expected, sizeof(u32), timeout_ms);
}
void wake_one(const std::atomic<u32>& a) noexcept { WakeByAddressSingle(const_cast<std::atomic<u32>*>(&a)); }
void wake_all(const std::atomic<u32>& a) noexcept { WakeByAddressAll(const_cast<std::atomic<u32>*>(&a)); }

u64 ticks() noexcept {
  LARGE_INTEGER t;
  QueryPerformanceCounter(&t);
  return static_cast<u64>(t.QuadPart);
}

double ticks_to_ns(u64 t) noexcept {
  static const double ns_per_tick = [] {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    return 1e9 / static_cast<double>(f.QuadPart);
  }();
  return static_cast<double>(t) * ns_per_tick;
}

u64 now_ns() noexcept { return static_cast<u64>(ticks_to_ns(ticks())); }

bool under_wine() noexcept {
  static const bool wine = [] {
    HMODULE ntdll = GetModuleHandleA("ntdll.dll");
    return ntdll && GetProcAddress(ntdll, "wine_get_version") != nullptr;
  }();
  return wine;
}

}  // namespace thread

MappedFile::MappedFile(MappedFile&& o) noexcept
    : data_(std::exchange(o.data_, nullptr)),
      size_(std::exchange(o.size_, 0)),
      file_(std::exchange(o.file_, nullptr)),
      mapping_(std::exchange(o.mapping_, nullptr)) {}

MappedFile& MappedFile::operator=(MappedFile&& o) noexcept {
  if (this != &o) {
    close();
    data_ = std::exchange(o.data_, nullptr);
    size_ = std::exchange(o.size_, 0);
    file_ = std::exchange(o.file_, nullptr);
    mapping_ = std::exchange(o.mapping_, nullptr);
  }
  return *this;
}

MappedFile::~MappedFile() { close(); }

void MappedFile::close() noexcept {
  if (data_) UnmapViewOfFile(data_);
  if (mapping_) CloseHandle(mapping_);
  if (file_ && file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
  data_ = nullptr;
  mapping_ = file_ = nullptr;
  size_ = 0;
}

Result<MappedFile> MappedFile::open_read(const Path& path) noexcept {
  MappedFile m;
  m.file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL, nullptr);
  if (m.file_ == INVALID_HANDLE_VALUE) {
    m.file_ = nullptr;
    return std::unexpected(Error{Errc::Io, static_cast<i32>(GetLastError()), 0});
  }
  LARGE_INTEGER size;
  if (!GetFileSizeEx(m.file_, &size)) return std::unexpected(last_error());
  if (size.QuadPart == 0) return m;  // empty file: an empty view
  m.mapping_ = CreateFileMappingW(m.file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!m.mapping_) return std::unexpected(last_error());
  m.data_ = static_cast<const u8*>(MapViewOfFile(m.mapping_, FILE_MAP_READ, 0, 0, 0));
  if (!m.data_) return std::unexpected(last_error());
  m.size_ = static_cast<usize>(size.QuadPart);
  return m;
}

Result<void> write_file_atomic(const Path& path, std::span<const u8> bytes) noexcept {
  Path tmp = path;
  tmp += L".tmp";
  tmp += std::to_wstring(GetCurrentProcessId());
  tmp += L"-";
  tmp += std::to_wstring(GetCurrentThreadId());
  HANDLE f = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (f == INVALID_HANDLE_VALUE) return std::unexpected(Error{Errc::Io, static_cast<i32>(GetLastError()), 0});
  usize at = 0;
  while (at < bytes.size()) {
    const DWORD chunk = static_cast<DWORD>(bytes.size() - at > (1u << 30) ? (1u << 30) : bytes.size() - at);
    DWORD wrote = 0;
    if (!WriteFile(f, bytes.data() + at, chunk, &wrote, nullptr) || wrote == 0) {
      const Error e = last_error();
      CloseHandle(f);
      DeleteFileW(tmp.c_str());
      return std::unexpected(e);
    }
    at += wrote;
  }
  const bool flushed = FlushFileBuffers(f) != 0;
  CloseHandle(f);
  if (!flushed || !MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
    const Error e = last_error();
    DeleteFileW(tmp.c_str());
    return std::unexpected(e);
  }
  return {};
}

}  // namespace larp
