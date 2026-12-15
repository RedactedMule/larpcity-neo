// XGameSave's host file calls on Windows (xgamesave_io.h), as they were
// before xgamesave.cpp became platform-neutral.
#include <windows.h>

#include <algorithm>

#include "xgamesave_io.h"

namespace larp::hle::xgamesave::io {

namespace {

std::error_code last_error() { return {static_cast<int>(::GetLastError()), std::system_category()}; }

}  // namespace

// Creates (or replaces) the file, writes it and flushes it to disk.
std::error_code write_file(const Path& path, std::span<const u8> data) {
  const HANDLE file = ::CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) return last_error();
  std::error_code ec;
  while (!data.empty()) {
    const DWORD chunk = static_cast<DWORD>(std::min<usize>(data.size(), usize{1} << 30));
    DWORD written = 0;
    if (::WriteFile(file, data.data(), chunk, &written, nullptr) == 0) {
      ec = last_error();
      break;
    }
    if (written == 0) {
      ec = std::make_error_code(std::errc::io_error);
      break;
    }
    data = data.subspan(written);
  }
  if (!ec && ::FlushFileBuffers(file) == 0) ec = last_error();
  ::CloseHandle(file);
  return ec;
}

std::expected<std::vector<u8>, std::error_code> read_file(const Path& path, std::optional<usize> exact_size) {
  const HANDLE file = ::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) return std::unexpected(last_error());
  LARGE_INTEGER size{};
  if (::GetFileSizeEx(file, &size) == 0) {
    const std::error_code ec = last_error();
    ::CloseHandle(file);
    return std::unexpected(ec);
  }
  // Check the size of fixed records before allocating for a damaged file.
  if (exact_size && static_cast<usize>(size.QuadPart) != *exact_size) {
    ::CloseHandle(file);
    return std::unexpected(std::make_error_code(std::errc::message_size));
  }
  std::vector<u8> out(static_cast<usize>(size.QuadPart));
  usize done = 0;
  while (done < out.size()) {
    const DWORD chunk = static_cast<DWORD>(std::min<usize>(out.size() - done, usize{1} << 30));
    DWORD got = 0;
    if (::ReadFile(file, out.data() + done, chunk, &got, nullptr) == 0) {
      const std::error_code ec = last_error();
      ::CloseHandle(file);
      return std::unexpected(ec);
    }
    if (got == 0) break;
    done += got;
  }
  out.resize(done);
  ::CloseHandle(file);
  return out;
}

std::error_code rename_over(const Path& from, const Path& to) {
  if (::MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING) == 0) return last_error();
  return {};
}

// Seconds since the Unix epoch of the file's last write; 0 if unknown.
i64 modified_seconds(const Path& path) {
  WIN32_FILE_ATTRIBUTE_DATA data{};
  if (::GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &data) == 0) return 0;
  const u64 ticks = (u64{data.ftLastWriteTime.dwHighDateTime} << 32) | data.ftLastWriteTime.dwLowDateTime;
  constexpr u64 kEpoch = 116'444'736'000'000'000ull;
  if (ticks < kEpoch) return 0;
  return static_cast<i64>((ticks - kEpoch) / 10'000'000ull);
}

std::optional<std::string> utf8(const Path& name, bool strict) {
  const std::wstring_view wide = name.native();
  if (wide.empty()) return std::string();
  const DWORD flags = strict ? WC_ERR_INVALID_CHARS : 0;
  const int size = static_cast<int>(wide.size());
  const int n = ::WideCharToMultiByte(CP_UTF8, flags, wide.data(), size, nullptr, 0, nullptr, nullptr);
  if (n <= 0) return std::nullopt;
  std::string out(static_cast<usize>(n), '\0');
  if (::WideCharToMultiByte(CP_UTF8, flags, wide.data(), size, out.data(), n, nullptr, nullptr) != n) {
    return std::nullopt;
  }
  return out;
}

}  // namespace larp::hle::xgamesave::io
