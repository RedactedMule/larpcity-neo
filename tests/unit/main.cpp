#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>
#include <process.h>
#include <windows.h>
#ifndef _WIN32_LEAN_AND_MEAN
#define _WIN32_LEAN_AND_MEAN
#endif
#include <crtdbg.h>
#include "check.h"

namespace check {
std::vector<Case>& cases() { static std::vector<Case> c; return c; }
int failures = 0;
bool stop = false;

namespace {
namespace fs = std::filesystem;
bool g_temp_made = false, g_work_made = false;
// What runs that are over left in `under`: a run cannot remove a file a test of
// its own still holds open, so the next run there does it.
void drop_dead_runs(const fs::path& under) {
  static constexpr std::wstring_view kPrefix = L"larp-unit-";
  std::vector<fs::path> dead;
  std::error_code ec;
  for (fs::directory_iterator it(under, ec), end; !ec && it != end; it.increment(ec)) {
    const std::wstring name = it->path().filename().native();
    if (!name.starts_with(kPrefix) || name.size() == kPrefix.size() || name.size() > kPrefix.size() + 9) continue;
    unsigned long pid = 0;
    bool number = true;
    for (const wchar_t c : std::wstring_view(name).substr(kPrefix.size())) {
      number = number && c >= L'0' && c <= L'9';
      pid = pid * 10 + static_cast<unsigned long>(c - L'0');
    }
    if (!number) continue;
    // Over: no process has the number. (One that cannot be asked counts as running.)
    bool over = false;
    if (const HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid)) {
      DWORD code = 0;
      over = GetExitCodeProcess(process, &code) != 0 && code != STILL_ACTIVE;
      CloseHandle(process);
    } else {
      over = GetLastError() == ERROR_INVALID_PARAMETER;
    }
    if (over) dead.push_back(it->path());
  }
  for (const fs::path& dir : dead) fs::remove_all(dir, ec);
}
fs::path own_dir(const fs::path& under) {
  drop_dead_runs(under);
  const fs::path dir = under / ("larp-unit-" + std::to_string(_getpid()));
  std::error_code ec;
  fs::remove_all(dir, ec);  // a process id comes round again
  fs::create_directories(dir, ec);
  return dir;
}
void drop_own_dirs() {
  std::error_code ec;
  if (g_temp_made) fs::remove_all(temp_dir(), ec);
  if (g_work_made) fs::remove_all(work_dir(), ec);
}
}  // namespace

const fs::path& temp_dir() {
  static const fs::path dir = (g_temp_made = true, own_dir(fs::temp_directory_path()));
  return dir;
}
const fs::path& work_dir() {
  static const fs::path dir = (g_work_made = true, own_dir(fs::current_path()));
  return dir;
}
}  // namespace check

// larp_unit [filter] [--exact] [--reverse] [--shuffle=<seed>] [--list]
//   filter           only the tests whose name contains it (--exact: is it)
//   --reverse        the tests in the reverse of their registered order
//   --shuffle=<seed> in an order made from the seed
//   --list           the names in registered order, nothing run
// The last three are for finding tests that depend on the tests run before them: every test has to pass alone
// and in any order.
int main(int argc, char** argv) {
#ifdef _DEBUG
  // Assertions go to stderr, never a modal dialog: an unattended run (CI,
  // agent-driven) must fail with text on the console, not block on a popup.
  _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
  _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
  _CrtSetReportMode(_CRT_ERROR, _CRTDBG_MODE_FILE);
  _CrtSetReportFile(_CRT_ERROR, _CRTDBG_FILE_STDERR);
#endif
  const char* filter = nullptr;
  bool exact = false, reverse = false, list = false, shuffle = false;
  unsigned long long seed = 0;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--exact")) exact = true;
    else if (!std::strcmp(argv[i], "--reverse")) reverse = true;
    else if (!std::strcmp(argv[i], "--list")) list = true;
    else if (!std::strncmp(argv[i], "--shuffle=", 10)) shuffle = true, seed = std::strtoull(argv[i] + 10, nullptr, 10);
    else filter = argv[i];
  }
  std::vector<check::Case> order = check::cases();
  if (reverse) std::reverse(order.begin(), order.end());
  if (shuffle) {
    // splitmix64 and a Fisher-Yates pass: the same order for a seed on every machine.
    const auto next = [&seed] {
      unsigned long long z = (seed += 0x9e3779b97f4a7c15ull);
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
      return z ^ (z >> 31);
    };
    for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[next() % i]);
  }
  if (list) {
    for (const auto& c : order) std::puts(c.name);
    return 0;
  }
  int run = 0, failed_cases = 0;
  for (const auto& c : order) {
    if (filter && (exact ? std::strcmp(c.name, filter) != 0 : !std::strstr(c.name, filter))) continue;
    const int before = check::failures;
    c.fn();
    ++run;
    const bool ok = check::failures == before;
    if (!ok) ++failed_cases;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", c.name);
    std::fflush(stdout);
  }
  std::printf("\n%d tests, %d failed\n", run, failed_cases);
  check::drop_own_dirs();
  return failed_cases ? 1 : 0;
}
