// larp_gpu aftermath.rs: crash dumps' pure parts and switch (see aftermath.h).
#include <windows.h>

#include <filesystem>
#include <format>
#include <string>

#include "check.h"
#include "larp/gpu/aftermath.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_report.h"

using namespace larp;
namespace aftermath = larp::gpu::aftermath;

namespace {

std::filesystem::path g_folder;

void set_env(const wchar_t* name, const std::wstring& value) {
  SetEnvironmentVariableW(name, value.empty() ? nullptr : value.c_str());
}

// The folder decision reads create_calls().on_wine, so these tests must not see another test's stand-in
// (host_test's stand_in leaves on_wine=true installed; in shuffled order it can run first). Following
// host_buffers_test's Saved and host_touch_test's Saved: snapshot the calls, install the real ones
// (set_create_calls({}) merges over real_create_calls()), and restore the snapshot in the destructor, so a
// REQUIRE return restores too.
struct SavedCreateCalls {
  gpu::host::CreateCalls saved = gpu::host::create_calls();
  SavedCreateCalls() { gpu::host::set_create_calls(gpu::host::CreateCalls{}); }
  ~SavedCreateCalls() { gpu::host::set_create_calls(saved); }
};

}  // namespace

TEST(gpu_aftermath_results_are_named) {
  CHECK(aftermath::detail::ok(0));
  CHECK(!aftermath::detail::ok(0xBAD0'0001u));
  CHECK(aftermath::detail::said(0xBAD0'0003u) == "not an NVIDIA card (result 0xbad00003)");
  CHECK(aftermath::detail::said(0xBAD0'0009u) == "already initialised (result 0xbad00009)");
  CHECK(aftermath::detail::said(0x1234'0000u) == "result 0x12340000");
  CHECK(aftermath::detail::said(0xBAD0'0099u) == "result 0xbad00099");
}

TEST(gpu_aftermath_stamp_is_the_monitor_name) {
  const std::string stamp = aftermath::detail::stamp();
  REQUIRE(stamp.size() == 15);
  CHECK(stamp[8] == '_');
  for (usize i = 0; i < stamp.size(); ++i)
    if (i != 8) CHECK(stamp[i] >= '0' && stamp[i] <= '9');
}

TEST(gpu_aftermath_wanted_follows_the_switch) {
  const SavedCreateCalls saved;
  g_folder = std::filesystem::temp_directory_path() / std::format("neo-aftermath-{}", GetCurrentProcessId());
  std::filesystem::remove_all(g_folder);
  set_env(L"LARP_AFTERMATH", g_folder.wstring());
  aftermath::detail::reset();
  CHECK(aftermath::wanted());
  CHECK(aftermath::detail::folder_text() == g_folder.string());

  set_env(L"LARP_AFTERMATH", L"");
  aftermath::detail::reset();
  CHECK(!aftermath::wanted());
  std::filesystem::remove_all(g_folder);
}

TEST(gpu_aftermath_enable_makes_the_folder_and_survives_a_missing_library) {
  const SavedCreateCalls saved;
  g_folder = std::filesystem::temp_directory_path() / std::format("neo-aftermath-{}", GetCurrentProcessId());
  std::filesystem::remove_all(g_folder);
  set_env(L"LARP_AFTERMATH", g_folder.wstring());
  set_env(L"LARP_AFTERMATH_PATH", g_folder.wstring());
  aftermath::detail::reset();
  aftermath::enable();  // no GFSDK_Aftermath_Lib.x64.dll here: said, and off
  CHECK(std::filesystem::is_directory(g_folder));
  set_env(L"LARP_AFTERMATH", L"");
  set_env(L"LARP_AFTERMATH_PATH", L"");
  aftermath::detail::reset();
  std::filesystem::remove_all(g_folder);
}

TEST(gpu_aftermath_wanted_names_host_objects) {
  const SavedCreateCalls saved;
  g_folder = std::filesystem::temp_directory_path() / std::format("neo-aftermath-{}", GetCurrentProcessId());
  set_env(L"LARP_AFTERMATH", g_folder.wstring());
  aftermath::detail::reset();
  gpu::host::detail::reset_buffer_switches();
  CHECK(gpu::host::names_on());
  set_env(L"LARP_AFTERMATH", L"");
  aftermath::detail::reset();
  gpu::host::detail::reset_buffer_switches();
  CHECK(!gpu::host::names_on());
}

TEST(gpu_aftermath_install_fills_the_report_hook) {
  aftermath::install();
  CHECK(gpu::host::report_hooks().aftermath_wait_dump != nullptr);
}
