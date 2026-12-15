// Full-path lookup and two-installation fixtures adapted from al-elessar's Neo #268.
// apps/larp nvprofile.h: `larp nv-profile` (nvprofile.rs at 06c7b857, with larp #4313) on a
// driver of the test's own: every call goes to the functions below, none to
// nvapi64.dll. The driver's side and most of the cases are larpcity-neo#5's.
#include <cstring>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
#include "../../../apps/larp/cli.h"
#include "../../../apps/larp/nvprofile.h"

using namespace larp;
using namespace larp::app;
namespace nv = larp::app::nvprofile;

namespace {

constexpr std::u16string_view kOurs = u"Larp (shader heap)";

struct Driver {
  // Our profile exists; `larp.exe` is in another program's profile; it is in ours.
  bool ours = false;
  bool foreign = false;
  bool owned_application = false;
  // A search that finds nothing leaves rubbish in the structure it was given.
  bool scribble_missing_app = false;
  int sessions = 0;
  int creates = 0;
  int deletes = 0;
  int adds = 0;
  int sets = 0;
  int saves = 0;
  int destroys = 0;
  i32 session_error = 0;
  i32 load_error = 0;
  i32 read_error = 0;
  i32 save_error = 0;
  i32 set_error = 0;
  i32 create_error = 0;
  i32 add_error = 0;
  i32 delete_error = 0;
  std::map<nv::Handle, u32> heaps;
  // Applications by the key searched for, ahead of the flags above: the
  // profile (none: not found), the driver's name for the application, and a
  // refusal instead.
  struct Match {
    nv::Handle profile = nullptr;
    std::u16string app;
    i32 code = 0;
  };
  std::map<std::u16string, Match> apps;
  // Every key searched for, in order.
  std::vector<std::u16string> lookups;
} driver;

// Our profile as the search by name gives it, as an application's search
// gives it (the driver need not give the same handle twice), and another
// program's.
const nv::Handle kOursByName = reinterpret_cast<nv::Handle>(usize{1});
const nv::Handle kOursByApp = reinterpret_cast<nv::Handle>(usize{3});
const nv::Handle kOther = reinterpret_cast<nv::Handle>(usize{2});
// A profile that names the game by its full path, which the driver prefers
// to a profile that names it by its bare name.
const nv::Handle kPathProfile = reinterpret_cast<nv::Handle>(usize{4});

// Whether `text` is `want` as a whole NvAPI_UnicodeString: all of its 2048
// units are read, and all after the text are zero.
bool whole(const char16_t* text, std::u16string_view want) {
  if (std::u16string_view(text, want.size()) != want) return false;
  for (usize i = want.size(); i < nv::kUnicodeLen; ++i)
    if (text[i] != 0) return false;
  return true;
}

i32 create(nv::Session* session) {
  if (driver.session_error != 0) return driver.session_error;
  ++driver.sessions;
  *session = &driver;
  return 0;
}
i32 destroy(nv::Session session) {
  CHECK(session == &driver);
  ++driver.destroys;
  return 0;
}
i32 load(nv::Session) { return driver.load_error; }
i32 save(nv::Session) {
  ++driver.saves;
  return driver.save_error;
}
i32 find(nv::Session, const char16_t* name, nv::Handle* profile) {
  CHECK(whole(name, kOurs));
  if (!driver.ours) return nv::kProfileNotFound;
  *profile = kOursByName;
  return 0;
}
i32 make(nv::Session, nv::Profile* info, nv::Handle* profile) {
  CHECK(info->version == (sizeof(nv::Profile) | 0x10000));
  CHECK(whole(info->name, kOurs));
  CHECK(info->gpu_support == 0 && info->is_predefined == 0 && info->num_apps == 0 && info->num_settings == 0);
  if (driver.create_error != 0) return driver.create_error;
  driver.ours = true;
  ++driver.creates;
  *profile = kOursByName;
  return 0;
}
i32 del(nv::Session, nv::Handle profile) {
  CHECK(profile == kOursByName);
  if (driver.delete_error != 0) return driver.delete_error;
  driver.ours = false;
  driver.owned_application = false;
  ++driver.deletes;
  return 0;
}
i32 add(nv::Session, nv::Handle profile, nv::Application* app) {
  CHECK(profile == kOursByName);
  CHECK(app->version == (sizeof(nv::Application) | 0x10000));
  CHECK(whole(app->app_name, u"larp.exe"));
  CHECK(whole(app->friendly_name, u"larp.exe"));
  CHECK(whole(app->launcher, u""));
  CHECK(app->is_predefined == 0);
  if (driver.add_error != 0) return driver.add_error;
  ++driver.adds;
  driver.owned_application = true;
  return 0;
}
i32 find_app(nv::Session, const char16_t* name, nv::Handle* profile, nv::Application* app) {
  CHECK(app->version == (sizeof(nv::Application) | 0x10000));
  usize len = 0;
  while (len < nv::kUnicodeLen && name[len] != 0) ++len;
  const std::u16string key(name, len);
  CHECK(whole(name, key));
  driver.lookups.push_back(key);
  const auto matched = [&](nv::Handle handle, std::u16string_view app_name) {
    *profile = handle;
    std::memcpy(app->app_name, app_name.data(), app_name.size() * sizeof(char16_t));
    return 0;
  };
  if (const auto found = driver.apps.find(key); found != driver.apps.end()) {
    if (found->second.code != 0) return found->second.code;
    if (found->second.profile == nullptr) return nv::kExecutableNotFound;
    return matched(found->second.profile, found->second.app);
  }
  CHECK(key == u"larp.exe" || key == u"C:\\Games\\larp.exe");
  if (driver.foreign) return matched(kOther, u"larp.exe");
  if (driver.owned_application) return matched(kOursByApp, u"larp.exe");
  if (driver.scribble_missing_app) std::memset(app, 0xAB, sizeof *app);
  return nv::kExecutableNotFound;
}
i32 set(nv::Session, nv::Handle profile, nv::Setting* setting) {
  CHECK(setting->version == (sizeof(nv::Setting) | 0x10000));
  CHECK(setting->id == nv::kShaderHeapSetting);
  CHECK(setting->kind == 0);
  CHECK(whole(setting->name, u""));
  if (driver.set_error != 0) return driver.set_error;
  ++driver.sets;
  u32 bytes = 0;
  std::memcpy(&bytes, setting->current, 4);
  driver.heaps[profile] = bytes;
  return 0;
}
i32 get(nv::Session, nv::Handle profile, u32 id, nv::Setting* setting) {
  CHECK(id == nv::kShaderHeapSetting);
  CHECK(setting->version == (sizeof(nv::Setting) | 0x10000));
  if (driver.read_error != 0) return driver.read_error;
  const auto found = driver.heaps.find(profile);
  if (found == driver.heaps.end()) return nv::kSettingNotFound;
  std::memcpy(setting->current, &found->second, 4);
  return 0;
}
i32 info(nv::Session, nv::Handle profile, nv::Profile* out) {
  CHECK(out->version == (sizeof(nv::Profile) | 0x10000));
  const std::u16string_view name = profile == kOther         ? std::u16string_view(u"Existing game")
                                   : profile == kPathProfile ? std::u16string_view(u"Game by path")
                                                             : kOurs;
  std::memcpy(out->name, name.data(), name.size() * sizeof(char16_t));
  return 0;
}

const nv::Api kApi{create, destroy, load, save, find, make, del, add, find_app, set, get, info};
const std::vector<std::string> kNames{"larp.exe"};
const std::vector<std::string> kNoExtra;

bool read_only() {
  return driver.creates == 0 && driver.adds == 0 && driver.sets == 0 && driver.deletes == 0 && driver.saves == 0 &&
         driver.sessions == driver.destroys;
}

bool has(std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; }

}  // namespace

// nvprofile.rs `a_refused_write_asks_for_an_administrator_prompt`.
TEST(nvprofile_a_refused_write_asks_for_an_administrator_prompt) {
  const std::string refused = nv::write_failed("NvAPI_DRS_SetSetting", nv::kInvalidUserPrivilege);
  CHECK(has(refused, "administrator prompt"));
  CHECK(refused.starts_with("NvAPI_DRS_SetSetting"));
  CHECK(nv::write_failed("NvAPI_DRS_SetSetting", nv::kSettingNotFound) == "NvAPI_DRS_SetSetting failed (-160)");
}

TEST(nvprofile_executable_names) {
  const std::vector<std::string> extra{"C:/games/LARP.EXE", "D:\\games\\game", " game.exe ", "", " / "};
  CHECK(nv::exe_names("neo.exe", extra) == std::vector<std::string>({"larp.exe", "neo.exe", "game.exe"}));
  CHECK(nv::exe_names(std::nullopt, {}) == std::vector<std::string>({"larp.exe"}));
  CHECK(nv::exe_names("Larp.exe", {}) == std::vector<std::string>({"larp.exe"}));
}

TEST(nvprofile_install_makes_the_profile_and_saves) {
  driver = {};
  std::string out;
  REQUIRE(nv::install(kApi, 2048, kNames, out).has_value());
  CHECK(driver.heaps[kOursByName] == 0x8000'0000u);
  CHECK(driver.creates == 1 && driver.adds == 1 && driver.saves == 1);
  CHECK(driver.sessions == 1 && driver.destroys == 1);
  CHECK(out == "larp.exe: added to \"Larp (shader heap)\"\n"
               "shader heap set to 2048 MiB. Start the game again for it to apply; `larp nv-profile --remove` takes "
               "it away.\n");
}

TEST(nvprofile_install_sets_the_heap_in_another_programs_profile_and_says_so) {
  driver = {};
  driver.ours = true;
  driver.foreign = true;
  std::string out;
  REQUIRE(nv::install(kApi, 1024, kNames, out).has_value());
  CHECK(driver.heaps[kOther] == 0x4000'0000u && driver.heaps[kOursByName] == 0x4000'0000u);
  CHECK(driver.creates == 0 && driver.adds == 0 && driver.saves == 1);
  CHECK(has(out, "larp.exe: is in the profile \"Existing game\"; the shader heap is set there (remove will not undo "
                 "that one)\n"));
}

// Ours is told by its name: the application's search gives another handle
// than the search by name did.
TEST(nvprofile_install_again_knows_its_own_profile_by_name) {
  driver = {};
  std::string out;
  REQUIRE(nv::install(kApi, 1024, kNames, out).has_value());
  out.clear();
  REQUIRE(nv::install(kApi, 2048, kNames, out).has_value());
  CHECK(driver.creates == 1 && driver.adds == 1 && driver.saves == 2);
  CHECK(driver.heaps[kOursByName] == 0x8000'0000u);
  // Not set a second time through the application's handle.
  CHECK(!driver.heaps.contains(kOursByApp));
  CHECK(has(out, "larp.exe: already in \"Larp (shader heap)\"\n"));
}

TEST(nvprofile_status_only_reads) {
  driver = {};
  driver.foreign = true;
  driver.heaps[kOther] = 0x8000'0000u;
  std::string out, warn;
  REQUIRE(nv::status(kApi, "larp.exe", kNoExtra, out, warn).has_value());
  CHECK(out == "larp.exe: profile \"Existing game\", matched application \"larp.exe\", shader "
               "heap 2048 MiB (0x80000000)\n");
  CHECK(warn.empty());
  CHECK(driver.creates == 0 && driver.adds == 0 && driver.sets == 0 && driver.deletes == 0 && driver.saves == 0);
  CHECK(driver.destroys == 1);
}

TEST(nvprofile_status_of_no_profile_and_of_no_setting) {
  driver = {};
  std::string out, warn;
  REQUIRE(nv::status(kApi, "larp.exe", kNoExtra, out, warn).has_value());
  CHECK(out == "larp.exe: in no profile, shader heap not set (the driver's 512 MiB)\n");
  driver = {};
  driver.foreign = true;
  out.clear();
  REQUIRE(nv::status(kApi, "larp.exe", kNoExtra, out, warn).has_value());
  CHECK(out == "larp.exe: profile \"Existing game\", matched application \"larp.exe\", shader "
               "heap not set (the driver's 512 MiB)\n");
  CHECK(warn.empty());
  CHECK(driver.heaps.empty() && driver.saves == 0);
}

TEST(nvprofile_the_start_reads_the_heap_and_never_writes) {
  const auto read = [] {
    std::string out, warn;
    const auto heap = nv::startup_heap(kApi, std::string("C:\\Games\\larp.exe"), out, warn);
    CHECK(warn.empty() && read_only());
    CHECK(!has(out, "Games") && !has(out, "larp.exe") && !has(out, "Existing game"));
    CHECK(!heap.read || heap.same_profile);
    return heap.read;
  };
  driver = {};
  CHECK(read() == nv::HeapRead(std::optional<u32>()));
  driver.foreign = true;
  CHECK(read() == nv::HeapRead(std::optional<u32>()));
  driver.heaps[kOther] = 0x8000'0000u;
  CHECK(read() == nv::HeapRead(std::optional<u32>(2048)));
  CHECK(driver.sessions == 3);
  driver = {};
  driver.session_error = -1;
  CHECK(!read() && driver.sessions == 0);
  driver = {};
  driver.load_error = -1;
  CHECK(!read() && driver.destroys == 1);
}

TEST(nvprofile_the_starts_log_line_and_advice) {
  CHECK(!nv::heap_line(std::nullopt).has_value());
  CHECK(nv::heap_line(nv::HeapRead(std::optional<u32>())) ==
        "shader heap: 512 MiB, the driver's default");
  CHECK(nv::heap_line(nv::HeapRead(std::optional<u32>(2048))) == "shader heap: 2048 MiB, from the driver profile");
  // advisor.rs: said for the default and for less than 1024 MiB, not without a driver.
  CHECK(nv::heap_advice(std::nullopt, std::nullopt).empty());
  CHECK(nv::heap_advice(nv::HeapRead(std::optional<u32>(1024)), std::nullopt).empty());
  CHECK(nv::heap_advice(nv::HeapRead(std::optional<u32>(2048)), std::nullopt).empty());
  const std::string advice = nv::heap_advice(nv::HeapRead(std::optional<u32>()), std::nullopt);
  CHECK(has(advice, "[advisor] NVIDIA shader heap is at default 512 MiB") && has(advice, "nv-profile --mb 2048\n"));
  const auto custom = nv::heap_advice(nv::HeapRead(std::optional<u32>(768)), std::nullopt);
  CHECK(has(custom, "768 MiB") && !has(custom, "default 512 MiB"));
  // `LARP_NO_ADVISOR=1`, trimmed; another value does not silence it.
  CHECK(nv::heap_advice(nv::HeapRead(std::optional<u32>()), " 1 ").empty());
  CHECK(nv::heap_advice(nv::HeapRead(std::optional<u32>()), "0") == advice);
  CHECK(nv::heap_advice(nv::HeapRead(std::optional<u32>()), "") == advice);
}

TEST(nvprofile_remove_takes_only_our_profile_and_once) {
  driver = {};
  driver.ours = true;
  driver.foreign = true;
  std::string out;
  REQUIRE(nv::remove(kApi, out).has_value());
  CHECK(driver.deletes == 1 && driver.saves == 1 && driver.heaps.empty());
  CHECK(out == "removed the profile \"Larp (shader heap)\"; the driver's own settings apply again\n");
  out.clear();
  REQUIRE(nv::remove(kApi, out).has_value());
  CHECK(driver.deletes == 1 && driver.saves == 1);
  CHECK(out == "there is no profile \"Larp (shader heap)\": nothing to remove\n");
  CHECK(driver.sessions == 2 && driver.destroys == 2);
}

TEST(nvprofile_an_error_gives_the_session_back_and_saves_nothing) {
  std::string out;
  driver = {};
  driver.session_error = -6;
  std::string warn;
  auto done = nv::status(kApi, "larp.exe", kNoExtra, out, warn);
  REQUIRE(!done.has_value());
  CHECK(done.error() == "NvAPI_DRS_CreateSession failed (-6)");
  CHECK(driver.destroys == 0);

  driver = {};
  driver.load_error = -1;
  done = nv::status(kApi, "larp.exe", kNoExtra, out, warn);
  REQUIRE(!done.has_value());
  CHECK(done.error() == "NvAPI_DRS_LoadSettings failed (-1)");
  CHECK(driver.destroys == 1 && driver.saves == 0);

  driver = {};
  driver.set_error = -42;
  done = nv::install(kApi, 1024, kNames, out);
  REQUIRE(!done.has_value());
  CHECK(done.error() == "NvAPI_DRS_SetSetting failed (-42)");
  CHECK(driver.destroys == 1 && driver.saves == 0);

  // A size that is not offered: the driver is not asked at all.
  driver = {};
  done = nv::install(kApi, 512, kNames, out);
  REQUIRE(!done.has_value());
  CHECK(done.error() == "--mb 512: use 1024 or 2048");
  CHECK(driver.sessions == 0 && driver.creates == 0);
  CHECK(out.empty());
}

// The driver refuses outside an administrator prompt at whichever write
// comes first: each says how to go on.
TEST(nvprofile_every_refused_write_asks_for_an_administrator_prompt) {
  struct Case {
    i32 Driver::*error;
    std::string_view call;
    bool remove;
  };
  const Case cases[] = {
      {&Driver::create_error, "NvAPI_DRS_CreateProfile", false},
      {&Driver::set_error, "NvAPI_DRS_SetSetting", false},
      {&Driver::add_error, "NvAPI_DRS_CreateApplication(larp.exe)", false},
      {&Driver::save_error, "NvAPI_DRS_SaveSettings", false},
      {&Driver::delete_error, "NvAPI_DRS_DeleteProfile", true},
      {&Driver::save_error, "NvAPI_DRS_SaveSettings", true},
  };
  for (const Case& c : cases) {
    driver = {};
    driver.ours = c.remove;
    driver.*c.error = nv::kInvalidUserPrivilege;
    std::string out;
    const auto done = c.remove ? nv::remove(kApi, out) : nv::install(kApi, 1024, kNames, out);
    REQUIRE(!done.has_value());
    CHECK(done.error().starts_with(c.call));
    CHECK(has(done.error(), "(-137)") && has(done.error(), "administrator prompt"));
    CHECK(driver.destroys == 1);
    // Nothing says the heap was set or the profile removed.
    CHECK(!has(out, "shader heap set") && !has(out, "removed"));
  }
}

TEST(nvprofile_a_search_that_found_nothing_leaves_no_rubbish_in_what_is_added) {
  driver = {};
  driver.scribble_missing_app = true;
  std::string out;
  REQUIRE(nv::install(kApi, 1024, kNames, out).has_value());
  CHECK(driver.adds == 1 && driver.saves == 1);
}

TEST(nvprofile_lookup_keys_are_full_paths_or_bare_names) {
  const std::pair<std::string_view, std::string_view> keys[] = {
      {"\\\\?\\C:\\Games \xC3\xBC\\larp.exe", "C:\\Games \xC3\xBC\\larp.exe"},
      {"C:/Games \xC3\xBC/larp.exe", "C:\\Games \xC3\xBC\\larp.exe"},
      {"\\\\?\\UNC\\server\\share\\larp.exe", "\\\\server\\share\\larp.exe"},
      {"//server/share/larp.exe", "\\\\server\\share\\larp.exe"},
      {"runner", "runner.exe"},
      {"Larp.EXE", "Larp.EXE"},
  };
  for (const auto& [in, want] : keys) CHECK(nv::lookup_name(in) == want);
  using namespace std::string_view_literals;
  for (const auto bad : {"C:larp.exe"sv, "C:"sv, "C:\\"sv, "\\Games\\larp.exe"sv, "Games\\larp.exe"sv,
                         "\\\\.\\pipe\\larp"sv, "\\\\?\\GLOBALROOT\\Device\\larp"sv, "\\\\?\\C:"sv,
                         "\\\\?\\C:\\"sv, "\\\\?\\C:\\Games.\\larp.exe"sv, "\\\\?\\C:\\Games \\larp.exe"sv,
                         "C:\\Games\\..\\larp.exe"sv, "C:\\.\\larp.exe"sv, "C:\\Games\\\\larp.exe"sv,
                         "\\\\?\\C:\\NUL.exe"sv, "C:\\CON .exe"sv, "NUL"sv, "com1.exe"sv, "C:\\game:stream"sv,
                         "foo\0bar.exe"sv, ""sv, "."sv, ".."sv, "\xFF.exe"sv, "C:\\game.exe "sv,
                         "\\\\"sv, "\\\\server"sv, "\\\\server\\"sv, "\\\\\\share\\x.exe"sv,
                         "\\\\server\\\\x.exe"sv, "\\\\server\\share"sv, "\\\\server\\share\\"sv,
                         "\\\\?\\UNC\\server"sv, "\\\\?\\UNC\\server\\share"sv, "\\\\?\\UNC\\server\\share\\"sv,
                         "\\\\?\\UNC\\\\share\\x.exe"sv, "\\\\?\\UNC\\server\\\\x.exe"sv})
    CHECK(!nv::lookup_name(bad).has_value());

  // 2047 UTF-16 units fit with a terminator. The supplementary character needs two.
  const std::string fits = "C:\\" + std::string(2038, 'a') + "\xF0\x9F\xA6\x80.exe";
  CHECK(nv::lookup_name(fits) == fits);
  CHECK(!nv::lookup_name(fits + "x").has_value());
  CHECK(nv::lookup_name(std::string(2043, 'a')).has_value());
  CHECK(!nv::lookup_name(std::string(2044, 'a')).has_value());
}

TEST(nvprofile_status_names_keep_the_folders) {
  const std::string own = "C:\\Games\\larp.exe";
  const std::vector<std::string> extra{"D:\\Games\\larp.exe", "larp.exe", "c:/games/LARP.EXE"};
  const auto names = nv::status_names(own, extra);
  REQUIRE(names.has_value());
  CHECK(*names == std::vector<std::string>({own, "D:\\Games\\larp.exe", "larp.exe"}));
  CHECK(nv::exe_names(own, extra) == std::vector<std::string>({"larp.exe"}));
  driver = {};
  std::string out, warn;
  const auto refused = nv::status(kApi, own, std::vector<std::string>{"\\\\.\\pipe\\larp"}, out, warn);
  CHECK(!refused && driver.sessions == 0 && out.empty() && warn.empty() && read_only());
}

// Two installations share a basename. Status and startup must always read each installation's own heap.
TEST(nvprofile_two_copies_with_one_name_read_their_own_profiles) {
  const std::string first = "C:\\Games\\larp.exe";
  const std::string second = "D:\\Other Games\\larp.exe";
  driver = {};
  driver.apps[u"C:\\Games\\larp.exe"] = {kPathProfile, u"C:\\Games\\larp.exe"};
  driver.apps[u"D:\\Other Games\\larp.exe"] = {kOther, u"D:\\Other Games\\larp.exe"};
  driver.apps[u"larp.exe"] = {kOursByApp, u"larp.exe"};
  driver.heaps[kPathProfile] = 0x4000'0000u;
  driver.heaps[kOther] = 0x8000'0000u;
  std::string out, warn;
  REQUIRE(nv::status(kApi, first, std::vector<std::string>{second}, out, warn).has_value());
  CHECK(out == "C:\\Games\\larp.exe: profile \"Game by path\", matched application \"C:\\Games\\larp.exe\", "
               "shader heap 1024 MiB (0x40000000)\n"
               "D:\\Other Games\\larp.exe: profile \"Existing game\", matched application "
               "\"D:\\Other Games\\larp.exe\", shader heap 2048 MiB (0x80000000)\n");
  CHECK(has(warn, first) && has(warn, second) && read_only());
  CHECK(driver.lookups == std::vector<std::u16string>({u"C:\\Games\\larp.exe", u"larp.exe",
                                                       u"D:\\Other Games\\larp.exe", u"larp.exe"}));
  for (const auto& [own, mb] : {std::pair<std::string, u32>{first, 1024}, std::pair<std::string, u32>{second, 2048}}) {
    out.clear();
    warn.clear();
    const auto heap = nv::startup_heap(kApi, own, out, warn);
    CHECK(heap.read == nv::HeapRead(std::optional<u32>(mb)) && !heap.same_profile);
    CHECK(out == "nvidia         shader heap: " + std::to_string(mb) + " MiB, from the driver profile\n");
    CHECK(!has(warn, own) && !has(warn, "larp.exe") && has(warn, "same profile") && read_only());
  }
  // The second copy now has no match, even though the basename and the first copy have profiles.
  driver.apps[u"D:\\Other Games\\larp.exe"] = {};
  driver.heaps[kOursByApp] = 0x8000'0000u;
  const auto other = nv::startup_heap(kApi, second, out, warn);
  CHECK(other.read == nv::HeapRead(std::optional<u32>()) && !other.same_profile);
  CHECK(nv::heap_advice(other, std::nullopt).empty() && read_only());
}

TEST(nvprofile_preserves_the_path_heap_if_the_basename_is_ambiguous_or_fails) {
  const std::string own = "\\\\server\\share\\larp.exe";
  for (const auto& bare : {Driver::Match{kPathProfile, u"larp.exe"}, Driver::Match{kOther, u"larp.exe"},
                          Driver::Match{}, Driver::Match{nullptr, u"", -5}}) {
    driver = {};
    driver.apps[u"\\\\server\\share\\larp.exe"] = {kPathProfile, u"private matched application"};
    driver.apps[u"larp.exe"] = bare;
    driver.heaps[kPathProfile] = 768u << 20;
    driver.heaps[kOther] = 2048u << 20;
    const bool same = bare.profile == kPathProfile;
    std::string out, warn;
    const auto heap = nv::startup_heap(kApi, own, out, warn);
    CHECK(heap.read == nv::HeapRead(std::optional<u32>(768)) && heap.same_profile == same);
    CHECK(out == "nvidia         shader heap: 768 MiB, from the driver profile\n");
    CHECK(warn.empty() == same && !has(warn, "server") && !has(warn, "private") && !has(warn, "larp.exe"));
    CHECK(has(nv::heap_advice(heap, std::nullopt), "--mb 2048") == same);
    CHECK(nv::heap_advice(heap, "1").empty());
    out.clear();
    warn.clear();
    REQUIRE(nv::status(kApi, own, kNoExtra, out, warn).has_value());
    CHECK(has(out, "768 MiB") && has(out, "private matched application") && warn.empty() == same && read_only());
  }
}

TEST(nvprofile_start_errors_are_private_and_do_not_fall_back_to_the_basename) {
  const auto unknown = [](const std::expected<std::string, std::string>& path) {
    std::string out, warn;
    const auto heap = nv::startup_heap(kApi, path, out, warn);
    CHECK(!heap.read && !heap.same_profile && nv::heap_advice(heap, std::nullopt).empty());
    CHECK(out.empty() && warn == "nvidia         effective shader heap unknown\n" && read_only());
  };
  driver = {};
  unknown(std::unexpected<std::string>("private path C:\\Users\\name\\larp.exe"));
  unknown(std::string("larp.exe"));
  unknown(std::string("C:\\"));
  unknown(std::string("C:\\") + std::string(nv::kUnicodeLen, 'x'));
  CHECK(driver.sessions == 0);
  driver.apps[u"C:\\Games\\larp.exe"] = {nullptr, u"", -5};
  driver.apps[u"larp.exe"] = {kOursByApp, u"larp.exe"};
  unknown(std::string("C:\\Games\\larp.exe"));
  CHECK(driver.lookups == std::vector<std::u16string>({u"C:\\Games\\larp.exe"}));
  driver.apps[u"C:\\Games\\larp.exe"] = {kPathProfile, u"private application"};
  driver.read_error = -9;
  unknown(std::string("C:\\Games\\larp.exe"));
  CHECK(driver.sessions == 2 && driver.lookups.size() == 2);
}

TEST(nvprofile_start_does_not_advise_a_changed_install_name) {
  for (const auto& [file, key] : {std::pair{"C:\\game", u"C:\\game"}, std::pair{"C:\\ game.exe", u"C:\\ game.exe"}}) {
    driver = {};
    driver.apps[key] = {};
    std::string out, warn;
    const auto heap = nv::startup_heap(kApi, std::string(file), out, warn);
    CHECK(heap.read && !heap.same_profile && nv::heap_advice(heap, std::nullopt).empty());
    CHECK(driver.lookups.size() == 1 && read_only());
  }
}

// main.rs `nv_profile_remove_rejects_install_and_executable_arguments`, and the options' spelling.
TEST(nvprofile_command_line) {
  const auto parse_of = [](std::vector<std::string> args) { return parse(args); };
  auto cli = parse_of({"nv-profile"});
  REQUIRE(cli.has_value());
  CHECK(cli->command == Command::NvProfile && !cli->nv_profile.mb && !cli->nv_profile.remove &&
        cli->nv_profile.exes.empty());
  cli = parse_of({"nv-profile", "--mb=2048", "--exe", "foo", "--exe=bar"});
  REQUIRE(cli.has_value());
  CHECK(cli->command == Command::NvProfile && cli->nv_profile.mb == 2048u && !cli->nv_profile.remove);
  CHECK(cli->nv_profile.exes == std::vector<std::string>({"foo", "bar"}));
  cli = parse_of({"nv-profile", "--remove"});
  REQUIRE(cli.has_value());
  CHECK(cli->nv_profile.remove && !cli->nv_profile.mb);
  CHECK(parse_of({"nv-profile", "--mb", "1024", "--exe", "other.exe"}).has_value());
  // `--remove` with `--mb` or `--exe`, in either order.
  for (const char* option : {"--mb", "--exe"}) {
    const char* const value = std::string_view(option) == "--mb" ? "1024" : "other.exe";
    for (const auto& args : {std::vector<std::string>{"nv-profile", "--remove", option, value},
                             std::vector<std::string>{"nv-profile", option, value, "--remove"}}) {
      const auto refused = parse(args);
      REQUIRE(!refused.has_value());
      CHECK(has(refused.error(), "'--remove' cannot be used with"));
    }
  }
  // Any number is taken here; `install` says which sizes there are.
  cli = parse_of({"nv-profile", "--mb", "512"});
  CHECK(cli.has_value() && cli->nv_profile.mb == 512u);
  CHECK(!parse_of({"nv-profile", "--mb", "4294967296"}).has_value());
  CHECK(!parse_of({"nv-profile", "--mb", "big"}).has_value());
  CHECK(!parse_of({"nv-profile", "--mb"}).has_value());
  CHECK(!parse_of({"nv-profile", "--exe"}).has_value());
  CHECK(!parse_of({"nv-profile", "--remove=true"}).has_value());
  CHECK(!parse_of({"nv-profile", "--remove", "--remove"}).has_value());
  CHECK(!parse_of({"nv-profile", "--mb", "1024", "--mb", "2048"}).has_value());
  CHECK(!parse_of({"nv-profile", "larp.exe"}).has_value());
  CHECK(!parse_of({"nv-profile", "--size", "1024"}).has_value());
  CHECK(parse_of({"nv-profile", "--help"})->command == Command::Help);
}
