// apps/larp mods.h: the mods folders' order, the plugin host's rule, the absent folder, the lines, and
// MFG Unlocker's choice of a backend (the release's mods.rs tests, with stand-in file names), and the
// release's own `load_folders` run over a corpus (tests/unit/apps_mods_golden.txt).
#include <cstdio>
#include <expected>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <windows.h>

#include "check.h"
#include "larp/core/platform.h"
#include "../../../apps/larp/mods.h"
#include "../../../apps/larp/mods_text.h"

using namespace larp;
namespace mods = larp::app::mods;
namespace text = larp::app::mods::text;
using mods::ModEvent;

namespace {

using namespace std::string_view_literals;

// The tests' plugin host.
constexpr std::string_view kHosts[] = {"host.dll"sv};

std::vector<std::wstring> folder(std::wstring_view dir, std::initializer_list<std::wstring_view> files) {
  std::vector<std::wstring> out;
  for (const std::wstring_view f : files) out.push_back(text::join(dir, f));
  return out;
}

struct Ran {
  std::vector<std::wstring> asked;
  std::vector<ModEvent> events;
};

// Runs `load_folders` with a stand-in loader that fails with error 126 for the file names in `failing`:
// the paths it was asked to load, in order, and the events.
Ran run(std::vector<std::vector<std::wstring>> folders, std::initializer_list<std::string_view> failing,
        std::span<const std::string_view> hosts = kHosts) {
  Ran ran;
  mods::load_folders(
      std::move(folders), hosts,
      [&](const std::wstring& path) -> std::expected<void, u32> {
        ran.asked.push_back(path);
        const std::string name = text::ascii_lower(text::lossy(text::file_name(path).value_or(L"")));
        for (const std::string_view f : failing) {
          if (text::ascii_lower(f) == name) return std::unexpected(u32{126});
        }
        return {};
      },
      [&](const ModEvent& event) { ran.events.push_back(event); });
  return ran;
}

ModEvent loaded(std::wstring_view path) { return ModEvent{ModEvent::Kind::Loaded, std::wstring(path), 0, {}}; }
ModEvent failed(std::wstring_view path, u32 code) {
  return ModEvent{ModEvent::Kind::Failed, std::wstring(path), code, {}};
}
ModEvent left(std::wstring_view asi, std::wstring_view host) {
  return ModEvent{ModEvent::Kind::LeftToHost, std::wstring(asi), 0, std::wstring(host)};
}

using Paths = std::vector<std::wstring>;
using Events = std::vector<ModEvent>;

constexpr std::wstring_view kRoot = L"C:\\Larp\\mods";
constexpr std::wstring_view kBin = L"C:\\Larp\\bin\\mods";
constexpr std::wstring_view kLocal = L"C:\\Users\\me\\AppData\\Local\\larp-neo\\mods";

std::string file_text(const Path& path) {
  std::ifstream in(path, std::ios::binary);
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::erase(text, '\r');
  return text;
}

std::wstring wide(std::string_view utf8) {
  const std::u8string u(utf8.begin(), utf8.end());
  return Path(u).native();
}

}  // namespace

// ---- the plugin host's rule ----

TEST(mods_asi_beside_a_loaded_host_are_left_to_it_whatever_their_name_sorts_as) {
  // Alpha.asi sorts before Host.dll (loaded by larp it failed with 126); HostMenu.asi sorts after it (it
  // was loaded twice).
  const Ran ran = run({folder(kRoot, {L"HostMenu.asi", L"Host.dll", L"Alpha.asi"})}, {});
  CHECK((ran.asked == Paths{L"C:\\Larp\\mods\\Host.dll"}));
  CHECK((ran.events == Events{loaded(L"C:\\Larp\\mods\\Host.dll"),
                              left(L"C:\\Larp\\mods\\Alpha.asi", L"C:\\Larp\\mods\\Host.dll"),
                              left(L"C:\\Larp\\mods\\HostMenu.asi", L"C:\\Larp\\mods\\Host.dll")}));
}

TEST(mods_when_the_host_fails_to_load_larp_loads_the_asi_itself) {
  // Host.dll missing a dependency (126): nothing will load its folder's .asi, so larp tries each, after
  // the host, as it did without a host.
  const Ran ran = run({folder(kRoot, {L"HostMenu.asi", L"Host.dll", L"Extra.asi"})}, {"Host.dll"});
  CHECK((ran.asked ==
         Paths{L"C:\\Larp\\mods\\Host.dll", L"C:\\Larp\\mods\\Extra.asi", L"C:\\Larp\\mods\\HostMenu.asi"}));
  CHECK((ran.events == Events{failed(L"C:\\Larp\\mods\\Host.dll", 126), loaded(L"C:\\Larp\\mods\\Extra.asi"),
                              loaded(L"C:\\Larp\\mods\\HostMenu.asi")}));
}

TEST(mods_the_dlls_of_a_host_folder_still_load_in_name_order) {
  const Ran ran = run({folder(kRoot, {L"zeta.dll", L"Alpha.asi", L"Host.dll", L"alpha.dll"})}, {});
  // Byte order: upper case sorts before lower case.
  CHECK((ran.asked == Paths{L"C:\\Larp\\mods\\Host.dll", L"C:\\Larp\\mods\\alpha.dll", L"C:\\Larp\\mods\\zeta.dll"}));
}

TEST(mods_the_host_is_found_whatever_its_case) {
  const Ran ran = run({folder(kRoot, {L"host.DLL", L"Alpha.ASI"})}, {});
  CHECK((ran.events == Events{loaded(L"C:\\Larp\\mods\\host.DLL"),
                              left(L"C:\\Larp\\mods\\Alpha.ASI", L"C:\\Larp\\mods\\host.DLL")}));
}

TEST(mods_without_a_host_every_dll_and_asi_is_loaded) {
  const Ran ran = run({folder(kRoot, {L"plain.dll", L"Extra.asi"})}, {"plain.dll"});
  CHECK((ran.asked == Paths{L"C:\\Larp\\mods\\Extra.asi", L"C:\\Larp\\mods\\plain.dll"}));
  CHECK((ran.events == Events{loaded(L"C:\\Larp\\mods\\Extra.asi"), failed(L"C:\\Larp\\mods\\plain.dll", 126)}));
}

TEST(mods_a_host_leaves_only_the_asi_of_its_own_folder) {
  const Ran ran = run({folder(kRoot, {L"Host.dll", L"Alpha.asi", L"helper.dll"}), folder(kLocal, {L"Other.asi"})}, {});
  CHECK((ran.events == Events{loaded(L"C:\\Larp\\mods\\Host.dll"), loaded(L"C:\\Larp\\mods\\helper.dll"),
                              left(L"C:\\Larp\\mods\\Alpha.asi", L"C:\\Larp\\mods\\Host.dll"),
                              loaded(L"C:\\Users\\me\\AppData\\Local\\larp-neo\\mods\\Other.asi")}));
}

TEST(mods_a_duplicate_host_larp_skips_does_not_leave_its_folders_asi) {
  // The second Host.dll is skipped as a duplicate, so it loads nothing: the .asi beside it is loaded by
  // larp.
  const Ran ran = run({folder(kRoot, {L"Host.dll"}), folder(kBin, {L"Host.dll", L"Plugin.asi"})}, {});
  CHECK((ran.events == Events{loaded(L"C:\\Larp\\mods\\Host.dll"), loaded(L"C:\\Larp\\bin\\mods\\Plugin.asi")}));
}

TEST(mods_a_file_name_seen_in_an_earlier_folder_is_skipped) {
  // The conflict rule: the first folder's file wins, whatever the case of the later one's name.
  const Ran ran =
      run({folder(kRoot, {L"Host.dll", L"Alpha.asi"}), folder(kLocal, {L"alpha.ASI", L"plain.dll"})}, {});
  CHECK((ran.events == Events{loaded(L"C:\\Larp\\mods\\Host.dll"),
                              left(L"C:\\Larp\\mods\\Alpha.asi", L"C:\\Larp\\mods\\Host.dll"),
                              loaded(L"C:\\Users\\me\\AppData\\Local\\larp-neo\\mods\\plain.dll")}));
}

TEST(mods_with_no_host_known_a_host_folder_is_a_folder_like_any) {
  // An explicitly empty host list loads every file in name order.
  const Ran ran = run({folder(kRoot, {L"HostMenu.asi", L"Host.dll", L"Alpha.asi"})}, {}, {});
  CHECK((ran.events == Events{loaded(L"C:\\Larp\\mods\\Alpha.asi"), loaded(L"C:\\Larp\\mods\\Host.dll"),
                              loaded(L"C:\\Larp\\mods\\HostMenu.asi")}));
}

TEST(mods_no_folder_and_empty_folders_load_nothing) {
  CHECK(run({}, {}).events.empty());
  const Ran ran = run({{}, {}, {}}, {});
  CHECK(ran.asked.empty() && ran.events.empty());
}

#ifdef LARP_MOD_HOSTS_FALLBACK
TEST(mods_vicehook_owns_only_local_asi_files_after_loading) {
  const auto hosts = mods::release_hosts();
  const auto local = folder(kRoot, {L"ViceMenu.asi", L"ViceHook.dll"});
  const Ran ran = run({local}, {}, hosts);
  CHECK((ran.asked == Paths{L"C:\\Larp\\mods\\ViceHook.dll"}));
  CHECK((ran.events == Events{loaded(L"C:\\Larp\\mods\\ViceHook.dll"),
                              left(L"C:\\Larp\\mods\\ViceMenu.asi", L"C:\\Larp\\mods\\ViceHook.dll")}));

  const Ran error = run({local}, {"ViceHook.dll"}, hosts);
  CHECK((error.events == Events{failed(L"C:\\Larp\\mods\\ViceHook.dll", 126), loaded(L"C:\\Larp\\mods\\ViceMenu.asi")}));
  const Ran other = run({folder(kRoot, {L"ViceHook.dll"}), folder(kBin, {L"ViceMenu.asi"})}, {}, hosts);
  CHECK((other.events ==
         Events{loaded(L"C:\\Larp\\mods\\ViceHook.dll"), loaded(L"C:\\Larp\\bin\\mods\\ViceMenu.asi")}));
  const Ran alone = run({folder(kRoot, {L"ViceMenu.asi"})}, {}, hosts);
  CHECK((alone.events == Events{loaded(L"C:\\Larp\\mods\\ViceMenu.asi")}));
}
#endif

// The release's own `load_folders` (cut out of its mods.rs, the host list replaced by `host.dll`) over 400
// folder sets: what it asked its loader for and every event, line for line.
TEST(mods_load_folders_is_the_releases_over_the_corpus) {
  const std::string corpus = file_text(Path(LARP_SOURCE_ROOT) / "tests/unit/apps_mods_corpus.txt");
  const std::string golden = file_text(Path(LARP_SOURCE_ROOT) / "tests/unit/apps_mods_golden.txt");
  REQUIRE(!corpus.empty() && !golden.empty());
  std::string out;
  std::vector<std::string> failing;
  std::vector<std::vector<std::wstring>> folders;
  std::wstring dir;
  usize number = 0;
  for (std::string_view rest = corpus; !rest.empty();) {
    const usize end = rest.find('\n');
    const std::string_view line = rest.substr(0, end);
    rest.remove_prefix(end == std::string_view::npos ? rest.size() : end + 1);
    if (line == "case") {
      failing.clear(), folders.clear();
    } else if (line.starts_with("fail ")) {
      failing.emplace_back(line.substr(5));
    } else if (line.starts_with("folder ")) {
      dir = wide(line.substr(7));
      folders.emplace_back();
    } else if (line.starts_with("file ")) {
      REQUIRE(!folders.empty());
      folders.back().push_back(text::join(dir, wide(line.substr(5))));
    } else if (line == "end") {
      out += "case " + std::to_string(number++) + "\n";
      std::vector<std::string> asked;
      mods::load_folders(
          std::move(folders), kHosts,
          [&](const std::wstring& path) -> std::expected<void, u32> {
            asked.push_back("ask " + text::lossy(path) + "\n");
            const std::string name = text::ascii_lower(text::lossy(text::file_name(path).value_or(L"")));
            for (const std::string& f : failing) {
              if (text::ascii_lower(f) == name) return std::unexpected(u32{126});
            }
            return {};
          },
          [&](const ModEvent& event) {
            for (const std::string& a : asked) out += a;
            asked.clear();
            const std::string path = text::lossy(event.path);
            switch (event.kind) {
              case ModEvent::Kind::Loaded:
                out += "loaded " + path + " stem " + text::file_stem(event.path) + "\n";
                break;
              case ModEvent::Kind::Failed:
                out += "failed " + path + " " + std::to_string(event.code) + "\n";
                break;
              case ModEvent::Kind::LeftToHost:
                out += "left " + path + " to " + text::lossy(event.host) + " file " +
                       text::lossy(text::file_name(event.host).value_or(L"")) + "\n";
                break;
            }
          });
      folders.clear();
    }
  }
  CHECK((number == 400));
  if (out != golden) {
    usize at = 0;
    while (at < out.size() && at < golden.size() && out[at] == golden[at]) ++at;
    const usize from = out.rfind('\n', at) == std::string::npos ? 0 : out.rfind('\n', at) + 1;
    std::printf("  first difference at byte %zu:\n   ours    %.*s\n   release %.*s\n", at,
                static_cast<int>(std::string_view(out).substr(from, 160).find('\n')), out.c_str() + from,
                static_cast<int>(std::string_view(golden).substr(from, 160).find('\n')), golden.c_str() + from);
  }
  CHECK((out == golden));
}

// ---- the folders ----

TEST(mods_folders_in_search_order) {
  CHECK((mods::mod_dirs(L"C:\\LarpNeo\\bin\\larp.exe", L"C:\\Users\\me\\AppData\\Local") ==
         Paths{L"C:\\LarpNeo\\mods", L"C:\\LarpNeo\\bin\\mods", L"C:\\Users\\me\\AppData\\Local\\larp-neo\\mods"}));
  // A program in a drive's root has no folder above its own.
  CHECK((mods::mod_dirs(L"C:\\larp.exe", std::nullopt) == Paths{L"C:\\mods"}));
  CHECK((mods::mod_dirs(L"C:\\bin\\larp.exe", std::nullopt) == Paths{L"C:\\mods", L"C:\\bin\\mods"}));
  CHECK((mods::mod_dirs(std::nullopt, L"D:\\local") == Paths{L"D:\\local\\larp-neo\\mods"}));
  CHECK(mods::mod_dirs(std::nullopt, std::nullopt).empty());
}

TEST(mods_off_switch_is_exactly_one) {
  CHECK(!mods::mods_off(std::nullopt));
  CHECK(mods::mods_off(L"1"));
  CHECK(mods::mods_off(L" 1\t"));
  CHECK(!mods::mods_off(L"0") && !mods::mods_off(L"") && !mods::mods_off(L"true") && !mods::mods_off(L"11"));
}

TEST(mods_absent_folder_is_no_folder_and_a_folder_gives_its_dll_and_asi_files) {
  std::error_code ec;
  const Path base = std::filesystem::temp_directory_path(ec) / Path(L"larp-unit-mods-" + std::to_wstring(GetCurrentProcessId()));
  REQUIRE(!ec);
  std::filesystem::remove_all(base, ec);
  // Absent: none (the folder is passed over), not an empty list.
  CHECK(!mods::mod_files(base.native()).has_value());
  CHECK(!mods::mod_files((base / "mods").native()).has_value());
  REQUIRE(std::filesystem::create_directories(base / "folder.dll", ec));
  for (const wchar_t* name : {L"b.dll", L"A.ASI", L"c.Dll", L"notes.txt", L"noext", L".asi", L"d.asi.bak"}) {
    std::ofstream(base / name) << "x";
  }
  // A file is a folder's as the mods folder: `mod_files` of a file is none.
  CHECK(!mods::mod_files((base / "b.dll").native()).has_value());
  std::optional<std::vector<std::wstring>> files = mods::mod_files(base.native());
  REQUIRE(files.has_value());
  // An empty folder is a folder with nothing in it.
  const std::optional<std::vector<std::wstring>> none = mods::mod_files((base / "folder.dll").native());
  CHECK(none.has_value() && none->empty());
  const Ran ran = run({std::move(*files)}, {});
  // The folder named like a mod and the file whose whole name is `.asi` are no mods.
  const std::wstring at = base.native() + L"\\";
  CHECK((ran.asked == Paths{at + L"A.ASI", at + L"b.dll", at + L"c.Dll"}));
  std::filesystem::remove_all(base, ec);
}

TEST(mods_event_lines_are_the_releases) {
  const mods::EventLines ok = mods::lines_of(loaded(L"C:\\Larp\\mods\\two.part.asi"));
  CHECK(!ok.warn);
  CHECK((ok.log == "mod loaded mod_name=two.part path=C:\\Larp\\mods\\two.part.asi"));
  CHECK((ok.err == "Mod two.part loaded (C:\\Larp\\mods\\two.part.asi)."));
  const mods::EventLines bad = mods::lines_of(failed(L"C:\\Larp\\mods\\plain.dll", 126));
  CHECK(bad.warn);
  CHECK((bad.log == "mod failed to load mod_name=plain path=C:\\Larp\\mods\\plain.dll error=126"));
  CHECK((bad.err == "Mod plain did not load (Windows error 126): running without it."));
  const mods::EventLines host = mods::lines_of(left(L"C:\\Larp\\mods\\Alpha.asi", L"C:\\Larp\\mods\\Host.dll"));
  CHECK(!host.warn);
  CHECK((host.log ==
         "mod left to its plugin host mod_name=Alpha path=C:\\Larp\\mods\\Alpha.asi host=C:\\Larp\\mods\\Host.dll"));
  CHECK((host.err == "Mod Alpha: left to Host.dll, which loads the .asi files beside it."));
}

// ---- texts and paths as Rust's ----

TEST(mods_text_paths_as_rusts) {
  CHECK((text::parent(L"C:\\Larp\\bin\\larp.exe") == std::optional<std::wstring>(L"C:\\Larp\\bin")));
  CHECK((text::parent(L"C:\\Larp\\bin") == std::optional<std::wstring>(L"C:\\Larp")));
  CHECK((text::parent(L"C:\\Larp") == std::optional<std::wstring>(L"C:\\")));
  CHECK(!text::parent(L"C:\\").has_value());
  CHECK(!text::parent(L"").has_value());
  CHECK((text::parent(L"larp.exe") == std::optional<std::wstring>(L"")));
  CHECK((text::parent(L"\\\\pc\\share\\bin\\larp.exe") == std::optional<std::wstring>(L"\\\\pc\\share\\bin")));
  CHECK((text::parent(L"\\\\pc\\share\\larp.exe") == std::optional<std::wstring>(L"\\\\pc\\share\\")));
  CHECK(!text::parent(L"\\\\pc\\share\\").has_value());
  CHECK((text::join(L"C:\\Larp", L"mods") == L"C:\\Larp\\mods"));
  CHECK((text::join(L"C:\\", L"mods") == L"C:\\mods"));
  CHECK((text::join(L"", L"mods") == L"mods"));
  CHECK((text::file_name(L"C:\\a\\b.dll") == std::optional<std::wstring_view>(L"b.dll")));
  CHECK(!text::file_name(L"C:\\a\\..").has_value());
  CHECK(!text::file_name(L"C:\\").has_value());
  CHECK((text::extension(L"C:\\a\\b.DLL") == std::optional<std::wstring_view>(L"DLL")));
  CHECK((text::extension(L"C:\\a\\b.tar.asi") == std::optional<std::wstring_view>(L"asi")));
  CHECK(!text::extension(L"C:\\a\\.asi").has_value());
  CHECK(!text::extension(L"C:\\a\\asi").has_value());
  CHECK((text::extension(L"C:\\a\\dll.") == std::optional<std::wstring_view>(L"")));
  CHECK((text::file_stem(L"C:\\a\\b.tar.asi") == "b.tar"));
  CHECK((text::file_stem(L"C:\\a\\.asi") == ".asi"));
  CHECK(text::file_stem(L"C:\\").empty());
}

TEST(mods_text_order_is_of_the_utf8_bytes) {
  // Upper case before lower case, and a character beyond the 16-bit ones after every 16-bit one (its
  // UTF-16 units alone would sort it before U+FF21).
  CHECK((text::compare_paths(L"C:\\m\\Zeta.asi", L"C:\\m\\alpha.asi") < 0));
  const std::wstring beyond = std::wstring(L"C:\\m\\") + static_cast<wchar_t>(0xD83D) + static_cast<wchar_t>(0xDE00);
  const std::wstring wide_a = std::wstring(L"C:\\m\\") + static_cast<wchar_t>(0xFF21);
  CHECK((text::compare_paths(wide_a, beyond) < 0));
  CHECK((text::compare_paths(beyond, wide_a) > 0));
  CHECK((text::compare_paths(L"C:\\m\\a", L"C:\\m\\a") == 0));
  // Part by part: a shorter folder name first, whatever follows it.
  CHECK((text::compare_paths(L"C:\\a\\z", L"C:\\a.b\\c") < 0));
}

TEST(mods_text_as_rusts_strings) {
  CHECK((text::trimmed(L" \t x y\r\n") == L"x y"));
  const wchar_t spaces[] = {0x00A0, 0x3000, L'x', 0x2028, 0x0085, 0};
  CHECK((text::trimmed(spaces) == L"x"));
  const wchar_t lone[] = {L'a', static_cast<wchar_t>(0xDC00), L'b', 0};
  CHECK(!text::well_formed(lone));
  CHECK((text::lossy(lone) == "a\xEF\xBF\xBD" "b"));
  CHECK((text::os_bytes(lone) == "a\xED\xB0\x80" "b"));
  const wchar_t pair[] = {static_cast<wchar_t>(0xD83D), static_cast<wchar_t>(0xDE00), 0};
  CHECK(text::well_formed(pair));
  CHECK((text::lossy(pair) == "\xF0\x9F\x98\x80"));
  CHECK((text::ascii_lower("HoSt.DLL \xC3\x9C") == "host.dll \xC3\x9C"));
}

// ---- MFG Unlocker ----

TEST(mods_mfg_switch_values) {
  CHECK(mods::mfg_enabled(L"1") && mods::mfg_enabled(L"true") && mods::mfg_enabled(L"ON") && mods::mfg_enabled(L" On "));
  CHECK(!mods::mfg_enabled(std::nullopt) && !mods::mfg_enabled(L"") && !mods::mfg_enabled(L"0"));
  CHECK(!mods::mfg_enabled(L"yes") && !mods::mfg_enabled(L"2"));
}

TEST(mods_mfg_without_the_unlocker_nothing_is_picked_or_warned_of) {
  for (const bool backend_named : {false, true}) {
    for (const bool streamline : {false, true}) {
      for (const bool proxy : {false, true}) {
        CHECK((mods::fg_choice(false, backend_named, streamline, proxy) == mods::FgChoice{}));
      }
    }
  }
}

TEST(mods_mfg_a_backend_the_user_named_is_never_replaced) {
  for (const bool streamline : {false, true}) {
    CHECK((mods::fg_choice(true, true, streamline, true) == mods::FgChoice{}));
    CHECK((mods::fg_choice(true, true, streamline, false) == mods::FgChoice{false, mods::Missing::Proxy}));
  }
}

TEST(mods_mfg_streamline_is_picked_with_the_unlocker_when_both_are_found) {
  CHECK((mods::fg_choice(true, false, true, true) == mods::FgChoice{true, std::nullopt}));
}

TEST(mods_mfg_what_is_missing_is_warned_of_and_the_backend_left) {
  CHECK((mods::fg_choice(true, false, false, true) == mods::FgChoice{false, mods::Missing::Streamline}));
  CHECK((mods::fg_choice(true, false, true, false) == mods::FgChoice{false, mods::Missing::Proxy}));
  CHECK((mods::fg_choice(true, false, false, false) == mods::FgChoice{false, mods::Missing::Both}));
}

TEST(mods_mfg_streamline_is_picked_in_one_combination_of_sixteen) {
  u32 picked = 0;
  for (u32 bits = 0; bits < 16; ++bits) {
    const auto on = [&](u32 bit) { return (bits & (1u << bit)) != 0; };
    const mods::FgChoice choice = mods::fg_choice(on(0), on(1), on(2), on(3));
    // Never both a pick and a warning.
    CHECK(!(choice.streamline && choice.warn.has_value()));
    picked += choice.streamline ? 1 : 0;
  }
  CHECK((picked == 1));
}

TEST(mods_mfg_the_warning_names_the_missing_streamline_file_and_its_folders) {
  const mods::MissingFile streamline{"sl.interposer.dll", {L"C:\\larp\\bin\\streamline", L"C:\\larp\\bin\\dlss"}};
  const std::string text = mods::fg_warning(mods::Missing::Streamline, &streamline, {});
  CHECK((text ==
         "MFG Unlocker: Streamline's sl.interposer.dll was not found (looked in: C:\\larp\\bin\\streamline, "
         "C:\\larp\\bin\\dlss), so frame generation stays on the ngx backend, where the unlocker refuses DLSS frame "
         "generation\n  put sl.interposer.dll, sl.common.dll, sl.dlss_g.dll, sl.reflex.dll and sl.pcl.dll in the "
         "streamline folder beside larp.exe, or set LARP_STREAMLINE_DIR to their folder"));
  const mods::MissingFile plugin{"sl.dlss_g.dll", {L"D:\\sl"}};
  CHECK(mods::fg_warning(mods::Missing::Streamline, &plugin, {})
            .contains("Streamline's sl.dlss_g.dll was not found (looked in: D:\\sl)"));
  // Without the layer's answer: the interposer, looked for nowhere.
  CHECK(mods::fg_warning(mods::Missing::Streamline, nullptr, {})
            .contains("Streamline's sl.interposer.dll was not found (looked in: no folder)"));
}

TEST(mods_mfg_the_warning_names_the_missing_proxy_and_where_it_was_looked_for) {
  const std::vector<std::wstring> proxy = {L"C:\\larp\\bin\\mfg\\winmm.dll", L"C:\\larp\\mfg\\winmm.dll"};
  const std::string text = mods::fg_warning(mods::Missing::Proxy, nullptr, proxy);
  CHECK((text ==
         "MFG Unlocker: its winmm.dll was not found (looked for: C:\\larp\\bin\\mfg\\winmm.dll, "
         "C:\\larp\\mfg\\winmm.dll), so it is not loaded\n  put it in the mfg folder beside larp.exe, or set "
         "LARP_MFG_UNLOCKER_DLL to the file"));
  CHECK(!text.contains("Streamline"));
}

TEST(mods_mfg_the_warning_of_both_says_each_and_what_to_do_on_indented_lines) {
  const mods::MissingFile streamline{"sl.interposer.dll", {L"C:\\larp\\bin\\streamline"}};
  const std::vector<std::wstring> proxy = {L"C:\\larp\\bin\\mfg\\winmm.dll"};
  const std::string text = mods::fg_warning(mods::Missing::Both, &streamline, proxy);
  std::vector<std::string_view> lines;
  for (std::string_view rest = text;;) {
    const usize end = rest.find('\n');
    lines.push_back(rest.substr(0, end));
    if (end == std::string_view::npos) break;
    rest.remove_prefix(end + 1);
  }
  REQUIRE((lines.size() == 4));
  CHECK(lines[0].contains("winmm.dll") && lines[2].contains("Streamline's sl.interposer.dll"));
  CHECK(!lines[0].starts_with(' ') && lines[1].starts_with("  ") && lines[2].starts_with("  ") &&
        lines[3].starts_with("  "));
}

TEST(mods_mfg_builtin_short_circuit_respects_explicit_dll_and_the_older_cards) {
  using mods::Arch;
  CHECK(mods::should_use_builtin_unlocker(false, false, Arch::Ada));
  CHECK(mods::should_use_builtin_unlocker(false, false, Arch::Blackwell));
  CHECK(mods::should_use_builtin_unlocker(false, false, Arch::Other));
  CHECK(!mods::should_use_builtin_unlocker(false, false, Arch::AmpereTuring));
  CHECK(!mods::should_use_builtin_unlocker(false, true, Arch::Ada));
  CHECK(!mods::should_use_builtin_unlocker(false, true, Arch::Blackwell));
  CHECK(!mods::should_use_builtin_unlocker(true, false, Arch::Ada));
  CHECK((mods::arch_name(Arch::AmpereTuring) == "AmpereTuring" && mods::arch_name(Arch::Other) == "Other"));
}

TEST(mods_mfg_candidates_in_order_and_the_winmm_beside_the_program_last) {
  const Paths all = mods::mfg_candidates(std::nullopt, L"C:\\LarpNeo\\bin\\larp.exe", L"C:\\L");
  CHECK((all == Paths{L"C:\\LarpNeo\\bin\\mfg\\winmm.dll", L"C:\\LarpNeo\\bin\\mfg\\MFGUnlocker.dll",
                      L"C:\\LarpNeo\\mfg\\winmm.dll", L"C:\\LarpNeo\\mfg\\MFGUnlocker.dll",
                      L"C:\\L\\larp-neo\\mfg\\winmm.dll", L"C:\\L\\larp-neo\\mfg\\MFGUnlocker.dll",
                      L"C:\\L\\larp-neo\\mfg-unlocker\\winmm.dll", L"C:\\L\\larp-neo\\mfg-unlocker\\MFGUnlocker.dll",
                      L"C:\\L\\darner\\mfg\\winmm.dll", L"C:\\L\\darner\\mfg\\MFGUnlocker.dll",
                      L"C:\\L\\darner\\mfg-unlocker\\winmm.dll", L"C:\\L\\darner\\mfg-unlocker\\MFGUnlocker.dll",
                      L"C:\\LarpNeo\\bin\\winmm.dll"}));
  // LARP_MFG_UNLOCKER_DLL alone when set; an empty value is no value.
  CHECK((mods::mfg_candidates(L"D:\\u\\x.dll", L"C:\\LarpNeo\\bin\\larp.exe", L"C:\\L") == Paths{L"D:\\u\\x.dll"}));
  CHECK((mods::mfg_candidates(L"", L"C:\\LarpNeo\\bin\\larp.exe", std::nullopt).size() == 5));
  CHECK(mods::mfg_candidates(std::nullopt, std::nullopt, std::nullopt).empty());
}
