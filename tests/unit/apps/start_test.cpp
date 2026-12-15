// apps/larp start.h: what `larp run` reads and decides before the title's
// image is touched (run.rs and main.rs at 06c7b857), and the settings' side
// of it (the menu's own file).
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>

#include "check.h"
#include "../../../apps/larp/cli.h"
#include "../../../apps/larp/start.h"
#include "larp/hle/settings.h"
#include "larp/hle/modules/gameinput/controls.h"

using namespace larp;
namespace start = larp::app::start;
namespace settings = larp::hle::settings;
namespace controls = larp::hle::gameinput::controls;
namespace fs = std::filesystem;

namespace {

struct Scratch {
  Path dir;
  explicit Scratch(const char* name) : dir(check::temp_dir() / name) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
  }
  ~Scratch() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

void write(const Path& path, std::string_view text) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

}  // namespace

// run.rs `pipeline_residency_tests`.
TEST(start_residency_is_opt_in_and_environment_overrides_the_settings_file) {
  using start::keep_graphics_pipelines;
  CHECK(!keep_graphics_pipelines(std::nullopt, std::nullopt));
  CHECK(!keep_graphics_pipelines(std::nullopt, "default"));
  CHECK(!keep_graphics_pipelines(std::nullopt, "off"));
  CHECK(keep_graphics_pipelines(std::nullopt, "on"));
  CHECK(keep_graphics_pipelines(L"1", "off"));
  CHECK(!keep_graphics_pipelines(L"0", "on"));
  CHECK(!keep_graphics_pipelines(L"invalid", "on"));
  // cmd's `set NAME=1 && larp ...` keeps the space before `&&`.
  CHECK(keep_graphics_pipelines(L"1 ", std::nullopt));
  CHECK(keep_graphics_pipelines(L" 1\t", "off"));
  CHECK(!keep_graphics_pipelines(L"0 ", "on"));
  CHECK(!keep_graphics_pipelines(L"", "on"));
  CHECK(!keep_graphics_pipelines(L"11", std::nullopt));
}

TEST(start_pipelines_dir) {
  const Scratch scratch("larp-unit-start-pipelines");
  Config cfg;
  cfg.cache_dir = scratch.dir / "cache";
  cfg.data_dir = scratch.dir / "data";
  const Path file = scratch.dir / "settings.ini";
  _wputenv_s(L"LARP_PIPELINE_CACHE_DIR", L"");
  // Neither asks: the cache's folder.
  auto dir = start::pipelines_dir(cfg, file);
  REQUIRE(dir.has_value());
  CHECK(*dir == cfg.cache_dir / "pipelines" && fs::is_directory(*dir));
  // The layer's parser must keep the whole folder name until the closing quote.
  for (const Path& named : {scratch.dir / "my pso", scratch.dir / "O'Brien" / "my #1; pso"}) {
    const std::u8string named8 = named.u8string();
    write(file, "[layer]\npipeline_cache_dir = \"" + std::string(named8.begin(), named8.end()) + "\" ; mine\n");
    dir = start::pipelines_dir(cfg, file);
    REQUIRE(dir.has_value());
    CHECK(*dir == named && fs::is_directory(named));
  }
  // The environment's before it.
  const Path by_env = scratch.dir / "env pso";
  _wputenv_s(L"LARP_PIPELINE_CACHE_DIR", (L"\"" + by_env.wstring() + L"\" ").c_str());
  dir = start::pipelines_dir(cfg, file);
  REQUIRE(dir.has_value());
  CHECK(*dir == by_env && fs::is_directory(by_env));
  // One inside the source tree is said and the cache's is used.
  const Path inside = Path(LARP_SOURCE_ROOT) / "pipelines-never-made";
  _wputenv_s(L"LARP_PIPELINE_CACHE_DIR", inside.c_str());
  write(file, "pipeline_cache_dir = default\n");
  dir = start::pipelines_dir(cfg, file);
  REQUIRE(dir.has_value());
  CHECK(*dir == cfg.cache_dir / "pipelines" && !fs::exists(inside));
  _wputenv_s(L"LARP_PIPELINE_CACHE_DIR", L"");
}

TEST(start_menu_file_values) {
  CHECK(settings::menu_value_in("console = series-s\r\n prompts=keys \n", "console") == std::string("series-s"));
  CHECK(settings::menu_value_in("console = series-s\r\n prompts=keys \n", "prompts") == std::string("keys"));
  // The last line of a key; lines without a key or a value are none.
  CHECK(settings::menu_value_in("a = 1\na = 2\n", "a") == std::string("2"));
  CHECK(!settings::menu_value_in("a =\n= 3\nplain\n", "a").has_value());
  CHECK(!settings::menu_value_in("", "a").has_value());

  const Scratch scratch("larp-unit-start-menu");
  const Path file = scratch.dir / "settings.ini";
  CHECK(!settings::menu_value(file, "console").has_value());
  CHECK(!settings::chosen_console(file).has_value());
  write(scratch.dir / "menu_style.ini", "console = series-s\n");
  CHECK(settings::chosen_console(file) == true);
  write(scratch.dir / "menu_style.ini", "console = series-x\n");
  CHECK(settings::chosen_console(file) == false);
  write(scratch.dir / "menu_style.ini", "console = one\n");
  CHECK(!settings::chosen_console(file).has_value());
  settings::console_from_command_line(true);
  CHECK(settings::console_was_from_command_line());
  settings::console_from_command_line(false);
  CHECK(!settings::console_was_from_command_line());
}

TEST(start_menu_reads_quoted_and_commented_choices_together) {
  const Scratch scratch("larp-unit-start-menu-quotes");
  const Path settings_file = scratch.dir / "settings.ini";
  const Path menu_file = scratch.dir / "menu_style.ini";
  write(settings_file, "mfg_unlocker = 1\n");
  CHECK(!settings::menu_value(settings_file, "mfg_unlocker"));
  write(menu_file, "\xEF\xBB\xBF" "console = \"series-s\" ; a comment\n"
                   "mfg_unlocker = 0\nmfg_unlocker = \"1\" # selected\nmfg_unlocker = ; blank\n"
                   "fg_backend = streamline ; runtime\ncontrols = \"mnk\"\n"
                   "stream_budget = \"3000\" # MB\ncard_budget = 5000 ; MB\n");
  const auto menu = settings::read_menu(settings_file);
  CHECK(menu.value("mfg_unlocker") == "1");
  CHECK(!menu.value("MFG_UNLOCKER"));
  CHECK(menu.value("fg_backend") == "streamline");
  CHECK(menu.value("controls") == "mnk");
  CHECK(menu.value("stream_budget") == "3000" && menu.value("card_budget") == "5000");
  CHECK(settings::chosen_console(settings_file) == true);
  // One read yields stable choices even if an editor replaces the file.
  write(menu_file, "controls = pad\n");
  CHECK(menu.value("controls") == "mnk" && settings::menu_value(settings_file, "controls") == "pad");
  CHECK(settings::menu_value_in("a = \"keep #1; text\" ; comment\n", "a") == "keep #1; text");
  CHECK(settings::menu_value_in("a = alias\na = \"\"\n", "a") == "alias");
  CHECK(!settings::menu_value_in("# a = 1\n; a = 2\n", "a"));
}

static bool environment_equals(const wchar_t* key, std::wstring_view expected) {
  const wchar_t* value = _wgetenv(key);
  return value != nullptr && std::wstring_view(value) == expected;
}

TEST(start_menu_choices) {
  // The table: 18 variables, each value the menu writes and what it sets.
  CHECK(start::menu_vars().size() == 18);
  const auto option = [](std::string_view key) -> const start::MenuVar& {
    for (const start::MenuVar& o : start::menu_vars())
      if (o.key == key) return o;
    return start::menu_vars()[0];
  };
  CHECK(start::menu_var_value(option("perf_overlay"), "1") == std::string_view("medium"));
  CHECK(start::menu_var_value(option("perf_overlay"), "mini") == std::string_view("mini"));
  CHECK(!start::menu_var_value(option("perf_overlay"), "0").has_value());
  CHECK(option("advisor").var == "LARP_NO_ADVISOR");
  CHECK(start::menu_var_value(option("advisor"), "0") == std::string_view("1"));
  CHECK(!start::menu_var_value(option("advisor"), "1").has_value());
  CHECK(!start::menu_var_value(option("panel_scale"), "100").has_value());
  CHECK(start::menu_var_value(option("panel_small_detail"), "0") == std::string_view("0"));

  const Scratch scratch("larp-unit-start-choices");
  const Path file = scratch.dir / "settings.ini";
  write(scratch.dir / "menu_style.ini",
        "controls = \"mnk\" ; keyboard\nprompts = keys\nds_lightbar = green\n"
        "stream_budget = \"6000\" # MB\ncard_budget = 0\n");
  _wputenv_s(L"LARP_CONTROLS", L"");
  _wputenv_s(L"LARP_DS_LIGHTBAR", L"");
  // What the environment sets stays.
  _wputenv_s(L"LARP_PROMPTS", L"xbox");
  auto budgets = start::menu_choices_at(file, std::nullopt, std::nullopt);
  CHECK(budgets.first == 6000u && !budgets.second);
  CHECK(environment_equals(L"LARP_CONTROLS", L"mnk"));
  CHECK(environment_equals(L"LARP_PROMPTS", L"xbox"));
  CHECK(_wgetenv(L"LARP_DS_LIGHTBAR") == nullptr);
  CHECK(settings::was_set_by_menu("LARP_CONTROLS") && !settings::was_set_by_menu("LARP_PROMPTS"));
  // The command line's budgets before the menu's.
  budgets = start::menu_choices_at(file, 2000, 8000);
  CHECK(budgets.first == 2000u && budgets.second == 8000u);
  _wputenv_s(L"LARP_CONTROLS", L"");
  _wputenv_s(L"LARP_PROMPTS", L"");

  // A blank variable chooses nothing, as its readers take it: the menu's
  // choice is used (upstream larp #5152).
  for (const wchar_t* value : {static_cast<const wchar_t*>(nullptr), L"", L" ", L"\t", L" \r", L"\u3000\u00A0"})
    CHECK(!start::env_chooses(value));
  for (const wchar_t* value : {L"pad", L" mnk ", L"0"}) CHECK(start::env_chooses(value));
  _wputenv_s(L"LARP_CONTROLS", L" ");
  _wputenv_s(L"LARP_PROMPTS", L"\t");
  budgets = start::menu_choices_at(file, std::nullopt, std::nullopt);
  CHECK(environment_equals(L"LARP_CONTROLS", L"mnk"));
  CHECK(environment_equals(L"LARP_PROMPTS", L"keys"));
  CHECK(settings::was_set_by_menu("LARP_CONTROLS") && settings::was_set_by_menu("LARP_PROMPTS"));
  _wputenv_s(L"LARP_CONTROLS", L"");
  _wputenv_s(L"LARP_PROMPTS", L"");
}

// A blank variable with no choice saved in the F10 menu: nothing is set from the menu, the blank value stays
// as the environment gave it, and its reader takes it as unset (the controls' default, Auto). Also with a menu
// file that saved other choices but not these.
TEST(start_a_blank_variable_with_no_menu_choice_keeps_the_default) {
  const Scratch scratch("larp-unit-start-blank-no-choice");
  const Path file = scratch.dir / "settings.ini";
  _wputenv_s(L"LARP_CONTROLS", L" ");
  _wputenv_s(L"LARP_PROMPTS", L"\t");
  for (const bool has_menu_file : {false, true}) {
    if (has_menu_file) write(scratch.dir / "menu_style.ini", "stream_budget = 6000\nds_lightbar = green\n");
    const auto budgets = start::menu_choices_at(file, std::nullopt, std::nullopt);
    CHECK(budgets.first == (has_menu_file ? std::optional<u64>(6000) : std::nullopt) && !budgets.second);
    CHECK(environment_equals(L"LARP_CONTROLS", L" "));
    CHECK(environment_equals(L"LARP_PROMPTS", L"\t"));
  }
  CHECK(controls::parse_mode(" ") == controls::Mode::Auto);
  CHECK(controls::parse_mode(" ") == controls::parse_mode(""));
  _wputenv_s(L"LARP_CONTROLS", L"");
  _wputenv_s(L"LARP_PROMPTS", L"");
}

// main.rs `config_distinguishes_a_game_file_from_its_directory`.
TEST(start_describe_game_dir) {
  const Path dir = Path(LARP_SOURCE_ROOT);
  const std::u8string shown = dir.u8string();
  CHECK(start::describe_game_dir(dir) == std::string(shown.begin(), shown.end()));
  CHECK(start::describe_game_dir(dir / "CMakeLists.txt").find("expected a directory") != std::string::npos);
  CHECK(start::describe_game_dir(dir / "no-such-folder").ends_with("  (does not exist)"));
  CHECK(start::describe_game_dir(std::nullopt) == "(not set)");
}

// run.rs `quiet_title_watchdog_tests`: dropping the guard stops and joins its
// worker; while it lives the flag is set again.
TEST(start_quiet_title_watchdog) {
  CHECK(start::title_watchdog_off("0") && start::title_watchdog_off(" 0 "));
  CHECK(!start::title_watchdog_off(std::nullopt) && !start::title_watchdog_off("1") && !start::title_watchdog_off(""));
  volatile unsigned char flag = 0x40;
  {
    const start::QuietTitleWatchdog guard(reinterpret_cast<uptr>(&flag));
    for (int i = 0; i < 2000 && flag != 0x41; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(flag == 0x41);
  }
  flag = 0;
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  CHECK(flag == 0);
}

// LARP_RESIDENCY_BY_CARD (larp/hle/perf_switch.h): the rule alone. The user's
// value always wins; a value of blanks is no value; under 7 GiB the layer's
// residency priorities are turned off, only with the switch on.
TEST(start_residency_priority_follows_the_card_only_when_asked_and_unset) {
  using start::ResidencyChoice;
  using start::residency_by_card;
  constexpr u64 kGiB = u64{1} << 30;
  // Switch off: nothing is ever set (the old behaviour, the oracle).
  for (const u64 bytes : {u64{0}, 4 * kGiB, 6 * kGiB, 7 * kGiB - 1, 7 * kGiB, 8 * kGiB, 32 * kGiB}) {
    const start::ResidencyDecision d = residency_by_card(false, std::nullopt, bytes);
    CHECK(!d.set_off);
    CHECK(d.choice == ResidencyChoice::SwitchOff);
  }
  // Switch on: off under 7 GiB, left from there.
  CHECK(residency_by_card(true, std::nullopt, 6 * kGiB).set_off);
  CHECK(residency_by_card(true, std::nullopt, 6 * kGiB).choice == ResidencyChoice::LowMemoryOff);
  CHECK(residency_by_card(true, std::nullopt, 7 * kGiB - 1).set_off);
  CHECK(!residency_by_card(true, std::nullopt, 7 * kGiB).set_off);
  CHECK(residency_by_card(true, std::nullopt, 8 * kGiB).choice == ResidencyChoice::Left);
  // The user's value, whatever it says, on any card.
  for (const std::wstring_view user : {L"0", L"1", L" 0 ", L"off", L"anything"}) {
    for (const u64 bytes : {4 * kGiB, 12 * kGiB}) {
      const start::ResidencyDecision d = residency_by_card(true, user, bytes);
      CHECK(!d.set_off);
      CHECK(d.choice == ResidencyChoice::UserSet);
    }
  }
  // Empty or blanks: not set.
  CHECK(residency_by_card(true, L"", 6 * kGiB).set_off);
  CHECK(residency_by_card(true, L"  \t", 6 * kGiB).set_off);
  CHECK(!residency_by_card(false, L" ", 6 * kGiB).set_off);
  // No card found: nothing is set.
  CHECK(!residency_by_card(true, std::nullopt, std::nullopt).set_off);
  CHECK(residency_by_card(true, std::nullopt, std::nullopt).choice == ResidencyChoice::UnknownCard);
  // The query itself answers on a PC with a card (none in a session without
  // one, which is not a failure).
  if (const std::optional<start::Card> card = start::first_card()) {
    CHECK(!card->name.empty());
    CHECK(card->vendor != 0);
  }
}

TEST(start_log_level_tolerates_cmd_whitespace) {
  CHECK(app::parse_log_level("debug ") == Level::Debug);
  CHECK(app::parse_log_level("\t gpu=error ,\t warn\t, trace") == Level::Warn);
  CHECK(app::parse_log_level(" ,invalid, error ,debug") == Level::Error);
  CHECK(app::parse_log_level("gpu=debug, trace,debug") == Level::Trace);
  CHECK(app::parse_log_level(" \t, gpu=trace ,  ") == Level::Info);
  CHECK(app::parse_log_level("") == Level::Info);
}
