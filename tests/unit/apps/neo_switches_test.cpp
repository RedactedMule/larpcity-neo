// apps/larp neo_switches.h: the switch file's reading and what the Neo switches set of the released
// layer's own variables. The table reports the default for each switch.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "../../../apps/larp/neo_switches.h"
#include "larp/hle/modules/gameinput.h"
#include "larp/hle/modules/gameinput/script.h"

using namespace larp;
namespace neo = larp::app::neo;

namespace {

neo::Env env_of(std::map<std::string, std::string, std::less<>> vars) {
  return [vars = std::move(vars)](std::string_view var) -> std::optional<std::string> {
    const auto at = vars.find(var);
    return at == vars.end() ? std::nullopt : std::optional<std::string>(at->second);
  };
}

using Set = std::vector<std::pair<std::string_view, std::string_view>>;

}  // namespace

TEST(neo_switches_table_names_each_switch_once) {
  const auto all = neo::switches();
  REQUIRE((all.size() == 13));
  bool counts = false;
  for (usize i = 0; i < all.size(); ++i) {
    REQUIRE(all[i].var.starts_with("LARP_NEO_"));
    if (all[i].var == "LARP_NEO_RT_COUNTS_ON_CARD") counts = all[i].unset == "automatic";
    REQUIRE(!all[i].unset.empty() && !all[i].reader.empty() && !all[i].what.empty());
    for (usize j = i + 1; j < all.size(); ++j) REQUIRE((all[i].var != all[j].var));
  }
  REQUIRE(counts);
}

TEST(neo_switch_file_preserves_synchronous_misses_with_sibling_warmup) {
  std::vector<std::string> bad;
  const auto lines = neo::switch_lines(
      "LARP_ASYNC_PIPELINES=0\n"
      "LARP_PROFILE_WARMUP=1\n"
      "LARP_PIPELINE_NEIGHBORS=siblings\n",
      &bad);
  REQUIRE(bad.empty());
  REQUIRE(lines.size() == 3);
  CHECK((lines[0].first == "LARP_ASYNC_PIPELINES" && lines[0].second == "0"));
  CHECK((lines[1].first == "LARP_PROFILE_WARMUP" && lines[1].second == "1"));
  CHECK((lines[2].first == "LARP_PIPELINE_NEIGHBORS" && lines[2].second == "siblings"));
}

TEST(neo_switch_file_takes_larp_variables_only) {
  std::vector<std::string> bad;
  const auto lines = neo::switch_lines(
      "\xEF\xBB\xBF# a measurement leg\r\n"
      "LARP_CARD_TIMES=1\r\n"
      "  LARP_LOG = info,larp_gpu::host=debug  # the card clock's split\n"
      "\n"
      "PATH=C:\\evil\n"
      "LARP_=1\n"
      "larp_lower=1\n"
      "LARP_NEO_PIPELINES_AHEAD\n"
      "LARP_EMPTY=\n",
      &bad);
  REQUIRE((lines.size() == 3));
  REQUIRE((lines[0].first == "LARP_CARD_TIMES" && lines[0].second == "1"));
  REQUIRE((lines[1].first == "LARP_LOG" && lines[1].second == "info,larp_gpu::host=debug"));
  REQUIRE((lines[2].first == "LARP_EMPTY" && lines[2].second.empty()));
  REQUIRE((bad.size() == 4));
  REQUIRE((bad[0] == "PATH=C:\\evil"));
  REQUIRE((neo::switch_lines("").empty()));
  REQUIRE((neo::switch_lines("# nothing\n\n").empty()));
}

TEST(neo_card_budget_switch_is_a_number_of_megabytes) {
  REQUIRE((!neo::card_budget_of(std::nullopt, 100000)));
  REQUIRE((neo::card_budget_of("6749", 100000) == 6749u));
  REQUIRE((neo::card_budget_of(" 6749 ", 100000) == 6749u));
  REQUIRE((!neo::card_budget_of("0", 100000)));
  REQUIRE((!neo::card_budget_of("default", 100000)));
  REQUIRE((!neo::card_budget_of("200000", 100000)));
  REQUIRE((!neo::card_budget_of("-500", 100000)));
}

TEST(neo_switches_unset_set_nothing) {
  std::vector<std::string> notes;
  REQUIRE((neo::derived(env_of({}), {.ram_gib = 127, .commit_headroom_gib = 200}, &notes).empty()));
  REQUIRE((notes.empty()));
  // Off values are off too.
  REQUIRE((neo::derived(env_of({{"LARP_NEO_KEEP_WORLD_LOAD", "0"}, {"LARP_NEO_KEEP_ALL_RAM_GB", "0"}}),
                       {.ram_gib = 127, .commit_headroom_gib = 200}, &notes)
              .empty()));
  REQUIRE((notes.empty()));
}

TEST(neo_keep_world_load_sets_the_layers_variable_unless_it_is_set) {
  const neo::Machine pc{.ram_gib = 31, .commit_headroom_gib = 20};
  REQUIRE((neo::derived(env_of({{"LARP_NEO_KEEP_WORLD_LOAD", " 1 "}}), pc) == Set{{"LARP_KEEP_WORLD_LOAD", "1"}}));
  REQUIRE((neo::derived(env_of({{"LARP_NEO_KEEP_WORLD_LOAD", "on"}}), pc) == Set{{"LARP_KEEP_WORLD_LOAD", "1"}}));
  REQUIRE((neo::derived(env_of({{"LARP_NEO_KEEP_WORLD_LOAD", "yes"}}), pc).empty()));
  // The layer's own variable, set by hand, stands (0 too).
  REQUIRE((neo::derived(env_of({{"LARP_NEO_KEEP_WORLD_LOAD", "1"}, {"LARP_KEEP_WORLD_LOAD", "0"}}), pc).empty()));
}

TEST(neo_keep_all_needs_the_memory_and_the_commit_headroom) {
  const Set keep{{"LARP_KEEP_GRAPHICS_PIPELINES", "1"}};
  const auto asked = [](std::string_view value, neo::Machine pc, std::vector<std::string>* notes = nullptr) {
    return neo::derived(env_of({{"LARP_NEO_KEEP_ALL_RAM_GB", std::string(value)}}), pc, notes);
  };
  // A PC sold with 64 GB reports 63.
  REQUIRE((asked("1", {.ram_gib = 63, .commit_headroom_gib = 80}) == keep));
  REQUIRE((asked("64", {.ram_gib = 63, .commit_headroom_gib = 80}) == keep));
  REQUIRE((asked("64", {.ram_gib = 127, .commit_headroom_gib = 64}) == keep));
  std::vector<std::string> notes;
  REQUIRE((asked("64", {.ram_gib = 31, .commit_headroom_gib = 80}, &notes).empty()));
  REQUIRE((notes.size() == 1 && notes[0].find("under 64") != std::string::npos));
  notes.clear();
  REQUIRE((asked("64", {.ram_gib = 63, .commit_headroom_gib = 40}, &notes).empty()));
  REQUIRE((notes.size() == 1 && notes[0].find("commit headroom") != std::string::npos));
  // A lower bar can be named, not under 32; other texts are said and ignored.
  REQUIRE((asked("32", {.ram_gib = 31, .commit_headroom_gib = 80}) == keep));
  notes.clear();
  REQUIRE((asked("16", {.ram_gib = 127, .commit_headroom_gib = 200}, &notes).empty()));
  REQUIRE((asked("lots", {.ram_gib = 127, .commit_headroom_gib = 200}, &notes).empty()));
  REQUIRE((notes.size() == 2));
  // The layer's own variable, set by hand, stands.
  REQUIRE((neo::derived(env_of({{"LARP_NEO_KEEP_ALL_RAM_GB", "1"}, {"LARP_KEEP_GRAPHICS_PIPELINES", "0"}}),
                       {.ram_gib = 127, .commit_headroom_gib = 200})
              .empty()));
}

namespace {

namespace gi = larp::hle::gameinput;

// The process environment is shared with the rest of the unit suite.
struct ScriptEnv {
  std::wstring saved;
  ScriptEnv() {
    if (const wchar_t* v = _wgetenv(L"LARP_INPUT_SCRIPT")) saved = v;
    _wputenv_s(L"LARP_INPUT_SCRIPT", L"");
  }
  ~ScriptEnv() { _wputenv_s(L"LARP_INPUT_SCRIPT", saved.c_str()); }
};

// A host with no pad in any slot.
class NoPad final : public gi::Source {
 public:
  std::optional<gi::PadState> pad(usize) override { return std::nullopt; }
  std::vector<gi::KeyState> keys() override { return {}; }
  gi::Rumbler rumbler() const override { return {}; }
};

// The source `script::wrap` makes of a host with no pad, and whether it is that host still (no script).
std::pair<std::unique_ptr<gi::Source>, bool> wrapped() {
  auto host = std::make_unique<NoPad>();
  const gi::Source* const was = host.get();
  auto out = gi::script::wrap(std::move(host));
  const bool same = out.get() == was;
  return {std::move(out), same};
}

std::string utf8(const std::filesystem::path& path) {
  const std::u8string text = path.u8string();
  return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

}  // namespace

// The way a bench run plays a script with no launcher edit: `LARP_INPUT_SCRIPT=<path>` in the switch file,
// whose text is UTF-8, so a path with letters past ASCII (a user folder's name) is the file's own.
TEST(neo_switch_file_names_the_input_script_by_its_utf8_path) {
  const ScriptEnv isolated;
  const std::filesystem::path dir = check::temp_dir() / std::filesystem::path(u8"neo Jo\u00e3o \u00e7\u00e3o");
  std::filesystem::create_directories(dir);
  const std::filesystem::path script = dir / "steps.txt";
  std::ofstream(script, std::ios::binary) << "0s down A\n";
  const neo::SwitchFile file = neo::set_switches("\xEF\xBB\xBFLARP_INPUT_SCRIPT=" + utf8(script) + "\r\n");
  REQUIRE((file.set.size() == 1 && file.kept.empty() && file.bad.empty()));
  CHECK((file.set[0].second == utf8(script)));
  CHECK((gi::env_path(L"LARP_INPUT_SCRIPT") == script));
  auto [source, same] = wrapped();
  CHECK((!same));
  const std::optional<gi::PadState> pad = source->pad(0);
  CHECK((pad && (pad->buttons & gi::A) != 0));
}

// A script the switch file names but that cannot be read, or has a bad line, plays nothing: the host's input
// stands. A variable the environment sets already is left as it is.
TEST(neo_switch_file_input_script_unread_or_refused_plays_nothing) {
  const ScriptEnv isolated;
  const std::filesystem::path dir = check::temp_dir() / "neo-input-refused";
  std::filesystem::create_directories(dir);
  REQUIRE((neo::set_switches("LARP_INPUT_SCRIPT=" + utf8(dir / "none.txt")).set.size() == 1));
  CHECK((wrapped().second));
  const std::filesystem::path bad = dir / "bad.txt";
  std::ofstream(bad, std::ios::binary) << "0s down A\n1s jump A\n";
  _wputenv_s(L"LARP_INPUT_SCRIPT", L"");
  REQUIRE((neo::set_switches("LARP_INPUT_SCRIPT=" + utf8(bad)).set.size() == 1));
  CHECK((wrapped().second));
  // The environment's own value stands over the file's.
  const neo::SwitchFile kept = neo::set_switches("LARP_INPUT_SCRIPT=" + utf8(dir / "other.txt"));
  CHECK((kept.set.empty() && kept.kept.size() == 1 && kept.kept[0] == "LARP_INPUT_SCRIPT"));
  CHECK((gi::env_path(L"LARP_INPUT_SCRIPT") == bad));
  _wputenv_s(L"LARP_INPUT_SCRIPT", L"");
  CHECK((wrapped().second));
}

TEST(neo_switch_file_does_not_install_a_truncated_path) {
  const ScriptEnv isolated;
  constexpr char text[] = "LARP_INPUT_SCRIPT=first.txt\0other.txt\n";
  const auto found = neo::set_switches(std::string_view(text, sizeof(text) - 1));
  CHECK(found.set.empty() && found.bad.size() == 1);
  CHECK(_wgetenv(L"LARP_INPUT_SCRIPT") == nullptr);
}
