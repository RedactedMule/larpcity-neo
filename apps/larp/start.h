// What `larp run` reads and decides before the title's image is touched
// (port of the parts of apps/larp run.rs and main.rs at 06c7b857 that are
// not hooks): the pipelines folder, graphics pipeline residency, the start
// options chosen in the settings menu, the title's watchdog switch, and
// `larp config`'s line for the game folder. Apart from the title's image
// they need nothing of a run, so the unit tests link them.
#pragma once

#include <condition_variable>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "larp/core/base.h"
#include "larp/core/config.h"

namespace larp::app::start {

// Whether warmed graphics pipelines stay resident:
// `LARP_KEEP_GRAPHICS_PIPELINES` when set, else `keep_graphics_pipelines` in
// settings.ini (`on`). The variable is read trimmed (cmd's `set NAME=1 && ...`
// leaves `1 `). Any value but `0` or `1` is off, and is said.
[[nodiscard]] bool keep_graphics_pipelines(std::optional<std::wstring_view> env, std::optional<std::string_view> setting);

// The folder compiled pipelines are kept in: `LARP_PIPELINE_CACHE_DIR`, else
// `pipeline_cache_dir` of the title's settings file (read here, before the
// title starts), else the cache's `pipelines`. A folder asked for that is
// inside the source tree or cannot be made is said once, and the cache's is
// used. Says the folder on stdout when it is not the cache's.
[[nodiscard]] Result<Path> pipelines_dir(const Config& cfg, const Path& settings);

// One start option of the settings menu that is an environment variable:
// the menu file's key, the variable, and the values taken (file's, variable's).
struct MenuVar {
  std::string_view key;
  std::string_view var;
  std::span<const std::pair<std::string_view, std::string_view>> values;
};
[[nodiscard]] std::span<const MenuVar> menu_vars() noexcept;
// What `var` is set to for the menu file's `value` of `key`; none for a value
// the option does not have.
[[nodiscard]] std::optional<std::string_view> menu_var_value(const MenuVar& option, std::string_view value) noexcept;

// Whether a start option's variable, of the value `value` (null: unset),
// chooses for it: set and not blank (Unicode white space, as Rust's `trim`).
// Every reader of these variables takes a blank value (cmd keeps the space of
// `set LARP_CONTROLS= && ...`) as unset, so it does not keep `larp run` from
// taking the menu's choice (upstream larp #5152).
[[nodiscard]] bool env_chooses(const wchar_t* value) noexcept;

// The start options chosen in the settings menu (its own file beside the
// title's settings file, hle::settings::menu_value): each variable the
// environment does not set (or sets blank) is set from it, each budget the command line does
// not give is taken from it. Run before the title; says each on stdout.
[[nodiscard]] std::pair<std::optional<u64>, std::optional<u64>> menu_choices(const Path& exe, std::optional<u64> stream,
                                                                             std::optional<u64> card);
// The same against a settings file's path (the tests').
[[nodiscard]] std::pair<std::optional<u64>, std::optional<u64>> menu_choices_at(const Path& settings,
                                                                                std::optional<u64> stream,
                                                                                std::optional<u64> card);

// LARP_RESIDENCY_PRIORITY by the card's memory (design/LESSONS-FROM-LARP.md
// action 9; larp #1450, #3285, #3764).
//
// The layer's residency priorities (render targets and work heaps HIGH,
// upload and read-back heaps LOW) went on by default upstream with no
// measurement. On 6 GiB cards users bisected a regression to them: 18.35 fps
// with them, 21.64 fps with LARP_RESIDENCY_PRIORITY=0 (p95 64.1 -> 53.2 ms,
// an RTX 3060 6 GB, two rounds). An 8 GiB card measured the other way round
// (24.9 fps on, 21.8 off), a 7,956 MiB laptop card gained from them, and a
// 12 GiB card showed no difference. Upstream's #3764 (off under 7 GiB of
// dedicated memory, unless set) was approved, then closed for #4211: on some
// 8 GiB AMD cards the host's budget for the process is under 7 GiB, and a
// rule by the budget is still a draft. So here: the rule of #3764, by the
// card's dedicated memory, behind LARP_RESIDENCY_BY_CARD (off by default
// until a 6 GiB card has run Neo's gate both ways); the card, its memory and
// its budget are said in the log whatever the switch says, so a log shows
// what the rule would have done.
inline constexpr u64 kResidencyCardBytes = u64{7} << 30;
struct Card {
  std::string name;
  u32 vendor = 0;
  u64 dedicated_bytes = 0;
  // The host's budget for this process on the card now (0: not told).
  u64 budget_bytes = 0;
  // An adapter can share a name with another, and DXGI may enumerate them in a different order.
  u64 luid = 0;
  [[nodiscard]] bool matches_luid(u64 other) const noexcept { return luid != 0 && luid == other; }
};
// First hardware adapter in DXGI preference order where available. Device creation can still skip it.
[[nodiscard]] std::optional<Card> first_card();
enum class ResidencyChoice : u8 {
  UserSet,       // the variable is set: never touched
  SwitchOff,     // LARP_RESIDENCY_BY_CARD is off: nothing is set
  UnknownCard,   // no card found: nothing is set
  LowMemoryOff,  // under 7 GiB: LARP_RESIDENCY_PRIORITY=0
  Left,          // 7 GiB or more: the layer's default stays
};
struct ResidencyDecision {
  ResidencyChoice choice;
  // Whether LARP_RESIDENCY_PRIORITY=0 is to be set.
  bool set_off;
};
// The rule. `user`: LARP_RESIDENCY_PRIORITY as the environment has it (a
// value of blanks only counts as not set); `dedicated_bytes`: the card's.
[[nodiscard]] ResidencyDecision residency_by_card(bool switch_on, std::optional<std::wstring_view> user,
                                                  std::optional<u64> dedicated_bytes) noexcept;
// Reads the switch, the variable and the card, sets the variable where the
// rule says so, and says the decision and the card on stdout and in the log.
// Before the layer starts (menu_choices calls it).
void choose_residency_priority();

// `larp config`'s text for the game folder.
[[nodiscard]] std::string describe_game_dir(const std::optional<Path>& path);

// `LARP_TITLE_WATCHDOG=0`: the title's watchdog is told to quit. It ends the
// process when its heartbeat has not changed for 30 one-second ticks, by
// writing to address 0 (which reads as a crash); larp feeds the heartbeat
// while a draw waits for its pipeline, but a stall elsewhere (stream-in, a
// long driver call) still trips it. The flag is set again every half second,
// as the title may clear it while it starts. Off by default: with it a real
// hang stays a hang instead of ending.
//
// The guard stops and joins its worker when it goes, before the mapped image
// can be released.
class QuietTitleWatchdog {
 public:
  // Sets bit 0 of the byte at `flag` every half second until destroyed.
  explicit QuietTitleWatchdog(uptr flag);
  ~QuietTitleWatchdog();
  QuietTitleWatchdog(const QuietTitleWatchdog&) = delete;
  QuietTitleWatchdog& operator=(const QuietTitleWatchdog&) = delete;

 private:
  std::mutex mu_;
  std::condition_variable wake_;
  bool stop_ = false;
  std::thread worker_;
};

// The console's notices (Ctrl+C, Ctrl+Break, its window closed, a logoff, a
// shutdown), after which the system ends the process without another word:
// the pads are let go as the release does (gameinput.rs's handler), and the
// log says how the run ended, so a log that stops is not taken for a crash.
void report_console_notices();

// Whether `LARP_TITLE_WATCHDOG` (its value, none if unset) asks for it.
[[nodiscard]] bool title_watchdog_off(std::optional<std::string_view> value) noexcept;

}  // namespace larp::app::start
