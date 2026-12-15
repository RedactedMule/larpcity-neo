// apps/larp syscheck.h: the recommendation for written PCs, the one-line recommendation's condition, and
// the texts. Nothing is applied by any of it.
#include <chrono>
#include <filesystem>
#include <string>
#include <string_view>

#include "check.h"
#include "../../../apps/larp/start.h"
#include "../../../apps/larp/syscheck.h"

using namespace larp;
namespace syscheck = larp::app::syscheck;
using larp::app::gfxmode::Mode;
using syscheck::Advice;
using syscheck::Current;
using syscheck::Item;
using syscheck::Profile;
using syscheck::Vendor;
using syscheck::Where;

namespace {

// A PC with nothing to remark on but its card: plenty of memory, an SSD, a page file, mains power.
Profile pc_with(std::string_view card, Vendor vendor, u64 vram_mb, u64 ram_mb = 32600) {
  Profile pc;
  pc.card = std::string(card);
  pc.vendor = vendor;
  pc.vram_mb = vram_mb;
  pc.budget_mb = vram_mb * 9 / 10;
  pc.driver = "32.0.15.6094";
  pc.cards = 1;
  pc.on_battery = false;
  pc.cpu = "a processor";
  pc.cores = 8;
  pc.threads = 16;
  pc.mhz = 3800;
  pc.hybrid = false;
  pc.dies = 1;
  pc.ram_mb = ram_mb;
  pc.ram_free_mb = ram_mb / 2;
  pc.pagefile_mb = 24000;
  pc.pagefile_at = "C:\\pagefile.sys";
  pc.game_on_hdd = false;
  pc.display_w = 2560;
  pc.display_h = 1440;
  pc.display_hz = 144;
  pc.windows_build = 26100;
  pc.hags = Profile::Scheduling::On;
  pc.game_mode = true;
  return pc;
}

const Item* item_of(const Advice& advice, std::string_view key) {
  for (const Item& item : advice.items)
    if (item.key == key) return &item;
  return nullptr;
}

const Item* fix_with(const Advice& advice, std::string_view text) {
  for (const Item& item : advice.items)
    if (item.where == Where::Fix && item.value.find(text) != std::string::npos) return &item;
  return nullptr;
}

bool note_with(const Advice& advice, std::string_view text) {
  for (const std::string& note : advice.notes)
    if (note.find(text) != std::string::npos) return true;
  return false;
}

}  // namespace

TEST(syscheck_knows_cards_by_their_names) {
  CHECK(syscheck::vendor_of(0x10DE) == Vendor::Nvidia && syscheck::vendor_of(0x1002) == Vendor::Amd &&
        syscheck::vendor_of(0x8086) == Vendor::Intel && syscheck::vendor_of(0x1414) == Vendor::Unknown);
  const auto rtx = syscheck::card_kind(Vendor::Nvidia, "NVIDIA GeForce RTX 3060 Laptop GPU");
  CHECK(rtx.ray_tracing == std::optional<bool>(true) && rtx.dlss);
  const auto gtx = syscheck::card_kind(Vendor::Nvidia, "NVIDIA GeForce GTX 1660 SUPER");
  CHECK(gtx.ray_tracing == std::optional<bool>(false) && !gtx.dlss);
  CHECK(syscheck::card_kind(Vendor::Amd, "AMD Radeon RX 6600").ray_tracing == std::optional<bool>(true));
  CHECK(syscheck::card_kind(Vendor::Amd, "AMD Radeon RX 5500 XT").ray_tracing == std::optional<bool>(false));
  CHECK(syscheck::card_kind(Vendor::Amd, "Radeon RX 580 Series").ray_tracing == std::optional<bool>(false));
  CHECK(syscheck::card_kind(Vendor::Intel, "Intel(R) Arc(TM) A380 Graphics").ray_tracing == std::optional<bool>(true));
  // A name the rules do not know is unknown, not a guess.
  CHECK(!syscheck::card_kind(Vendor::Amd, "AMD Radeon(TM) Graphics").ray_tracing.has_value());
  CHECK(!syscheck::card_kind(Vendor::Unknown, "").ray_tracing.has_value());
}

TEST(syscheck_identifies_the_preferred_adapter_by_its_full_luid) {
  app::start::Card first;
  CHECK(!first.matches_luid(0));
  first.luid = 0x8000'0000'feed'face;
  CHECK(first.matches_luid(first.luid));
  CHECK(!first.matches_luid(0x0000'0000'feed'face));
  CHECK(!first.matches_luid(first.luid + 1));
}

TEST(syscheck_driver_profile_advice_needs_one_confirmed_adapter) {
  Profile pc = pc_with("NVIDIA GeForce RTX 4070", Vendor::Nvidia, 12288);
  pc.kernel_vendor = Vendor::Nvidia;
  CHECK(pc.confirmed_vendor() == Vendor::Unknown);  // failed or incomplete enumeration
  pc.preferred_confirmed = true;
  CHECK(pc.confirmed_vendor() == Vendor::Nvidia);
  for (u32 count : {0u, 2u, 3u}) {
    pc.cards = count;
    CHECK(pc.confirmed_vendor() == Vendor::Unknown);
  }
  pc.cards = 1;
  pc.kernel_vendor = Vendor::Unknown;
  CHECK(pc.confirmed_vendor() == Vendor::Unknown);
  pc.kernel_vendor = Vendor::Amd;
  CHECK(pc.confirmed_vendor() == Vendor::Unknown);
  pc.vendor = Vendor::Amd;
  CHECK(pc.confirmed_vendor() == Vendor::Amd);
}

TEST(syscheck_scheduling_advice_requires_support_and_an_explicit_off_state) {
  Profile pc = pc_with("AMD Radeon RX 6800 XT", Vendor::Amd, 16368);
  const auto check = [&](std::string_view state, bool note) {
    const Advice advice = syscheck::recommend(pc, Current{});
    CHECK(note_with(advice, "hardware-accelerated GPU scheduling is off") == note);
    CHECK(syscheck::file_text(pc, Current{}, advice).find(state) != std::string::npos);
  };
  pc.hags = Profile::Scheduling::Unknown;
  check("GPU scheduling unknown", false);
  pc.set_scheduling(false, false);
  check("GPU scheduling unsupported", false);
  pc.set_scheduling(true, false);
  check("GPU scheduling off", true);
  pc.set_scheduling(true, true);
  check("GPU scheduling on", false);
  pc = pc_with("NVIDIA GeForce RTX 4070", Vendor::Nvidia, 12288);
  pc.set_scheduling(false, true);  // Ignore the enabled bit if support is absent.
  check("GPU scheduling unsupported", false);
}

TEST(syscheck_flags_a_confirmed_vendor_mismatch_without_guessing_features) {
  Profile pc = pc_with("NVIDIA GeForce RTX 4090", Vendor::Nvidia, 8192);
  pc.shader_heap_mb = 512;
  Current now;
  now.amd_flavor = true;
  CHECK(!pc.vendor_mismatch());  // No kernel answer.
  pc.kernel_vendor = Vendor::Nvidia;
  CHECK(!pc.vendor_mismatch() && fix_with(syscheck::recommend(pc, now), "vendor overrides") == nullptr);
  pc.kernel_vendor = Vendor::Amd;
  const Advice advice = syscheck::recommend(pc, now);
  CHECK(pc.vendor_mismatch() && fix_with(advice, "vendor overrides") != nullptr);
  CHECK(fix_with(advice, "nv-profile") == nullptr);
  const Item* const upscaler = item_of(advice, "upscaler");
  CHECK(upscaler && upscaler->value == "fsr");
  const auto text = syscheck::file_text(pc, now, advice);
  CHECK(text.find("DXGI NVIDIA, Windows AMD") != std::string::npos);
  CHECK(text.find("hardware ray tracing unknown") != std::string::npos);
  CHECK(text.find("DLSS support unknown") != std::string::npos);
  now.advisor_off = true;
  CHECK(syscheck::advisor_lines(pc, now, advice).empty());
  pc.vendor = Vendor::Unknown;
  CHECK(!pc.vendor_mismatch() && fix_with(syscheck::recommend(pc, now), "vendor overrides") == nullptr);
}

TEST(syscheck_recommends_lowest_for_a_4_gb_gtx) {
  Profile pc = pc_with("NVIDIA GeForce GTX 1050 Ti", Vendor::Nvidia, 4096, 8100);
  pc.game_on_hdd = true;
  const Advice advice = syscheck::recommend(pc, Current{});
  CHECK(advice.mode == Mode::Lowest);
  const Item* const mode = item_of(advice, "graphics_mode");
  REQUIRE(mode != nullptr);
  CHECK(mode->where == Where::OptionsIni && mode->value == "lowest" && mode->has == "default");
  CHECK(mode->why.find("4 GB card") != std::string::npos);
  // No DLSS on a GTX: FSR, at the smallest of the three render sizes; what the mode gives is marked.
  const Item* const upscaler = item_of(advice, "upscaler");
  const Item* const scale = item_of(advice, "upscaler_mode");
  const Item* const size = item_of(advice, "resolution");
  REQUIRE(upscaler != nullptr && scale != nullptr && size != nullptr);
  CHECK(upscaler->value == "fsr" && !upscaler->by_mode);
  CHECK(scale->value == "performance");
  CHECK(size->value == "1280x720" && size->by_mode && size->where == Where::SettingsIni);
  CHECK(item_of(advice, "texture_detail") != nullptr && item_of(advice, "frame_rate") != nullptr);
  CHECK(fix_with(advice, "series-s.cmd") != nullptr);
  CHECK(fix_with(advice, "SSD") != nullptr);
  CHECK(note_with(advice, "no hardware ray tracing"));
  CHECK(syscheck::recommends_mode(advice, Current{}));
}

TEST(syscheck_recommends_low_for_a_6_gb_laptop) {
  Profile pc = pc_with("NVIDIA GeForce RTX 3060 Laptop GPU", Vendor::Nvidia, 6144, 16200);
  pc.cards = 2;
  pc.on_battery = true;
  Current now;
  now.preload_threads = "high";
  now.settings.emplace("frame_generation", "2x");
  const Advice advice = syscheck::recommend(pc, now);
  CHECK(advice.mode == Mode::Low);
  REQUIRE(item_of(advice, "graphics_mode") != nullptr);
  CHECK(item_of(advice, "graphics_mode")->value == "low");
  REQUIRE(item_of(advice, "upscaler") != nullptr && item_of(advice, "upscaler_mode") != nullptr);
  CHECK(item_of(advice, "upscaler")->value == "dlss");
  CHECK(item_of(advice, "upscaler_mode")->value == "balanced");
  REQUIRE(item_of(advice, "resolution") != nullptr);
  CHECK(item_of(advice, "resolution")->value == "1920x1080");
  // Under 8 GB: frame generation off and the ray-tracing keys, which `low` itself does not give.
  REQUIRE(item_of(advice, "frame_generation") != nullptr && item_of(advice, "rt_dynamic_shadows") != nullptr);
  CHECK(item_of(advice, "frame_generation")->value == "off" && item_of(advice, "frame_generation")->has == "2x");
  CHECK(!item_of(advice, "rt_dynamic_shadows")->by_mode && item_of(advice, "bvh_quality") != nullptr);
  // 16 GB of memory: the launcher's `high` compile threads.
  REQUIRE(item_of(advice, "preload_threads") != nullptr);
  CHECK(item_of(advice, "preload_threads")->value == "auto");
  CHECK(item_of(advice, "preload_threads")->where == Where::OptionsIni);
  CHECK(fix_with(advice, "plug the laptop in") != nullptr);
  CHECK(note_with(advice, "2 graphics adapters"));
}

TEST(syscheck_recommends_low_for_an_8_gb_card_with_16_gb_on_a_hard_disk) {
  Profile pc = pc_with("AMD Radeon RX 6600", Vendor::Amd, 8176, 16300);
  pc.game_on_hdd = true;
  pc.pagefile_mb = 4096;
  pc.budget_mb = 6100;
  Current now;
  now.amd_flavor = true;
  const Advice advice = syscheck::recommend(pc, now);
  CHECK(advice.mode == Mode::Low);
  REQUIRE(item_of(advice, "graphics_mode") != nullptr);
  CHECK(item_of(advice, "graphics_mode")->why.find("8 GB card") != std::string::npos);
  REQUIRE(item_of(advice, "upscaler") != nullptr && item_of(advice, "upscaler_mode") != nullptr);
  CHECK(item_of(advice, "upscaler")->value == "fsr" && item_of(advice, "upscaler_mode")->value == "quality");
  // 8 GB: frame generation and the ray-tracing keys are left alone.
  CHECK(item_of(advice, "frame_generation") == nullptr && item_of(advice, "rt_dynamic_shadows") == nullptr);
  // The AMD package's launcher leaves the compile threads to the program already.
  CHECK(item_of(advice, "preload_threads") == nullptr);
  CHECK(fix_with(advice, "SSD") != nullptr && fix_with(advice, "page file") != nullptr);
  CHECK(fix_with(advice, "series-s.cmd") != nullptr);
  CHECK(note_with(advice, "Windows gives this program 6100"));
}

TEST(syscheck_recommends_nothing_for_mid_and_high_end_cards) {
  for (const Profile& pc : {pc_with("NVIDIA GeForce RTX 3060", Vendor::Nvidia, 12288),
                            pc_with("AMD Radeon RX 7900 XTX", Vendor::Amd, 24560),
                            pc_with("NVIDIA GeForce RTX 4090", Vendor::Nvidia, 24564, 65000)}) {
    Current now;
    now.preload_threads = "high";
    const Advice advice = syscheck::recommend(pc, now);
    CHECK(advice.mode == Mode::Default);
    CHECK(advice.items.empty());
    CHECK(advice.notes.empty());
    CHECK(!syscheck::recommends_mode(advice, now));
    CHECK(syscheck::advisor_lines(pc, now, advice).empty());
    const std::string text = syscheck::file_text(pc, now, advice);
    CHECK(text.find("Nothing to change") != std::string::npos && text.find(" = ") == std::string::npos);
  }
}

TEST(syscheck_recommends_the_mode_only_to_a_player_who_has_not_chosen) {
  const Profile pc = pc_with("NVIDIA GeForce RTX 3070", Vendor::Nvidia, 8192);
  Current now;
  const Advice advice = syscheck::recommend(pc, now);
  REQUIRE(advice.mode == Mode::Low);
  CHECK(syscheck::recommends_mode(advice, now));
  const std::string line = syscheck::mode_line(pc, advice);
  CHECK(line.find("This card has 8 GB") != std::string::npos && line.find("graphics_mode = low") != std::string::npos);
  CHECK(line.find("nothing was changed") != std::string::npos);
  const auto lines = syscheck::advisor_lines(pc, now, advice);
  REQUIRE(!lines.empty());
  for (const std::string& l : lines) CHECK(l.starts_with("[advisor] "));
  CHECK(lines.front().find("graphics_mode = low") != std::string::npos);

  // LARP_GRAPHICS_MODE set by the player, to `default` too: no line.
  Current chose_default = now;
  chose_default.mode_chosen = true;
  CHECK(!syscheck::recommends_mode(advice, chose_default));
  // The mode is on already.
  Current runs_low = now;
  runs_low.mode = Mode::Low;
  runs_low.mode_chosen = true;
  const Advice low_advice = syscheck::recommend(pc, runs_low);
  CHECK(!syscheck::recommends_mode(low_advice, runs_low));
  CHECK(item_of(low_advice, "graphics_mode") == nullptr);
  // LARP_NO_ADVISOR=1: no line of the advisor at all.
  Current quiet = now;
  quiet.advisor_off = true;
  CHECK(!syscheck::recommends_mode(advice, quiet));
  CHECK(syscheck::advisor_lines(pc, quiet, advice).empty());
  // A 9 GB boundary: 8,704 MiB is still an 8 GB card, 10 GiB is not.
  CHECK(syscheck::recommend(pc_with("x RTX", Vendor::Nvidia, 8704), now).mode == Mode::Low);
  CHECK(syscheck::recommend(pc_with("x RTX", Vendor::Nvidia, 10240), now).mode == Mode::Default);
  CHECK(syscheck::recommend(pc_with("x RTX", Vendor::Nvidia, 4608), now).mode == Mode::Lowest);
}

TEST(syscheck_compares_the_players_values_and_leaves_them) {
  const Profile pc = pc_with("NVIDIA GeForce RTX 4060", Vendor::Nvidia, 8188);
  Current now;
  now.series_s = true;
  now.settings.emplace("resolution", "2560x1440");
  now.settings.emplace("upscaler", "fsr");
  now.settings.emplace("upscaler_mode", "performance");
  now.settings.emplace("frame_rate", "30");
  now.settings.emplace("frame_generation", "2x");
  const Advice advice = syscheck::recommend(pc, now);
  // What differs is listed with what the player has.
  const Item* const size = item_of(advice, "resolution");
  REQUIRE(size != nullptr);
  CHECK(size->value == "1920x1080" && size->has == "2560x1440");
  // What the player has already, an upscaler of their choice, and a render size smaller than the
  // recommended one: no line.
  CHECK(item_of(advice, "frame_rate") == nullptr && item_of(advice, "upscaler") == nullptr);
  CHECK(item_of(advice, "upscaler_mode") == nullptr);
  CHECK(fix_with(advice, "series-s.cmd") == nullptr);
  CHECK(note_with(advice, "frame generation takes card memory"));
  // A player on `lowest` with an 8 GB card is not told to go up, and is compared with `lowest`.
  Current lowest;
  lowest.mode = Mode::Lowest;
  lowest.mode_chosen = true;
  const Advice kept = syscheck::recommend(pc, lowest);
  CHECK(item_of(kept, "graphics_mode") == nullptr);
  REQUIRE(item_of(kept, "resolution") != nullptr);
  CHECK(item_of(kept, "resolution")->value == "1280x720");

  const auto lines = syscheck::block(pc, now, advice);
  REQUIRE(lines.size() > 8);
  CHECK(lines.front() == "System check");
  bool said = false;
  for (const std::string& l : lines)
    said = said || (l.find("resolution = 1920x1080") != std::string::npos &&
                    l.find("you have 2560x1440") != std::string::npos);
  CHECK(said);
  const std::string text = syscheck::file_text(pc, now, advice);
  CHECK(text.find("\r\ngraphics_mode = low\r\n") != std::string::npos);
  CHECK(text.find("\r\nresolution = 1920x1080\r\n") != std::string::npos);
  CHECK(text.find("Nothing here is applied by itself") != std::string::npos);
}

TEST(syscheck_takes_a_pc_it_knows_nothing_of) {
  const Profile pc;
  const Current now;
  const Advice advice = syscheck::recommend(pc, now);
  CHECK(advice.mode == Mode::Default && advice.items.empty() && advice.notes.empty());
  CHECK(!syscheck::recommends_mode(advice, now));
  const auto lines = syscheck::block(pc, now, advice);
  REQUIRE(lines.size() >= 8);
  CHECK(lines[1].find("unknown") != std::string::npos);
  CHECK(!syscheck::file_text(pc, now, advice).empty());
  // No page file and 16 GB of memory is said whatever the card.
  Profile bare = pc;
  bare.ram_mb = 16300;
  bare.pagefile_mb = 0;
  CHECK(fix_with(syscheck::recommend(bare, now), "turn the page file on") != nullptr);
}

TEST(syscheck_counts_the_commit_limit_and_uses_adapter_scheduling) {
  // #75 had ample VRAM, 24 GB of physical memory and a 5.5 GB page file.
  Profile pc = pc_with("AMD Radeon RX 6800 XT", Vendor::Amd, 16368, 24500);
  pc.pagefile_mb = 5504;
  pc.set_scheduling(false, false);
  Current now;
  now.amd_flavor = true;
  pc.set_commit(12000, 30055, 1 << 20);
  const Advice advice = syscheck::recommend(pc, now);
  REQUIRE(fix_with(advice, "page file") != nullptr);
  CHECK(fix_with(advice, "page file")->why.find("30055 MiB") != std::string::npos);
  CHECK(!note_with(advice, "hardware-accelerated GPU scheduling"));
  pc.set_commit(29429 * 256, 30055 * 256, 4096);
  CHECK(pc.commit_free_mb == 626);
  const Advice low = syscheck::recommend(pc, now);
  REQUIRE(fix_with(low, "page file") != nullptr);
  CHECK(fix_with(low, "page file")->why.find("626 MiB") != std::string::npos);
  CHECK(syscheck::file_text(pc, now, low).find("626 MiB") != std::string::npos);
  pc.set_commit(35903, 39999, 1 << 20);
  CHECK(fix_with(syscheck::recommend(pc, now), "page file") != nullptr);
  pc.set_commit(35904, 40000, 1 << 20);
  CHECK(fix_with(syscheck::recommend(pc, now), "page file") == nullptr);
  pc.set_commit(35905, 40000, 1 << 20);
  CHECK(fix_with(syscheck::recommend(pc, now), "page file") != nullptr);
  pc.set_commit(89999, 80000, 1 << 20);
  CHECK(pc.commit_free_mb == 0);
  CHECK(fix_with(syscheck::recommend(pc, now), "page file") != nullptr);
  pc.set_commit(0, ~u64{0}, 4096);
  CHECK(!pc.commit_limit_mb && !pc.commit_free_mb);
  pc.set_commit(0, 1, 0);
  CHECK(!pc.commit_limit_mb && !pc.commit_free_mb);
  CHECK(fix_with(syscheck::recommend(pc, now), "page file") == nullptr);
}

TEST(syscheck_labels_the_rated_clock_and_registry_fallback) {
  Profile pc = pc_with("AMD Radeon RX 6800 XT", Vendor::Amd, 16368);
  pc.mhz = 2112;
  const Current now;
  const auto shows = [&](std::string_view label) {
    for (const auto& line : syscheck::block(pc, now, syscheck::recommend(pc, now)))
      if (line.find(label) != std::string::npos) return true;
    return false;
  };
  pc.set_rated_mhz(0);
  CHECK(shows("2112 MHz registry"));
  pc.set_rated_mhz(3600);
  CHECK(shows("3600 MHz rated"));
  CHECK(!shows("2112 MHz"));
  pc.mhz.reset();
  pc.set_rated_mhz(3200);
  CHECK(shows("3200 MHz rated"));
}

TEST(syscheck_asks_this_pc_quickly_and_without_failing) {
  const auto began = std::chrono::steady_clock::now();
  const Profile pc = syscheck::probe(std::filesystem::temp_directory_path());
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - began);
  // Whatever this PC is: the probe returns, the texts hold, and a second look is far inside the start's
  // allowance (the first loads DXGI).
  CHECK(pc.cards < 64);
  CHECK(pc.ram_mb.has_value() && pc.threads.has_value());
  CHECK(pc.commit_free_mb.has_value() == pc.commit_limit_mb.has_value());
  if (pc.commit_limit_mb) CHECK(pc.commit_free_mb <= pc.commit_limit_mb);
  CHECK(ms.count() < 5000);
  const auto again = std::chrono::steady_clock::now();
  (void)syscheck::probe(std::filesystem::temp_directory_path());
  CHECK(std::chrono::steady_clock::now() - again < std::chrono::milliseconds(500));
  const Advice advice = syscheck::recommend(pc, Current{});
  CHECK(!syscheck::block(pc, Current{}, advice).empty());
  // The whole check for a caller that shows it itself: the same PC and advice, and nothing said.
  Current chosen;
  chosen.mode = Mode::Lowest;
  chosen.mode_chosen = true;
  const syscheck::Report report = syscheck::check(std::filesystem::temp_directory_path(), chosen);
  CHECK(report.pc.card == pc.card && report.pc.vram_mb == pc.vram_mb && report.now.mode == Mode::Lowest);
  CHECK(report.advice.mode == syscheck::recommend(report.pc, chosen).mode);
  CHECK(item_of(report.advice, "graphics_mode") == nullptr && report.probe_ms >= 0.0);
}
