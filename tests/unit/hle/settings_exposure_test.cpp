// larp-hle settings.h: the `exposure` option goes to the layer where the
// layer has the part (settings.rs at 06c7b857, `planes::ask_exposure`), and
// is named as without effect where it has not. The first test is
// larpcity-neo#8's.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>

#include <fcntl.h>
#include <io.h>
#include <windows.h>

#include "check.h"
#include "larp/game/settings.h"
#include "larp/hle/settings.h"

using namespace larp;
namespace settings = larp::hle::settings;
namespace gs = larp::game::settings;

namespace {

struct Dir {
  std::filesystem::path path;
  explicit Dir(const char* name)
      : path(std::filesystem::temp_directory_path() / (std::string(name) + std::to_string(GetCurrentProcessId()))) {
    std::filesystem::create_directories(path);
  }
  ~Dir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

void write(const std::filesystem::path& path, std::string_view text) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

void clear_settings_env() {
  for (const gs::Setting& s : gs::SETTINGS)
    if (s.env) _putenv_s(std::string(*s.env).c_str(), "");
  _putenv_s("LARP_NATIVE_OUTPUT", "");
  _putenv_s("LARP_NATIVE_SIZE", "");
}

// What `load` of the file at `path` says on stdout.
std::string said_at_load(const std::filesystem::path& path, const std::filesystem::path& to) {
  std::fflush(stdout);
  const int saved = _dup(_fileno(stdout));
  FILE* file = nullptr;
  if (saved < 0 || _wfreopen_s(&file, to.c_str(), L"wb", stdout) != 0) return "(stdout not captured)";
  settings::load(path);
  std::fflush(stdout);
  _dup2(saved, _fileno(stdout));
  _close(saved);
  _setmode(_fileno(stdout), _O_TEXT);
  std::ifstream in(to, std::ios::binary);
  return std::string{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

double exposure_seen = 99.0;

}  // namespace

TEST(settings_distinguish_renderer_support_from_runtime_limits) {
  clear_settings_env();
  settings::detail::reset_for_test();
  const Dir dir("larp_settings_renderer_");
  const auto path = dir.path / "settings.ini";
  const auto said = dir.path / "said.txt";
  write(path, "[picture]\nupscaler = dittosr\nframe_generation = 6x\nframe_generator = mvfg\n");

  static u32 upscaler, count, generator;
  upscaler = count = generator = 0;
  settings::Layer layer{
      .dlssfg_ask = [](u32 frames) { count = frames; return frames; },
      .dlss_ask_upscaler = [](bool has, u32 which) { upscaler = has ? which : 0; },
      .dlssfg_ask_generator = [](bool has, u32 which) { generator = has ? which : 0; },
  };
  settings::set_layer(layer);
  const std::string absent = said_at_load(path, said);
  CHECK(absent.find("without effect): upscaler=dittosr, frame_generation=6x, frame_generator=mvfg") != std::string::npos);

  layer.cpp_gpu = true;
  settings::set_layer(layer);
  CHECK(said_at_load(path, said).find("without effect") == std::string::npos);
  CHECK(upscaler == 3 && count == 5 && generator == 3);
  _putenv_s("LARP_FRAME_GENERATION", "5");
  _putenv_s("LARP_FRAME_GENERATOR", "ditto");
  CHECK(said_at_load(path, said).find("without effect") == std::string::npos);
  CHECK(count == 4 && generator == 4);

  // Only the environment request is read directly by the C++ renderer.
  write(path, "nvapi_cvv = on\n");
  CHECK(said_at_load(path, said).find("without effect): nvapi_cvv=on") != std::string::npos);
  _putenv_s("LARP_CVV", "on");
  CHECK(said_at_load(path, said).find("without effect") == std::string::npos);
  clear_settings_env();
  settings::set_layer({});
  settings::detail::reset_for_test();
}

TEST(settings_radar_controls_reach_the_selected_layer) {
  clear_settings_env();
  settings::detail::reset_for_test();
  const Dir dir("larp_settings_radar_");
  const auto path = dir.path / "settings.ini";
  const auto said = dir.path / "said.txt";
  write(path, "[picture]\nresolution = 5120x1440\nhud_placement = screen edges\nhud_scale = 75%\n");
  settings::set_layer({});
  const std::string absent = said_at_load(path, said);
  CHECK(absent.find("without effect): hud_placement=screen edges, hud_scale=75%") != std::string::npos);

  static double placement, scale;
  placement = scale = -1.0;
  settings::set_layer({
      .hud_ask_placement = [](double value) { placement = value; },
      .hud_ask_scale = [](double value) { scale = value; },
  });
  CHECK(said_at_load(path, said).find("without effect") == std::string::npos);
  CHECK(placement == 1.0 && scale == 0.75);
  _putenv_s("LARP_HUD_PLACEMENT", "centered");
  _putenv_s("LARP_HUD_SCALE", "125%");
  settings::load(path);
  CHECK(placement == 0.0 && scale == 1.25);
  clear_settings_env();
  write(path, "[picture]\nhud_placement = default\nhud_scale = default\n");
  settings::load(path);
  CHECK(placement == 0.0 && scale == 1.0);
  settings::set_layer({});
  settings::detail::reset_for_test();
}

TEST(release_settings_exposure_reaches_layer_and_environment_wins) {
  clear_settings_env();
  settings::detail::reset_for_test();
  const Dir dir("larp_exposure_");
  const auto path = dir.path / "settings.ini";
  exposure_seen = 99.0;
  settings::set_layer({.exposure_ask = [](double ev) { exposure_seen = ev; }});
  write(path, "[picture]\nexposure = +0.5\n");
  settings::load(path);
  CHECK(exposure_seen == 0.5);
  _putenv_s("LARP_EXPOSURE", "-1.0");
  settings::load(path);
  CHECK(exposure_seen == -1.0);
  _putenv_s("LARP_EXPOSURE", "");
  write(path, "[picture]\nexposure = default\n");
  settings::load(path);
  CHECK(exposure_seen == 0.0);
  settings::set_layer({});
  settings::detail::reset_for_test();
  clear_settings_env();
}

// A layer without the part (the bridge built from the pinned source, and the
// unit tests' none): `exposure` is read, kept, and named as without effect.
// With the part it is not named.
TEST(release_settings_exposure_without_the_layers_part_is_named) {
  clear_settings_env();
  settings::detail::reset_for_test();
  const Dir dir("larp_exposure_notice_");
  const auto path = dir.path / "settings.ini";
  write(path, "[picture]\nexposure = +0.5\n");

  settings::set_layer({});
  std::string said = said_at_load(path, dir.path / "said.txt");
  CHECK(said.find("exposure=+0.5") != std::string::npos);
  CHECK(said.find("not in this build (read, without effect): exposure=+0.5") != std::string::npos);

  settings::detail::reset_for_test();
  exposure_seen = 99.0;
  settings::set_layer({.exposure_ask = [](double ev) { exposure_seen = ev; }});
  said = said_at_load(path, dir.path / "said.txt");
  CHECK(exposure_seen == 0.5);
  CHECK(said.find("exposure=+0.5") != std::string::npos);
  CHECK(said.find("without effect") == std::string::npos);

  // At its default there is nothing to name either way.
  settings::detail::reset_for_test();
  settings::set_layer({});
  write(path, "[picture]\nexposure = default\n");
  said = said_at_load(path, dir.path / "said.txt");
  CHECK(said.find("without effect") == std::string::npos);

  settings::set_layer({});
  settings::detail::reset_for_test();
  clear_settings_env();
}
