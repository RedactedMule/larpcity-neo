// Offline only. Feed a snapshot of the pipeline history, never a live cache.
// Pair names depend on both original translations, including the host profile.
#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

#include "larp/gpu/mesh_pair.h"
#include "larp/gpu/pipeline_parts.h"
#include "larp/gpu/pipeline_state.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/mesh_link.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/emit/validator.h"

namespace {
using namespace larp;
namespace fs = std::filesystem;
namespace pipe = gpu::pipeline;
namespace created = pipe::created;
namespace em = shader::emit;
namespace pair = gpu::mesh_pair;
using Stages = std::pair<u64, u64>;

u32 number(std::string_view text) {
  u32 n{};
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), n);
  if (ec != std::errc{} || end != text.data() + text.size()) throw std::runtime_error("invalid number");
  return n;
}

u64 hash_id(std::string_view s) {
  u64 v{};
  const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v, 16);
  if (s.size() != 16 || ec != std::errc{} || end != s.data() + s.size())
    throw std::runtime_error("invalid priority hash");
  return v;
}

// A creation count is a poor measure of use. Count distinct graphics states
// listed as drawn. The runtime excludes quad variants and replacements.
auto candidates(const fs::path& dir, const fs::path& priority) {
  std::ifstream in(dir / created::kDrawnFile);
  std::set<std::string> drawn;
  for (std::string key; in >> key;) {
    if (key.size() != 32 || key.find_first_not_of("0123456789abcdef") != std::string::npos)
      throw std::runtime_error("invalid draw key");
    drawn.insert(key);
  }
  if (!in.eof() || drawn.empty()) throw std::runtime_error("missing or empty draw history");
  const auto data = pipe::detail::read_file(dir / created::kFile);
  if (!data || data->empty()) throw std::runtime_error("missing pipeline history");
  created::GraphicsStates states;
  std::map<Stages, usize> counts;
  const auto whole = created::visit_listed(*data, [&](const created::Listed& r) {
    if (r.shaders.size() != 2 || r.shaders[0].first != "mesh" || r.shaders[1].first != "pixel") return;
    const auto [state, desc] = r.graphics_cached(states);
    if (state && drawn.erase(r.key_with(desc))) ++counts[{r.shaders[0].second, r.shaders[1].second}];
  });
  if (whole != data->size()) throw std::runtime_error("incomplete pipeline history");
  std::vector<std::pair<Stages, usize>> ranked(counts.begin(), counts.end());
  std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
  // Timings take precedence over state count. A priority file cannot add
  // a pair that is absent from the local draw history.
  if (!priority.empty()) {
    std::ifstream order(priority);
    std::map<Stages, usize> positions;
    for (std::string a, b; order >> a;) {
      if (!(order >> b)) throw std::runtime_error("incomplete priority pair");
      positions.try_emplace(Stages{hash_id(a), hash_id(b)}, positions.size());
    }
    if (!order.eof() || positions.empty()) throw std::runtime_error("empty or missing priority file");
    auto rank = [&](Stages s) {
      const auto i = positions.find(s);
      return i == positions.end() ? positions.size() : i->second;
    };
    std::stable_sort(ranked.begin(), ranked.end(), [&](const auto& a, const auto& b) {
      return rank(a.first) < rank(b.first);
    });
    if (ranked.empty() || rank(ranked.front().first) == positions.size())
      throw std::runtime_error("timings do not match the draw history");
  }
  return ranked;
}

bool build(created::ListedShaders& shaders, Stages stages, em::Validator& validator, bool columns,
           const fs::path& dst) {
  const auto mesh = shaders.resolve("mesh", stages.first);
  const auto pixel = shaders.resolve("pixel", stages.second);
  if (!mesh || !pixel) return false;
  auto linked = em::link_mesh(mesh->container(), pixel->container(), columns);
  if (!linked) return false;
  auto ms = em::translate(mesh->container());
  auto ps = em::translate(pixel->container());
  if (!ms || !ps) return false;
  const auto id = pair::identity(ms->dxil, ps->dxil);
  // The runtime still binds the original interface. Reject any change to it.
  auto a = std::move(linked->mesh.dxil);
  auto b = std::move(linked->pixel.dxil);
  linked->mesh.dxil.clear();
  linked->pixel.dxil.clear();
  auto original_ms = std::move(ms->dxil);
  auto original_ps = std::move(ps->dxil);
  ms->dxil.clear();
  ps->dxil.clear();
  if (*ms != linked->mesh || *ps != linked->pixel) return false;
  if (!validator.validate(a) || !validator.validate(b)) return false;
  const auto file = pair::encode(id, a, b);
  if (!pair::decode(file, id)) throw std::runtime_error("pair verification failed");
  // Never write a loadable .pair before the independent graph check.
  const auto write = [&](const char* suffix, const auto& data) {
    const auto path = dst / (pair::filename(id) + suffix);
    const auto temp = dst / "writing.tmp";
    std::ofstream out(temp, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    out.close();
    if (!out) throw std::runtime_error("failed writing pair");
    fs::rename(temp, path);
  };
  write(".original", pair::encode(id, original_ms, original_ps));
  write(".candidate", file);
  std::cout << pair::filename(id) << ' ';
  return true;
}

int run(int argc, char** argv) {
  if (argc != 10 && argc != 11) {
    std::cerr << "usage: mesh_pack PIPELINES NEW_DIR nvidia|amd VIEW_COUNT TITLE_END MAX_WAVE "
                 "F16_SUPPORT fields|columns ATTEMPTS [PRIORITIES]\n";
    return 2;
  }
  const fs::path src(argv[1]), dst(argv[2]);
  const std::string_view vendor(argv[3]), mode(argv[8]);
  const u32 views = number(argv[4]), end = number(argv[5]), wave = number(argv[6]);
  const u32 f16 = number(argv[7]), limit = number(argv[9]);
  if ((vendor != "amd" && vendor != "nvidia") || views == 0 || end >= views || (wave != 32 && wave != 64) ||
      f16 > 1 || (mode != "fields" && mode != "columns") || !limit || fs::exists(dst))
    throw std::runtime_error("invalid profile, zero attempt limit or output already exists");
  em::set_host_vendor(vendor == "nvidia" ? em::HostVendor::Nvidia : em::HostVendor::Amd);
  em::set_host_native_f16(f16 != 0);
  em::set_host_max_wave(wave);
  em::shader::set_view_heap_limit(views - 1);
  em::shader::set_view_title_limit(end);
  if (!em::translation_options().sdk_layout) throw std::runtime_error("requires LARP_DXIL_LAYOUT=sdk");
  const auto ranked = candidates(src, argc == 11 ? fs::path(argv[10]) : fs::path{});
  if (ranked.empty()) throw std::runtime_error("no drawn mesh and pixel pairs");
  const auto bytes = pipe::detail::read_file(src / created::kShadersFile);
  if (!bytes || bytes->empty()) throw std::runtime_error("missing shader history");
  created::ListedShaders shaders(*bytes);
  if (shaders.whole() != bytes->size()) throw std::runtime_error("incomplete shader history");
  auto validator = em::Validator::load(em::Validator::default_path());
  if (!validator) throw std::runtime_error(validator.error());
  if (!fs::create_directory(dst)) throw std::runtime_error("output directory exists");
  usize tested = 0, saved = 0, covered = 0;
  for (const auto& [stages, count] : ranked) {
    if (tested == limit) break;
    ++tested;
    if (!build(shaders, stages, *validator, mode == "columns", dst)) continue;
    std::cout << std::hex << stages.first << ' ' << stages.second << std::dec << ' ' << count << '\n';
    ++saved;
    covered += count;
  }
  std::cout << "drawn_pairs=" << ranked.size() << " tried=" << tested << " saved=" << saved
            << " drawn_keys_covered=" << covered << '\n';
  return saved ? 0 : 3;
}
}  // namespace

int main(int argc, char** argv) try {
  return run(argc, argv);
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
