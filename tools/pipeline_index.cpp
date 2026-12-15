// Export only the pipeline features used for offline warmup ranking.
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string_view>
#include <unordered_set>
#include <vector>
#include <unordered_map>

#include "larp/gpu/formats.h"
#include "larp/gpu/pipeline_neighbors.h"
#include "larp/gpu/pipeline_parts.h"
#include "larp/gpu/pipeline_state.h"

namespace {
// The offline reader has no device. Match the originating device's answers
// to the three format queries only when the operator supplies them.
using Targets = std::array<bool, 116>;
constexpr std::optional<Targets> refused_targets(std::string_view list) {
  Targets targets{};
  for (;;) {
    const auto comma = list.find(',');
    const auto token = list.substr(0, comma);
    const auto id = token == "67" ? 67u : token == "86" ? 86u : token == "115" ? 115u : 0u;
    if (!id || targets[id]) return std::nullopt;
    targets[id] = true;
    if (comma == list.npos) return targets;
    list.remove_prefix(comma + 1);
  }
}
static_assert((*refused_targets("86,67,115"))[67] && !(*refused_targets("86,115"))[67]);
static_assert((*refused_targets("86"))[86] && (*refused_targets("115"))[115]);
static_assert(!refused_targets("") && !refused_targets("86,") && !refused_targets("86,86"));
static_assert(!refused_targets("67,,115") && !refused_targets("28") && !refused_targets("67x"));

Targets refused{};
}  // namespace

int main(int argc, char** argv) {
  namespace pipe = larp::gpu::pipeline;
  if (argc < 2) return 1;
  bool siblings = false, supplied = false;
  constexpr std::string_view prefix = "--refused-targets=";
  for (int i = 2; i < argc; ++i) {
    const std::string_view option(argv[i]);
    if (!siblings && option == "--siblings") {
      siblings = true;
    } else if (!supplied && option.starts_with(prefix)) {
      const auto parsed = refused_targets(option.substr(prefix.size()));
      if (!parsed) return 1;
      refused = *parsed;
      supplied = true;
    } else {
      return 1;
    }
  }
  if (supplied)
    larp::gpu::formats::set_refuses([](larp::u32 id) { return id < refused.size() && refused[id]; });
  if (siblings) {
    using pipe::make::Pending;
    const std::filesystem::path dir(argv[1]);
    std::ifstream drawn(dir / "drawn-pipelines.txt");
    std::unordered_set<std::string> keys;
    for (std::string key; drawn >> key;) keys.insert(key);
    if (!drawn.eof() || keys.empty()) return 4;
    std::vector<std::shared_ptr<Pending>> rows;
    pipe::neighbors::MeshAlternates plan;
    const auto read = pipe::created::read_listed(dir, [&](std::shared_ptr<Pending> p) {
      const auto& stages = p->shaders;
      if (p->graphics && stages.size() == 2 && stages[0]->stage == "mesh" && stages[1]->stage == "pixel") {
        plan.note(stages[0]->hash, stages[1]->hash, p->graphics.get(), rows.size(), keys.contains(p->key()));
        rows.push_back(p);
      }
      return p;
    });
    if (!read || read->without_shader) return 5;
    for (const auto choice : plan.select()) {
      Pending predicted(rows[choice.shaders]->shaders, rows[choice.graphics]->graphics);
      std::cout << predicted.key() << ' ' << rows[choice.shaders]->key() << ' ' << rows[choice.graphics]->key() << '\n';
    }
    return std::cout.flush() ? 0 : 3;
  }
  const auto input = pipe::detail::read_file(std::filesystem::path(argv[1]) / "created-pipelines.bin");
  if (!input || input->empty()) return 2;
  pipe::created::GraphicsStates states;
  std::unordered_map<const pipe::GraphicsState*, std::size_t> ids;
  const auto whole = pipe::created::visit_listed(*input, [&](const pipe::created::Listed& record) {
    const auto [state, description] = record.graphics_cached(states);
    if (!state || record.shaders.empty()) return;
    const auto id = ids.try_emplace(state.get(), ids.size()).first->second;
    std::cout << record.key_with(description) << ' ' << state->takes_quad_mask() << ' ' << std::dec << id;
    for (const auto& [stage, hash] : record.shaders) std::cout << ' ' << stage << '=' << std::hex << hash;
    std::cout << '\n';
  });
  return whole == input->size() && std::cout.flush() ? 0 : 3;
}
