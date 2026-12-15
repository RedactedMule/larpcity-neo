#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace larp::gpu::pipeline {
struct GraphicsState;
}

namespace larp::gpu::pipeline::neighbors {

struct PriorDraw {
  bool drawn;
  bool quad;
};

// Count only complete, ordered shader combinations. One draw can cover
// multiple graphics states. Bound both fan-out and the total driver work.
class Families {
  struct Usage {
    std::size_t count = 0;
    bool drawn = false;
  };
  std::unordered_map<std::string, Usage> usage;
  std::size_t remaining;

 public:
  explicit Families(std::size_t limit = 4096) : remaining(limit) {}

  void note(const std::string& key, bool drawn) {
    if (key.empty()) return;
    auto& u = usage[key];
    ++u.count;
    u.drawn |= drawn;
  }

  // With a complete history, record the draws first and then count only
  // undrawn rows in those families. Other families cannot be selected.
  template <class Key>
  void note_history(std::span<const PriorDraw> history, Key&& key) {
    for (std::size_t i = 0; i < history.size(); ++i)
      if (history[i].drawn) note(key(i), true);
    for (std::size_t i = 0; i < history.size(); ++i) {
      if (history[i].drawn) continue;
      const auto it = usage.find(key(i));
      if (it != usage.end()) ++it->second.count;
    }
  }

  bool select(const std::string& key, bool drawn) {
    if (drawn || !remaining) return false;
    const auto i = usage.find(key);
    if (i == usage.end() || !i->second.drawn || i->second.count > 32) return false;
    --remaining;
    return true;
  }
};

// The title can publish a pipeline before read_listed reaches it. Sharing by
// key then replaces an interned state with an equal but independently allocated
// one. Keep only those displaced identities until the history scan finishes.
class ListedStates {
  std::unordered_map<std::size_t, std::shared_ptr<const GraphicsState>> displaced_;

 public:
  void note(std::size_t index, const std::shared_ptr<const GraphicsState>& listed, const GraphicsState* shared) {
    if (listed.get() != shared) displaced_.emplace(index, listed);
  }

  [[nodiscard]] const GraphicsState* get(std::size_t index, const GraphicsState* shared) const {
    const auto it = displaced_.find(index);
    return it == displaced_.end() ? shared : it->second.get();
  }
};

// A mesh pair can have two shared states and differ only in which
// additional states have been requested. Match on the identical pixel
// shader and two interned states. Never combine unfamiliar shader stages.
class MeshAlternates {
  struct Row {
    const void* state;
    std::size_t index;
    bool drawn;
  };
  using Rows = std::vector<Row>;
  using Meshes = std::map<std::string, Rows, std::less<>>;
  std::map<std::string, Meshes, std::less<>> pixels_;

 public:
  struct Choice {
    std::size_t shaders, graphics;
  };

  void note(std::string_view mesh, std::string_view pixel, const void* state, std::size_t index, bool drawn) {
    if (!state || mesh.empty() || pixel.empty()) return;
    auto& meshes = pixels_[std::string(pixel)];
    if (meshes.size() > 2) return;
    auto& rows = meshes[std::string(mesh)];
    if (rows.size() > 8) return;
    const auto hit = std::ranges::find(rows, state, &Row::state);
    if (hit == rows.end()) rows.push_back({state, index, drawn});
    else hit->drawn |= drawn;
  }

  [[nodiscard]] std::vector<Choice> select() const {
    std::vector<Choice> choices;
    for (const auto& entry : pixels_) {
      const auto& meshes = entry.second;
      if (meshes.size() != 2) continue;
      const Rows* targets = &meshes.begin()->second;
      const Rows* donors = &meshes.rbegin()->second;
      if (targets->size() > donors->size()) std::swap(targets, donors);
      if (targets->size() != 2 || donors->size() <= 2 || donors->size() > 8) continue;
      const auto contains = [](const Rows& rows, const Row& r) {
        return std::ranges::find(rows, r.state, &Row::state) != rows.end();
      };
      if (!contains(*donors, targets->front()) || !contains(*donors, targets->back())) continue;
      for (const auto& donor : *donors) {
        if (!donor.drawn || contains(*targets, donor)) continue;
        choices.push_back({targets->front().index, donor.index});
        if (choices.size() == 64) return choices;
      }
    }
    return choices;
  }
};

// Predictions never enter the history files. Only an actual first
// draw can turn one into a retained entry for the next session.
struct Ranked {
  static constexpr std::size_t limit = 64;
  static constexpr std::size_t row_size = 35;
  static constexpr std::size_t max_bytes = 2 * limit * row_size;
  std::unordered_set<std::string> bases, variants;

  static Ranked parse(std::string_view input) {
    Ranked out;
    if (input.size() > max_bytes || input.size() % row_size) return {};
    while (!input.empty()) {
      const auto row = input.substr(0, row_size);
      input.remove_prefix(row_size);
      if ((row[0] != 'B' && row[0] != 'Q') || row[1] != ' ' || row.back() != '\n') return {};
      const auto id = row.substr(2, 32);
      auto& target = row[0] == 'B' ? out.bases : out.variants;
      if (id.find_first_not_of("0123456789abcdef") != std::string_view::npos ||
          target.size() >= limit || !target.emplace(id).second) return {};
    }
    return out;
  }

  PriorDraw take(const std::string& id, PriorDraw prior, bool mask) {
    return {!prior.drawn && bases.erase(id) != 0, mask && !prior.quad && variants.erase(id) != 0};
  }
};

// A single hole between two draws is weak evidence when almost no
// permutations with this graphics state were used. A dense run still
// qualifies even for a state never drawn before.
struct StateUse {
  std::size_t listed = 0;
  std::size_t used = 0;

  void note(bool drawn) {
    ++listed;
    if (drawn) ++used;
  }

  bool frequent() const { return listed != 0 && used >= 1 + (listed - 1) / 25; }
};

// Look only at previous sessions. Adding a prediction to the input here
// would turn a single cluster into an unbounded chain of speculative work.
struct NeighborBudget {
  std::size_t bases = 384;
  std::size_t variants = 128;

  PriorDraw select(std::span<const PriorDraw> history, std::size_t i, bool mask, bool allow_gap = true) {
    if (i >= history.size()) return {};
    const bool gap = i > 0 && i + 1 < history.size() && history[i - 1].drawn && history[i + 1].drawn;
    bool base = false, quad = false;
    if (bases && !history[i].drawn) {
      unsigned left = 0, right = 0;
      for (std::size_t n = 1; n <= 8; ++n) {
        if (i >= n && history[i - n].drawn) ++left;
        if (i + n < history.size() && history[i + n].drawn) ++right;
      }
      base = (gap && allow_gap) || left >= 7 || right >= 7;
      if (base) --bases;
    }
    if (variants && mask && !history[i].quad && gap && (history[i - 1].quad || history[i + 1].quad)) {
      quad = true;
      --variants;
    }
    return {base, quad};
  }
};

}  // namespace larp::gpu::pipeline::neighbors
