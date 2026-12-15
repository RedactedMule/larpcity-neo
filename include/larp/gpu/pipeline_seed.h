#pragma once

#include <atomic>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_set>

namespace larp::gpu::pipeline {

// Portable hints consist entirely of pipeline keys. Neither shader binaries
// nor driver blobs from the previous run cross the profile boundary.
struct DrawSeed {
  using Keys = std::unordered_set<std::string>;
  Keys bases, quads;
  static constexpr std::size_t limit = 8192;
  static constexpr std::size_t min_profile = 512;
  static constexpr std::size_t min_matches = 8;

  static Keys parse(std::string_view bytes) {
    if (bytes.size() > 34 * limit) return {};
    Keys keys;
    while (!bytes.empty()) {
      const auto end = bytes.find('\n');
      if (end == bytes.npos) return {};  // potentially torn write
      auto row = bytes.substr(0, end);
      bytes.remove_prefix(end + 1);
      if (row.ends_with('\r')) row.remove_suffix(1);
      if (row.size() != 32 || row.find_first_not_of("0123456789abcdef") != row.npos) return {};
      keys.emplace(row);
      if (keys.size() > limit) return {};
    }
    return keys;
  }

  static DrawSeed read(const std::filesystem::path& folder) {
    const auto keys = [&](const char* name) -> Keys {
      const auto path = folder / name;
      std::error_code ec;
      if (!std::filesystem::is_regular_file(path, ec)) return {};
      std::ifstream in(path, std::ios::binary);
      std::string bytes(34 * limit + 1, '\0');
      in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      if (!in.eof() || in.bad()) return {};
      bytes.resize(static_cast<std::size_t>(in.gcount()));
      return parse(bytes);
    };
    DrawSeed out;
    out.bases = keys("drawn-pipelines.txt");
    if (!out.bases.empty()) {
      out.quads = keys("quad-pipelines.txt");
      std::erase_if(out.quads, [&](const auto& name) { return !out.bases.contains(name); });
    }
    return out;
  }
};

// A small or unrelated seed may retain an exact hit, but must not decide
// which other pipelines are deferred on a first run. Count distinct hits.
class SeedOverlap {
 public:
  bool observe(const DrawSeed& seed, const std::string& key) {
    return observe(seed.bases, key);
  }

  bool observe(const DrawSeed::Keys& keys, const std::string& key) {
    if (!keys.contains(key)) return false;
    if (keys.size() >= DrawSeed::min_profile && !ready()) {
      std::lock_guard lock(mu_);
      if (seen_.size() < DrawSeed::min_matches && seen_.emplace(key).second &&
          seen_.size() == DrawSeed::min_matches)
        ready_.store(true, std::memory_order_relaxed);
    }
    return true;
  }

  bool ready() const { return ready_.load(std::memory_order_relaxed); }

 private:
  std::atomic<bool> ready_{false};
  std::mutex mu_;
  DrawSeed::Keys seen_;
};

// Validate the two histories independently. Repeated keys, or a handful
// of hits split across unrelated profiles, cannot enable deferral.
class FamilyHistory {
  SeedOverlap local_, imported_;

 public:
  bool observe(const DrawSeed::Keys& local, const DrawSeed& seed, const std::string& key) {
    const bool local_hit = local_.observe(local, key);
    return imported_.observe(seed, key) || local_hit;
  }

  bool ready() const { return local_.ready() || imported_.ready(); }
};

}  // namespace larp::gpu::pipeline
