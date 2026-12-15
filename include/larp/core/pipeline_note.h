#pragma once

#include <array>
#include <string_view>

namespace larp::crash {

// Only short, process-owned shader identifiers. The reporting thread must
// never take a pipeline lock or follow a pointer into a failing worker.
using PipelineNote = std::array<char, 160>;
inline constinit thread_local PipelineNote pipeline_note{};

class PipelineScope {
 public:
  PipelineScope(std::string_view phase, std::string_view label) noexcept : previous_(pipeline_note) {
    std::size_t pos = 0;
    for (auto part : {phase, std::string_view(" "), label}) {
      for (char c : part) {
        if (pos == pipeline_note.size() - 1) break;
        pipeline_note[pos++] = c;
      }
    }
    pipeline_note[pos] = 0;
  }
  ~PipelineScope() { pipeline_note = previous_; }
  PipelineScope(const PipelineScope&) = delete;
  PipelineScope& operator=(const PipelineScope&) = delete;

 private:
  PipelineNote previous_;
};

}  // namespace larp::crash
