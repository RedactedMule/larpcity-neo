// larp_gpu shows.rs: descriptors of destroyed objects (see shows.h).
#include <array>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/shows.h"

using namespace larp;
namespace shows = larp::gpu::shows;

namespace {

constexpr usize kHeap = 0x1000;
constexpr u32 kStep = 64;
constexpr std::array<u32, 3> kEnds = {10, 20, 30};
constexpr usize kObject = 0xABC;
constexpr std::string_view kShape = "256x256x1 levels=1 format=10 flags=0x4 dimension=3, object 0xabc";

usize slot(u32 index) { return kHeap + usize{index} * kStep; }

}  // namespace

TEST(gpu_shows_wrote_and_gone_marks_a_stale_descriptor) {
  shows::detail::reset();
  shows::heap(kHeap, kStep, kEnds);
  shows::detail::wrote_at(slot(2), kObject, kShape, "a draw", 5);
  CHECK(!shows::stale_any());
  CHECK(shows::detail::line_text().empty());

  shows::detail::gone_at(kObject, kShape, 7);
  CHECK(shows::stale_any());
  const std::string line = shows::detail::line_text();
  CHECK(line.find("since the start 1 objects destroyed while 1 descriptors showed them") != std::string::npos);
  CHECK(line.find("now 1") != std::string::npos);
  CHECK(line.find("1 a title slot written a draw") != std::string::npos);

  // Written again: no longer stale, counted.
  shows::detail::wrote_at(slot(2), 0, kShape, "a clear", 8);
  CHECK(!shows::stale_any());
  CHECK(shows::detail::line_text().find("1 of those written again since") != std::string::npos);
}

TEST(gpu_shows_place_names_the_three_regions) {
  shows::detail::reset();
  shows::heap(kHeap, kStep, kEnds);
  for (const u32 index : {1u, 15u, 25u}) {
    shows::detail::wrote_at(slot(index), kObject + index, kShape, "a draw", 1);
    shows::detail::gone_at(kObject + index, kShape, 2);
  }
  const std::string line = shows::detail::line_text();
  CHECK(line.find("1 a title slot written a draw") != std::string::npos);
  CHECK(line.find("1 a single slot of a list's written a draw") != std::string::npos);
  CHECK(line.find("1 a staged view's slot written a draw") != std::string::npos);
}

TEST(gpu_shows_listed_counts_a_bind_that_names_a_stale_slot) {
  shows::detail::reset();
  shows::heap(kHeap, kStep, kEnds);
  shows::detail::wrote_at(slot(3), kObject, kShape, "a draw", 5);
  shows::detail::gone_at(kObject, kShape, 7);
  const std::array<u32, 2> words = {3, 0x8000'0004u};
  shows::listed(words, [](u32 index) { return slot(index); }, [] { return std::string("test program"); });
  CHECK(shows::detail::line_text().find("1 binds whose list of slots named one") != std::string::npos);
}

TEST(gpu_shows_heap_reuse_drops_what_was_there) {
  shows::detail::reset();
  shows::heap(kHeap, kStep, kEnds);
  shows::detail::wrote_at(slot(3), kObject, kShape, "a draw", 5);
  shows::detail::gone_at(kObject, kShape, 7);
  CHECK(shows::stale_any());
  shows::heap(kHeap, kStep, kEnds);
  CHECK(!shows::stale_any());
}

TEST(gpu_shows_install_fills_the_wrote_hook) {
  shows::install();
  const auto wrote = gpu::present::present_hooks().shows_wrote;
  CHECK(wrote != nullptr);
  shows::detail::reset();
  wrote(slot(4), nullptr, "a null view");
  CHECK(!shows::stale_any());
}
