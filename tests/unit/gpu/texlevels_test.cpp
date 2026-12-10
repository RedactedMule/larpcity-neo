// texlevels.rs: the textures behind two picture faults, the slot exposures,
// the list binds and the two lines.
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
#include "larp/gpu/texlevels.h"

using namespace larp;
namespace tl = larp::gpu::texlevels;

namespace {

struct Captured {
  std::vector<std::string> debug;
  std::vector<std::string> warn;
};

Captured g_cap;
u64 g_finished = 0;

u64 finished() { return g_finished; }
void debug(std::string_view line) { g_cap.debug.emplace_back(line); }
void warn(std::string_view line) { g_cap.warn.emplace_back(line); }

void setup() {
  g_cap = {};
  g_finished = 0;
  tl::detail::reset();
  tl::set_texlevels_hooks({finished, debug, warn});
}

tl::Tex tex(u64 address, u64 bytes, u64 width, u32 height, u32 slices, u32 mips, u32 format, bool registry) {
  return tl::Tex{address, bytes, width, height, slices, mips, format, registry};
}

usize occurrences(std::string_view hay, std::string_view needle) {
  usize n = 0;
  for (usize at = hay.find(needle); at != std::string_view::npos; at = hay.find(needle, at + needle.size())) ++n;
  return n;
}

}  // namespace

TEST(gpu_texlevels_bound_names_lacking_views_by_texture) {
  setup();
  const tl::Tex a = tex(0x2000, 0x4000, 1024, 512, 1, 5, 28, true);
  const tl::Tex b = tex(0x1000, 0x1000, 64, 64, 2, 4, 10, false);

  bool full_named = false;
  tl::bound(tl::kFull, false, [&] { full_named = true; return a; }, {0, 1}, 0, 0);
  tl::bound(tl::kNotDrained, false, [&] { full_named = true; return a; }, {0, 1}, 0, 0);
  CHECK(!full_named);

  usize named = 0;
  tl::bound(tl::kNever, false, [&] { ++named; return a; }, {2, 5}, 1, tl::kNeverRead);
  tl::bound(tl::kNever, false, [&] { ++named; return a; }, {2, 5}, 1, tl::kNeverRead);
  tl::bound(tl::kMissing, false, [&] { ++named; return a; }, {3, 6}, 1, 4);
  tl::bound(tl::kObjMissing, false, [&] { ++named; return b; }, {0, 4}, 0, 0);
  CHECK(named == 4);

  tl::report(2.0);
  REQUIRE(g_cap.debug.size() == 2);
  CHECK(g_cap.debug[0] ==
        "  texture views stages bound lacking levels, per frame (table and list entries a stage names; programs "
        "that pick textures by index are not seen): registry textures with every viewed level's bytes there 0.5, "
        "their first copy not drained at the bind (it runs before the list) 0.5; lacking the bytes of a viewed "
        "level: no bytes ever copied (uploads dropped) 1.00, pages of a viewed level not there at the last read "
        "(zeros) 0.50; viewed from a level finer than the host texture holds (clamped, drawn coarser) 0.00; texture "
        "objects fed by the title's events 0.0, fed with pages not there at the last fill 0.50; by texture, most "
        "bound first (2 textures) [placed 0x2000+0x4000 1024x512x1 format 28 levels 5: viewed 3-5, held from 1, "
        "bytes there from 4: no bytes ever copied 1.0, pages of a viewed level not there at its read 0.5; object "
        "0x1000+0x1000 64x64x2 format 10 levels 4: viewed 0-3, held from 0, bytes there from 0: fed, pages not "
        "there at its last fill 0.5]");
}

TEST(gpu_texlevels_report_orders_by_binds_then_address) {
  setup();
  const tl::Tex a = tex(0x2000, 0x100, 8, 8, 1, 1, 1, true);
  const tl::Tex c = tex(0x0800, 0x100, 8, 8, 1, 1, 1, true);
  const tl::Tex b = tex(0x1000, 0x100, 8, 8, 1, 1, 1, true);
  tl::bound(tl::kNever, false, [&] { return a; }, {0, 1}, 0, tl::kNeverRead);
  tl::bound(tl::kNever, false, [&] { return c; }, {0, 1}, 0, tl::kNeverRead);
  tl::bound(tl::kMissing, false, [&] { return b; }, {0, 1}, 0, 0);
  tl::bound(tl::kMissing, false, [&] { return b; }, {0, 1}, 0, 0);

  tl::report(1.0);
  REQUIRE(g_cap.debug.size() == 2);
  const std::string& line = g_cap.debug[0];
  const usize at_b = line.find("placed 0x1000+");
  const usize at_c = line.find("placed 0x800+");
  const usize at_a = line.find("placed 0x2000+");
  REQUIRE(at_b != std::string::npos);
  REQUIRE(at_c != std::string::npos);
  REQUIRE(at_a != std::string::npos);
  // Most bound first; the same count by address, lower first.
  CHECK(at_b < at_c && at_c < at_a);
}

TEST(gpu_texlevels_report_names_clamped_views_and_levels) {
  setup();
  const tl::Tex a = tex(0x400, 0x100, 8, 8, 1, 3, 1, true);
  tl::bound(tl::kObjFed, true, [&] { return a; }, {0, 2}, 0, 0);
  tl::bound(tl::kNever, false, [&] { return a; }, {1, 2}, 1, tl::kNeverRead);

  tl::report(1.0);
  REQUIRE(g_cap.debug.size() == 2);
  // "viewed finer than held" is the clamped count, beside the kind.
  CHECK(g_cap.debug[0].find("viewed finer than held") != std::string::npos);
  // "fed" is not a lacking kind: only the clamped count is named beside it.
  CHECK(g_cap.debug[0].find(": no bytes ever copied 1.0, viewed finer than held 1.0") != std::string::npos);
  CHECK(g_cap.debug[0].find("bytes there from (no read copied)") != std::string::npos);
  CHECK(g_cap.debug[0].find("clamped, drawn coarser) 1.00") != std::string::npos);

  setup();
  const tl::Tex b = tex(0x800, 0x100, 8, 8, 1, 1, 1, true);
  tl::bound(tl::kMissing, false, [&] { return b; }, {0, 1}, 0, tl::kNoneThere);
  tl::report(1.0);
  REQUIRE(g_cap.debug.size() == 2);
  CHECK(g_cap.debug[0].find("bytes there from none") != std::string::npos);
}

TEST(gpu_texlevels_report_shows_the_first_sixteen_textures) {
  setup();
  for (u32 i = 0; i < 17; ++i) {
    const u64 address = 0x1000 + u64{i} * 0x100;
    tl::bound(tl::kNever, false, [=] { return tex(address, 0x100, 8, 8, 1, 1, 1, true); }, {0, 1}, 0,
              tl::kNeverRead);
  }
  tl::report(1.0);
  REQUIRE(g_cap.debug.size() == 2);
  CHECK(occurrences(g_cap.debug[0], "placed ") == 16);
  CHECK(g_cap.debug[0].find("placed 0x1000+") != std::string::npos);
  CHECK(g_cap.debug[0].find("placed 0x2000+") == std::string::npos);
  CHECK(g_cap.debug[0].find("(17 textures)") != std::string::npos);
}

TEST(gpu_texlevels_bound_past_the_last_kind_counts_as_clamped) {
  setup();
  bool named = false;
  tl::bound(99, false,
            [&] {
              named = true;
              return tex(0x1000, 0x100, 8, 8, 1, 1, 1, true);
            },
            {0, 1}, 0, 0);
  // 99 is not a lacking kind and not clamped, so its texture is not made;
  // the clamped index is the last kind, so the global clamped count is 1.
  CHECK(!named);
  tl::report(1.0);
  REQUIRE(g_cap.debug.size() == 2);
  CHECK(g_cap.debug[0].find("viewed from a level finer than the host texture holds (clamped, drawn coarser) 1.00") !=
        std::string::npos);
  CHECK(g_cap.debug[0].find("(0 textures)") != std::string::npos);
}

TEST(gpu_texlevels_exposed_counts_at_once_and_names_the_first_sixteen) {
  setup();
  bool named_held = false;
  for (u32 i = 0; i < 17; ++i) {
    tl::exposed(tl::kShowedOther, false, true, tl::kBeforeCopied, true, [=] { return "at 0x" + std::to_string(i); });
  }
  tl::exposed(tl::kShowedMoved, true, true, tl::kBeforeOwn, true, [&] {
    named_held = true;
    return std::string("held");
  });
  CHECK(!named_held);
  REQUIRE(g_cap.warn.size() == 16);
  CHECK(g_cap.warn[0] ==
        "texture events: a slot was made at once to show a texture whose copy had not run, and a list of a submission "
        "not finished then had bound it (a draw read the texture before its bytes) showed=\"another texture\" "
        "texture=at 0x0");

  tl::report(1.0);
  REQUIRE(g_cap.debug.size() == 2);
  const std::string& line = g_cap.debug[1];
  CHECK(line.find("by what the slot showed: [the same texture 0.00 (0.00), nothing 0.00 (0.00), a texture, the "
                  "record copied 0.00 (0.00), another texture 17.00 (17.00),") != std::string::npos);
  CHECK(line.find("so 0) 17.00 (17.00), of them with the old texture still in the registry 17.00 (17.00);") !=
        std::string::npos);
  CHECK(line.find("holds begun while so exposed 1.00 (1.00) (in brackets: reads the hold kept on the old texture), "
                  "of them of the slot's old view but for its address 1.00 (1.00)") != std::string::npos);
}

TEST(gpu_texlevels_exposed_nothing_is_counted_by_its_before) {
  setup();
  bool named = false;
  tl::exposed(tl::kShowedNothing, false, std::nullopt, tl::kBeforeOwn, false, [&] {
    named = true;
    return std::string("a texture");
  });
  tl::exposed(tl::kShowedNothing, false, std::nullopt, tl::kBeforeCopied, true, [&] {
    named = true;
    return std::string("a texture");
  });
  // The second was in flight: it is named, and only it.
  CHECK(named);
  REQUIRE(g_cap.warn.size() == 1);
  CHECK(g_cap.warn[0].find("texture events:") == 0);
  CHECK(g_cap.warn[0].find("showed=\"nothing\" texture=a texture") != std::string::npos);

  tl::report(1.0);
  REQUIRE(g_cap.debug.size() == 2);
  const std::string& line = g_cap.debug[1];
  CHECK(line.find("nothing 2.00 (1.00)") != std::string::npos);
  CHECK(line.find("of \"nothing\", by whose the record is: [the slot's own record (an event's) 1.00 (0.00), a "
                  "record copied into it 1.00 (1.00)]") != std::string::npos);
  CHECK(line.find("so 0) 0.00 (0.00), of them with the old texture still in the registry 0.00 (0.00)") !=
        std::string::npos);
}

TEST(gpu_texlevels_clamps_a_class_past_the_last) {
  setup();
  tl::exposed(99, false, std::nullopt, 99, false, [] { return std::string(); });
  tl::report(1.0);
  REQUIRE(g_cap.debug.size() == 2);
  CHECK(g_cap.debug[1].find("at another address 1.00 (0.00)") != std::string::npos);
}

TEST(gpu_texlevels_exposed_nothing_clamps_before_past_the_last) {
  setup();
  bool named = false;
  tl::exposed(tl::kShowedNothing, false, std::nullopt, 99, false, [&] {
    named = true;
    return std::string("a texture");
  });
  CHECK(!named);
  tl::report(1.0);
  REQUIRE(g_cap.debug.size() == 2);
  // The last before bucket, not the first and not out of bounds.
  CHECK(g_cap.debug[1].find("of \"nothing\", by whose the record is: [the slot's own record (an event's) 0.00 "
                            "(0.00), a record copied into it 1.00 (0.00)]") != std::string::npos);
}

TEST(gpu_texlevels_moved_false_is_not_still_in_the_registry) {
  setup();
  // Engaged false: the slot's old view but for its address, and its old
  // texture is not in the registry, so MOVED[0] counts it and MOVED[1] not.
  tl::exposed(tl::kShowedOther, false, false, tl::kBeforeOwn, false, [] { return std::string("a"); });
  // Empty: not a moved view at all, so neither MOVED counter counts it.
  tl::exposed(tl::kShowedOther, false, std::nullopt, tl::kBeforeOwn, false, [] { return std::string("b"); });
  tl::report(1.0);
  REQUIRE(g_cap.debug.size() == 2);
  CHECK(g_cap.debug[1].find("so 0) 1.00 (0.00), of them with the old texture still in the registry 0.00 (0.00);") !=
        std::string::npos);
}

TEST(gpu_texlevels_binds_are_stamped_by_the_submission_that_runs_them) {
  setup();
  constexpr usize list = 0x1234'5000;
  constexpr u64 handle = 7;
  tl::bind(list, handle);
  tl::bind(list, handle);
  tl::bind(list, 8);
  tl::submitted(list, 7);
  g_finished = 5;
  CHECK(tl::in_flight(handle, 8));
  CHECK(!tl::in_flight(8, 7));
  CHECK(!tl::in_flight(handle, 7));
  tl::submitted(list, 9);
  g_finished = 8;
  CHECK(tl::in_flight(handle, 10));
  CHECK(!tl::in_flight(handle, 9));

  // A reset list is not stamped: without the reset, 12 would be in flight.
  tl::reset(list);
  tl::submitted(list, 12);
  g_finished = 9;
  CHECK(!tl::in_flight(handle, 13));
  CHECK(!tl::in_flight(8, 13));

  // A list never bound has nothing to stamp.
  tl::submitted(0x9999, 12);
  CHECK(!tl::in_flight(0, 13));
}

TEST(gpu_texlevels_submitted_same_number_keeps_the_previous_stamp) {
  setup();
  constexpr usize list = 0x1234'6000;
  constexpr u64 handle = 42;
  tl::bind(list, handle);
  tl::submitted(list, 7);
  tl::submitted(list, 9);
  tl::submitted(list, 9);
  g_finished = 5;
  // Without the same-number guard the second 9 would leave [9, 9]; only the
  // retained 7 is < 8, so this is the stamp that makes this true.
  CHECK(tl::in_flight(handle, 8));
  CHECK(tl::in_flight(handle, 10));
  CHECK(!tl::in_flight(handle, 7));
}

TEST(gpu_texlevels_in_flight_excludes_the_finished_submission) {
  setup();
  constexpr usize list_eq = 0x1234'7000;
  constexpr usize list_next = 0x1234'8000;
  constexpr u64 handle_eq = 43;
  constexpr u64 handle_next = 44;
  tl::bind(list_eq, handle_eq);
  tl::bind(list_next, handle_next);
  tl::submitted(list_eq, 10);
  tl::submitted(list_next, 11);
  g_finished = 10;

  bool named_eq = false;
  const bool eq = tl::in_flight(handle_eq, 11);
  CHECK(!eq);
  tl::exposed(tl::kShowedOther, false, std::nullopt, tl::kBeforeOwn, eq, [&] {
    named_eq = true;
    return std::string("eq");
  });

  bool named_next = false;
  const bool next = tl::in_flight(handle_next, 12);
  CHECK(next);
  tl::exposed(tl::kShowedOther, false, std::nullopt, tl::kBeforeOwn, next, [&] {
    named_next = true;
    return std::string("next");
  });

  CHECK(!named_eq);
  CHECK(named_next);
  REQUIRE(g_cap.warn.size() == 1);
  CHECK(g_cap.warn[0].find("texture=next") != std::string::npos);
}

TEST(gpu_texlevels_report_clears_what_it_wrote) {
  setup();
  const tl::Tex a = tex(0x1000, 0x100, 8, 8, 1, 2, 1, true);
  tl::bound(tl::kNever, false, [&] { return a; }, {0, 2}, 0, tl::kNeverRead);
  tl::exposed(tl::kShowedOther, false, true, tl::kBeforeOwn, true, [] { return std::string("a"); });
  tl::report(1.0);
  REQUIRE(g_cap.debug.size() == 2);
  CHECK(g_cap.debug[1].find("another texture 1.00 (1.00)") != std::string::npos);

  tl::report(1.0);
  REQUIRE(g_cap.debug.size() == 4);
  CHECK(g_cap.debug[2].find("(0 textures) []") != std::string::npos);
  CHECK(g_cap.debug[2].find("bytes there 0.0, their first copy not drained") != std::string::npos);
  CHECK(g_cap.debug[3].find("another texture 0.00 (0.00)") != std::string::npos);
  CHECK(g_cap.debug[3].find("holds begun while so exposed 0.00 (0.00)") != std::string::npos);
}

TEST(gpu_texlevels_zero_frames_prints_rust_nan) {
  setup();
  tl::report(0.0);
  REQUIRE(g_cap.debug.size() == 2);
  // No counts: every ratio is 0/0, printed as Rust's NaN, not the C library's nan.
  CHECK(g_cap.debug[0].find("NaN") != std::string::npos);
  CHECK(g_cap.debug[1].find("NaN") != std::string::npos);
}
