// writers.rs's diagnostics: the switch, chains, what a fault's byte was in,
// the creations it is reported by, and the root-view binders.
#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/writers.h"

using namespace larp;
namespace wr = larp::gpu::writers;
namespace wd = larp::gpu::writers::detail;
namespace rg = larp::gpu::regions;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

bool has(const std::string& text, std::string_view part) { return text.find(part) != std::string::npos; }

wr::Chain chain_of(std::initializer_list<u64> frames) {
  wr::Chain chain{};
  usize i = 0;
  for (const u64 f : frames) {
    if (i < chain.size()) chain[i++] = f;
  }
  return chain;
}

usize prefix_count(const std::vector<std::string>& lines, std::string_view prefix) {
  usize n = 0;
  for (const std::string& line : lines) {
    if (line.starts_with(prefix)) ++n;
  }
  return n;
}

// Clears the hooks even when a test stops early.
struct HooksGuard {
  ~HooksGuard() { wr::set_hooks(wr::Hooks{}); }
};

}  // namespace

TEST(gpu_writers_switch_is_only_one) {
  CK(!wd::switch_is_on(std::nullopt));
  CK(!wd::switch_is_on(std::string_view()));
  CK(!wd::switch_is_on(std::string_view("0")));
  CK(!wd::switch_is_on(std::string_view("true")));
  CK(wd::switch_is_on(std::string_view("1")));
}

TEST(gpu_writers_observing_follows_the_switch) {
  wd::force_observing(true);
  CK(wr::observing());
  wd::force_observing(false);
  CK(!wr::observing());
  wd::force_observing(std::nullopt);
  // The environment's answer, read once: either way the call agrees.
  const bool on = wr::observing();
  CK(on == wr::observing());
}

TEST(gpu_writers_reset_clears_a_forced_observing_switch) {
  // The environment's answer, captured via the unset force (the env read
  // itself is cached in observing(), so this stays the same all run).
  wd::force_observing(std::nullopt);
  const bool env_on = wr::observing();
  wd::force_observing(!env_on);
  CK(wr::observing() == !env_on);
  // reset() clears the force: observing() falls back to the env answer.
  // If reset left the force in place this would still read !env_on.
  wd::reset();
  CK(wr::observing() == env_on);
}

TEST(gpu_writers_chains_name_only_frames_outside_the_layer) {
  const usize here = reinterpret_cast<usize>(&gpu_writers_chains_name_only_frames_outside_the_layer);
  CK(wr::module_of(here) != 0);
  CK(wr::module_of(here) == wd::ours());
  CK(wr::chain_text(wr::Chain{}) == "");
  CK(wr::chain_text(chain_of({0x10, 0x20})) == "0x10 < 0x20");
  const wr::Chain title = wr::title_chain();
  // Every frame the chain keeps must be outside the layer's own module.
  for (const u64 f : title) {
    if (f != 0) CK(wr::module_of(static_cast<usize>(f)) != wd::ours());
  }
}

TEST(gpu_writers_title_chain_within_honors_the_frame_count) {
  // From here the nearest frames are this test and the harness's main, both
  // in our module and filtered out, so a depth of 1 or 2 keeps nothing. A
  // depth that ignored the count and always walked 16 would reach the
  // process-entry frames outside our module and fail these.
  CK(wr::title_chain_within<1>() == wr::Chain{});
  CK(wr::title_chain_within<2>() == wr::Chain{});
  CK(wd::chain_within(0) == wr::Chain{});
  const wr::Chain deep = wr::title_chain_within<64>();
  CK(deep[0] != 0);
  for (const u64 f : deep) {
    if (f != 0) CK(wr::module_of(static_cast<usize>(f)) != wd::ours());
  }
}

TEST(gpu_writers_layers_frame_is_the_nearest_title_or_layer_frame) {
  HooksGuard guard;
  const usize here = reinterpret_cast<usize>(&gpu_writers_layers_frame_is_the_nearest_title_or_layer_frame);
  const std::optional<u64> off = wd::layers_frame(chain_of({static_cast<u64>(here), 0x1234}));
  REQUIRE(off.has_value());
  CK(*off == here - wd::ours());
  CK(!wd::layers_frame(wr::Chain{}).has_value());

  wr::Hooks hooks;
  hooks.in_title = [](u64 frame) -> std::optional<bool> {
    return frame == 0x1234 ? std::optional<bool>(false) : std::optional<bool>(true);
  };
  wr::set_hooks(hooks);
  // A frame in another module is passed over; the next is the layer's.
  CK(wd::layers_frame(chain_of({0x1234, static_cast<u64>(here)})) == std::optional<u64>(here - wd::ours()));
  // A frame in the title's image stops it: the nearest title frame is not ours.
  CK(!wd::layers_frame(chain_of({0x1234, 0x5678, static_cast<u64>(here)})).has_value());
}

TEST(gpu_writers_layers_frame_unknown_in_title_stops_the_walk) {
  HooksGuard guard;
  const usize here = reinterpret_cast<usize>(&gpu_writers_layers_frame_unknown_in_title_stops_the_walk);
  wr::Hooks hooks;
  hooks.in_title = [](u64) -> std::optional<bool> { return std::nullopt; };
  wr::set_hooks(hooks);
  // Unknown is not false: the walk stops at the foreign frame instead of
  // skipping it to reach the layer's frame behind it, as false would.
  CK(!wd::layers_frame(chain_of({0x1234, static_cast<u64>(here)})).has_value());
  // Unknown is not false for chain words either: no "not the title's" prefix.
  CK(wd::chain_words(chain_of({0x1234, 0x5678})) == "0x1234 < 0x5678");
  // The layer's own module is still recognised before in_title is asked.
  CK(wd::layers_frame(chain_of({static_cast<u64>(here), 0x1234})) == std::optional<u64>(here - wd::ours()));
}

TEST(gpu_writers_at_and_object_words_are_the_rust_lines) {
  const std::array<u64, wr::kAts> all{1, 2, 0, 3, 4};
  CK(wd::at_words(all) ==
     "inside an open write lock 1, in a final range 2, outside any open lock 3, where locks are not followed 4");
  CK(wd::at_words(std::array<u64, wr::kAts>{}) == "none");
  CK(wd::object_words(std::nullopt) == "");
  CK(wd::object_words(std::optional<std::optional<std::string_view>>(std::optional<std::string_view>{})) ==
     " (a buffer object in the class)");
  CK(wd::object_words(std::optional<std::optional<std::string_view>>(std::string_view("a read lock"))) ==
     " (a buffer object that left the class: a read lock)");
}

TEST(gpu_writers_creation_words_carry_flags_verdict_and_chain) {
  const wr::Desc desc{0x1000, 64, false, wr::Verdict::registered(larp::gpu::bufobj::Heap::WcHeap),
                      wr::Flags{0x104, 0x1a, true}, chain_of({0x10, 0x20})};
  CK(desc.words() ==
     "64 B at 0x1000, bind 0x104, mem_flags 0x1a (CPU's kind 2, GPU's kind 3, the readback mark), a ring member, "
     "registered (write-combined heap), created by 0x10 < 0x20");
  CK(wr::Desc::kind_words(wr::Kind{true, wr::Verdict::left_out(larp::gpu::bufobj::Out::GpuWrite), std::nullopt,
                                   chain_of({0x30})}) ==
     "flags not read, borrowed memory, a GPU-write bind, created by 0x30");
  CK(wr::Desc::kind_words(wr::Kind{false, wr::Verdict::texture(), std::nullopt, wr::Chain{}}) ==
     "flags not read, no class (a texture), created by (no frame outside the layer)");
  CK(wr::Verdict::registered(larp::gpu::bufobj::Heap::Coherent).words(false) == "registered (coherent heap)");
  CK(wr::Verdict::undecided().words(false) == "no class (not decided)");
  CK(wr::Verdict::left_out(larp::gpu::bufobj::Out::Readback).words(false) == "the readback mark");
}

TEST(gpu_writers_faults_name_the_byte_and_its_creation) {
  HooksGuard guard;
  wd::reset();
  wd::force_observing(true);
  wr::Hooks hooks;
  hooks.creation_at = [](usize at) -> std::optional<wr::Desc> {
    if (at < 0x1000 || at >= 0x1040) return std::nullopt;
    return wr::Desc{0x1000, 0x40, false, wr::Verdict::registered(larp::gpu::bufobj::Heap::WcHeap),
                    wr::Flags{0x1, 0x2, false}, chain_of({0x10, 0x20})};
  };
  hooks.object_at = [](usize at) -> std::optional<wr::ObjectState> {
    if (at >= 0x1000 && at < 0x1010) return wr::ObjectState{true, true, {}};
    if (at >= 0x1010 && at < 0x1020) return wr::ObjectState{true, false, {}};
    return std::nullopt;
  };
  hooks.meeting_count = [](usize from, usize to, usize) -> usize {
    return from <= 0x1000 && 0x1000 < to ? 2 : 1;
  };
  hooks.base_of = [](usize) { return usize{0x5000}; };
  wr::set_hooks(hooks);

  wd::note_fault(chain_of({0x10, 0x20}), 0x1000);
  wd::note_fault(chain_of({0x10, 0x20}), 0x1010);
  const std::vector<std::string> lines = wd::report_lines();
  const std::string text = [&] {
    std::string all;
    for (const std::string& line : lines) all += line + "\n";
    return all;
  }();
  CK(has(text, "writers: 2 guard faults in 1 chains (0 of them by chains whose writing frame is the layer's)"));
  CK(has(text,
          "writer 2x in 0x5000 at 0x1000..=0x1010: 0x10 < 0x20; at the fault: inside an open write lock 1, outside "
          "any open lock 1; 2 in 64 KiB blocks other creations meet too; written in 1 creations: 2x 64 B at 0x1000, "
          "bind 0x1, mem_flags 0x2 (CPU's kind 2, GPU's kind 0), registered (write-combined heap), created by 0x10 "
          "< 0x20 (a buffer object in the class)"));
  CK(has(text,
          "written in 0x5000: 2x at 0x1000..=0x1010, by 1 chains (0 faults by the layer's writes); at the fault: "
          "inside an open write lock 1, outside any open lock 1; 2 in 64 KiB blocks other creations meet too; buffer "
          "objects: 2 faults in one in the class; 1 creations of 64 B, bind 0x1, mem_flags 0x2 (CPU's kind 2, GPU's "
          "kind 0), registered (write-combined heap), created by 0x10 < 0x20"));
  wd::reset();
}

TEST(gpu_writers_fault_meeting_one_creation_is_not_shared) {
  HooksGuard guard;
  wd::reset();
  wd::force_observing(true);
  wr::Hooks hooks;
  // Exactly one creation meets the block: not "other creations meet too".
  hooks.meeting_count = [](usize, usize, usize) -> usize { return 1; };
  wr::set_hooks(hooks);
  wd::note_fault(chain_of({0x10}), 0x1000);
  const std::vector<std::string> lines = wd::report_lines();
  const std::string text = [&] {
    std::string all;
    for (const std::string& line : lines) all += line + "\n";
    return all;
  }();
  CK(has(text,
         "writer 1x in 0x0 at 0x1000..=0x1000: 0x10; at the fault: where locks are not followed 1; 0 in 64 KiB "
         "blocks other creations meet too; written in 0 creations and in none: 1x in no creation seen, at "
         "0x1000..=0x1000"));
  CK(has(text,
         "written in 0x0: 1x at 0x1000..=0x1000, by 1 chains (0 faults by the layer's writes); at the fault: where "
         "locks are not followed 1; 0 in 64 KiB blocks other creations meet too; in no creation seen"));
  wd::reset();
}

TEST(gpu_writers_fault_without_a_meeting_hook_is_not_shared) {
  HooksGuard guard;
  wd::reset();
  wd::force_observing(true);
  // No meeting_count hook at all: the count is unknown, so not shared.
  wr::set_hooks(wr::Hooks{});
  wd::note_fault(chain_of({0x10}), 0x1000);
  const std::vector<std::string> lines = wd::report_lines();
  const std::string text = [&] {
    std::string all;
    for (const std::string& line : lines) all += line + "\n";
    return all;
  }();
  CK(has(text,
         "writer 1x in 0x0 at 0x1000..=0x1000: 0x10; at the fault: where locks are not followed 1; 0 in 64 KiB "
         "blocks other creations meet too; written in 0 creations and in none: 1x in no creation seen, at "
         "0x1000..=0x1000"));
  CK(has(text,
         "written in 0x0: 1x at 0x1000..=0x1000, by 1 chains (0 faults by the layer's writes); at the fault: where "
         "locks are not followed 1; 0 in 64 KiB blocks other creations meet too; in no creation seen"));
  wd::reset();
}

TEST(gpu_writers_fault_names_an_object_that_left_the_class) {
  HooksGuard guard;
  wd::reset();
  wd::force_observing(true);
  wr::Hooks hooks;
  hooks.creation_at = [](usize at) -> std::optional<wr::Desc> {
    if (at != 0x1000) return std::nullopt;
    return wr::Desc{0x1000, 0x40, false, wr::Verdict::registered(larp::gpu::bufobj::Heap::WcHeap),
                    wr::Flags{0x1, 0x2, false}, chain_of({0x10, 0x20})};
  };
  hooks.object_at = [](usize at) -> std::optional<wr::ObjectState> {
    if (at == 0x1000) return wr::ObjectState{false, false, "a read lock"};
    return std::nullopt;
  };
  wr::set_hooks(hooks);
  wd::note_fault(chain_of({0x10, 0x20}), 0x1000);
  const std::vector<std::string> lines = wd::report_lines();
  const std::string text = [&] {
    std::string all;
    for (const std::string& line : lines) all += line + "\n";
    return all;
  }();
  // The writer line carries the object state after the creation's words.
  CK(has(text,
         "written in 1 creations: 1x 64 B at 0x1000, bind 0x1, mem_flags 0x2 (CPU's kind 2, GPU's kind 0), "
         "registered (write-combined heap), created by 0x10 < 0x20 (a buffer object that left the class: a read "
         "lock)"));
  // The by-what-was-written line counts it among the ones that left.
  CK(has(text, "buffer objects: 0 faults in one in the class, 1 in one that left it by a read lock"));
  // An object out of the class at a non-WC address is untracked, not outside.
  CK(has(text, "at the fault: where locks are not followed 1;"));
  wd::reset();
}

TEST(gpu_writers_write_combined_heap_states_are_counted) {
  HooksGuard guard;
  constexpr usize kWc = 0x2'0000'0000;
  rg::detail::reset();
  rg::reserved(kWc, 0x4000'0000, 0x2000'3000, 0x283, 0x2404, false);
  REQUIRE(rg::in_wc_heap(kWc, 0x4000'0000));
  wd::reset();
  wd::force_observing(true);
  wr::Hooks hooks;
  hooks.wc_states = [](usize at, usize, std::array<u64, 3>& out) {
    if (at == kWc) out = {0, 1, 0};
    if (at == kWc + 1) out = {1, 0, 0};
    if (at == kWc + 2) out = {0, 0, 1};
    return true;
  };
  wr::set_hooks(hooks);
  wd::note_fault(chain_of({0x10}), kWc);
  wd::note_fault(chain_of({0x10}), kWc + 1);
  wd::note_fault(chain_of({0x10}), kWc + 2);
  wd::note_fault(chain_of({0x10}), kWc + 3);
  const std::vector<std::string> lines = wd::report_lines();
  const std::string text = [&] {
    std::string all;
    for (const std::string& line : lines) all += line + "\n";
    return all;
  }();
  CK(has(text,
          "at the fault: inside an open write lock 1, in a final range 1, in bytes a write of ours ended 1, outside "
          "any open lock 1"));
  CK(has(text, "written in 0x0: 4x at "));
  wd::reset();
  rg::detail::reset();
}

TEST(gpu_writers_wc_states_absent_counts_where_locks_are_not_followed) {
  HooksGuard guard;
  constexpr usize kWc = 0x2'0000'0000;
  rg::detail::reset();
  rg::reserved(kWc, 0x4000'0000, 0x2000'3000, 0x283, 0x2404, false);
  REQUIRE(rg::in_wc_heap(kWc, 0x4000'0000));

  // The hook answers false: what it filled in is not honoured, and the byte
  // counts as where locks are not followed rather than in a final range.
  wd::reset();
  wd::force_observing(true);
  wr::Hooks hooks;
  hooks.wc_states = [](usize at, usize, std::array<u64, 3>& out) {
    if (at == kWc) out = {1, 0, 0};
    return false;
  };
  wr::set_hooks(hooks);
  wd::note_fault(chain_of({0x10}), kWc);
  const std::vector<std::string> false_lines = wd::report_lines();
  const std::string false_text = [&] {
    std::string all;
    for (const std::string& line : false_lines) all += line + "\n";
    return all;
  }();
  CK(has(false_text, "at the fault: where locks are not followed 1;"));
  CK(!has(false_text, "in a final range"));
  CK(!has(false_text, "outside any open lock"));

  // No hook at all: the same untracked answer, per the header's contract.
  wd::reset();
  wd::force_observing(true);
  wr::set_hooks(wr::Hooks{});
  wd::note_fault(chain_of({0x10}), kWc);
  const std::vector<std::string> null_lines = wd::report_lines();
  const std::string null_text = [&] {
    std::string all;
    for (const std::string& line : null_lines) all += line + "\n";
    return all;
  }();
  CK(has(null_text, "at the fault: where locks are not followed 1;"));
  CK(!has(null_text, "outside any open lock"));
  wd::reset();
  rg::detail::reset();
}

TEST(gpu_writers_views_are_named_only_when_observing) {
  wd::reset();
  wd::force_observing(false);
  wd::note_view(chain_of({0xaa}), true, 5, 0x1000, false);
  CK(prefix_count(wd::report_lines(), "  binder ") == 0);

  wd::force_observing(true);
  wd::note_view(chain_of({0xaa}), true, 5, 0x1000, false);
  wd::note_view(chain_of({0xaa}), true, 5, 0x1004, false);
  wd::note_view(chain_of({0xbb}), false, 7, 0x2000, true);
  const std::vector<std::string> lines = wd::report_lines();
  const std::string text = [&] {
    std::string all;
    for (const std::string& line : lines) all += line + "\n";
    return all;
  }();
  CK(has(text, "root view binders: 3 binds in 2 chains; the most frequent follow"));
  CK(has(text, "binder 2x compute slot 5 at 0x1000..=0x1004: 0xaa"));
  CK(has(text, "binder 1x graphics slot 7 at 0x2000..=0x2000: 0xbb"));
  CK(has(text, "root view binders without an engine size: 1 binds in 1 chains; the most frequent follow"));
  CK(has(text, "sizeless binder 1x graphics slot 7 at 0x2000..=0x2000: 0xbb"));

  // Taken: a second report has none.
  const std::vector<std::string> again = wd::report_lines();
  CK(prefix_count(again, "  binder ") == 0);
  CK(prefix_count(again, "  sizeless binder ") == 0);
  bool zero_binders = false;
  for (const std::string& line : again) {
    if (has(line, "root view binders: 0 binds in 0 chains")) zero_binders = true;
  }
  CK(zero_binders);
  wd::reset();
}

TEST(gpu_writers_report_shows_new_chains_then_the_top_25) {
  wd::reset();
  wd::force_observing(true);
  for (u64 i = 0; i < 30; ++i) wd::note_fault(chain_of({0x1000 + i}), 0x2000);
  const std::vector<std::string> first = wd::report_lines();
  CK(prefix_count(first, "  writer ") == 30);
  CK(prefix_count(first, "  written in ") == 1);
  CK(has(first[0], "writers: 30 guard faults in 30 chains"));
  // The same chains again: all are shown already, so only the most frequent
  // 25 follow.
  for (u64 i = 0; i < 30; ++i) wd::note_fault(chain_of({0x1000 + i}), 0x2000);
  const std::vector<std::string> second = wd::report_lines();
  CK(prefix_count(second, "  writer ") == 25);
  CK(has(second[0], "writers: 30 guard faults in 30 chains"));
  wd::reset();
  const std::vector<std::string> cleared = wd::report_lines();
  CK(prefix_count(cleared, "  writer ") == 0);
  CK(has(cleared[0], "writers: 0 guard faults in 0 chains"));
}

TEST(gpu_writers_report_and_more_suffix_and_no_creation_named) {
  HooksGuard guard;
  wd::reset();
  wd::force_observing(true);
  wr::Hooks hooks;
  hooks.creation_at = [](usize at) -> std::optional<wr::Desc> {
    if (at == 0x5000) return std::nullopt;
    return wr::Desc{at, 256, false, wr::Verdict::registered(larp::gpu::bufobj::Heap::WcHeap),
                    wr::Flags{0x1, 0x2, false}, chain_of({0x99})};
  };
  wr::set_hooks(hooks);
  // One chain into five creations (one of them none), most frequent first:
  // only the top three are named, then "; and 2 more" for the other two.
  for (usize i = 0; i < 5; ++i) wd::note_fault(chain_of({0x10}), 0x5000);
  for (usize i = 0; i < 4; ++i) wd::note_fault(chain_of({0x10}), 0x1000);
  for (usize i = 0; i < 3; ++i) wd::note_fault(chain_of({0x10}), 0x1100);
  for (usize i = 0; i < 2; ++i) wd::note_fault(chain_of({0x10}), 0x1200);
  wd::note_fault(chain_of({0x10}), 0x1300);
  const std::vector<std::string> lines = wd::report_lines();
  const std::string text = [&] {
    std::string all;
    for (const std::string& line : lines) all += line + "\n";
    return all;
  }();
  CK(prefix_count(lines, "  writer ") == 1);
  CK(has(text,
         "written in 4 creations and in none: 5x in no creation seen, at 0x5000..=0x5000; 4x 256 B at 0x1000, "
         "bind 0x1, mem_flags 0x2 (CPU's kind 2, GPU's kind 0), registered (write-combined heap), created by "
         "0x99; 3x 256 B at 0x1100, bind 0x1, mem_flags 0x2 (CPU's kind 2, GPU's kind 0), registered "
         "(write-combined heap), created by 0x99; and 2 more"));
  CK(has(text,
         "written in 0x0: 5x at 0x5000..=0x5000, by 1 chains (0 faults by the layer's writes); at the fault: "
         "where locks are not followed 5; 0 in 64 KiB blocks other creations meet too; in no creation seen"));
  wd::reset();
}

TEST(gpu_writers_module_of_an_address_outside_a_module_is_zero) {
  // Address 1 lies in no image: the lookup answers none.
  CK(wr::module_of(1) == 0);
}
