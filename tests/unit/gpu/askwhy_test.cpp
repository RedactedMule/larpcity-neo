// askwhy.rs: the LARP_ASK_WHY switch, the unit's notes, its counters and
// the report's lines.
#include <windows.h>

#include <array>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/askwhy.h"

using namespace larp;
using namespace larp::gpu;
namespace aw = larp::gpu::askwhy;

namespace {

struct Captured {
  std::vector<std::string> debug;
};

Captured g_cap;
std::vector<std::pair<usize, usize>> g_wc;
std::vector<aw::WcBuf> g_buffers;
std::vector<std::array<usize, 3>> g_states;
std::optional<aw::SeenDesc> g_holding;
aw::SeenMeeting g_meeting;
bool g_any_buffer = true;
usize g_base = 0x1000;
std::string g_describe = "reservation 0x1000+0x1000 (a buffer)";
std::optional<bool> g_in_title;

std::vector<std::pair<usize, usize>> wc_heap_parts(usize, usize) { return g_wc; }
usize base_of(usize) { return g_base; }
std::string describe(usize) { return g_describe; }
std::vector<aw::WcBuf> wcheap_buffers() { return g_buffers; }
std::vector<std::array<usize, 3>> wcheap_states(std::span<const std::pair<usize, usize>>) { return g_states; }
bool wcheap_any_buffer() { return g_any_buffer; }
std::optional<aw::SeenDesc> seen_holding(usize) { return g_holding; }
aw::SeenMeeting seen_meeting(usize, usize, usize) { return g_meeting; }
std::optional<bool> in_title(u64) { return g_in_title; }
void debug(std::string_view line) { g_cap.debug.emplace_back(line); }

void setup(bool turn_on = true) {
  g_cap = {};
  g_wc.clear();
  g_buffers.clear();
  g_states.clear();
  g_holding.reset();
  g_meeting = {};
  g_any_buffer = true;
  g_base = 0x1000;
  g_describe = "reservation 0x1000+0x1000 (a buffer)";
  g_in_title.reset();
  aw::detail::reset();
  aw::set_hooks({wc_heap_parts, base_of, describe, wcheap_buffers, wcheap_states, wcheap_any_buffer, seen_holding,
                 seen_meeting, in_title, debug});
  if (turn_on) {
    CHECK(aw::detail::on_from("1"));
    g_cap.debug.clear();  // the switch's own line
  }
}

void make_shadow(shadow::Shadow& shadow, u64 id, u64 start, u64 len, bool owned = false, bool window = false) {
  shadow.id = id;
  shadow.start = start;
  shadow.len = len;
  shadow.owned_memory = owned;
  shadow.window = window;
}
aw::Member member(usize address, usize len, aw::Who who, std::optional<u64> declared) {
  return aw::Member{address, len, aw::Ask::make(who, declared)};
}

// The environment's value, and its restore when the test ends.
class Variable {
 public:
  explicit Variable(const wchar_t* name) : name_(name), old_(get(name)) {}
  Variable(const Variable&) = delete;
  Variable& operator=(const Variable&) = delete;
  ~Variable() { set(name_, old_); }

  void set(std::optional<std::wstring_view> value) const { set(name_, value); }

 private:
  static std::optional<std::wstring> get(const wchar_t* name) {
    const DWORD n = GetEnvironmentVariableW(name, nullptr, 0);
    if (n == 0) return std::nullopt;
    std::wstring value(n, L'\0');
    const DWORD got = GetEnvironmentVariableW(name, value.data(), n);
    if (got == 0 || got >= n) return std::nullopt;
    value.resize(got);
    return value;
  }
  static void set(const wchar_t* name, std::optional<std::wstring_view> value) {
    if (value) {
      const std::wstring text(*value);
      SetEnvironmentVariableW(name, text.c_str());
    } else {
      SetEnvironmentVariableW(name, nullptr);
    }
  }

  const wchar_t* name_;
  std::optional<std::wstring> old_;
};

}  // namespace

TEST(gpu_askwhy_the_ask_names_its_asker_and_declared_bytes) {
  const aw::Ask sized = aw::Ask::sized(aw::Who::Vertex, 0x400);
  CHECK(sized.asked_by() == aw::Who::Vertex);
  CHECK(sized.who_words() == "vertex buffer");
  CHECK((sized.declared_bytes() == std::optional<u64>(0x400)));

  const aw::Ask sizeless = aw::Ask::sizeless(aw::Who::TableUav);
  CHECK(sizeless.asked_by() == aw::Who::TableUav);
  CHECK(sizeless.who_words() == "table UAV");
  CHECK(!sizeless.declared_bytes());

  // A size of u64::MAX is no size, as the Rust's Option.
  CHECK(!aw::Ask::make(aw::Who::Fill, std::nullopt).declared_bytes());
  CHECK(aw::Ask::make(aw::Who::Fill, u64{7}).declared_bytes() == std::optional<u64>(7));
  CHECK(aw::kWhoWords[static_cast<usize>(aw::Who::RtWhole)] == "ray-tracing whole copy");
}

TEST(gpu_askwhy_creation_words_use_the_ring_fallbacks) {
  setup(false);
  aw::SeenDesc d;
  d.start = 0x1000;
  d.len = 0x100;
  d.has_flags = true;
  d.bind = 0x8;
  // An empty chain prints the Rust's fallback, not "created by ".
  CHECK(aw::SeenDesc::kind_words(d.kind()).ends_with("created by (no frame outside the layer)"));
  // A first frame outside the title gains the prefix; inside it does not.
  d.chain = {0x1111, 0, 0, 0, 0, 0};
  g_in_title = false;
  CHECK(aw::SeenDesc::kind_words(d.kind()).ends_with("created by (nearest frame not the title's) 0x1111"));
  g_in_title = true;
  CHECK(aw::SeenDesc::kind_words(d.kind()).ends_with("created by 0x1111"));
}

TEST(gpu_askwhy_the_intervals_join_and_subtract_as_the_rust) {
  // Empty ranges are dropped, then the rest sorted and joined.
  CHECK((aw::detail::range_union({}) == std::vector<std::pair<usize, usize>>{}));
  CHECK((aw::detail::range_union({{5, 3}, {0, 2}, {2, 5}, {6, 7}}) ==
         std::vector<std::pair<usize, usize>>{{0, 5}, {6, 7}}));

  const std::vector<std::pair<usize, usize>> a{{0, 10}};
  const std::vector<std::pair<usize, usize>> b{{2, 4}, {6, 8}};
  CHECK((aw::detail::range_minus(a, b) == std::vector<std::pair<usize, usize>>{{0, 2}, {4, 6}, {8, 10}}));
  // A b that starts before an a and ends inside it.
  CHECK((aw::detail::range_minus({{5, 10}}, {{0, 7}}) == std::vector<std::pair<usize, usize>>{{7, 10}}));

  const std::vector<std::pair<usize, usize>> v{{0, 5}, {10, 20}};
  CHECK(aw::detail::range_over(v, 3, 12) == 4);
  CHECK(aw::detail::range_over(v, 5, 10) == 0);
  CHECK(aw::detail::range_over(v, 0, 20) == 15);
}

TEST(gpu_askwhy_the_switch_is_read_once_and_comes_from_larp_ask_why) {
  setup(false);
  const Variable variable(L"LARP_ASK_WHY");
  variable.set(L"1");
  CHECK(aw::on());
  // Another value is not read: the OnceLock's first answer stands.
  variable.set(L"0");
  CHECK(aw::on());

  aw::detail::reset();
  variable.set(L"0");
  CHECK(!aw::on());
  variable.set(L"1");
  CHECK(!aw::on());

  // Anything but exactly "1" is off.
  aw::detail::reset();
  variable.set(L" true ");
  CHECK(!aw::on());

  // `on_from` stands in for the environment, and is read once too.
  aw::detail::reset();
  g_cap = {};
  CHECK(aw::detail::on_from("1"));
  CHECK(aw::detail::on_from("0"));
  CHECK(g_cap.debug.size() == 1);
  CHECK(g_cap.debug[0] ==
        "why refreshes ask (LARP_ASK_WHY=1): every refresh of a host copy is classified by who asked for it, its "
        "declared bytes and the title's events over the bytes it asks about (diagnostics)");
  aw::detail::reset();
  variable.set(std::nullopt);
}

TEST(gpu_askwhy_reports_the_unit_and_its_creation) {
  setup();
  shadow::Shadow shadow;
  make_shadow(shadow, 1, 0x1000, 0x1000);
  aw::begin();
  aw::asked(0x1000, 0x1100, 5);
  aw::said(0x100);
  const std::vector<aw::Member> members{member(0x1000, 0x1000, aw::Who::Vertex, u64{0x1000})};
  aw::end(shadow, 0x1000, 0x1100, members, aw::Unit::Update);
  aw::report(10.0);

  REQUIRE(g_cap.debug.size() == 6);
  CHECK(g_cap.debug[0] ==
        "  why refreshes ask (LARP_ASK_WHY), per frame: 0 refreshes (calls of Shadow::update and take_exact, each "
        "the merged steps of one copy) of 0 distinct host copies (1.0 a copy), 0 asked what was written in 0 askings, "
        "0.0 ms, about 0.0 MB; 0 repeat a (copy, range) refreshed earlier in the frame, 0 of those asked, 0 of those "
        "found nothing written (asked for nothing); since the start 1 refreshes, 1 that asked, 1 askings in 0 ms "
        "about 0 MB, 0 repeats asked for nothing");
  CHECK(g_cap.debug[1] ==
        "  ask-why reservation 0x1000+0x1000 (a buffer) | vertex buffer: 0.1 refreshes, 0.1 asking (0.1 askings, "
        "0.00 ms); 0.00 MB refreshed, 0.00 MB declared, 0.0 with a size unknown; asked about 0.00 MB inside the "
        "declared, 0.00 MB beyond it in its refreshes, 0.00 MB between merged refreshes, 0.00 MB with the size "
        "unknown; 0.0 repeats in the frame (0.0 asked, 0.0 for nothing); 0.0 merged from several refreshes (0.0 with "
        "other askers)");
  CHECK(g_cap.debug[2] ==
        "  ask-why reservation 0x1000+0x1000 (a buffer): 0.1 refreshes of 0.1 distinct copies a frame; asked "
        "nothing: none; the one reason of those that asked: mixed 0.1 (mixed holding: other 0.1)");
  CHECK(g_cap.debug[3] ==
        "  ask-why reservation 0x1000+0x1000 (a buffer): MB asked about by the title's events: write-combined heap: "
        "no CPU write since creation, GPU-write bind 0.00, without it 0.00; initial data only, never locked 0.00 "
        "(and ended by a write of ours 0.00); write-locked: inside an open lock 0.00, final 0.00, ended by a write "
        "of ours 0.00, other 0.00; in no buffer the creation hook saw 0.00; coherent heap: in a buffer object of "
        "the class 0.00, in one that left it 0.00, in a creation left out for a GPU-write bind 0.00, for the "
        "readback mark 0.00, in a readback object 0.00, in another creation 0.00, in no creation seen 0.00; "
        "elsewhere 0.00");
  CHECK(g_cap.debug[4] ==
        "  ask-why copies: 1 host copies asked; the 0 that asked about 0.1 MB a frame or more follow, then every "
        "copy that asked by the creation at its start");
  CHECK(g_cap.debug[5] ==
        "  ask-why by creation, in reservation 0x1000+0x1000 (a buffer): 1 copies of 4096 B asked, per frame 0.1 "
        "refreshes, 0.1 askings, 0.00 MB asked about, 0.000 MB said written; asked for most by vertex buffer "
        "(100%); MB asked about by class: elsewhere 0.000; no creation seen at their start (0 copies span more "
        "than it)");
}

TEST(gpu_askwhy_the_write_combined_buffers_class_the_events) {
  setup();
  g_wc = {{0x1000, 0x1080}};
  g_buffers = {{0x1000, 0x40, 0x80, false, 0, false, 0}, {0x1040, 0x40, 0, true, 0, false, 0}};
  g_states = {{0, 0, 0}, {0, 0, 0x20}};
  shadow::Shadow shadow;
  make_shadow(shadow, 1, 0x1000, 0x1000);
  aw::begin();
  aw::asked(0x1000, 0x1100, 0);
  const std::vector<aw::Member> members{member(0x1000, 0x1000, aw::Who::TableSrv, u64{0x1000})};
  aw::end(shadow, 0x1000, 0x1100, members, aw::Unit::Update);
  aw::report(10.0);

  REQUIRE(g_cap.debug.size() == 6);
  // The GPU-write bind is "no CPU write since creation"; the initial data
  // is "initial data only", 0x20 of it ended by a write of ours.
  CHECK(g_cap.debug[2].find("mixed holding: no CPU write 0.1, ended by ours 0.1, other 0.1") != std::string::npos);
  CHECK(g_cap.debug[3].find("GPU-write bind 0.00, without it 0.00") != std::string::npos);
  CHECK(g_cap.debug[3].find("initial data only, never locked 0.00 (and ended by a write of ours 0.00)") !=
        std::string::npos);
}

TEST(gpu_askwhy_names_the_reason_it_asked_nothing) {
  setup();
  // The memory is the GPU's: owned by the GPU.
  shadow::Shadow owned;
  make_shadow(owned, 1, 0x2000, 0x100, true);
  aw::end(owned, 0x2000, 0x2100, {member(0x2000, 0x100, aw::Who::Fill, u64{0x100})}, aw::Unit::Update);
  aw::report(1.0);
  REQUIRE(g_cap.debug.size() == 4);
  CHECK(g_cap.debug[2].find("asked nothing: owned by the GPU 1.0; the one reason of those that asked: none") !=
        std::string::npos);

  // The by-size path never asks.
  setup();
  shadow::Shadow exact;
  make_shadow(exact, 1, 0x2000, 0x100);
  aw::end(exact, 0x2000, 0x2100, {member(0x2000, 0x100, aw::Who::RootSrvSized, u64{0x100})}, aw::Unit::Exact);
  aw::report(1.0);
  REQUIRE(g_cap.debug.size() == 4);
  CHECK(g_cap.debug[2].find("asked nothing: by size (copied whole) 1.0") != std::string::npos);
}

TEST(gpu_askwhy_counts_repeats_and_merged_refreshes) {
  setup();
  shadow::Shadow shadow;
  make_shadow(shadow, 3, 0x1000, 0x1000);
  const std::vector<aw::Member> merged{member(0x1000, 0x100, aw::Who::Vertex, u64{0x100}),
                                       member(0x1100, 0x100, aw::Who::TableSrv, u64{0x100})};
  aw::begin();
  aw::asked(0x1000, 0x1200, 10);
  aw::asked(0x1000, 0x1100, 5);
  aw::end(shadow, 0x1000, 0x1200, merged, aw::Unit::Update);

  // The same (copy, range) again in the frame, with nothing said written.
  aw::begin();
  aw::asked(0x1000, 0x1200, 0);
  aw::end(shadow, 0x1000, 0x1200, {member(0x1000, 0x200, aw::Who::Vertex, u64{0x200})}, aw::Unit::Update);
  aw::report(1.0);

  REQUIRE(g_cap.debug.size() == 6);
  CHECK(g_cap.debug[0].find("1 repeats asked for nothing") != std::string::npos);
  const std::string& row = g_cap.debug[1];
  CHECK(row.find("2.0 refreshes, 2.0 asking (3.0 askings") != std::string::npos);
  CHECK(row.find("1.0 repeats in the frame (1.0 asked, 1.0 for nothing); 1.0 merged from several refreshes (1.0 "
                 "with other askers)") != std::string::npos);
}

TEST(gpu_askwhy_names_the_other_reasons_it_asked_nothing) {
  const auto said_nothing = [](void (*notes)(), std::string_view word) {
    setup();
    shadow::Shadow copy;
    make_shadow(copy, 1, 0x2000, 0x100);
    aw::begin();
    notes();
    aw::end(copy, 0x2000, 0x2100, {member(0x2000, 0x100, aw::Who::Fill, u64{0x100})}, aw::Unit::Update);
    aw::report(1.0);
    REQUIRE(g_cap.debug.size() == 4);
    CHECK(g_cap.debug[2].find(std::format("asked nothing: {} 1.0", word)) != std::string::npos);
  };
  said_nothing([] { aw::whole(1); }, "not watched (copied whole)");
  said_nothing([] { aw::finals(1); }, "wholly final");
  said_nothing([] { aw::busy(1); }, "wholly under shader writes");
  said_nothing([] { aw::finals(1); aw::busy(1); }, "final and under shader writes");

  // Nothing of the copy: the unit's range is empty.
  setup();
  shadow::Shadow copy;
  make_shadow(copy, 1, 0x2000, 0x100);
  aw::end(copy, 0x2000, 0x2000, {member(0x2000, 0x100, aw::Who::Fill, u64{0x100})}, aw::Unit::Update);
  aw::report(1.0);
  REQUIRE(g_cap.debug.size() == 4);
  CHECK(g_cap.debug[2].find("asked nothing: nothing of the copy 1.0") != std::string::npos);
}

TEST(gpu_askwhy_says_the_creation_at_a_copys_start) {
  setup();
  g_holding = aw::SeenDesc{};
  g_holding->start = 0x1000;
  g_holding->len = 0x1000;
  g_holding->has_flags = true;
  g_holding->bind = 0x8;
  g_holding->mem_flags = 0x11;
  g_holding->verdict = aw::Verdict{aw::Verdict::Kind::Registered, bufobj::Heap::WcHeap, bufobj::Out::GpuWrite};
  g_holding->chain = {0x1111, 0, 0, 0, 0, 0};
  g_meeting.descs = {*g_holding};
  g_meeting.count = 2;
  // The creation is also in the write-combined registry.
  g_buffers = {{0x1000, 0x100, 0x8, false, 3, true, 4}};

  // 0.1 MB a frame: the copy is listed.
  shadow::Shadow shadow;
  make_shadow(shadow, 7, 0x1000, 0x1000);
  aw::begin();
  aw::asked(0x1000, 0x20000, 0);
  aw::said(0x1000);
  aw::end(shadow, 0x1000, 0x20000, {member(0x1000, 0x20000, aw::Who::CopyDest, u64{0x20000})}, aw::Unit::Update);
  aw::report(1.0);

  REQUIRE(g_cap.debug.size() == 7);
  CHECK(g_cap.debug[4] ==
        "  ask-why copies: 1 host copies asked; the 1 that asked about 0.1 MB a frame or more follow, then every "
        "copy that asked by the creation at its start");
  const std::string& copy = g_cap.debug[5];
  CHECK(copy.find("ask-why copy 7 0x1000+0x1000 (a buffer, in reservation 0x1000+0x1000 (a buffer))") !=
        std::string::npos);
  CHECK(copy.find("; the creation at its start: 4096 B at 0x1000, bind 0x8, mem_flags 0x11 (CPU's kind 1, GPU's "
                  "kind 2, the readback mark), registered (write-combined heap), created by 0x1111") !=
        std::string::npos);
  CHECK(copy.find("; in the heap's registry: initial data no, 3 write locks, the GPU's (4 sent up at unlocks)") !=
        std::string::npos);
  CHECK(copy.find("; 2 creations meet the copy") != std::string::npos);
  CHECK(copy.find("asked for most by title copy destination (100%)") != std::string::npos);
}

TEST(gpu_askwhy_warns_when_no_write_combined_buffer_was_seen) {
  setup();
  g_any_buffer = false;
  shadow::Shadow shadow;
  make_shadow(shadow, 1, 0x1000, 0x100);
  aw::begin();
  aw::asked(0x1000, 0x1010, 0);
  aw::end(shadow, 0x1000, 0x1010, {member(0x1000, 0x10, aw::Who::Fill, u64{0x10})}, aw::Unit::Update);
  aw::report(1.0);
  REQUIRE(g_cap.debug.size() >= 2);
  CHECK(g_cap.debug[1] ==
        "  why refreshes ask: no creation of a write-combined heap buffer was seen (the hooks may not be placed for "
        "this build): its bytes count as in no buffer");
}
