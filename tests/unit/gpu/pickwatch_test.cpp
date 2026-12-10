// pickwatch: the LARP_WATCH_PICKS switch, the reads of title memory behind
// it, and the picks said when they change.
#include <windows.h>

#include <array>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
#include "larp/gpu/pickwatch.h"

using namespace larp;
namespace pw = larp::gpu::pickwatch;

namespace {

// 64 KiB of stand-in title memory, at 0x1000 on.
std::vector<u8> g_memory;
u64 g_reads = 0;
constexpr u64 kBase = 0x1000;

bool read_title(u64 from, std::span<u8> into) {
  ++g_reads;
  if (from < kBase) return false;
  const u64 off = from - kBase;
  if (off > g_memory.size() || into.size() > g_memory.size() - off) return false;
  std::memcpy(into.data(), g_memory.data() + off, into.size());
  return true;
}

template <class T>
void put(u64 at, const T& v) {
  std::memcpy(g_memory.data() + (at - kBase), &v, sizeof(T));
}

void fresh() {
  pw::detail::reset();
  pw::set_hooks({});
  g_memory.assign(0x10000, 0);
  g_reads = 0;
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

constexpr std::string_view kGlass = "b37565055f2f7d3b:u14:s0+672:0,4,20:s1+0@16";

}  // namespace

TEST(gpu_pickwatch_reads_the_watch_spec) {
  // `s<slot>+<dword>`: a slot up to 255, a dword up to 32 bits.
  CHECK((pw::named("s0+672") == std::optional<pw::Named>(pw::Named{0, 672})));
  CHECK((pw::named("s255+0") == std::optional<pw::Named>(pw::Named{255, 0})));
  CHECK((pw::named("s1+4294967295") == std::optional<pw::Named>(pw::Named{1, 0xFFFF'FFFF})));
  CHECK(!pw::named("s1+4294967296"));
  CHECK(!pw::named("s256+0"));
  CHECK(!pw::named("1+2"));
  CHECK(!pw::named("s+2"));
  CHECK(!pw::named("s1+"));
  CHECK(!pw::named("s1"));
  CHECK(!pw::named("s1+2+3"));

  // The glass's line, with its constants view and byte.
  const std::optional<pw::Watch> glass = pw::parse(kGlass);
  REQUIRE(glass.has_value());
  CHECK(glass->hash == "b37565055f2f7d3b");
  CHECK(glass->user == 14);
  CHECK((glass->heap_view == pw::Named{0, 672}));
  CHECK((glass->offsets == std::vector<u32>{0, 4, 20}));
  REQUIRE(glass->constants.has_value());
  CHECK((glass->constants->first == pw::Named{1, 0}));
  CHECK(glass->constants->second == 16);

  // Without a constants view.
  const std::optional<pw::Watch> plain = pw::parse("ABC:u0:s0+0:12");
  REQUIRE(plain.has_value());
  CHECK(plain->hash == "abc");  // the Rust's to_ascii_lowercase
  CHECK(!plain->constants.has_value());
  CHECK((plain->offsets == std::vector<u32>{12}));

  // Rust's `parse` of a number takes a leading '+'.
  const std::optional<pw::Watch> plus = pw::parse("h:u+1:s0+0:+0");
  REQUIRE(plus.has_value());
  CHECK(plus->user == 1 && (plus->offsets == std::vector<u32>{0}));

  // What is not a switch.
  CHECK(!pw::parse(""));
  CHECK(!pw::parse(":u0:s0+0:0"));          // no hash
  CHECK(!pw::parse("h:0:s0+0:0"));          // no u
  CHECK(!pw::parse("h:u:s0+0:0"));          // no user
  CHECK(!pw::parse("h:u0:0+0:0"));          // no s
  CHECK(!pw::parse("h:u0:s0+0"));           // no offsets
  CHECK(!pw::parse("h:u0:s0+0:"));          // an empty offset
  CHECK(!pw::parse("h:u0:s0+0:0,"));        // a trailing comma
  CHECK(!pw::parse("h:u0:s0+0:0:s1+0"));    // a constants view and no byte
  CHECK(!pw::parse("h:u0:s0+0:0:s1+0@"));   // an empty byte
  CHECK(!pw::parse("h:u0:s0+0:0:s1@0"));    // the view is not `s<slot>+<dword>`
  CHECK(!pw::parse("h:u0:s0+0:0:s1+0@0:x"));  // a part past the constants

  // `parse` does not trim: `wanted` trims before it.
  const std::optional<pw::Watch> spaced = pw::parse(" h:u0:s0+0:0");
  REQUIRE(spaced.has_value());
  CHECK(spaced->hash == " h");
}

TEST(gpu_pickwatch_reads_title_memory_through_the_hook) {
  fresh();
  // Nothing to read with: no answer, and no read.
  CHECK(!pw::peek<u32>(kBase + 0x100));
  CHECK(g_reads == 0);

  pw::Hooks hooks;
  hooks.read_title = read_title;
  pw::set_hooks(hooks);

  // Address 0 is never read (the Rust's `peek`).
  CHECK(!pw::peek<u32>(0));
  CHECK(g_reads == 0);

  const u32 word = 0xDEAD'BEEF;
  put(kBase + 0x100, word);
  const std::optional<u32> read = pw::peek<u32>(kBase + 0x100);
  REQUIRE(read.has_value());
  CHECK(*read == word);
  CHECK(g_reads == 1);

  // The four floats of the constants.
  const std::array<f32, 4> four{0.5f, 1.25f, -2.0f, 3.0f};
  put(kBase + 0x200, four);
  CHECK((pw::peek<std::array<f32, 4>>(kBase + 0x200) == std::optional<std::array<f32, 4>>(four)));

  // A page that is not there reads nothing.
  CHECK(!pw::peek<u32>(kBase - 1));
  CHECK(!pw::peek<u32>(kBase + 0x20000));

  pw::set_hooks({});
}

TEST(gpu_pickwatch_the_switch_is_read_once) {
  fresh();
  const pw::Watch* glass = pw::detail::wanted_from(kGlass);
  REQUIRE(glass != nullptr);
  CHECK(glass->hash == "b37565055f2f7d3b" && glass->user == 14);
  // Another text is not read: the first answer stands, as the OnceLock's.
  CHECK(pw::detail::wanted_from("other:u0:s0+0:0") == glass);

  pw::detail::reset();
  CHECK(pw::detail::wanted_from("not a switch") == nullptr);
  CHECK(pw::detail::wanted_from(kGlass) == nullptr);

  // The switch is trimmed before it is parsed.
  pw::detail::reset();
  const pw::Watch* spaced = pw::detail::wanted_from("  h:u0:s0+0:0  ");
  REQUIRE(spaced != nullptr);
  CHECK(spaced->hash == "h");
  pw::detail::reset();
}

TEST(gpu_pickwatch_the_switch_comes_from_larp_watch_picks) {
  fresh();
  const Variable variable(L"LARP_WATCH_PICKS");
  variable.set(L" b37565055f2f7d3b:u14:s0+672:0,4,20:s1+0@16 ");
  const pw::Watch* watch = pw::wanted();
  REQUIRE(watch != nullptr);
  CHECK(watch->hash == "b37565055f2f7d3b" && watch->user == 14);
  CHECK((watch->offsets == std::vector<u32>{0, 4, 20}));

  // Set, but not a switch: none, and said as such.
  variable.set(L"nonsense");
  pw::detail::reset();
  CHECK(pw::wanted() == nullptr);

  pw::detail::reset();
}

TEST(gpu_pickwatch_says_a_pick_when_it_changes) {
  fresh();
  const pw::Key first{0x11, 0x22, 0x33, 1};
  // The first sight of a pick is new; the second sight of the same is not.
  CHECK(pw::pick_changed(0x1000, 0, 7, first));
  CHECK(!pw::pick_changed(0x1000, 0, 7, first));

  // Its slot, the view it was made from, the resource it holds, the view the
  // title has there and its texture's state are each a change.
  CHECK(pw::pick_changed(0x1000, 0, 8, first));
  CHECK(!pw::pick_changed(0x1000, 0, 8, first));
  pw::Key key = first;
  key.made = 0x44;
  CHECK(pw::pick_changed(0x1000, 0, 8, key));
  key = first;
  key.kept = 0x55;
  CHECK(pw::pick_changed(0x1000, 0, 8, key));
  key = first;
  key.title = 0x66;
  CHECK(pw::pick_changed(0x1000, 0, 8, key));
  key = first;
  key.ready = 2;
  CHECK(pw::pick_changed(0x1000, 0, 8, key));
  key = first;
  CHECK(pw::pick_changed(0x1000, 0, 8, key));

  // Another offset of the table, or another table, is a pick of its own.
  CHECK(pw::pick_changed(0x1000, 4, 8, first));
  CHECK(pw::pick_changed(0x2000, 0, 8, first));
  CHECK(!pw::pick_changed(0x1000, 4, 8, first));
  CHECK(!pw::pick_changed(0x2000, 0, 8, first));

  // The Rust tells a pick with the slot and all four numbers.
  CHECK(pw::pick_changed(0x2000, 0, 9, pw::Key{0, 0, 0, 0}));
  CHECK(!pw::pick_changed(0x2000, 0, 9, pw::Key{0, 0, 0, 0}));
}

TEST(gpu_pickwatch_says_the_floats_when_they_change) {
  fresh();
  const std::array<f32, 4> low{0.5f, 2.0f, 2.0f, 2.0f};
  // Below 1 and not the last said: said; the same values again: not.
  pw::detail::FloatsChange change = pw::detail::floats_change(0x1000, low);
  CHECK(change.changed && change.below);
  change = pw::detail::floats_change(0x1000, low);
  CHECK(!change.changed && change.below);

  // Other values below 1 are said.
  change = pw::detail::floats_change(0x1000, std::array<f32, 4>{0.25f, 2.0f, 2.0f, 2.0f});
  CHECK(change.changed && change.below);
  // The same bits again: not.
  change = pw::detail::floats_change(0x1000, std::array<f32, 4>{0.25f, 2.0f, 2.0f, 2.0f});
  CHECK(!change.changed && change.below);

  // All 1 or more again: said once.
  change = pw::detail::floats_change(0x1000, std::array<f32, 4>{1.0f, 2.0f, 3.0f, 4.0f});
  CHECK(change.changed && !change.below);
  change = pw::detail::floats_change(0x1000, std::array<f32, 4>{1.0f, 2.0f, 3.0f, 4.0f});
  CHECK(!change.changed && !change.below);

  // Another table is its own.
  change = pw::detail::floats_change(0x2000, std::array<f32, 4>{1.0f, 2.0f, 3.0f, 4.0f});
  CHECK(!change.changed && !change.below);
  change = pw::detail::floats_change(0x2000, low);
  CHECK(change.changed && change.below);

  // A NaN is not >= 1 (the Rust's `!(*v >= 1.0)`).
  change = pw::detail::floats_change(0x3000, std::array<f32, 4>{std::numeric_limits<f32>::quiet_NaN(), 1.0f, 1.0f,
                                                                 1.0f});
  CHECK(change.changed && change.below);
}

TEST(gpu_pickwatch_the_lines_it_says) {
  CHECK(pw::detail::pick_text(3, 9, "prog", 0x1234, 4, 7, "NULL (holds no resource: reads zeros)") ==
        "picks watch: NULL (holds no resource: reads zeros) frame=3 presented=9 program=\"prog\" table=0x1234 "
        "offset=4 slot=7");
  CHECK(pw::detail::floats_text(1, 2, "p", 0x20, std::array<f32, 4>{0.5f, 1.0f, 2.0f, 1.0f}, true) ==
        "picks watch: the draw's four floats are [0.5, 1.0, 2.0, 1.0] (one below 1) frame=1 presented=2 "
        "program=\"p\" table=0x20");
  CHECK(pw::detail::floats_text(0, 0, "p", 0x20, std::array<f32, 4>{1.0f, 2.0f, 3.0f, 4.0f}, false) ==
        "picks watch: the draw's four floats are [1.0, 2.0, 3.0, 4.0] (all 1 or more again) frame=0 presented=0 "
        "program=\"p\" table=0x20");

  // Exponents are spelled as Rust's `{:?}` spells them: lowercase `e`, no
  // `+`, no leading zeros. These values are scientific in both Rust Debug
  // and `std::format`, with the same mantissa, so the whole spelling is
  // Rust's; the fixed values likewise agree (123456.0, 1234567.0).
  CHECK(pw::detail::floats_text(1, 2, "p", 0x20, std::array<f32, 4>{1e20f, 1e-7f, 1.5e-7f, -2.5e-5f}, true) ==
        "picks watch: the draw's four floats are [1e20, 1e-7, 1.5e-7, -2.5e-5] (one below 1) frame=1 presented=2 "
        "program=\"p\" table=0x20");
  CHECK(pw::detail::floats_text(0, 0, "p", 0x20, std::array<f32, 4>{1e16f, 1e-5f, 123456.0f, 1234567.0f}, true) ==
        "picks watch: the draw's four floats are [1e16, 1e-5, 123456.0, 1234567.0] (one below 1) frame=0 "
        "presented=0 program=\"p\" table=0x20");
  // Not an exponent, and untouched: NaN, the infinities, -0.0.
  CHECK(pw::detail::floats_text(0, 0, "p", 0x20,
                                  std::array<f32, 4>{std::numeric_limits<f32>::quiet_NaN(),
                                                     std::numeric_limits<f32>::infinity(),
                                                     -std::numeric_limits<f32>::infinity(), -0.0f},
                                  true) ==
        "picks watch: the draw's four floats are [NaN, inf, -inf, -0.0] (one below 1) frame=0 presented=0 "
        "program=\"p\" table=0x20");

  // The fixed-or-scientific cutoff is still `std::format`'s, not Rust
  // Debug's (see pickwatch.h): Rust Debug writes 10000000.0 and 0.0001
  // for these two, where the exponent spelling alone is normalized here.
  CHECK(pw::detail::floats_text(0, 0, "p", 0x20, std::array<f32, 4>{1e7f, 0.0001f, 1.0f, 1.0f}, true) ==
        "picks watch: the draw's four floats are [1e7, 1e-4, 1.0, 1.0] (one below 1) frame=0 presented=0 "
        "program=\"p\" table=0x20");
}

TEST(gpu_pickwatch_says_no_more_than_twenty_thousand_lines) {
  fresh();
  for (u64 i = 0; i < pw::detail::kMost; ++i) CHECK(pw::detail::may_say());
  // The two past the last are not said; the one at the limit said they end.
  CHECK(!pw::detail::may_say());
  CHECK(!pw::detail::may_say());
  pw::detail::reset();
  CHECK(pw::detail::may_say());
}
