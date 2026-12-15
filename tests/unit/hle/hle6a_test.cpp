// The input modules' pure helpers (gameinput, its sdl and script) and the
// module's export. No pad and no SDL3.dll is needed: nothing here starts the
// hub. gameinput_win.cpp calls stats and the mouse (gameinput/mouse.h), whose
// tests are hle6b_test.cpp and input_release_test.cpp.
#include <chrono>
#include <cmath>
#include <optional>
#include <string_view>
#include <vector>

#include "check.h"
#include "larp/hle/modules/gameinput.h"
#include "larp/hle/modules/gameinput/script.h"
#include "larp/hle/modules/gameinput/stats.h"
#include "larp/hle/modules/gameinput/sdl.h"
#include "larp/hle/pending.h"
#include "larp/hle/registry.h"

namespace gi = larp::hle::gameinput;
namespace menu = larp::hle::pending::settings;
using larp::u32;
using larp::u8;
using larp::usize;

namespace {

bool near_to(float a, float b) { return std::fabs(a - b) < 1e-5f; }

gi::KeyState key(u8 vk) {
  gi::KeyState k;
  k.virtual_key = vk;
  return k;
}

}  // namespace

TEST(hle6a_layouts_the_title_sees) {
  static_assert(sizeof(gi::PadState) == 28);
  static_assert(sizeof(gi::KeyState) == 12);
  static_assert(sizeof(gi::host::XInputGamepad) == 12);
  static_assert(gi::MENU == 0x1 && gi::VIEW == 0x2 && gi::A == 0x4 && gi::B == 0x8);
  static_assert(gi::X == 0x10 && gi::Y == 0x20 && gi::UP == 0x40 && gi::DOWN == 0x80);
  static_assert(gi::LEFT == 0x100 && gi::RIGHT == 0x200);
  static_assert(gi::LEFT_SHOULDER == 0x400 && gi::RIGHT_SHOULDER == 0x800);
  static_assert(gi::LEFT_STICK == 0x1000 && gi::RIGHT_STICK == 0x2000);
  static_assert(static_cast<u32>(gi::DEVICE_DISCONNECTED) == 0x838A0001u);
  static_assert(static_cast<u32>(gi::DEVICE_NOT_FOUND) == 0x838A0002u);
  static_assert(static_cast<u32>(gi::READING_NOT_FOUND) == 0x838A0003u);
  static_assert(static_cast<u32>(gi::REFERENCE_TOO_OLD) == 0x838A0004u);
}

TEST(hle6a_pressed_dead_zone) {
  gi::PadState p;
  CHECK(!p.pressed());
  p.left_x = 0.25f;
  CHECK(!p.pressed());
  p.left_x = -0.26f;
  CHECK(p.pressed());
  p = gi::PadState{};
  p.right_trigger = 0.3f;
  CHECK(p.pressed());
  p = gi::PadState{};
  p.buttons = gi::Y;
  CHECK(p.pressed());
}

TEST(hle6a_fallback_keys) {
  const std::vector<gi::KeyState> keys = {key(0x0D), key('W'), key('A'), key('Z'), key('L'), key('K'), key('Q')};
  const gi::PadState p = gi::fallback_table(keys);
  CHECK(p.buttons == (gi::A | gi::LEFT_SHOULDER));
  CHECK(p.left_trigger == 1.0f && p.right_trigger == 0.0f);
  CHECK(p.left_x == -1.0f && p.left_y == 1.0f);
  CHECK(p.right_x == 1.0f && p.right_y == -1.0f);
  CHECK(gi::fallback_table({}) == gi::PadState{});
}

TEST(hle6a_with_keys) {
  gi::PadState pad;
  pad.buttons = gi::X;
  pad.left_x = 0.3f;
  pad.right_trigger = 0.4f;
  gi::PadState keys;
  keys.buttons = gi::MENU;
  keys.left_x = -1.0f;
  const gi::PadState out = gi::with_keys(pad, keys);
  CHECK(out.buttons == (gi::X | gi::MENU));
  CHECK(out.left_x == -1.0f);
  CHECK(out.right_trigger == 0.4f);
}

TEST(hle6a_xinput_scaling_and_buttons) {
  gi::host::XInputGamepad raw{};
  raw.buttons = 0x0010 | 0x1000 | 0x0001 | 0x0200 | 0x0080;  // start, A, d-pad up, right shoulder, right thumb
  raw.left_trigger = 255;
  raw.right_trigger = 51;
  raw.thumb_lx = -32768;
  raw.thumb_ly = 32767;
  raw.thumb_rx = 0;
  raw.thumb_ry = -16384;
  const gi::PadState p = gi::host::convert(raw);
  CHECK(p.buttons == (gi::MENU | gi::A | gi::UP | gi::RIGHT_SHOULDER | gi::RIGHT_STICK));
  CHECK(p.left_trigger == 1.0f);
  CHECK(near_to(p.right_trigger, 0.2f));
  CHECK(p.left_x == -1.0f);  // no dead zone, only the clamp at -1
  CHECK(p.left_y == 1.0f);
  CHECK(p.right_x == 0.0f);
  CHECK(near_to(p.right_y, -16384.0f / 32767.0f));
  CHECK(gi::host::xinput_buttons(p.buttons) == raw.buttons);
  CHECK(gi::host::xinput_buttons(gi::VIEW | gi::B | gi::X | gi::Y) == (0x0020 | 0x2000 | 0x4000 | 0x8000));
  CHECK(gi::host::xinput_buttons(gi::DOWN | gi::LEFT | gi::RIGHT | gi::LEFT_SHOULDER | gi::LEFT_STICK) ==
        (0x0002 | 0x0004 | 0x0008 | 0x0100 | 0x0040));
}

TEST(hle6a_sdl_open_retries_back_off_per_device_and_reset) {
  using namespace std::chrono_literals;
  gi::sdl::detail::OpenRetries retries;
  gi::Instant now{};
  const u32 both[] = {7, 8};
  CHECK(retries.ready(7, now));
  CHECK(retries.failed(7, now));
  retries.keep_listed(both);
  CHECK(!retries.ready(7, now + 249ms));
  CHECK(retries.ready(8, now));
  now += 250ms;
  CHECK(retries.ready(7, now));
  for (const auto delay : {500ms, 1000ms, 2000ms, 4000ms, 4000ms}) {
    CHECK(!retries.failed(7, now));
    retries.keep_listed(both);
    CHECK(!retries.ready(7, now + delay - 1ms));
    now += delay;
    CHECK(retries.ready(7, now));
  }

  retries.opened(7);
  CHECK(retries.failed(7, now));
  CHECK(retries.ready(7, now + 250ms));
  CHECK(retries.failed(8, now));
  const u32 remaining[] = {8};
  retries.keep_listed(remaining);
  CHECK(retries.ready(7, now));
  CHECK(!retries.ready(8, now));
  retries.keep_listed({});
  CHECK(retries.ready(8, now));
}

TEST(hle6a_sdl_scaling_and_buttons) {
  CHECK(gi::sdl::BUTTONS[0].button == 0 && gi::sdl::BUTTONS[0].bit == gi::A);
  CHECK(gi::sdl::BUTTONS[4].button == 4 && gi::sdl::BUTTONS[4].bit == gi::VIEW);
  CHECK(gi::sdl::BUTTONS[5].button == 6 && gi::sdl::BUTTONS[5].bit == gi::MENU);
  CHECK(gi::sdl::BUTTONS[13].button == 14 && gi::sdl::BUTTONS[13].bit == gi::RIGHT);
  // sdl.rs `touchpad_click_and_back_both_map_to_view`,
  // `unmapped_sdl_buttons_do_not_leak_bits`.
  CHECK(gi::sdl::BUTTONS.size() == 15 && gi::sdl::BUTTONS[14].button == 20 && gi::sdl::BUTTONS[14].bit == gi::VIEW);
  CHECK(gi::sdl::buttons_from([](int b) { return b == 20; }) == gi::VIEW);
  CHECK(gi::sdl::buttons_from([](int b) { return b == 4; }) == gi::VIEW);
  CHECK(gi::sdl::buttons_from([](int b) { return b == 4 || b == 20; }) == gi::VIEW);
  {
    gi::sdl::Raw touch;
    touch.buttons = gi::sdl::buttons_from([](int b) { return b == 20; });
    CHECK(touch.state().buttons == gi::VIEW);
    CHECK(touch.down() == 0x0020);  // XINPUT_GAMEPAD_BACK
  }
  CHECK(gi::sdl::buttons_from([](int b) { return b == 5 || (b >= 15 && b <= 19) || (b >= 21 && b <= 25); }) == 0);
  CHECK(gi::sdl::buttons_from([](int b) { return b == 0 || b == 6 || b == 20; }) == (gi::A | gi::MENU | gi::VIEW));
  gi::sdl::Raw raw;
  raw.buttons = gi::A | gi::MENU;
  raw.axes = {32767, -32768, -16384, 16384, 16384, -5};
  const gi::PadState p = raw.state();
  CHECK(p.buttons == (gi::A | gi::MENU));
  CHECK(p.left_x == 1.0f);
  CHECK(p.left_y == 1.0f);  // SDL's y is positive down; 32768 / 32767 is clamped
  CHECK(near_to(p.right_x, -16384.0f / 32767.0f));
  CHECK(near_to(p.right_y, -16384.0f / 32767.0f));
  CHECK(near_to(p.left_trigger, 16384.0f / 32767.0f));
  CHECK(p.right_trigger == 0.0f);
  // XInput's bits, the left trigger past half way above them.
  CHECK(raw.down() == ((0x1000u | 0x0010u) | (1u << 16)));
  raw.axes[4] = 16383;
  raw.axes[5] = 32767;
  CHECK(raw.down() == ((0x1000u | 0x0010u) | (1u << 17)));
  CHECK(gi::sdl::Raw{} == gi::sdl::Raw{});
  CHECK(!(raw == gi::sdl::Raw{}));
}

TEST(hle6a_menu_input) {
  // The menu closed (pending.h's stand-in): the input is the title's.
  const std::vector<gi::KeyState> keys = {key(0x79), key(0x26), key(0x0D), key(0x22)};
  CHECK(!menu::input_with_state(menu::TOGGLE, 0, {}));
  CHECK(!menu::is_open());
  std::array<std::optional<gi::PadState>, gi::PADS> pads{};
  gi::PadState held;
  held.buttons = gi::A;
  pads[0] = held;
  CHECK(!gi::menu_input(pads, keys));
  CHECK(!gi::f10_open());
}

TEST(hle6a_packets_count) {
  gi::Packets packets;
  // Counted only while the log takes debug lines (stats::host_packet).
  gi::stats::detail::collect(true);
  gi::HOST_PACKETS[2].store(0);
  gi::HOST_PACKET_STEPS[2].store(0);
  const gi::PadState rest;
  packets.read(2, 10, 0, rest);  // first sight: a change, no rise
  CHECK(gi::HOST_PACKETS[2].load() == 1 && gi::HOST_PACKET_STEPS[2].load() == 0);
  packets.read(2, 10, 0, rest);
  CHECK(gi::HOST_PACKETS[2].load() == 1);
  packets.read(2, 13, 0x1000, rest);  // several changes between two polls
  CHECK(gi::HOST_PACKETS[2].load() == 2 && gi::HOST_PACKET_STEPS[2].load() == 3);
  CHECK(packets.down[2] == 0x1000);
  packets.gone(2);
  packets.read(2, 1, 0x1000, rest);  // the next pad starts a count of its own
  CHECK(gi::HOST_PACKETS[2].load() == 3 && gi::HOST_PACKET_STEPS[2].load() == 3);
  gi::HOST_PACKETS[2].store(0);
  gi::HOST_PACKET_STEPS[2].store(0);
  gi::stats::detail::collect(std::nullopt);
}

TEST(hle6a_script_parse) {
  namespace sc = gi::script;
  using std::chrono::milliseconds;
  const auto steps = sc::parse(
      "# a comment\n"
      "\n"
      "0.5s press a\r\n"
      "f120 press Left_Shoulder 40   # held 40 ms\n"
      "2s down MENU\n"
      "3s up menu\n"
      "f7 stick L 0.5 -1\n"
      "4s trigger r 0.25\n");
  REQUIRE(steps.has_value());
  REQUIRE(steps->size() == 6);
  CHECK((*steps)[0] == (sc::Step{sc::When::at_seconds(milliseconds(500)), sc::What::press(gi::A, milliseconds(150))}));
  CHECK((*steps)[1] ==
        (sc::Step{sc::When::at_frame(120), sc::What::press(gi::LEFT_SHOULDER, milliseconds(40))}));
  CHECK((*steps)[2] == (sc::Step{sc::When::at_seconds(milliseconds(2000)), sc::What::down(gi::MENU)}));
  CHECK((*steps)[3] == (sc::Step{sc::When::at_seconds(milliseconds(3000)), sc::What::up(gi::MENU)}));
  CHECK((*steps)[4] == (sc::Step{sc::When::at_frame(7), sc::What::stick(0, 0.5f, -1.0f)}));
  CHECK((*steps)[5] == (sc::Step{sc::When::at_seconds(milliseconds(4000)), sc::What::trigger(1, 0.25f)}));

  CHECK(sc::to_string(sc::What::press(gi::A, milliseconds(150))) == "press A 150 ms");
  CHECK(sc::to_string(sc::What::down(gi::RIGHT_STICK)) == "down RIGHT_STICK");
  CHECK(sc::to_string(sc::What::up(gi::VIEW)) == "up VIEW");
  CHECK(sc::to_string(sc::What::stick(1, 0.5f, -1.0f)) == "stick r 0.5 -1");
  CHECK(sc::to_string(sc::What::trigger(0, 0.25f)) == "trigger l 0.25");

  const auto empty = sc::parse("   \n# nothing\n");
  CHECK(empty.has_value() && empty->empty());
}

// script.rs `a_byte_order_mark_does_not_refuse_the_script`,
// `a_held_button_outlasts_an_earlier_press_of_it`.
TEST(hle6a_script_byte_order_mark_and_latest_step_of_a_button) {
  namespace sc = gi::script;
  using std::chrono::milliseconds;
  const auto steps = sc::parse("\xEF\xBB\xBF" "1s press X\r\nf10 down X\r\n");
  REQUIRE(steps.has_value() && steps->size() == 2);
  CHECK(!(*steps)[0].when.is_frame && (*steps)[0].when.seconds == std::chrono::seconds(1));
  CHECK((*steps)[0].what.kind == sc::What::Kind::Press && (*steps)[0].what.button == gi::X);
  CHECK((*steps)[0].what.held == milliseconds(150));
  CHECK((*steps)[1].when.is_frame && (*steps)[1].when.frame == 10);
  // A bad line is still named by its number.
  const auto bad = sc::parse("\xEF\xBB\xBF" "1s press X\nnope\n");
  REQUIRE(!bad.has_value());
  CHECK(bad.error().line == 2);

  const gi::Instant t0 = std::chrono::steady_clock::now();
  const auto run = [&](std::string_view text) {
    sc::Script script;
    script.started = t0;
    script.pending = sc::parse(text).value();
    script.advance(t0, 0);
    script.advance(t0 + milliseconds(20), 0);
    return script;
  };
  // `down` holds the button until an `up`: the release a `press` of the same
  // button left pending does not let it go.
  CHECK((run("0s press A 1\n0s down A\n").buttons & gi::A) == gi::A);
  // A second press holds the button for its own time.
  CHECK((run("0s press B 1\n0s press B 10000\n").buttons & gi::B) == gi::B);
  // An `up` drops the pending release too.
  const sc::Script up = run("0s press A 10000\n0s up A\n");
  CHECK(up.buttons == 0 && up.releases.empty());
}

TEST(hle6a_script_bad_lines) {
  namespace sc = gi::script;
  const auto bad = [](std::string_view text, usize line, std::string_view what) {
    const auto r = sc::parse(text);
    return !r.has_value() && r.error().line == line && r.error().what == what;
  };
  CHECK(bad("0s down A\n1s jump A\n", 2, "not a step (press, down, up, stick, trigger)"));
  CHECK(bad("soon down A\n", 1, "`soon` is no time (`<seconds>s` or `f<frame>`)"));
  CHECK(bad("fx down A\n", 1, "bad frame `fx`"));
  CHECK(bad("-1s down A\n", 1, "bad time `-1s`"));
  CHECK(bad("1s down Q\n", 1, "unknown button `Q`"));
  CHECK(bad("1s press A 0\n", 1, "`0` is no hold in milliseconds"));
  CHECK(bad("1s stick m 0 0\n", 1, "`m` is neither l nor r"));
  CHECK(bad("1s stick l 2 0\n", 1, "`2` is not a number from -1 to 1"));
  CHECK(bad("\n\n1s trigger l -0.5\n", 3, "`-0.5` is not a number from 0 to 1"));
  CHECK(bad("1s press\n", 1, "not a step (press, down, up, stick, trigger)"));
}

TEST(hle6a_script_steps) {
  namespace sc = gi::script;
  using std::chrono::milliseconds;
  const auto steps = sc::parse(
      "0s press A 100\n"
      "f5 down B\n"
      "1s stick l 0.5 -0.5\n"
      "1s trigger r 1\n"
      "1s up B\n"
      "2s stick l 0 0\n"
      "2s trigger r 0\n");
  REQUIRE(steps.has_value());
  sc::Script script;
  const gi::Instant t0 = gi::Instant{} + std::chrono::hours(1);
  script.started = t0;
  script.pending = *steps;

  gi::PadState host;
  host.buttons = gi::Y;
  host.left_x = 0.1f;
  host.right_trigger = 0.2f;

  // A press is down in the poll that makes it.
  script.advance(t0, 0);
  CHECK(script.over(host).buttons == (gi::Y | gi::A));
  CHECK(script.pending.size() == 6);
  script.advance(t0 + milliseconds(99), 0);
  CHECK(script.buttons == gi::A);
  // Its release, at the first poll at or after its moment.
  script.advance(t0 + milliseconds(100), 0);
  CHECK(script.buttons == 0);
  CHECK(script.releases.empty());
  // A frame step waits for its frame.
  script.advance(t0 + milliseconds(200), 4);
  CHECK(script.buttons == 0);
  script.advance(t0 + milliseconds(210), 5);
  CHECK(script.buttons == gi::B);
  // Steps due at the same poll happen in file order; the stick and the
  // trigger take the script's value.
  script.advance(t0 + milliseconds(1000), 5);
  CHECK(script.buttons == 0);
  gi::PadState over = script.over(host);
  CHECK(over.left_x == 0.5f && over.left_y == -0.5f);
  CHECK(over.right_trigger == 1.0f);
  CHECK(over.left_trigger == 0.0f && over.right_x == 0.0f);
  CHECK(script.pending.size() == 2);
  // 0 0 and 0 hand them back to the host.
  script.advance(t0 + milliseconds(2500), 5);
  over = script.over(host);
  CHECK(over == host);
  CHECK(script.pending.empty());
  // With no host pad the script's alone.
  script.buttons = gi::X;
  CHECK(script.over(gi::PadState{}).buttons == gi::X);
}

TEST(hle6a_module_exports) {
  const larp::hle::HleModule m = gi::module();
  CHECK(m.name == "gameinput");
  CHECK(m.serves("gameinput.dll"));
  CHECK(m.serves("GameInput.dll"));
  CHECK(!m.serves("xinput1_4.dll"));
  REQUIRE(m.exports.size() == 1);
  // Titles import it by ordinal only.
  CHECK(m.exports[0].name == "#1");
  CHECK(m.exports[0].address == reinterpret_cast<larp::uptr>(&gi::GameInputCreate));

  // In the module list at its Rust position: right after xgameruntime.
  const std::vector<larp::hle::HleModule> all = larp::hle::modules::all();
  usize at = all.size();
  for (usize i = 0; i < all.size(); ++i) {
    if (all[i].name == "gameinput") at = i;
  }
  REQUIRE(at < all.size() && at > 0);
  CHECK(all[at - 1].name == "xgameruntime");
  CHECK(all[at].exports.size() == 1 && all[at].exports[0].name == "#1");
}
