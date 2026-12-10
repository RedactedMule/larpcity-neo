// passrec.rs: the configuration, the index's text and the files' formats, the
// flash detector's arithmetic, and the crop. The card's side (the ring, the
// pool, the writer's chunks, the read-back) needs a host device; the release
// builds these tests with none, as it does with `#[cfg(test)]`.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/passrec.h"

using namespace larp;
namespace pr = larp::gpu::passrec;
namespace fs = std::filesystem;

namespace {

// The CRT's getenv reads _environ, which SetEnvironmentVariable does not
// update: _putenv_s does (an empty value removes the variable).
void set_env(const char* name, const char* value) { _putenv_s(name, value); }
void unset_env(const char* name) { _putenv_s(name, ""); }

std::vector<u8> read_all(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::vector<u8>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

u32 le32(const std::vector<u8>& b, usize at) {
  if (at + 4 > b.size()) return 0;
  return static_cast<u32>(b[at]) | (static_cast<u32>(b[at + 1]) << 8) | (static_cast<u32>(b[at + 2]) << 16) |
         (static_cast<u32>(b[at + 3]) << 24);
}

}  // namespace

TEST(passrec_config_parses_watch) {
  pr::detail::reset();
  set_env("LARP_RECORD", " 0x0123456789ABCDEF:c , deadbeef , abc, zzzz:q ");
  const auto c = pr::detail::read_config();
  REQUIRE(c.has_value());
  CHECK(c->watch.size() == 2);
  CHECK(c->watch[0].prefix == "0123456789abcdef");
  CHECK(!c->watch[0].textures);
  CHECK(c->watch[1].prefix == "deadbeef");
  CHECK(c->watch[1].textures);
  unset_env("LARP_RECORD");
  pr::detail::reset();
}

TEST(passrec_config_is_off_without_a_program) {
  pr::detail::reset();
  unset_env("LARP_RECORD");
  CHECK(!pr::detail::read_config().has_value());
  CHECK(!pr::on());
  set_env("LARP_RECORD", "abc");
  pr::detail::reset();
  CHECK(!pr::detail::read_config().has_value());
  CHECK(!pr::on());
  unset_env("LARP_RECORD");
  pr::detail::reset();
}

TEST(passrec_config_defaults) {
  pr::detail::reset();
  set_env("LARP_RECORD", "deadbeef");
  const auto c = pr::detail::read_config();
  REQUIRE(c.has_value());
  CHECK(c->first == 4);
  CHECK(c->copies == 64);
  CHECK(c->consts == 512);
  CHECK(c->ring == (u64{2048} << 20));
  CHECK(!c->flash);
  CHECK(!c->crop.has_value());
  CHECK(c->depth);
  CHECK(c->pool == (u64{1024} << 20));
  CHECK(c->chunk == (u64{128} << 20));
  CHECK(c->backlog == (u64{1536} << 20));
  CHECK(c->session_cap == (u64{40} << 30));
  unset_env("LARP_RECORD");
  pr::detail::reset();
}

TEST(passrec_config_reads_the_switches) {
  pr::detail::reset();
  set_env("LARP_RECORD", "deadbeef:c");
  set_env("LARP_RECORD_FIRST", "2");
  set_env("LARP_RECORD_COPIES", "7");
  set_env("LARP_RECORD_CONSTANTS", "9");
  set_env("LARP_RECORD_RING_MB", "16");
  set_env("LARP_RECORD_FLASH", "1");
  set_env("LARP_RECORD_CROP", "0.25,0,0.5,0.5");
  set_env("LARP_RECORD_DEPTH", "0");
  set_env("LARP_RECORD_POOL_MB", "32");
  set_env("LARP_RECORD_CHUNK_MB", "8");
  set_env("LARP_RECORD_BACKLOG_MB", "64");
  set_env("LARP_RECORD_TOGGLE_GB", "3");
  const auto c = pr::detail::read_config();
  REQUIRE(c.has_value());
  CHECK(c->watch.size() == 1);
  CHECK(!c->watch[0].textures);
  CHECK(c->first == 2);
  CHECK(c->copies == 7);
  CHECK(c->consts == 9);
  CHECK(c->ring == (u64{16} << 20));
  CHECK(c->flash);
  REQUIRE(c->crop.has_value());
  CHECK((*c->crop)[0] == 0.25f);
  CHECK((*c->crop)[3] == 0.5f);
  CHECK(!c->depth);
  CHECK(c->pool == (u64{32} << 20));
  CHECK(c->chunk == (u64{8} << 20));
  CHECK(c->backlog == (u64{64} << 20));
  CHECK(c->session_cap == (u64{3} << 30));
  unset_env("LARP_RECORD");
  unset_env("LARP_RECORD_FIRST");
  unset_env("LARP_RECORD_COPIES");
  unset_env("LARP_RECORD_CONSTANTS");
  unset_env("LARP_RECORD_RING_MB");
  unset_env("LARP_RECORD_FLASH");
  unset_env("LARP_RECORD_CROP");
  unset_env("LARP_RECORD_DEPTH");
  unset_env("LARP_RECORD_POOL_MB");
  unset_env("LARP_RECORD_CHUNK_MB");
  unset_env("LARP_RECORD_BACKLOG_MB");
  unset_env("LARP_RECORD_TOGGLE_GB");
  pr::detail::reset();
}

TEST(passrec_config_crop_is_checked) {
  pr::detail::reset();
  set_env("LARP_RECORD", "deadbeef");
  set_env("LARP_RECORD_CROP", "0.5,2,0.5,0.5");
  CHECK(!pr::detail::read_config()->crop.has_value());
  pr::detail::reset();
  set_env("LARP_RECORD_CROP", "0.6,0,0.5,0.5");
  CHECK(!pr::detail::read_config()->crop.has_value());
  pr::detail::reset();
  set_env("LARP_RECORD_CROP", "0.5,0,0,0.5");
  CHECK(!pr::detail::read_config()->crop.has_value());
  unset_env("LARP_RECORD");
  unset_env("LARP_RECORD_CROP");
  pr::detail::reset();
}

TEST(passrec_config_line_exact) {
  pr::detail::Config c;
  c.watch.push_back(pr::detail::Watch{"deadbeef", true});
  const std::string expected =
      "pass recorder (LARP_RECORD): watching deadbeef; the first 4 executions of each a frame in full; 8 frames kept, "
      "ring 2048 MiB, at most 64 texture copies and 512 constant ranges (4096 bytes each) a frame; flash detector off; "
      "6 saves at most, 120 frames apart; toggle pool 1024 MiB in chunks of 128 MiB, backlog 1536 MiB, 40 GiB a "
      "session; crop none, depth textures copied whole; F8 starts and stops continuous recording";
  CHECK(pr::detail::config_line(c) == expected);
}

TEST(passrec_config_line_flash_and_crop) {
  pr::detail::Config c;
  c.watch.push_back(pr::detail::Watch{"0112aabb", false});
  c.flash = true;
  c.crop = std::array<f32, 4>{0.25f, 0.0f, 0.5f, 1.0f};
  c.depth = false;
  const std::string text = pr::detail::config_line(c);
  CHECK(text.find("watching 0112aabb:c;") != std::string::npos);
  CHECK(text.find("flash detector on (36 rows, 32 columns, a block jumps by more than 0.06 from both neighbours "
                  "that agree within 0.02, 1 block(s));") != std::string::npos);
  CHECK(text.find("crop [0.25, 0.0, 0.5, 1.0] (textures of 64 texels or more a side), depth textures left out;") !=
        std::string::npos);
}

TEST(passrec_config_line_non_default_limits) {
  pr::detail::Config c;
  c.watch.push_back(pr::detail::Watch{"deadbeef", true});
  c.first = 2;
  c.copies = 7;
  c.consts = 9;
  c.ring = u64{16} << 20;
  c.pool = u64{32} << 20;
  c.chunk = u64{8} << 20;
  c.backlog = u64{64} << 20;
  c.session_cap = u64{3} << 30;
  const std::string text = pr::detail::config_line(c);
  CHECK(text.find("the first 2 executions of each a frame in full;") != std::string::npos);
  CHECK(text.find("ring 16 MiB, at most 7 texture copies and 9 constant ranges (4096 bytes each) a frame;") !=
        std::string::npos);
  CHECK(text.find("toggle pool 32 MiB in chunks of 8 MiB, backlog 64 MiB, 3 GiB a session;") != std::string::npos);
}

TEST(passrec_config_line_float_debug_exponents) {
  pr::detail::Config c;
  c.watch.push_back(pr::detail::Watch{"deadbeef", true});
  // Through `config_line`'s crop: Rust's Debug exponent has no `+` and no
  // leading zeros (`1e20`, `1e-7`), where `std::to_chars` writes `1e+20`
  // and `1e-07`.
  c.crop = std::array<f32, 4>{1e20f, 1e-7f, 1.5e-7f, 1.0f};
  CHECK(pr::detail::config_line(c).find("crop [1e20, 1e-7, 1.5e-7, 1.0] (textures of 64 texels or more a side)") !=
        std::string::npos);
  c.crop = std::array<f32, 4>{std::numeric_limits<f32>::quiet_NaN(), std::numeric_limits<f32>::infinity(),
                              -std::numeric_limits<f32>::infinity(), 0.0f};
  CHECK(pr::detail::config_line(c).find("crop [NaN, inf, -inf, 0.0] (textures of 64 texels or more a side)") !=
        std::string::npos);
}

TEST(passrec_file_word_and_formats) {
  CHECK(pr::detail::file_word("pixel t2+3 srv") == "pixel-t2-3-srv");
  CHECK(pr::detail::file_word("clear:0x10") == "clear-0x10");
  CHECK(pr::detail::compressed(70));
  CHECK(pr::detail::compressed(84));
  CHECK(pr::detail::compressed(94));
  CHECK(pr::detail::compressed(99));
  CHECK(!pr::detail::compressed(69));
  CHECK(!pr::detail::compressed(85));
  CHECK(!pr::detail::compressed(93));
  CHECK(!pr::detail::compressed(100));
}

TEST(passrec_crop_box) {
  pr::detail::Config c;
  // No crop: the whole texture.
  CHECK((pr::detail::crop_box(c, 100, 80, false, false) == std::array<u32, 4>{0, 0, 100, 80}));
  c.crop = std::array<f32, 4>{0.25f, 0.5f, 0.5f, 0.5f};
  CHECK((pr::detail::crop_box(c, 100, 80, false, false) == std::array<u32, 4>{25, 40, 50, 40}));
  // Block compressed: the box rounds out to 4x4 blocks.
  CHECK((pr::detail::crop_box(c, 100, 80, true, false) == std::array<u32, 4>{24, 40, 52, 40}));
  // A depth texture and one below the crop's floor are copied whole.
  CHECK((pr::detail::crop_box(c, 100, 80, false, true) == std::array<u32, 4>{0, 0, 100, 80}));
  CHECK((pr::detail::crop_box(c, 63, 80, false, false) == std::array<u32, 4>{0, 0, 63, 80}));
}

TEST(passrec_next_multiple) {
  CHECK(pr::detail::next_multiple_of(0, 512) == 0);
  CHECK(pr::detail::next_multiple_of(1, 512) == 512);
  CHECK(pr::detail::next_multiple_of(512, 512) == 512);
  CHECK(pr::detail::next_multiple_of(513, 512) == 1024);
  CHECK(pr::detail::next_multiple_of(50, 4) == 52);
}

TEST(passrec_half_and_luma) {
  CHECK(pr::detail::half(0x0000) == 0.0f);
  CHECK(pr::detail::half(0x3c00) == 1.0f);
  CHECK(pr::detail::half(0x4000) == 2.0f);
  CHECK(pr::detail::half(0xbc00) == -1.0f);
  CHECK(!std::isfinite(pr::detail::half(0x7c00)));
  // R8G8B8A8: red, then the BGR order of 87.
  const std::array<u8, 4> red{255, 0, 0, 255};
  CHECK(std::abs(pr::detail::luma(28, red) - 0.2126f) < 1e-5f);
  const std::array<u8, 4> blue{0, 0, 255, 255};
  CHECK(std::abs(pr::detail::luma(87, blue) - 0.2126f) < 1e-5f);
  // R10G10B10A2: 1023 in red.
  const std::array<u8, 4> r10{0xff, 0x03, 0x00, 0x00};
  CHECK(std::abs(pr::detail::luma(24, r10) - 0.2126f) < 1e-5f);
  // R16G16B16A16_FLOAT: 1.0 in red (0x3c00 twice).
  const std::array<u8, 8> h16{0x00, 0x3c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
  CHECK(std::abs(pr::detail::luma(10, h16) - 0.2126f) < 1e-5f);
}

TEST(passrec_index_text_exact) {
  pr::detail::reset();
  set_env("LARP_RECORD", "deadbeef");

  pr::detail::Frame f;
  f.frame = 10;
  f.flips = {7, 8};
  f.present = 9;
  f.host_present = 10;

  pr::detail::Exec e;
  e.id = 3;
  e.program = "pixel:abcd";
  e.what = "draw 1";
  e.list = 5;
  e.pos = 0;
  e.record_frame = 9;
  e.submission = 7;
  e.in_submission = 0;
  e.frame = 10;
  e.full = true;

  pr::detail::TexCopy copied;
  copied.role = "in";
  copied.place = "pixel t0+1 srv";
  copied.resource = 0x100;
  copied.host = 0x200;
  copied.format = 28;
  copied.footprint = 28;
  copied.size = {64, 64, 1};
  copied.boxed = {0, 0, 64, 64};
  copied.pitch = 256;
  copied.rows = 64;
  copied.state = 0x80;
  copied.outcome.kind = pr::detail::Outcome::Kind::Copied;
  copied.outcome.dest.kind = pr::detail::Dest::Kind::Ring;
  copied.outcome.dest.pos = 0;
  copied.outcome.dest.len = 100;
  e.copies.push_back(copied);

  pr::detail::TexCopy refused;
  refused.role = "out";
  refused.place = "pixel t0+1 uav";
  refused.outcome.why = "multisampled or a buffer";
  e.copies.push_back(refused);

  pr::detail::TexCopy same;
  same.role = "out";
  same.place = "target 0";
  same.outcome.kind = pr::detail::Outcome::Kind::Same;
  same.outcome.same_exec = 2;
  same.outcome.same_place = "pixel t0+1 uav";
  e.copies.push_back(same);

  pr::detail::ConstRange k0;
  k0.place = "pixel t0+2 cbv";
  k0.address = 0x1000;
  k0.size = 16;
  k0.view = 32;
  k0.bind = {1, 2};
  k0.submit = std::vector<u8>{3, 4};
  pr::detail::Dest card;
  card.kind = pr::detail::Dest::Kind::Ring;
  card.pos = 200;
  card.len = 16;
  k0.card = card;
  e.consts.push_back(k0);

  pr::detail::ConstRange k1;
  k1.place = "pixel t0+3 cbv";
  k1.address = 0x2000;
  k1.size = 16;
  k1.view = 16;
  k1.card = std::unexpected<const char*>("not in the fed heap");
  e.consts.push_back(k1);

  f.execs.push_back(e);
  f.counted.emplace_back("pixel:abcd", 2, 7, 9);

  const std::function<bool(u64)> valid = [](u64) { return true; };
  const std::string text = pr::detail::index_text({f}, "ring save", "a test", &valid, {});
  const usize at = text.find("frame 10 ");
  REQUIRE(at != std::string::npos);
  const std::string expected =
      "frame 10 flips 7,8 present 9 host-present 10\n"
      "exec 3 frame 10 submission 7 list-in-submission 0 list 5 pos 0 recorded-at-frame 9 program pixel:abcd what "
      "draw 1\n"
      "  copy file f10-e3-in-pixel-t0-1-srv.prb role in place pixel t0+1 srv resource 0x100 host 0x200 format 28 "
      "footprint 28 size 64x64x1 box 0,0,64,64 pitch 256 rows 64 state 0x80\n"
      "  copy refused multisampled or a buffer role out place pixel t0+1 uav resource 0x0 host 0x0 format 0 "
      "footprint 0 size 0x0x0 box 0,0,0,0 pitch 0 rows 0 state 0x0\n"
      "  copy same-as exec 2 place pixel t0+1 uav role out place target 0 resource 0x0 host 0x0 format 0 footprint 0 "
      "size 0x0x0 box 0,0,0,0 pitch 0 rows 0 state 0x0\n"
      "  constants place pixel t0+2 cbv address 0x1000 bytes 16 view 32 bind f10-e3-c0-bind.bin submission "
      "f10-e3-c0-submit.bin card f10-e3-c0-card.bin\n"
      "  constants place pixel t0+3 cbv address 0x2000 bytes 16 view 16 bind - (not readable) submission - (not "
      "readable) card - not in the fed heap\n"
      "counted pixel:abcd 2 submissions 7..9\n";
  CHECK(text.substr(at) == expected);

  // The header names the watched programs with spaces.
  CHECK(text.starts_with("# pass record: ring save; a test\n"));
  CHECK(text.find("# watched: deadbeef\n") != std::string::npos);

  // A copy the ring overwrote, and one whose frame's copies were dropped.
  const std::function<bool(u64)> lost = [](u64) { return false; };
  const std::array<u64, 1> dropped{9};
  const std::string lost_text = pr::detail::index_text({f}, "", "", &lost, std::span<const u64>());
  CHECK(lost_text.find("  copy - lost (overwritten in the ring, or recorded for continuous recording that had "
                       "ended) role in") != std::string::npos);
  const std::string drop_text = pr::detail::index_text({f}, "", "", nullptr, std::span<const u64>(dropped));
  CHECK(drop_text.find("  copy - dropped (the frame's copies were dropped) role in") != std::string::npos);

  unset_env("LARP_RECORD");
  pr::detail::reset();
}

TEST(passrec_constant_pack) {
  pr::detail::Frame f;
  f.frame = 10;
  pr::detail::Exec e;
  e.id = 3;
  e.frame = 10;
  pr::detail::ConstRange k0;
  k0.bind = {1, 2, 3};
  k0.submit = std::vector<u8>{4, 5};
  pr::detail::ConstRange k1;
  k1.bind = {9};
  e.consts.push_back(k0);
  e.consts.push_back(k1);
  f.execs.push_back(e);

  const auto [bytes, lines] = pr::detail::constant_pack(f);
  CHECK((bytes == std::vector<u8>{1, 2, 3, 4, 5, 9}));
  CHECK(lines ==
        "f10-e3-c0-bind.bin f10-consts.bin 0 3\n"
        "f10-e3-c0-submit.bin f10-consts.bin 3 2\n"
        "f10-e3-c1-bind.bin f10-consts.bin 5 1\n");
}

TEST(passrec_write_file_prb1) {
  pr::detail::reset();
  const fs::path path = check::temp_dir() / "passrec-prb1.bin";
  const std::array<u8, 2> bytes{9, 8};
  const std::array<u32, 5> head{1, 2, 3, 4, 5};
  const u64 n = pr::detail::write_file(path, head, std::span<const u8>(bytes));
  CHECK(n == 26);
  const std::vector<u8> read = read_all(path);
  REQUIRE(read.size() == 26);
  CHECK(std::string(reinterpret_cast<const char*>(read.data()), 4) == "PRB1");
  for (usize i = 0; i < 5; ++i) CHECK(le32(read, 4 + i * 4) == head[i]);
  CHECK(read[24] == 9);
  CHECK(read[25] == 8);

  pr::detail::append(path, "xyz");
  const std::vector<u8> appended = read_all(path);
  REQUIRE(appended.size() == 29);
  CHECK(std::string(reinterpret_cast<const char*>(appended.data() + 26), 3) == "xyz");

  // No header: the bytes alone.
  const fs::path plain = check::temp_dir() / "passrec-plain.bin";
  CHECK(pr::detail::write_file(plain, std::nullopt, std::span<const u8>(bytes)) == 2);
  const std::vector<u8> raw = read_all(plain);
  CHECK((raw == std::vector<u8>{9, 8}));
}

TEST(passrec_flash_step) {
  std::deque<std::pair<u64, std::vector<f32>>> history;
  f32 best = 0.0f;
  const std::vector<f32> flat(8, 0.0f);
  std::vector<f32> bright(8, 0.0f);
  bright[3] = 0.5f;
  CHECK(!pr::detail::flash_step(history, 1, flat, best));
  CHECK(!pr::detail::flash_step(history, 2, bright, best));
  const auto hit = pr::detail::flash_step(history, 3, flat, best);
  REQUIRE(hit.has_value());
  CHECK(std::get<0>(*hit) == 2);
  CHECK(std::get<1>(*hit) == 1);
  CHECK(std::get<2>(*hit) >= 0.5f);
  CHECK(best >= 0.5f);

  // A gap in frames clears the history: no flash from two frames apart.
  history.clear();
  best = 0.0f;
  CHECK(!pr::detail::flash_step(history, 10, flat, best));
  CHECK(!pr::detail::flash_step(history, 12, bright, best));
  CHECK(!pr::detail::flash_step(history, 13, flat, best));
}
