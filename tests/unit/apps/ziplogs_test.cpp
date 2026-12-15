// apps/larp ziplogs.h: `larp zip-logs` (ziplogs.rs at 06c7b857). The Rust's
// tests of the redaction, the decoding, the archive's limits and the places,
// the tests of larpcity-neo#4 on a made folder tree, and what is this port's
// own: a file taken in pieces gives the text the whole file gives.
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <windows.h>

#include "check.h"
#include "../../../apps/larp/ziplogs.h"
#include "larp/core/crc32.h"

using namespace larp;
namespace zl = larp::app::ziplogs;
namespace fs = std::filesystem;

namespace {

struct Scratch {
  Path dir;
  explicit Scratch(const char* name)
      : dir(fs::temp_directory_path() / (std::string(name) + std::to_string(GetCurrentProcessId()))) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
  }
  ~Scratch() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

void put(const Path& path, std::string_view bytes) {
  std::error_code ec;
  fs::create_directories(path.parent_path(), ec);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string get(const Path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::span<const u8> bytes_of(std::string_view text) {
  return {reinterpret_cast<const u8*>(text.data()), text.size()};
}

std::string utf16(std::u16string_view text, bool big, bool mark = true) {
  std::string out;
  if (mark) out += big ? "\xFE\xFF" : "\xFF\xFE";
  for (const char16_t unit : text) {
    const char low = static_cast<char>(unit & 0xFF);
    const char high = static_cast<char>(unit >> 8);
    out.push_back(big ? high : low);
    out.push_back(big ? low : high);
  }
  return out;
}

u32 u16_at(std::string_view zip, usize at) {
  return static_cast<u8>(zip[at]) | (static_cast<u32>(static_cast<u8>(zip[at + 1])) << 8);
}
u32 u32_at(std::string_view zip, usize at) { return u16_at(zip, at) | (u16_at(zip, at + 2) << 16); }

// A reader of its own for the archive: the end record, the central
// directory, and each entry's local header, data and checksum. Nothing when
// any of it is not as the format has it.
std::optional<std::vector<std::pair<std::string, std::string>>> read_zip(const Path& path) {
  const std::string zip = get(path);
  if (zip.size() < 22) return std::nullopt;
  const usize end = zip.size() - 22;
  if (u32_at(zip, end) != 0x0605'4B50) return std::nullopt;
  const u32 count = u16_at(zip, end + 10);
  if (u16_at(zip, end + 8) != count) return std::nullopt;
  const u32 directory_size = u32_at(zip, end + 12);
  usize at = u32_at(zip, end + 16);
  if (at + directory_size != end) return std::nullopt;
  std::vector<std::pair<std::string, std::string>> entries;
  usize expected_local = 0;
  for (u32 i = 0; i < count; ++i) {
    if (at + 46 > end || u32_at(zip, at) != 0x0201'4B50) return std::nullopt;
    const u32 flags = u16_at(zip, at + 8);
    const u32 method = u16_at(zip, at + 10);
    const u32 crc = u32_at(zip, at + 16);
    const u32 packed = u32_at(zip, at + 20);
    const u32 size = u32_at(zip, at + 24);
    const u32 name_len = u16_at(zip, at + 28);
    const usize local = u32_at(zip, at + 42);
    const std::string name = zip.substr(at + 46, name_len);
    at += 46 + name_len + u16_at(zip, at + 30) + u16_at(zip, at + 32);
    // Stored, UTF-8 names, one entry after the other.
    if (method != 0 || (flags & 0x800) == 0 || packed != size || local != expected_local) return std::nullopt;
    if (u32_at(zip, local) != 0x0403'4B50 || u16_at(zip, local + 6) != flags || u16_at(zip, local + 8) != 0)
      return std::nullopt;
    if (u32_at(zip, local + 14) != crc || u32_at(zip, local + 18) != size || u32_at(zip, local + 22) != size)
      return std::nullopt;
    if (u16_at(zip, local + 26) != name_len || zip.substr(local + 30, name_len) != name) return std::nullopt;
    const usize data = local + 30 + name_len + u16_at(zip, local + 28);
    std::string body = zip.substr(data, size);
    if (body.size() != size || crc32(0, bytes_of(body)) != crc) return std::nullopt;
    expected_local = data + size;
    entries.emplace_back(name, std::move(body));
  }
  if (at != end || expected_local != u32_at(zip, end + 16)) return std::nullopt;
  return entries;
}

zl::Places places_of(const Path& root) {
  zl::Places places;
  places.root = root;
  places.bin_dir = root / "bin";
  places.data = zl::data_dirs(std::nullopt, false, root);
  places.stamp = 42;
  return places;
}

// The file's text as the archive gets it, the file given in pieces of `piece` bytes.
std::string in_pieces(std::string_view file, std::optional<std::string_view> profile, usize piece, usize line_cap) {
  zl::Redactor redactor(profile, line_cap);
  std::string out;
  for (usize at = 0; at < file.size(); at += piece)
    redactor.feed(bytes_of(file.substr(at, piece)), out);
  redactor.finish(out);
  return out;
}

}  // namespace

// ---- ziplogs.rs `redaction_tests`

TEST(ziplogs_masks_profile_components_without_relying_on_the_process_username) {
  const std::pair<std::string_view, std::string_view> cases[] = {
      {R"(D:\uSeRs\Example Name\logs)", R"(D:\uSeRs\<user>\logs)"},
      {"C:/Users/T\xC3\xA9st-user\\cache", R"(C:/Users/<user>\cache)"},
      {R"(Z:\home\host-user\game)", R"(Z:\home\<user>\game)"},
      {R"({"path":"C:\\Users\\Example\\file"})", R"({"path":"C:\\Users\\<user>\\file"})"},
      {"a=/home/x/a b=/home/y/b", "a=/home/<user>/a b=/home/<user>/b"},
      {"\"/home/Example Name\"\r\nnext", "\"/home/<user>\"\r\nnext"},
  };
  for (const auto& [input, expected] : cases) {
    CHECK(zl::sanitize_text(input) == expected);
    CHECK(zl::sanitize_text(expected) == expected);
  }
}

TEST(ziplogs_preserves_unrelated_diagnostics) {
  CHECK(zl::sanitize_text(R"(C:\Users\Example Name: access denied)") == R"(C:\Users\<user>: access denied)");
  CHECK(zl::sanitize_text("https://users/example/log") == "https://users/example/log");
  const std::string_view input = R"(data/users/mesh /home/../lib D:\UsersBackup\file C:\Users\)";
  CHECK(zl::sanitize_text(input) == input);
}

// ---- ziplogs.rs `profile_redaction_tests`

TEST(ziplogs_a_profile_outside_users_is_redacted_by_its_exact_path) {
  // No `Users` or `home` above it, and not named as the account is: only the
  // path Windows gives finds it.
  const std::string_view profile = R"(D:\Profiles\Alice)";
  const std::pair<std::string_view, std::string_view> cases[] = {
      {R"(cache D:\Profiles\Alice\AppData\Local\larp)", R"(cache D:\Profiles\<user>\AppData\Local\larp)"},
      {R"(d:/profiles/ALICE/x)", R"(d:/profiles/<user>/x)"},
      {R"({"path":"D:\\Profiles\\Alice\\file"})", R"({"path":"D:\\Profiles\\<user>\\file"})"},
      {"folder=D:\\Profiles\\Alice\r\nnext", "folder=D:\\Profiles\\<user>\r\nnext"},
      {R"(D:\Profiles\Alice: access denied)", R"(D:\Profiles\<user>: access denied)"},
      {R"(D:\Profiles\Alice)", R"(D:\Profiles\<user>)"},
      {R"(a D:\Profiles\Alice\x b D:/Profiles/Alice/y)", R"(a D:\Profiles\<user>\x b D:/Profiles/<user>/y)"},
      {R"(left D:\Profiles\Alice.)", R"(left D:\Profiles\<user>.)"},
  };
  for (const auto& [input, expected] : cases) {
    CHECK(zl::redact_profile(input, profile) == expected);
    // What is redacted stays as it is.
    CHECK(zl::redact_profile(expected, profile) == expected);
    CHECK(zl::redact(input, profile) == expected);
  }
}

TEST(ziplogs_a_longer_name_that_starts_alike_is_left_alone) {
  const std::string_view profile = R"(D:\Profiles\Alice)";
  for (const std::string_view input :
       {R"(D:\Profiles\Alice2\file)", R"(D:\Profiles\Alice.bak\file)", R"(D:\Profiles\Alice_old)",
        R"(D:\Profiles\Alicia\file)", R"(XD:\Profiles\Alice\file)", R"(D:\Profiles2\Alice\file)", R"(D:\Profiles)",
        R"(Alice opened D:\Profiles)", ""})
    CHECK(zl::redact_profile(input, profile) == input);
}

TEST(ziplogs_short_and_unicode_names_and_other_drives_are_redacted) {
  CHECK(zl::redact_profile(R"(E:\P\A\log)", R"(E:\P\A)") == R"(E:\P\<user>\log)");
  CHECK(zl::redact_profile(R"(E:\P\AB\log)", R"(E:\P\A)") == R"(E:\P\AB\log)");
  // Cyrillic in another case than the profile's.
  CHECK(zl::redact_profile("x:\\\xD1\x85\xD1\x80\xD0\xB0\xD0\xBD\xD0\xB8\xD0\xBB\xD0\xB8\xD1\x89\xD0\xB5\\"
                           "\xD0\x96\xD0\x95\xD0\x9D\xD0\xAF\\play.log",
                           "X:\\\xD0\xA5\xD1\x80\xD0\xB0\xD0\xBD\xD0\xB8\xD0\xBB\xD0\xB8\xD1\x89\xD0\xB5\\"
                           "\xD0\x96\xD0\xB5\xD0\xBD\xD1\x8F") ==
        "x:\\\xD1\x85\xD1\x80\xD0\xB0\xD0\xBD\xD0\xB8\xD0\xBB\xD0\xB8\xD1\x89\xD0\xB5\\<user>\\play.log");
  CHECK(zl::redact_profile("\\\\server\\share\\T\xC3\xA9st-user\\cache", "\\\\server\\share\\T\xC3\xA9st-user") ==
        R"(\\server\share\<user>\cache)");
}

TEST(ziplogs_a_profile_with_no_folder_above_it_redacts_nothing) {
  for (const std::string_view profile : {"", "Alice", R"(D:\)", "/"})
    CHECK(zl::redact_profile(R"(D:\ Alice D:\Alice)", profile) == R"(D:\ Alice D:\Alice)");
}

TEST(ziplogs_the_exact_path_and_the_common_folders_are_both_redacted) {
  // The account's name differs from its folder's, and a second profile is
  // named on the same line.
  const std::string_view line = R"(C:\Users\Bob\x and D:\Profiles\Alice\y)";
  CHECK(zl::redact(line, R"(D:\Profiles\Alice)") == R"(C:\Users\<user>\x and D:\Profiles\<user>\y)");
  // Without a profile folder to go by, the common folders still are.
  CHECK(zl::redact(line, std::nullopt) == R"(C:\Users\<user>\x and D:\Profiles\Alice\y)");
  // A profile under `Users` is redacted once, not twice.
  CHECK(zl::redact(R"(C:\Users\Alice\x)", R"(C:\Users\Alice)") == R"(C:\Users\<user>\x)");
}

// ---- ziplogs.rs `encoding_tests`

TEST(ziplogs_every_encoding_decodes) {
  // "é ok" as UTF-16 BE.
  CHECK(zl::decode_text(bytes_of(utf16(u"\u00E9 ok", true))) == "\xC3\xA9 ok");
  // Cut off after an odd byte, and a lone surrogate: each a U+FFFD.
  CHECK(zl::decode_text(bytes_of(std::string_view("\xFF\xFEo\0k\0!", 7))) == "ok\xEF\xBF\xBD");
  CHECK(zl::decode_text(bytes_of(std::string_view("\xFF\xFE\x00\xD8"
                                                  "a\0",
                                                  6))) == "\xEF\xBF\xBD"
                                                          "a");
  // UTF-8 without its mark.
  CHECK(zl::decode_text(bytes_of("\xEF\xBB\xBFkey = 1")) == "key = 1");
  CHECK(zl::decode_text(bytes_of("plain \xC3\xA9")) == "plain \xC3\xA9");
  // A code-page byte (0xE9, é in Windows-1252) is replaced, the rest kept.
  CHECK(zl::decode_text(bytes_of("caf\xE9 crash at +0x19f4f58")) == "caf\xEF\xBF\xBD crash at +0x19f4f58");
}

// What is not UTF-8 is replaced as the Rust's `from_utf8_lossy` replaces it:
// one U+FFFD for each longest part of a sequence that could have been one.
TEST(ziplogs_bytes_that_are_not_utf8_are_replaced_as_the_rust_replaces_them) {
  const std::string_view r = "\xEF\xBF\xBD";
  const auto lossy = [](std::string_view bytes) { return zl::decode_text(bytes_of(bytes)); };
  // (A first byte of 0xFF or 0xFE with the other would be a byte order mark.)
  CHECK(lossy("a\x80z") == "a" + std::string(r) + "z");
  CHECK(lossy("a\xC0\xAFz") == "a" + std::string(r) + std::string(r) + "z");
  // A three-byte sequence cut after one byte, after two; an overlong one; a surrogate.
  CHECK(lossy("a\xE2z") == "a" + std::string(r) + "z");
  CHECK(lossy("a\xE2\x82z") == "a" + std::string(r) + "z");
  CHECK(lossy("a\xE0\x80\x80z") == "a" + std::string(r) + std::string(r) + std::string(r) + "z");
  CHECK(lossy("a\xED\xA0\x80z") == "a" + std::string(r) + std::string(r) + std::string(r) + "z");
  // A four-byte sequence cut after three bytes; one past U+10FFFF.
  CHECK(lossy("a\xF0\x9F\x98z") == "a" + std::string(r) + "z");
  CHECK(lossy("a\xF4\x90\x80\x80z") == "a" + std::string(r) + std::string(r) + std::string(r) + std::string(r) + "z");
  // Unfinished at the file's end: one.
  CHECK(lossy("a\xF0\x9F") == "a" + std::string(r));
  CHECK(lossy("\xF0\x9F\x98\x80") == "\xF0\x9F\x98\x80");
  // A file of fewer bytes than a mark.
  CHECK(lossy("") == "");
  CHECK(lossy("\xEF\xBB") == r);
  CHECK(lossy("\xFF\xFE") == "");
  CHECK(lossy("\xFE") == r);
}

// ---- this port's own: a file in pieces

TEST(ziplogs_a_file_in_pieces_is_the_file_whole) {
  const std::string_view profile = R"(D:\Profiles\Alice)";
  const std::u16string wide = u"INFO mods: C:\\Users\\Example Name\\Larp\\bin\\larp.exe\r\n"
                              u"cache D:\\Profiles\\Alice\\AppData \U0001F600 \u0416\r\nERROR device removed\r\n"
                              u"last line with no end D:/profiles/ALICE.";
  std::string plain = "INFO mods: C:\\Users\\Example Name\\Larp\\bin\\larp.exe\r\n"
                      "{\"path\":\"D:\\\\Profiles\\\\Alice\\\\file\",\"home\":\"/home/someone/x\"}\n"
                      "caf\xE9 \xF0\x9F\x98\x80 \xE2\x82 cut\n"
                      "\tD:\\Profiles\\Alice: access denied\tC:\\Users\\Bob\\x\n"
                      "no end /home/Example Name";
  const std::string files[] = {plain, "\xEF\xBB\xBF" + plain, utf16(wide, false), utf16(wide, true),
                               utf16(wide, false) + "!", ""};
  for (const std::string& file : files) {
    const std::string whole = zl::redact(zl::decode_text(bytes_of(file)), profile);
    for (const usize piece : {usize{1}, usize{2}, usize{3}, usize{5}, usize{7}, usize{64}, usize{4096}})
      CHECK(in_pieces(file, profile, piece, zl::Redactor::kLineCap) == whole);
  }
  // Lines longer than the cap, cut after a quote, a tab or a carriage return:
  // no redaction spans one of those either.
  std::string quoted;
  for (int i = 0; i < 40; ++i)
    quoted += R"({"a":"C:\\Users\\Bob\\x","b":"D:\\Profiles\\Alice","c":"/home/zed/y","d":"D:/Profiles/Alice"},)";
  quoted += "\n";
  for (int i = 0; i < 40; ++i) quoted += "\tD:\\Profiles\\Alice: access denied\tC:\\Users\\Bob Name\\x\r";
  const std::string whole = zl::redact(quoted, profile);
  CHECK(whole.find("Alice") == std::string::npos);
  CHECK(whole.find("Bob") == std::string::npos);
  CHECK(whole.find("zed") == std::string::npos);
  for (const usize piece : {usize{1}, usize{3}, usize{64}, usize{4096}})
    for (const usize cap : {usize{80}, usize{96}, usize{200}}) CHECK(in_pieces(quoted, profile, piece, cap) == whole);
  CHECK(zl::redact(zl::decode_text(bytes_of(plain)), profile).find("Alice") == std::string::npos);
  CHECK(zl::redact(zl::decode_text(bytes_of(plain)), profile).find("Example") == std::string::npos);
}

// A line longer than the cap with nowhere to cut it is cut at a space, else
// at the cap between two characters; every byte still comes out.
TEST(ziplogs_a_line_longer_than_the_cap_comes_out_whole) {
  std::string line;
  for (int i = 0; i < 400; ++i) line += "\xD0\x96";
  CHECK(in_pieces(line, std::nullopt, 7, 16) == line);
  std::string words;
  for (int i = 0; i < 100; ++i) words += "word ";
  CHECK(in_pieces(words, std::nullopt, 3, 16) == words);
}

// ---- ziplogs.rs `zip_path_tests`: the limits

TEST(ziplogs_oversized_entries_are_rejected_instead_of_truncated) {
  using Entry = std::pair<std::string_view, u64>;
  // A size past u32::MAX.
  const Entry huge[] = {{"big.log", (u64{1} << 32) + 16}};
  const auto error = zl::validate_zip_sizes(huge);
  REQUIRE(!error.has_value());
  CHECK(error.error().find("big.log") != std::string::npos);
  // The largest size that still fits exactly, with its header bytes.
  const Entry fits[] = {{"max.log", u64{0xFFFF'FFFF} - 30 - 7}};
  CHECK(zl::validate_zip_sizes(fits).has_value());
  // u32::MAX alone pushes the running offset past u32::MAX.
  const Entry over[] = {{"max.log", u64{0xFFFF'FFFF}}};
  CHECK(!zl::validate_zip_sizes(over).has_value());
  // A size near u64::MAX does not wrap.
  const Entry wraps[] = {{"a", 1}, {"wrap.log", ~u64{0} - 8}};
  CHECK(!zl::validate_zip_sizes(wraps).has_value());
}

TEST(ziplogs_oversized_names_are_rejected_instead_of_truncated) {
  using Entry = std::pair<std::string_view, u64>;
  const std::string max_name(0xFFFF, 'a');
  const Entry fits[] = {{max_name, u64{0xFFFF'FFFF} - 30 - max_name.size()}};
  CHECK(zl::validate_zip_sizes(fits).has_value());
  const std::string over_name(0xFFFF + 1, 'a');
  const Entry over[] = {{over_name, 1}};
  const auto error = zl::validate_zip_sizes(over);
  REQUIRE(!error.has_value());
  CHECK(error.error().find("u16::MAX") != std::string::npos);
}

TEST(ziplogs_too_many_entries_are_rejected_instead_of_truncated) {
  std::vector<std::pair<std::string_view, u64>> entries(0xFFFF, {"e", 0});
  CHECK(zl::validate_zip_sizes(entries).has_value());
  entries.emplace_back("e", 0);
  const auto error = zl::validate_zip_sizes(entries);
  REQUIRE(!error.has_value());
  CHECK(error.error().find("u16::MAX") != std::string::npos);
}

TEST(ziplogs_oversized_central_directory_is_rejected_instead_of_truncated) {
  // 65,535 entries whose running local offset stays within u32::MAX, but
  // whose central directory does not: only the central check catches it.
  const std::string big_name(65'500, 'b');
  const std::vector<std::pair<std::string_view, u64>> entries(0xFFFF, {big_name, 0});
  const auto error = zl::validate_zip_sizes(entries);
  REQUIRE(!error.has_value());
  CHECK(error.error().find("central directory") != std::string::npos);
}

// ---- the archive itself

// Two small stored entries, with the exact bytes the format prescribes
// (ziplogs.rs `write_zip_bytes_match_the_store_format_for_valid_entries`; the
// date is 1 January 1980 here).
TEST(ziplogs_archive_bytes_match_the_store_format) {
  const Scratch scratch("larp-zip-golden-");
  put(scratch.dir / "logs" / "a.log", "hi");
  put(scratch.dir / "logs" / "b.log", "there");
  zl::Places places = places_of(scratch.dir);
  places.data.clear();
  const auto archive = zl::write(places);
  REQUIRE(archive.has_value());
  CHECK(archive->path == scratch.dir / "logs" / "larp-logs-42.zip");
  CHECK(archive->names == std::vector<std::string>({"logs/a.log", "logs/b.log"}));

  const auto le16 = [](std::string& v, u32 x) {
    v.push_back(static_cast<char>(x & 0xFF));
    v.push_back(static_cast<char>((x >> 8) & 0xFF));
  };
  const auto le32 = [&](std::string& v, u32 x) {
    le16(v, x & 0xFFFF);
    le16(v, x >> 16);
  };
  const auto local = [&](std::string_view name, std::string_view data) {
    std::string v;
    le32(v, 0x0403'4B50);
    le16(v, 20);       // version needed
    le16(v, 1 << 11);  // UTF-8 names
    le16(v, 0);        // method = Store
    le16(v, 0);        // mod time
    le16(v, 33);       // mod date
    le32(v, crc32(0, bytes_of(data)));
    le32(v, static_cast<u32>(data.size()));
    le32(v, static_cast<u32>(data.size()));
    le16(v, static_cast<u32>(name.size()));
    le16(v, 0);  // extra len
    v += name;
    return v;
  };
  const auto central = [&](std::string_view name, std::string_view data, u32 offset) {
    std::string v;
    le32(v, 0x0201'4B50);
    le16(v, 20);       // version made by
    le16(v, 20);       // version needed
    le16(v, 1 << 11);  // UTF-8 names
    le16(v, 0);        // method = Store
    le16(v, 0);        // mod time
    le16(v, 33);       // mod date
    le32(v, crc32(0, bytes_of(data)));
    le32(v, static_cast<u32>(data.size()));
    le32(v, static_cast<u32>(data.size()));
    le16(v, static_cast<u32>(name.size()));
    le16(v, 0);  // extra len
    le16(v, 0);  // comment len
    le16(v, 0);  // disk start
    le16(v, 0);  // internal attrs
    le32(v, 0);  // external attrs
    le32(v, offset);
    v += name;
    return v;
  };
  std::string want;
  want += local("logs/a.log", "hi") + "hi";        // entry 1: 0 to 42
  want += local("logs/b.log", "there") + "there";  // entry 2: 42 to 87
  want += central("logs/a.log", "hi", 0);
  want += central("logs/b.log", "there", 42);
  le32(want, 0x0605'4B50);
  le16(want, 0);    // disk number
  le16(want, 0);    // start disk
  le16(want, 2);    // entries on disk
  le16(want, 2);    // total entries
  le32(want, 112);  // central directory size
  le32(want, 87);   // central directory offset
  le16(want, 0);    // comment len
  CHECK(get(archive->path) == want);
  CHECK(archive->bytes == want.size());
}

// larpcity-neo#4's tests, with the Rust's redaction: only the files the
// command is about are taken, each where it came from.
TEST(ziplogs_scoped_collection_and_redaction) {
  const Scratch scratch("larp-zip-scope-");
  const Path& root = scratch.dir;
  put(root / "logs" / "play.LOG", R"(C:\Users\Alice\game c:/USERS/aLiCe/cache D:\Profiles\Alice2\keep)");
  put(root / "bin" / "logs" / "play.LOG", "second log");
  put(root / "options.ini", "video=high");
  put(root / "controls.ini", "jump=A");
  put(root / "data" / "1234" / "crashes.log", "crash");
  put(root / "data" / "1234" / "settings.ini", "volume=80");
  put(root / "data" / "1234" / "saves" / "profile.dat", "private save");
  put(root / "logs" / "secrets.txt", "private");
  put(root / "game" / "game.log", "unrelated");
  put(root / "logs" / "nested" / "other.log", "unrelated");
  zl::Places places = places_of(root);
  places.controls = zl::controls_file(std::nullopt, root, places.bin_dir, nullptr);
  places.profile = R"(C:\Users\Alice)";
  const auto archive = zl::write(places);
  REQUIRE(archive.has_value());
  const auto entries = read_zip(archive->path);
  REQUIRE(entries.has_value());
  const std::vector<std::pair<std::string, std::string>> want = {
      {"logs/play.LOG", R"(C:\Users\<user>\game c:/USERS/<user>/cache D:\Profiles\Alice2\keep)"},
      {"bin/logs/play.LOG", "second log"},
      {"options.ini", "video=high"},
      {"controls.ini", "jump=A"},
      {"data/1234/crashes.log", "crash"},
      {"data/1234/settings.ini", "volume=80"},
  };
  CHECK(*entries == want);
  std::vector<std::string> names;
  for (const auto& entry : want) names.push_back(entry.first);
  CHECK(archive->names == names);
  CHECK(archive->bytes == fs::file_size(archive->path));
}

// The data folder is `Config`'s, and without `LARP_DATA_DIR` the one beside
// larp as well, each under its own name; a name that is not ASCII is UTF-8
// in both headers.
TEST(ziplogs_data_folders_and_unicode_file_names) {
  const Scratch scratch("larp-zip-data-");
  const Path& root = scratch.dir;
  put(root / "external" / "abcd" / "crashes.log", "override");
  put(root / "data" / "beside" / "crashes.log", "beside larp");
  put(root / "logs" / Path(u8"\u65E5\u672C\u8A9E.log"), "utf8");
  zl::Places places = places_of(root);
  places.data = zl::data_dirs(root / "external", true, root);
  auto archive = zl::write(places);
  REQUIRE(archive.has_value());
  auto entries = read_zip(archive->path);
  REQUIRE(entries.has_value());
  const std::vector<std::pair<std::string, std::string>> with_env = {
      {"logs/\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E.log", "utf8"}, {"data/abcd/crashes.log", "override"}};
  CHECK(*entries == with_env);
  CHECK(archive->path.filename() == "larp-logs-42.zip");

  // Without the variable: both, and the first archive is in neither.
  places.data = zl::data_dirs(root / "external", false, root);
  archive = zl::write(places);
  REQUIRE(archive.has_value());
  CHECK(archive->path.filename() == "larp-logs-42-1.zip");
  entries = read_zip(archive->path);
  REQUIRE(entries.has_value());
  const std::vector<std::pair<std::string, std::string>> without = {
      {"logs/\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E.log", "utf8"},
      {"data/abcd/crashes.log", "override"},
      {"data-beside-larp/beside/crashes.log", "beside larp"}};
  CHECK(*entries == without);
}

TEST(ziplogs_empty_archive_is_valid_and_beside_larp_without_a_logs_folder) {
  const Scratch scratch("larp-zip-empty-");
  const auto archive = zl::write(places_of(scratch.dir));
  REQUIRE(archive.has_value());
  CHECK(archive->path == scratch.dir / "larp-logs-42.zip");
  CHECK(archive->names.empty());
  CHECK(archive->bytes == 22);
  const auto entries = read_zip(archive->path);
  REQUIRE(entries.has_value());
  CHECK(entries->empty());
}

// ziplogs.rs `zip_path_uses_a_suffix_instead_of_replacing_an_existing_archive`,
// `unique_writer_skips_names_claimed_before_it_starts` and
// `write_zip_never_truncates_an_existing_archive`.
TEST(ziplogs_an_existing_archive_is_never_replaced) {
  const Scratch scratch("larp-zip-path-");
  put(scratch.dir / "larp-logs-42.zip", "keep this archive");
  put(scratch.dir / "larp-logs-42-1.zip", "keep this archive too");
  const auto archive = zl::write(places_of(scratch.dir));
  REQUIRE(archive.has_value());
  CHECK(archive->path.filename() == "larp-logs-42-2.zip");
  CHECK(get(scratch.dir / "larp-logs-42.zip") == "keep this archive");
  CHECK(get(scratch.dir / "larp-logs-42-1.zip") == "keep this archive too");
}

TEST(ziplogs_a_missing_folder_is_an_error_and_makes_nothing) {
  const Scratch scratch("larp-zip-missing-");
  const Path root = scratch.dir / "missing";
  const auto archive = zl::write(places_of(root));
  CHECK(!archive.has_value());
  CHECK(!fs::exists(root));
}

// ziplogs.rs `same_named_logs_keep_their_source_directories` and
// `a_utf16_play_log_is_included_and_redacted`.
TEST(ziplogs_a_utf16_play_log_is_included_and_redacted) {
  const Scratch scratch("larp-zip-utf16-");
  const Path& root = scratch.dir;
  put(root / "logs" / "play.log",
      utf16(u"INFO mods: C:\\Users\\Example Name\\Larp\\bin\\larp.exe\r\nERROR device removed\r\n", false));
  put(root / "bin" / "logs" / "play.log", "bin");
  const auto archive = zl::write(places_of(root));
  REQUIRE(archive.has_value());
  const auto entries = read_zip(archive->path);
  REQUIRE(entries.has_value());
  const std::vector<std::pair<std::string, std::string>> want = {
      {"logs/play.log", "INFO mods: C:\\Users\\<user>\\Larp\\bin\\larp.exe\r\nERROR device removed\r\n"},
      {"bin/logs/play.log", "bin"}};
  CHECK(*entries == want);
}

// A file that cannot be read is left out, and the rest is still zipped.
TEST(ziplogs_a_file_that_cannot_be_read_is_left_out) {
  const Scratch scratch("larp-zip-locked-");
  const Path& root = scratch.dir;
  put(root / "logs" / "a.log", "first");
  put(root / "logs" / "locked.log", "held by another program");
  put(root / "logs" / "z.log", "last");
  const Path locked = root / "logs" / "locked.log";
  // Open with no sharing: nobody else reads it.
  const HANDLE held =
      CreateFileW(locked.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  REQUIRE(held != INVALID_HANDLE_VALUE);
  const auto archive = zl::write(places_of(root));
  CloseHandle(held);
  REQUIRE(archive.has_value());
  const auto entries = read_zip(archive->path);
  REQUIRE(entries.has_value());
  const std::vector<std::pair<std::string, std::string>> want = {{"logs/a.log", "first"}, {"logs/z.log", "last"}};
  CHECK(*entries == want);
}

// A log much larger than a block, read while its lines are redacted: the
// entry's checksum and size are those of what was written.
TEST(ziplogs_a_large_log_is_redacted_line_by_line) {
  const Scratch scratch("larp-zip-large-");
  const Path& root = scratch.dir;
  std::string log;
  std::string want;
  for (int i = 0; log.size() < 600'000; ++i) {
    log += "frame " + std::to_string(i) + R"( cache C:\Users\Example Name\AppData\Local\larp-neo\cache\x.bin)" + "\r\n";
    want += "frame " + std::to_string(i) + R"( cache C:\Users\<user>\AppData\Local\larp-neo\cache\x.bin)" + "\r\n";
  }
  put(root / "logs" / "play.log", log);
  const auto archive = zl::write(places_of(root));
  REQUIRE(archive.has_value());
  const auto entries = read_zip(archive->path);
  REQUIRE(entries.has_value());
  REQUIRE(entries->size() == 1);
  CHECK(entries->front().second == want);
}

// ---- ziplogs.rs `place_tests`

// The controls file larp loads, in larp's order: `LARP_CONTROLS_INI`, beside
// the folder of `bin`, the title's data folder there, then `bin`.
TEST(ziplogs_the_controls_file_is_the_one_larp_reads) {
  const Scratch scratch("larp-ziplogs-controls-");
  const Path& root = scratch.dir;
  const Path bin = root / "bin";
  const Path title = root / "data" / "7952987A";
  fs::create_directories(bin);
  fs::create_directories(title);
  CHECK(zl::controls_file(std::nullopt, root, bin, nullptr) == std::nullopt);
  // The working folder comes last, as in the game's loader.
  const Path cwd = root / "cwd";
  put(cwd / "controls.ini", "w");
  CHECK(zl::controls_file(std::nullopt, root, bin, &cwd) == cwd / "controls.ini");
  put(bin / "controls.ini", "a");
  CHECK(zl::controls_file(std::nullopt, root, bin, nullptr) == bin / "controls.ini");
  CHECK(zl::controls_file(std::nullopt, root, bin, &cwd) == bin / "controls.ini");
  put(title / "controls.ini", "b");
  CHECK(zl::controls_file(std::nullopt, root, bin, nullptr) == title / "controls.ini");
  put(root / "controls.ini", "c");
  CHECK(zl::controls_file(std::nullopt, root, bin, nullptr) == root / "controls.ini");
  const Path elsewhere = root / "mine.ini";
  put(elsewhere, "d");
  const std::wstring given = L" " + elsewhere.native() + L" ";
  CHECK(zl::controls_file(given, root, bin, nullptr) == elsewhere);
  // A path given that is not there: larp goes on to its own places.
  const std::wstring missing = (root / "missing.ini").native();
  CHECK(zl::controls_file(missing, root, bin, nullptr) == root / "controls.ini");
  CHECK(zl::controls_file(L"  ", root, bin, nullptr) == root / "controls.ini");
  // The folder of the title's settings.ini comes after them all, as in the
  // game's loader: a file there is the one taken when no other place has one
  // (upstream larp #3593).
  const Path data = root / "user-data" / "7952987A";
  put(data / "controls.ini", "e");
  CHECK(zl::controls_file(std::nullopt, root, bin, nullptr, &data) == root / "controls.ini");
  for (const Path& p : {root / "controls.ini", title / "controls.ini", bin / "controls.ini"}) fs::remove(p);
  CHECK(zl::controls_file(std::nullopt, root, bin, nullptr, &data) == data / "controls.ini");
  CHECK(zl::controls_file(std::nullopt, root, bin, &cwd, &data) == cwd / "controls.ini");
}

// Without `LARP_DATA_DIR` larp keeps its data in the user's folder
// (`Config`): that one is taken, and the folder beside larp too, as the
// launchers use it. With the variable, that folder only.
// The controls file beside the title's settings.ini, in a data folder of its own (LARP_DATA_DIR): when no
// earlier place has one, it is the archive's controls.ini, with the same redaction as every other entry, and
// the settings.ini beside it is the data folder's entry as before.
TEST(ziplogs_the_controls_file_beside_the_settings_is_archived_and_redacted) {
  const Scratch scratch("larp-zip-controls-settings-");
  const Path& root = scratch.dir;
  const Path data = root / "user-data";
  const Path settings_dir = data / "7952987A";
  put(settings_dir / "controls.ini",
      "; from C:\\Users\\Alice\\Downloads\\layout.ini\r\nsprint = X\r\nwalk = G ; c:/users/ALICE/notes\r\n");
  put(settings_dir / "settings.ini", "volume=80 ; D:\\Profiles\\Alice\\settings\r\n");
  put(root / "logs" / "play.log", "log of C:\\Users\\Alice\\game");
  zl::Places places = places_of(root);
  places.data = zl::data_dirs(data, true, root);
  places.controls = zl::controls_file(std::nullopt, root, places.bin_dir, nullptr, &settings_dir);
  REQUIRE(places.controls.has_value());
  CHECK(*places.controls == settings_dir / "controls.ini");
  places.profile = R"(D:\Profiles\Alice)";
  const auto archive = zl::write(places);
  REQUIRE(archive.has_value());
  const auto entries = read_zip(archive->path);
  REQUIRE(entries.has_value());
  const std::vector<std::pair<std::string, std::string>> want = {
      {"logs/play.log", "log of C:\\Users\\<user>\\game"},
      {"controls.ini", "; from C:\\Users\\<user>\\Downloads\\layout.ini\r\nsprint = X\r\nwalk = G ; c:/users/<user>/notes\r\n"},
      {"data/7952987A/settings.ini", "volume=80 ; D:\\Profiles\\<user>\\settings\r\n"},
  };
  CHECK(*entries == want);
  // One controls.ini only, and the data folder's own controls.ini is not taken a second time.
  usize controls = 0;
  for (const auto& [name, text] : *entries) controls += name.ends_with("controls.ini") ? 1 : 0;
  CHECK(controls == 1);
  // A controls.ini of an earlier place comes before the settings folder's.
  put(root / "controls.ini", "jump = Space\r\n");
  CHECK(zl::controls_file(std::nullopt, root, places.bin_dir, nullptr, &settings_dir) == root / "controls.ini");
}

TEST(ziplogs_the_data_folders_are_the_ones_larp_writes) {
  const Path root = "L:/Larp";
  const Path user = "U:/AppData/Local/larp-neo/data";
  CHECK(zl::data_dirs(user, false, root) ==
        std::vector<zl::DataDir>({{"data", user}, {"data-beside-larp", root / "data"}}));
  const Path set = "D:/saves";
  CHECK(zl::data_dirs(set, true, root) == std::vector<zl::DataDir>({{"data", set}}));
  // The launchers point the variable beside larp: one folder, once.
  CHECK(zl::data_dirs(root / "data", false, root) == std::vector<zl::DataDir>({{"data", root / "data"}}));
  CHECK(zl::data_dirs(std::nullopt, false, root) == std::vector<zl::DataDir>({{"data", root / "data"}}));
}
