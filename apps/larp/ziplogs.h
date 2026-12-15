// `larp zip-logs` (port of apps/larp ziplogs.rs at 06c7b857): the latest logs
// and settings in one `.zip`, with the user's own profile path and the common
// profile paths redacted in every entry.
//
// The redaction (`sanitize_text`, `redact_profile`, `redact`) and the decoding
// (`decode_text`) are the Rust's, text for text. What differs is how a file
// gets there: the Rust reads every file whole and keeps every entry until the
// archive is written; here a file is read in blocks, decoded and redacted a
// run of lines at a time and written as it goes (`Redactor`), so the memory
// taken does not grow with a log's size. The entry's checksum and size are
// put into its header once it is written.
//
// The archive's layout is the Rust's (stored entries, UTF-8 names) except for
// the entries' date, which is 1 January 1980 (the format's earliest, as
// larpcity-neo#4 writes it) where the Rust leaves the field zero, a date some
// readers call invalid.
#pragma once

#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/platform.h"

namespace larp::app::ziplogs {

// ---- the text (all UTF-8)

// `input` with the folder below `Users` or `home` of every absolute path
// replaced by `<user>`: any drive, either separator, separators doubled as an
// escaped path has them.
[[nodiscard]] std::string sanitize_text(std::string_view input);
// `input` with the last component of the user's own profile folder
// (`profile`, as `USERPROFILE` gives it) replaced by `<user>` wherever the
// folder's whole path is written: in any case, with either separator, and
// with separators doubled. A letter's case is Windows' (the invariant
// locale's), and a letter or digit is what Windows calls one; outside the
// basic plane a character is neither.
[[nodiscard]] std::string redact_profile(std::string_view input, std::string_view profile);
// Every redaction of a text entry: `redact_profile` where there is a profile
// folder to go by, then `sanitize_text`.
[[nodiscard]] std::string redact(std::string_view input, std::optional<std::string_view> profile);

// The text of a log or settings file whatever its encoding: UTF-16 by its
// byte order mark (LE or BE), UTF-8 without its mark, and anything else as
// UTF-8 with the bytes that are not UTF-8 replaced (U+FFFD for each longest
// part of a sequence). A UTF-16 file cut off after an odd byte ends in
// U+FFFD for it. `feed` takes the file in pieces of any size.
class Decoder {
 public:
  void feed(std::span<const u8> bytes, std::string& out);
  void finish(std::string& out);

 private:
  enum class Mode : u8 { Unknown, Utf8, Utf16Le, Utf16Be };
  void utf8(std::span<const u8> bytes, std::string& out);
  void utf16(std::span<const u8> bytes, std::string& out);
  void unit(u16 word, std::string& out);

  Mode mode_ = Mode::Unknown;
  // Unknown: the file's first bytes, until there are enough to tell.
  u8 head_[3] = {};
  u8 head_len_ = 0;
  // UTF-8: a sequence begun (the continuation bytes still needed, the range
  // the next one must be in, the code point so far).
  u8 needed_ = 0;
  u8 lower_ = 0x80;
  u8 upper_ = 0xBF;
  char32_t point_ = 0;
  // UTF-16: half a word, and a high surrogate waiting for its low one.
  bool has_byte_ = false;
  u8 byte_ = 0;
  u16 high_ = 0;
};
[[nodiscard]] std::string decode_text(std::span<const u8> bytes);

// A file's bytes in, its decoded and redacted text out, a run of whole lines
// at a time: no redaction spans a line's end, so the text is the same as
// `redact(decode_text(file), profile)`. A line longer than `line_cap` bytes
// is cut where no redaction can span either (after a quote, a tab, a
// carriage return or a NUL), and with none of those, at a space or at the
// cap itself: only there can a name be left in two parts.
class Redactor {
 public:
  static constexpr usize kLineCap = usize{1} << 20;
  // A `profile` that cannot name a folder (a quote or a control character in
  // it) is not gone by.
  explicit Redactor(std::optional<std::string_view> profile, usize line_cap = kLineCap);
  // What is ready is appended to `out`.
  void feed(std::span<const u8> bytes, std::string& out);
  void finish(std::string& out);

 private:
  void drain(std::string& out, bool all);

  Decoder decoder_;
  std::optional<std::string> profile_;
  std::string pending_;
  usize cap_;
};

// ---- the archive

// What a classic (32-bit) zip can hold, entry by entry: `add` refuses the
// entry that no longer fits (a name over 65,535 bytes, more than 65,535
// entries, a size or a running offset past 4 GiB, a central directory past
// 4 GiB) instead of writing fields that wrapped.
struct ZipSizes {
  u64 entries = 0;
  u64 offset = 0;
  u64 central = 0;
  [[nodiscard]] std::expected<void, std::string> add(std::string_view name, u64 len);
};
[[nodiscard]] std::expected<void, std::string> validate_zip_sizes(
    std::span<const std::pair<std::string_view, u64>> entries);

// ---- the places

// The controls file larp reads, the first of its places that is a file:
// `LARP_CONTROLS_INI` (`explicit_path`, trimmed), `<root>\controls.ini`,
// `<root>\data\7952987A\controls.ini`, `<bin>\controls.ini`, the working
// folder's (`cwd`), then the folder of the title's `settings.ini`
// (`settings_dir`: `<data>\7952987A` of the data folder larp uses), as the
// game's loader tries them (upstream larp #3593).
[[nodiscard]] std::optional<Path> controls_file(std::optional<std::wstring_view> explicit_path, const Path& root,
                                                const Path& bin_dir, const Path* cwd,
                                                const Path* settings_dir = nullptr);

// A data folder to take each title's `crashes.log` and `settings.ini` from,
// with the folder name it gets in the zip.
struct DataDir {
  std::string_view prefix;
  Path dir;
  friend bool operator==(const DataDir&, const DataDir&) = default;
};
// The one larp uses (`configured`, `Config`'s: `LARP_DATA_DIR`, else the
// user's folder, `%LOCALAPPDATA%\larp-neo\data` in this edition) as `data`,
// and without the variable (`env_set`) the folder beside larp as well
// (`data-beside-larp`), which the launchers point the variable at.
[[nodiscard]] std::vector<DataDir> data_dirs(std::optional<Path> configured, bool env_set, const Path& root);

// ---- the command

struct Places {
  // The folder above the executable's, and the executable's.
  Path root;
  Path bin_dir;
  std::optional<Path> controls;
  std::vector<DataDir> data;
  // `USERPROFILE`, UTF-8.
  std::optional<std::string> profile;
  // Seconds since 1970, for the archive's name.
  u64 stamp = 0;
};
struct Archive {
  Path path;
  // The entries, in the archive's order.
  std::vector<std::string> names;
  u64 bytes = 0;
};
// Writes `larp-logs-<stamp>.zip` (`-1`, `-2`.. when that name is taken; an
// archive is never replaced) into `<root>\logs`, else `<root>`. A file that
// cannot be read is left out. On an error nothing is left behind.
[[nodiscard]] std::expected<Archive, std::string> write(const Places& places);

// `larp zip-logs`: the process' own places, the archive, and what it says.
// The exit code.
[[nodiscard]] int run();

}  // namespace larp::app::ziplogs
