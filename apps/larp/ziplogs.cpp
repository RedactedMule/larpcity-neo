#include "ziplogs.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <system_error>

#include <windows.h>

#include "larp/core/config.h"
#include "larp/core/crc32.h"

namespace larp::app::ziplogs {

namespace {

// ---------------------------------------------------------------------------
// Characters.
// ---------------------------------------------------------------------------

constexpr char32_t kReplacement = 0xFFFD;
constexpr std::string_view kUser = "<user>";

struct Char {
  char32_t c;
  usize len;
};

// The character at `at`. The text is UTF-8 (`Decoder` makes it so); a byte
// that is not is a character of its own.
Char char_at(std::string_view s, usize at) noexcept {
  const u8 b = static_cast<u8>(s[at]);
  if (b < 0x80) return {b, 1};
  const usize len = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1;
  if (len == 1 || at + len > s.size()) return {kReplacement, 1};
  char32_t c = b & (0xFFu >> (len + 1));
  for (usize k = 1; k < len; ++k) {
    const u8 next = static_cast<u8>(s[at + k]);
    if ((next & 0xC0) != 0x80) return {kReplacement, 1};
    c = (c << 6) | (next & 0x3F);
  }
  return {c, len};
}

// The character that ends where `at` is (`at` is not 0).
char32_t char_before(std::string_view s, usize at) noexcept {
  usize start = at - 1;
  while (start > 0 && at - start < 4 && (static_cast<u8>(s[start]) & 0xC0) == 0x80) --start;
  const Char found = char_at(s, start);
  return start + found.len == at ? found.c : kReplacement;
}

void append(std::string& out, char32_t c) {
  if (c < 0x80) {
    out.push_back(static_cast<char>(c));
  } else if (c < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (c >> 6)));
    out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
  } else if (c < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (c >> 12)));
    out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (c >> 18)));
    out.push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
  }
}

// A letter or a digit (the Rust's `char::is_alphanumeric`), as Windows
// classes the basic plane; nothing above it is one.
bool is_alphanumeric(char32_t c) noexcept {
  if (c < 0x80) return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  if (c > 0xFFFF) return false;
  const wchar_t unit = static_cast<wchar_t>(c);
  WORD type = 0;
  if (GetStringTypeW(CT_CTYPE1, &unit, 1, &type) == 0) return false;
  return (type & (C1_ALPHA | C1_DIGIT)) != 0;
}

// The Rust's `char::is_whitespace` (Unicode's White_Space).
bool is_whitespace(char32_t c) noexcept {
  return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// `c` in lower case, one character for one (the invariant locale's).
char32_t lower(char32_t c) noexcept {
  if (c < 0x80) return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c;
  if (c > 0xFFFF) return c;
  const wchar_t unit = static_cast<wchar_t>(c);
  wchar_t mapped = unit;
  if (LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_LOWERCASE, &unit, 1, &mapped, 1, nullptr, nullptr, 0) != 1)
    return c;
  return mapped;
}

constexpr bool is_sep(char c) noexcept { return c == '/' || c == '\\'; }

// Where the separators at `at` end.
usize skip_seps(std::string_view s, usize at) noexcept {
  while (at < s.size() && is_sep(s[at])) ++at;
  return at;
}

bool equals_ignore_ascii_case(std::string_view a, std::string_view b) noexcept {
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
           return lower(static_cast<u8>(x)) == lower(static_cast<u8>(y));
         });
}

// ---------------------------------------------------------------------------
// redact_profile's parts.
// ---------------------------------------------------------------------------

// The components of a profile folder's path (`D:\Profiles\Alice` gives `D:`,
// `Profiles`, `Alice`), each in lower case; empty for a path with no folder
// above its last component, where there is nothing to tell the profile's name
// from any other word.
std::vector<std::u32string> profile_components(std::string_view profile) {
  std::vector<std::u32string> parts;
  std::u32string part;
  for (usize at = 0; at <= profile.size();) {
    if (at == profile.size() || is_sep(profile[at])) {
      if (!part.empty()) parts.push_back(std::move(part));
      part.clear();
      ++at;
      continue;
    }
    const Char found = char_at(profile, at);
    part.push_back(lower(found.c));
    at += found.len;
  }
  if (parts.size() < 2) parts.clear();
  return parts;
}

// Where `component` ends in `text` from `at` on if the text has it there,
// compared without regard to case.
std::optional<usize> component_end(std::string_view text, usize at, std::u32string_view component) noexcept {
  for (const char32_t wanted : component) {
    if (at >= text.size()) return std::nullopt;
    const Char found = char_at(text, at);
    if (lower(found.c) != wanted) return std::nullopt;
    at += found.len;
  }
  return at;
}

// Whether a path component can end at `at`: at the end of the text, at a
// separator, or at a character that closes a path in a log line. A letter, a
// digit or another character of a name means a longer name that only starts
// alike (`Alice2`, `Alice.bak`), which is not the profile's.
bool ends_component(std::string_view text, usize at) noexcept {
  if (at >= text.size()) return true;
  const Char first = char_at(text, at);
  if (first.c == '.') {
    const usize next = at + first.len;
    return next >= text.size() || is_whitespace(char_at(text, next).c);
  }
  if (is_whitespace(first.c)) return true;
  switch (first.c) {
    case '/':
    case '\\':
    case '"':
    case '\'':
    case '\0':
    case ':':
    case ',':
    case ';':
    case ')':
    case ']':
    case '}':
    case '<':
    case '>':
    case '|':
    case '?':
    case '*': return true;
    default: return false;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// The redaction.
// ---------------------------------------------------------------------------

// Wine's Windows user can differ from the host account. Match the profile
// directory itself, including mixed separators and escaped log paths.
std::string sanitize_text(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  usize copied = 0;
  for (usize i = 0; i < input.size(); ++i) {
    if (!is_sep(input[i]) || i < copied) continue;
    // Only absolute paths. Leave ordinary asset folders like data/users/ intact.
    if (i > 0) {
      const char32_t before = char_before(input, i);
      if (is_alphanumeric(before) || before == '_' || before == '-' || before == '.' || before == '/' ||
          before == '\\')
        continue;
    }
    const std::string_view head = input.substr(0, i);
    if (input.substr(i).starts_with("//") && (head.ends_with("http:") || head.ends_with("https:"))) continue;
    const usize root_at = skip_seps(input, i);
    const usize root_end = input.find_first_of("/\\", root_at);
    if (root_end == std::string_view::npos) continue;
    const std::string_view root = input.substr(root_at, root_end - root_at);
    if (!equals_ignore_ascii_case(root, "Users") && !equals_ignore_ascii_case(root, "home")) continue;
    const usize start = skip_seps(input, root_end);
    const std::string_view rest = input.substr(start);
    std::string_view user = rest.substr(0, rest.find_first_of(std::string_view("/\\\"\r\n\t\0", 7)));
    // Preserve a trailing diagnostic. A space alone can be part of the name.
    if (const usize colon = user.find(": "); colon != std::string_view::npos) user = user.substr(0, colon);
    if (user.empty() || user == "." || user == ".." || user == kUser) continue;
    out.append(input, copied, start - copied);
    out.append(kUser);
    copied = start + user.size();
  }
  out.append(input, copied);
  return out;
}

std::string redact_profile(std::string_view input, std::string_view profile) {
  const std::vector<std::u32string> parts = profile_components(profile);
  if (parts.empty()) return std::string(input);
  const char32_t first = parts.front().front();
  std::string out;
  out.reserve(input.size());
  usize copied = 0;
  for (usize start = 0; start < input.size();) {
    const Char here = char_at(input, start);
    const usize next = start + here.len;
    // Not where the path's first character is not; not in the middle of what
    // was replaced; not in the middle of a longer word (`XD:\Profiles\Alice`).
    if (lower(here.c) != first || start < copied || (start > 0 && is_alphanumeric(char_before(input, start)))) {
      start = next;
      continue;
    }
    usize at = start;
    usize name = start;
    bool matched = true;
    for (usize i = 0; i < parts.size(); ++i) {
      if (i > 0) {
        const usize after = skip_seps(input, at);
        if (after == at) {
          matched = false;
          break;
        }
        at = after;
      }
      name = at;
      const std::optional<usize> end = component_end(input, at, parts[i]);
      if (!end) {
        matched = false;
        break;
      }
      at = *end;
    }
    if (matched && ends_component(input, at)) {
      out.append(input, copied, name - copied);
      out.append(kUser);
      copied = at;
    }
    start = next;
  }
  out.append(input, copied);
  return out;
}

std::string redact(std::string_view input, std::optional<std::string_view> profile) {
  if (profile) return sanitize_text(redact_profile(input, *profile));
  return sanitize_text(input);
}

// ---------------------------------------------------------------------------
// The decoding.
// ---------------------------------------------------------------------------

void Decoder::feed(std::span<const u8> bytes, std::string& out) {
  if (mode_ == Mode::Unknown) {
    while (head_len_ < sizeof head_ && !bytes.empty()) {
      head_[head_len_++] = bytes.front();
      bytes = bytes.subspan(1);
    }
    // `finish` tells a file shorter than that.
    if (head_len_ < sizeof head_) return;
    usize skip = 0;
    if (head_[0] == 0xFF && head_[1] == 0xFE) {
      mode_ = Mode::Utf16Le;
      skip = 2;
    } else if (head_[0] == 0xFE && head_[1] == 0xFF) {
      mode_ = Mode::Utf16Be;
      skip = 2;
    } else {
      mode_ = Mode::Utf8;
      if (head_[0] == 0xEF && head_[1] == 0xBB && head_[2] == 0xBF) skip = 3;
    }
    const std::span<const u8> head(head_ + skip, head_len_ - skip);
    head_len_ = 0;
    if (mode_ == Mode::Utf8) utf8(head, out);
    else utf16(head, out);
  }
  if (mode_ == Mode::Utf8) utf8(bytes, out);
  else utf16(bytes, out);
}

void Decoder::finish(std::string& out) {
  if (mode_ == Mode::Unknown) {
    // Fewer than three bytes in all: a mark of two, or UTF-8.
    usize skip = 0;
    mode_ = Mode::Utf8;
    if (head_len_ == 2 && head_[0] == 0xFF && head_[1] == 0xFE) {
      mode_ = Mode::Utf16Le;
      skip = 2;
    } else if (head_len_ == 2 && head_[0] == 0xFE && head_[1] == 0xFF) {
      mode_ = Mode::Utf16Be;
      skip = 2;
    }
    const std::span<const u8> head(head_ + skip, head_len_ - skip);
    head_len_ = 0;
    if (mode_ == Mode::Utf8) utf8(head, out);
    else utf16(head, out);
  }
  if (mode_ == Mode::Utf8) {
    if (needed_ != 0) append(out, kReplacement);
    needed_ = 0;
    lower_ = 0x80;
    upper_ = 0xBF;
    return;
  }
  if (high_ != 0) append(out, kReplacement);
  high_ = 0;
  if (has_byte_) append(out, kReplacement);
  has_byte_ = false;
}

// UTF-8 with what is not replaced as the Rust's `String::from_utf8_lossy`
// replaces it: one U+FFFD for each longest part of a sequence that could
// still have been one.
void Decoder::utf8(std::span<const u8> bytes, std::string& out) {
  for (usize i = 0; i < bytes.size();) {
    const u8 b = bytes[i];
    if (needed_ == 0) {
      if (b < 0x80) {
        usize end = i + 1;
        while (end < bytes.size() && bytes[end] < 0x80) ++end;
        out.append(reinterpret_cast<const char*>(bytes.data()) + i, end - i);
        i = end;
        continue;
      }
      ++i;
      if (b >= 0xC2 && b <= 0xDF) {
        needed_ = 1;
        point_ = b & 0x1Fu;
      } else if (b >= 0xE0 && b <= 0xEF) {
        needed_ = 2;
        point_ = b & 0x0Fu;
        if (b == 0xE0) lower_ = 0xA0;
        if (b == 0xED) upper_ = 0x9F;
      } else if (b >= 0xF0 && b <= 0xF4) {
        needed_ = 3;
        point_ = b & 0x07u;
        if (b == 0xF0) lower_ = 0x90;
        if (b == 0xF4) upper_ = 0x8F;
      } else {
        append(out, kReplacement);
      }
      continue;
    }
    if (b < lower_ || b > upper_) {
      // The sequence ends here unfinished; this byte is looked at again.
      needed_ = 0;
      lower_ = 0x80;
      upper_ = 0xBF;
      append(out, kReplacement);
      continue;
    }
    lower_ = 0x80;
    upper_ = 0xBF;
    point_ = (point_ << 6) | (b & 0x3Fu);
    ++i;
    if (--needed_ == 0) append(out, point_);
  }
}

void Decoder::utf16(std::span<const u8> bytes, std::string& out) {
  for (const u8 b : bytes) {
    if (!has_byte_) {
      byte_ = b;
      has_byte_ = true;
      continue;
    }
    has_byte_ = false;
    unit(mode_ == Mode::Utf16Le ? static_cast<u16>(byte_ | (b << 8)) : static_cast<u16>((byte_ << 8) | b), out);
  }
}

void Decoder::unit(u16 word, std::string& out) {
  const bool low = word >= 0xDC00 && word <= 0xDFFF;
  if (high_ != 0) {
    const u16 high = high_;
    high_ = 0;
    if (low) {
      append(out, 0x10000 + ((char32_t{high} - 0xD800) << 10) + (char32_t{word} - 0xDC00));
      return;
    }
    // A high surrogate alone; this word is a character of its own.
    append(out, kReplacement);
  }
  if (word >= 0xD800 && word <= 0xDBFF) {
    high_ = word;
  } else if (low) {
    append(out, kReplacement);
  } else {
    append(out, word);
  }
}

std::string decode_text(std::span<const u8> bytes) {
  Decoder decoder;
  std::string out;
  out.reserve(bytes.size());
  decoder.feed(bytes, out);
  decoder.finish(out);
  return out;
}

// ---------------------------------------------------------------------------
// The redaction of a file in pieces.
// ---------------------------------------------------------------------------

namespace {

// Where a line longer than `cap` is cut: after the last character before the
// cap that no redaction spans (one that ends a name in `sanitize_text` and is
// in no folder's name), else after its last space, else at the cap, between
// two characters.
usize long_line_cut(std::string_view text, usize cap) noexcept {
  const std::string_view head = text.substr(0, cap);
  if (const usize at = head.find_last_of(std::string_view("\"\t\r\0", 4)); at != std::string_view::npos)
    return at + 1;
  if (const usize at = head.rfind(' '); at != std::string_view::npos) return at + 1;
  usize cut = cap;
  while (cut > 1 && (static_cast<u8>(text[cut]) & 0xC0) == 0x80) --cut;
  return cut;
}

}  // namespace

Redactor::Redactor(std::optional<std::string_view> profile, usize line_cap) : cap_(std::max<usize>(line_cap, 8)) {
  // The cuts above assume a folder's name has none of these, as Windows has it.
  if (profile && std::none_of(profile->begin(), profile->end(),
                              [](char c) { return static_cast<u8>(c) < 0x20 || c == '"'; }))
    profile_ = std::string(*profile);
}

void Redactor::feed(std::span<const u8> bytes, std::string& out) {
  decoder_.feed(bytes, pending_);
  drain(out, false);
}

void Redactor::finish(std::string& out) {
  decoder_.finish(pending_);
  drain(out, true);
}

void Redactor::drain(std::string& out, bool all) {
  const std::optional<std::string_view> profile = profile_ ? std::optional<std::string_view>(*profile_) : std::nullopt;
  for (;;) {
    usize cut = pending_.size();
    if (!all) {
      if (const usize line = pending_.rfind('\n'); line != std::string::npos) cut = line + 1;
      else if (pending_.size() <= cap_) return;
      else cut = long_line_cut(pending_, cap_);
    }
    if (cut == 0) return;
    out += redact(std::string_view(pending_).substr(0, cut), profile);
    pending_.erase(0, cut);
    if (all) return;
  }
}

// ---------------------------------------------------------------------------
// The archive.
// ---------------------------------------------------------------------------

namespace {

constexpr u64 kU16Max = 0xFFFF;
constexpr u64 kU32Max = 0xFFFF'FFFF;
constexpr u64 kLocalHeader = 30;
constexpr u64 kCentralHeader = 46;

std::string too_many_entries(u64 count) {
  return "zip has " + std::to_string(count) + " entries, more than the u16::MAX (65535) a classic zip can hold";
}

std::string utf8(const Path& path) {
  const std::u8string text = path.u8string();
  return std::string(text.begin(), text.end());
}

constexpr u64 add_saturating(u64 a, u64 b) noexcept { return a > ~u64{0} - b ? ~u64{0} : a + b; }

}  // namespace

std::expected<void, std::string> ZipSizes::add(std::string_view name, u64 len) {
  // The end record's entry counts are 16-bit fields.
  if (entries + 1 > kU16Max) return std::unexpected(too_many_entries(entries + 1));
  const u64 name_len = name.size();
  // The local and central headers write the name length as 16 bits.
  if (name_len > kU16Max)
    return std::unexpected("zip entry \"" + std::string(name.substr(0, 64)) + "\" has a name of " +
                           std::to_string(name_len) + " bytes, longer than u16::MAX (65535)");
  // Local header + name + data, the bytes this entry adds.
  const u64 after = add_saturating(offset, add_saturating(kLocalHeader + name_len, len));
  if (len > kU32Max || after > kU32Max)
    return std::unexpected("zip entry \"" + std::string(name) + "\" does not fit in a 32-bit zip (size " +
                           std::to_string(len) + " bytes, running offset " + std::to_string(after) + ")");
  // The end record's central-directory size is a 32-bit field.
  const u64 directory = central + kCentralHeader + name_len;
  if (directory > kU32Max)
    return std::unexpected("zip central directory would be " + std::to_string(directory) +
                           " bytes, larger than u32::MAX (4294967295)");
  ++entries;
  offset = after;
  central = directory;
  return {};
}

std::expected<void, std::string> validate_zip_sizes(std::span<const std::pair<std::string_view, u64>> entries) {
  if (entries.size() > kU16Max) return std::unexpected(too_many_entries(entries.size()));
  ZipSizes sizes;
  for (const auto& [name, len] : entries)
    if (auto ok = sizes.add(name, len); !ok) return ok;
  return {};
}

namespace {

void put16(std::vector<u8>& out, u32 value) {
  out.push_back(static_cast<u8>(value));
  out.push_back(static_cast<u8>(value >> 8));
}
void put32(std::vector<u8>& out, u32 value) {
  put16(out, value & 0xFFFF);
  put16(out, value >> 16);
}

constexpr u32 kVersion = 20;
// Bit 11: the names are UTF-8.
constexpr u32 kUtf8Names = 1u << 11;
// 1 January 1980, the earliest date the format has.
constexpr u32 kDate = 33;
// Where the checksum and the two sizes are in a local header.
constexpr u64 kLocalChecksumAt = 14;
constexpr usize kBlock = usize{64} << 10;

// A stored (uncompressed) zip being written. Entries are written as their
// text comes; an entry's checksum and sizes go into its header at its end.
class Zip {
 public:
  Zip() = default;
  Zip(const Zip&) = delete;
  Zip& operator=(const Zip&) = delete;
  ~Zip() { discard(); }

  // Makes the archive in `dir` under the first of its names that is free;
  // the file is made only if there is none of that name, so an archive is
  // never replaced, whoever else makes one at the same moment.
  [[nodiscard]] std::expected<void, std::string> create(const Path& dir, u64 stamp) {
    for (u64 suffix = 0;; ++suffix) {
      std::string name = "larp-logs-" + std::to_string(stamp);
      if (suffix != 0) name += "-" + std::to_string(suffix);
      name += ".zip";
      path_ = dir / name;
      file_ = CreateFileW(path_.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL,
                          nullptr);
      if (file_ != INVALID_HANDLE_VALUE) break;
      const DWORD error = GetLastError();
      if (error != ERROR_FILE_EXISTS && error != ERROR_ALREADY_EXISTS)
        return std::unexpected("creating " + utf8(path_) + ": error " + std::to_string(error));
    }
    buffer_.reserve(kBlock);
    return {};
  }

  // The file at `source` as the entry `name`, decoded and redacted. False
  // when the file cannot be read: it is left out. An error is the archive's.
  [[nodiscard]] std::expected<bool, std::string> add_text(const std::string& name, const Path& source,
                                                         const std::optional<std::string>& profile) {
    const HANDLE in = CreateFileW(source.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (in == INVALID_HANDLE_VALUE) return false;
    auto added = add_from(name, in, profile);
    CloseHandle(in);
    return added;
  }

  // The central directory and the end record; the archive is then whole.
  [[nodiscard]] std::expected<Archive, std::string> finish() {
    const u64 directory_at = written_;
    write(central_);
    std::vector<u8> end;
    put32(end, 0x0605'4B50);
    put16(end, 0);  // this disk
    put16(end, 0);  // the directory's disk
    put16(end, static_cast<u32>(sizes_.entries));
    put16(end, static_cast<u32>(sizes_.entries));
    put32(end, static_cast<u32>(central_.size()));
    put32(end, static_cast<u32>(directory_at));
    put16(end, 0);  // comment
    write(end);
    flush();
    if (failed_ != 0) return std::unexpected(write_error());
    CloseHandle(file_);
    file_ = INVALID_HANDLE_VALUE;
    return Archive{std::move(path_), std::move(names_), written_};
  }

 private:
  // An archive not finished is not left behind.
  void discard() noexcept {
    if (file_ == INVALID_HANDLE_VALUE) return;
    CloseHandle(file_);
    file_ = INVALID_HANDLE_VALUE;
    DeleteFileW(path_.c_str());
  }

  std::string write_error() const { return "writing " + utf8(path_) + ": error " + std::to_string(failed_); }

  void flush() {
    usize done = 0;
    while (failed_ == 0 && done < buffer_.size()) {
      DWORD n = 0;
      if (WriteFile(file_, buffer_.data() + done, static_cast<DWORD>(buffer_.size() - done), &n, nullptr) == 0)
        failed_ = GetLastError();
      done += n;
    }
    buffer_.clear();
  }

  void write(std::span<const u8> bytes) {
    written_ += bytes.size();
    while (!bytes.empty()) {
      const usize room = kBlock - buffer_.size();
      const usize n = std::min(room, bytes.size());
      buffer_.insert(buffer_.end(), bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(n));
      bytes = bytes.subspan(n);
      if (buffer_.size() == kBlock) flush();
    }
  }

  void seek(u64 to) {
    LARGE_INTEGER at;
    at.QuadPart = static_cast<LONGLONG>(to);
    if (failed_ == 0 && SetFilePointerEx(file_, at, nullptr, FILE_BEGIN) == 0) failed_ = GetLastError();
  }

  std::expected<bool, std::string> add_from(const std::string& name, HANDLE in,
                                           const std::optional<std::string>& profile) {
    // The name and the count, before anything of the entry is written.
    {
      ZipSizes probe = sizes_;
      if (auto ok = probe.add(name, 0); !ok) return std::unexpected(ok.error());
    }
    const u64 header_at = written_;
    std::vector<u8> header;
    header.reserve(kLocalHeader + name.size());
    put32(header, 0x0403'4B50);
    put16(header, kVersion);
    put16(header, kUtf8Names);
    put16(header, 0);  // stored
    put16(header, 0);  // time
    put16(header, kDate);
    put32(header, 0);  // checksum, at the entry's end
    put32(header, 0);  // size
    put32(header, 0);  // size
    put16(header, static_cast<u32>(name.size()));
    put16(header, 0);  // extra
    header.insert(header.end(), name.begin(), name.end());
    write(header);

    Redactor redactor(profile ? std::optional<std::string_view>(*profile) : std::nullopt);
    std::array<u8, kBlock>& block = block_;
    std::string text;
    u32 crc = 0;
    u64 size = 0;
    const auto take = [&]() -> std::expected<void, std::string> {
      crc = crc32(crc, std::span<const u8>(reinterpret_cast<const u8*>(text.data()), text.size()));
      size += text.size();
      // Past what a 32-bit zip holds: not a byte more is written.
      ZipSizes probe = sizes_;
      if (auto ok = probe.add(name, size); !ok) return ok;
      write(std::span<const u8>(reinterpret_cast<const u8*>(text.data()), text.size()));
      text.clear();
      return {};
    };
    for (;;) {
      DWORD n = 0;
      if (ReadFile(in, block.data(), static_cast<DWORD>(block.size()), &n, nullptr) == 0) {
        // Read in part only: the entry is taken out again.
        flush();
        seek(header_at);
        if (failed_ == 0 && SetEndOfFile(file_) == 0) failed_ = GetLastError();
        written_ = header_at;
        if (failed_ != 0) return std::unexpected(write_error());
        return false;
      }
      if (n == 0) break;
      redactor.feed(std::span<const u8>(block.data(), n), text);
      if (auto ok = take(); !ok) return std::unexpected(ok.error());
    }
    redactor.finish(text);
    if (auto ok = take(); !ok) return std::unexpected(ok.error());
    if (auto ok = sizes_.add(name, size); !ok) return std::unexpected(ok.error());

    std::vector<u8> sums;
    put32(sums, crc);
    put32(sums, static_cast<u32>(size));
    put32(sums, static_cast<u32>(size));
    flush();
    seek(header_at + kLocalChecksumAt);
    buffer_ = sums;
    flush();
    seek(written_);
    if (failed_ != 0) return std::unexpected(write_error());

    put32(central_, 0x0201'4B50);
    put16(central_, kVersion);  // made by
    put16(central_, kVersion);  // needed
    put16(central_, kUtf8Names);
    put16(central_, 0);  // stored
    put16(central_, 0);  // time
    put16(central_, kDate);
    put32(central_, crc);
    put32(central_, static_cast<u32>(size));
    put32(central_, static_cast<u32>(size));
    put16(central_, static_cast<u32>(name.size()));
    put16(central_, 0);  // extra
    put16(central_, 0);  // comment
    put16(central_, 0);  // disk
    put16(central_, 0);  // internal attributes
    put32(central_, 0);  // external attributes
    put32(central_, static_cast<u32>(header_at));
    central_.insert(central_.end(), name.begin(), name.end());
    names_.push_back(name);
    return true;
  }

  HANDLE file_ = INVALID_HANDLE_VALUE;
  Path path_;
  DWORD failed_ = 0;
  // What is not in the file yet, and the bytes written with it.
  std::vector<u8> buffer_;
  u64 written_ = 0;
  std::array<u8, kBlock> block_{};
  std::vector<u8> central_;
  ZipSizes sizes_;
  std::vector<std::string> names_;
};

// ---------------------------------------------------------------------------
// The places.
// ---------------------------------------------------------------------------

bool is_file(const Path& path) {
  std::error_code ec;
  return std::filesystem::is_regular_file(path, ec);
}

bool is_dir(const Path& path) {
  std::error_code ec;
  return std::filesystem::is_directory(path, ec);
}

// What is in `dir`, by name; nothing for a folder that cannot be read.
std::vector<Path> children(const Path& dir) {
  std::vector<Path> out;
  std::error_code ec;
  for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
    out.push_back(it->path());
  std::sort(out.begin(), out.end());
  return out;
}

bool is_log(const Path& path) {
  const std::wstring extension = path.extension().native();
  constexpr std::wstring_view kLog = L".log";
  return extension.size() == kLog.size() &&
         std::equal(extension.begin(), extension.end(), kLog.begin(),
                    [](wchar_t a, wchar_t b) { return (a >= L'A' && a <= L'Z' ? a + (L'a' - L'A') : a) == b; });
}

}  // namespace

std::optional<Path> controls_file(std::optional<std::wstring_view> explicit_path, const Path& root,
                                  const Path& bin_dir, const Path* cwd, const Path* settings_dir) {
  std::vector<Path> places;
  if (explicit_path) {
    std::wstring_view given = *explicit_path;
    const auto blank = [](wchar_t c) { return c == L' ' || (c >= L'\t' && c <= L'\r'); };
    while (!given.empty() && blank(given.front())) given.remove_prefix(1);
    while (!given.empty() && blank(given.back())) given.remove_suffix(1);
    if (!given.empty()) places.emplace_back(given);
  }
  places.push_back(root / L"controls.ini");
  places.push_back(root / L"data" / L"7952987A" / L"controls.ini");
  places.push_back(bin_dir / L"controls.ini");
  if (cwd != nullptr) places.push_back(*cwd / L"controls.ini");
  if (settings_dir != nullptr) places.push_back(*settings_dir / L"controls.ini");
  for (Path& place : places)
    if (is_file(place)) return std::move(place);
  return std::nullopt;
}

std::vector<DataDir> data_dirs(std::optional<Path> configured, bool env_set, const Path& root) {
  Path beside = root / L"data";
  if (!configured) return {DataDir{"data", std::move(beside)}};
  if (env_set || *configured == beside) return {DataDir{"data", std::move(*configured)}};
  return {DataDir{"data", std::move(*configured)}, DataDir{"data-beside-larp", std::move(beside)}};
}

// ---------------------------------------------------------------------------
// The command.
// ---------------------------------------------------------------------------

std::expected<Archive, std::string> write(const Places& places) {
  const Path& root = places.root;
  Zip zip;
  if (auto ok = zip.create(is_dir(root / L"logs") ? root / L"logs" : root, places.stamp); !ok)
    return std::unexpected(ok.error());
  std::optional<std::string> error;
  const auto add = [&](const std::string& name, const Path& path) {
    if (error) return;
    if (auto added = zip.add_text(name, path, places.profile); !added) error = added.error();
  };

  // 1. The logs beside larp and beside its executable.
  const std::pair<Path, std::string_view> logs[] = {{root / L"logs", "logs"}, {places.bin_dir / L"logs", "bin/logs"}};
  for (const auto& [dir, prefix] : logs)
    for (const Path& path : children(dir))
      if (is_log(path) && is_file(path)) add(std::string(prefix) + "/" + utf8(path.filename()), path);

  // 2. options.ini and controls.ini.
  if (const Path options = root / L"options.ini"; is_file(options)) add("options.ini", options);
  if (places.controls) add("controls.ini", *places.controls);

  // 3. Each title's crashes.log and settings.ini.
  for (const DataDir& data : places.data) {
    for (const Path& title : children(data.dir)) {
      if (!is_dir(title)) continue;
      for (const std::string_view file : {"crashes.log", "settings.ini"})
        if (const Path path = title / Path(file); is_file(path))
          add(std::string(data.prefix) + "/" + utf8(title.filename()) + "/" + std::string(file), path);
    }
  }
  if (error) return std::unexpected(std::move(*error));
  return zip.finish();
}

namespace {

// An environment variable's value; nothing when it is not set.
std::optional<std::wstring> env(const wchar_t* name) {
  const DWORD need = GetEnvironmentVariableW(name, nullptr, 0);
  if (need == 0) return std::nullopt;
  std::wstring value(need, L'\0');
  const DWORD got = GetEnvironmentVariableW(name, value.data(), need);
  if (got >= need) return std::nullopt;
  value.resize(got);
  return value;
}

}  // namespace

int run() {
  std::wstring exe(32768, L'\0');
  const DWORD n = GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
  if (n == 0 || n >= exe.size()) {
    std::fprintf(stderr, "Error: locating larp.exe\n");
    return 1;
  }
  exe.resize(n);
  Places places;
  places.bin_dir = Path(exe).parent_path();
  places.root = places.bin_dir.has_parent_path() && places.bin_dir.parent_path() != places.bin_dir
                    ? places.bin_dir.parent_path()
                    : places.bin_dir;

  // The data folder larp uses, and whether `LARP_DATA_DIR` names it, read as
  // larp reads the variable (spaces and quotes trimmed, empty = unset).
  const Result<Config> config = Config::load();
  const std::optional<std::wstring> data_env = env(L"LARP_DATA_DIR");
  const bool data_env_set = data_env && env_path_value(*data_env).has_value();

  std::error_code ec;
  const Path cwd = std::filesystem::current_path(ec);
  const std::optional<std::wstring> explicit_controls = env(L"LARP_CONTROLS_INI");
  const std::optional<Path> settings_dir =
      config ? std::optional<Path>(config->data_dir / L"7952987A") : std::nullopt;
  places.controls = controls_file(
      explicit_controls ? std::optional<std::wstring_view>(*explicit_controls) : std::nullopt, places.root,
      places.bin_dir, ec ? nullptr : &cwd, settings_dir ? &*settings_dir : nullptr);

  places.data = data_dirs(config ? std::optional<Path>(config->data_dir) : std::nullopt, data_env_set, places.root);

  // The user's profile folder as Windows gives it.
  if (const std::optional<std::wstring> profile = env(L"USERPROFILE")) {
    const std::string text = utf8(Path(*profile));
    bool blank = true;
    for (usize at = 0; blank && at < text.size();) {
      const Char found = char_at(text, at);
      blank = is_whitespace(found.c);
      at += found.len;
    }
    if (!blank) places.profile = text;
  }
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  places.stamp = static_cast<u64>(std::max<i64>(0, std::chrono::duration_cast<std::chrono::seconds>(now).count()));

  const std::expected<Archive, std::string> archive = write(places);
  if (!archive) {
    std::fprintf(stderr, "Error: %s\n", archive.error().c_str());
    return 1;
  }
  for (const std::string& name : archive->names) std::printf("in the zip: %s\n", name.c_str());
  if (archive->names.empty()) std::printf("No log files found yet.\n");
  std::printf("Logs zipped (%llu KB): %s\n", static_cast<unsigned long long>((archive->bytes + 1023) / 1024),
              utf8(archive->path).c_str());
  std::printf("Review the ZIP before sharing. File names and other personal information may remain.\n");
  return 0;
}

}  // namespace larp::app::ziplogs
