// The settings file: an ini of `key = value` lines under `[section]`
// headers, with `;` or `#` comments. Kept as its lines, so that a value
// changed from the menu replaces its one line and every comment stays
// (port of larp-hle settings/file.rs, as the released Rust build has it).
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/game/settings.h"

namespace larp::hle::settings::file {

// One `key = value` line: its number (from 1), the key and the value,
// without an inline comment. Double quotes around a value preserve internal
// spaces and comment markers. The views point into the File until it changes.
struct Entry {
  usize line;
  std::string_view key;
  std::string_view value;
};

class File {
 public:
  [[nodiscard]] static File parse(std::string_view text);

  // Lines that are not entries, comments, blank or a section header (their
  // numbers, from 1).
  [[nodiscard]] std::vector<usize> strays() const;

  [[nodiscard]] std::vector<Entry> entries() const;

  // `key = value` in place of the key's last line; a key the file does not
  // have goes at the end of its section, a section it does not have at the
  // end of the file. The replaced line's inline comment stays after the new
  // value.
  void set(std::string_view key, std::string_view value, ::larp::game::settings::Page page);

  [[nodiscard]] std::string text() const;

 private:
  std::vector<std::string> lines_;
};

// The section a page's options are in.
[[nodiscard]] std::string_view section(::larp::game::settings::Page page) noexcept;

// The values an option takes, for its comment and for a warning.
[[nodiscard]] std::string values(const ::larp::game::settings::Setting& setting);

// When a change takes effect, as the file's comments say it.
[[nodiscard]] std::string when(const ::larp::game::settings::When& w);

// The file as it is written when there is none: every option at its default,
// which leaves the title's own values.
[[nodiscard]] std::string default_text();

}  // namespace larp::hle::settings::file
