// The host file calls of xgamesave.cpp, one per platform (xgamesave_win.cpp
// on Windows); not part of the module's interface.
#pragma once

#include <expected>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/platform.h"

namespace larp::hle::xgamesave::io {

// Creates (or replaces) the file, writes it and flushes it to disk.
[[nodiscard]] std::error_code write_file(const Path& path, std::span<const u8> data);
// The file's bytes. With `exact_size`, a file of another size is
// `errc::message_size`, found before anything is allocated for it.
[[nodiscard]] std::expected<std::vector<u8>, std::error_code> read_file(const Path& path,
                                                                        std::optional<usize> exact_size = std::nullopt);
// Renames `from` over `to`, replacing it.
[[nodiscard]] std::error_code rename_over(const Path& from, const Path& to);
// Seconds since the Unix epoch of the file's last write; 0 if unknown.
[[nodiscard]] i64 modified_seconds(const Path& path);
// UTF-8 of a host name; `strict` fails on unpaired surrogates, else they
// become U+FFFD.
[[nodiscard]] std::optional<std::string> utf8(const Path& name, bool strict);

}  // namespace larp::hle::xgamesave::io
