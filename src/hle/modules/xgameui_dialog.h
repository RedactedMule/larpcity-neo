// The text-entry dialog xgameui.cpp shows, one per platform (xgameui_win.cpp
// on Windows); not part of the module's interface.
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "larp/core/base.h"

namespace larp::hle::xgameui::dialog {

// The description, an edit box with the default text (at most `max`
// characters), OK and Cancel; what was typed, or nothing if dismissed.
[[nodiscard]] std::optional<std::string> ask(std::string_view title, std::string_view description,
                                             std::string_view initial, u32 max);

}  // namespace larp::hle::xgameui::dialog
