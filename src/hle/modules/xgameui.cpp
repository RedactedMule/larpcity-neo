// System dialogs a title opens (port of larp-hle modules/xgameui.rs). The
// dialog itself is the host's, behind xgameui_dialog.h (xgameui_win.cpp on
// Windows).
#include "larp/hle/modules/xgameui.h"

#include <optional>
#include <vector>

#include "larp/core/log.h"
#include "larp/hle/modules/xasync.h"
#include "xgameui_dialog.h"

namespace larp::hle::xgameui {

namespace detail {

std::string limit(std::string_view typed, u32 max) {
  if (max == 0) return std::string(typed);
  usize chars = 0;
  for (usize i = 0; i < typed.size(); ++i) {
    // A byte that starts a character.
    if ((static_cast<u8>(typed[i]) & 0xC0) != 0x80) {
      if (chars == max) return std::string(typed.substr(0, i));
      ++chars;
    }
  }
  return std::string(typed);
}

}  // namespace detail

namespace {

using xasync::AsyncBlock;
using xgameruntime::Hresult;
using xgameruntime::Interface;
using xgameruntime::kOk;
using xgameruntime::Methods;
using xgameruntime::Object;
using xgameruntime::put;

using This = const Object*;

// Identities of our calls. (Not const: each must keep an address of its own.)
char g_profile = 0;
char g_text_entry = 0;

usize count_chars(std::string_view s) noexcept {
  usize n = 0;
  for (const char c : s) {
    if ((static_cast<u8>(c) & 0xC0) != 0x80) ++n;
  }
  return n;
}

Hresult profile_card_async(This, AsyncBlock* block, const void*, u64 xuid) {
  LARP_LOG(Debug, "hle", "profile card: nothing to show", log_arg("xuid", xuid));
  return xasync::finished(block, &g_profile, kOk);
}
Hresult profile_card_result(This, AsyncBlock* block) {
  return xasync::XAsyncGetResult(block, &g_profile, 0, nullptr, nullptr);
}

// The title treats `E_ABORT` as cancelled and goes on; any other failure as
// an error.
Hresult text_entry_async(This, AsyncBlock* block, const char* title, const char* description, const char* initial,
                         u32, u32 max_length) {
  const std::string title_text = xgameruntime::text(title).value_or(std::string());
  const std::string description_text = xgameruntime::text(description).value_or(std::string());
  const std::string initial_text = xgameruntime::text(initial).value_or(std::string());
  LARP_LOG(Debug, "hle", "text entry: asked", log_arg("title", title_text),
           log_arg("description", description_text), log_arg("max_length", max_length));
  return xasync::pending_with(
      block, &g_text_entry, [title_text, description_text, initial_text, max_length]() -> xasync::AsyncData {
        const std::optional<std::string> typed = dialog::ask(title_text, description_text, initial_text, max_length);
        if (!typed) {
          LARP_LOG(Debug, "hle", "text entry: cancelled");
          return std::unexpected(xasync::kAbort);
        }
        const usize length = count_chars(*typed);
        LARP_LOG(Debug, "hle", "text entry: done", log_arg("length", length));
        const std::string limited = detail::limit(*typed, max_length);
        std::vector<u8> bytes(limited.begin(), limited.end());
        bytes.push_back(0);
        return bytes;
      });
}
// Bytes of the result, its NUL included.
Hresult text_entry_size(This, AsyncBlock* block, u32* out) {
  usize size = 0;
  const Hresult hr = xasync::XAsyncGetResultSize(block, &size);
  if (hr < 0) return hr;
  return put(out, static_cast<u32>(size));
}
Hresult text_entry_result(This, AsyncBlock* block, u32 size, char* buffer, u32* used) {
  usize written = 0;
  const Hresult hr = xasync::XAsyncGetResult(block, &g_text_entry, size, buffer, &written);
  if (hr < 0 || used == nullptr) return hr;
  return put(used, static_cast<u32>(written));
}

const Methods<20> kVtable = {{
    LARP_HLE_MISSING(0),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_MISSING(3),                 // 0x18 message dialog
    LARP_HLE_MISSING(4),                 // 0x20
    LARP_HLE_MISSING(5),                 // 0x28 send invite
    LARP_HLE_MISSING(6),                 // 0x30
    LARP_HLE_SLOT(profile_card_async),   // 0x38
    LARP_HLE_SLOT(profile_card_result),  // 0x40
    LARP_HLE_MISSING(9),                 // 0x48 achievements
    LARP_HLE_MISSING(10),                // 0x50
    LARP_HLE_MISSING(11),                // 0x58 player picker
    LARP_HLE_MISSING(12),                // 0x60
    LARP_HLE_MISSING(13),                // 0x68
    LARP_HLE_MISSING(14),                // 0x70 error dialog
    LARP_HLE_MISSING(15),                // 0x78
    LARP_HLE_MISSING(16),                // 0x80 notification position
    LARP_HLE_SLOT(text_entry_async),     // 0x88
    LARP_HLE_SLOT(text_entry_size),      // 0x90
    LARP_HLE_SLOT(text_entry_result),    // 0x98
}};

}  // namespace

const xgameruntime::Object object{kVtable.slots, "game ui"};

namespace {
const Interface kInterfaces[] = {{kProvider, kIid2026, &object}};
}  // namespace

std::span<const xgameruntime::Interface> interfaces() noexcept { return kInterfaces; }

}  // namespace larp::hle::xgameui
