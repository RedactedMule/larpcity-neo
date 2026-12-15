// The text-entry dialog on Windows (xgameui_dialog.h): an in-memory dialog
// template and its procedure. The module itself is xgameui.cpp.
#include <windows.h>

#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

#include "xgameui_dialog.h"

namespace larp::hle::xgameui::dialog {

namespace {

constexpr int kEdit = 100;

// The dialog's state, behind its user data while it runs.
struct Entry {
  u32 max;
  std::optional<std::string> typed;
};

std::wstring widen(std::string_view s) {
  if (s.empty()) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
  if (n <= 0) return {};
  std::wstring out(static_cast<usize>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
  return out;
}

std::string narrow_utf8(std::wstring_view s) {
  if (s.empty()) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0, nullptr, nullptr);
  if (n <= 0) return {};
  std::string out(static_cast<usize>(n), '\0');
  WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n, nullptr, nullptr);
  return out;
}

INT_PTR CALLBACK procedure(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
  // Our dialog; its user data is the `Entry` from ask(), stored at
  // WM_INITDIALOG.
  const HWND edit = GetDlgItem(window, kEdit);
  switch (message) {
    case WM_INITDIALOG: {
      SetWindowLongPtrW(window, GWLP_USERDATA, lparam);
      const Entry* entry = reinterpret_cast<const Entry*>(lparam);
      SendMessageW(edit, EM_LIMITTEXT, static_cast<WPARAM>(entry->max), 0);
      SendMessageW(edit, EM_SETSEL, 0, static_cast<LPARAM>(-1));
      SetFocus(edit);
      return 0;  // focus set here
    }
    case WM_COMMAND: {
      Entry* entry = reinterpret_cast<Entry*>(GetWindowLongPtrW(window, GWLP_USERDATA));
      switch (static_cast<int>(wparam & 0xffff)) {
        case IDOK: {
          std::wstring buffer(static_cast<usize>(GetWindowTextLengthW(edit)) + 1, L'\0');
          const int n = GetWindowTextW(edit, buffer.data(), static_cast<int>(buffer.size()));
          if (entry != nullptr) {
            entry->typed = narrow_utf8(std::wstring_view(buffer.data(), static_cast<usize>(n > 0 ? n : 0)));
          }
          EndDialog(window, 1);
          return 1;
        }
        case IDCANCEL:
          EndDialog(window, 0);
          return 1;
        default:
          return 0;
      }
    }
    default:
      return 0;
  }
}

}  // namespace

// The description, an edit box with the default text, OK and Cancel, from
// an in-memory template (dialog units, the system font); Enter accepts, Esc
// cancels; nothing if dismissed.
std::optional<std::string> ask(std::string_view title, std::string_view description, std::string_view initial,
                               u32 max) {
  std::vector<u16> t;
  const auto dword = [&t](u32 v) {
    t.push_back(static_cast<u16>(v & 0xffff));
    t.push_back(static_cast<u16>(v >> 16));
  };
  const auto string = [&t](std::string_view s) {
    for (const wchar_t c : widen(s)) {
      if (c != 0) t.push_back(static_cast<u16>(c));
    }
    t.push_back(0);
  };
  const u32 style = WS_POPUP | WS_CAPTION | WS_SYSMENU;
  const u32 flags = static_cast<u32>(DS_MODALFRAME | DS_CENTER | DS_SETFOREGROUND);
  dword(style | flags);
  dword(WS_EX_TOPMOST);
  for (const u16 v : std::initializer_list<u16>{4, 0, 0, 240, 62, 0, 0}) t.push_back(v);  // items, x, y, cx, cy, no menu, default class
  string(title);
  const auto item = [&](u32 item_style, const u16 (&rect)[4], u16 id, u16 cls, std::string_view caption) {
    if (t.size() % 2 == 1) t.push_back(0);  // items start on a DWORD
    dword(static_cast<u32>(WS_CHILD | WS_VISIBLE) | item_style);
    dword(0);
    for (const u16 v : rect) t.push_back(v);
    t.push_back(id);
    t.push_back(0xffff);
    t.push_back(cls);
    string(caption);
    t.push_back(0);  // no creation data
  };
  const u16 button = 0x80, edit = 0x81, label = 0x82;
  const u32 tab = WS_TABSTOP;
  const u16 label_rect[4] = {7, 7, 226, 10};
  item(0, label_rect, 0xffff, label, description);
  const u16 edit_rect[4] = {7, 20, 226, 12};
  item(static_cast<u32>(WS_BORDER) | tab | static_cast<u32>(ES_AUTOHSCROLL), edit_rect, static_cast<u16>(kEdit), edit,
       initial);
  const u16 ok_rect[4] = {129, 40, 50, 14};
  item(static_cast<u32>(BS_DEFPUSHBUTTON) | tab, ok_rect, static_cast<u16>(IDOK), button, "OK");
  const u16 cancel_rect[4] = {183, 40, 50, 14};
  item(static_cast<u32>(BS_PUSHBUTTON) | tab, cancel_rect, static_cast<u16>(IDCANCEL), button, "Cancel");
  // The template must start on a DWORD.
  std::vector<u32> aligned;
  aligned.reserve(t.size() / 2 + 1);
  for (usize i = 0; i < t.size(); i += 2) {
    const u32 high = i + 1 < t.size() ? t[i + 1] : 0u;
    aligned.push_back(static_cast<u32>(t[i]) | (high << 16));
  }
  Entry entry{max, std::nullopt};
  // A complete template and our dialog procedure; `entry` outlives the
  // modal dialog.
  DialogBoxIndirectParamW(GetModuleHandleW(nullptr), reinterpret_cast<const DLGTEMPLATE*>(aligned.data()), nullptr,
                          &procedure, reinterpret_cast<LPARAM>(&entry));
  return entry.typed;
}

}  // namespace larp::hle::xgameui::dialog
