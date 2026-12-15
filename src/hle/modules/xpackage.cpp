// XPackage (port of larp-hle modules/xpackage.rs).
#include "larp/hle/modules/xpackage.h"

#include <filesystem>
#include <format>
#include <optional>
#include <system_error>

#include "larp/core/log.h"
#include "larp/core/platform.h"
#include "larp/hle/modules/xasync.h"
#include "larp/hle/runtime.h"

namespace larp::hle::xpackage {

std::string identifier() { return std::format("{:08X}", runtime::title().id); }

namespace {

using xasync::AsyncBlock;
using xgameruntime::Hresult;
using xgameruntime::Interface;
using xgameruntime::kOk;
using xgameruntime::Methods;
using xgameruntime::Object;
using xgameruntime::put;

using This = const Object*;

bool is_ours(const char* id) {
  const std::optional<std::string> given = xgameruntime::text(id);
  return given && *given == identifier();
}

u64 folder_bytes(const Path& dir) {
  std::error_code ec;
  u64 total = 0;
  for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
    std::error_code entry_ec;
    const std::filesystem::file_status status = it->symlink_status(entry_ec);
    if (entry_ec) continue;
    if (std::filesystem::is_directory(status)) {
      total += folder_bytes(it->path());
    } else {
      const std::uintmax_t size = it->file_size(entry_ec);
      if (!entry_ec) total += static_cast<u64>(size);
    }
  }
  return total;
}

// Bytes in the package folder, counted once.
u64 package_bytes() {
  static const u64 bytes = [] {
    const std::optional<uptr> base = runtime::main_image();
    if (!base) return u64{0};
    const std::optional<Path> exe = runtime::image_path(*base);
    if (!exe) return u64{0};
    return folder_bytes(exe->parent_path());
  }();
  return bytes;
}

Hresult current_identifier(This, usize size, u8* buffer) {
  return xgameruntime::put_string(identifier(), size, buffer, nullptr);
}

bool is_packaged(This) { return true; }

// Installation monitors all watch the same finished installation, so the
// handle is a fixed address. (Not const: each must keep an address of its own.)
char g_monitor = 0;
char g_install = 0;
char g_mount = 0;

const void* monitor() { return &g_monitor; }

Hresult create_monitor(This, const char* id, u32, const void*, u32, const void*, const void** out) {
  if (!is_ours(id)) return kNoPackage;
  return put(out, monitor());
}
void close_monitor(This, const void*) {}

void progress(This, const void*, Progress* out) {
  const u64 bytes = package_bytes();
  (void)put(out, Progress{bytes, bytes, bytes, true, true});
}

// The installation is complete, so progress never changes.
Hresult register_progress(This, const void*, void*, const void*, u64* out) {
  return put(out, xgameruntime::token());
}

// 0: ready.
// shortcut: every selector counts as installed, including ones the package's
// layout does not have (the console answers those with an invalid-selector
// error); the title asks only about its own chunks, which a full install has.
Hresult find_availability(This, const char* id, u32, const void*, u32* out) {
  if (!is_ours(id)) return kNoPackage;
  return put(out, 0);
}

Hresult change_order(This, const char* id, u32, const void*) { return is_ours(id) ? kOk : kNoPackage; }

// Everything is installed: done at once, the result is a monitor.
Hresult install_chunks_async(This, const char* id, u32, const void*, u32, bool, AsyncBlock* block) {
  xasync::AsyncData result = std::unexpected(kNoPackage);
  if (is_ours(id)) result = xasync::bytes(monitor());
  return xasync::finished_with(block, &g_install, std::move(result));
}
Hresult install_chunks_result(This, AsyncBlock* block, const void** out) {
  return xasync::result(block, &g_install, out);
}

// Nothing to download.
Hresult estimate_download(This, const char* id, u32, const void*, u64* bytes, bool* confirm) {
  if (!is_ours(id)) return kNoPackage;
  if (confirm != nullptr) *confirm = false;
  return put(bytes, 0);
}

// shortcut: accepted but nothing is removed (the package folder is the
// user's), so the chunks stay ready; the title's one call site
// (title+0x293b4b0, its chunk manager) would then see them still installed.
Hresult uninstall_chunks(This, const char* id, u32, const void*) { return is_ours(id) ? kOk : kNoPackage; }

// Mount handles only come from mounting another package, and there is none.
Hresult mount_path(This, const void*, usize, u8*) { return xasync::kInvalidArg; }
void close_mount(This, const void*) {}

// Only other packages are uninstalled this way, and none is installed.
bool uninstall_package(This, const char* id) {
  const std::string id_text = xgameruntime::text(id).value_or(std::string());
  LARP_LOG(Debug, "hle", "package uninstall: refused", log_arg("id", id_text));
  return false;
}

Hresult mount_async(This, const char* id, AsyncBlock* block) {
  const std::string id_text = xgameruntime::text(id).value_or(std::string());
  LARP_LOG(Debug, "hle", "package mount: not installed", log_arg("id", id_text));
  return xasync::finished(block, &g_mount, kNoPackage);
}
Hresult mount_result(This, AsyncBlock* block, const void** out) { return xasync::result(block, &g_mount, out); }

// Titles enumerate content packages (kind 1); there are none.
// shortcut: the game kind (0) also lists nothing, not this installation;
// the title enumerates only content (kind 1, title+0x2937bf0).
Hresult enumerate(This, u32 kind, u32, void*, const void*) {
  LARP_LOG(Debug, "hle", "packages: enumerated, none installed", log_arg("kind", kind));
  return kOk;
}

const Methods<40> kVtable = {{
    LARP_HLE_MISSING(0),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_SLOT(current_identifier),     // 0x18
    LARP_HLE_SLOT(is_packaged),            // 0x20
    LARP_HLE_SLOT(create_monitor),         // 0x28
    LARP_HLE_SLOT(close_monitor),          // 0x30
    LARP_HLE_SLOT(progress),               // 0x38
    LARP_HLE_MISSING(8),                   // 0x40 update a monitor
    LARP_HLE_SLOT(register_progress),      // 0x48
    LARP_HLE_MISSING(10),                  // 0x50 unregister it
    LARP_HLE_MISSING(11),                  // 0x58 user locale
    LARP_HLE_SLOT(find_availability),      // 0x60
    LARP_HLE_MISSING(13),                  // 0x68 enumerate chunk availability
    LARP_HLE_SLOT(change_order),           // 0x70
    LARP_HLE_MISSING(15),                  // 0x78 install chunks
    LARP_HLE_SLOT(install_chunks_async),   // 0x80
    LARP_HLE_SLOT(install_chunks_result),  // 0x88
    LARP_HLE_SLOT(estimate_download),      // 0x90
    LARP_HLE_SLOT(uninstall_chunks),       // 0x98
    LARP_HLE_MISSING(20),                  // 0xa0
    LARP_HLE_MISSING(21),                  // 0xa8
    LARP_HLE_MISSING(22),                  // 0xb0
    LARP_HLE_MISSING(23),                  // 0xb8 mount (deprecated)
    LARP_HLE_MISSING(24),                  // 0xc0 mount path size
    LARP_HLE_SLOT(mount_path),             // 0xc8
    LARP_HLE_SLOT(close_mount),            // 0xd0
    LARP_HLE_MISSING(27),                  // 0xd8
    LARP_HLE_MISSING(28),                  // 0xe0 enumerate packages (older)
    LARP_HLE_MISSING(29),                  // 0xe8
    LARP_HLE_MISSING(30),                  // 0xf0
    LARP_HLE_MISSING(31),                  // 0xf8
    LARP_HLE_MISSING(32),                  // 0x100
    LARP_HLE_MISSING(33),                  // 0x108
    LARP_HLE_SLOT(uninstall_package),      // 0x110
    LARP_HLE_MISSING(35),                  // 0x118
    LARP_HLE_MISSING(36),                  // 0x120
    LARP_HLE_SLOT(mount_async),            // 0x128
    LARP_HLE_SLOT(mount_result),           // 0x130
    LARP_HLE_SLOT(enumerate),              // 0x138
}};

}  // namespace

const xgameruntime::Object object{kVtable.slots, "package"};

namespace {
const Interface kInterfaces[] = {{kProvider, kIid2026, &object}};
}  // namespace

std::span<const xgameruntime::Interface> interfaces() noexcept { return kInterfaces; }

}  // namespace larp::hle::xpackage
