// XStore, offline (port of larp-hle modules/xstore.rs); see the header.
#include "larp/hle/modules/xstore.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <mutex>

#include "larp/core/log.h"
#include "larp/hle/modules/xasync.h"
#include "larp/hle/modules/xpackage.h"
#include "larp/hle/runtime.h"

namespace larp::hle::xstore {

namespace {

using xasync::AsyncBlock;
using xgameruntime::Object;
using Handle = const void*;

// Contexts and product queries hold nothing (queries are always empty), so
// their handles are fixed addresses. A licence handle says whether it is
// valid by which address it is.
const char kHandles[] = "larp.xstore.handles";
const Handle kContext = &kHandles[0];
const Handle kQuery = &kHandles[1];
const Handle kValid = &kHandles[2];
const Handle kInvalid = &kHandles[3];

// Identify our calls on a block: one per result shape.
const char kCalls[] = "larp.xstore.calls";
const void* const kFailed = &kCalls[0];
const void* const kQueryCall = &kCalls[1];
const void* const kLicenseCall = &kCalls[2];
const void* const kGameLicense = &kCalls[3];

Hresult offline(AsyncBlock* block, std::string_view what) {
  LARP_LOG(Debug, "hle", "store call: offline", log_arg("what", what));
  return xasync::finished(block, kFailed, kNetworkError);
}
// The result functions of calls that failed: their status.
Hresult status(const Object*, AsyncBlock* block) { return xasync::XAsyncGetStatus(block, false); }

Hresult create_context(const Object*, const void*, Handle* out) { return xgameruntime::put(out, kContext); }
void close_handle(const Object*, Handle) {}

Hresult associated_products_async(const Object*, Handle, u32, u32, AsyncBlock* block) {
  return offline(block, "associated products");
}

// The user owns no add-ons: an empty query.
Hresult entitled_products_async(const Object*, Handle, u32, u32, AsyncBlock* block) {
  return xasync::finished_with(block, kQueryCall, xasync::bytes(kQuery));
}
Hresult query_result(const Object*, AsyncBlock* block, Handle* out) {
  return xasync::result(block, kQueryCall, out);
}
// Empty, so the callback never runs.
Hresult enumerate_products(const Object*, Handle, void*, const void*) { return xgameruntime::kOk; }
bool has_more_pages(const Object*, Handle) { return false; }
// There is no next page to ask for.
Hresult next_page_async(const Object*, Handle, AsyncBlock* block) {
  return xasync::finished(block, kQueryCall, xasync::kIllegalMethodCall);
}

Hresult license_for(bool owned, AsyncBlock* block) {
  const Handle license = owned ? kValid : kInvalid;
  return xasync::finished_with(block, kLicenseCall, xasync::bytes(license));
}
// Only the game's own package is installed, so only its licence is valid.
Hresult license_for_package_async(const Object*, Handle, const char* package, AsyncBlock* block) {
  const std::optional<std::string> asked = xgameruntime::text(package);
  const bool ours = asked && *asked == xpackage::identifier();
  return license_for(ours, block);
}

// The user owns no durables: their licences are not valid.
Hresult license_for_durables_async(const Object*, Handle, const char* store_id, AsyncBlock* block) {
  LARP_LOG(Debug, "hle", "store: durable not owned",
           log_arg("store_id", xgameruntime::text(store_id).value_or(std::string())));
  return license_for(false, block);
}
Hresult license_result(const Object*, AsyncBlock* block, Handle* out) {
  return xasync::result(block, kLicenseCall, out);
}
bool is_license_valid(const Object*, Handle license) { return license == kValid; }

Hresult game_license_async(const Object*, Handle, AsyncBlock* block) {
  return xasync::finished_with(block, kGameLicense, xasync::bytes(detail::game_license()));
}
Hresult game_license_result(const Object*, AsyncBlock* block, GameLicense* out) {
  return xasync::result(block, kGameLicense, out);
}

Hresult consumable_balance_async(const Object*, Handle, const char*, AsyncBlock* block) {
  return offline(block, "consumable balance");
}
Hresult report_fulfillment_async(const Object*, Handle, const char*, u32, const void*, AsyncBlock* block) {
  return offline(block, "consumable fulfillment");
}
// Collections and purchase ids alike.
Hresult user_id_async(const Object*, Handle, const char*, const char*, AsyncBlock* block) {
  return offline(block, "user store id");
}
Hresult size_status(const Object*, AsyncBlock* block, usize*) { return xasync::XAsyncGetStatus(block, false); }
Hresult string_status(const Object*, AsyncBlock* block, usize, char*) {
  return xasync::XAsyncGetStatus(block, false);
}
Hresult count_status(const Object*, AsyncBlock* block, u32*) { return xasync::XAsyncGetStatus(block, false); }
Hresult array_status(const Object*, AsyncBlock* block, u32, void*) {
  return xasync::XAsyncGetStatus(block, false);
}

Hresult purchase_ui_async(const Object*, Handle, const char*, const char*, const char*, AsyncBlock* block) {
  return offline(block, "purchase page");
}
Hresult product_page_ui_async(const Object*, Handle, const char*, AsyncBlock* block) {
  return offline(block, "product page");
}
Hresult redeem_ui_async(const Object*, Handle, const char*, const char* const*, usize, bool, AsyncBlock* block) {
  return offline(block, "redeem page");
}
Hresult updates_async(const Object*, Handle, AsyncBlock* block) { return offline(block, "update check"); }
// Installing updates or packages by id alike.
Hresult install_async(const Object*, Handle, const char* const*, usize, AsyncBlock* block) {
  return offline(block, "package download");
}

// The game's own store id maps to its installation; nothing else is
// installed.
Hresult package_identifier(const Object*, const char* store_id, usize size, u8* buffer) {
  const runtime::Title title = runtime::title();
  const std::optional<std::string> id = xgameruntime::text(store_id);
  if (id && !title.store_id.empty() && *id == title.store_id) {
    return xgameruntime::put_string(xpackage::identifier(), size, buffer, nullptr);
  }
  return xpackage::kNoPackage;
}

// Licences never change offline, so these callbacks never run.
Hresult register_changed(const Object*, Handle, const void*, void*, const void*, u64* out) {
  return xgameruntime::put(out, xgameruntime::token());
}
bool unregister_changed(const Object*, Handle, u64, bool) { return true; }

const xgameruntime::Methods<76> kVtable{{
    LARP_HLE_MISSING(0),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_SLOT(create_context),              // 0x18
    LARP_HLE_SLOT(close_handle),                // 0x20
    LARP_HLE_SLOT(associated_products_async),   // 0x28
    LARP_HLE_SLOT(query_result),                // 0x30
    LARP_HLE_MISSING(7),                        // 0x38 products by id
    LARP_HLE_MISSING(8),                        // 0x40
    LARP_HLE_SLOT(entitled_products_async),     // 0x48
    LARP_HLE_SLOT(query_result),                // 0x50
    LARP_HLE_MISSING(11),                       // 0x58 product for the game
    LARP_HLE_MISSING(12),                       // 0x60
    LARP_HLE_MISSING(13),                       // 0x68 product for a package
    LARP_HLE_MISSING(14),                       // 0x70
    LARP_HLE_SLOT(enumerate_products),          // 0x78
    LARP_HLE_SLOT(has_more_pages),              // 0x80
    LARP_HLE_SLOT(next_page_async),             // 0x88
    LARP_HLE_SLOT(query_result),                // 0x90
    LARP_HLE_SLOT(close_handle),                // 0x98 a product query
    LARP_HLE_SLOT(license_for_package_async),   // 0xa0
    LARP_HLE_SLOT(license_result),              // 0xa8
    LARP_HLE_SLOT(is_license_valid),            // 0xb0
    LARP_HLE_SLOT(close_handle),                // 0xb8 a licence
    LARP_HLE_MISSING(24),                       // 0xc0 can acquire for store id
    LARP_HLE_MISSING(25),                       // 0xc8
    LARP_HLE_MISSING(26),                       // 0xd0 can acquire for package
    LARP_HLE_MISSING(27),                       // 0xd8
    LARP_HLE_SLOT(game_license_async),          // 0xe0
    LARP_HLE_SLOT(game_license_result),         // 0xe8
    LARP_HLE_MISSING(30),                       // 0xf0 add-on licences
    LARP_HLE_MISSING(31),                       // 0xf8
    LARP_HLE_MISSING(32),                       // 0x100
    LARP_HLE_SLOT(consumable_balance_async),    // 0x108
    LARP_HLE_SLOT(status),                      // 0x110
    LARP_HLE_SLOT(report_fulfillment_async),    // 0x118
    LARP_HLE_MISSING(36),                       // 0x120
    LARP_HLE_SLOT(user_id_async),               // 0x128 collections id
    LARP_HLE_SLOT(size_status),                 // 0x130
    LARP_HLE_SLOT(string_status),               // 0x138
    LARP_HLE_SLOT(user_id_async),               // 0x140 purchase id
    LARP_HLE_SLOT(size_status),                 // 0x148
    LARP_HLE_SLOT(string_status),               // 0x150
    LARP_HLE_MISSING(43),                       // 0x158 licence token
    LARP_HLE_MISSING(44),                       // 0x160
    LARP_HLE_MISSING(45),                       // 0x168
    LARP_HLE_MISSING(46),                       // 0x170
    LARP_HLE_MISSING(47),                       // 0x178
    LARP_HLE_MISSING(48),                       // 0x180
    LARP_HLE_SLOT(purchase_ui_async),           // 0x188
    LARP_HLE_MISSING(50),                       // 0x190
    LARP_HLE_MISSING(51),                       // 0x198 rate and review
    LARP_HLE_MISSING(52),                       // 0x1a0
    LARP_HLE_SLOT(redeem_ui_async),             // 0x1a8
    LARP_HLE_MISSING(54),                       // 0x1b0
    LARP_HLE_SLOT(updates_async),               // 0x1b8
    LARP_HLE_SLOT(count_status),                // 0x1c0
    LARP_HLE_SLOT(array_status),                // 0x1c8
    LARP_HLE_MISSING(58),                       // 0x1d0 download updates
    LARP_HLE_MISSING(59),                       // 0x1d8
    LARP_HLE_SLOT(install_async),               // 0x1e0 updates
    LARP_HLE_SLOT(status),                      // 0x1e8
    LARP_HLE_SLOT(install_async),               // 0x1f0 packages by store id
    LARP_HLE_SLOT(count_status),                // 0x1f8
    LARP_HLE_SLOT(array_status),                // 0x200
    LARP_HLE_SLOT(package_identifier),          // 0x208
    LARP_HLE_SLOT(register_changed),            // 0x210 game licence changed
    LARP_HLE_SLOT(unregister_changed),          // 0x218
    LARP_HLE_SLOT(register_changed),            // 0x220 package licence lost
    LARP_HLE_SLOT(unregister_changed),          // 0x228
    LARP_HLE_MISSING(70),                       // 0x230
    LARP_HLE_SLOT(license_for_durables_async),  // 0x238
    LARP_HLE_SLOT(license_result),              // 0x240
    LARP_HLE_MISSING(73),                       // 0x248 associated products page
    LARP_HLE_MISSING(74),                       // 0x250
    LARP_HLE_SLOT(product_page_ui_async),       // 0x258
}};

}  // namespace

const xgameruntime::Object object{kVtable.slots, "store"};

std::span<const xgameruntime::Interface> interfaces() noexcept {
  static const xgameruntime::Interface kInterfaces[] = {
      {kProvider, kIid2026, &object},
      {kProvider, kDurablesIid, &object},
  };
  return kInterfaces;
}

namespace detail {

GameLicense game_license() {
  GameLicense out{};
  const std::string id = std::format("{}/0010", runtime::title().store_id);
  const usize len = std::min(id.size(), sizeof out.sku_store_id - 1);
  std::memcpy(out.sku_store_id, id.data(), len);
  out.is_active = true;
  out.is_trial_owned_by_this_user = false;
  out.is_disc_license = false;
  out.is_trial = false;
  out.trial_seconds_remaining = 0;
  out.expiration = 0;
  return out;
}

const void* valid_license() noexcept { return kValid; }
const void* invalid_license() noexcept { return kInvalid; }

}  // namespace detail

}  // namespace larp::hle::xstore
