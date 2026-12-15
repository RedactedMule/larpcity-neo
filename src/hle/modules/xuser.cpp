// XUser (port of larp-hle modules/xuser.rs).
#include "larp/hle/modules/xuser.h"

#include <string_view>

#include "larp/core/log.h"
#include "larp/hle/modules/xasync.h"

namespace larp::hle::xuser {

namespace {

using xasync::AsyncBlock;
using xasync::ProviderData;
using xgameruntime::Hresult;
using xgameruntime::Interface;
using xgameruntime::kOk;
using xgameruntime::Methods;
using xgameruntime::Object;
using xgameruntime::put;

constexpr std::string_view kGamertag = "Player";

const User kUser{};
using Handle = const User*;
using This = const Object*;

Handle user() { return &kUser; }

Hresult found(bool is_found, Handle* out) { return is_found ? put(out, user()) : kUserNotFound; }

Hresult duplicate(This, Handle, Handle* out) { return put(out, user()); }
void close_handle(This, Handle) {}
i32 compare(This, Handle a, Handle b) { return a != b ? 1 : 0; }

// The async provider for adding a user: done at once, the result is a handle.
Hresult add_provider(u32 op, const ProviderData* data) {
  // The async runtime passes valid provider data.
  switch (op) {
    case xasync::kOpBegin:
      xasync::XAsyncComplete(data->block, kOk, sizeof(Handle));
      break;
    case xasync::kOpGetResult:
      return put(static_cast<Handle*>(data->buffer), user());
    default:
      break;
  }
  return kOk;
}

// Identities tell our calls apart from other async calls on the same block.
// (Not const: each must keep an address of its own.)
char g_add = 0;
char g_resolve = 0;
char g_token = 0;

// Any options add the one user, silently.
Hresult add_async(This, u32 options, AsyncBlock* block) {
  LARP_LOG(Debug, "hle", "XUserAddAsync: the offline local user", log_arg("options", options));
  return xasync::XAsyncBegin(block, nullptr, &g_add, nullptr, &add_provider);
}
Hresult add_result(This, AsyncBlock* block, Handle* out) {
  return xasync::XAsyncGetResult(block, &g_add, sizeof(Handle), out, nullptr);
}
Hresult get_local_id(This, Handle, u64* out) { return put(out, kLocalId); }
Hresult find_by_local_id(This, u64 id, Handle* out) { return found(id == kLocalId, out); }
Hresult get_id(This, Handle, u64* out) { return put(out, kXuid); }
Hresult find_by_id(This, u64 id, Handle* out) { return found(id == kXuid, out); }
Hresult get_is_guest(This, Handle, bool* out) { return put(out, false); }
// 0: signed in.
Hresult get_state(This, Handle, u32* out) { return put(out, 0); }

// The user's gamertag as the component asked for (`XUserGamertagComponent`):
// it has no suffix, so the modern suffix is empty and every other component
// (classic, modern, unique modern) is the name itself.
Hresult get_gamertag(This, Handle, u32 component, usize size, u8* buffer, usize* used) {
  constexpr u32 kModernSuffix = 2;
  const std::string_view name = component == kModernSuffix ? std::string_view() : kGamertag;
  return xgameruntime::put_string(name, size, buffer, used);
}

// Granted; deny reason 0 (none).
Hresult check_privilege(This, Handle, u32, u32, bool* has, u32* reason) {
  if (reason != nullptr) *reason = 0;
  return put(has, true);
}

// 3: adult.
Hresult get_age_group(This, Handle, u32* out) { return put(out, 3); }

// Every privilege is granted, so there is nothing to resolve.
Hresult resolve_privilege_async(This, Handle, u32, u32, AsyncBlock* block) {
  return xasync::finished(block, &g_resolve, kOk);
}
Hresult resolve_privilege_result(This, AsyncBlock* block) {
  return xasync::XAsyncGetResult(block, &g_resolve, 0, nullptr, nullptr);
}

Hresult token_async(This, Handle, u32, const char*, const char* url, usize, const void*, usize, const void*,
                    AsyncBlock* block) {
  const std::string url_text = xgameruntime::text(url).value_or(std::string());
  LARP_LOG(Debug, "hle", "token and signature: offline", log_arg("url", url_text));
  return xasync::finished(block, &g_token, kFailedToGetToken);
}
Hresult token_size(This, AsyncBlock* block, usize* out) { return xasync::XAsyncGetResultSize(block, out); }
Hresult token_result(This, AsyncBlock* block, usize size, void* buffer, const void**, usize* used) {
  return xasync::XAsyncGetResult(block, &g_token, size, buffer, used);
}

// The user never changes and no device is ever associated, so these
// callbacks are never called.
Hresult register_event(This, const void*, void*, const void*, u64* out) { return put(out, xgameruntime::token()); }
bool unregister_event(This, u64, bool) { return true; }

// No input device belongs to a user.
Hresult find_for_device(This, const void*, Handle*) { return kUserNotFound; }

// Unset slots (no title seen calls them): maximum users, gamer pictures,
// the UTF-16 token calls, issue resolution.
const Methods<35> kVtable = {{
    LARP_HLE_MISSING(0),                      // 0x00 QueryInterface
    LARP_HLE_SLOT(xgameruntime::add_ref),     // 0x08 AddRef
    LARP_HLE_SLOT(xgameruntime::add_ref),     // 0x10 Release: the object is static
    LARP_HLE_SLOT(duplicate),                 // 0x18
    LARP_HLE_SLOT(close_handle),              // 0x20
    LARP_HLE_SLOT(compare),                   // 0x28
    LARP_HLE_MISSING(6),                      // 0x30 maximum users
    LARP_HLE_SLOT(add_async),                 // 0x38
    LARP_HLE_SLOT(add_result),                // 0x40
    LARP_HLE_SLOT(get_local_id),              // 0x48
    LARP_HLE_SLOT(find_by_local_id),          // 0x50
    LARP_HLE_SLOT(get_id),                    // 0x58
    LARP_HLE_SLOT(find_by_id),                // 0x60
    LARP_HLE_SLOT(get_is_guest),              // 0x68
    LARP_HLE_SLOT(get_state),                 // 0x70
    LARP_HLE_SLOT(get_gamertag),              // 0x78 older gamertag slot
    LARP_HLE_MISSING(16),                     // 0x80 gamer picture: begin
    LARP_HLE_MISSING(17),                     // 0x88 result size
    LARP_HLE_MISSING(18),                     // 0x90 result
    LARP_HLE_SLOT(get_age_group),             // 0x98
    LARP_HLE_SLOT(check_privilege),           // 0xa0
    LARP_HLE_SLOT(resolve_privilege_async),   // 0xa8 with UI
    LARP_HLE_SLOT(resolve_privilege_result),  // 0xb0
    LARP_HLE_SLOT(token_async),               // 0xb8 token and signature
    LARP_HLE_SLOT(token_size),                // 0xc0
    LARP_HLE_SLOT(token_result),              // 0xc8
    LARP_HLE_MISSING(26),                     // 0xd0 the same, UTF-16: begin
    LARP_HLE_MISSING(27),                     // 0xd8 result size
    LARP_HLE_MISSING(28),                     // 0xe0 result
    LARP_HLE_MISSING(29),                     // 0xe8 resolve issue with UI: begin
    LARP_HLE_MISSING(30),                     // 0xf0 result
    LARP_HLE_MISSING(31),                     // 0xf8 the same, UTF-16: begin
    LARP_HLE_MISSING(32),                     // 0x100 result
    LARP_HLE_SLOT(register_event),            // 0x108 change event
    LARP_HLE_SLOT(unregister_event),          // 0x110
}};

const Methods<4> kGamertagVtable = {{
    LARP_HLE_MISSING(0),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_SLOT(get_gamertag),  // 0x18
}};

const Methods<6> kDeviceVtable = {{
    LARP_HLE_MISSING(0),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_SLOT(find_for_device),   // 0x18
    LARP_HLE_SLOT(register_event),    // 0x20 device association changed
    LARP_HLE_SLOT(unregister_event),  // 0x28
}};

}  // namespace

const xgameruntime::Object object{kVtable.slots, "user"};
const xgameruntime::Object gamertag_object{kGamertagVtable.slots, "user gamertag"};
const xgameruntime::Object device_object{kDeviceVtable.slots, "user devices"};

namespace {
const Interface kInterfaces[] = {
    {kProvider, kIid, &object},
    // The title (2026) asks with the provider's id; its thunks call the same
    // slots with the same arguments (0x108/0x110 change events).
    {kProvider, kProvider, &object},
    {kProvider, kGamertagIid, &gamertag_object},
    {kDeviceProvider, kDeviceIid, &device_object},
};
}  // namespace

std::span<const xgameruntime::Interface> interfaces() noexcept { return kInterfaces; }

}  // namespace larp::hle::xuser
