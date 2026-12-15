// XNetworking (port of larp-hle modules/xnetworking.rs).
#include "larp/hle/modules/xnetworking.h"

#include <string>

#include "larp/core/log.h"
#include "larp/hle/modules/xasync.h"

namespace larp::hle::xnetworking {

namespace {

using xasync::AsyncBlock;
using xgameruntime::Hresult;
using xgameruntime::Interface;
using xgameruntime::Methods;
using xgameruntime::Object;
using xgameruntime::put;

using This = const Object*;

// The documented default for the preferred local UDP multiplayer port.
constexpr u16 kUdpPort = 3074;

// Initialized, no connectivity (level 1), cost unknown (0).
constexpr ConnectivityHint kOffline{1, 0, 0, true, false, false, false};

Hresult udp_port(This, u16* out) { return put(out, kUdpPort); }

// Identities tell our calls apart from other calls on the same block. (Not
// const: each must keep an address of its own.)
char g_port = 0;
char g_security = 0;

Hresult udp_port_async(This, AsyncBlock* block) {
  return xasync::finished_with(block, &g_port, xasync::bytes(kUdpPort));
}
Hresult udp_port_result(This, AsyncBlock* block, u16* out) { return xasync::result(block, &g_port, out); }

// The allow list comes from the service: unreachable offline.
Hresult security_info_async(This, const char* url, AsyncBlock* block) {
  const std::string url_text = xgameruntime::text(url).value_or(std::string());
  LARP_LOG(Debug, "hle", "security information: offline", log_arg("url", url_text));
  return xasync::finished(block, &g_security, kUnreachable);
}
Hresult security_info_size(This, AsyncBlock* block, usize* out) { return xasync::XAsyncGetResultSize(block, out); }
Hresult security_info_result(This, AsyncBlock* block, usize size, usize* used, u8* buffer, const void**) {
  return xasync::XAsyncGetResult(block, &g_security, size, buffer, used);
}

// No security information can exist offline, so no certificate passes.
Hresult verify_certificate(This, void*, const void*) { return kUnreachable; }

Hresult connectivity_hint(This, ConnectivityHint* out) { return put(out, kOffline); }

// The hint never changes offline, so the callback never runs.
Hresult register_hint_changed(This, const void*, void*, const void*, u64* out) {
  return put(out, xgameruntime::token());
}
bool unregister_hint_changed(This, u64, bool) { return true; }

const Methods<18> kVtable = {{
    LARP_HLE_MISSING(0),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_SLOT(udp_port),                 // 0x18
    LARP_HLE_SLOT(udp_port_async),           // 0x20
    LARP_HLE_SLOT(udp_port_result),          // 0x28
    LARP_HLE_MISSING(6),                     // 0x30 port changed
    LARP_HLE_MISSING(7),                     // 0x38
    LARP_HLE_SLOT(security_info_async),      // 0x40
    LARP_HLE_SLOT(security_info_size),       // 0x48
    LARP_HLE_SLOT(security_info_result),     // 0x50
    LARP_HLE_MISSING(11),                    // 0x58 the same for UTF-16 URLs
    LARP_HLE_MISSING(12),                    // 0x60
    LARP_HLE_MISSING(13),                    // 0x68
    LARP_HLE_SLOT(verify_certificate),       // 0x70
    LARP_HLE_SLOT(connectivity_hint),        // 0x78
    LARP_HLE_SLOT(register_hint_changed),    // 0x80 hint changed (never)
    LARP_HLE_SLOT(unregister_hint_changed),  // 0x88
}};

}  // namespace

const xgameruntime::Object object{kVtable.slots, "networking"};

namespace {
const Interface kInterfaces[] = {{kProvider, kProvider, &object}, {kProvider, kIid2026, &object}};
}  // namespace

std::span<const xgameruntime::Interface> interfaces() noexcept { return kInterfaces; }

}  // namespace larp::hle::xnetworking
