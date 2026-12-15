// `xgameruntime.dll` (port of larp-hle modules/xgameruntime.rs).
#include "larp/hle/modules/xgameruntime.h"

#include <atomic>
#include <cstring>
#include <format>
#include <mutex>
#include <utility>
#include <vector>

#include "larp/core/log.h"
#include "larp/hle/modules/speech.h"
#include "larp/hle/modules/xasync.h"
#include "larp/hle/modules/xgameui.h"
#include "larp/hle/modules/xnetworking.h"
#include "larp/hle/modules/xpackage.h"
#include "larp/hle/modules/xuser.h"
#include "larp/hle/pending.h"
#if defined(LARP_DIAGNOSTICS)
#include "larp/hle/modules/kernel.h"
#endif

namespace larp::hle::xgameruntime {

std::string to_string(const Guid& guid) {
  const u8* d = guid.data4;
  return std::format("{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}", guid.data1,
                     static_cast<u32>(guid.data2), static_cast<u32>(guid.data3), static_cast<u32>(d[0]),
                     static_cast<u32>(d[1]), static_cast<u32>(d[2]), static_cast<u32>(d[3]), static_cast<u32>(d[4]),
                     static_cast<u32>(d[5]), static_cast<u32>(d[6]), static_cast<u32>(d[7]));
}

u32 add_ref(const Object*) { return 1; }

namespace detail {

Hresult missing_slot(const Object* self, usize slot) {
  // Title code calls methods on objects we handed out.
  const std::string_view area = self->area;
  const std::string slot_text = std::format("{:#x}", slot * 8);
  LARP_LOG(Warn, "hle", "runtime: method not implemented", log_arg("area", area), log_arg("slot", slot_text));
  return xasync::kNotImpl;
}

}  // namespace detail

Hresult put_string(std::string_view text, usize size, u8* buffer, usize* used) {
  const usize len = text.size() + 1;
  if (buffer == nullptr || size < len) return xasync::kNotSufficientBuffer;
  // The buffer holds `size` bytes, checked above.
  if (!text.empty()) std::memcpy(buffer, text.data(), text.size());
  buffer[text.size()] = 0;
  if (used != nullptr) *used = len;
  return kOk;
}

std::optional<std::string> text(const char* s) {
  // The title passes a NUL-terminated string or null.
  if (s == nullptr) return std::nullopt;
  return std::string(s);
}

u64 token() {
  static std::atomic<u64> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

Hresult XGameRuntimeInitialize() {
  LARP_LOG(Debug, "hle", "XGameRuntimeInitialize: called");
  return kOk;
}

void XGameRuntimeUninitialize() { LARP_LOG(Debug, "hle", "XGameRuntimeUninitialize: called"); }

Hresult InitializeApiImpl(u64 version, u64 build) {
  LARP_LOG(Debug, "hle", "InitializeApiImpl: called", log_arg("version", version), log_arg("build", build));
  return kOk;
}

Hresult InitializeApiImplEx(u64 version, u64 build, u64 flags) {
  LARP_LOG(Debug, "hle", "InitializeApiImplEx: called", log_arg("version", version), log_arg("build", build),
           log_arg("flags", flags));
  return kOk;
}

Hresult InitializeApiImplEx2(u64 version, u64 build, u64 flags, const void* options) {
  LARP_LOG(Debug, "hle", "InitializeApiImplEx2: called", log_arg("version", version), log_arg("build", build),
           log_arg("flags", flags), log_arg("options", options));
  return kOk;
}

void UninitializeApiImpl() { LARP_LOG(Debug, "hle", "UninitializeApiImpl: called"); }

Hresult QueryApiImpl(const Guid* provider, const Guid* iid, void** out) {
  // The title passes pointers to GUIDs (null is tolerated).
  if (provider == nullptr || iid == nullptr) return kNotSupported;
#if defined(LARP_DIAGNOSTICS)
  {
    // Each runtime call site once: which title code uses which area, when.
    // (The site is unlimited: our own list keeps it to once per call site.)
    static LogSite site{"hle", "runtime: QueryApiImpl from a new call site", Level::Debug, 1, 0};
    if (log_pass(site)) {
      static std::mutex calls_lock;
      static std::vector<std::string>& calls = *new std::vector<std::string>;
      const std::string from = kernel::callers();
      const std::lock_guard guard(calls_lock);
      bool seen = false;
      for (const std::string& c : calls) seen = seen || c == from;
      if (!seen) {
        const std::string provider_text = to_string(*provider);
        const std::string iid_text = to_string(*iid);
        const LogArg args[] = {log_arg("provider", provider_text), log_arg("iid", iid_text), log_arg("from", from)};
        log_emit(site, std::span<const LogArg>(args));
        calls.push_back(from);
      }
    }
  }
#endif
  // The Rust's AREAS, in its order.
  const std::span<const Interface> areas[] = {
      xasync::interfaces(),
      xuser::interfaces(),
      pending::xsystem_interfaces(),
      pending::xgame_interfaces(),
      pending::storage_interfaces(),
      xnetworking::interfaces(),
      xpackage::interfaces(),
      pending::display_interfaces(),
      pending::xgamesave_interfaces(),
      pending::xstore_interfaces(),
      xgameui::interfaces(),
      speech::interfaces(),
  };
  const Object* found = nullptr;
  for (const std::span<const Interface>& area : areas) {
    for (const Interface& candidate : area) {
      if (found == nullptr && candidate.provider == *provider && candidate.iid == *iid) found = candidate.object;
    }
  }
  if (found != nullptr && out != nullptr) {
    // The title passes room for a pointer.
    *out = const_cast<Object*>(found);
    return kOk;
  }
  static std::mutex queried_lock;
  static std::vector<std::pair<Guid, Guid>>& queried = *new std::vector<std::pair<Guid, Guid>>;
  const std::lock_guard guard(queried_lock);
  bool seen = false;
  for (const auto& pair : queried) seen = seen || (pair.first == *provider && pair.second == *iid);
  if (!seen) {
    queried.emplace_back(*provider, *iid);
    const std::string provider_text = to_string(*provider);
    const std::string iid_text = to_string(*iid);
    LARP_LOG(Warn, "hle", "runtime: API area not implemented", log_arg("provider", provider_text),
             log_arg("iid", iid_text));
  }
  return kNotSupported;
}

void XErrorReport(Hresult hr, const char* message) {
  // A non-null message is a NUL-terminated string.
  const std::string message_text = message != nullptr ? std::string(message) : std::string();
  const std::string hr_text = std::format("{:#010x}", static_cast<u32>(hr));
  LARP_LOG(Warn, "hle", "XErrorReport: the title reports an error", log_arg("hr", hr_text),
           log_arg("message", message_text));
}

HleModule module() {
  static constexpr std::string_view kDlls[] = {"xgameruntime.dll"};
  HleModule out;
  out.name = "xgameruntime";
  out.dlls = kDlls;
  out.exports = {
      LARP_HLE_EXPORT(XGameRuntimeInitialize),
      LARP_HLE_EXPORT(XGameRuntimeUninitialize),
      LARP_HLE_EXPORT(InitializeApiImpl),
      LARP_HLE_EXPORT(InitializeApiImplEx),
      LARP_HLE_EXPORT(InitializeApiImplEx2),
      LARP_HLE_EXPORT(UninitializeApiImpl),
      LARP_HLE_EXPORT(QueryApiImpl),
      LARP_HLE_EXPORT(XErrorReport),
  };
  return out;
}

}  // namespace larp::hle::xgameruntime
