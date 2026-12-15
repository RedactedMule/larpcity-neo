// Accessibility: silent speech synthesis (port of larp-hle modules/speech.rs).
#include "larp/hle/modules/speech.h"

#include <cstring>
#include <string>

#include "larp/core/log.h"
#include "larp/hle/modules/xasync.h"

namespace larp::hle::speech {

namespace {

using xgameruntime::Hresult;
using xgameruntime::Interface;
using xgameruntime::kOk;
using xgameruntime::Methods;
using xgameruntime::Object;
using xgameruntime::put;

using This = const Object*;

// A WAVE file of 16 kHz mono 16-bit PCM with no samples: RIFF size 36, a
// 16-byte format chunk (PCM, 1 channel, 16,000 Hz, 32,000 bytes/s, block 2,
// 16 bits), an empty data chunk.
constexpr u8 kSilence[44] = {
    'R', 'I', 'F', 'F', 0x24, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ', 0x10, 0, 0, 0, 0x01, 0,
    0x01, 0, 0x80, 0x3e, 0, 0, 0, 0x7d, 0, 0, 0x02, 0, 0x10, 0, 'd', 'a', 't', 'a', 0, 0, 0, 0,
};

// Synthesizers and streams hold nothing, so their handles are fixed
// addresses and closing them is free. (Not const: each must keep an address
// of its own.)
u8 g_synthesizer = 0;
u8 g_stream = 0;

// No voice is installed, so the callback never runs.
Hresult enumerate_voices(This, void*, const void*) { return kOk; }
Hresult create(This, const u8** out) { return put(out, &g_synthesizer); }
Hresult close_handle(This, const u8*) { return kOk; }
Hresult set_default_voice(This, const u8*) { return kOk; }
Hresult set_custom_voice(This, const u8*, const char*) { return kOk; }
Hresult create_stream(This, const u8*, const char* words, const u8** out) {
  const std::string words_text = xgameruntime::text(words).value_or(std::string());
  LARP_LOG(Debug, "hle", "speech: silent", log_arg("text", words_text));
  return put(out, &g_stream);
}
Hresult stream_size(This, const u8*, usize* out) { return put(out, sizeof(kSilence)); }
Hresult stream_data(This, const u8*, usize size, u8* buffer, usize* used) {
  if (buffer == nullptr || size < sizeof(kSilence)) return xasync::kNotSufficientBuffer;
  // The buffer holds `size` bytes, checked above.
  std::memcpy(buffer, kSilence, sizeof(kSilence));
  if (used != nullptr) *used = sizeof(kSilence);
  return kOk;
}

const Methods<22> kVtable = {{
    LARP_HLE_MISSING(0),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_MISSING(3),               // 0x18 closed captions
    LARP_HLE_MISSING(4),               // 0x20
    LARP_HLE_MISSING(5),               // 0x28 high contrast
    LARP_HLE_MISSING(6),               // 0x30 speech to text
    LARP_HLE_MISSING(7),               // 0x38
    LARP_HLE_SLOT(enumerate_voices),   // 0x40
    LARP_HLE_SLOT(create),             // 0x48
    LARP_HLE_SLOT(close_handle),       // 0x50
    LARP_HLE_SLOT(set_default_voice),  // 0x58
    LARP_HLE_SLOT(set_custom_voice),   // 0x60
    LARP_HLE_SLOT(create_stream),      // 0x68 from text
    LARP_HLE_SLOT(close_handle),       // 0x70 a stream
    LARP_HLE_SLOT(stream_size),        // 0x78
    LARP_HLE_SLOT(stream_data),        // 0x80
    LARP_HLE_MISSING(17),              // 0x88 speech to text
    LARP_HLE_MISSING(18),              // 0x90
    LARP_HLE_MISSING(19),              // 0x98
    LARP_HLE_MISSING(20),              // 0xa0
    LARP_HLE_SLOT(create_stream),      // 0xa8 from SSML
}};

}  // namespace

const xgameruntime::Object object{kVtable.slots, "accessibility"};

namespace {
const Interface kInterfaces[] = {{kProvider, kIid, &object}};
}  // namespace

std::span<const xgameruntime::Interface> interfaces() noexcept { return kInterfaces; }

}  // namespace larp::hle::speech
