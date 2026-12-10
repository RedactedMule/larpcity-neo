// larp_gpu aftermath.rs: NVIDIA's Aftermath on Windows (LARP_AFTERMATH=<folder>):
// the card driver's own record of a fault, taken by the program itself.
//
// For a device that asked, the driver keeps what the card was at when it
// stopped, and NVIDIA's library (GFSDK_Aftermath_Lib.x64.dll) is handed the
// record as a dump. The folder then holds the dump, the dump decoded as JSON,
// and the driver's line tables of the shaders in it. Active only when the
// switch is set; nothing is loaded without it, and not under Wine.
#pragma once

#include <string>
#include <string_view>

#include "larp/core/base.h"

struct ID3D12Device;

namespace larp::gpu::aftermath {

// Whether Aftermath is asked for: the dumps' folder is set and this is not
// Wine. Host objects are then named.
[[nodiscard]] bool wanted();

// Loads the library and enables crash dumps, if wanted; says why not. Before
// the host device is made: the library takes no device made earlier.
void enable();

// Asks the driver for its features on the host device just made.
void initialize(ID3D12Device* device);

// After the host device was found removed: waits until the driver handed its
// dump over and it was written, so the process does not end under it.
void wait_dump();

// Fills ReportHooks::aftermath_wait_dump.
void install();

namespace detail {

// Forgets the folder decision and a library enabled by a test.
void reset();

// GFSDK_Aftermath_SUCCEED.
[[nodiscard]] bool ok(u32 result) noexcept;

// A GFSDK_Aftermath_Result for the log.
[[nodiscard]] std::string said(u32 result);

// The local time as <date>_<time>, as the crash-dump monitor names dumps.
[[nodiscard]] std::string stamp();

// The dumps' folder, if wanted (empty otherwise).
[[nodiscard]] std::string folder_text();

}  // namespace detail

}  // namespace larp::gpu::aftermath
