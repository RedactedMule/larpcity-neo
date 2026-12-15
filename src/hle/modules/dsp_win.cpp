// dsp.cpp's host call on Windows (dsp_host.h), as it was before it became
// platform-neutral.
#include <windows.h>

#include "dsp_host.h"

namespace larp::hle::dsp::host {

void raise_worker_priority() noexcept { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST); }

}  // namespace larp::hle::dsp::host
