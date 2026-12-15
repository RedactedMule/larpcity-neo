// The host call of dsp.cpp, one per platform (dsp_win.cpp on Windows); not
// part of the module's interface.
#pragma once

namespace larp::hle::dsp::host {

// The calling thread (a connection's worker) at the highest normal priority.
void raise_worker_priority() noexcept;

}  // namespace larp::hle::dsp::host
