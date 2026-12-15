// `larp run` (port of apps/larp run.rs).
#pragma once

#include "cli.h"

namespace larp::app {

namespace nvprofile {
struct StartHeap;
}

// Prepares, maps and binds the title executable; with `execute`, runs it and
// waits for it. The process's exit code.
int run(const RunArgs& args, const nvprofile::StartHeap& heap);

}  // namespace larp::app
