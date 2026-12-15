// Where every thread is (port of larp-loader stacks.rs):
// `LARP_STACKS=<seconds>[,<seconds>...]` prints each thread's unwound stack
// as `module+rva` that many seconds after dump_stacks_on_schedule, to find
// what a title waits on.
#pragma once

#include <string_view>
#include <vector>

#include "larp/core/base.h"

namespace larp::stacks {

// Prints every other thread's stack to stderr. Each thread is suspended
// only while its context is read and its stack (512 KiB at most) copied
// into a buffer allocated beforehand (it may hold the heap lock); the copy
// is unwound after the resume (crash::unwind_copy).
void dump_stacks();

// Reads LARP_STACKS and, if set, starts a thread that prints every thread's
// stack at each listed time (seconds from now).
void dump_stacks_on_schedule();

namespace detail {
// The comma-separated seconds of LARP_STACKS as sorted nanoseconds. A
// negative time is 0; one that is not finite or that no 64-bit count of
// seconds holds is kNever (the Rust's Duration::MAX). What is no number is
// left out.
inline constexpr u64 kNever = ~u64{0};
[[nodiscard]] std::vector<u64> parse_times(std::string_view list);
// The schedule's loop: waits for each time (nanoseconds from `start_ns`, thread::now_ns's clock; kNever: for good)
// and calls dump_stacks. Runs on the thread the caller made for it.
void run_schedule(const std::vector<u64>& times, u64 start_ns);
}  // namespace detail

}  // namespace larp::stacks
