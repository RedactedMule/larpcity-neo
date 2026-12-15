// What replay.cpp shares with the platform part (replay_win.cpp).
#pragma once

#include <atomic>

#include "larp/core/base.h"

extern "C" {
// In: r11 = the function's Entry; everything else as the function's caller left it. The thunk is title code
// (Win64): it reads the two words below and calls the four larp_replay_* helpers.
void larp_replay_thunk();

// Where the thread's TLS array holds the title's block (the index by 8), and the offset in the block of the flag
// byte. Read by the thunk.
extern std::atomic<larp::uptr> larp_replay_tls_slot;
extern std::atomic<larp::uptr> larp_replay_flag_at;
}

namespace larp::replay::detail {

// The host updates one 32-bit dirty word concurrently with its owner.
void mark_dirty(uptr address, u32 bits) noexcept;

// A detoured function: what runs it as it was. The thunk reads this at +0.
struct Entry {
  std::atomic<uptr> original{0};
  // Not 0: the function is not run again; these bits are set in the added
  // slots' dirty words after it instead (off a recording thread it stores
  // to the first slot only and marks every slot).
  u32 dirty = 0;
};

// The calling thread's block of the title's static TLS (the TEB's pointer to the thread's TLS array, then the
// slot of the title's index). Per platform.
[[nodiscard]] uptr block() noexcept;

}  // namespace larp::replay::detail
