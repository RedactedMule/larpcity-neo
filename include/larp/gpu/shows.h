// larp_gpu shows.rs: what each host descriptor shows, and the descriptors
// that show a host object the host has destroyed.
//
// A descriptor holds no reference: a slot that shows a texture stays as it
// was written when the texture is destroyed, and a program that reads it then
// reads memory the card has unmapped, a page fault of the card. The layer
// keeps a slot's texture alive by a reference beside the slot; this record
// does not rest on those references. Every write of a view descriptor tells
// it the object written, and the host tells it each such object's end. A
// descriptor that shows the object then is one the references missed: it is
// said with the place that wrote it, counted until it is written again, and
// said again when a stage's list of slots names it.
//
// In the Rust these functions are compiled only with the diagnostics feature;
// here they are always built, and `install()` fills the hooks that already
// exist for them. `install()` has no production caller yet: `install_gpu()`
// does not run it, so nothing here runs when the title runs. Once something
// installs it, `wrote` reaches the present hooks, while the host's destruction
// path and the draw's slot lists still have to call `gone` and `listed`.
#pragma once

#include <array>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"

struct ID3D12Resource;

namespace larp::gpu::shows {

// The shape the host's note of an object's end carries for this record.
inline constexpr std::string_view kWhat = "an object a descriptor showed";

// A host view heap was made: its first handle, the handles' step, and the
// ends of its title slots, single slots and staged views. The heap starts
// null: what the record has of handles in its range is dropped.
void heap(usize cpu, u32 step, std::array<u32, 3> ends);

// The descriptor at `cpu` was written by `what`, showing `object` (null: no
// host object: a null view, a constant view, a structure's). The object's
// first descriptor also asks the host to watch its end.
void wrote(usize cpu, ID3D12Resource* object, const char* what);

// The host destroyed `object` (`shape`: what it was). Called on whatever
// thread let go of its last reference.
void gone(usize object, std::string_view shape);

// Whether any descriptor shows a destroyed object now.
[[nodiscard]] bool stale_any() noexcept;

// A bind of a program reads the list of slots `words` (a word with its top
// bit set is no slot); `cpu_at` gives a slot's handle. Said for each stale
// descriptor a list names, once.
void listed(std::span<const u32> words, const std::function<usize(u32)>& cpu_at,
            const std::function<std::string()>& program);

// The report's line: the counts since the start and the stale descriptors
// now, by where they are and what wrote them. Nothing until an object has
// been destroyed while a descriptor showed it.
void line();

// Fills PresentHooks::shows_wrote only. GoneHooks::watch_shown is the
// host's to fill (it carries the shape), and the host's destruction path
// still calls `gone` itself when it lands.
void install();

namespace detail {

// Forgets every heap, descriptor and count (tests).
void reset();

// The functions above at an explicit frame (tests), with the object already
// resolved to its handle and shape (no ID3D12Resource call).
void wrote_at(usize cpu, usize object, std::string_view shape, const char* what, u64 frame);
void gone_at(usize object, std::string_view shape, u64 frame);

// The text `line` logs, in one string (tests); empty when it logs nothing.
[[nodiscard]] std::string line_text();

}  // namespace detail

}  // namespace larp::gpu::shows
