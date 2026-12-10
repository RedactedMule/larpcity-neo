// larp_gpu skinstat.rs: the peds' sun-tan textures as a run shows them.
//
// The title keeps a pool of two 256x256 R10G10B10A2 textures with unordered
// access, created with no contents. A ped that takes one has it cleared by one
// compute pass (later passes update it), and the ped's skin draws read it; a
// ped with none reads a fallback texture. A texture read before any pass wrote
// it shows whatever the host made it with.
//
// Counted here per such texture: draws that read it and commands that write it
// through unordered access, per frame; when each began (by frame, to set
// beside saved frames); reads before any write.
//
// Not wired yet: the Rust's draw calls `read`/`written` and host.rs's
// per-frame report calls `line`; the C++ draw and report do not call them
// yet, so the module counts nothing when the title runs.
#pragma once

#include <string>
#include <vector>

#include "larp/core/base.h"

struct D3D12_RESOURCE_DESC;

namespace larp::gpu::skinstat {

// Whether `desc` is a sun-tan texture's: 256x256, one mip, a 10:10:10:2 format
// (typeless, unorm or uint), unordered access allowed.
[[nodiscard]] bool is(const D3D12_RESOURCE_DESC& desc) noexcept;

// A draw or dispatch reads texture `resource` (the title's object) through a
// shader resource view.
void read(usize resource, const D3D12_RESOURCE_DESC& desc);

// A command writes texture `resource` through an unordered access view.
void written(usize resource, const D3D12_RESOURCE_DESC& desc);

// The lines, per frame: one per texture seen.
void line(double frames);

namespace detail {

// Forgets every texture seen (tests).
void reset();

// The lines `line` logs, taking the per-frame reads and writes (tests).
[[nodiscard]] std::vector<std::string> lines(double frames);

// `read` and `written` at an explicit frame (tests).
void read_at(usize resource, const D3D12_RESOURCE_DESC& desc, u64 frame);
void written_at(usize resource, const D3D12_RESOURCE_DESC& desc, u64 frame);

}  // namespace detail

}  // namespace larp::gpu::skinstat
