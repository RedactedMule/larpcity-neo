#pragma once

#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/container.h"
#include "larp/shader/emit/emit.h"

namespace larp::shader::emit {

// Recover the declared output size from translated DXIL, including a
// cached translation. Missing or inconsistent metadata gives no answer.
[[nodiscard]] std::optional<u64> declared_mesh_bytes(std::span<const u8> dxil);

// Pipeline specialization. Both stages belong to the same
// pipeline. Never install either as a generic translation for its hash.
struct MeshPair {
  HostShader mesh;
  HostShader pixel;
  usize removed = 0;
};
[[nodiscard]] std::optional<MeshPair> link_mesh(std::span<const u8> mesh, std::span<const u8> pixel,
                                                bool pack_columns = false, bool quad_masked = false);

namespace bitcode {
// Each entry maps an old signature element to its retained ID, or
// to kOmitted. A nonzero column mask packs the retained components in
// increasing order within the original row, preserving the starting column.
inline constexpr u32 kOmitted = ~u32{0};
bool remap_signature(Module& m, std::span<const u32> ids, bool pixel, std::span<const u8> masks = {});
}
}  // namespace larp::shader::emit
