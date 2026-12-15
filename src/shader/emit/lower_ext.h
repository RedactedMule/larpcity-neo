// Types of the submodules of lower.rs (emit/rayquery.rs, emit/intersect.rs,
// emit/halves.rs, emit/lower/perm.rs) that `Lower` and its methods name.
// Included by lower_impl.h before `struct Lower`; the methods themselves are
// declared in lower_ext_methods.inc.
#pragma once

#include <array>
#include <optional>

#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/sites.h"
#include "larp/shader/ir.h"
#include "larp/shader/resource.h"

namespace larp::shader::emit::lower {

struct Readers;

// ---- rayquery.rs ----

// `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` (`0x200`): all BLASes built by the GPU layer's
// ray tracing contain triangle geometry only (no procedural AABBs), so setting this static
// flag lets the GPU driver/RT cores take the hardware triangle-only traversal fast path.
inline constexpr u32 kRayFlagSkipProceduralPrimitives = 0x200;

// What `Lower::ray_query` gives.
struct Traced {
  // Whether it hit (false in lanes it does not run).
  bitcode::V hit{};
  // The committed t (0 where it did not hit), when the site gives it.
  std::optional<bitcode::V> t;
};

// A site's structure and ray (`Lower::site_ray`; rayquery.rs `Ray`).
struct SiteRay {
  bitcode::V handle{};
  bitcode::V tmax{};
  std::array<bitcode::V, 3> origin{};
  std::array<bitcode::V, 3> direction{};
  bitcode::V tmin{};
  // Whether t min can be negative (not a constant +0 or above): clamped to +0 before the trace (9d77f0d4).
  bool clamp_tmin = false;
  // As dwords: origin, direction, t min, t max.
  std::array<bitcode::V, 8> ray{};
};

// The query of a site with a candidate body, from its trace at E to its committed hit at
// X' (`Kind::Trace`).
struct OpenQuery {
  bitcode::V rq{};
  // Whether the lane traced (in E's guard, with a valid ray).
  bitcode::V traced{};
  // The ray as traced, as dwords: origin, direction, t min, t max.
  std::array<bitcode::V, 8> ray{};
};

// ---- intersect.rs ----

// Where the instruction's node is.
struct NodeAt {
  enum Kind : u8 {
    // At this byte (`byte`) of a raw buffer of the host (`handle`).
    Buffer,
    // In title memory: the raw view of the host copy holding the node's first 64 bytes and
    // the node's byte in it (`Lower::memory`), and the node's address (`low`, `high`), for
    // the second half of a 128-byte node.
    Memory,
  };
  Kind kind = Buffer;
  bitcode::V handle{};
  bitcode::V byte{};
  bitcode::V low{};
  bitcode::V high{};
};

// The ray operands, as floats (intersect.rs `Ray`).
struct BvhRay {
  bitcode::V extent{};
  std::array<bitcode::V, 3> origin{};
  std::array<bitcode::V, 3> direction{};
  std::array<bitcode::V, 3> inverse{};
};

// ---- halves.rs ----

// Whether every use of `value` reads one 16-bit half of it as a half float
// (`Lower::read_only_as_halves`).
[[nodiscard]] bool read_only_as_halves_with(const ir::Program& p, const Readers& readers, ir::Value value);

// ---- lower/perm.rs ----

// What one result byte of `v_perm_b32` is, for a constant selector byte.
struct Byte {
  enum Kind : u8 {
    // Byte `j` of `src0` (`src` true) or `src1` (`src` false).
    Data,
    // Sign of bit 15 (`high` false) or bit 31 (`high` true) of `src0` (`src` true) or `src1`
    // (`src` false).
    Sign,
    Zero,
    Ones,
  };
  Kind kind = Zero;
  bool src = false;
  u32 j = 0;
  bool high = false;
  friend constexpr bool operator==(const Byte&, const Byte&) = default;
};
[[nodiscard]] Byte byte(u32 pick);

}  // namespace larp::shader::emit::lower
