// The ray of an inline ray query, as the lowering emits it (Rust main's emit/rayquery.rs emit_ray_valid and
// emit_trace_ray_inline, 9d77f0d4 #3586 + 3c5225dc #4550): free of the lowering so tests can build them alone.
#pragma once

#include <array>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/shader.h"

namespace larp::shader::emit {

// NVIDIA and other hosts retain the original ordered t min <= t max and unchanged t min.
// AMD uses the guarded interval (every input ordered, max(t min, +0) <= t max), with +0 for a
// negative one where `clamp_tmin`, in block `c`. The endpoints are compared as their bits (ordered integers, -0
// as +0), so the check agrees with the range traced also where float compares flush subnormals; no FMax.
[[nodiscard]] std::pair<bitcode::V, bitcode::V> emit_ray_valid(shader::Shader& s, usize c, bitcode::V tmin,
                                                               bool clamp_tmin, bitcode::V tmax,
                                                               std::array<bitcode::V, 3> origin,
                                                               std::array<bitcode::V, 3> direction, bool amd);

// `rayQuery_TraceRayInline` in `block`, with `tmin` as the ray's t min (the clamped one emit_ray_valid gives).
// Returns its arguments after the opcode: rq, handle, flags, mask, origin (3), t min, direction (3), t max.
std::vector<bitcode::V> emit_trace_ray_inline(shader::Shader& s, usize block, bitcode::V rq, bitcode::V handle,
                                              bitcode::V flags, bitcode::V mask, std::array<bitcode::V, 3> origin,
                                              bitcode::V tmin, std::array<bitcode::V, 3> direction,
                                              bitcode::V tmax);

namespace lower::detail {

// Values for end_guarded, paired with their defaults outside the trace.
// A plain query joins an invalid ray, a miss and a hit. A query with a
// candidate loop already runs inside the trace guard and joins at block.
using RayAnswers = std::vector<std::pair<bitcode::V, bitcode::V>>;
[[nodiscard]] RayAnswers ray_result(shader::Shader& s, usize start, usize done, usize join, bitcode::V rq,
                                    bitcode::V hit, bitcode::V fls, bitcode::V no_t, bool needs_t, bool guarded);
[[nodiscard]] RayAnswers committed_result(shader::Shader& s, usize& block, bitcode::V rq, bitcode::V hit,
                                          bool needs_bary, bool guarded);

}  // namespace lower::detail

}  // namespace larp::shader::emit
