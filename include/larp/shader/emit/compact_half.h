#pragma once

#include "larp/shader/emit/bitcode.h"

namespace larp::shader::emit::lower {

// One integer path for normal and subnormal half results. The same expression
// is evaluated on the CPU by the boundary tests and emitted into DXIL.
template <class T, class Constant, class Binary, class GreaterSelect>
T compact_half_bits(T x, bool rtz, Constant k, Binary op, GreaterSelect gt) {
  using bitcode::Bin;
  const T a = op(Bin::And, x, k(0x7fff'ffff));
  const T sign = op(Bin::And, op(Bin::LShr, x, k(16)), k(0x8000));
  const T e = op(Bin::LShr, a, k(23));
  // Clamp the input exponent to [101,113] for the shift. Below 101 even
  // the largest mantissa rounds to zero with a 25-bit shift.
  const T floor = gt(e, k(101), e, k(101));
  const T shift = gt(e, k(113), k(13), op(Bin::Sub, k(126), floor));
  // Above 113 the shift is always 13. Rebase the exponent before rounding
  // so the shift packs both fields and a carry advances the exponent.
  // At 113 the hidden bit is exactly the first half exponent unit.
  const T mant = op(Bin::Or, op(Bin::And, a, k(0x7f'ffff)), k(0x80'0000));
  const T packed = gt(e, k(113), op(Bin::Sub, a, k(0x3800'0000)), mant);
  T q = op(Bin::LShr, packed, shift);
  if (!rtz) {
    // At a halfway point the low bit of the lower neighbor decides.
    const T halfway = op(Bin::Shl, k(1), op(Bin::Sub, shift, k(1)));
    const T bias = op(Bin::Add, op(Bin::Sub, halfway, k(1)), op(Bin::And, q, k(1)));
    q = op(Bin::LShr, op(Bin::Add, packed, bias), shift);
  }
  const T limit = rtz ? k(0x7bff) : k(0x7c00);
  T mag = gt(q, limit, limit, q);
  // Nearest-even already clamps overflow to infinity. Only rounding
  // toward zero has to distinguish infinity from a finite overflow.
  if (rtz) mag = gt(e, k(254), k(0x7c00), mag);
  const T payload = op(Bin::Or, op(Bin::And, op(Bin::LShr, a, k(13)), k(0x3ff)), k(0x7e00));
  mag = gt(a, k(0x7f80'0000), payload, mag);
  return op(Bin::Or, sign, mag);
}

}  // namespace larp::shader::emit::lower
