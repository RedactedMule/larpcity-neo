// Compile-time algebraic/IEEE-754 soundness proofs (consteval) and an
// end-to-end LLVM 3.7 DXIL bitcode concrete interpreter + differential
// translation validator for Module::optimise (src/shader/emit/opt.cpp) and
// Module::write (src/shader/emit/bitcode.cpp).
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/core/hash.h"
#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/rayquery.h"

using namespace larp;
namespace bc = larp::shader::emit::bitcode;
namespace em = larp::shader::emit;

namespace {

// ---------------------------------------------------------------------------
// Part 1: Pure consteval IEEE-754 bit-level model & abstract-domain proofs
// ---------------------------------------------------------------------------

consteval bool soft_f32_is_nan(u32 b) noexcept {
  return ((b & 0x7f80'0000u) == 0x7f80'0000u) && ((b & 0x007f'ffffu) != 0u);
}

consteval bool soft_f32_is_inf(u32 b) noexcept {
  return (b & 0x7fff'ffffu) == 0x7f80'0000u;
}

consteval bool soft_f32_is_zero(u32 b) noexcept {
  return (b & 0x7fff'ffffu) == 0u;
}

// Total order on finite/infinite non-NaN IEEE-754 floats (with -0.0 == +0.0).
consteval int soft_f32_order(u32 a, u32 b) noexcept {
  if (soft_f32_is_zero(a) && soft_f32_is_zero(b)) return 0;
  const bool sa = (a >> 31) != 0;
  const bool sb = (b >> 31) != 0;
  if (sa != sb) return sa ? -1 : 1;
  if (a == b) return 0;
  const bool less_mag = (a & 0x7fff'ffffu) < (b & 0x7fff'ffffu);
  return sa ? (less_mag ? 1 : -1) : (less_mag ? -1 : 1);
}

consteval bool soft_f32_cmp(u8 pred, u32 a, u32 b) noexcept {
  const bool uno = soft_f32_is_nan(a) || soft_f32_is_nan(b);
  if (pred == bc::pred::kFalse) return false;
  if (pred == bc::pred::kTrue) return true;
  if (pred == bc::pred::kOrd) return !uno;
  if (pred == bc::pred::kUno) return uno;
  if (uno) {
    return pred == bc::pred::kUeq || pred == bc::pred::kUgt || pred == bc::pred::kUge ||
           pred == bc::pred::kUlt || pred == bc::pred::kUle || pred == bc::pred::kUne;
  }
  const int ord = soft_f32_order(a, b);
  switch (pred) {
    case bc::pred::kOeq:
    case bc::pred::kUeq: return ord == 0;
    case bc::pred::kOgt:
    case bc::pred::kUgt: return ord > 0;
    case bc::pred::kOge:
    case bc::pred::kUge: return ord >= 0;
    case bc::pred::kOlt:
    case bc::pred::kUlt: return ord < 0;
    case bc::pred::kOle:
    case bc::pred::kUle: return ord <= 0;
    case bc::pred::kOne:
    case bc::pred::kUne: return ord != 0;
    default: return false;
  }
}

// Bit-exact IEEE-754 round-to-nearest-even f32 multiply (handles NaN, Inf, +/-0,
// subnormals, and normals without triggering host constexpr FP traps).
consteval u32 soft_f32_mul(u32 a, u32 b) noexcept {
  const u32 sign = (a ^ b) & 0x8000'0000u;
  if (soft_f32_is_nan(a)) return a | 0x0040'0000u;
  if (soft_f32_is_nan(b)) return b | 0x0040'0000u;
  if ((soft_f32_is_inf(a) && soft_f32_is_zero(b)) || (soft_f32_is_zero(a) && soft_f32_is_inf(b))) {
    return 0x7fc0'0000u;
  }
  if (soft_f32_is_inf(a) || soft_f32_is_inf(b)) return sign | 0x7f80'0000u;
  if (soft_f32_is_zero(a) || soft_f32_is_zero(b)) return sign;

  int ea = static_cast<int>((a >> 23) & 0xffu);
  int eb = static_cast<int>((b >> 23) & 0xffu);
  u32 ma = a & 0x007f'ffffu;
  u32 mb = b & 0x007f'ffffu;
  if (ea == 0) {
    ea = 1;
    while ((ma & 0x0080'0000u) == 0u) {
      ma <<= 1;
      --ea;
    }
  } else {
    ma |= 0x0080'0000u;
  }
  if (eb == 0) {
    eb = 1;
    while ((mb & 0x0080'0000u) == 0u) {
      mb <<= 1;
      --eb;
    }
  } else {
    mb |= 0x0080'0000u;
  }

  int exp = ea + eb - 127;
  u64 prod = u64{ma} * u64{mb};  // 48-bit product, bit 47 or 46 set.
  if ((prod & (u64{1} << 47)) != 0) {
    const u64 sticky = prod & 1ull;
    prod = (prod >> 1) | sticky;
    ++exp;
  }
  // Now bit 46 is the leading 1; fraction is bits 45..23, round bits 22..0.
  if (exp >= 255) return sign | 0x7f80'0000u;
  if (exp <= 0) {
    const int shift = 1 - exp;
    if (shift >= 48) return sign;
    const u64 mask = (u64{1} << shift) - 1ull;
    const u64 sticky = (prod & mask) != 0 ? 1ull : 0ull;
    prod = (prod >> shift) | sticky;
    exp = 0;
  }
  u32 mant = static_cast<u32>((prod >> 23) & 0x007f'ffffu);
  const u32 rem = static_cast<u32>(prod & 0x007f'ffffu);
  if (rem > 0x0040'0000u || (rem == 0x0040'0000u && (mant & 1u) != 0u)) {
    ++mant;
    if (mant == 0x0080'0000u) {
      mant = 0;
      ++exp;
      if (exp >= 255) return sign | 0x7f80'0000u;
    }
  }
  return sign | (static_cast<u32>(exp) << 23) | mant;
}

consteval bool verify_zero_pair_for_k(u32 k) {
  constexpr std::array<u32, 16> kVals = {
      0x0000'0000u,  // +0.0
      0x8000'0000u,  // -0.0
      0x0000'0001u,  // +min_subnormal
      0x8000'0001u,  // -min_subnormal
      0x007f'ffffu,  // +max_subnormal
      0x3f00'0000u,  // +0.5
      0xbf00'0000u,  // -0.5
      0x3f80'0000u,  // +1.0
      0xbf80'0000u,  // -1.0
      0x4010'0000u,  // +2.25
      0xc010'0000u,  // -2.25
      0x7f7f'ffffu,  // +max_normal
      0xff7f'ffffu,  // -max_normal
      0x7f80'0000u,  // +Inf
      0xff80'0000u,  // -Inf
      0x7fc0'0001u,  // qNaN
  };
  constexpr std::array<u8, 14> kPreds = {
      bc::pred::kOeq, bc::pred::kOgt, bc::pred::kOge, bc::pred::kOlt, bc::pred::kOle,
      bc::pred::kOne, bc::pred::kOrd, bc::pred::kUno, bc::pred::kUeq, bc::pred::kUgt,
      bc::pred::kUge, bc::pred::kUlt, bc::pred::kUle, bc::pred::kUne,
  };

  for (const u32 x : kVals) {
    const u32 prod = soft_f32_mul(k, x);
    const u32 p_orig = soft_f32_cmp(bc::pred::kOeq, x, 0u) ? 0u : prod;
    const u32 p_opt = prod;

    // 1. Every IEEE-754 comparison predicate sees identical truth values.
    for (const u32 y : kVals) {
      for (const u8 pr : kPreds) {
        if (soft_f32_cmp(pr, p_orig, y) != soft_f32_cmp(pr, p_opt, y)) return false;
        if (soft_f32_cmp(pr, y, p_orig) != soft_f32_cmp(pr, y, p_opt)) return false;
      }
      // 2. Chained legacy zero-pair multiply: ((p == 0) || (y == 0)) ? +0.0 : p * y
      // is bit-identical across all 16 x 16 IEEE-754 pairs (including y = +/-Inf, qNaN).
      const bool g_orig = soft_f32_cmp(bc::pred::kOeq, p_orig, 0u) || soft_f32_cmp(bc::pred::kOeq, y, 0u);
      const bool g_opt = soft_f32_cmp(bc::pred::kOeq, p_opt, 0u) || soft_f32_cmp(bc::pred::kOeq, y, 0u);
      if (g_orig != g_opt) return false;
      const u32 q_orig = g_orig ? 0u : soft_f32_mul(p_orig, y);
      const u32 q_opt = g_opt ? 0u : soft_f32_mul(p_opt, y);
      if (q_orig != q_opt) return false;
    }
  }
  return true;
}
static_assert(verify_zero_pair_for_k(0x3e00'0000u));  // +0.125
static_assert(verify_zero_pair_for_k(0xc020'0000u));  // -2.5
static_assert(verify_zero_pair_for_k(0x4180'0000u));  // +16.0
static_assert(verify_zero_pair_for_k(0xbf80'0000u));  // -1.0
// Negative theorem A: Bitcast observes -0.0 when x = +0.0 and K < 0 (0x0 vs 0x80000000).
static_assert((soft_f32_cmp(bc::pred::kOeq, 0u, 0u) ? 0u : soft_f32_mul(0xc020'0000u, 0u)) !=
              soft_f32_mul(0xc020'0000u, 0u));
// Negative theorem B: K = +Inf is unsound even for Cmp when x = +0.0 (+0.0 vs NaN).
static_assert(soft_f32_cmp(bc::pred::kOrd, 0u, 0u) !=
              soft_f32_cmp(bc::pred::kOrd, soft_f32_mul(0x7f80'0000u, 0u), soft_f32_mul(0x7f80'0000u, 0u)));

consteval bool verify_guard_sharing_theorems() {
  constexpr u32 kX = 0x1234'5678u;
  constexpr u32 kY = 0x7fc0'0001u;
  for (int mask = 0; mask < 16; ++mask) {
    const bool on_true = (mask & 1) != 0;
    const bool common_is_x = (mask & 2) != 0;
    const bool gate = (mask & 4) != 0;
    const bool test = (mask & 8) != 0;

    const u32 common = common_is_x ? kX : kY;
    const u32 child = test ? kX : kY;
    const u32 orig = on_true ? (gate ? child : common) : (gate ? common : child);

    const bool fallback = common_is_x;
    const bool pred = on_true ? (gate ? test : fallback) : (gate ? fallback : test);
    const u32 factored = pred ? kX : kY;
    if (orig != factored) return false;
  }
  return true;
}
static_assert(verify_guard_sharing_theorems());

struct AbstractRange {
  u64 high = 0xffff'ffffu;
  unsigned zeros = 0;
};

consteval AbstractRange range_const(u32 n) noexcept {
  return {n, (n & 1u) ? 0u : (n & 2u) ? 1u : 2u};
}
consteval AbstractRange range_add(AbstractRange a, AbstractRange b) noexcept {
  constexpr u64 kTop = 0xffff'ffffu;
  return {a.high + b.high < kTop ? a.high + b.high : kTop, a.zeros < b.zeros ? a.zeros : b.zeros};
}
consteval AbstractRange range_mul(AbstractRange a, AbstractRange b) noexcept {
  constexpr u64 kTop = 0xffff'ffffu;
  return {a.high * b.high < kTop ? a.high * b.high : kTop, (a.zeros + b.zeros) < 2u ? (a.zeros + b.zeros) : 2u};
}
consteval AbstractRange range_and(AbstractRange a, AbstractRange b) noexcept {
  return {a.high < b.high ? a.high : b.high, a.zeros > b.zeros ? a.zeros : b.zeros};
}
consteval AbstractRange range_shl(AbstractRange a, unsigned s) noexcept {
  constexpr u64 kTop = 0xffff'ffffu;
  const u64 shifted = a.high << s;
  return {shifted < kTop ? shifted : kTop, (a.zeros + s) < 2u ? (a.zeros + s) : 2u};
}
consteval AbstractRange range_lshr(AbstractRange a, unsigned s) noexcept {
  return {a.high >> s, a.zeros > s ? a.zeros - s : 0u};
}
consteval bool range_contains(AbstractRange r, u32 concrete) noexcept {
  const u32 align_mask = r.zeros == 0 ? 0u : ((1u << r.zeros) - 1u);
  return u64{concrete} <= r.high && (concrete & align_mask) == 0u;
}

consteval bool verify_address_range_theorems() {
  constexpr std::array<u32, 12> kW = {
      0u, 1u, 2u, 3u, 4u, 8u, 12u, 16u, 0x7ffe'fffcu, 0x7fff'0000u, 0x8000'0000u, 0xffff'ffffu,
  };
  for (const u32 a : kW) {
    const AbstractRange ra = range_const(a);
    if (!range_contains(ra, a)) return false;
    for (unsigned s : {0u, 1u, 2u, 4u, 16u, 31u}) {
      if (!range_contains(range_shl(ra, s), static_cast<u32>(u64{a} << s))) return false;
      if (!range_contains(range_lshr(ra, s), a >> s)) return false;
    }
    for (const u32 b : kW) {
      const AbstractRange rb = range_const(b);
      if (!range_contains(range_add(ra, rb), a + b)) return false;
      if (!range_contains(range_mul(ra, rb), a * b)) return false;
      if (!range_contains(range_and(ra, rb), a & b)) return false;
    }
  }
  // Wrapped 32-bit product (0x80000000 * 2 == 0 mod 2^32) MUST saturate high to 0xffffffff
  // so widen_smem never assumes base + 12 <= 0x7fff0000 on an overflowing expression!
  const AbstractRange wrapped = range_mul(AbstractRange{0x8000'0000u, 0}, range_const(4u));
  return wrapped.high == 0xffff'ffffu && wrapped.zeros == 2u;
}
static_assert(verify_address_range_theorems());

// ---------------------------------------------------------------------------
// Part 2: Unabbreviated LLVM 3.7 DXIL Bitcode Reader & Concrete Interpreter
// ---------------------------------------------------------------------------

class BitReader {
 public:
  explicit BitReader(std::span<const u8> bytes) : bytes_(bytes) {}

  [[nodiscard]] bool ok() const noexcept { return ok_; }
  [[nodiscard]] usize word_pos() const noexcept { return bit_pos_ / 32; }
  [[nodiscard]] bool at_end() const noexcept { return bit_pos_ >= bytes_.size() * 8; }

  u64 read(u32 width) noexcept {
    if (width == 0) return 0;
    if (bit_pos_ + width > bytes_.size() * 8) {
      ok_ = false;
      return 0;
    }
    u64 out = 0;
    for (u32 k = 0; k < width; ++k) {
      const usize b = (bit_pos_ + k) >> 3;
      const u32 s = (bit_pos_ + k) & 7u;
      out |= u64{(bytes_[b] >> s) & 1u} << k;
    }
    bit_pos_ += width;
    return out;
  }

  u64 vbr(u32 width) noexcept {
    const u64 hi = u64{1} << (width - 1);
    u64 out = 0;
    u32 shift = 0;
    for (;;) {
      const u64 chunk = read(width);
      if (!ok_) return 0;
      out |= (chunk & (hi - 1)) << shift;
      if ((chunk & hi) == 0) return out;
      shift += width - 1;
      if (shift >= 64) {
        ok_ = false;
        return 0;
      }
    }
  }

  void align32() noexcept { bit_pos_ = (bit_pos_ + 31) & ~usize{31}; }

  void seek_word(usize word_idx) noexcept {
    if (word_idx * 4 > bytes_.size()) {
      ok_ = false;
      return;
    }
    bit_pos_ = word_idx * 32;
  }

 private:
  std::span<const u8> bytes_;
  usize bit_pos_ = 0;
  bool ok_ = true;
};

i64 decode_signed_vbr(u64 enc) noexcept {
  const u64 mag = enc >> 1;
  return (enc & 1ull) != 0 ? -static_cast<i64>(mag) : static_cast<i64>(mag);
}

struct IrType {
  enum Kind : u8 { Void, Int, Float, Half, Double, Ptr, Array, Struct, Func } kind = Void;
  u32 bits_or_len = 0;
  u32 elem_or_ret = 0;
  std::vector<u32> fields;
};

struct IrVal {
  u64 scalar = 0;
  std::array<u64, 4> agg{};
};

struct IrInst {
  enum Kind : u8 {
    Bin,
    Cast,
    Cmp,
    Select,
    Extract,
    Call,
    Phi,
    Gep,
    Load,
    Store,
    AtomicRmw,
    CmpXchg,
  } kind = Bin;
  u32 dst = 0xFFFF'FFFFu;
  u32 ty_id = 0;
  u32 code = 0;
  u32 a = 0, b = 0, c = 0;
  std::vector<u32> args;
  std::vector<std::pair<u32, usize>> incoming;
};

struct IrTerm {
  enum Kind : u8 { Ret, Br, CondBr } kind = Ret;
  u32 cond = 0;
  usize taken = 0;
  usize other = 0;
};

struct IrBlock {
  std::vector<IrInst> phis;
  std::vector<IrInst> body;
  IrTerm term{};
};

struct DecodedModule {
  std::vector<IrType> types;
  std::vector<u32> global_elem_types;
  std::vector<u32> global_bases;
  usize total_lds_words = 0;
  std::vector<u32> func_types;
  std::vector<std::string> symtab;
  std::vector<u32> val_types;
  std::vector<IrVal> initial_vals;
  u32 base_inst_id = 0;
  std::vector<IrBlock> blocks;
};

std::optional<DecodedModule> decode_bitcode(std::span<const u8> bytes) {
  if (bytes.size() < 8 || bytes[0] != 'B' || bytes[1] != 'C' || bytes[2] != 0xC0 || bytes[3] != 0xDE) {
    return std::nullopt;
  }
  BitReader r(bytes);
  (void)r.read(32);

  DecodedModule dm;
  struct Frame {
    u64 id;
    u32 abbrev_w;
    usize end_word;
  };
  std::vector<Frame> stack;
  u32 cur_const_ty = 0;
  std::vector<std::pair<u32, IrVal>> const_defs;
  std::vector<std::pair<u32, std::vector<u32>>> agg_fixups;
  std::vector<std::pair<u32, std::string>> raw_syms;

  u32 next_inst_id = 0;
  usize cur_block = 0;
  bool function_parsed = false;

  const auto cur_width = [&]() -> u32 { return stack.empty() ? 2u : stack.back().abbrev_w; };

  while (!r.at_end() && r.ok()) {
    const u64 entry = r.read(cur_width());
    if (!r.ok()) return std::nullopt;
    if (entry == 0) {  // END_BLOCK
      r.align32();
      if (stack.empty()) return std::nullopt;
      stack.pop_back();
      if (stack.empty()) break;
      continue;
    }
    if (entry == 1) {  // ENTER_SUBBLOCK
      const u64 blk_id = r.vbr(8);
      const u32 new_w = static_cast<u32>(r.vbr(4));
      r.align32();
      const u32 len_words = static_cast<u32>(r.read(32));
      const usize end_word = r.word_pos() + len_words;
      if (blk_id == 12 && !function_parsed) {  // kFunctionBlock: finalize globals + funcs + consts first!
        const u32 n_globals = static_cast<u32>(dm.global_elem_types.size());
        const u32 n_funcs = static_cast<u32>(dm.func_types.size());
        dm.base_inst_id = n_globals + n_funcs + static_cast<u32>(const_defs.size());
        dm.val_types.assign(dm.base_inst_id, 0);
        dm.initial_vals.assign(dm.base_inst_id, IrVal{});
        for (u32 g = 0; g < n_globals; ++g) {
          dm.initial_vals[g].scalar = dm.global_bases[g];
        }
        for (u32 f = 0; f < n_funcs; ++f) {
          dm.val_types[n_globals + f] = dm.func_types[f];
        }
        for (u32 c = 0; c < const_defs.size(); ++c) {
          dm.val_types[n_globals + n_funcs + c] = const_defs[c].first;
          dm.initial_vals[n_globals + n_funcs + c] = const_defs[c].second;
        }
        for (const auto& [cid, members] : agg_fixups) {
          for (usize k = 0; k < members.size() && k < 4; ++k) {
            if (members[k] >= dm.initial_vals.size()) return std::nullopt;
            dm.initial_vals[cid].agg[k] = dm.initial_vals[members[k]].scalar;
          }
        }
        next_inst_id = dm.base_inst_id;
        cur_block = 0;
      }
      stack.push_back(Frame{blk_id, new_w, end_word});
      continue;
    }
    if (entry != 3) return std::nullopt;  // Unabbreviated records only.

    const u64 code = r.vbr(6);
    const u64 n_ops = r.vbr(6);
    std::vector<u64> ops(static_cast<usize>(n_ops));
    for (u64 i = 0; i < n_ops; ++i) ops[static_cast<usize>(i)] = r.vbr(6);
    if (!r.ok() || stack.empty()) return std::nullopt;

    const u64 blk = stack.back().id;
    if (blk == 17) {  // kTypeBlock
      if (code == 1 || code == 19) continue;
      IrType t{};
      switch (code) {
        case 2: t.kind = IrType::Void; break;
        case 3: t.kind = IrType::Float; break;
        case 4: t.kind = IrType::Double; break;
        case 7:
          t.kind = IrType::Int;
          t.bits_or_len = static_cast<u32>(ops.at(0));
          break;
        case 8:
          t.kind = IrType::Ptr;
          t.elem_or_ret = static_cast<u32>(ops.at(0));
          t.bits_or_len = static_cast<u32>(ops.at(1));
          break;
        case 10: t.kind = IrType::Half; break;
        case 11:
          t.kind = IrType::Array;
          t.bits_or_len = static_cast<u32>(ops.at(0));
          t.elem_or_ret = static_cast<u32>(ops.at(1));
          break;
        case 18:
        case 20:
          t.kind = IrType::Struct;
          for (usize i = 1; i < ops.size(); ++i) t.fields.push_back(static_cast<u32>(ops[i]));
          break;
        case 21:
          t.kind = IrType::Func;
          t.elem_or_ret = static_cast<u32>(ops.at(1));
          for (usize i = 2; i < ops.size(); ++i) t.fields.push_back(static_cast<u32>(ops[i]));
          break;
        default: return std::nullopt;
      }
      dm.types.push_back(std::move(t));
    } else if (blk == 8) {  // kModuleBlock
      if (code == 7) {  // Global
        const u32 ty_id = static_cast<u32>(ops.at(0));
        u32 words = 1;
        if (ty_id < dm.types.size() && dm.types[ty_id].kind == IrType::Array) {
          words = (std::max)(1u, dm.types[ty_id].bits_or_len);
        }
        dm.global_elem_types.push_back(ty_id);
        dm.global_bases.push_back(static_cast<u32>(dm.total_lds_words));
        dm.total_lds_words += words;
      } else if (code == 8) {  // Function
        dm.func_types.push_back(static_cast<u32>(ops.at(0)));
      }
    } else if (blk == 11) {  // kConstantsBlock
      if (code == 1) {
        cur_const_ty = static_cast<u32>(ops.at(0));
      } else if (code == 3) {  // Undef
        const_defs.emplace_back(cur_const_ty, IrVal{0, {}});
      } else if (code == 4) {  // Int
        const i64 sv = decode_signed_vbr(ops.at(0));
        u64 raw = static_cast<u64>(sv);
        if (cur_const_ty < dm.types.size() && dm.types[cur_const_ty].kind == IrType::Int) {
          const u32 bits = dm.types[cur_const_ty].bits_or_len;
          if (bits < 64) raw &= (u64{1} << bits) - 1ull;
        }
        const_defs.emplace_back(cur_const_ty, IrVal{raw, {}});
      } else if (code == 6) {  // Float
        const_defs.emplace_back(cur_const_ty, IrVal{ops.at(0) & 0xFFFF'FFFFull, {}});
      } else if (code == 7) {  // Aggregate
        const u32 abs_id =
            static_cast<u32>(dm.global_elem_types.size() + dm.func_types.size() + const_defs.size());
        const_defs.emplace_back(cur_const_ty, IrVal{});
        std::vector<u32> members;
        for (const u64 m : ops) members.push_back(static_cast<u32>(m));
        agg_fixups.emplace_back(abs_id, std::move(members));
      }
    } else if (blk == 14) {  // kValueSymtabBlock
      if (code == 1 && !ops.empty()) {
        const u32 id = static_cast<u32>(ops[0]);
        std::string name;
        name.reserve(ops.size() - 1);
        for (usize i = 1; i < ops.size(); ++i) name.push_back(static_cast<char>(ops[i]));
        raw_syms.emplace_back(id, std::move(name));
      }
    } else if (blk == 12 && !function_parsed) {  // kFunctionBlock
      if (code == 1) {
        dm.blocks.assign(static_cast<usize>(ops.at(0)), IrBlock{});
        continue;
      }
      if (cur_block >= dm.blocks.size()) return std::nullopt;
      const auto resolve_rel = [&](u64 rel) -> u32 { return next_inst_id - static_cast<u32>(rel); };
      const auto push_val_ty = [&](u32 ty_id) -> u32 {
        const u32 id = next_inst_id++;
        dm.val_types.push_back(ty_id);
        dm.initial_vals.push_back(IrVal{});
        return id;
      };
      const auto find_i1_ty = [&]() -> u32 {
        for (u32 i = 0; i < dm.types.size(); ++i) {
          if (dm.types[i].kind == IrType::Int && dm.types[i].bits_or_len == 1) return i;
        }
        return 0;
      };

      IrBlock& b = dm.blocks[cur_block];
      switch (code) {
        case 2: {  // Bin
          IrInst ins{};
          ins.kind = IrInst::Bin;
          ins.a = resolve_rel(ops.at(0));
          ins.b = resolve_rel(ops.at(1));
          ins.code = static_cast<u32>(ops.at(2));
          ins.ty_id = dm.val_types.at(ins.a);
          ins.dst = push_val_ty(ins.ty_id);
          b.body.push_back(std::move(ins));
          break;
        }
        case 3: {  // Cast
          IrInst ins{};
          ins.kind = IrInst::Cast;
          ins.a = resolve_rel(ops.at(0));
          ins.ty_id = static_cast<u32>(ops.at(1));
          ins.code = static_cast<u32>(ops.at(2));
          ins.dst = push_val_ty(ins.ty_id);
          b.body.push_back(std::move(ins));
          break;
        }
        case 28: {  // Cmp
          IrInst ins{};
          ins.kind = IrInst::Cmp;
          ins.a = resolve_rel(ops.at(0));
          ins.b = resolve_rel(ops.at(1));
          ins.code = static_cast<u32>(ops.at(2));
          ins.ty_id = find_i1_ty();
          ins.dst = push_val_ty(ins.ty_id);
          b.body.push_back(std::move(ins));
          break;
        }
        case 29: {  // Select: ops = {then, else, cond}
          IrInst ins{};
          ins.kind = IrInst::Select;
          ins.b = resolve_rel(ops.at(0));
          ins.c = resolve_rel(ops.at(1));
          ins.a = resolve_rel(ops.at(2));
          ins.ty_id = dm.val_types.at(ins.b);
          ins.dst = push_val_ty(ins.ty_id);
          b.body.push_back(std::move(ins));
          break;
        }
        case 26: {  // Extract
          IrInst ins{};
          ins.kind = IrInst::Extract;
          ins.a = resolve_rel(ops.at(0));
          ins.code = static_cast<u32>(ops.at(1));
          const IrType& agg_t = dm.types.at(dm.val_types.at(ins.a));
          ins.ty_id = agg_t.kind == IrType::Struct ? agg_t.fields.at(ins.code) : agg_t.elem_or_ret;
          ins.dst = push_val_ty(ins.ty_id);
          b.body.push_back(std::move(ins));
          break;
        }
        case 34: {  // Call: ops = {0, 1<<15, fn_ty_id, rel_fn, rel_args...}
          IrInst ins{};
          ins.kind = IrInst::Call;
          const u32 fn_ty_id = static_cast<u32>(ops.at(2));
          ins.code = resolve_rel(ops.at(3));  // Absolute value id of callee.
          for (usize i = 4; i < ops.size(); ++i) ins.args.push_back(resolve_rel(ops[i]));
          const u32 ret_ty = dm.types.at(fn_ty_id).elem_or_ret;
          ins.ty_id = ret_ty;
          if (dm.types.at(ret_ty).kind != IrType::Void) ins.dst = push_val_ty(ret_ty);
          b.body.push_back(std::move(ins));
          break;
        }
        case 16: {  // Phi: ops = {ty_id, signed_rel_v0, bb0, ...}
          IrInst ins{};
          ins.kind = IrInst::Phi;
          ins.ty_id = static_cast<u32>(ops.at(0));
          const u32 my_id = next_inst_id;
          for (usize i = 1; i + 1 < ops.size(); i += 2) {
            const i64 delta = decode_signed_vbr(ops[i]);
            const u32 val_id = static_cast<u32>(static_cast<i64>(my_id) - delta);
            ins.incoming.emplace_back(val_id, static_cast<usize>(ops[i + 1]));
          }
          ins.dst = push_val_ty(ins.ty_id);
          b.phis.push_back(std::move(ins));
          break;
        }
        case 43: {  // Gep: ops = {0, pointee_ty_id, rel_ptr, rel_indices...}
          IrInst ins{};
          ins.kind = IrInst::Gep;
          const u32 pointee = static_cast<u32>(ops.at(1));
          ins.a = resolve_rel(ops.at(2));
          for (usize i = 3; i < ops.size(); ++i) ins.args.push_back(resolve_rel(ops[i]));
          ins.ty_id = dm.types.at(pointee).elem_or_ret;
          ins.dst = push_val_ty(ins.ty_id);
          b.body.push_back(std::move(ins));
          break;
        }
        case 20: {  // Load: ops = {rel_ptr, ty_id, 3, 0}
          IrInst ins{};
          ins.kind = IrInst::Load;
          ins.a = resolve_rel(ops.at(0));
          ins.ty_id = static_cast<u32>(ops.at(1));
          ins.dst = push_val_ty(ins.ty_id);
          b.body.push_back(std::move(ins));
          break;
        }
        case 44: {  // Store: ops = {rel_ptr, rel_val, 3, 0}
          IrInst ins{};
          ins.kind = IrInst::Store;
          ins.a = resolve_rel(ops.at(0));
          ins.b = resolve_rel(ops.at(1));
          b.body.push_back(std::move(ins));
          break;
        }
        case 38: {  // AtomicRmw: ops = {rel_ptr, rel_val, rmw_code, ...}
          IrInst ins{};
          ins.kind = IrInst::AtomicRmw;
          ins.a = resolve_rel(ops.at(0));
          ins.b = resolve_rel(ops.at(1));
          ins.code = static_cast<u32>(ops.at(2));
          ins.ty_id = dm.val_types.at(ins.b);
          ins.dst = push_val_ty(ins.ty_id);
          b.body.push_back(std::move(ins));
          break;
        }
        case 46: {  // CmpXchg: ops = {rel_ptr, rel_cmp, rel_new, ...}
          IrInst ins{};
          ins.kind = IrInst::CmpXchg;
          ins.a = resolve_rel(ops.at(0));
          ins.b = resolve_rel(ops.at(1));
          ins.c = resolve_rel(ops.at(2));
          const u32 val_t = dm.val_types.at(ins.c);
          const u32 i1_t = find_i1_ty();
          u32 pair_ty = 0;
          for (u32 i = 0; i < dm.types.size(); ++i) {
            if (dm.types[i].kind == IrType::Struct && dm.types[i].fields.size() == 2 &&
                dm.types[i].fields[0] == val_t && dm.types[i].fields[1] == i1_t) {
              pair_ty = i;
              break;
            }
          }
          ins.ty_id = pair_ty;
          ins.dst = push_val_ty(pair_ty);
          b.body.push_back(std::move(ins));
          break;
        }
        case 10:  // Ret
          b.term = IrTerm{IrTerm::Ret, 0, 0, 0};
          ++cur_block;
          if (cur_block == dm.blocks.size()) function_parsed = true;
          break;
        case 11:  // Br / CondBr
          if (ops.size() == 1) {
            b.term = IrTerm{IrTerm::Br, 0, static_cast<usize>(ops[0]), 0};
          } else {
            b.term = IrTerm{IrTerm::CondBr, resolve_rel(ops.at(2)), static_cast<usize>(ops.at(0)),
                            static_cast<usize>(ops.at(1))};
          }
          ++cur_block;
          if (cur_block == dm.blocks.size()) function_parsed = true;
          break;
        default:
          return std::nullopt;
      }
    }
  }

  dm.symtab.assign(dm.val_types.size(), {});
  for (auto& [id, s] : raw_syms) {
    if (id < dm.symtab.size()) dm.symtab[id] = std::move(s);
  }
  return dm;
}

struct ExecEnv {
  std::array<u32, 8> in_i32{};
  std::array<u32, 8> in_f32{};
  std::array<u32, 64> host_table{};
  std::array<u32, 64> uav_mem{};
  u32 max_steps = 2048;
};

struct ExecTrace {
  bool ok = false;
  std::vector<u64> outputs;
  std::array<u32, 64> uav_mem{};
  std::vector<u32> lds_mem;
  friend bool operator==(const ExecTrace&, const ExecTrace&) = default;
};

u64 mask_bits(u32 bits) noexcept {
  return bits >= 64 ? ~u64{0} : ((u64{1} << bits) - 1ull);
}

i64 sign_ext(u64 v, u32 bits) noexcept {
  if (bits == 0 || bits >= 64) return static_cast<i64>(v);
  const u64 m = mask_bits(bits);
  v &= m;
  const u64 sign = u64{1} << (bits - 1);
  return static_cast<i64>((v ^ sign) - sign);
}

bool eval_f32_cmp(u8 pred, u32 a_bits, u32 b_bits) noexcept {
  const float a = std::bit_cast<float>(a_bits);
  const float b = std::bit_cast<float>(b_bits);
  const bool uno = std::isnan(a) || std::isnan(b);
  if (pred == bc::pred::kOrd) return !uno;
  if (pred == bc::pred::kUno) return uno;
  if (uno) {
    return pred == bc::pred::kUeq || pred == bc::pred::kUgt || pred == bc::pred::kUge ||
           pred == bc::pred::kUlt || pred == bc::pred::kUle || pred == bc::pred::kUne;
  }
  switch (pred) {
    case bc::pred::kOeq:
    case bc::pred::kUeq: return a == b;
    case bc::pred::kOgt:
    case bc::pred::kUgt: return a > b;
    case bc::pred::kOge:
    case bc::pred::kUge: return a >= b;
    case bc::pred::kOlt:
    case bc::pred::kUlt: return a < b;
    case bc::pred::kOle:
    case bc::pred::kUle: return a <= b;
    case bc::pred::kOne:
    case bc::pred::kUne: return a != b;
    default: return false;
  }
}

ExecTrace execute_bitcode(const DecodedModule& dm, const ExecEnv& env) {
  ExecTrace tr;
  tr.uav_mem = env.uav_mem;
  tr.lds_mem.assign(dm.total_lds_words, 0);
  if (dm.blocks.empty()) return tr;

  std::vector<IrVal> vals = dm.initial_vals;
  usize prev_bb = 0;
  usize cur_bb = 0;

  for (u32 step = 0; step < env.max_steps; ++step) {
    if (cur_bb >= dm.blocks.size()) return tr;
    const IrBlock& b = dm.blocks[cur_bb];

    // Parallel SSA phi evaluation.
    std::vector<std::pair<u32, IrVal>> phi_next;
    phi_next.reserve(b.phis.size());
    for (const IrInst& p : b.phis) {
      bool matched = false;
      for (const auto& [src, bb] : p.incoming) {
        if (bb == prev_bb) {
          phi_next.emplace_back(p.dst, vals.at(src));
          matched = true;
          break;
        }
      }
      if (!matched) return tr;
    }
    for (const auto& [dst, v] : phi_next) vals[dst] = v;

    for (const IrInst& ins : b.body) {
      switch (ins.kind) {
        case IrInst::Bin: {
          const IrType& t = dm.types.at(ins.ty_id);
          if (t.kind == IrType::Float) {
            const u32 ab = static_cast<u32>(vals[ins.a].scalar);
            const u32 bb = static_cast<u32>(vals[ins.b].scalar);
            const float a = std::bit_cast<float>(ab);
            const float rhs = std::bit_cast<float>(bb);
            u32 res_bits = 0;
            switch (static_cast<bc::Bin>(ins.code)) {
              case bc::Bin::Add: res_bits = std::bit_cast<u32>(a + rhs); break;
              case bc::Bin::Sub: res_bits = std::bit_cast<u32>(a - rhs); break;
              case bc::Bin::Mul: res_bits = std::bit_cast<u32>(a * rhs); break;
              case bc::Bin::UDiv:
                if ((bb & 0x7fff'ffffu) == 0u) {
                  res_bits = ((ab & 0x7fff'ffffu) == 0u || std::isnan(a))
                                 ? 0x7fc0'0000u
                                 : (((ab ^ bb) & 0x8000'0000u) | 0x7f80'0000u);
                } else {
                  res_bits = std::bit_cast<u32>(a / rhs);
                }
                break;
              default: return tr;
            }
            vals[ins.dst].scalar = res_bits;
          } else {
            const u32 bits = t.bits_or_len;
            const u64 m = mask_bits(bits);
            const u64 a = vals[ins.a].scalar & m;
            const u64 rhs = vals[ins.b].scalar & m;
            u64 res = 0;
            switch (static_cast<bc::Bin>(ins.code)) {
              case bc::Bin::Add: res = (a + rhs) & m; break;
              case bc::Bin::Sub: res = (a - rhs) & m; break;
              case bc::Bin::Mul: res = (a * rhs) & m; break;
              case bc::Bin::UDiv: res = rhs == 0 ? m : (a / rhs) & m; break;
              case bc::Bin::SDiv: {
                const i64 sa = sign_ext(a, bits);
                const i64 sb = sign_ext(rhs, bits);
                if (sb == 0) res = m;
                else if (sa == std::numeric_limits<i64>::min() && sb == -1) res = a;
                else res = static_cast<u64>(sa / sb) & m;
                break;
              }
              case bc::Bin::URem: res = rhs == 0 ? 0 : (a % rhs) & m; break;
              case bc::Bin::Shl: res = (rhs >= bits) ? 0 : ((a << rhs) & m); break;
              case bc::Bin::LShr: res = (rhs >= bits) ? 0 : ((a >> rhs) & m); break;
              case bc::Bin::AShr:
                res = (rhs >= bits) ? (sign_ext(a, bits) < 0 ? m : 0)
                                    : (static_cast<u64>(sign_ext(a, bits) >> rhs) & m);
                break;
              case bc::Bin::And: res = a & rhs; break;
              case bc::Bin::Or: res = a | rhs; break;
              case bc::Bin::Xor: res = a ^ rhs; break;
            }
            vals[ins.dst].scalar = res;
          }
          break;
        }
        case IrInst::Cast: {
          const IrType& src_t = dm.types.at(dm.val_types.at(ins.a));
          const IrType& dst_t = dm.types.at(ins.ty_id);
          const u64 v = vals[ins.a].scalar;
          u64 res = 0;
          switch (static_cast<bc::Cast>(ins.code)) {
            case bc::Cast::Trunc:
            case bc::Cast::ZExt: res = v & mask_bits(dst_t.bits_or_len); break;
            case bc::Cast::SExt: res = static_cast<u64>(sign_ext(v, src_t.bits_or_len)) & mask_bits(dst_t.bits_or_len); break;
            case bc::Cast::FpToUi: {
              const float f = std::bit_cast<float>(static_cast<u32>(v));
              res = (std::isnan(f) || f <= 0.0f) ? 0u : (f >= 4294967040.0f ? 0xffff'ffffu : static_cast<u32>(f));
              res &= mask_bits(dst_t.bits_or_len);
              break;
            }
            case bc::Cast::FpToSi: {
              const float f = std::bit_cast<float>(static_cast<u32>(v));
              i64 si = 0;
              if (std::isnan(f)) si = 0;
              else if (f >= 2147483520.0f) si = 0x7fff'ffff;
              else if (f <= -2147483648.0f) si = -2147483648ll;
              else si = static_cast<i32>(f);
              res = static_cast<u64>(si) & mask_bits(dst_t.bits_or_len);
              break;
            }
            case bc::Cast::UiToFp: {
              const float f = static_cast<float>(v & mask_bits(src_t.bits_or_len));
              res = std::bit_cast<u32>(f);
              break;
            }
            case bc::Cast::SiToFp: {
              const float f = static_cast<float>(sign_ext(v, src_t.bits_or_len));
              res = std::bit_cast<u32>(f);
              break;
            }
            case bc::Cast::Bitcast: res = v & (dst_t.kind == IrType::Int ? mask_bits(dst_t.bits_or_len) : 0xffff'ffffull); break;
            default: return tr;
          }
          vals[ins.dst].scalar = res;
          break;
        }
        case IrInst::Cmp: {
          const IrType& op_t = dm.types.at(dm.val_types.at(ins.a));
          bool holds = false;
          if (op_t.kind == IrType::Float) {
            holds = eval_f32_cmp(static_cast<u8>(ins.code), static_cast<u32>(vals[ins.a].scalar),
                                 static_cast<u32>(vals[ins.b].scalar));
          } else {
            const u32 bits = op_t.bits_or_len;
            const u64 m = mask_bits(bits);
            const u64 ua = vals[ins.a].scalar & m;
            const u64 ub = vals[ins.b].scalar & m;
            const i64 sa = sign_ext(ua, bits);
            const i64 sb = sign_ext(ub, bits);
            switch (static_cast<u8>(ins.code)) {
              case bc::pred::kEq: holds = ua == ub; break;
              case bc::pred::kNe: holds = ua != ub; break;
              case bc::pred::kIugt: holds = ua > ub; break;
              case bc::pred::kIuge: holds = ua >= ub; break;
              case bc::pred::kIult: holds = ua < ub; break;
              case bc::pred::kIule: holds = ua <= ub; break;
              case bc::pred::kSgt: holds = sa > sb; break;
              case bc::pred::kSge: holds = sa >= sb; break;
              case bc::pred::kSlt: holds = sa < sb; break;
              case bc::pred::kSle: holds = sa <= sb; break;
              default: return tr;
            }
          }
          vals[ins.dst].scalar = holds ? 1ull : 0ull;
          break;
        }
        case IrInst::Select:
          vals[ins.dst] = (vals[ins.a].scalar & 1ull) != 0 ? vals[ins.b] : vals[ins.c];
          break;
        case IrInst::Extract:
          vals[ins.dst].scalar = vals[ins.a].agg.at(ins.code);
          break;
        case IrInst::Gep: {
          const u64 base = vals[ins.a].scalar;
          const u64 idx = ins.args.size() >= 2 ? vals[ins.args[1]].scalar : 0;
          vals[ins.dst].scalar = base + idx;
          break;
        }
        case IrInst::Load: {
          const usize slot = static_cast<usize>(vals[ins.a].scalar);
          vals[ins.dst].scalar = slot < tr.lds_mem.size() ? tr.lds_mem[slot] : 0u;
          break;
        }
        case IrInst::Store: {
          const usize slot = static_cast<usize>(vals[ins.a].scalar);
          if (slot < tr.lds_mem.size()) tr.lds_mem[slot] = static_cast<u32>(vals[ins.b].scalar);
          break;
        }
        case IrInst::AtomicRmw: {
          const usize slot = static_cast<usize>(vals[ins.a].scalar);
          const u32 old_v = slot < tr.lds_mem.size() ? tr.lds_mem[slot] : 0u;
          const u32 arg_v = static_cast<u32>(vals[ins.b].scalar);
          u32 new_v = old_v;
          switch (static_cast<bc::Rmw>(ins.code)) {
            case bc::Rmw::Xchg: new_v = arg_v; break;
            case bc::Rmw::Add: new_v = old_v + arg_v; break;
            case bc::Rmw::Sub: new_v = old_v - arg_v; break;
            case bc::Rmw::And: new_v = old_v & arg_v; break;
            case bc::Rmw::Or: new_v = old_v | arg_v; break;
            case bc::Rmw::Xor: new_v = old_v ^ arg_v; break;
            case bc::Rmw::Max: new_v = static_cast<u32>((std::max)(static_cast<i32>(old_v), static_cast<i32>(arg_v))); break;
            case bc::Rmw::Min: new_v = static_cast<u32>((std::min)(static_cast<i32>(old_v), static_cast<i32>(arg_v))); break;
            case bc::Rmw::UMax: new_v = (std::max)(old_v, arg_v); break;
            case bc::Rmw::UMin: new_v = (std::min)(old_v, arg_v); break;
          }
          if (slot < tr.lds_mem.size()) tr.lds_mem[slot] = new_v;
          vals[ins.dst].scalar = old_v;
          break;
        }
        case IrInst::CmpXchg: {
          const usize slot = static_cast<usize>(vals[ins.a].scalar);
          const u32 old_v = slot < tr.lds_mem.size() ? tr.lds_mem[slot] : 0u;
          const u32 exp_v = static_cast<u32>(vals[ins.b].scalar);
          const u32 new_v = static_cast<u32>(vals[ins.c].scalar);
          const bool eq = old_v == exp_v;
          if (eq && slot < tr.lds_mem.size()) tr.lds_mem[slot] = new_v;
          vals[ins.dst].agg = {old_v, eq ? 1ull : 0ull, 0, 0};
          break;
        }
        case IrInst::Call: {
          const std::string_view fn = ins.code < dm.symtab.size() ? std::string_view(dm.symtab[ins.code]) : "";
          if (fn.starts_with("in_i32_")) {
            const usize idx = static_cast<usize>(fn.back() - '0') & 7u;
            vals[ins.dst].scalar = env.in_i32[idx];
          } else if (fn.starts_with("in_f32_")) {
            const usize idx = static_cast<usize>(fn.back() - '0') & 7u;
            vals[ins.dst].scalar = env.in_f32[idx];
          } else if (fn == "out_i32" || fn == "out_f32") {
            tr.outputs.push_back(vals[ins.args.at(0)].scalar);
          } else if (fn == "dx.op.createHandleFromBinding") {
            // binding aggregate: {space_or_slot, slot, ...}; pack slot into handle scalar.
            const IrVal& bind = vals[ins.args.at(1)];
            vals[ins.dst].scalar = (bind.agg[0] & 0xffffull) | ((bind.agg[2] & 0xffffull) << 16);
          } else if (fn == "dx.op.annotateHandle") {
            vals[ins.dst].scalar = vals[ins.args.at(1)].scalar;
          } else if (fn.starts_with("dx.op.rawBufferLoad.")) {
            const u32 handle = static_cast<u32>(vals[ins.args.at(1)].scalar);
            const u32 slot = handle & 0xffffu;
            const u32 space = (handle >> 16) & 0xffffu;
            const u32 byte_off = static_cast<u32>(vals[ins.args.at(2)].scalar);
            const u32 mask = ins.args.size() >= 5 ? static_cast<u32>(vals[ins.args[4]].scalar) : 1u;
            const u32 align = ins.args.size() >= 6 ? static_cast<u32>(vals[ins.args[5]].scalar) : 4u;
            // Widened multi-dword rawBufferLoads fault on unaligned byte_off!
            if (mask != 1u && align > 1u && (byte_off & (align - 1u)) != 0u) return tr;
            const bool is_host_table = (space == 1u) && (slot == 252u || slot == 253u || slot == 255u);
            const auto& mem = is_host_table ? env.host_table : tr.uav_mem;
            IrVal out{};
            for (u32 lane = 0; lane < 4; ++lane) {
              if ((mask & (1u << lane)) == 0) continue;
              const u64 addr = u64{byte_off} + 4ull * lane;
              u32 word = 0;
              if (addr < 0x7fff'0000ull) {
                const usize widx = static_cast<usize>((addr >> 2) % mem.size());
                word = mem[widx];
              }
              out.agg[lane] = word;
              if (lane == 0) out.scalar = word;
            }
            vals[ins.dst] = out;
          } else if (fn.starts_with("dx.op.rawBufferStore.") || fn.starts_with("dx.op.bufferStore.")) {
            const u32 byte_off = static_cast<u32>(vals[ins.args.at(2)].scalar);
            const u32 word = static_cast<u32>(vals[ins.args.at(3)].scalar);
            if (byte_off < 0x7fff'0000u) {
              tr.uav_mem[(byte_off >> 2) % tr.uav_mem.size()] = word;
            }
          } else if (fn == "dx.op.binary.i32") {
            const u64 op = vals[ins.args.at(0)].scalar;
            const u32 a = static_cast<u32>(vals[ins.args.at(1)].scalar);
            const u32 rhs = static_cast<u32>(vals[ins.args.at(2)].scalar);
            if (op == 37ull)
              vals[ins.dst].scalar = static_cast<u32>((std::max)(static_cast<i32>(a), static_cast<i32>(rhs)));
            else if (op == 38ull)
              vals[ins.dst].scalar = static_cast<u32>((std::min)(static_cast<i32>(a), static_cast<i32>(rhs)));
            else if (op == 39ull)
              vals[ins.dst].scalar = (std::max)(a, rhs);
            else
              vals[ins.dst].scalar = (std::min)(a, rhs);
          } else {
            return tr;
          }
          break;
        }
        case IrInst::Phi:
          break;
      }
    }

    switch (b.term.kind) {
      case IrTerm::Ret:
        tr.ok = true;
        return tr;
      case IrTerm::Br:
        prev_bb = cur_bb;
        cur_bb = b.term.taken;
        break;
      case IrTerm::CondBr:
        prev_bb = cur_bb;
        cur_bb = (vals[b.term.cond].scalar & 1ull) != 0 ? b.term.taken : b.term.other;
        break;
    }
  }
  return tr;
}

void assert_optimise_preserves_semantics(const bc::Module& original, u32 pass_mask,
                                         std::span<const ExecEnv> envs, u32 case_id,
                                         bool* changed_out = nullptr) {
  if (changed_out != nullptr) *changed_out = false;
  const auto raw_before = original.write();
  REQUIRE(raw_before.has_value());
  const auto dec_before = decode_bitcode(*raw_before);
  REQUIRE(dec_before.has_value());

  bc::Module optimised = original;
  optimised.optimise(pass_mask);
  REQUIRE(!optimised.failed());
  const auto raw_after = optimised.write();
  REQUIRE(raw_after.has_value());
  const auto dec_after = decode_bitcode(*raw_after);
  REQUIRE(dec_after.has_value());

  for (const ExecEnv& env : envs) {
    const ExecTrace tb = execute_bitcode(*dec_before, env);
    const ExecTrace ta = execute_bitcode(*dec_after, env);
    REQUIRE(tb.ok);
    REQUIRE(ta.ok);
    if (!(tb == ta)) {
      std::printf("  [MISMATCH case=%u mask=0x%x outputs: before=%zu after=%zu]\n",
                  case_id, pass_mask, tb.outputs.size(), ta.outputs.size());
    }
    CHECK(tb == ta);
  }
  if (changed_out != nullptr) *changed_out = (*raw_before != *raw_after);
}

struct Rng {
  u64 state;
  explicit Rng(u64 seed) : state(seed ? seed : 1ull) {}
  u64 next() noexcept {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  }
  u32 pick(u32 n) noexcept { return static_cast<u32>(next() % n); }
  bool coin() noexcept { return (next() & 1ull) != 0; }
};

}  // namespace

TEST(shader_committed_getters_and_miss_values_in_serialized_bitcode) {
  // Isolate the query tail. An opaque input stands for the completed ray
  // query and an observer keeps every output live through Module::write.
  const auto inspect = [](bool body, bool extra, bool guarded, bool optimized) {
    em::shader::Shader s(false);
    auto& m = s.m;
    const auto rq = m.call(s.entry, m.function("query", m.func_ty(s.t.i32, {}), bc::Attr::NoUnwind, false), {});
    const auto done = body ? s.entry : m.new_block();
    auto join = body ? done : m.new_block();
    if (!body) {
      const auto valid = m.cmp(s.entry, bc::pred::kNe, rq, m.i32_const(0));
      m.terminate(s.entry, bc::Term::cond_br(valid, done, join));
    }
    const auto status = s.op(done, "rayQuery_StateScalar.i32", bc::Attr::ReadOnly, s.t.i32, 184, {rq});
    const auto hit = m.cmp(done, bc::pred::kEq, status, m.i32_const(1));
    const auto answers = body ? em::lower::detail::committed_result(s, join, rq, hit, extra, guarded)
                              : em::lower::detail::ray_result(s, s.entry, done, join, rq, hit,
                                                             m.bool_const(false), m.f32_const(0), extra, guarded);
    std::vector<bc::V> args;
    std::vector<bc::Ty> types;
    for (const auto& [value, miss] : answers) {
      CHECK(m.type_of(value) == m.type_of(miss));
      args.push_back(value);
      types.push_back(m.type_of(value));
    }
    m.call(join, m.function("observe", m.func_ty(s.t.void_, types), bc::Attr::NoUnwind, false), args);
    m.terminate(join, bc::Term::ret());
    if (optimized) m.optimise(em::kOptAll | em::kOptJoined);
    const auto bytes = m.write();
    REQUIRE(bytes);
    const auto mod = decode_bitcode(*bytes);
    REQUIRE(mod);
    const bool split = guarded && (body || extra);
    REQUIRE(mod->blocks.size() == (body ? (split ? 3u : 1u) : (split ? 4u : 3u)));
    const usize d = body ? 0 : mod->blocks[0].term.taken;
    const auto& status_block = mod->blocks.at(d);
    const auto& branch = status_block.term;
    const usize read = split ? branch.taken : d;
    const usize merge = split ? branch.other : (body ? d : branch.taken);
    const auto& out = mod->blocks.at(merge);
    if (split) {
      REQUIRE(branch.kind == IrTerm::CondBr && read != merge && read != d);
      REQUIRE(!status_block.body.empty() && status_block.body.back().kind == IrInst::Cmp);
      const auto& compare = status_block.body.back();
      CHECK(branch.cond == compare.dst && compare.code == bc::pred::kEq);
      CHECK(compare.b < mod->base_inst_id && mod->initial_vals.at(compare.b).scalar == 1);
      CHECK(mod->blocks.at(read).term.kind == IrTerm::Br && mod->blocks.at(read).term.taken == merge);
    }
    usize statuses = 0;
    std::vector<u64> getters;
    for (usize b = 0; b < mod->blocks.size(); ++b) {
      for (const auto& op : mod->blocks[b].body) {
        if (op.kind != IrInst::Call || !mod->symtab.at(op.code).starts_with("dx.op.rayQuery_")) continue;
        const auto code = mod->initial_vals.at(op.args.at(0)).scalar;
        if (code == 184) {
          ++statuses;
          CHECK(b == d);
          if (split) CHECK(status_block.body.back().a == op.dst);
        } else {
          CHECK(b == read);
          getters.push_back(code);
        }
      }
    }
    CHECK(statuses == 1);
    std::vector<u64> expected;
    if (body || extra) expected.push_back(200);
    if (body) {
      expected.push_back(192);
      if (extra) expected.insert(expected.end(), {194, 194});
      expected.insert(expected.end(), {208, 215, 207, 209, 210});
      // kOptLoads can reuse GeometryIndex for the diagnostic slot.
      if (!optimized || getters.size() > expected.size()) expected.push_back(209);
    }
    CHECK(getters == expected);
    REQUIRE(answers.size() == (body ? (extra ? 11u : 9u) : (extra ? 2u : 1u)));
    REQUIRE(out.phis.size() == (body ? (split ? answers.size() - 1 : 0) : answers.size()));
    for (usize i = 0; i < out.phis.size(); ++i) {
      const auto& phi = out.phis[i];
      const usize slot = body ? i + 1 : i;
      CHECK(phi.ty_id == types[slot].id);
      REQUIRE(phi.incoming.size() == (!body && split ? 3u : 2u));
      const auto first = phi.incoming[0].first;
      CHECK(phi.incoming[0].second == read && mod->val_types.at(first) == phi.ty_id);
      if (!body && split && i == 0) {
        CHECK(first < mod->base_inst_id && mod->initial_vals.at(first).scalar == 1);
      } else {
        CHECK(std::ranges::any_of(mod->blocks.at(read).body, [&](const IrInst& op) { return op.dst == first; }));
      }
      for (usize n = 1; n < phi.incoming.size(); ++n) {
        const auto [value, pred] = phi.incoming[n];
        CHECK(pred == (split && n == 1 ? d : 0));
        CHECK(value < mod->base_inst_id && mod->initial_vals.at(value).scalar == 0);
        CHECK(mod->val_types.at(value) == phi.ty_id);
      }
    }
  };
  for (bool body : {false, true})
    for (bool extra : {false, true})  // optional t for a plain query, barycentrics for a body
      for (bool guarded : {false, true})
        for (bool optimized : {false, true}) inspect(body, extra, guarded, optimized);
}

TEST(shader_opt_bitcode_interpreter_lds_atomics_and_loops) {
  bc::Module m;
  const bc::Ty i32t = m.int_ty(32);
  const bc::Ty void_t = m.void_ty();
  m.function("main", m.func_ty(void_t, {}), std::nullopt, true);
  const bc::V in0 = m.function("in_i32_0", m.func_ty(i32t, {}), bc::Attr::ReadNone, false);
  const bc::V out = m.function("out_i32", m.func_ty(void_t, {i32t}), bc::Attr::NoUnwind, false);
  const bc::V lds = m.global("lds", m.array(8, i32t), 3);

  const usize b0 = m.new_block();
  const usize b1 = m.new_block();
  const usize b2 = m.new_block();

  const bc::V limit = m.call(b0, in0, {});
  const bc::V p0 = m.element(b0, lds, m.i32_const(0));
  m.store(b0, p0, m.i32_const(10));
  // Redundant load right after store before any aliasing write: exercises kLoads.
  const bc::V l_first = m.load(b0, p0);
  const bc::V l_second = m.load(b0, p0);
  m.call(b0, out, {m.bin(b0, bc::Bin::Add, l_first, l_second)});
  m.terminate(b0, bc::Term::br(b1));

  // Loop with parallel swapped phis (classic lost-copy hazard) + atomic add + cmpxchg.
  const bc::V idx = m.phi(b1, i32t);
  const bc::V fib_a = m.phi(b1, i32t);
  const bc::V fib_b = m.phi(b1, i32t);
  const bc::V fib_next = m.bin(b1, bc::Bin::Add, fib_a, fib_b);
  (void)m.atomic(b1, bc::Rmw::Add, p0, fib_a);
  (void)m.cmpxchg(b1, p0, m.i32_const(12), m.i32_const(99));
  const bc::V idx_next = m.bin(b1, bc::Bin::Add, idx, m.i32_const(1));
  m.set_phi(idx, {{m.i32_const(0), b0}, {idx_next, b1}});
  m.set_phi(fib_a, {{m.i32_const(1), b0}, {fib_b, b1}});
  m.set_phi(fib_b, {{m.i32_const(1), b0}, {fib_next, b1}});
  m.terminate(b1, bc::Term::cond_br(m.cmp(b1, bc::pred::kIult, idx_next, limit), b1, b2));

  m.call(b2, out, {fib_b});
  m.call(b2, out, {m.load(b2, p0)});
  m.terminate(b2, bc::Term::ret());

  ExecEnv e1{};
  e1.in_i32[0] = 5;
  ExecEnv e2{};
  e2.in_i32[0] = 1;
  const std::array<ExecEnv, 2> envs = {e1, e2};
  assert_optimise_preserves_semantics(m, bc::opt::kAll, envs, 0);
}

TEST(shader_opt_differential_structured_fuzzer_all_passes) {
  // Also exercise the private translation profile on every generated module.
  const u32 candidate = em::parse_shader_opt("saturate");
  CHECK((candidate & em::kOptSaturate) != 0);
  constexpr u32 kEveryPass = bc::opt::kAll | em::kOptFuse | em::kOptGuards | em::kOptZeroPair |
                             em::kOptDynamicSmem | em::kOptDefer | em::kOptLoopTables;

  // Adversarial execution environments spanning 32-bit wraparound & IEEE-754 special values.
  std::array<ExecEnv, 6> envs{};
  constexpr std::array<std::array<u32, 4>, 6> kIntInputs = {{
      {0u, 1u, 2u, 16u},
      {1u, 0xffff'ffffu, 0x8000'0000u, 3u},
      {15u, 16u, 0x7fff'0000u, 7u},
      {0xffff'fffcu, 2u, 0u, 31u},
      {5u, 5u, 1024u, 0x0000'1000u},
      {42u, 17u, 999u, 4u},
  }};
  constexpr std::array<std::array<u32, 4>, 6> kFloatInputs = {{
      {0x0000'0000u, 0x8000'0000u, 0x3fc0'0000u, 0xc010'0000u},  // +0, -0, +1.5, -2.25
      {0x8000'0000u, 0x7f80'0000u, 0xff80'0000u, 0x0000'0000u},  // -0, +Inf, -Inf, +0
      {0x0000'0000u, 0x7fc0'0001u, 0x3f80'0000u, 0xbf80'0000u},  // +0, qNaN, +1, -1
      {0x7fc0'0001u, 0x0000'0000u, 0x0000'0001u, 0x8000'0001u},  // qNaN, +0, +sub, -sub
      {0x4040'0000u, 0xc080'0000u, 0x7f7f'ffffu, 0x3e00'0000u},  // +3, -4, +max, +0.125
      {0xff80'0000u, 0x8000'0000u, 0x0000'0000u, 0x4120'0000u},  // -Inf, -0, +0, +10
  }};
  for (usize e = 0; e < envs.size(); ++e) {
    for (usize k = 0; k < 4; ++k) {
      envs[e].in_i32[k] = kIntInputs[e][k];
      envs[e].in_f32[k] = kFloatInputs[e][k];
    }
    for (usize w = 0; w < 64; ++w) {
      envs[e].host_table[w] = static_cast<u32>(mix64((e + 1) * 131 + w));
      envs[e].uav_mem[w] = static_cast<u32>(mix64((e + 9) * 977 + w));
    }
  }

  Rng rng(0x2026'1213'c0de'cafeull);
  u32 validated_modules = 0;
  std::array<u32, 5> family_rewrites{};

  // Family 1: Randomized multi-block diamond & nested-fact integer/bitwise/cast/select DAGs
  // (exercises kDead, kFold, kReuse, kFacts, kOptDefer).
  for (u32 tc = 0; tc < 120; ++tc) {
    bc::Module m;
    const bc::Ty i32t = m.int_ty(32);
    const bc::Ty i8t = m.int_ty(8);
    const bc::Ty void_t = m.void_ty();
    m.function("main", m.func_ty(void_t, {}), std::nullopt, true);
    std::array<bc::V, 4> ins{};
    for (u32 k = 0; k < 4; ++k) {
      ins[k] = m.function("in_i32_" + std::to_string(k), m.func_ty(i32t, {}), bc::Attr::ReadNone, false);
    }
    const bc::V out = m.function("out_i32", m.func_ty(void_t, {i32t}), bc::Attr::NoUnwind, false);

    for (int b = 0; b < 4; ++b) m.new_block();
    std::vector<bc::V> pool = {
        m.i32_const(0), m.i32_const(1), m.i32_const(0xffff'ffffu), m.i32_const(31),
        m.call(0, ins[0], {}), m.call(0, ins[1], {}), m.call(0, ins[2], {}), m.call(0, ins[3], {}),
    };

    const auto rand_op = [&](usize blk, std::vector<bc::V>& vals) -> bc::V {
      const bc::V a = vals[rng.pick(static_cast<u32>(vals.size()))];
      const bc::V b = vals[rng.pick(static_cast<u32>(vals.size()))];
      switch (rng.pick(11)) {
        case 0: return m.bin(blk, bc::Bin::Add, a, b);
        case 1: return m.bin(blk, bc::Bin::Sub, a, b);
        case 2: return m.bin(blk, bc::Bin::Mul, a, b);
        case 3: return m.bin(blk, bc::Bin::And, a, b);
        case 4: return m.bin(blk, bc::Bin::Or, a, b);
        case 5: return m.bin(blk, bc::Bin::Xor, a, b);
        case 6: return m.bin(blk, bc::Bin::Shl, a, m.bin(blk, bc::Bin::And, b, m.i32_const(31)));
        case 7: return m.bin(blk, bc::Bin::LShr, a, m.bin(blk, bc::Bin::And, b, m.i32_const(31)));
        case 8: return m.bin(blk, bc::Bin::AShr, a, m.bin(blk, bc::Bin::And, b, m.i32_const(31)));
        case 9: {
          const bc::V tr = m.cast(blk, bc::Cast::Trunc, a, i8t);
          return rng.coin() ? m.cast(blk, bc::Cast::ZExt, tr, i32t) : m.cast(blk, bc::Cast::SExt, tr, i32t);
        }
        default: {
          constexpr std::array<u8, 6> kIntPreds = {
              bc::pred::kEq, bc::pred::kNe, bc::pred::kIult, bc::pred::kIuge, bc::pred::kSlt, bc::pred::kSge,
          };
          const bc::V c = m.cmp(blk, kIntPreds[rng.pick(6)], a, b);
          return m.select(blk, c, a, b);
        }
      }
    };

    for (int step = 0; step < 8; ++step) pool.push_back(rand_op(0, pool));
    const bc::V c1 = m.cmp(0, bc::pred::kEq, pool[4], pool[5]);
    const bc::V c2 = m.cmp(0, bc::pred::kSlt, pool[6], pool[7]);
    const bc::V branch_cond = rng.coin() ? m.bin(0, bc::Bin::And, c1, c2) : c1;
    m.terminate(0, bc::Term::cond_br(branch_cond, 1, 2));

    std::vector<bc::V> p1 = pool;
    std::vector<bc::V> p2 = pool;
    // Re-use branch facts inside arms so kFacts + kReuse fire aggressively.
    p1.push_back(m.select(1, c1, pool.back(), m.i32_const(77)));
    p2.push_back(m.select(2, c1, m.i32_const(88), pool.back()));
    for (int step = 0; step < 5; ++step) {
      p1.push_back(rand_op(1, p1));
      p2.push_back(rand_op(2, p2));
    }
    m.terminate(1, bc::Term::br(3));
    m.terminate(2, bc::Term::br(3));

    const bc::V joined = m.phi(3, i32t);
    m.set_phi(joined, {{p1.back(), 1}, {p2.back(), 2}});
    m.call(3, out, {joined});
    m.terminate(3, bc::Term::ret());

    bool changed = false;
    assert_optimise_preserves_semantics(m, kEveryPass, envs, 1000 + tc, &changed);
    assert_optimise_preserves_semantics(m, candidate, envs, 21000 + tc);
    if (changed) ++family_rewrites[0];
    assert_optimise_preserves_semantics(m, bc::opt::kAll | em::kOptDefer, envs, 11000 + tc);
    ++validated_modules;
  }

  // Family 2: 2-diamond and 3-diamond consecutive branch fusion chains (exercises kOptFuse + kModule).
  for (u32 tc = 0; tc < 60; ++tc) {
    bc::Module m;
    const bc::Ty i32t = m.int_ty(32);
    const bc::Ty void_t = m.void_ty();
    m.function("main", m.func_ty(void_t, {}), std::nullopt, true);
    const bc::V in0 = m.function("in_i32_0", m.func_ty(i32t, {}), bc::Attr::ReadNone, false);
    const bc::V in1 = m.function("in_i32_1", m.func_ty(i32t, {}), bc::Attr::ReadNone, false);
    const bc::V out = m.function("out_i32", m.func_ty(void_t, {i32t}), bc::Attr::NoUnwind, false);

    const bool three_diamonds = (tc % 2) == 1;
    const usize n_blocks = three_diamonds ? 10 : 7;
    for (usize i = 0; i < n_blocks; ++i) m.new_block();

    const bc::V x = m.call(0, in0, {});
    const bc::V y = m.call(0, in1, {});
    const bc::V p_main = m.cmp(0, bc::pred::kSgt, x, y);
    const bc::V p_alt = m.cmp(0, bc::pred::kEq, x, m.i32_const(0));
    m.terminate(0, bc::Term::cond_br(p_main, 1, 2));

    const bc::V a1 = m.bin(1, bc::Bin::Add, x, m.i32_const(3));
    const bc::V b1 = m.bin(2, bc::Bin::Sub, y, m.i32_const(5));
    m.terminate(1, bc::Term::br(3));
    m.terminate(2, bc::Term::br(3));

    const bc::V j1 = m.phi(3, i32t);
    m.set_phi(j1, {{a1, 1}, {b1, 2}});
    if (rng.coin()) m.call(3, out, {j1});  // Side-effecting bridge blocks fusion safely when present.
    const bc::V bridge_val = m.bin(3, bc::Bin::Xor, rng.coin() ? j1 : x, y);
    m.terminate(3, bc::Term::cond_br(rng.pick(4) == 0 ? p_alt : p_main, 4, 5));

    const bc::V a2 = m.bin(4, bc::Bin::Add, bridge_val, x);
    const bc::V b2 = m.bin(5, bc::Bin::Mul, y, m.i32_const(7));
    m.terminate(4, bc::Term::br(6));
    m.terminate(5, bc::Term::br(6));

    const bc::V j2 = m.phi(6, i32t);
    m.set_phi(j2, {{a2, 4}, {b2, 5}});

    if (!three_diamonds) {
      m.call(6, out, {m.bin(6, bc::Bin::Add, j1, j2)});
      m.terminate(6, bc::Term::ret());
    } else {
      const bc::V bridge2 = m.bin(6, bc::Bin::Add, rng.coin() ? x : j2, m.i32_const(11));
      m.terminate(6, bc::Term::cond_br(p_main, 7, 8));
      const bc::V a3 = m.bin(7, bc::Bin::Xor, bridge2, x);
      const bc::V b3 = m.bin(8, bc::Bin::Add, y, m.i32_const(13));
      m.terminate(7, bc::Term::br(9));
      m.terminate(8, bc::Term::br(9));
      const bc::V j3 = m.phi(9, i32t);
      m.set_phi(j3, {{a3, 7}, {b3, 8}});
      m.call(9, out, {m.bin(9, bc::Bin::Add, m.bin(9, bc::Bin::Add, j1, j2), j3)});
      m.terminate(9, bc::Term::ret());
    }

    bool changed = false;
    assert_optimise_preserves_semantics(m, kEveryPass, envs, 2000 + tc, &changed);
    assert_optimise_preserves_semantics(m, candidate, envs, 22000 + tc);
    if (changed) ++family_rewrites[1];
    assert_optimise_preserves_semantics(m, bc::opt::kModule | em::kOptFuse, envs, 12000 + tc);
    ++validated_modules;
  }

  // Family 3: Boolean decision-diagram guard sharing (exercises kOptGuards + kModule).
  for (u32 tc = 0; tc < 60; ++tc) {
    bc::Module m;
    const bc::Ty i32t = m.int_ty(32);
    const bc::Ty void_t = m.void_ty();
    m.function("main", m.func_ty(void_t, {}), std::nullopt, true);
    const bc::V in0 = m.function("in_i32_0", m.func_ty(i32t, {}), bc::Attr::ReadNone, false);
    const bc::V in1 = m.function("in_i32_1", m.func_ty(i32t, {}), bc::Attr::ReadNone, false);
    const bc::V out = m.function("out_i32", m.func_ty(void_t, {i32t}), bc::Attr::NoUnwind, false);
    const usize b = m.new_block();
    const bc::V x = m.call(b, in0, {});
    const bc::V y = m.call(b, in1, {});
    const std::array<bc::V, 4> preds = {
        m.cmp(b, bc::pred::kSgt, x, m.i32_const(0)),
        m.cmp(b, bc::pred::kSlt, x, m.i32_const(20)),
        m.cmp(b, bc::pred::kEq, m.bin(b, bc::Bin::And, y, m.i32_const(1)), m.i32_const(0)),
        m.cmp(b, bc::pred::kIugt, y, x),
    };
    for (u32 arm = 0; arm < 6; ++arm) {
      const bc::V vx = m.bin(b, bc::Bin::Add, x, m.i32_const(100 + arm));
      const bc::V vy = m.bin(b, bc::Bin::Xor, y, m.i32_const(200 + arm));
      const bc::V inner = m.select(b, preds[rng.pick(4)], vx, vy);
      if (rng.pick(4) == 0) m.call(b, out, {inner});  // Extra use disables single-use factoring safely.
      const bc::V common = rng.coin() ? vx : vy;
      const bc::V outer = rng.coin() ? m.select(b, preds[rng.pick(4)], inner, common)
                                     : m.select(b, preds[rng.pick(4)], common, inner);
      m.call(b, out, {outer});
    }
    m.terminate(b, bc::Term::ret());

    bool changed = false;
    assert_optimise_preserves_semantics(m, kEveryPass, envs, 3000 + tc, &changed);
    assert_optimise_preserves_semantics(m, candidate, envs, 23000 + tc);
    if (changed) ++family_rewrites[2];
    assert_optimise_preserves_semantics(m, bc::opt::kModule | em::kOptGuards, envs, 13000 + tc);
    ++validated_modules;
  }

  // Family 4: Legacy IEEE-754 zero-pair trees with bitcast/cmp/cast/chained consumers
  // across +/-0.0, +/-Inf, qNaN, and subnormals (exercises kOptZeroPair + kModule).
  for (u32 tc = 0; tc < 80; ++tc) {
    bc::Module m;
    const bc::Ty fp = m.float_ty();
    const bc::Ty i32t = m.int_ty(32);
    const bc::Ty void_t = m.void_ty();
    m.function("main", m.func_ty(void_t, {}), std::nullopt, true);
    const bc::V fx = m.function("in_f32_0", m.func_ty(fp, {}), bc::Attr::NoUnwind, false);
    const bc::V fy = m.function("in_f32_1", m.func_ty(fp, {}), bc::Attr::NoUnwind, false);
    const bc::V fz = m.function("in_f32_2", m.func_ty(fp, {}), bc::Attr::NoUnwind, false);
    const bc::V out_i = m.function("out_i32", m.func_ty(void_t, {i32t}), bc::Attr::NoUnwind, false);
    const bc::V out_f = m.function("out_f32", m.func_ty(void_t, {fp}), bc::Attr::NoUnwind, false);

    const usize b = m.new_block();
    const bc::V x = m.call(b, fx, {});
    const bc::V y = m.call(b, fy, {});
    const bc::V z = m.call(b, fz, {});
    const bc::V zero = m.f32_const(0);

    constexpr std::array<u32, 7> kConsts = {
        0x3e00'0000u,  // +0.125 (normal)
        0xc020'0000u,  // -2.5 (negative normal: flips +0.0 -> -0.0!)
        0xbf80'0000u,  // -1.0 (negative normal)
        0x0000'0001u,  // subnormal (must NOT rewrite)
        0x8000'0000u,  // -0.0 (must NOT rewrite)
        0x7f80'0000u,  // +Inf (must NOT rewrite)
        0x7fc0'0000u,  // qNaN (must NOT rewrite)
    };
    const bc::V k = m.f32_const(kConsts[tc % kConsts.size()]);
    const auto eq_zero = [&](bc::V v) {
      return rng.coin() ? m.cmp(b, bc::pred::kOeq, v, zero) : m.cmp(b, bc::pred::kOeq, zero, v);
    };
    const bc::V prod = rng.coin() ? m.bin(b, bc::Bin::Mul, k, x) : m.bin(b, bc::Bin::Mul, x, k);
    const bc::V p = m.select(b, eq_zero(x), zero, prod);
    // Dead bitcast register write (as lowering emits), must be pruned before candidate check.
    (void)m.cast(b, bc::Cast::Bitcast, p, i32t);

    const u32 consumer_mode = tc % 5;
    if (consumer_mode == 0) {
      // Chained guarded multiply.
      const bc::V q = rng.coin() ? m.bin(b, bc::Bin::Mul, p, y) : m.bin(b, bc::Bin::Mul, y, p);
      const bc::V guard = m.bin(b, bc::Bin::Or, eq_zero(p), eq_zero(y));
      m.call(b, out_f, {m.select(b, guard, zero, q)});
    } else if (consumer_mode == 1) {
      // Sign-insensitive Cmp + FpToSi + FpToUi consumers.
      const bc::V cmp_res = m.cmp(b, bc::pred::kOlt, p, z);
      m.call(b, out_i, {m.select(b, cmp_res, m.i32_const(1), m.i32_const(0))});
      m.call(b, out_i, {m.cast(b, bc::Cast::FpToSi, p, i32t)});
      m.call(b, out_i, {m.cast(b, bc::Cast::FpToUi, p, i32t)});
    } else if (consumer_mode == 2) {
      // Live Bitcast escape: observes -0.0 sign bit, so optimizer MUST keep the zero guard!
      m.call(b, out_i, {m.cast(b, bc::Cast::Bitcast, p, i32t)});
    } else if (consumer_mode == 3) {
      // Direct float output escape: observes -0.0 sign bit!
      m.call(b, out_f, {p});
    } else {
      // Unguarded multiply by z (could produce -0.0 or 0*Inf=NaN, must NOT drop p's guard if observable).
      const bc::V q = m.bin(b, bc::Bin::Mul, p, z);
      m.call(b, out_f, {q});
    }
    m.terminate(b, bc::Term::ret());

    bool changed = false;
    assert_optimise_preserves_semantics(m, kEveryPass, envs, 4000 + tc, &changed);
    assert_optimise_preserves_semantics(m, candidate, envs, 24000 + tc);
    if (changed) ++family_rewrites[3];
    assert_optimise_preserves_semantics(m, bc::opt::kModule | em::kOptZeroPair, envs, 14000 + tc);
    ++validated_modules;
  }

  // Family 5: 4-word smem rawBufferLoad widening + immutable loop-table hoisting + UAV aliasing
  // (exercises kOptDynamicSmem, kOptLoopTables, kFixed, kLoads).
  for (u32 tc = 0; tc < 60; ++tc) {
    bc::Module m;
    const bc::Ty i32t = m.int_ty(32);
    const bc::Ty i8t = m.int_ty(8);
    const bc::Ty void_t = m.void_ty();
    const bc::Ty words4 = m.named_struct("words4", {i32t, i32t, i32t, i32t});
    const bc::Ty binding = m.named_struct("binding", {i32t, i32t, i32t, i32t});
    m.function("main", m.func_ty(void_t, {}), std::nullopt, true);

    const bc::V in0 = m.function("in_i32_0", m.func_ty(i32t, {}), bc::Attr::ReadNone, false);
    const bc::V in1 = m.function("in_i32_1", m.func_ty(i32t, {}), bc::Attr::ReadNone, false);
    const bc::V make_h =
        m.function("dx.op.createHandleFromBinding", m.func_ty(i32t, {i32t, binding}), bc::Attr::ReadNone, false);
    const bc::V ann_h =
        m.function("dx.op.annotateHandle", m.func_ty(i32t, {i32t, i32t}), bc::Attr::ReadNone, false);
    const bc::V raw_ld = m.function("dx.op.rawBufferLoad.i32",
                                    m.func_ty(words4, {i32t, i32t, i32t, i32t, i8t, i32t}), bc::Attr::ReadOnly, false);
    const bc::V raw_st =
        m.function("dx.op.rawBufferStore.i32", m.func_ty(void_t, {i32t, i32t, i32t, i32t}), std::nullopt, false);
    const bc::V dx_bin =
        m.function("dx.op.binary.i32", m.func_ty(i32t, {i32t, i32t, i32t}), bc::Attr::ReadNone, false);
    const bc::V out = m.function("out_i32", m.func_ty(void_t, {i32t}), bc::Attr::NoUnwind, false);

    for (int i = 0; i < 3; ++i) m.new_block();
    const bc::V x = m.call(0, in0, {});
    const bc::V y = m.call(0, in1, {});

    // Test three handle regimes:
    //  0: immutable host table (space 1, slot 253) alongside active UAV store on (space 0, slot 7)!
    //  1: mutable UAV/SRV buffer (space 0, slot 7)
    //  2: slot 253 in space 0 (NOT a host table because space != 1 — must NOT hoist across UAV stores!)
    const u32 mode = tc % 3;
    const u32 slot_num = (mode == 1) ? 7u : 253u;
    const u32 space_num = (mode == 0) ? 1u : 0u;
    const bc::V fields[] = {m.i32_const(slot_num), m.i32_const(slot_num), m.i32_const(space_num), m.i32_const(0)};
    const bc::V h = m.call(0, ann_h, {m.i32_const(216), m.call(0, make_h, {m.i32_const(217), m.aggregate(binding, fields)})});
    const bc::V uav_fields[] = {m.i32_const(7u), m.i32_const(7u), m.i32_const(0u), m.i32_const(0)};
    const bc::V h_uav =
        m.call(0, ann_h, {m.i32_const(216), m.call(0, make_h, {m.i32_const(217), m.aggregate(binding, uav_fields)})});

    // Test note_smem 4-word run with bounded, unaligned, and wraparound strides + UMin(39, addr, 0x7fff0000) clamp!
    constexpr std::array<u32, 4> kStrides = {16u, 1580u, 1581u, 65536u};
    const u32 stride = kStrides[tc % 4];
    const bc::V idx = (tc % 4 <= 1) ? m.bin(0, bc::Bin::LShr, x, m.i32_const(16)) : x;
    const bc::V base = m.bin(0, bc::Bin::Mul, idx, m.i32_const(stride));
    for (u32 lane = 0; lane < 4; ++lane) {
      const bc::V raw_addr = m.bin(0, bc::Bin::Add, base, m.i32_const(lane * 4));
      const bc::V clamped = m.call(0, dx_bin, {m.i32_const(40), raw_addr, m.i32_const(0x7fff'0000u)});
      const bc::V ld = m.call(0, raw_ld, {m.i32_const(139), h, clamped, m.undef(i32t), m.i8_const(1), m.i32_const(4)});
      const bc::V val = m.extract(0, ld, 0);
      m.note_smem(base, lane, ld, val);
      m.call(0, out, {val});
    }
    m.terminate(0, bc::Term::br(1));

    // Loop body reading `h` and optionally writing UAV memory (aliasing & space==1 test!).
    const bc::V it = m.phi(1, i32t);
    const bc::V next_it = m.bin(1, bc::Bin::Add, it, m.i32_const(1));
    m.set_phi(it, {{m.i32_const(0), 0}, {next_it, 1}});

    const bc::V inv_addr = m.bin(1, bc::Bin::Shl, m.bin(1, bc::Bin::And, y, m.i32_const(15)), m.i32_const(2));
    const bc::V loop_ld = m.call(1, raw_ld, {m.i32_const(139), h, inv_addr, m.undef(i32t), m.i8_const(1), m.i32_const(4)});
    const bc::V loop_val = m.extract(1, loop_ld, 0);
    m.call(1, out, {loop_val});
    if ((tc % 2) == 1) {
      m.call(1, raw_st, {m.i32_const(140), h_uav, inv_addr, m.bin(1, bc::Bin::Add, loop_val, next_it)});
    }
    const bc::V bound = m.i32_const(3);
    m.terminate(1, bc::Term::cond_br(m.cmp(1, bc::pred::kIult, next_it, bound), 1, 2));
    m.terminate(2, bc::Term::ret());

    bool changed = false;
    assert_optimise_preserves_semantics(m, kEveryPass, envs, 5000 + tc, &changed);
    assert_optimise_preserves_semantics(m, candidate, envs, 25000 + tc);
    if (changed) ++family_rewrites[4];
    assert_optimise_preserves_semantics(m, bc::opt::kModule | em::kOptDynamicSmem | em::kOptLoopTables, envs,
                                        15000 + tc);
    ++validated_modules;
  }

  for (usize f = 0; f < family_rewrites.size(); ++f) {
    CHECK(family_rewrites[f] > 0);
  }
  CHECK(validated_modules == 380);
}
