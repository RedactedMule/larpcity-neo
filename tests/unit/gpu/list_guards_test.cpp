// list_guards.h against larp-gpu list.rs's spec_guard_tests (larp #6533): the checks made before a copy, clear,
// resolve or indirect execution reaches D3D12.
#include <array>

#include "check.h"
#include "larp/gpu/list_guards.h"

using namespace larp;
namespace li = larp::gpu::list;

namespace {
using Box = std::array<u32, 6>;
using Args = std::array<u32, 4>;
}  // namespace

TEST(gpu_list_guards_same_subresource_copy_conflicts) {
  const auto conflicts = [](u32 dst_sub, u32 src_sub, u32 x, u32 y, u32 z, const Box* box) {
    return li::same_subresource_copy_conflicts(dst_sub, src_sub, x, y, z, box);
  };
  const Box full{0, 0, 0, 64, 64, 1};
  // Different subresources of one resource never conflict.
  CHECK(!conflicts(1, 0, 0, 0, 0, nullptr));
  CHECK(!conflicts(1, 0, 0, 0, 0, &full));
  // The same subresource: a whole-subresource copy, or an empty box, is skipped.
  const Box empty_x{0, 0, 0, 0, 16, 1};
  const Box reversed_x{8, 0, 0, 4, 16, 1};
  const Box empty_y{0, 16, 0, 16, 16, 1};
  const Box empty_z{0, 0, 2, 16, 16, 1};
  CHECK(conflicts(0, 0, 0, 0, 0, nullptr));
  CHECK(conflicts(0, 0, 64, 0, 0, nullptr));
  CHECK(conflicts(0, 0, 64, 0, 0, &empty_x));
  CHECK(conflicts(0, 0, 64, 0, 0, &reversed_x));
  CHECK(conflicts(0, 0, 0, 64, 0, &empty_y));
  CHECK(conflicts(0, 0, 0, 0, 1, &empty_z));
  // Atlas and tile blits that do not overlap, along each axis and in reverse.
  const Box right_of{64, 0, 0, 128, 64, 1};
  CHECK(!conflicts(0, 0, 64, 0, 0, &full));
  CHECK(!conflicts(0, 0, 0, 64, 0, &full));
  CHECK(!conflicts(0, 0, 0, 0, 1, &full));
  CHECK(!conflicts(0, 0, 0, 0, 0, &right_of));
  // Overlap on all three axes.
  const Box shifted{32, 32, 0, 96, 96, 1};
  CHECK(conflicts(0, 0, 0, 0, 0, &full));
  CHECK(conflicts(0, 0, 32, 32, 0, &full));
  CHECK(conflicts(0, 0, 0, 0, 0, &shifted));
  // Coordinates near the top of u32 do not wrap.
  const Box eight_wide{0, 0, 0, 8, 1, 1};
  const Box near_top{u32{0xffff'ffff} - 8, 0, 0, 0xffff'ffff, 1, 1};
  CHECK(!conflicts(0, 0, 0xffff'ffffu - 2, 0, 0, &eight_wide));
  CHECK(conflicts(0, 0, 0xffff'ffffu - 4, 0, 0, &near_top));
}

TEST(gpu_list_guards_copy_location_subresource) {
  li::CopyLocation location{};
  location.kind = 0;
  location.footprint.offset = 7;
  CHECK(li::copy_location_subresource(location) == std::optional<u32>(7));
  location.kind = 1;
  CHECK(!li::copy_location_subresource(location));
}

TEST(gpu_list_guards_dsv_clear_flags) {
  CHECK(!li::dsv_clear_flags(0));
  CHECK(!li::dsv_clear_flags(0x8000'0000u));
  CHECK(!li::dsv_clear_flags(0xffff'fffcu));
  CHECK(li::dsv_clear_flags(1) == std::optional<i32>(1));
  CHECK(li::dsv_clear_flags(2) == std::optional<i32>(2));
  CHECK(li::dsv_clear_flags(3) == std::optional<i32>(3));
  CHECK(li::dsv_clear_flags(0xffff'ffffu) == std::optional<i32>(3));
}

TEST(gpu_list_guards_resolve_range_fits) {
  CHECK(li::resolve_range_fits(0, 4, 8, 32));
  CHECK(li::resolve_range_fits(16, 2, 8, 32));
  CHECK(li::resolve_range_fits(0, 1, 88, 88));
  CHECK(li::resolve_range_fits(8, 0, 8, 8));
  // The offset is a multiple of 8.
  CHECK(!li::resolve_range_fits(4, 1, 8, 32));
  CHECK(!li::resolve_range_fits(1, 1, 8, 32));
  CHECK(!li::resolve_range_fits(7, 1, 8, 32));
  // Past the buffer, and sums that wrap.
  CHECK(!li::resolve_range_fits(24, 2, 8, 32));
  CHECK(!li::resolve_range_fits(~u64{0} - 7, 1, 8, ~u64{0}));
  CHECK(!li::resolve_range_fits(0, ~u64{0}, 88, ~u64{0}));
}

TEST(gpu_list_guards_indirect_record_bytes) {
  const auto bytes = [](Args arg, u32 stride, u32 max) {
    const std::array<Args, 1> one{arg};
    return li::indirect_record_bytes(one, stride, max);
  };
  using Bytes = std::optional<u64>;
  CHECK(bytes({0, 0, 0, 0}, 16, 4) == Bytes(64));
  CHECK(bytes({0, 0, 0, 0}, 24, 2) == Bytes(48));
  CHECK(bytes({1, 0, 0, 0}, 20, 2) == Bytes(40));
  CHECK(bytes({2, 0, 0, 0}, 12, 3) == Bytes(36));
  CHECK(bytes({10, 0, 0, 0}, 12, 2) == Bytes(24));
  CHECK(bytes({105, 0, 0, 0}, 16, 1) == Bytes(16));
  // A zero max, a stride too small or unaligned, an unsupported type.
  CHECK(!bytes({0, 0, 0, 0}, 16, 0));
  CHECK(!bytes({1, 0, 0, 0}, 16, 1));
  CHECK(!bytes({2, 0, 0, 0}, 8, 1));
  CHECK(!bytes({0, 0, 0, 0}, 18, 1));
  CHECK(!bytes({99, 0, 0, 0}, 16, 1));
  // No argument, or more than one.
  CHECK(!li::indirect_record_bytes({}, 16, 1));
  const std::array<Args, 2> two{Args{0, 0, 0, 0}, Args{1, 0, 0, 0}};
  CHECK(!li::indirect_record_bytes(two, 32, 1));
}

TEST(gpu_list_guards_indirect_buffer_address) {
  using Address = std::optional<u64>;
  CHECK(li::indirect_buffer_address(0x1000, 64, 16, 32) == Address(0x1010));
  CHECK(li::indirect_buffer_address(0x1000, 64, 32, 32) == Address(0x1020));
  // Empty, unaligned, past the buffer, or wrapping.
  CHECK(!li::indirect_buffer_address(0x1000, 64, 0, 0));
  CHECK(!li::indirect_buffer_address(0x1000, 64, 2, 16));
  CHECK(!li::indirect_buffer_address(0x1000, 64, 48, 32));
  CHECK(!li::indirect_buffer_address(~u64{0} - 8, 64, 16, 16));
  CHECK(!li::indirect_buffer_address(0x1000, 64, ~u64{0}, 4));
}
