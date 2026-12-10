// larp_gpu skinstat.rs: the sun-tan textures recognised and counted (see
// skinstat.h).
#include <d3d12.h>

#include <string>

#include "check.h"
#include "larp/gpu/skinstat.h"

using namespace larp;
namespace skin = larp::gpu::skinstat;

namespace {

D3D12_RESOURCE_DESC sun_tan() {
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  desc.Width = 256;
  desc.Height = 256;
  desc.MipLevels = 1;
  desc.Format = DXGI_FORMAT_R10G10B10A2_UNORM;
  desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  return desc;
}

}  // namespace

TEST(gpu_skinstat_recognises_the_sun_tan_textures) {
  const D3D12_RESOURCE_DESC texture = sun_tan();
  CHECK(skin::is(texture));
  for (const DXGI_FORMAT format : {DXGI_FORMAT_R10G10B10A2_TYPELESS, DXGI_FORMAT_R10G10B10A2_UNORM,
                                   DXGI_FORMAT_R10G10B10A2_UINT}) {
    D3D12_RESOURCE_DESC d = texture;
    d.Format = format;
    CHECK(skin::is(d));
  }
  D3D12_RESOURCE_DESC d = texture;
  d.Width = 255;
  CHECK(!skin::is(d));
  d = texture;
  d.Height = 512;
  CHECK(!skin::is(d));
  d = texture;
  d.MipLevels = 2;
  CHECK(!skin::is(d));
  d = texture;
  d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  CHECK(!skin::is(d));
  // The 10:10:10:2 range is 23..=25; 22 and 26 are other formats.
  d.Format = static_cast<DXGI_FORMAT>(22);
  CHECK(!skin::is(d));
  d.Format = static_cast<DXGI_FORMAT>(26);
  CHECK(!skin::is(d));
  d = texture;
  d.Flags = D3D12_RESOURCE_FLAG_NONE;
  CHECK(!skin::is(d));
  d = texture;
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  CHECK(!skin::is(d));
}

TEST(gpu_skinstat_counts_reads_before_and_after_writes) {
  skin::detail::reset();
  const D3D12_RESOURCE_DESC texture = sun_tan();
  constexpr usize kTexture = 0x1000;
  skin::detail::read_at(kTexture, texture, 0);
  skin::detail::read_at(kTexture, texture, 0);
  skin::detail::written_at(kTexture, texture, 2);
  skin::detail::read_at(kTexture, texture, 20);

  const auto lines = skin::detail::lines(2.0);
  REQUIRE(lines.size() == 1);
  CHECK(lines[0] ==
        "  sun-tan texture 0x1000 per frame: read by 1.5 draws, written by 0.50 commands; since it was first seen 3 "
        "reads and 1 writes, 2 reads before any write; first read at frame Some(0), first write at frame Some(2), "
        "last write at frame 2");

  // The line takes the per-frame counts; the totals stay.
  const auto again = skin::detail::lines(2.0);
  REQUIRE(again.size() == 1);
  CHECK(again[0].find("read by 0.0 draws, written by 0.00 commands") != std::string::npos);
  CHECK(again[0].find("3 reads and 1 writes, 2 reads before any write") != std::string::npos);
}

TEST(gpu_skinstat_read_only_written_first_and_zero_frames) {
  const D3D12_RESOURCE_DESC texture = sun_tan();

  // Read, never written.
  skin::detail::reset();
  skin::detail::read_at(0x2000, texture, 3);
  const auto read_only = skin::detail::lines(1.0);
  REQUIRE(read_only.size() == 1);
  CHECK(read_only[0].find("written by 0.00 commands") != std::string::npos);
  CHECK(read_only[0].find("first write at frame None") != std::string::npos);

  // Written before any read: none of its reads are before a write.
  skin::detail::reset();
  skin::detail::written_at(0x3000, texture, 1);
  skin::detail::read_at(0x3000, texture, 2);
  const auto written_first = skin::detail::lines(1.0);
  REQUIRE(written_first.size() == 1);
  CHECK(written_first[0].find("0 reads before any write") != std::string::npos);

  // Zero frames: Rust prints inf/NaN, not the C library's inf/nan.
  skin::detail::reset();
  skin::detail::read_at(0x4000, texture, 0);
  const auto zero = skin::detail::lines(0.0);
  REQUIRE(zero.size() == 1);
  CHECK(zero[0].find("read by inf draws, written by NaN commands") != std::string::npos);
}
