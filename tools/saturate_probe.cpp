// Build with cl /std:c++latest /EHsc saturate_probe.cpp d3d12.lib dxgi.lib
#include "compute_probe.h"

int main() {
  const auto listing = read_file("saturate.asm");
  const auto first = listing.find("Saturate(value)");
  if (first == std::string::npos || listing.find("Saturate(value)", first + 1) == std::string::npos ||
      !listing.contains("fcmp oeq") || !listing.contains("select i1")) {
    std::puts("Missing DXIL comparison paths");
    return 1;
  }
  constexpr UINT count = 128 * 4096;
  const auto record = [](ID3D12GraphicsCommandList* list) { list->Dispatch(count / 128, 1, 1); };
  const auto compare = [](const UINT* data) {
    UINT wrong = 0;
    for (UINT i = 0; i < count; ++i) {
      if (data[2 * i] == data[2 * i + 1]) continue;
      if (wrong++ < 8) std::printf("%u guarded=%08x direct=%08x\n", i, data[2 * i], data[2 * i + 1]);
    }
    // Edge 13 is +1. Reject a buffer that was never written.
    if (data[2 * (13 * 16 + 13)] != 0x3f800000u) return 1;
    std::printf("%u checked, %u mismatches\n", count, wrong);
    return wrong == 0 ? 0 : 1;
  };
  return probe("saturate.dxil", count * 8, false, record, compare);
}
