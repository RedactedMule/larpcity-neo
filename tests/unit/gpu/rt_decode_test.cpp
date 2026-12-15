// Run packed index decoding on D3D12. Only the invalid triangle should become degenerate.
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <vector>

#include "check.h"
#include "larp/gpu/rt_ready.h"

using namespace larp;
namespace rt = larp::gpu::rt;

#define CK(...) CHECK((__VA_ARGS__))
#define RQ(...) REQUIRE((__VA_ARGS__))

namespace {

// One COM reference.
template <class T>
struct Com {
  T* p = nullptr;
  Com() = default;
  Com(const Com&) = delete;
  Com& operator=(const Com&) = delete;
  ~Com() {
    if (p != nullptr) p->Release();
  }
  T* operator->() const { return p; }
  IID iid() const { return __uuidof(T); }
  void** out() { return reinterpret_cast<void**>(&p); }
};

ID3D12Device* host_device() {
  static ID3D12Device* const device = []() -> ID3D12Device* {
    const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (module == nullptr) return nullptr;
    using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
    const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
    ID3D12Device* made = nullptr;
    if (create == nullptr ||
        FAILED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&made))))
      return nullptr;
    return made;
  }();
  return device;
}

bool make_buffer(ID3D12Device* device, D3D12_HEAP_TYPE heap, u64 bytes, D3D12_RESOURCE_STATES state,
                 Com<ID3D12Resource>& out) {
  const D3D12_HEAP_PROPERTIES props{heap, D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_MEMORY_POOL_UNKNOWN, 1, 1};
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  d.Width = bytes;
  d.Height = d.DepthOrArraySize = d.MipLevels = 1;
  d.SampleDesc.Count = 1;
  d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  if (heap == D3D12_HEAP_TYPE_DEFAULT) d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  return SUCCEEDED(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, out.iid(), out.out()));
}

// `words` dwords `pass` writes from `input` (bound at its start) with `constants`; empty: something failed.
std::vector<u32> run(const rt::Pass& pass, std::span<const u32> constants, std::span<const u32> input, usize words) {
  ID3D12Device* const device = host_device();
  const u64 bytes = words * 4;
  Com<ID3D12Resource> in, out, back;
  if (!make_buffer(device, D3D12_HEAP_TYPE_UPLOAD, input.size_bytes(), D3D12_RESOURCE_STATE_GENERIC_READ, in) ||
      !make_buffer(device, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_STATE_COMMON, out) ||
      !make_buffer(device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST, back))
    return {};
  void* data = nullptr;
  if (FAILED(in->Map(0, nullptr, &data))) return {};
  std::memcpy(data, input.data(), input.size_bytes());
  in->Unmap(0, nullptr);
  Com<ID3D12CommandQueue> queue;
  Com<ID3D12CommandAllocator> allocator;
  Com<ID3D12GraphicsCommandList> list;
  Com<ID3D12Fence> fence;
  D3D12_COMMAND_QUEUE_DESC q{};
  q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  if (FAILED(device->CreateCommandQueue(&q, queue.iid(), queue.out())) ||
      FAILED(device->CreateCommandAllocator(q.Type, allocator.iid(), allocator.out())) ||
      FAILED(device->CreateCommandList(0, q.Type, allocator.p, nullptr, list.iid(), list.out())) ||
      FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, fence.iid(), fence.out())))
    return {};
  rt::bind(pass, list.p);
  list->SetComputeRoot32BitConstants(0, static_cast<UINT>(constants.size()), constants.data(), 0);
  list->SetComputeRootShaderResourceView(1, in->GetGPUVirtualAddress());
  list->SetComputeRootUnorderedAccessView(2, out->GetGPUVirtualAddress());
  list->Dispatch(1, 1, 1);
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Transition = {out.p, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
  list->ResourceBarrier(1, &b);
  list->CopyBufferRegion(back.p, 0, out.p, 0, bytes);
  if (FAILED(list->Close())) return {};
  ID3D12CommandList* const lists[] = {list.p};
  queue->ExecuteCommandLists(1, lists);
  // (A null event: returns once the fence is there.)
  if (FAILED(queue->Signal(fence.p, 1)) || FAILED(fence->SetEventOnCompletion(1, nullptr)) ||
      FAILED(device->GetDeviceRemovedReason()) || FAILED(back->Map(0, nullptr, &data)))
    return {};
  std::vector<u32> got(words);
  std::memcpy(got.data(), data, bytes);
  back->Unmap(0, nullptr);
  return got;
}

// A pass as Ready makes it, with the real calls.
std::optional<rt::Pass> made(const char* what, std::string_view source, const rt::RootShape& shape) {
  ID3D12Device* const device = host_device();
  device->AddRef();
  const rt::HostRef held(device, [](void* p) { static_cast<ID3D12Device*>(p)->Release(); });
  return rt::pass(held, what, source, shape);
}

// The real calls while it lives.
struct RealCalls {
  const rt::ReadyCalls saved = rt::ready_calls();
  RealCalls() { rt::set_ready_calls(rt::real_ready_calls()); }
  ~RealCalls() { rt::set_ready_calls(saved); }
  RealCalls(const RealCalls&) = delete;
  RealCalls& operator=(const RealCalls&) = delete;
};

// A packed index buffer of one block and two triangles, (0, 1, 2) and (2, 1, 3): its header, the block's record, the
// triangles' corners, then the block's indices.
struct Packed {
  u32 blocks = 1;
  u32 triangles = 2;
  u32 base = 0;                                        // the block's first index
  std::array<u32, 2> corners{0x1u << 7 | 0x2u << 14,   // 0, 1, 2
                             0x2u | 0x1u << 7 | 0x3u << 14};
  std::array<u16, 4> indices{10, 11, 12, 13};
  [[nodiscard]] std::vector<u32> words() const {
    std::vector<u32> w{blocks, triangles, 0, 0, base, 0, 0, corners[0], corners[1]};
    w.push_back(u32{indices[0]} | u32{indices[1]} << 16);
    w.push_back(u32{indices[2]} | u32{indices[3]} << 16);
    return w;
  }
};

}  // namespace

TEST(gpu_rt_decode_keeps_packed_indices_in_their_buffer) {
  if (host_device() == nullptr) {
    std::printf("  (no host D3D12 device: the index decoder not tested)\n");
    return;
  }
  const RealCalls real;
  const auto pass = made("packed indices", rt::kDecode, rt::kDecodeRoot);
  RQ(pass.has_value());
  // The six 16-bit indices of the pair, for a structure of `vertices` vertices.
  using Six = std::array<u32, 6>;
  const auto decoded = [&](const Packed& p, u32 vertices, u32 swap = 0, u32 prefix = 0, u32 trim = 0) {
    const std::vector<u32> in = p.words();
    const std::array<u32, 5> constants{2, swap, prefix * 4, vertices, static_cast<u32>(in.size() * 4) - trim};
    // (Room after the buffer: what a read past `ib_bytes` finds is an index in range, 5.)
    std::vector<u32> padded(prefix, ~0u);
    padded.insert(padded.end(), in.begin(), in.end());
    padded.resize(in.size() + 256, 0x0005'0005);
    const std::vector<u32> got = run(*pass, constants, padded, 3);
    Six six{};
    if (got.size() != 3) return Six{~0u, ~0u, ~0u, ~0u, ~0u, ~0u};
    for (usize k = 0; k < 6; ++k) six[k] = got[k / 2] >> (k % 2 * 16) & 0xFFFF;
    return six;
  };
  const Packed good;
  CK(decoded(good, 14) == Six{10, 11, 12, 12, 11, 13});
  CK(decoded(good, 14, 1) == Six{12, 11, 10, 13, 11, 12});
  // The source GPU address is aligned down to 16 bytes. The offset is in bytes.
  for (u32 prefix = 0; prefix != 4; ++prefix) {
    CK(decoded(good, 14, 0, prefix) == Six{10, 11, 12, 12, 11, 13});
    // The last 32-bit load must fit even when the backing buffer has more data.
    CK(decoded(good, 14, 0, prefix, 1) == Six{});
    CK(decoded(good, 14, 0, prefix, 8) == Six{});
  }
  // A vertex the structure does not have: that triangle alone has no area.
  CK(decoded(good, 13) == Six{10, 11, 12, 0, 0, 0});
  CK(decoded(good, 0) == Six{});
  // A corner past the buffer's indices.
  Packed past = good;
  past.corners[1] = 0x2u | 0x1u << 7 | 0x7Fu << 14;
  CK(decoded(past, 14) == Six{10, 11, 12, 0, 0, 0});
  past = good;
  past.base = 0xFFFF;
  CK(decoded(past, 14) == Six{});
  // A block it does not have.
  Packed block = good;
  block.corners[0] |= 5u << 21;
  CK(decoded(block, 14) == Six{0, 0, 0, 12, 11, 13});
  // Counts larger than the buffer.
  Packed counts = good;
  counts.blocks = 0x1FFFF;
  CK(decoded(counts, 14) == Six{});
  counts = good;
  counts.triangles = 0xFFFF'FFFF;
  CK(decoded(counts, 14) == Six{});
}
