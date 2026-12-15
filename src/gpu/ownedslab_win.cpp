#include "larp/gpu/ownedslab.h"

#include <windows.h>
#include <d3d12.h>

#include <format>
#include <mutex>

#include "larp/core/log.h"

namespace larp::gpu::ownedslab {
namespace {

constexpr std::string_view kModule = "larp_gpu::ownedslab";

// A reference to a host heap.
class HeapRef {
 public:
  explicit HeapRef(ID3D12Heap* owned) noexcept : heap_(owned) {}
  HeapRef(const HeapRef& other) noexcept : heap_(other.heap_) {
    if (heap_ != nullptr) heap_->AddRef();
  }
  HeapRef(HeapRef&& other) noexcept : heap_(std::exchange(other.heap_, nullptr)) {}
  HeapRef& operator=(HeapRef other) noexcept {
    std::swap(heap_, other.heap_);
    return *this;
  }
  ~HeapRef() {
    if (heap_ != nullptr) heap_->Release();
  }
  [[nodiscard]] ID3D12Heap* take() noexcept { return std::exchange(heap_, nullptr); }

 private:
  ID3D12Heap* heap_;
};

detail::Counts g_counts;
std::mutex g_slabs_lock;
detail::Slabs<HeapRef> g_slabs{&g_counts, std::nullopt};

OwnedslabHooks g_hooks;

std::optional<HeapRef> make() {
  ID3D12Device* const device = g_hooks.host_device != nullptr ? g_hooks.host_device() : nullptr;
  if (device == nullptr) return std::nullopt;
  D3D12_HEAP_DESC desc{};
  desc.SizeInBytes = kHeap;
  desc.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
  desc.Alignment = 0;
  desc.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
  ID3D12Heap* heap = nullptr;
  const HRESULT made = device->CreateHeap(&desc, __uuidof(ID3D12Heap), reinterpret_cast<void**>(&heap));
  if (FAILED(made) || heap == nullptr) {
    static std::once_flag said;
    std::call_once(said, [made] {
      log_text(Level::Warn, kModule,
               std::format("host copies: no heap to place them in: each is made on its own (said once) error={:#010x}",
                           static_cast<u32>(made)));
    });
    return std::nullopt;
  }
  if (g_hooks.hostmem_heap != nullptr) g_hooks.hostmem_heap(heap);
  if (g_hooks.host_name != nullptr)
    g_hooks.host_name(heap, [] { return std::string("host copies of memory the GPU owns"); });
  log_text(Level::Debug, kModule,
           std::format("host copies: a heap made for copies of memory the GPU owns live_mb={} kept_mb={}",
                       g_counts.live.load(std::memory_order_relaxed) >> 20,
                       (g_counts.kept.load(std::memory_order_relaxed) + kHeap) >> 20));
  return HeapRef(heap);
}

}  // namespace

void set_ownedslab_hooks(const OwnedslabHooks& hooks) noexcept { g_hooks = hooks; }
const OwnedslabHooks& ownedslab_hooks() noexcept { return g_hooks; }

std::optional<Place> place(u64 size) {
  const std::lock_guard lock(g_slabs_lock);
  auto placed = g_slabs.place(size, make);
  if (!placed) return std::nullopt;
  return Place{placed->heap.take(), placed->at, std::move(placed->placed)};
}

void detail::release_heap_for_tests() noexcept {
  // Release COM references outside the lock. Never reset the counters by hand.
  std::optional<detail::Slabs<HeapRef>::Now> dropped;
  {
    const std::lock_guard lock(g_slabs_lock);
    dropped.swap(g_slabs.now);
  }
}

std::pair<u64, u64> counts() noexcept {
  return {g_counts.live.load(std::memory_order_relaxed), g_counts.kept.load(std::memory_order_relaxed)};
}

}  // namespace larp::gpu::ownedslab
