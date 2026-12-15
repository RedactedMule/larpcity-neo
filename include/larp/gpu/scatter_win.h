#pragma once

#include "larp/gpu/host_copies.h"
#include "larp/gpu/host_lists.h"

namespace larp::gpu::host {
// Records all copies or none. Scratch belongs to the command list until its submission finishes.
bool scatter_heap(ID3D12Device* device, Small& list, std::span<const CopyRef> copies,
                  const copy_stream::Runs& runs, u64& records, u64& bytes);
// After successful dispatch only. The native tail comes from the same staging
// buffers and all writes are disjoint from each other and the dispatches.
void scatter_tail(Small& list, std::span<const CopyRef> tail);
}  // namespace larp::gpu::host
