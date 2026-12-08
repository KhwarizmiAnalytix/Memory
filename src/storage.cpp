// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#include "common/storage_handle.h"

#include <cstddef>
#include <limits>
#include <new>
#include <stdexcept>

#include "common/cleanup_diagnostic.h"
#include "common/device.h"
#include "common/execution_context.h"
#include "common/shared_storage.h"
#include "helper/memory_allocator.h"

#if MEMORY_HAS_CUDA || MEMORY_HAS_HIP || MEMORY_HAS_METAL
#include "gpu/caching_allocator.h"
#endif

namespace memory
{

namespace
{
// CPU free callback wired into every storage_handle created by allocate_bytes
// for device_enum::CPU.  ctx is unused (always nullptr for CPU allocations).
void cpu_free_fn(void* /*ctx*/, void* ptr, std::size_t nbytes) noexcept
{
    memory::cpu::memory_allocator::free(ptr, nbytes);
}

#if MEMORY_HAS_CUDA || MEMORY_HAS_HIP || MEMORY_HAS_METAL
// GPU free callback wired into every GPU storage_handle created by allocate_bytes.
// ctx is the cache pointer (obtained at allocate time); this deleter can be called
// by the handle's destructor without requiring the owner to know the stream.
// The cache looks up the allocation stream from the cache_block and deallocates
// using that stream (plan §2.10, R1).
void gpu_free_fn(void* cache_ctx, void* ptr, std::size_t nbytes) noexcept
{
    static_cast<gpu::caching_allocator*>(cache_ctx)->deallocate_with_stream_lookup(ptr, nbytes);
}
#endif

#if MEMORY_HAS_CUDA || MEMORY_HAS_HIP || MEMORY_HAS_METAL
// Guard: is `t` the GPU backend that was compiled in?
constexpr bool is_active_gpu(device_enum t) noexcept
{
#if MEMORY_HAS_CUDA
    return t == device_enum::CUDA;
#elif MEMORY_HAS_HIP
    return t == device_enum::HIP;
#elif MEMORY_HAS_METAL
    return t == device_enum::METAL;
#endif
}
#endif
}  // namespace

storage_handle allocate_bytes(std::size_t nbytes, std::size_t alignment, execution_context ctx)
{
    if (nbytes == 0)
    {
        // Zero-size allocation returns empty storage (plan §5.1): no memory and no
        // allocation lifetime, hence the invalid ID. The device is kept.
        device const dev{ctx.device_type(), static_cast<std::int16_t>(ctx.device_index())};
        return storage_handle(
            nullptr, 0, nullptr, nullptr, dev, storage_provenance::allocated, allocation_id{});
    }

    device const dev{ctx.device_type(), static_cast<std::int16_t>(ctx.device_index())};

    if (ctx.device_type() == device_enum::CPU)
    {
        void* ptr = cpu::memory_allocator::allocate(nbytes, alignment);
        if (!ptr)
        {
            throw std::bad_alloc{};
        }
        return storage_handle(
            ptr,
            nbytes,
            &cpu_free_fn,
            nullptr,
            dev,
            storage_provenance::allocated,
            next_allocation_id());
    }

#if MEMORY_HAS_CUDA || MEMORY_HAS_HIP || MEMORY_HAS_METAL
    if (is_active_gpu(ctx.device_type()))
    {
        // Obtain the per-device cache ONCE; store its address in ctx_ so the
        // free path can reach it directly without a registry lookup
        // (plan §4.3, P2.3 gate: 0 lookups on free).
        gpu::caching_allocator& cache = gpu::caching_allocator_for_device(ctx.device_index());
        void*                   ptr =
            cache.allocate(nbytes, static_cast<gpu::caching_allocator::stream_type>(ctx.stream));
        if (!ptr)
        {
            throw std::bad_alloc{};
        }
        // GPU free: deleter_ = gpu_free_fn (looks up the allocation stream
        // from the cache_block and deallocates). The cache pointer is stored
        // in ctx_ so the deleter can reach the cache without a registry lookup
        // (plan §2.10, R1: GPU handle frees itself).
        return storage_handle(
            ptr,
            nbytes,
            &gpu_free_fn,
            static_cast<void*>(&cache),
            dev,
            storage_provenance::allocated,
            next_allocation_id());
    }
#endif

    throw std::invalid_argument("allocate_bytes: unsupported device type");
}

shared_storage* shared_storage::allocate_inline_cpu(
    std::size_t nbytes, std::size_t alignment, execution_context ctx)
{
    if (nbytes == 0 || ctx.device_type() != device_enum::CPU)
    {
        throw std::invalid_argument(
            "shared_storage::allocate_inline_cpu: requires a CPU context and a non-zero size");
    }
    std::size_t const align =
        alignment < alignof(shared_storage) ? alignof(shared_storage) : alignment;
    std::size_t const header = inline_header_bytes(align);
    if (nbytes > std::numeric_limits<std::size_t>::max() - header)
    {
        throw std::overflow_error(
            "shared_storage::allocate_inline_cpu: control block plus payload overflows size_t");
    }
    void* const block = cpu::memory_allocator::allocate(header + nbytes, align);
    if (block == nullptr)
    {
        throw std::bad_alloc{};
    }
    // No deleter on the embedded handle: release() frees the block itself.
    device const dev{device_enum::CPU, static_cast<std::int16_t>(ctx.device_index())};
    auto* const  storage = construct(
        block,
        storage_handle(
            static_cast<std::byte*>(block) + header,
            nbytes,
            nullptr,
            nullptr,
            dev,
            storage_provenance::allocated,
            next_allocation_id()),
        ctx);
    storage->inline_header_ = header;
    storage->block_free_    = &cpu_free_fn;
    return storage;
}

}  // namespace memory
