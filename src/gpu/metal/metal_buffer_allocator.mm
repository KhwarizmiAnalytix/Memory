// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#include "gpu/metal/metal_buffer_allocator.h"

#include "common/memory_macros.h"

// INFINITY must be visible before Metal.h (MTLAccelerationStructureTypes.h
// uses it in a struct initializer; LLVM clang does not auto-include <math.h>).
#include <cmath>

MEMORY_SUPPRESS_DEPRECATED_BEGIN
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
MEMORY_SUPPRESS_DEPRECATED_END

#include "gpu/metal/metal_caching_allocator.h"

namespace memory::metal
{
namespace
{
id<MTLDevice> system_device()
{
    static id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    return dev;
}
}  // namespace

void* mtl_buffer_handle(void const* host_ptr)
{
    void*  handle = nullptr;
    size_t offset = 0;
    if (!gpu::metal_caching_allocator_for_device(0).resolve_live_allocation(
            host_ptr, &handle, &offset))
    {
        return nullptr;
    }
    return handle;
}

std::size_t mtl_buffer_offset(void const* host_ptr)
{
    void*  handle = nullptr;
    size_t offset = 0;
    if (!gpu::metal_caching_allocator_for_device(0).resolve_live_allocation(
            host_ptr, &handle, &offset))
    {
        return 0;
    }
    return offset;
}

bool device_available()
{
    return system_device() != nil;
}

}  // namespace memory::metal
