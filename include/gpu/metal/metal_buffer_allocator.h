// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#pragma once

// Plain C++ surface for Metal kernel binding — no Objective-C types cross this
// boundary. Allocation/deallocation/copy go through memory::allocator<T> →
// gpu::caching_allocator_for_device (see allocator.h / metal_caching_allocator).
// These helpers only resolve live allocations for setBuffer:offset:.

#include <cstddef>

#include "common/memory_export.h"

namespace memory::metal
{
// Owning id<MTLBuffer> for a live allocation, bridged to void* (not retained).
// Returns nullptr if host_ptr is not a live METAL allocation.
MEMORY_API void* mtl_buffer_handle(void const* host_ptr);

// Byte offset of host_ptr within its owning MTLBuffer (0 at segment base).
MEMORY_API std::size_t mtl_buffer_offset(void const* host_ptr);

// True if MTLCreateSystemDefaultDevice() is available.
MEMORY_API bool device_available();

}  // namespace memory::metal
