// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#pragma once

#include "common/memory_macros.h"

#if MEMORY_HAS_PROFILER

#include <cstdint>

#include <profiler.h>

#include "common/memory_export.h"
#include "profiler/profiling_gate.h"
#include "profiler/unified_memory_stats.h"

namespace memory::gpu
{

/**
 * @brief Reports one caching-allocator allocate/deallocate to the active
 * session, mirroring CUDACachingAllocator's reportMemoryUsageToProfiler.
 *
 * @p alloc_size is the known block size (positive alloc, negative free) --
 * not a caller-supplied size, which deallocate ignores. Predicted-false
 * `memory_profiling_active()` so idle sessions skip the report.
 *
 * @param device_type Raw profiler::device_enum value (CPU=0, CUDA=1, HIP=2,
 *        PrivateUse1=3).
 */
MEMORY_FORCE_INLINE void report_caching_allocator_event(void* ptr,
    int64_t                                                   alloc_size,
    size_t                                                    total_allocated,
    size_t                                                    total_reserved,
    int                                                       device_index,
    int16_t                                                   device_type)
{
    if MEMORY_UNLIKELY (detail::profiling_gate::active(
                            [] { return profiler::memory_profiling_active(); }))
    {
        profiler::report_memory_usage(ptr,
            alloc_size,
            total_allocated,
            total_reserved,
            device_type,
            static_cast<int16_t>(device_index));
    }
}

/**
 * @brief Reports a caching-allocator OOM (`c10::reportOutOfMemoryToProfiler`).
 */
MEMORY_FORCE_INLINE void report_caching_allocator_oom(int64_t alloc_size,
    size_t                                                    total_allocated,
    size_t                                                    total_reserved,
    int                                                       device_index,
    int16_t                                                   device_type)
{
    if MEMORY_UNLIKELY (profiler::memory_profiling_active())
    {
        profiler::report_out_of_memory(alloc_size,
            total_allocated,
            total_reserved,
            device_type,
            static_cast<int16_t>(device_index));
    }
}

/**
 * @brief Test helper: diffs two `unified_cache_stats` snapshots into one
 * `report_caching_allocator_event`. Production allocators report the known
 * block size instead of scanning pools.
 */
MEMORY_API void report_caching_allocator_delta(void* ptr,
    const unified_cache_stats&                       before,
    const unified_cache_stats&                       after,
    int                                              device_index,
    int16_t                                          device_type);

}  // namespace memory::gpu

#endif  // MEMORY_HAS_PROFILER
