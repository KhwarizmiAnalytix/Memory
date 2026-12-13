// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#include "gpu/caching_allocator_profiler_report.h"

#if MEMORY_HAS_PROFILER

namespace memory::gpu
{

void report_caching_allocator_delta(void* ptr,
    const unified_cache_stats&            before,
    const unified_cache_stats&            after,
    int                                   device_index,
    int16_t                               device_type)
{
    const auto delta =
        static_cast<int64_t>(after.bytes_allocated) - static_cast<int64_t>(before.bytes_allocated);
    report_caching_allocator_event(ptr,
        delta,
        after.bytes_allocated.load(std::memory_order_relaxed),
        after.bytes_reserved.load(std::memory_order_relaxed),
        device_index,
        device_type);
}

}  // namespace memory::gpu

#endif  // MEMORY_HAS_PROFILER
