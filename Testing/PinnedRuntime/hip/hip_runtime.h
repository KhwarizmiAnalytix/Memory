// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#pragma once
#include "fake_runtime.h"

using hipError_t                              = cudaError_t;
using hipStream_t                             = cudaStream_t;
using hipEvent_t                              = cudaEvent_t;
using hipMemcpyKind                           = cudaMemcpyKind;
using hipDeviceProp_t                         = cudaDeviceProp;
inline constexpr auto hipSuccess              = cudaSuccess;
inline constexpr auto hipErrorOutOfMemory     = cudaErrorMemoryAllocation;
inline constexpr auto hipErrorNotReady        = cudaErrorNotReady;
inline constexpr auto hipEventDisableTiming   = cudaEventDisableTiming;
inline constexpr auto hipHostMallocPortable   = cudaHostAllocPortable;
inline constexpr auto hipMemcpyHostToDevice   = cudaMemcpyHostToDevice;
inline constexpr auto hipMemcpyDeviceToHost   = cudaMemcpyDeviceToHost;
inline auto           hipGetErrorString       = cudaGetErrorString;
inline auto           hipGetLastError         = cudaGetLastError;
inline auto           hipGetDevice            = cudaGetDevice;
inline auto           hipSetDevice            = cudaSetDevice;
inline auto           hipGetDeviceProperties  = cudaGetDeviceProperties;
inline auto           hipRuntimeGetVersion    = cudaRuntimeGetVersion;
inline auto           hipDriverGetVersion     = cudaDriverGetVersion;
inline auto           hipHostMalloc           = cudaHostAlloc;
inline auto           hipHostFree             = cudaFreeHost;
inline auto           hipEventCreateWithFlags = cudaEventCreateWithFlags;
inline auto           hipEventRecord          = cudaEventRecord;
inline auto           hipEventQuery           = cudaEventQuery;
inline auto           hipEventSynchronize     = cudaEventSynchronize;
inline auto           hipEventDestroy         = cudaEventDestroy;
inline auto           hipMemcpyAsync          = cudaMemcpyAsync;
