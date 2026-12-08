// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#pragma once

// CUDA / HIP runtime portability for the caching allocator and allocator<T>
// copy path. Call sites keep CUDA API spellings; HIP builds map them to hip*.
//
// Include only when MEMORY_HAS_CUDA || MEMORY_HAS_HIP.

#include "common/memory_macros.h"

#if MEMORY_HAS_CUDA

#include <cuda_runtime.h>

#elif MEMORY_HAS_HIP

#include <hip/hip_runtime.h>

using cudaError_t    = hipError_t;
using cudaStream_t   = hipStream_t;
using cudaEvent_t    = hipEvent_t;
using cudaMemcpyKind = hipMemcpyKind;
using cudaDeviceProp = hipDeviceProp_t;

// HIP historically used hipErrorOutOfMemory; hipErrorMemoryAllocation is an
// alias on recent ROCm. Prefer OutOfMemory for broader toolkit coverage.
#define cudaSuccess hipSuccess
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaErrorNotReady hipErrorNotReady
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice

#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaHostAlloc hipHostMalloc
#define cudaFreeHost hipHostFree
#define cudaHostAllocPortable hipHostMallocPortable
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventRecord hipEventRecord
#define cudaEventQuery hipEventQuery
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventDestroy hipEventDestroy
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaStreamQuery hipStreamQuery
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaLaunchHostFunc hipLaunchHostFunc
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpyPeer hipMemcpyPeer
#define cudaMemcpyPeerAsync hipMemcpyPeerAsync

// CUDART_CB annotates the calling convention of host callbacks passed to
// cudaLaunchHostFunc/cudaStreamAddCallback (__stdcall on Windows CUDA). HIP
// is Unix-only in this project (see Vectorization/CLAUDE.md), where no such
// annotation is needed.
#define CUDART_CB

#else
#error "gpu/gpu_runtime.h requires MEMORY_HAS_CUDA or MEMORY_HAS_HIP"
#endif
