# Memory Library – GPU/CPU Allocation

[![CI](https://github.com/KhwarizmiAnalytix/Memory/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/KhwarizmiAnalytix/Memory/actions/workflows/ci.yml)
[![Toolchains](https://github.com/KhwarizmiAnalytix/Memory/actions/workflows/toolchains.yml/badge.svg?branch=main)](https://github.com/KhwarizmiAnalytix/Memory/actions/workflows/toolchains.yml)
[![Coverage](https://codecov.io/gh/KhwarizmiAnalytix/Memory/branch/main/graph/badge.svg)](https://app.codecov.io/gh/KhwarizmiAnalytix/Memory)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](CMakeLists.txt)
[![Platforms: Linux, macOS, Windows](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](https://github.com/KhwarizmiAnalytix/Memory/actions/workflows/ci.yml)
[![License: noncommercial or commercial](https://img.shields.io/badge/license-noncommercial%20%2F%20commercial-blue.svg)](LICENSE)

[Quick start](#quick-start) · [Documentation](Docs) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Issues](https://github.com/KhwarizmiAnalytix/Memory/issues)

**What it is:** Unified C++20/23 memory-allocation library for GPU and CPU with three ownership models and compile-time backend selection (CUDA, HIP, Metal, or CPU-only).

**Key features:**
- 🔒 **Three ownership models:** `data_ptr<T>` (unique), `retained_ptr<T>` (shared), `data_view<T>` (borrowed)
- 🧠 **Unified allocator:** `allocator<T>` routes CPU/GPU automatically
- 🎮 **GPU backends:** CUDA, HIP, Metal with PyTorch-style segment caching
- 💻 **CPU backends:** mimalloc, TBB, or platform malloc
- ⚡ **Async-safe:** `copy_token` for async GPU↔CPU transfers
- 📊 **Profiler-friendly:** Memory statistics, snapshots, event reporting

---

## Quick Start

### Build

```bash
# CUDA GPU support
cmake -B build -DMEMORY_GPU_BACKEND=cuda
cmake --build build && ctest --test-dir build

# HIP (AMD)
cmake -B build -DMEMORY_GPU_BACKEND=hip

# Metal (Apple)
cmake -B build -DMEMORY_GPU_BACKEND=metal

# CPU-only
cmake -B build
```

### First Program

```cpp
#include "allocator.h"
#include "common/data_ptr.h"
#include "common/execution_context.h"

using namespace memory;

int main() {
    // Allocate on GPU device 0
    auto ctx = execution_context::cuda(0);
    data_ptr<float> tensor(1000, ctx);

    // Use tensor.data(), tensor.size()
    // Memory freed automatically ✅
    return 0;
}
```

---

## Three Ownership Models – Choose One

### 1. **data_ptr<T>** – Single owner (most common)

```cpp
data_ptr<float> tensor(1000, execution_context::cuda(0));

// Copy is deleted — data_ptr is move-only
// auto copy = tensor;  // ❌ Compilation error

// Explicit deep clone
auto copy = tensor.clone();  // ✅ Allocates new memory

// Move = transfers ownership (cheap)
auto moved = std::move(tensor);  // ✅ Fast
// tensor is now empty
```

**Use when:** You own the lifetime, single component
**Note:** Copying is not implicit — use `clone()` for explicit deep-copy. `clone()` is complete when it returns: for GPU memory it waits for its own copy (one event round trip), so the result can be read on any stream. Use `copy_async()` with a token where overlap matters.

---

### 2. **retained_ptr<T>** – Shared ownership (multi-consumer)

```cpp
// Allocate shared
retained_ptr<float> data = allocator<float>::allocate(
    10_million, execution_context::cuda(0)
);

// Multiple holders (shallow copy, no allocation)
auto ref1 = data;  // ✅ Cheap
auto ref2 = data;  // ✅ Cheap

// Slicing (no copy, just a window)
auto slice1 = data.slice(0, 5_million);
auto slice2 = data.slice(5_million, 5_million);

// Memory freed when ALL holders release
```

**Use when:**
- Multiple kernels/stages share data
- Async copy operations
- Multi-thread access

---

### 3. **data_view<T>** – Borrow (temporary access)

```cpp
data_ptr<float> owner(1000, ctx);

// Borrow for temporary use
{
    data_view<float> view = owner;  // Doesn't own
    process(view);  // Use it
}  // view destroyed; doesn't affect owner
```

**Use when:** Temporary access, kernel arguments, owner guaranteed alive

---

## Common Patterns

### Pattern 1: Async GPU→CPU Copy

```cpp
retained_ptr<float> gpu_data = allocator<float>::allocate(nbytes, ctx_gpu);
retained_ptr<float> cpu_data = allocator<float>::allocate(nbytes, ctx_cpu);

// Async copy (doesn't block; records stream dependencies)
copy_token token = allocator<float>::copy_async(gpu_data, cpu_data);

// Do other work while copy happens
do_other_work();

// Wait for completion before accessing host buffer
token.wait();  // Synchronizes the operation's stream
process(cpu_data);  // Now safe to read
```

**Why retained_ptr:** 
- Both endpoints must survive until `token.wait()` returns
- `retained_ptr` prevents accidental premature deallocation
- The caching allocator defers GPU buffer reuse via `record_stream()` automatically

---

### Pattern 2: Multi-Kernel Pipeline

```cpp
retained_ptr<float> features = feature_extractor(input);

// Each kernel holds a reference (no copies)
enqueue_kernel_a(features, stream_a);  // refcount++
enqueue_kernel_b(features, stream_b);  // refcount++

// Memory freed when BOTH kernels + features release
```

---

### Pattern 3: Operator Workspace

```cpp
// Reusable scratch slab (no malloc per iteration)
gpu_workspace workspace(4_MiB, execution_context::cuda(0));

for (int iter = 0; iter < 1000; ++iter) {
    float* scratch = workspace.acquire<float>(100_KiB);
    my_kernel(scratch, 100_KiB);
    workspace.release();  // Reset cursor, reuse allocation
}
```

---

## Architecture Overview

The [design and implementation plan](Docs/memory_runtime_implementation_plan.md)
is the single design document: architecture, contracts, performance rules,
phased roadmap and current status.

Current structure:

```
data_ptr<T> / retained_ptr<T> / data_view<T>
  └─ allocator<T> (static facade)
      ├─ CPU path → cpu::memory_allocator (mimalloc / TBB / platform aligned malloc)
      └─ GPU path → gpu::caching_allocator_for_device(i)   (per-device registry)
          ├─ cuda_caching_allocator (CUDA or HIP)
          └─ metal_caching_allocator (Metal)
```

**What the GPU cache does:**
- PyTorch-style segment cache: 512 B request rounding; 2 MiB segments for small
  requests, 20 MiB for 1–10 MiB, 2 MiB-rounded large segments
- Per-stream free pools; cross-stream reuse deferred with CUDA/HIP events (`record_stream`)
- OOM recovery: flush cached segments and retry once
- Lock dropped around the driver `malloc`

The plan's target architecture (§4) adds a byte-level `storage_handle` under the
typed handles and removes the registry lookup from the free path.

---

## When to Use What

| Scenario | Use | Why |
|----------|-----|-----|
| **Single owner** | `data_ptr` | Simplest, most efficient |
| **Multi-consumer** | `retained_ptr` | No deep-copies |
| **Async copy** | `retained_ptr` + `copy_token` | Token holds references |
| **Temporary access** | `data_view` | Zero-cost borrow |
| **Scratch space** | `gpu_workspace` | Reusable slab |

---

## Error Handling

```cpp
try {
    auto ptr = allocator<float>::allocate(huge_size, ctx);
} catch (std::bad_alloc const& e) {
    // Flush cache and retry
    gpu::empty_cache(device_index);
    auto ptr = allocator<float>::allocate(smaller_size, ctx);
}
```

**Common errors:**
- `std::bad_alloc` – OOM (after cache flush + retry)
- `std::invalid_argument` – Invalid copy arguments (null endpoint with a non-zero count, unsupported backend combination), invalid adoption (empty deleter, null base with non-zero capacity, non-null base with zero capacity)
- `std::overflow_error` – Byte-count overflow (copy extents, adoption capacity, workspace `acquire<T>`)
- `logging::exception` – Violated preconditions, in every build type: a pointer the cache does not own, a double free, a bad alignment, `gpu_workspace::rebind` while slices are live
- `std::runtime_error` – `copy_token::wait()` on a failed operation

Validation happens before anything is submitted: a copy that throws one of the argument errors has not started, and nothing it reserved is left behind.

### Cleanup failures never throw

Destructors and deleters cannot throw. A failure during cleanup (for example a driver error while freeing, or a pinned buffer that had to be quarantined) is counted instead and reported through `cleanup_diagnostic`:

```cpp
auto const before = cleanup_diagnostic::failure_count(cleanup_source::gpu_cache);
// ... workload ...
if (cleanup_diagnostic::failure_count(cleanup_source::gpu_cache) != before) { /* investigate */ }
```

Sources are `data_ptr`, `retained_ptr`, `pinned_buffer` and `gpu_cache`. `cleanup_diagnostic::set_handler` installs an optional `noexcept` function pointer that runs on the failing thread; it must not allocate or call back into the allocator, and it must stay valid for the life of the process (or be cleared with `nullptr`). The allocator never calls it while holding its own lock.

**Adopting foreign memory:** `allocate_adopted` and `retained_ptr::adopt` require an explicit deleter. If adoption throws, the deleter has not run and you still own the pointer.

---

## Copy Token — Async Operations

### Important: Token Lifecycle

**`copy_token` does NOT retain endpoints.** The caller is responsible for keeping both source and destination buffers alive until `token.wait()` completes:

```cpp
{
    retained_ptr<float> gpu_buf = allocator<float>::allocate(1000, ctx_gpu);
    retained_ptr<float> cpu_buf = allocator<float>::allocate(1000, ctx_cpu);
    
    copy_token token = allocator<float>::copy_async(gpu_buf, cpu_buf);
    
    // ✅ CORRECT: wait before dropping buffers
    token.wait();
}  // Buffers destroyed after token.wait()

// ❌ INCORRECT: buffers destroyed while copy is pending
{
    retained_ptr<float> gpu_buf = allocator<float>::allocate(1000, ctx_gpu);
    retained_ptr<float> cpu_buf = allocator<float>::allocate(1000, ctx_cpu);
    copy_token token = allocator<float>::copy_async(gpu_buf, cpu_buf);
}  // token.wait() not called — copy may still be pending!
```

**Stream recording:** GPU buffers automatically have `record_stream()` called before submission, so the caching allocator defers their reuse until the stream completes. Pageable (non-pinned) CPU buffers require manual synchronization.

`record_stream()` is reuse-only: it does not make a consumer stream wait for the producer. To order a consumer after a copy, call `token.stream_wait(consumer_stream)` (or `token.wait()` on the host). GPU copy endpoints must be the base of a live allocation; interior, freed and foreign GPU pointers are rejected with `std::invalid_argument` before anything is submitted, as is a peer copy between devices that cannot access each other.

**Streams:** pass an explicit stream for GPU work. A null stream is accepted only when the caller and the library agree it means the legacy default stream; an ambiguous null stream, a null stream in per-thread-default-stream mode, and `cudaStreamPerThread` itself are rejected with `std::invalid_argument`.

### Token results are stable

All copies of a token share one operation. The first terminal result (complete or failed) is recorded once and every copy, on every thread, then sees the same result, whatever work is queued on the stream afterwards:

- `state()` returns `pending`, `complete` or `failed` without blocking or throwing.
- `ready()` is true only for `complete`.
- `wait()` returns on `complete`, blocks while `pending`, and throws `std::runtime_error` on `failed`, every time it is called.
- You cannot force a state from user code; only the library decides that an operation completed.

If submission fails after the driver was asked to move data, the library waits on the submitting stream; if it cannot prove the stream is idle, the operation is quarantined and a retained copy keeps its owners alive. It never assumes the copy did not start from the error code alone.

---

## Pinned Host Transfers (CUDA/HIP)

Fast GPU↔CPU copies without page-lock contention:

```cpp
#include "common/pinned_buffer.h"

memory::pinned_buffer<float> host(count, device=0);
host.data()[0..count) = ...;  // Fill on CPU

// Async copy (no page-lock overhead)
host.copy_to_device_async(device_pointer, stream);
// Destruction waits for stream completion before reusing buffer
```

**API:** `copy_to_device_async()`, `copy_from_device_async()`
**Note:** Metal uses shared buffers instead; CPU-only has no pinned memory

---

## Project Structure

```
Memory/
├── CMakeLists.txt           # Build config (MEMORY_ENABLE_*, MEMORY_GPU_BACKEND)
├── BUILD.bazel              # Bazel build
├── Cmake/                   # CUDA, HIP, Metal, TBB, NUMA toolchain modules
├── include/
│   └── memory/
│       ├── allocator.h      # Main: allocator<T>
│       ├── common/          # data_ptr, data_view, retained_ptr, copy_token
│       ├── gpu/             # CUDA/HIP/Metal caching allocators
│       └── helper/          # CPU allocators, pinned memory
└── Testing/Cxx/             # Tests & benchmarks
```

---

## Build Configuration

### Essential CMake Options

| Option | Default | Purpose |
|--------|---------|---------|
| **`MEMORY_GPU_BACKEND`** | `none` | `cuda`, `hip`, `metal`, or `none` (CPU-only). Sets `MEMORY_HAS_CUDA`, `MEMORY_HAS_HIP`, `MEMORY_HAS_METAL` |
| `MEMORY_CXX_STANDARD` | 20 | C++ version: 20 or 23 |
| `MEMORY_ENABLE_TESTING` | ON | Build tests |
| `MEMORY_ENABLE_BENCHMARK` | ON | Build benchmarks |
| `MEMORY_ENABLE_MIMALLOC` | ON | Use mimalloc for CPU |

CMake requires version 3.24 or newer. Compiler minimums follow the selected
standard, matching LinearAlgebra:

| C++ standard | GCC | LLVM Clang | AppleClang | MSVC |
| --- | --- | --- | --- | --- |
| 17 | 9.1 | 9 | 11 | 19.14 |
| 20 | 10 | 11 | 13 | 19.29 |
| 23 | 11 | 17 | 15 | 19.34 |

Compiler requirements are checked on every configure. Tests default to ON
for standalone builds and follow `BUILD_TESTING` when the host sets it;
`BUILD_TESTING=OFF` disables this project's tests even if its own testing
option is ON. Coverage and sanitizers apply to this project's targets,
and disable LTO while enabled. Compiler caches and Icecream are configured
per target; an explicitly selected cache must be installed.

Run CMake configuration regression checks with
`python3 Testing/CMake/check_configurations.py`.


### Optional Features

| Option | Default | Purpose |
|--------|---------|---------|
| `MEMORY_ENABLE_TBB` | OFF | TBB scalable allocator |
| `MEMORY_ENABLE_NUMA` | OFF | NUMA support; per-allocation node binding stays off unless `cpu::memory_allocator::set_numa_placement(true)` |
| `MEMORY_ENABLE_MIMALLOC_STATS` | OFF | Runtime stats reporting |
| `MEMORY_ENABLE_COVERAGE` | OFF | Coverage instrumentation |
| `MEMORY_ENABLE_SANITIZER` | OFF | Sanitizer (`address`, `undefined`, `thread`, `leak`, `memory`) |
| `MEMORY_ENABLE_VALGRIND` | OFF | Run the test suite under Valgrind memcheck |

**See `CMakeLists.txt` for complete list**

---

## Bazel Build (Alternative to CMake)

```bash
# CUDA support
bazel build //:Memory --define memory_enable_cuda=1

# Convenience configs
bazel build //:Memory --config=cuda
bazel build //:Memory --config=hip
bazel build //:Memory --config=tbb
```

See `bazel/memory.bzl` and root `.bazelrc` for available flags.

---

## Continuous integration and coverage

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push and pull request to `main`, and on manual dispatch. One workflow badge covers the whole matrix. The [Codecov](https://codecov.io/gh/KhwarizmiAnalytix/Memory) badge is the Linux line-coverage number for first-party sources.

| Job | Where | What it checks |
|-----|--------|----------------|
| **Linux CPU** | Ubuntu, gcc and clang | Release, plus one Debug build per compiler. `MEMORY_GPU_BACKEND=none`, mimalloc on |
| **Linux allocators** | Ubuntu, gcc | TBB, native malloc, mimalloc stats, NUMA (`libnuma`), memkind, and Profiler |
| **macOS allocators** | macOS, AppleClang | TBB, native malloc, mimalloc stats, Metal, and Profiler. Runs after the sanitizers |
| **Windows allocators** | Windows, MSVC | TBB, native `_aligned_malloc`, and mimalloc stats |
| **macOS CPU** | macOS, AppleClang | Release, CPU backend, mimalloc |
| **Windows CPU** | Windows, MSVC | Release, CPU backend, mimalloc |
| **Bazel** | Ubuntu, macOS, Windows | `bazel build //...` and `bazel test //...` (CPU backend) |
| **Bazel GPU** | Self-hosted NVIDIA and AMD GPUs | Build and test `//...` with CUDA and HIP when `GPU_RUNNERS_AVAILABLE` is `true` |
| **Sanitizers** | Ubuntu and macOS, Clang | ASan, UBSan, and TSan. LeakSanitizer on Ubuntu. Debug, CPU backend |
| **Valgrind** | Ubuntu, gcc | Debug CPU tests under memcheck (`MEMORY_ENABLE_VALGRIND=ON`) |
| **cppcheck** | Ubuntu | Static analysis of `src/`; errors fail the job |
| **Coverage** | Ubuntu, macOS, Windows | Instrumented CPU-backend tests; HTML report uploaded as `coverage-html-<os>` |
| **Windows Profiler** | Windows, MSVC | `MEMORY_ENABLE_PROFILER=ON` against an installed Profiler |
| **Linux CUDA** | Self-hosted NVIDIA GPU | Release tests when `GPU_RUNNERS_AVAILABLE` is `true` |
| **Linux HIP** | Self-hosted AMD GPU | Release tests when `GPU_RUNNERS_AVAILABLE` is `true` |

Hosted jobs exercise every allocator flag the platform accepts. Linux adds NUMA, memkind, and Profiler. macOS adds Metal and Profiler. Windows uses `_aligned_malloc` for the native allocator, builds TBB from source when it is not already installed, and has its own Profiler job. Sanitizer jobs cover AddressSanitizer, UndefinedBehaviorSanitizer, and ThreadSanitizer on Ubuntu and macOS, plus LeakSanitizer on Ubuntu. MemorySanitizer stays local: it needs a C++ standard library built with `-fsanitize=memory`, which the hosted images do not ship. Valgrind and cppcheck run on Ubuntu. CUDA and HIP stay on labeled self-hosted runners (`self-hosted`, `linux`, `gpu`, plus `cuda` or `rocm`) and run only while `GPU_RUNNERS_AVAILABLE` is `true`.

### Coverage

`MEMORY_ENABLE_COVERAGE=ON` instruments the library and runs the CPU test suite. CI collects reports with [coverage-tool](https://github.com/KhwarizmiAnalytix/coverage-tool):

| Platform | Compiler | Collector |
|----------|----------|-----------|
| Linux | gcc | gcov + lcov |
| macOS | Homebrew LLVM clang | llvm-cov |
| Windows | MSVC | OpenCppCoverage |

Linux uploads `build/coverage_filtered.info` to Codecov. macOS and Windows keep HTML artifacts only. [`codecov.yml`](codecov.yml) ignores `ThirdParty/`, `Testing/`, and build trees. Project and patch status use an automatic target with a 1% threshold.

Local Linux run, matching CI:

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DMEMORY_GPU_BACKEND=none \
  -DMEMORY_ENABLE_TESTING=ON \
  -DMEMORY_ENABLE_BENCHMARK=OFF \
  -DMEMORY_ENABLE_COVERAGE=ON
cmake --build build
ctest --test-dir build --output-on-failure
pip install "git+https://github.com/KhwarizmiAnalytix/coverage-tool.git"
coverage-tool --build=build --compiler=gcc
```

Open `build/coverage_report/html/index.html`. On macOS pass `--compiler=clang` (Homebrew LLVM, so `llvm-cov` matches the compiler). On Windows pass `--compiler=msvc` and install OpenCppCoverage first. Codecov merges the default mimalloc build with the Linux allocator builds, so TBB, native malloc, mimalloc stats, NUMA, and memkind are included. macOS Metal, CUDA, and HIP stay outside that Linux upload.

---

## Performance vs PyTorch

`Testing/Cxx/BenchmarkPyTorchComparisonCpu.cpp` and `BenchmarkPyTorchComparisonGpu.cpp` build against
LibTorch (`-DMEMORY_ENABLE_LIBTORCH=ON`, `CMAKE_PREFIX_PATH` pointed at a `torch` install) and compare
Memory's allocators against PyTorch's at two levels: the raw allocator core, and the owning buffer
object (`data_ptr<float>` vs a full tensor). Figures below are median time per allocate/free pair;
speedup = PyTorch / Memory. Both sides are warm (cache already populated); GPU numbers are host
submission time, not GPU-side completion time. Full methodology, caveats, and reproduce steps are in
the linked baseline docs.

**CPU** ([Apple M4 Pro, mimalloc, mobile LibTorch 2.13.0](Docs/baselines/cpu_pytorch_2026-10-06.md)):

| Operation | Size | Memory | PyTorch | Speedup |
|---|---|---:|---:|---:|
| Raw allocator core | 64 B | 5.4 ns | 14.8 ns | 2.74× |
| Raw allocator core | 1 MiB | 222 ns | 232 ns | 1.04× |
| Owning buffer | 16 floats | 6.9 ns | 78.9 ns | 11.36× |
| Owning buffer | 256 Ki floats | 220 ns | 301 ns | 1.37× |

**GPU/CUDA** ([Windows, RTX 4060 Ti, CUDA 13.2, Clang-as-CUDA-compiler](Docs/baselines/gpu_cuda_pytorch_2026-10-11.md)):

| Level | Size | Memory | PyTorch | Speedup |
|---|---|---:|---:|---:|
| Raw allocator core | 4 KiB | 96 ns | 380 ns | 3.96× |
| Raw allocator core | 4 MiB | 95 ns | 382 ns | 4.02× |
| Owning buffer | 16 floats | 77 ns | 850 ns | 11.04× |
| Owning buffer | 256 Ki floats | 73 ns | 907 ns | 12.42× |

One host and one GPU each; not a claim about every platform or driver combination. HIP/ROCm and
multi-GPU comparisons are not run (no hardware).

---

## Understanding the Code

**For users:** See the [**Dependency Graph**](https://claude.ai/artifact/3zHXeRs5FKbxvU6tW5vfqE) for visual architecture
**For integration:** Focus on `allocator<T>`, `data_ptr<T>`, `retained_ptr<T>`, `copy_token`
**For optimization:** See the segment caching strategy in `gpu/cuda_caching_allocator.h`

**Key files:**
- `allocator.h` – Unified allocation facade
- `common/data_ptr.h` – Unique ownership
- `common/retained_ptr.h` – Shared ownership
- `gpu/caching_allocator.h` – GPU dispatcher
- `gpu/cuda_caching_allocator.h` – CUDA/HIP backend
- `gpu/metal/metal_caching_allocator.h` – Metal backend

---

## FAQ

**Q: When should I use data_ptr vs retained_ptr?**
A: Use `data_ptr` by default (single owner). Switch to `retained_ptr` for:
- Multiple kernels/stages needing same data
- Async copy operations
- Sharing across threads

**Q: Does copying data_ptr allocate new memory?**
A: Copying is deleted (`data_ptr` is move-only). Call `clone()` for a deep copy; use `std::move()` or `data_view` otherwise.

**Q: Can I mix CUDA and HIP?**
A: No, choose one at build time (compile-time exclusive).

**Q: How do I avoid memory leaks?**
A: Destructors handle cleanup. Just avoid double-free:
- Don't manually deallocate
- Don't copy data_ptr unnecessarily
- Don't keep data_view longer than owner

**Q: Does a zero-size allocation have an identity?**
A: No. A zero-size, default-constructed or moved-from `data_ptr` is empty and has an invalid `allocation_id`; there is no memory and no allocation lifetime. Real ids come from one process-wide generator and are never reset or reused.

**Q: What if I run out of GPU memory?**
A: Allocators throw `std::bad_alloc`. Call `gpu::empty_cache(device_index)` to free unused cached blocks.

---

## Known Issues

**GPU cache churn crash (held, unconfirmed).** A benchmark that creates many `cuda_caching_allocator` instances and runs millions of allocate/free pairs crashed intermittently with an access violation on the maintainers' test machine. That machine also crashes a control program with no Memory code and has processor machine-check events, so the crash is not attributed to Memory and has not been cleared either. It needs a rerun on healthy hardware. Until then, treat the GPU caching allocator as unaccepted for long-running churn workloads. Details, reproduction and next steps: [plan Appendix B](Docs/memory_runtime_implementation_plan.md).

---

## Next Steps

- Read test files in `Testing/Cxx/` for more examples
- Read the [design and implementation plan](Docs/memory_runtime_implementation_plan.md) for architecture, status and next work
- Enable `-DMEMORY_HAS_PROFILER=1` to monitor memory usage
- Use `gpu::memory_stats()` and `gpu::memory_snapshot()` for profiling

### Reproducing CI with the setup helper

CI and local builds use the documented dotted actions and named options from
`python Scripts/setup.py --help`:

```sh
python Scripts/setup.py config.build.test.release.ninja.clang --build-dir build
python Scripts/setup.py install.release --build-dir build --install-prefix install
python Scripts/setup.py config.build.test --build-dir build-debug --compiler clang-cl --build-type Debug --testing on --benchmark off
```

Only declared options are accepted. Tool commands, raw build-system arguments,
and a `--` argument separator are rejected. Paths, backend selections, GPU
architectures, test filters, and installation settings have named options in
the usage text. `--source-dir` selects a dependency or installed-package consumer
project. `verifycache --build-dir build --target TARGET` checks the launcher and
clean-rebuild cache hits. `verifytoolchain` checks the compiler selected by Ninja.
Run Windows Ninja builds in a Visual Studio developer environment.

Bazel CI uses the same action style and the options listed by
`python Scripts/setup_bazel.py --help`, for example:

```sh
python Scripts/setup_bazel.py build.test --target //Testing/... --compiler default --test-output errors
```

## Related projects

- [Logging](https://github.com/KhwarizmiAnalytix/Logging): logging with selectable backends
- [Vectorization](https://github.com/KhwarizmiAnalytix/Vectorization): vectorized expressions on CPU and GPU
- [Profiler](https://github.com/KhwarizmiAnalytix/Profiler): timelines and hotspot reports

## License

<!-- license:begin (managed by lint-tool license) -->
Dual licensed:

- **Free for noncommercial use**, including research, study and academic work, under [PolyForm-Noncommercial-1.0.0](LICENSE).
- **Commercial use requires a commercial licence** from XSigma: <licensing@xsigma.co.uk>.

Third-party material keeps its own licence.
<!-- license:end -->
