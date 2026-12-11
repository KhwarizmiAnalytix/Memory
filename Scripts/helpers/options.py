# SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

"""Supported, documented setup options. Arbitrary build-tool flags are rejected."""

from typing import TypedDict


class _OptionRequired(TypedDict):
    name: str
    cache: str
    kind: str


# typing.Required/NotRequired need Python 3.11; Ubuntu 22.04 CI images ship
# 3.10, so the optional key lives in a total=False subclass instead.
class Option(_OptionRequired, total=False):
    """A documented CMake option with name, cache variable, kind, and choices."""

    choices: list[str]


OPTIONS: list[Option] = [
    {"name": "shared", "cache": "BUILD_SHARED_LIBS", "kind": "bool"},
    {
        "name": "compile-commands",
        "cache": "CMAKE_EXPORT_COMPILE_COMMANDS",
        "kind": "bool",
    },
    {
        "name": "install-includedir",
        "cache": "CMAKE_INSTALL_INCLUDEDIR",
        "kind": "string",
    },
    {"name": "install-libdir", "cache": "CMAKE_INSTALL_LIBDIR", "kind": "string"},
    {
        "name": "position-independent-code",
        "cache": "CMAKE_POSITION_INDEPENDENT_CODE",
        "kind": "bool",
    },
    {"name": "prefix-path", "cache": "CMAKE_PREFIX_PATH", "kind": "string"},
    {
        "name": "cache-backend",
        "cache": "MEMORY_CACHE_BACKEND",
        "kind": "enum",
        "choices": ["none", "ccache", "sccache", "buildcache"],
    },
    {"name": "cxx-standard", "cache": "MEMORY_CXX_STANDARD", "kind": "string"},
    {"name": "benchmark", "cache": "MEMORY_ENABLE_BENCHMARK", "kind": "bool"},
    {"name": "cache", "cache": "MEMORY_ENABLE_CACHE", "kind": "bool"},
    {"name": "clangtidy", "cache": "MEMORY_ENABLE_CLANGTIDY", "kind": "bool"},
    {"name": "coverage", "cache": "MEMORY_ENABLE_COVERAGE", "kind": "bool"},
    {"name": "examples", "cache": "MEMORY_ENABLE_EXAMPLES", "kind": "bool"},
    {"name": "external", "cache": "MEMORY_ENABLE_EXTERNAL", "kind": "bool"},
    {"name": "fix", "cache": "MEMORY_ENABLE_FIX", "kind": "bool"},
    {"name": "gtest", "cache": "MEMORY_ENABLE_GTEST", "kind": "bool"},
    {"name": "icecc", "cache": "MEMORY_ENABLE_ICECC", "kind": "bool"},
    {"name": "iwyu", "cache": "MEMORY_ENABLE_IWYU", "kind": "bool"},
    {"name": "memkind", "cache": "MEMORY_ENABLE_MEMKIND", "kind": "bool"},
    {"name": "mimalloc", "cache": "MEMORY_ENABLE_MIMALLOC", "kind": "bool"},
    {"name": "mimalloc-stats", "cache": "MEMORY_ENABLE_MIMALLOC_STATS", "kind": "bool"},
    {"name": "numa", "cache": "MEMORY_ENABLE_NUMA", "kind": "bool"},
    {"name": "profiler", "cache": "MEMORY_ENABLE_PROFILER", "kind": "bool"},
    {"name": "sanitizer", "cache": "MEMORY_ENABLE_SANITIZER", "kind": "bool"},
    {"name": "spell", "cache": "MEMORY_ENABLE_SPELL", "kind": "bool"},
    {"name": "tbb", "cache": "MEMORY_ENABLE_TBB", "kind": "bool"},
    {"name": "testing", "cache": "MEMORY_ENABLE_TESTING", "kind": "bool"},
    {"name": "valgrind", "cache": "MEMORY_ENABLE_VALGRIND", "kind": "bool"},
    {
        "name": "gpu-backend",
        "cache": "MEMORY_GPU_BACKEND",
        "kind": "enum",
        "choices": ["none", "cuda", "hip", "metal"],
    },
    {"name": "linker-choice", "cache": "MEMORY_LINKER_CHOICE", "kind": "string"},
    {
        "name": "lto-mode",
        "cache": "MEMORY_LTO_MODE",
        "kind": "enum",
        "choices": ["off", "thin", "full", "ipo", "auto"],
    },
    {"name": "sanitizer-types", "cache": "MEMORY_SANITIZER_TYPE", "kind": "string"},
    {
        "name": "profiler-benchmark",
        "cache": "PROFILER_ENABLE_BENCHMARKS",
        "kind": "bool",
    },
    {"name": "profiler-examples", "cache": "PROFILER_ENABLE_EXAMPLES", "kind": "bool"},
    {"name": "profiler-install", "cache": "PROFILER_ENABLE_INSTALL", "kind": "bool"},
    {"name": "profiler-testing", "cache": "PROFILER_ENABLE_TESTING", "kind": "bool"},
    {
        "name": "profiler-gpu-backend",
        "cache": "PROFILER_GPU_BACKEND",
        "kind": "enum",
        "choices": ["none", "cuda", "hip", "metal"],
    },
]
