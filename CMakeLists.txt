# SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

# =============================================================================
# Memory — CMakeLists.txt
#
# CPU/GPU allocators, mimalloc integration, CUDA/HIP device memory, NUMA-aware
# allocation, and per-allocator statistics.
#
# Public compile definitions: MEMORY_HAS_TBB=1/0       — TBB scalable allocator
# active MEMORY_HAS_CUDA=1/0      — CUDA device-memory support compiled in
# MEMORY_HAS_HIP=1/0       — HIP/ROCm device-memory support compiled in
# MEMORY_HAS_MIMALLOC=1/0  — mimalloc high-perf allocator active
# MEMORY_HAS_NUMA=1/0      — NUMA-aware allocation available
# MEMORY_HAS_MEMKIND=1/0   — memkind extended-memory library available. Logging
# is a required sibling module (always links Logging::Logging).
# =============================================================================
cmake_minimum_required(VERSION 3.24)

# Standalone CMake package — any C++ project can consume it via
# add_subdirectory; XSigma is one consumer (via the ThirdParty/Memory submodule
# + ThirdParty/memory.cmake host overlay), not a required host.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(
    Memory
    VERSION 1.0.0
    DESCRIPTION
      "CPU/GPU allocators, mimalloc integration, CUDA/HIP/Metal device memory"
    HOMEPAGE_URL "https://github.com/KhwarizmiAnalytix/Memory"
    LANGUAGES CXX C
  )
  set(MEMORY_STANDALONE ON)
  option(BUILD_SHARED_LIBS "Build shared libraries" ON)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
  set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
else()
  set(MEMORY_STANDALONE OFF)
endif()

# Own CMake modules: toolchain helpers (lto/cache/sanitize/...), the
# memory_add_third_party_library machinery (third_party_helpers.cmake),
# Memory-owned feature finders (cuda/hip/metal/numa/tbb_memory), and
# test/sibling dependency resolvers (MemoryDependencies.cmake) all live in
# Cmake/.
set(MEMORY_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(MEMORY_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}")
include(GNUInstallDirs)

# memory_add_third_party_library + alias/folder helpers. When embedded in XSigma
# these use project-owned names so the host's helpers remain intact.
include("${MEMORY_SOURCE_DIR}/Cmake/third_party_helpers.cmake")

# --- Section 1: Feature flags (MEMORY_ENABLE_*) ---

# Link-Time Optimization — disabled when MEMORY_ENABLE_COVERAGE or
# MEMORY_ENABLE_SANITIZER is ON (LTO conflicts with profiling instrumentation
# and typical sanitizer workflows).
include("${MEMORY_SOURCE_DIR}/Cmake/lto.cmake")
memory_lto_compute_default(_lto_default PROFILE PERFORMANCE)
set(MEMORY_LTO_MODE "${_lto_default}"
    CACHE STRING "LTO mode for Memory: off | thin | full | ipo | auto"
)
set_property(CACHE MEMORY_LTO_MODE PROPERTY STRINGS off thin full ipo auto)

# Coverage instrumentation — activates -fprofile-instr-generate / --coverage
# compiler flags for this module only. LTO is automatically skipped when
# coverage is enabled.
option(MEMORY_ENABLE_COVERAGE "Enable coverage instrumentation for Memory" OFF)

# Testing — gates add_subdirectory(Testing/Cxx).
set(_memory_testing_default ${MEMORY_STANDALONE})
if(DEFINED BUILD_TESTING)
  set(_memory_testing_default ${BUILD_TESTING})
endif()
option(MEMORY_ENABLE_TESTING "Build Memory test suite"
       ${_memory_testing_default}
)
# Respect the host's global veto, including on reconfigure.
if(DEFINED BUILD_TESTING AND NOT BUILD_TESTING)
  set(MEMORY_ENABLE_TESTING OFF)
endif()

# Examples — gates add_subdirectory(Examples) when Memory examples exist.
option(MEMORY_ENABLE_EXAMPLES "Build Memory example programs" OFF)

# Google Test integration for Memory tests.
option(MEMORY_ENABLE_GTEST "Enable GoogleTest for Memory" ON)

# When ON and target Profiler::Profiler exists (via find_package): link Profiler
# and set MEMORY_HAS_PROFILER=1, so the CPU allocator and GPU caching allocators
# can report allocation/deallocation/OOM events via
# profiler::report_memory_usage() / report_out_of_memory(). CPU allocate/free
# compile those calls out when this is 0; when it is 1 they run only after
# profiler::memory_profiling_active() (predicted-false). Profiler is not a
# vendored submodule — install it separately and point CMAKE_PREFIX_PATH at its
# install prefix.
option(MEMORY_ENABLE_PROFILER
       "Enable profiling support via an installed Profiler library" OFF
)

# Microsoft mimalloc — high-performance drop-in malloc replacement. ON by
# default to match the CMake project default.
option(MEMORY_ENABLE_MIMALLOC
       "Enable Microsoft mimalloc high-performance memory allocator" ON
)
mark_as_advanced(MEMORY_ENABLE_MIMALLOC)

# mimalloc statistics — OFF by default. mimalloc's own switch is MI_STATS (0 =
# counters compiled out, 1 = fast counters). ON forces MI_STATS=1 before the
# vendored subdirectory is added, so mi_stats_print() and the
# cpu::memory_allocator stats helpers report real counters.
option(MEMORY_ENABLE_MIMALLOC_STATS
       "Compile mimalloc statistics support (MI_STATS=1)" OFF
)
mark_as_advanced(MEMORY_ENABLE_MIMALLOC_STATS)

# memkind — Linux-only extended-memory allocator (pmem, HBM, etc.). Forced OFF
# on non-Linux platforms via the platform-constraint block below.
option(MEMORY_ENABLE_MEMKIND
       "Enable memkind extended-memory allocator (Linux only)" OFF
)

# Google Benchmark integration for micro-benchmarking allocator paths.
option(MEMORY_ENABLE_BENCHMARK
       "Enable Google Benchmark for Memory (Release-like builds only)" ON
)

# Icecream distributed compilation launcher (rarely needed; hidden by default).
option(MEMORY_ENABLE_ICECC
       "Use Icecream (icecc) distributed compiler for Memory" OFF
)
mark_as_advanced(MEMORY_ENABLE_ICECC)

# Per-target compiler cache — wraps every compile command with ccache / sccache
# etc. to speed up incremental and CI rebuilds. ON by default.
option(MEMORY_ENABLE_CACHE "Enable compiler caching for the Memory target" ON)
mark_as_advanced(MEMORY_ENABLE_CACHE)

option(MEMORY_ENABLE_CLANGTIDY "Enable clang-tidy static analysis for Memory"
       OFF
)
mark_as_advanced(MEMORY_ENABLE_CLANGTIDY)

option(MEMORY_ENABLE_FIX
       "Enable clang-tidy fix-errors and fix options for Memory" OFF
)
mark_as_advanced(MEMORY_ENABLE_FIX)

option(MEMORY_ENABLE_IWYU "Enable include-what-you-use analysis for Memory" OFF)
mark_as_advanced(MEMORY_ENABLE_IWYU)

option(MEMORY_ENABLE_SANITIZER
       "Build Memory with sanitizer support (Clang/GCC only)" OFF
)
set(MEMORY_SANITIZER_TYPE
    "address"
    CACHE
      STRING
      "Sanitizer type for Memory. Options: address, undefined, thread, memory, leak"
)

set_property(
  CACHE MEMORY_SANITIZER_TYPE PROPERTY STRINGS address undefined thread memory
                                       leak
)
mark_as_advanced(MEMORY_ENABLE_SANITIZER MEMORY_SANITIZER_TYPE)

option(MEMORY_ENABLE_SPELL "Enable check-only spell checking for Memory" OFF)
mark_as_advanced(MEMORY_ENABLE_SPELL)

option(MEMORY_ENABLE_VALGRIND "Execute Memory test suite with Valgrind" OFF)
mark_as_advanced(MEMORY_ENABLE_VALGRIND)
set(MEMORY_LINKER_CHOICE "default"
    CACHE STRING "Linker for Memory: default, lld, mold, gold, lld-link"
)

set_property(
  CACHE MEMORY_LINKER_CHOICE PROPERTY STRINGS default lld mold gold lld-link
)
mark_as_advanced(MEMORY_LINKER_CHOICE)
set(MEMORY_CACHE_BACKEND
    "none"
    CACHE
      STRING
      "Compiler cache backend for Memory. Options: none, ccache, sccache, buildcache"
)

set_property(
  CACHE MEMORY_CACHE_BACKEND PROPERTY STRINGS none ccache sccache buildcache
)
mark_as_advanced(MEMORY_CACHE_BACKEND)

# GPU backend selector — drives CUDA/HIP toolchain detection and compile
# definitions. Can be set from the command line:
# -DMEMORY_GPU_BACKEND=cuda|hip|none
set(MEMORY_GPU_BACKEND "none"
    CACHE STRING "GPU backend for Memory: none, cuda, hip, metal"
)
set_property(CACHE MEMORY_GPU_BACKEND PROPERTY STRINGS none cuda hip metal)
if(NOT MEMORY_GPU_BACKEND MATCHES "^(none|cuda|hip|metal)$")
  message(
    FATAL_ERROR
      "MEMORY_GPU_BACKEND must be one of: none, cuda, hip, metal (got '${MEMORY_GPU_BACKEND}')"
  )
endif()
if(MEMORY_GPU_BACKEND STREQUAL "metal" AND NOT APPLE)
  message(
    FATAL_ERROR "MEMORY_GPU_BACKEND=metal is only supported on Apple platforms."
  )
endif()

# C++ standard — applied to every TU in this module via CMAKE_CXX_STANDARD.
set(MEMORY_CXX_STANDARD "20" CACHE STRING
                                   "C++ standard for Memory. Options: 20 23"
)
set_property(CACHE MEMORY_CXX_STANDARD PROPERTY STRINGS 20 23)
if(NOT MEMORY_CXX_STANDARD MATCHES "^(20|23)$")
  message(FATAL_ERROR "MEMORY_CXX_STANDARD must be one of: 20 23")
endif()

# Platform constraints — NUMA and memkind are Linux-only kernel/library
# interfaces. Silently force them OFF on Windows and macOS so downstream callers
# do not need to guard every reference to MEMORY_ENABLE_NUMA /
# MEMORY_ENABLE_MEMKIND.
if(NOT UNIX)
  set(MEMORY_ENABLE_NUMA OFF
      CACHE BOOL "Enable NUMA node allocation (Linux only)" FORCE
  )
endif()
if(NOT UNIX OR APPLE)
  set(MEMORY_ENABLE_MEMKIND OFF
      CACHE BOOL "Enable memkind allocator (Linux only)" FORCE
  )
endif()

# --- Section 2: CMake module includes --- Order: introspection → toolchain
# helpers → Memory-owned finders → coverage/sanitizer → LTO/linker.

# a) Standard CMake introspection
include(CheckCXXSourceCompiles)
include(CheckCXXSourceRuns)
include(CheckSymbolExists)

# b) Shared toolchain helpers
set(CMAKE_CXX_STANDARD ${MEMORY_CXX_STANDARD})
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
include("${MEMORY_SOURCE_DIR}/Cmake/checks.cmake") # Compiler and platform
                                                   # requirements
include("${MEMORY_SOURCE_DIR}/Cmake/build_type.cmake") # Validates / normalises
                                                       # CMAKE_BUILD_TYPE

# Benchmarks measure optimized code: a Debug (or coverage/sanitizer) build says
# nothing about performance, so they are only built when the build type is
# optimized. Multi-config generators decide at build time, so they keep the
# option.
if(MEMORY_ENABLE_BENCHMARK AND NOT CMAKE_CONFIGURATION_TYPES)
  string(TOUPPER "${CMAKE_BUILD_TYPE}" _memory_bench_type)
  if(NOT _memory_bench_type MATCHES "^(RELEASE|RELWITHDEBINFO|MINSIZEREL)$")
    message(
      STATUS
        "Memory: benchmarks disabled for CMAKE_BUILD_TYPE='${CMAKE_BUILD_TYPE}' (Release-like builds only)"
    )
    set(MEMORY_ENABLE_BENCHMARK OFF)
  endif()
endif()
include("${MEMORY_SOURCE_DIR}/Cmake/platform.cmake") # Platform flags (macOS
                                                     # rpath, Windows /utf-8, …)
include(CMakeDependentOption)

include("${MEMORY_SOURCE_DIR}/Cmake/cache.cmake") # Configures per-target
                                                  # compiler cache launcher
include("${MEMORY_SOURCE_DIR}/Cmake/memory_utils.cmake") # Memory-specific
                                                         # compiler checks (NUMA
                                                         # availability)

# c) Memory-owned feature finders (Cmake/)
if(MEMORY_GPU_BACKEND STREQUAL "cuda")
  include("${MEMORY_SOURCE_DIR}/Cmake/cuda.cmake") # Detects/configures CUDA
elseif(MEMORY_GPU_BACKEND STREQUAL "hip")
  include("${MEMORY_SOURCE_DIR}/Cmake/hip.cmake") # Detects/configures HIP/ROCm
elseif(MEMORY_GPU_BACKEND STREQUAL "metal")
  include("${MEMORY_SOURCE_DIR}/Cmake/metal.cmake") # Detects/configures Apple
                                                    # Metal
endif()
include("${MEMORY_SOURCE_DIR}/Cmake/tbb_memory.cmake") # Finds/builds TBB
                                                       # scalable allocator when
                                                       # MEMORY_ENABLE_TBB=ON
include("${MEMORY_SOURCE_DIR}/Cmake/numa.cmake") # Finds NUMA library when
                                                 # MEMORY_ENABLE_NUMA=ON
if(MEMORY_ENABLE_SANITIZER)
  set(MEMORY_ENABLE_MIMALLOC OFF)
  include("${MEMORY_SOURCE_DIR}/Cmake/sanitize.cmake")
endif()

# Valgrind and mimalloc do not play nicely together: mimalloc can reserve very
# large virtual address ranges which triggers Valgrind internal errors/crashes.
if(MEMORY_ENABLE_VALGRIND)
  set(MEMORY_ENABLE_MIMALLOC OFF
      CACHE BOOL "Disable mimalloc when running under Valgrind" FORCE
  )
endif()

# Statistics only make sense when mimalloc itself is compiled in.
if(NOT MEMORY_ENABLE_MIMALLOC AND MEMORY_ENABLE_MIMALLOC_STATS)
  message(
    WARNING
      "MEMORY_ENABLE_MIMALLOC_STATS requires MEMORY_ENABLE_MIMALLOC — disabling"
  )
  set(MEMORY_ENABLE_MIMALLOC_STATS OFF
      CACHE BOOL "Requires MEMORY_ENABLE_MIMALLOC" FORCE
  )
endif()
if(MEMORY_ENABLE_SPELL)
  include("${MEMORY_SOURCE_DIR}/Cmake/spell.cmake")
endif()
if(MEMORY_ENABLE_VALGRIND)
  include("${MEMORY_SOURCE_DIR}/Cmake/valgrind.cmake")
endif()
include("${MEMORY_SOURCE_DIR}/Cmake/helper_macros.cmake")

if(MEMORY_STANDALONE)
  include(CTest)
endif()
if(MEMORY_ENABLE_TESTING)
  enable_testing()
endif()

# d) Target-scoped coverage; LTO is skipped when instrumentation is enabled.
if(MEMORY_ENABLE_COVERAGE)
  include("${MEMORY_SOURCE_DIR}/Cmake/coverage.cmake")
elseif(MSVC)
  string(APPEND CMAKE_EXE_LINKER_FLAGS " /DEBUG:FULL")
  string(APPEND CMAKE_SHARED_LINKER_FLAGS " /DEBUG:FULL")
endif()

# --- Third-party dependencies owned by Memory ---
# Host (XSigma) ThirdParty vs this repo's nested ThirdParty/. Standalone
# (CMAKE_SOURCE_DIR == this repo) resolves to the nested ThirdParty/; embedded
# in XSigma resolves to the host's.
include("${MEMORY_SOURCE_DIR}/Cmake/MemoryDependencies.cmake")

set(_memory_own_tp "${CMAKE_CURRENT_SOURCE_DIR}/ThirdParty")
set(_memory_host_tp "${CMAKE_SOURCE_DIR}/ThirdParty")

macro(_memory_tp_root _component _out)
  set(${_out} "")
  if(EXISTS "${_memory_host_tp}/${_component}/CMakeLists.txt")
    set(${_out} "${_memory_host_tp}")
  elseif(EXISTS "${_memory_own_tp}/${_component}/CMakeLists.txt")
    set(${_out} "${_memory_own_tp}")
  else()
    set(${_out} "${_memory_own_tp}")
  endif()
endmacro()

_memory_tp_root(mimalloc _tp_mimalloc)

if(MEMORY_ENABLE_MIMALLOC)
  # mimalloc-specific options
  set(MI_BUILD_TESTS OFF CACHE BOOL "Disable mimalloc tests" FORCE)
  set(MI_BUILD_OBJECT OFF CACHE BOOL "Disable mimalloc object library" FORCE)
  set(MI_INSTALL_TOPLEVEL OFF CACHE BOOL "Disable mimalloc top-level install"
                                    FORCE
  )
  set(MI_OVERRIDE OFF CACHE BOOL "Disable mimalloc malloc override" FORCE)
  set(MI_BUILD_SHARED OFF CACHE BOOL "Build mimalloc as static library" FORCE)
  set(MI_BUILD_STATIC ON CACHE BOOL "Build mimalloc as static library" FORCE)

  # mimalloc records MI_STATS into the static library while its subdirectory is
  # added. Set the cache first. A compile definition applied afterwards cannot
  # replace that value. The macro mimalloc reads is MI_STATS.
  if(MEMORY_ENABLE_MIMALLOC_STATS)
    set(MI_STATS "ON" CACHE STRING "Enable mimalloc statistics (MI_STATS=1)"
                            FORCE
    )
  else()
    set(MI_STATS "OFF"
        CACHE STRING "Compile out mimalloc statistics (MI_STATS=0)" FORCE
    )
  endif()

  # mimalloc is private to Memory, so it is linked statically from the bundled
  # source. That keeps the options above (MI_OVERRIDE OFF, MI_STATS) in force.
  # An installed package would bring its own build options, or a shared library.
  memory_add_third_party_library(
    mimalloc
    BUNDLED_ONLY
    CONDITION
    MEMORY_ENABLE_MIMALLOC
    LIBRARY_TYPE
    STATIC
    SOURCE_DIR
    "${_tp_mimalloc}/mimalloc"
    LIBRARY_TYPE_VAR
    MI_BUILD_STATIC
    # Do not list -Wno-strict-prototypes here: FILTER_FLAGS removes flags from
    # CMAKE_*_FLAGS, which would drop the toolchain's prototype warning
    # suppression for mimalloc C sources.
    FILTER_FLAGS
    "-flto=thin"
    "-flto=full"
    MEMORY_TARGETS
    "Mimalloc::mimalloc=mimalloc|mimalloc-static"
    INCLUDE_DIR
    "${_tp_mimalloc}/mimalloc/include"
    AUTO_ADD_TO_DEPENDENCIES
    OFF
  )

  list(APPEND MEMORY_DEPENDENCY_INCLUDE_DIRS "${_tp_mimalloc}/mimalloc/include")

  # Xcode requires the same sources in every configuration. mimalloc otherwise
  # switches between separate sources in Debug and static.c in Release.
  if(CMAKE_GENERATOR STREQUAL "Xcode" AND TARGET mimalloc-static)
    get_target_property(_memory_mimalloc_imported mimalloc-static IMPORTED)
    if(NOT _memory_mimalloc_imported)
      set_property(
        TARGET mimalloc-static PROPERTY SOURCES
                                        "${_tp_mimalloc}/mimalloc/src/static.c"
      )
    endif()
  endif()

  # MinGW: mimalloc links Windows system libs as bare names; patch to -l<name>.
  if(WIN32 AND (MINGW OR CMAKE_CXX_COMPILER MATCHES "msys64")
     AND TARGET mimalloc-static
  )
    set(_mi_win_syslibs psapi shell32 user32 advapi32 bcrypt)
    get_target_property(_mi_ll mimalloc-static LINK_LIBRARIES)
    if(_mi_ll)
      set(_changed FALSE)
      foreach(_lib IN LISTS _mi_win_syslibs)
        if("${_lib}" IN_LIST _mi_ll)
          list(REMOVE_ITEM _mi_ll "${_lib}")
          list(APPEND _mi_ll "-l${_lib}")
          set(_changed TRUE)
        endif()
      endforeach()
      if(_changed)
        set_property(TARGET mimalloc-static PROPERTY LINK_LIBRARIES "${_mi_ll}")
        message(STATUS "mimalloc: patched LINK_LIBRARIES for MinGW (-l prefix)")
      endif()
    endif()
    get_target_property(_mi_il mimalloc-static INTERFACE_LINK_LIBRARIES)
    if(_mi_il)
      set(_changed FALSE)
      foreach(_lib IN LISTS _mi_win_syslibs)
        if("${_lib}" IN_LIST _mi_il)
          list(REMOVE_ITEM _mi_il "${_lib}")
          list(APPEND _mi_il "-l${_lib}")
          set(_changed TRUE)
        endif()
        set(_ge "$<LINK_ONLY:${_lib}>")
        set(_ge2 "$<LINK_ONLY:-l${_lib}>")
        if("${_ge}" IN_LIST _mi_il)
          list(REMOVE_ITEM _mi_il "${_ge}")
          list(APPEND _mi_il "${_ge2}")
          set(_changed TRUE)
        endif()
      endforeach()
      if(_changed)
        set_property(
          TARGET mimalloc-static PROPERTY INTERFACE_LINK_LIBRARIES "${_mi_il}"
        )
        message(
          STATUS
            "mimalloc: patched INTERFACE_LINK_LIBRARIES for MinGW (-l prefix)"
        )
      endif()
    endif()
  endif()
endif()
# --- Section 3: MEMORY_ENABLE_* → MEMORY_HAS_* compile definitions ---
# TBB/CUDA/HIP/NUMA flags come from Section 2 finders; mapped after those
# includes.
include("${MEMORY_SOURCE_DIR}/Cmake/compile_definitions.cmake")
# Per-allocator call-site tracking (opt-in; adds overhead).
compile_definition(MEMORY_COMPILE_DEFINITIONS MEMORY_ENABLE_MIMALLOC)
compile_definition(MEMORY_COMPILE_DEFINITIONS MEMORY_ENABLE_MIMALLOC_STATS)
compile_definition(MEMORY_COMPILE_DEFINITIONS MEMORY_ENABLE_MEMKIND)
compile_definition(MEMORY_COMPILE_DEFINITIONS MEMORY_ENABLE_NUMA)
compile_definition(MEMORY_COMPILE_DEFINITIONS MEMORY_ENABLE_TBB)
if(MEMORY_GPU_BACKEND STREQUAL "cuda")
  list(APPEND MEMORY_COMPILE_DEFINITIONS MEMORY_HAS_CUDA=1 MEMORY_HAS_HIP=0
       MEMORY_HAS_METAL=0
  )
elseif(MEMORY_GPU_BACKEND STREQUAL "hip")
  list(APPEND MEMORY_COMPILE_DEFINITIONS MEMORY_HAS_CUDA=0 MEMORY_HAS_HIP=1
       MEMORY_HAS_METAL=0
  )
elseif(MEMORY_GPU_BACKEND STREQUAL "metal")
  list(APPEND MEMORY_COMPILE_DEFINITIONS MEMORY_HAS_CUDA=0 MEMORY_HAS_HIP=0
       MEMORY_HAS_METAL=1
  )
else()
  list(APPEND MEMORY_COMPILE_DEFINITIONS MEMORY_HAS_CUDA=0 MEMORY_HAS_HIP=0
       MEMORY_HAS_METAL=0
  )
endif()
list(APPEND MEMORY_DEPENDENCY_COMPILE_DEFINITIONS ${MEMORY_COMPILE_DEFINITIONS})

# Required Logging dependency — Memory uses Logging's
# LOGGING_CHECK/LOGGING_THROW/ LOGGING_LOG_* macros directly
# (`<include/logging.h>`). Submodule-or-FetchContent when standalone; reuses the
# host's Logging host-overlay wiring when embedded in XSigma.
memory_setup_logging()
if(NOT TARGET Logging::Logging)
  message(
    FATAL_ERROR
      "Memory requires Logging::Logging. memory_setup_logging() should have provided it."
  )
endif()
memory_check_dependency_linkage(Logging::Logging)
# Wrapped in $<BUILD_INTERFACE:...>: Logging is built in-tree
# (submodule/FetchContent) or via the host's own wiring when embedded, not via
# find_package(), so it is not itself part of MemoryTargets' export set. Without
# this wrapper, install(EXPORT MemoryTargets) refuses to export Memory with
# "which requires target Logging that is not in any export set" (same failure
# mode Profiler::Profiler hits below; see Profiler/CMakeLists.txt's own
# $<BUILD_INTERFACE:...>-wrapped PROFILER_DEPENDENCY_LIBS for the identical
# pattern). BUILD_INTERFACE keeps Logging linked for Memory's own build and for
# in-tree consumers (tests/benchmarks, or a parent project's
# add_subdirectory(Memory)); MemoryConfig.cmake.in re-attaches Logging::Logging
# to the installed Memory::Memory target's INTERFACE_LINK_LIBRARIES after
# resolving it via find_dependency(Logging), so installed consumers still get it
# transitively.
list(APPEND MEMORY_DEPENDENCY_LIBS "$<BUILD_INTERFACE:Logging::Logging>")
list(APPEND MEMORY_DEPENDENCY_INCLUDE_DIRS
     "$<TARGET_PROPERTY:Logging::Logging,INTERFACE_INCLUDE_DIRECTORIES>"
)

# Optional Profiler sibling — find_package(Profiler) when standalone (not a
# ThirdParty submodule); reuses the host's Profiler wiring when embedded in
# XSigma. Only wire link when MEMORY_ENABLE_PROFILER and the target exists.
memory_setup_profiler()
set(MEMORY_HAS_PROFILER_BUILD 0)
if(MEMORY_ENABLE_PROFILER AND TARGET Profiler::Profiler)
  set(MEMORY_HAS_PROFILER_BUILD 1)
  # Same $<BUILD_INTERFACE:...> wrapper and rationale as Logging::Logging above
  # -- Profiler is also built in-tree (not find_package()-found) in the common
  # standalone case, and MemoryConfig.cmake.in re-attaches it for installed
  # consumers via a conditional find_dependency(Profiler).
  list(APPEND MEMORY_DEPENDENCY_LIBS "$<BUILD_INTERFACE:Profiler::Profiler>")
  list(APPEND MEMORY_DEPENDENCY_INCLUDE_DIRS
       "$<TARGET_PROPERTY:Profiler::Profiler,INTERFACE_INCLUDE_DIRECTORIES>"
  )
endif()
list(APPEND MEMORY_DEPENDENCY_COMPILE_DEFINITIONS
     MEMORY_HAS_PROFILER=${MEMORY_HAS_PROFILER_BUILD}
)

# --- Runtime library wiring ---
# PRIVATE, not part of MEMORY_DEPENDENCY_LIBS: none of CUDA/HIP runtime libs,
# TBB's tbbmalloc, NUMA, or mimalloc appear in Memory's public headers
# (CLAUDE.md: CPU allocation calls cpu::memory_allocator, a thin .cpp-only
# wrapper over mimalloc/TBB/platform malloc -- there is no public allocator
# interface exposing these types). They are also vendored/build-from-source
# targets with no installed find_package() identity of their own (mirrors
# Numa::numa/Tbb::tbbmalloc/ Mimalloc::mimalloc being local INTERFACE IMPORTED
# wrappers, not real packages). Linking them PUBLIC would record bare,
# unresolvable target names in MemoryTargets.cmake's INTERFACE_LINK_LIBRARIES --
# the installed Memory::Memory target would fail to load in a consumer's
# find_package(Memory) at all ("the target was not found"). Same reasoning as
# Logging's own PRIVATE treatment of fmt/loguru/glog/spdlog (CMakeLists.txt
# comment there). Keeping these PRIVATE means their object code is simply
# absorbed into libMemory, exactly like a consumer wants -- for a shared
# libMemory only. A static archive does not absorb PRIVATE dependencies: CMake
# exports them as $<LINK_ONLY:...>, so the local wrapper names below are linked
# through $<BUILD_INTERFACE:...> (never written to MemoryTargets.cmake) and
# MemoryConfig.cmake.in recreates them for static packages from the
# MEMORY_PACKAGE_* values captured here. CUDA::*/hip::* are real package targets
# and stay unwrapped; the config resolves them with
# find_dependency(CUDAToolkit/hip).
set(MEMORY_DEPENDENCY_LIBS_PRIVATE "")
set(MEMORY_PACKAGE_STATIC 0)
if(NOT BUILD_SHARED_LIBS)
  set(MEMORY_PACKAGE_STATIC 1)
endif()
set(MEMORY_PACKAGE_TBB 0)
set(MEMORY_PACKAGE_NUMA 0)
# mimalloc's own target name(s), re-found by the static package config.
set(MEMORY_PACKAGE_MIMALLOC "")
if(MEMORY_GPU_BACKEND STREQUAL "cuda" AND DEFINED PROJECT_CUDA_LIBRARIES)
  list(APPEND MEMORY_DEPENDENCY_LIBS_PRIVATE ${PROJECT_CUDA_LIBRARIES})
endif()
if(MEMORY_GPU_BACKEND STREQUAL "hip" AND DEFINED PROJECT_HIP_LIBRARIES)
  list(APPEND MEMORY_DEPENDENCY_LIBS_PRIVATE ${PROJECT_HIP_LIBRARIES})
endif()
if(MEMORY_ENABLE_TBB AND TARGET Tbb::tbbmalloc)
  list(APPEND MEMORY_DEPENDENCY_LIBS_PRIVATE
       "$<BUILD_INTERFACE:Tbb::tbbmalloc>"
  )
  set(MEMORY_PACKAGE_TBB 1)
endif()
if(MEMORY_ENABLE_NUMA AND TARGET Numa::numa)
  list(APPEND MEMORY_DEPENDENCY_LIBS_PRIVATE "$<BUILD_INTERFACE:Numa::numa>")
  set(MEMORY_PACKAGE_NUMA 1)
endif()
if(MEMORY_ENABLE_MIMALLOC AND TARGET Mimalloc::mimalloc)
  list(APPEND MEMORY_DEPENDENCY_LIBS_PRIVATE
       "$<BUILD_INTERFACE:Mimalloc::mimalloc>"
  )
  # Record the underlying mimalloc target for the static package config: the
  # vendored mimalloc-static (whose own install rules ship
  # lib/cmake/mimalloc-<ver> into this prefix), or the external
  # find_package(mimalloc) target that the third-party helper wrapped in an
  # INTERFACE IMPORTED Mimalloc::mimalloc.
  get_target_property(MEMORY_PACKAGE_MIMALLOC Mimalloc::mimalloc ALIASED_TARGET)
  if(NOT MEMORY_PACKAGE_MIMALLOC)
    get_target_property(
      MEMORY_PACKAGE_MIMALLOC Mimalloc::mimalloc INTERFACE_LINK_LIBRARIES
    )
  endif()
endif()

# --- Source discovery ---
# Public headers live under include/ (mirrors Logging's logging/ layout):
# consumers include bare filenames relative to that root, e.g. "allocator.h",
# "common/data_ptr.h", "gpu/caching_allocator.h", "helper/memory_allocator.h" —
# never "include/allocator.h". Implementation files live in src/ with the same
# folder structure.
set(_memory_include_root "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(_memory_src_root "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(memory_headers "")
set(memory_sources "")
set(CMAKE_CXX_STANDARD ${MEMORY_CXX_STANDARD})

file(GLOB_RECURSE memory_headers CONFIGURE_DEPENDS LIST_DIRECTORIES false
     "${_memory_include_root}/*.h" "${_memory_include_root}/*.hxx"
)
file(GLOB_RECURSE memory_sources CONFIGURE_DEPENDS LIST_DIRECTORIES false
     "${_memory_src_root}/*.cpp"
)

# Objective-C++ sources (Metal backend only) are globbed separately since they
# require OBJCXX language support, only enabled when MEMORY_GPU_BACKEND=metal
# (see below).
file(GLOB_RECURSE memory_objcxx_sources CONFIGURE_DEPENDS LIST_DIRECTORIES false
     "${_memory_src_root}/*.mm"
)

# Keep test sources out of the Memory library target.
list(FILTER memory_sources EXCLUDE REGEX ".*/Testing/.*")
list(FILTER memory_headers EXCLUDE REGEX ".*/Testing/.*")
list(FILTER memory_objcxx_sources EXCLUDE REGEX ".*/Testing/.*")

# GPU sources are only compiled when a GPU backend is active.
if(MEMORY_GPU_BACKEND STREQUAL "none")
  file(GLOB_RECURSE GPU_SOURCE_FILES CONFIGURE_DEPENDS
       "${_memory_src_root}/gpu/*.cpp"
  )
  file(GLOB_RECURSE GPU_HEADER_FILES CONFIGURE_DEPENDS
       "${_memory_include_root}/gpu/*.h" "${_memory_include_root}/gpu/*.hxx"
  )
  list(REMOVE_ITEM memory_headers ${GPU_HEADER_FILES})
  list(REMOVE_ITEM memory_sources ${GPU_SOURCE_FILES})
endif()

# .mm sources only compile (and only link Metal/Foundation) when the Metal
# backend is active; on every other backend they're excluded, matching the
# gpu/*.cpp none-backend exclusion above.
if(MEMORY_GPU_BACKEND STREQUAL "metal")
  list(APPEND memory_sources ${memory_objcxx_sources})
  set_source_files_properties(
    ${memory_objcxx_sources} PROPERTIES COMPILE_OPTIONS "-fobjc-arc"
  )
endif()

# --- Target definition ---
add_library(Memory ${memory_sources} ${memory_headers})

# When Profiler::Profiler is the IMPORTED target created by
# find_package(Profiler) (memory_setup_profiler()'s external path), CMake's
# default CMAKE_NO_SYSTEM_FROM_IMPORTED=OFF behavior auto-promotes its
# INTERFACE_INCLUDE_DIRECTORIES to -isystem for every consumer, including this
# target. Clang/GCC search -isystem strictly after every -I, regardless of
# command-line order, which defeats the per-source "pin Profiler's own include
# root ahead of Memory's" override just below (both entries end up marked
# -isystem and Memory's own -I.../include wins regardless). The bundled
# (add_subdirectory) Profiler target is not IMPORTED and isn't affected. Opt
# Memory out of the auto-promotion so the override below resolves the right
# "common/device.h" for either case.
if(MEMORY_ENABLE_PROFILER AND TARGET Profiler::Profiler)
  get_target_property(_profiler_is_imported Profiler::Profiler IMPORTED)
  if(_profiler_is_imported)
    set_target_properties(Memory PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)
  endif()
endif()

# Profiler and Memory both publish a "common/device.h" at their include root
# (unrelated types: profiler::device_enum vs memory::device_enum). Whichever
# root sits earlier on the -I list wins that quote-include for the *whole*
# translation unit, including nested includes reached through <profiler.h>.
# Memory's own root must stay first for Memory's own headers/tests, so the few
# TUs that pull in <profiler.h> directly (and therefore transitively hit
# Profiler's own "common/device.h") need Profiler's own include root pinned
# ahead of Memory's for just those files. Prepending Profiler's *full*
# INTERFACE_INCLUDE_DIRECTORIES (which also drags in Kineto's include/src dirs)
# is not safe here: Kineto ships its own "Logger.h", which — on a
# case-insensitive filesystem — shadows Logging's "logger.h" the same way once
# it outranks Logging's own include dir. Only Profiler's own repository include
# root is needed to resolve "common/device.h"; pull just that one directory
# instead of the whole transitive set.
#
# SOURCE_DIR doesn't identify that root when Profiler::Profiler is the IMPORTED
# target created by find_package(Profiler) (memory_setup_profiler()'s external
# path): CMake returns the *consuming* directory's source dir for an IMPORTED
# target's SOURCE_DIR, not Profiler's, so the EXISTS check below would silently
# miss and leave the shadowed TUs unpinned. Scan INTERFACE_INCLUDE_DIRECTORIES
# instead (stripping any $<BUILD_INTERFACE:...> wrapper) and pick whichever
# entry actually contains "common/device.h" — this resolves correctly for both
# the bundled target (several entries incl. Kineto/fmt) and the installed one (a
# single entry).
if(MEMORY_ENABLE_PROFILER AND TARGET Profiler::Profiler)
  get_target_property(
    _profiler_include_dirs Profiler::Profiler INTERFACE_INCLUDE_DIRECTORIES
  )
  set(_profiler_device_dir "")
  foreach(_profiler_inc_entry IN LISTS _profiler_include_dirs)
    string(REGEX REPLACE "^\\$<BUILD_INTERFACE:(.*)>$" "\\1" _profiler_inc_dir
                         "${_profiler_inc_entry}"
    )
    if(_profiler_inc_dir MATCHES "^\\$<")
      continue() # unresolved genex (e.g. $<INSTALL_INTERFACE:...>) at configure
                 # time — skip
    endif()
    if(EXISTS "${_profiler_inc_dir}/common/device.h")
      set(_profiler_device_dir "${_profiler_inc_dir}")
      break()
    endif()
  endforeach()
  if(_profiler_device_dir)
    set(_memory_profiler_shadowed_sources
        "${CMAKE_CURRENT_SOURCE_DIR}/src/helper/memory_allocator.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/helper/pinned_memory_allocator.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/profiler/profiled_cpu_memory_reporter.cpp"
    )
    set_source_files_properties(
      ${_memory_profiler_shadowed_sources} PROPERTIES INCLUDE_DIRECTORIES
                                                      "${_profiler_device_dir}"
    )
  endif()
endif()
target_compile_features(Memory PUBLIC cxx_std_${MEMORY_CXX_STANDARD})
if(MEMORY_ENABLE_COVERAGE)
  memory_configure_coverage(Memory)
endif()
memory_target_apply_cache(Memory MEMORY_ENABLE_CACHE MEMORY_CACHE_BACKEND)
memory_target_apply_lto(Memory MEMORY)
if(MEMORY_ENABLE_SANITIZER)
  memory_configure_sanitizer(Memory MEMORY)
endif()
memory_find_linker(${MEMORY_LINKER_CHOICE} Memory MEMORY_LTO_MODE)
memory_target_optional_icecc(Memory MEMORY_ENABLE_ICECC)
if(BUILD_SHARED_LIBS)
  target_compile_definitions(
    Memory PUBLIC MEMORY_SHARED_DEFINE PRIVATE MEMORY_BUILDING_DLL
  )
  if(COMMAND xsigma_set_target_output_directories)
    xsigma_set_target_output_directories(Memory)
  endif()
else()
  target_compile_definitions(Memory PUBLIC MEMORY_STATIC_DEFINE)
endif()

add_library(Memory::Memory ALIAS Memory)
source_group(
  TREE "${CMAKE_CURRENT_SOURCE_DIR}" FILES ${memory_sources} ${memory_headers}
)

set_target_properties(
  Memory PROPERTIES CXX_STANDARD ${MEMORY_CXX_STANDARD} CXX_STANDARD_REQUIRED ON
                    CXX_EXTENSIONS OFF
)
memory_apply_platform_compile_flags(Memory)

configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/Testing/MemoryTest.h.in"
  "${CMAKE_CURRENT_BINARY_DIR}/Testing/MemoryTest.h" @ONLY
)

# Include roots: include/ → "allocator.h", "common/data_ptr.h",
# "gpu/caching_allocator.h", "helper/memory_allocator.h", generated
# "common/memory_export.h". Memory's own include/ MUST come BEFORE Profiler's
# (both define device_enum/device_option).
target_include_directories(
  Memory
  PUBLIC $<BUILD_INTERFACE:${_memory_include_root}>
         $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
         $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Testing>
         $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/Testing>
         $<INSTALL_INTERFACE:include>
  PRIVATE ${_memory_include_root}
)
if(MEMORY_DEPENDENCY_INCLUDE_DIRS)
  target_include_directories(Memory PRIVATE ${MEMORY_DEPENDENCY_INCLUDE_DIRS})
endif()
if(MEMORY_ENABLE_CLANGTIDY)
  include("${MEMORY_SOURCE_DIR}/Cmake/clang_tidy.cmake")
  memory_target_clang_tidy(Memory ${MEMORY_ENABLE_FIX})
endif()
if(MEMORY_ENABLE_IWYU)
  include("${MEMORY_SOURCE_DIR}/Cmake/iwyu.cmake")
  memory_apply_iwyu(Memory)
endif()
if(MEMORY_DEPENDENCY_LIBS)
  target_link_libraries(Memory PUBLIC ${MEMORY_DEPENDENCY_LIBS})
endif()
if(MEMORY_DEPENDENCY_LIBS_PRIVATE)
  target_link_libraries(Memory PRIVATE ${MEMORY_DEPENDENCY_LIBS_PRIVATE})
endif()
if(MEMORY_DEPENDENCY_COMPILE_DEFINITIONS)
  target_compile_definitions(
    Memory PUBLIC ${MEMORY_DEPENDENCY_COMPILE_DEFINITIONS}
  )
endif()
if(WIN32 AND NOT MSVC)
  target_link_libraries(Memory PRIVATE -ldbghelp)
endif()
if(MEMORY_ENABLE_MIMALLOC AND TARGET Memory::mimalloc)
  add_dependencies(Memory Memory::mimalloc)
endif()

# --- Installation ---
install(
  TARGETS Memory
  EXPORT MemoryTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  INCLUDES
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(
  # Flat "include" destination, matching the $<INSTALL_INTERFACE:include> above
  # and the documented consumer contract (CLAUDE.md: bare filenames like
  # "allocator.h", "common/data_ptr.h" -- never "Memory/allocator.h"), and
  # mirroring Logging's own flat install(DIRECTORY ... DESTINATION
  # ${CMAKE_INSTALL_INCLUDEDIR}) convention. A nested "include/Memory"
  # destination here would silently break every installed consumer:
  # find_package(Memory) would still succeed, but #include "allocator.h" would
  # not resolve, because Memory::Memory's exported include dir is "include", not
  # "include/Memory".
  DIRECTORY "${_memory_include_root}/"
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  FILES_MATCHING
  PATTERN "*.h"
  PATTERN "experimental" EXCLUDE
)

# --- CMake Package Configuration Files ---
# Generates MemoryConfig.cmake / MemoryConfigVersion.cmake and installs the
# MemoryTargets.cmake export set so downstream projects can do
# find_package(Memory CONFIG REQUIRED) and link Memory::Memory.
include(CMakePackageConfigHelpers)

configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/Cmake/MemoryConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/MemoryConfig.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Memory
  PATH_VARS CMAKE_INSTALL_PREFIX
)

write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/MemoryConfigVersion.cmake"
  VERSION "${PROJECT_VERSION}" COMPATIBILITY SameMajorVersion
)

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/MemoryConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/MemoryConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Memory
)
if(MEMORY_PACKAGE_STATIC AND MEMORY_PACKAGE_NUMA)
  # The static package's config re-finds libnuma with the same finder.
  install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/Cmake/FindNuma.cmake"
          DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Memory
  )
endif()

install(
  EXPORT MemoryTargets
  NAMESPACE Memory::
  FILE MemoryTargets.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Memory
)

# --- Testing ---
if(MEMORY_ENABLE_TESTING)
  add_subdirectory(Testing/Cxx)
endif()
if(MEMORY_ENABLE_VALGRIND AND MEMORY_ENABLE_TESTING)
  memory_apply_valgrind_timeouts()
endif()
include("${MEMORY_SOURCE_DIR}/Cmake/summary.cmake")
memory_print_configuration_summary()
