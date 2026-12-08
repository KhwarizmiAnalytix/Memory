# SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

# Compiler floors follow the selected C++ standard and are checked on every configure.
# Validate compiler minimums on every configure, including when feature checks are cached.
# The floor scales with the selected C++ standard: each later standard needs a strictly
# newer compiler to even recognize the -std=/-std:c++NN flag, let alone support the
# language — a compiler that only clears a lower-standard floor fails later with a raw
# "unrecognized command line option" instead of this clear FATAL_ERROR.
if(DEFINED MEMORY_CXX_STANDARD AND NOT MEMORY_CXX_STANDARD STREQUAL "")
  set(_memory_checks_min_standard "${MEMORY_CXX_STANDARD}")
elseif(DEFINED CMAKE_CXX_STANDARD AND NOT CMAKE_CXX_STANDARD STREQUAL "")
  set(_memory_checks_min_standard "${CMAKE_CXX_STANDARD}")
else()
  set(_memory_checks_min_standard 20)
endif()

if(_memory_checks_min_standard STREQUAL "23")
  # -std=c++23 (previously -std=c++2b).
  # https://gcc.gnu.org/gcc-11/changes.html
  set(_memory_checks_min_gcc 11.0)
  # https://releases.llvm.org/17.0.0/tools/clang/docs/ReleaseNotes.html
  set(_memory_checks_min_clang 17.0)
  # Apple has not published an explicit minimum for -std=c++23; best available estimate
  # — verify against CI before relying on it.
  set(_memory_checks_min_appleclang 15.0)
  # /std:c++23preview from VS 17.0 (19.30); stable /std:c++23 only in very recent toolsets.
  # https://learn.microsoft.com/en-us/cpp/build/reference/std-specify-language-standard-version
  set(_memory_checks_min_msvc 19.34)
else()
  # -std=c++20 (previously only -std=c++2a).
  # https://gcc.gnu.org/gcc-10/changes.html
  set(_memory_checks_min_gcc 10.0)
  # https://releases.llvm.org/11.0.0/tools/clang/docs/ReleaseNotes.html
  set(_memory_checks_min_clang 11.0)
  # Xcode 12 (AppleClang 12) still rejects -std=c++20 ("use c++2a"); Xcode 14
  # (AppleClang 14) accepts it — 13 is a conservative floor pending CI confirmation.
  set(_memory_checks_min_appleclang 13.0)
  # https://devblogs.microsoft.com/cppblog/msvc-cpp20-and-the-std-cpp20-switch/
  set(_memory_checks_min_msvc 19.29)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS
                                            _memory_checks_min_gcc
)
  message(
    FATAL_ERROR
      "GCC ${_memory_checks_min_gcc} or later is required for C++${_memory_checks_min_standard}. "
      "Found: ${CMAKE_CXX_COMPILER_VERSION}"
  )
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS
                                              _memory_checks_min_clang
)
  message(
    FATAL_ERROR
      "LLVM Clang ${_memory_checks_min_clang} or later is required for C++${_memory_checks_min_standard}. "
      "Found: ${CMAKE_CXX_COMPILER_VERSION}"
  )
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS
                                                   _memory_checks_min_appleclang
)
  message(
    FATAL_ERROR
      "Apple Clang ${_memory_checks_min_appleclang} or later is required for C++${_memory_checks_min_standard}. "
      "Found: ${CMAKE_CXX_COMPILER_VERSION}"
  )
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS
                                             _memory_checks_min_msvc
)
  message(
    FATAL_ERROR
      "MSVC ${_memory_checks_min_msvc} or later is required for C++${_memory_checks_min_standard}. "
      "Found: ${CMAKE_CXX_COMPILER_VERSION}"
  )
endif()

unset(_memory_checks_min_standard)
unset(_memory_checks_min_gcc)
unset(_memory_checks_min_clang)
unset(_memory_checks_min_appleclang)
unset(_memory_checks_min_msvc)

include_guard(DIRECTORY)
include(CheckIncludeFileCXX)
include(CheckCXXSourceCompiles)
find_package(Threads REQUIRED)
if(WIN32)
  check_include_file_cxx("windows.h" MEMORY_HAVE_WINDOWS_H)
  if(NOT MEMORY_HAVE_WINDOWS_H)
    message(FATAL_ERROR "Memory requires windows.h on Windows.")
  endif()
elseif(UNIX)
  check_include_file_cxx("unistd.h" MEMORY_HAVE_UNISTD_H)
  check_include_file_cxx("pthread.h" MEMORY_HAVE_PTHREAD_H)
  if(NOT MEMORY_HAVE_UNISTD_H OR NOT MEMORY_HAVE_PTHREAD_H)
    message(FATAL_ERROR "Memory requires unistd.h and pthread.h.")
  endif()
endif()
