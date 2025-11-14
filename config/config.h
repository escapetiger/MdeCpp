// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: config/config.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_CONFIG_H_
#define MDECPP_CONFIG_H_

#ifdef MDECPP_CONFIG_FILE
#include MDECPP_CONFIG_FILE
#else
#include "config/_config.h"
#endif

namespace mdecpp {

#if (defined(MDECPP_USE_CUDA) && defined(__CUDACC__))
#define MDECPP_HOST_DEVICE __host__ __device__
#else
#define MDECPP_HOST_DEVICE
#endif

#if defined MDECPP_USE_SINGLE && defined MDECPP_USE_DOUBLE
#error "DOUBLE and SINGLE precision cannot both be specified"
#endif

// Type alias for real number type
#ifdef MDECPP_USE_SINGLE
using real_t = float;
#elif defined MDECPP_USE_DOUBLE
using real_t = double;
#else
#error "Either DOUBLE or SINGLE precision must be specified"
#endif

// User-defined literals for real_t
MDECPP_HOST_DEVICE
constexpr real_t operator""_r(long double v) { return static_cast<real_t>(v); }

MDECPP_HOST_DEVICE
constexpr real_t operator""_r(unsigned long long v) {
  return static_cast<real_t>(v);
}

// MDECPP_DEPRECATED macro to mark obsolete functions and methods
// see https://stackoverflow.com/questions/295120/c-mark-as-deprecated
#if defined(__GNUC__) || defined(__clang__)
#define MDECPP_DEPRECATED __attribute__((deprecated))
#elif defined(_MDECPP_VER)
#define MDECPP_DEPRECATED __declspec(deprecated)
#else
#pragma message( \
    "WARNING: You need to implement MDECPP_DEPRECATED for this compiler")
#define MDECPP_DEPRECATED
#endif

// Windows specific options
#if defined(_WIN32) && !defined(_USE_MATH_DEFINES)
// Macro needed to get defines like M_PI from <cmath>. (Visual Studio C++ only?)
#define _USE_MATH_DEFINES
#endif

// Macro MDECPP_EXPORT: this macro is used when declaring exported global
// variables and static class variables in public header files, e.g.:
//    extern MDECPP_EXPORT Geometry Geometries;
//    static MDECPP_EXPORT Device device_singleton;
// In cases where a class contains multiple static variables, instead of marking
// all such variables with MDECPP_EXPORT, one can mark the class with
// MDECPP_EXPORT, e.g.:
//    class MDECPP_EXPORT MemoryManager ...
// Note: MDECPP's GitHub CI includes a shared MSVC build that will fail if a
// variable that needs MDECPP_EXPORT does not have it. However, builds with
// optional external libraries are not tested and may require separate checks to
// determine the necessity of MDECPP_EXPORT.
#if defined(_MDECPP_VER) && defined(MDECPP_SHARED_BUILD)
#ifdef mdecpp_EXPORTS
#define MDECPP_EXPORT __declspec(dllexport)
#else
#define MDECPP_EXPORT __declspec(dllimport)
#endif
#else
#define MDECPP_EXPORT
#endif

#define MDECPP_STACK_ALLOCATION_LIMIT 131072  // 131072 == 128 KB

}  // namespace mdecpp

#endif  // MDECPP_CONFIG_H_
