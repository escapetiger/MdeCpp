// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: config/config.h
// Author: Yi Cai
// ============================================================================

#ifndef MDE_CONFIG_H_
#define MDE_CONFIG_H_

#ifdef MDE_CONFIG_FILE
#include MDE_CONFIG_FILE
#else
#include "config/_config.h"
#endif

namespace mde {

#if (defined(MDE_USE_CUDA) && defined(__CUDACC__))
#define MDE_HOST_DEVICE __host__ __device__
#else
#define MDE_HOST_DEVICE
#endif

#if defined MDE_USE_SINGLE && defined MDE_USE_DOUBLE
#error "DOUBLE and SINGLE precision cannot both be specified"
#endif

#ifdef MDE_USE_SINGLE
typedef float real_t;
#elif defined MDE_USE_DOUBLE
typedef double real_t;
#else
#error "Either DOUBLE or SINGLE precision must be specified"
#endif

MDE_HOST_DEVICE
constexpr real_t operator""_r(long double v) { return static_cast<real_t>(v); }

MDE_HOST_DEVICE
constexpr real_t operator""_r(unsigned long long v) {
  return static_cast<real_t>(v);
}

// MDE_DEPRECATED macro to mark obsolete functions and methods
// see https://stackoverflow.com/questions/295120/c-mark-as-deprecated
#if defined(__GNUC__) || defined(__clang__)
#define MDE_DEPRECATED __attribute__((deprecated))
#elif defined(_MDE_VER)
#define MDE_DEPRECATED __declspec(deprecated)
#else
#pragma message( \
    "WARNING: You need to implement MDE_DEPRECATED for this compiler")
#define MDE_DEPRECATED
#endif

// Windows specific options
#if defined(_WIN32) && !defined(_USE_MATH_DEFINES)
// Macro needed to get defines like M_PI from <cmath>. (Visual Studio C++ only?)
#define _USE_MATH_DEFINES
#endif

// Macro MDE_EXPORT: this macro is used when declaring exported global
// variables and static class variables in public header files, e.g.:
//    extern MDE_EXPORT Geometry Geometries;
//    static MDE_EXPORT Device device_singleton;
// In cases where a class contains multiple static variables, instead of marking
// all such variables with MDE_EXPORT, one can mark the class with MDE_EXPORT,
// e.g.:
//    class MDE_EXPORT MemoryManager ...
// Note: MDE's GitHub CI includes a shared MSVC build that will fail if a
// variable that needs MDE_EXPORT does not have it. However, builds with
// optional external libraries are not tested and may require separate checks to
// determine the necessity of MDE_EXPORT.
#if defined(_MDE_VER) && defined(MDE_SHARED_BUILD)
#ifdef mde_EXPORTS
#define MDE_EXPORT __declspec(dllexport)
#else
#define MDE_EXPORT __declspec(dllimport)
#endif
#else
#define MDE_EXPORT
#endif

#define MDE_STACK_ALLOCATION_LIMIT 131072  // 131072 == 128 KB

}  // namespace mde

#endif  // MDE_CONFIG_H_
