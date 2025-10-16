// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: core/error.h
// Author: Yi Cai
// ============================================================================

#ifndef CORE_ERROR_H_
#define CORE_ERROR_H_

#include <iomanip>
#include <iostream>
#include <sstream>

#include "core/globals.h"

#ifdef MDE_USE_EXCEPTIONS
#include <stdexcept>
#include <string>
#endif

namespace mde {

/// Action to take when MDE encounters an error.
enum ErrorAction {
  kErrorAbort = 0,  ///< Abort execution using abort().
                    ///< The default error action when the build option
                    ///< MDE_USE_EXCEPTIONS = NO.
  kErrorThrow       ///< Throw an ErrorException.
                    ///< The default error action when the build option
                    ///< MDE_USE_EXCEPTIONS = YES.
};

/// Set the action MDE takes when an error is encountered.
void MdeSetErrorAction(ErrorAction action);

/// Get the action MDE takes when an error is encountered.
ErrorAction MdeGetErrorAction();

#ifdef MDE_USE_EXCEPTIONS
/** @brief Exception class thrown when MDE encounters an error and the current
    ErrorAction is set to MDE_ERROR_THROW. */
class ErrorException : public std::exception {
 private:
  std::string msg;

 public:
  explicit ErrorException(const std::string& in_msg) : msg(in_msg) {}
  virtual ~ErrorException() throw() {}
  virtual const char* what() const throw();
};
#endif

/// Function called when an error is encountered.
/// Used by the macros MDE_ABORT, MDE_ASSERT, MDE_VERIFY.
void MdeError(const char* msg = NULL);

/// Function called by the macro MDE_WARNING.
void MdeWarning(const char* msg = NULL);

}  // namespace mde

#ifndef _MDE_FUNC_NAME
#ifndef _MDE_VER
// This is nice because it shows the class and method name
#define _MDE_FUNC_NAME __PRETTY_FUNCTION__
// This one is C99 standard.
// #define _MDE_FUNC_NAME __func__
#else
// for Visual Studio C++
#define _MDE_FUNC_NAME __FUNCSIG__
#endif
#endif

#define MDE_LOCATION                                                         \
  "\n ... in function: " << _MDE_FUNC_NAME << "\n ... in file: " << __FILE__ \
                         << ':' << __LINE__ << '\n'

// Common error message and abort macro
#define _MDE_MESSAGE(msg, fn)                                  \
  {                                                            \
    std::ostringstream msg_stream;                             \
    msg_stream << std::setprecision(16);                       \
    msg_stream << std::setiosflags(std::ios_base::scientific); \
    msg_stream << msg << MDE_LOCATION;                         \
    mde::fn(msg_stream.str().c_str());                         \
  }

// Outputs lots of useful information and aborts.
// For all of these functions, "msg" is pushed to an ostream, so you can
// write useful (if complicated) error messages instead of writing
// out to the screen first, then calling abort.  For example:
// MDE_ABORT( "Unknown geometry type: " << type );
#define MDE_ABORT(msg) _MDE_MESSAGE("MDE abort: " << msg, MdeError)

// Does a check, and then outputs lots of useful information if the test fails
#define MDE_VERIFY(x, msg)                                             \
  if (!(x)) {                                                          \
    _MDE_MESSAGE(                                                      \
        "Verification failed: (" << (x) << ") is false\n --> " << msg, \
        MdeError);                                                     \
  }

// Use this if the only place your variable is used is in ASSERTs
// For example, this code snippet:
//   int info = remove(file);
//   MDE_CONTRACT_VAR(info);
//   MDE_ASSERT( info != 0, "Fail to remove file " << file );
#define MDE_CONTRACT_VAR(x) \
  if (false && (&x) + 1) {  \
  }

// Now set up some optional error, but only if the right flags are on
#ifdef MDE_DEBUG
#define MDE_ASSERT(x, msg)                                                   \
  if (!(x)) {                                                                \
    _MDE_MESSAGE("Assertion failed: (" << (x) << ") is false\n --> " << msg, \
                 MdeError);                                                  \
  }
#else
#define MDE_ASSERT(x, msg)
#endif

// Generate a warning message - always generated, regardless of MDE_DEBUG.
#define MDE_WARNING(msg) _MDE_MESSAGE("MDE Warning: " << msg, MdeWarning)

// Abort inside a device kernel
#if defined(__CUDA_ARCH__)
#define MDE_ABORT_KERNEL(...) \
  {                           \
    printf(__VA_ARGS__);      \
    asm("trap;");             \
  }
#else
#define MDE_ABORT_KERNEL(...) \
  {                           \
    printf(__VA_ARGS__);      \
    MDE_ABORT("");            \
  }
#endif

// Verify inside a device kernel
#define MDE_VERIFY_KERNEL(x, ...) \
  if (!(x)) {                     \
    MDE_ABORT_KERNEL(__VA_ARGS__) \
  }

// Assert inside a device kernel
#ifdef MDE_DEBUG
#define MDE_ASSERT_KERNEL(x, ...) \
  if (!(x)) {                     \
    MDE_ABORT_KERNEL(__VA_ARGS__) \
  }
#else
#define MDE_ASSERT_KERNEL(x, ...)
#endif

// Static asserts
#if (__cplusplus >= 201103L)
#define MDE_STATIC_ASSERT(x, msg) static_assert((x), msg);
#else
#define MDE_STATIC_ASSERT(x, msg)
#endif

// Check x >= xmin
#define MDE_STATIC_ASSERT_LOWER_BOUND(x, xmin) \
  MDE_STATIC_ASSERT((x >= xmin), #x " >= " #xmin " not satisfied")

// Check x > xmin
#define MDE_STATIC_ASSERT_STRICT_LOWER_BOUND(x, xmin) \
  MDE_STATIC_ASSERT((x > xmin), #x " > " #xmin " not satisfied")

// Check x <= xmax
#define MDE_STATIC_ASSERT_UPPER_BOUND(x, xmax) \
  MDE_STATIC_ASSERT((x <= xmax), #x " <= " #xmax " not satisfied")

// Check x < xmax
#define MDE_STATIC_ASSERT_STRICT_UPPER_BOUND(x, xmax) \
  MDE_STATIC_ASSERT((x < xmax), #x " < " #xmax " not satisfied")

// Check xmin <= x < xmax
#define MDE_STATIC_ASSERT_BOUND(x, xmin, xmax) \
  MDE_STATIC_ASSERT((x < xmax) && (x >= xmin), \
                    #xmin " <= " #x " < " #xmax " not satisfied")

// Check (x == a) or (x == b)
#define MDE_STATIC_ASSERT_BINARY_SWITCH(x, a, b) \
  MDE_STATIC_ASSERT((x == a) || (x == b), #x " must be " #a " or " #b);

#define MDE_STATIC_ASSERT_TRIVIAL_TYPE(T) \
  MDE_STATIC_ASSERT(std::is_trivial<T>::value, #T " is not a trivial type");

#endif  // CORE_ERROR_H_
