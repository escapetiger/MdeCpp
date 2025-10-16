// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: core/globals.h
// Author: Yi Cai
// ============================================================================

#ifndef CORE_GLOBALS_H_
#define CORE_GLOBALS_H_

#include <iomanip>
#include <iostream>
#include <string>

#include "../config/config.h"

namespace mde {

/// Global output stream, a simple extension of std::ostream.
/// This class adds the ability to enable and disable the stream.
class OutStream : public std::ostream {
 public:
  /// Construct an OutStream from the given stream @a out, by using its
  /// `rdbuf()`.
  explicit OutStream(std::ostream &os) : std::ostream(NULL) { SetStream(os); }

  /// Replace the `rdbuf()` and `tie()` of the OutStream with that of out,
  /// enabling output.
  void SetStream(std::ostream &os) {
    rdbuf(rdbuf_ = os.rdbuf());
    tie(tie_ = os.tie());
  }

  /// Enable output.
  void Enable();

  /// Disable output.
  void Disable();

  /// Check if output is enabled.
  bool IsEnabled() const { return (rdbuf() != NULL); }

 private:
  /// Pointer that stores the associated streambuf when output is disabled.
  std::streambuf *rdbuf_;

  /// Pointer that stores the tied ostream when output is disabled.
  std::ostream *tie_;
};

/// Global output stream used by the library for standard output. Initially it
/// uses the same std::streambuf as std::cout, however that can be changed.
extern MDE_EXPORT OutStream mout;

/// Global stream used by the library for standard error output. Initially it
/// uses the same std::streambuf as std::cerr, however that can be changed.
extern MDE_EXPORT OutStream merr;

/// Print flags for formatting output.
template <typename T>
struct PrintFlag {
  static constexpr int kWidth = -1;
  static constexpr int kPrecision = -1;
  static constexpr int kLimit = 8;
};

/// Struct specializations for int type.
template <>
struct PrintFlag<int> {
  static constexpr int kWidth = 8;
  static constexpr int kPrecision = -1;
  static constexpr int kLimit = 8;
};

template <>
struct PrintFlag<float> {
  static constexpr int kWidth = 12;
  static constexpr int kPrecision = 4;
  static constexpr int kLimit = 8;
};

template <>
struct PrintFlag<double> {
  static constexpr int kWidth = 16;
  static constexpr int kPrecision = 8;
  static constexpr int kLimit = 8;
};

/// Pretty printing for an object.
template <typename T, bool Aligned = false>
void MdePrint(std::ostream &os, const T &x) {
  if (PrintFlag<T>::kPrecision >= 0) {
    os << std::fixed << std::setprecision(PrintFlag<T>::kPrecision);
  }
  if constexpr (Aligned) {
    os << std::right;
    if (PrintFlag<T>::kWidth > 0) {
      os << std::setw(PrintFlag<T>::kWidth);
    }
  }
  os << x;
}

/// Make file name with specified format.
std::string MdeMakeFilename(const std::string &prefix, const int myid,
                            const std::string suffix, const int width);

/// Make directory if not exists.
int MdeMkdir(const char *dir);

/// Remove directory recursively.
int MdeRmdir(const char *dir);

/// Wrapper for std::getenv.
///
/// Directly calling getenv causes a warning with MSVC.
/// Use this wrapper to suppress the warning.
const char *GetEnv(const char *name);

}  // namespace mde

#endif  // CORE_GLOBALS_H_
