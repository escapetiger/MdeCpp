// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/globals.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_GLOBALS_H_
#define MDECPP_GLOBALS_H_

/// @file globals.h
/// @brief Global I/O streams and pretty printing utilities
///
/// This module provides:
/// - Global output streams (mout, merr) with enable/disable capability
/// - Pretty printing with customizable formatting
/// - Type-specific print flags for width, precision, and alignment
///
/// @par Example - Using global streams:
/// @code
/// mdecpp::mout << "Standard output\n";
/// mdecpp::merr << "Error output\n";
/// mdecpp::mout.Disable();  // Silence output
/// mdecpp::mout << "This won't appear";
/// mdecpp::mout.Enable();   // Re-enable output
/// @endcode
///
/// @par Example - Pretty printing:
/// @code
/// double x = 3.14159;
/// mdecpp::PPrint<double, true>(std::cout, x);  // Aligned, formatted output
/// @endcode

#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <cstddef>
#include "../config/config.h"

namespace mdecpp {

/// @brief Global output stream with enable/disable capability
///
/// OutStream extends std::ostream to allow runtime control of output.
/// This is useful for suppressing diagnostic messages or redirecting output.
class OutStream : public std::ostream {
 public:
  /// Construct an OutStream from the given stream @a out, by using its
  /// `rdbuf()`.
  explicit OutStream(std::ostream& os) : std::ostream(NULL) { SetStream(os); }

  /// Replace the `rdbuf()` and `tie()` of the OutStream with that of out,
  /// enabling output.
  void SetStream(std::ostream& os) {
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
  std::streambuf* rdbuf_;

  /// Pointer that stores the tied ostream when output is disabled.
  std::ostream* tie_;
};

/// Global output stream used by the library for standard output. Initially it
/// uses the same std::streambuf as std::cout, however that can be changed.
extern OutStream mout;

/// Global stream used by the library for standard error output. Initially it
/// uses the same std::streambuf as std::cerr, however that can be changed.
extern OutStream merr;

/// @brief Format flags for pretty printing
///
/// PrintFlag defines formatting parameters for different types:
/// - kWidth: Field width for alignment (< 0 means no width)
/// - kPrecision: Decimal precision (< 0 means default)
/// - kLimit: Maximum number of elements to print for containers
///
/// @tparam T Type to be formatted
template <typename T>
struct PrintFlag {
  static constexpr int kWidth = -1;      ///< No fixed width
  static constexpr int kPrecision = -1;  ///< Default precision
  static constexpr int kLimit = 8;       ///< Print limit for containers
};

/// @brief Format flags for int type
template <>
struct PrintFlag<int> {
  static constexpr int kWidth = 8;       ///< 8-character width
  static constexpr int kPrecision = -1;  ///< No decimal precision
  static constexpr int kLimit = 8;       ///< Print up to 8 elements
};

/// @brief Format flags for float type
template <>
struct PrintFlag<float> {
  static constexpr int kWidth = 12;     ///< 12-character width
  static constexpr int kPrecision = 4;  ///< 4 decimal places
  static constexpr int kLimit = 8;      ///< Print up to 8 elements
};

/// @brief Format flags for double type
template <>
struct PrintFlag<double> {
  static constexpr int kWidth = 16;     ///< 16-character width
  static constexpr int kPrecision = 8;  ///< 8 decimal places
  static constexpr int kLimit = 8;      ///< Print up to 8 elements
};

/// @brief Pretty print a value with optional formatting
///
/// Prints a value using type-specific formatting from PrintFlag.
/// When Aligned is true, applies width and alignment.
///
/// @tparam T Value type
/// @tparam Aligned Whether to apply alignment (default: false)
/// @param os Output stream
/// @param x Value to print
///
/// @par Example - Basic printing:
/// @code
/// mdecpp::PPrint(std::cout, 3.14159);  // Uses default double precision
/// @endcode
///
/// @par Example - Aligned printing:
/// @code
/// mdecpp::PPrint<double, true>(std::cout, 3.14);  // Right-aligned in 16-char
/// field
/// @endcode
template <typename T, bool Aligned = false>
void PPrint(std::ostream& os, const T& x) {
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

// ============================================================================
// Type traits and utilities
// ============================================================================

namespace details {
// Build an integer_sequence<int, I, I, ..., I> (length N)
template <int I, class Seq>
struct RepeatIntImpl;

template <int I, std::size_t... Is>
struct RepeatIntImpl<I, std::index_sequence<Is...>> {
  // (void)Is silences "unused" and expands N times; each element is I
  using Type = std::integer_sequence<int, (static_cast<void>(Is), I)...>;
};
}  // namespace details

/// @brief Generate an integer_sequence with repeated values
/// @tparam I Value to repeat
/// @tparam N Number of repetitions
template <int I, std::size_t N>
using RepeatInt =
    typename details::RepeatIntImpl<I, std::make_index_sequence<N>>::Type;

/// @brief Sentinel value for dynamic extent
inline constexpr int kDynamicExtent = -1;

/// @brief Repeat kDynamic N times
/// @tparam N Number of repetitions
template <std::size_t N>
using DynamicExtents = RepeatInt<kDynamicExtent, N>;

}  // namespace mdecpp

#endif  // MDECPP_GLOBALS_H_
