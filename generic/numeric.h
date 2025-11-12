// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/numeric.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_NUMERIC_H_
#define MDECPP_NUMERIC_H_

/// @file numeric.h
/// @brief Numeric utilities and mathematical functions
///
/// This module provides:
/// - Basic arithmetic operations (Add, Subtract, Multiply, Divide)
/// - Numeric limits and constants (Epsilon, Infinity, NaN)
/// - Fuzzy floating-point comparisons for numerical stability
/// - Mathematical functions (Sqrt, Pow, Factorial, Binomial)
/// - Comparison operators (Max, Min, Sign)
/// - Mixed-precision arithmetic support
///
/// @par Example - Fuzzy comparisons:
/// @code
/// double a = 0.1 + 0.2;
/// double b = 0.3;
/// bool equal = mde::FuzzyEQ(a, b);  // true (handles rounding errors)
/// bool realEqual = (a == b);          // false (exact comparison)
/// @endcode
///
/// @par Example - Constexpr sqrt:
/// @code
/// constexpr double x = mde::Sqrt(2.0);  // Compile-time sqrt
/// @endcode
///
/// @par Example - Combinatorics:
/// @code
/// int fact = mde::Factorial(5);     // 120
/// int comb = mde::Binomial(5, 2);   // 10 (5 choose 2)
/// @endcode

#include <cassert>
#include <cmath>
#include <limits>
#include "generic/error.h"
#include "generic/casts.h"

namespace mdecpp {

/// @brief Numeric limits and special values
///
/// @tparam T Numeric type
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
struct Limit {
  static constexpr T kEpsilon =
      std::numeric_limits<T>::epsilon();  ///< Machine epsilon
  static constexpr T kInfinity =
      std::numeric_limits<T>::infinity();  ///< Positive infinity
  static constexpr T kNaN =
      std::numeric_limits<T>::signaling_NaN();  ///< Not-a-Number
};

/// @brief Fuzzy check: x ≈ 0
/// @param x Value to check
/// @param tol Tolerance (default: machine epsilon)
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr bool FuzzyZero(T x, T tol = Limit<T>::kEpsilon) {
  return (std::abs(x) < tol);
}

/// @brief Fuzzy check: a ≈ b
/// @param a First value
/// @param b Second value
/// @param tol Tolerance (default: machine epsilon)
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr bool FuzzyEQ(T a, T b, T tol = Limit<T>::kEpsilon) {
  return (std::abs(a - b) < tol);
}

/// @brief Fuzzy check: a <= b - tol
/// @param a First value
/// @param b Second value
/// @param tol Tolerance (default: machine epsilon)
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr bool FuzzyLE(T a, T b, T tol = Limit<T>::kEpsilon) {
  return (a <= b - tol);
}

/// @brief Fuzzy check: a >= b + tol
/// @param a First value
/// @param b Second value
/// @param tol Tolerance (default: machine epsilon)
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr bool FuzzyGE(T a, T b, T tol = Limit<T>::kEpsilon) {
  return (a >= b + tol);
}

/// @brief Fuzzy check: a < b - tol
/// @param a First value
/// @param b Second value
/// @param tol Tolerance (default: machine epsilon)
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr bool FuzzyLT(T a, T b, T tol = Limit<T>::kEpsilon) {
  return (a < b - tol);
}

/// @brief Fuzzy check: a > b + tol
/// @param a First value
/// @param b Second value
/// @param tol Tolerance (default: machine epsilon)
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr bool FuzzyGT(T a, T b, T tol = Limit<T>::kEpsilon) {
  return (a > b + tol);
}

/// @brief Exact check: a == b.
/// @param a First value
/// @param b Second value
/// @return True if a equals b exactly
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr bool ExactEQ(const T& a, const T& b) {
  return (a == b);
}

/// @brief Exact check: a != b.
/// @param a First value
/// @param b Second value
/// @return True if a does not equal b exactly
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr bool ExactNE(const T& a, const T& b) {
  return (a != b);
}

/// @brief Exact check: a <= b.
/// @param a First value
/// @param b Second value
/// @return True if a is less than or equal to b exactly
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr bool ExactLE(const T& a, const T& b) {
  return (a <= b);
}

/// @brief Exact check: a >= b.
/// @param a First value
/// @param b Second value
/// @return True if a is greater than or equal to b exactly
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr bool ExactGE(const T& a, const T& b) {
  return (a >= b);
}

/// @brief Exact check: a < b.
/// @param a First value
/// @param b Second value
/// @return True if a is less than b exactly
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr bool ExactLT(const T& a, const T& b) {
  return (a < b);
}

/// @brief Exact check: a > b.
/// @param a First value
/// @param b Second value
/// @return True if a is greater than b exactly
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr bool ExactGT(const T& a, const T& b) {
  return (a > b);
}

/// @brief Calculate a^2.
/// @param a Value to square
/// @return Square of a
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr T Square(const T a) {
  return (a * a);
}

/// @brief Calculate max(a,b).
/// @param a First value
/// @param b Second value
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr T Max(T a, T b) {
  return ((a < b) ? (b) : (a));
}

/// @brief Calculate min(a,b).
/// @param a First value
/// @param b Second value
/// @return Minimum of a and b
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr T Min(T a, T b) {
  return ((a < b) ? (a) : (b));
}

/// @brief Calculate sign(a,b).
/// @param a Value whose magnitude is used
/// @param b Value whose sign is used
/// @return Value with magnitude of a and sign of b
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr T Sign(T a, T b) {
  return (b >= 0 ? (a >= 0 ? a : -a) : (a >= 0 ? -a : a));
}

/// @brief Calculate sqrt(x) by Newton-Raphson algorithm.
/// @param a Value to compute sqrt
/// @param curr Current approximation
/// @param prev Previous approximation
/// @return Refined approximation of sqrt(a)
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr T SqrtNewtonRaphson(T a, T curr, T prev) {
  return (curr == prev) ? curr
                        : SqrtNewtonRaphson(a, 0.5 * (curr + a / curr), curr);
}

/// @brief Calculate sqrt(x), constexpr version.
/// @param x Value to compute sqrt
/// @return Square root of x, or NaN if x < 0
/// @note Uses Newton-Raphson iteration for compile-time evaluation
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
constexpr T Sqrt(T x) {
  return (x >= 0 && x < Limit<T>::kInfinity) ? SqrtNewtonRaphson<T>(x, x, 0)
                                             : Limit<T>::kNaN;
}

/// @brief Compute pow(base, exp).
/// @param base Base value
/// @param exp Exponent value
/// @return base raised to the power of exp
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
T Pow(T base, T exp) {
  return std::pow(base, exp);
}

/// @brief Power for integer-type varible.
/// @param base Base value
/// @param exp Exponent value (non-negative integer)
/// @return base raised to the power of exp
template <>
int Pow<int>(int base, int exp);

/// @brief Calculate n!
/// @param n Non-negative integer
/// @return Factorial of n
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
T Factorial(const T n) {
  if (n == 0) {
    return static_cast<T>(1);
  } else {
    return (n * Factorial(n - static_cast<T>(1)));
  }
}

/// @brief Calculate binomial number C_n^r.
/// @param n Non-negative integer
/// @param r Non-negative integer
/// @return Binomial coefficient C_n^r
/// @note C_n^r = n! / (r! * (n - r)!)
template <typename T,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<T>>>
T Binomial(T n, T r) {
  T res = 1;
  if (r > n - r) r = n - r;

  for (int i = 0; static_cast<T>(i) < r; ++i) {
    res *= static_cast<T>(n - i);
    res /= static_cast<T>(i + 1);
  }
  return res;
}

}  // namespace mdecpp

#endif  // MDECPP_NUMERIC_H_
