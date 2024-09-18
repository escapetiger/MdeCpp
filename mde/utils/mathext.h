/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-07-20 21:58:30
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-07-20 23:03:46
 */

#ifndef MDE_UTILS_MATHEXT_H_
#define MDE_UTILS_MATHEXT_H_

#include <cassert>
#include <cmath>
#include <concepts>  // NOLINT [build/include_order]
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "./meta.h"

namespace mde {

/** Fuzzy check: x == 0. */
template <internal::scalar _T>
constexpr bool FuzzyZero(_T x, _T tol = std::numeric_limits<_T>::epsilon()) {
  return (std::abs(x) < tol);
}

/** Fuzzy check: a == b. */
template <internal::scalar _T>
constexpr bool FuzzyEQ(_T a, _T b,
                       _T tol = std::numeric_limits<_T>::epsilon()) {
  return (std::abs(a - b) < tol);
}

/** Fuzzy check: a <= b. */
template <internal::scalar _T>
constexpr bool FuzzyLE(_T a, _T b,
                       _T tol = std::numeric_limits<_T>::epsilon()) {
  return (a <= b - tol);
}

/** Fuzzy check: a >= b. */
template <internal::scalar _T>
constexpr bool FuzzyGE(_T a, _T b,
                       _T tol = std::numeric_limits<_T>::epsilon()) {
  return (a >= b + tol);
}

/** Fuzzy check: a < b. */
template <internal::scalar _T>
constexpr bool FuzzyLT(_T a, _T b,
                       _T tol = std::numeric_limits<_T>::epsilon()) {
  return (a < b - tol);
}

/** Fuzzy check: a > b. */
template <internal::scalar _T>
constexpr bool FuzzyGT(_T a, _T b,
                       _T tol = std::numeric_limits<_T>::epsilon()) {
  return (a > b + tol);
}

/** Real check: a == b. */
template <internal::scalar _T> constexpr bool RealEQ(const _T &a, const _T &b) {
  return (a == b);
}

/** Real check: a != b. */
template <internal::scalar _T> constexpr bool RealNE(const _T &a, const _T &b) {
  return (a != b);
}

/** Real check: a <= b. */
template <internal::scalar _T> constexpr bool RealLE(const _T &a, const _T &b) {
  return (a <= b);
}

/** Real check: a >= b. */
template <internal::scalar _T> constexpr bool RealGE(const _T &a, const _T &b) {
  return (a >= b);
}

/** Real check: a < b. */
template <internal::scalar _T> constexpr bool RealLT(const _T &a, const _T &b) {
  return (a < b);
}

/** Real check: a > b. */
template <internal::scalar _T> constexpr bool RealGT(const _T &a, const _T &b) {
  return (a > b);
}

/** Calculate a^2. */
template <internal::scalar _T> constexpr _T Square(const _T a) {
  return (a * a);
}

/** Calculate max(a,b). */
template <internal::scalar _T> constexpr _T Max(_T a, _T b) {
  return ((a < b) ? (b) : (a));
}

/** Calculate min(a,b). */
template <internal::scalar _T> constexpr _T Min(_T a, _T b) {
  return ((a < b) ? (a) : (b));
}

/** Calculate sign(a,b). */
template <internal::scalar _T> constexpr _T Sign(_T a, _T b) {
  return (b >= 0 ? (a >= 0 ? a : -a) : (a >= 0 ? -a : a));
}

/** Compute pow(base, exp). */
template <internal::scalar _T> _T Pow(_T base, _T exp) {
  return std::pow(base, exp);
}

/** Fast algorithm to compute exponential for integer-type varible. */
template <std::integral _T> _T Pow(_T base, _T exp) {
  if (exp < 0) {
    throw std::runtime_error("exponential power must be positive");
  }

  _T result = 1;
  for (;;) {
    if (exp & 1) result *= base;
    exp >>= 1;
    if (!exp) break;
    base *= base;
  }
  return result;
}

/** Calculate sqrt(x) by Newton-Raphson algorithm. */
template <internal::scalar _T>
constexpr _T SqrtNewtonRaphson(_T x, _T curr, _T prev) {
  return (curr == prev) ? curr
                        : SqrtNewtonRaphson(x, 0.5 * (curr + x / curr), curr);
}

/** Calculate sqrt(x), constexpr version. */
template <std::floating_point _T> constexpr _T Sqrt(_T x) {
  return (x >= 0 && x < std::numeric_limits<_T>::infinity())
             ? SqrtNewtonRaphson<_T>(x, x, 0)
             : std::numeric_limits<_T>::signaling_NaN();
}

/** Calculate n!.*/
template <internal::scalar _T> _T Factorial(const _T n) {
  if (n == 0) {
    return static_cast<_T>(1);
  } else {
    return (n * Factorial(n - static_cast<_T>(1)));
  }
}

/** Calculate accumulate product. */
template <internal::scalar _T> _T AccumulateProduct(const int n, const _T *v) {
  _T y = static_cast<_T>(1);
  for (int i = 0; i < n; i++) {
    y *= v[i];
  }
  return y;
}

/** Calculate accumulate summation. */
template <internal::scalar _T> _T AccumulateSum(const int n, const _T *v) {
  _T y = static_cast<_T>(0);
  for (int i = 0; i < n; i++) {
    y += v[i];
  }
  return y;
}

/** Calculate binomial number C_n^r. */
template <internal::scalar _T> _T Binomial(_T n, _T r) {
  _T res = 1;
  if (r > n - r) r = n - r;

  for (int i = 0; static_cast<_T>(i) < r; i++) {
    res *= static_cast<_T>(n - i);
    res /= static_cast<_T>(i + 1);
  }
  return res;
}

/** General swap function. */
template <internal::scalar _T> void Swap(_T &a, _T &b) {
  _T dum = a;
  a = b;
  b = dum;
}

// specializations
constexpr float Max(const double a, const float b) {
  return b > a ? (b) : static_cast<float>(a);
}

constexpr float Max(const float a, const double b) {
  return b > a ? static_cast<float>(b) : (a);
}

constexpr float Min(const double a, const float b) {
  return b < a ? (b) : static_cast<float>(a);
}

constexpr float Min(const float a, const double b) {
  return b < a ? static_cast<float>(b) : (a);
}

constexpr float Sign(const float a, const double b) {
  return b >= 0 ? (a >= 0 ? a : -a) : (a >= 0 ? -a : a);
}

constexpr float Sign(const double a, const float b) {
  return static_cast<float>(b >= 0 ? (a >= 0 ? a : -a) : (a >= 0 ? -a : a));
}

}  // namespace mde

#endif  // MDE_UTILS_MATHEXT_H_
