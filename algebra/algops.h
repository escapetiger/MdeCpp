// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: algebra/ops.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_ALGOPS_H_
#define MDECPP_ALGOPS_H_

/// @file algops.h
/// @brief Element-wise mathematical operations for MArray
///
/// This module provides element-wise mathematical operations on MArray objects:
/// - Layer 1: Unary operators (operator-)
/// - Layer 2: Binary arithmetic operators (+, -, *, /)
/// - Layer 3: Comparison operators (==, !=)
/// - Layer 4: Unary mathematical functions (Abs, Sqrt, Exp, Log, Sin, Cos,
/// etc.)
/// - Layer 5: Binary operations (Max, Min, Pow)
/// - Layer 6: Reduction operations (Sum, Mean, Norm, Dot)
///
/// All operations support efficient in-place computation via output parameters
/// and heterogeneous computing (CPU/GPU execution).
///
/// @par Design Principles:
/// - Eager evaluation by default (predictable, debuggable)
/// - Consistent API: in-place void Function(in, out) + functional Tensor
/// Function(in)
/// - Binary operators leverage compound assignment (operator+= from MArray)
/// - Generic template parameters work with arbitrary MArray types
///
/// @par Usage Examples:
/// @code
/// using namespace mdecpp;
///
/// // Arithmetic operators (uses MArray's operator+=, etc.)
/// VectorXd a(100), b(100);
/// a = 1.0; b = 2.0;
/// VectorXd c = a + b;       // Element-wise addition
/// c = a * 2.0;              // Scalar multiplication
///
/// // Unary mathematical functions (in-place style)
/// VectorXd x(100), y(100);
/// x = 2.0;
/// Sqrt(x, y);               // y = sqrt(x), no allocation
///
/// // Functional style (allocates result)
/// VectorXd z = Exp(x);      // z = exp(x)
///
/// // Binary operations
/// VectorXd d(100), e(100), f(100);
/// d = 1.0; e = 2.0;
/// Max(d, e, f);             // f = max(d, e), element-wise
///
/// // Reduction operations
/// double sum = Sum(x);
/// double mean = Mean(x);
/// double l2 = Norm(x, 2);   // L2 norm (Euclidean)
/// double dot = Dot(a, b);   // Dot product
/// @endcode
///
/// @par Performance Notes:
/// - In-place operations (with output parameter) avoid memory allocation
/// - All operations use MDECPP_FORALL for automatic CPU/GPU execution
/// - Operations respect the UseDevice() setting of input arrays
/// - Binary operators copy lhs then use compound assignment (optimal for most
/// cases)
///
/// @see numeric.h for scalar mathematical functions
/// @see marray.h for compound assignment operators (+=, -=, *=, /=)

#include <cmath>
#include <limits>
#include <type_traits>
#include "generic/marray.h"
#include "generic/forall.h"
#include "generic/numeric.h"

namespace mdecpp {

// ============================================================================
// Layer 1: Unary Operators
// ============================================================================

/// @brief Unary minus (negation) operator
/// @tparam Tensor Tensor type (must be MArray)
/// @param x Input array
/// @return New array with -x[i] for each element
///
/// @par Example:
/// @code
/// VectorXd a({1.0, 2.0, 3.0});
/// VectorXd b = -a;  // b = {-1.0, -2.0, -3.0}
/// @endcode
template <typename Tensor,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor operator-(const Tensor& x) {
  using T = typename Tensor::DType;
  Tensor result(x.GetShape());
  const int N = x.GetSize();
  T* rdata = result.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  result.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, rdata[i] = -xdata[i];);
  return result;
}

// ============================================================================
// Binary Arithmetic Operators
// ============================================================================

/// @brief Element-wise addition of two arrays
/// @tparam Tensor Tensor type (must be MArray)
/// @param lhs Left-hand side array
/// @param rhs Right-hand side array (must be MArray or scalar)
/// @return New array with lhs[i] + rhs[i] for each element
///
/// @par Example:
/// @code
/// VectorXd a({1.0, 2.0, 3.0});
/// VectorXd b({4.0, 5.0, 6.0});
/// VectorXd c = a + b;  // c = {5.0, 7.0, 9.0}
/// VectorXd d = a + 10.0;  // d = {11.0, 12.0, 13.0}
/// VectorXd e = 10.0 + a;  // e = {11.0, 12.0, 13.0}
/// @endcode
template <typename Tensor,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor operator+(const Tensor& lhs, const Tensor& rhs) {
  Tensor result(lhs);
  result += rhs;
  return result;
}

template <typename Tensor, typename Scalar,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor> &&
                                              std::is_arithmetic_v<Scalar>>>
inline Tensor operator+(const Tensor& lhs, Scalar rhs) {
  Tensor result(lhs);
  result += rhs;
  return result;
}

template <typename Scalar, typename Tensor,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<Scalar> &&
                                              kIsMArray<Tensor>>>
inline Tensor operator+(Scalar lhs, const Tensor& rhs) {
  using T = typename Tensor::DType;
  Tensor result(rhs.GetShape());
  const int N = rhs.GetSize();
  T* x = result.ReadWrite();
  const T* y = rhs.Read();
  const bool use_dev = rhs.UseDevice();
  result.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, x[i] = static_cast<T>(lhs) + y[i];);
  return result;
}

/// @brief Element-wise subtraction of two arrays
/// @tparam Tensor Tensor type (must be MArray)
/// @param lhs Left-hand side array
/// @param rhs Right-hand side array (must be MArray or scalar)
/// @return New array with lhs[i] - rhs[i] for each element
template <typename Tensor,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor operator-(const Tensor& lhs, const Tensor& rhs) {
  Tensor result(lhs);
  result -= rhs;
  return result;
}

template <typename Tensor, typename Scalar,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor> &&
                                              std::is_arithmetic_v<Scalar>>>
inline Tensor operator-(const Tensor& lhs, Scalar rhs) {
  Tensor result(lhs);
  result -= rhs;
  return result;
}

template <typename Scalar, typename Tensor,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<Scalar> &&
                                              kIsMArray<Tensor>>>
inline Tensor operator-(Scalar lhs, const Tensor& rhs) {
  using T = typename Tensor::DType;
  Tensor result(rhs.GetShape());
  const int N = rhs.GetSize();
  T* x = result.ReadWrite();
  const T* y = rhs.Read();
  const bool use_dev = rhs.UseDevice();
  result.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, x[i] = static_cast<T>(lhs) - y[i];);
  return result;
}

/// @brief Element-wise multiplication of two arrays (Hadamard product)
/// @tparam Tensor Tensor type (must be MArray)
/// @param lhs Left-hand side array
/// @param rhs Right-hand side array (must be MArray or scalar)
/// @return New array with lhs[i] * rhs[i] for each element
template <typename Tensor,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor operator*(const Tensor& lhs, const Tensor& rhs) {
  Tensor result(lhs);
  result *= rhs;
  return result;
}

template <typename Tensor, typename Scalar,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor> &&
                                              std::is_arithmetic_v<Scalar>>>
inline Tensor operator*(const Tensor& lhs, Scalar rhs) {
  Tensor result(lhs);
  result *= rhs;
  return result;
}

template <typename Scalar, typename Tensor,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<Scalar> &&
                                              kIsMArray<Tensor>>>
inline Tensor operator*(Scalar lhs, const Tensor& rhs) {
  using T = typename Tensor::DType;
  Tensor result(rhs.GetShape());
  const int N = rhs.GetSize();
  T* x = result.ReadWrite();
  const T* y = rhs.Read();
  const bool use_dev = rhs.UseDevice();
  result.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, x[i] = static_cast<T>(lhs) * y[i];);
  return result;
}

/// @brief Element-wise division of two arrays
/// @tparam Tensor Tensor type (must be MArray)
/// @param lhs Left-hand side array
/// @param rhs Right-hand side array (must be MArray or scalar)
/// @return New array with lhs[i] / rhs[i] for each element
template <typename Tensor,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor operator/(const Tensor& lhs, const Tensor& rhs) {
  Tensor result(lhs);
  result /= rhs;
  return result;
}

template <typename Tensor, typename Scalar,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor> &&
                                              std::is_arithmetic_v<Scalar>>>
inline Tensor operator/(const Tensor& lhs, Scalar rhs) {
  Tensor result(lhs);
  result /= rhs;
  return result;
}

template <typename Scalar, typename Tensor,
          typename Enabled = std::enable_if_t<std::is_arithmetic_v<Scalar> &&
                                              kIsMArray<Tensor>>>
inline Tensor operator/(Scalar lhs, const Tensor& rhs) {
  using T = typename Tensor::DType;
  Tensor result(rhs.GetShape());
  const int N = rhs.GetSize();
  T* x = result.ReadWrite();
  const T* y = rhs.Read();
  const bool use_dev = rhs.UseDevice();
  result.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, x[i] = static_cast<T>(lhs) / y[i];);
  return result;
}

// ============================================================================
// Comparison Operators
// ============================================================================

/// @brief Equality comparison for MArray
/// @tparam Tensor Tensor type (must be MArray)
/// @tparam T Element type
/// @param lhs Left-hand side array
/// @param rhs Right-hand side array
/// @return True if arrays have same shape and all elements are equal
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline bool operator==(const Tensor& lhs, const Tensor& rhs) {
  if (lhs.GetSize() != rhs.GetSize()) return false;
  if (lhs.GetShape().GetSize() != rhs.GetShape().GetSize()) return false;

  const int rank = lhs.GetShape().GetRank();
  for (int i = 0; i < rank; ++i) {
    if (lhs.GetExtent(i) != rhs.GetExtent(i)) return false;
  }

  const T* lhs_data = lhs.Read();
  const T* rhs_data = rhs.Read();
  for (int i = 0; i < lhs.GetSize(); ++i) {
    if (lhs_data[i] != rhs_data[i]) return false;
  }
  return true;
}

/// @brief Inequality comparison for MArray
/// @tparam Tensor Tensor type (must be MArray)
/// @tparam T Element type
/// @param lhs Left-hand side array
/// @param rhs Right-hand side array
/// @return True if arrays differ in shape or any element
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline bool operator!=(const Tensor& lhs, const Tensor& rhs) {
  return !(lhs == rhs);
}

// ============================================================================
// Unary Operations - Element-wise mathematical functions
// ============================================================================

/// @brief Element-wise absolute value (in-place)
/// @tparam T Element type
/// @tparam Shape Shape type
/// @param x Input array
/// @param y Output array (can be same as x for in-place operation)
///
/// @par Example:
/// @code
/// VectorXd x({1.0, -2.0, 3.0, -4.0});
/// VectorXd y(4);
/// Abs(x, y);  // y = {1.0, 2.0, 3.0, 4.0}
/// @endcode
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Abs(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::abs(xdata[i]););
}

/// @brief Element-wise absolute value (functional style)
/// @tparam T Element type
/// @tparam Shape Shape type
/// @param x Input array
/// @return New array with abs(x[i]) for each element
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Abs(const Tensor& x) {
  Tensor y(x.GetShape());
  Abs(x, y);
  return y;
}

/// @brief Element-wise square root (in-place)
/// @tparam T Element type
/// @tparam Shape Shape type
/// @param x Input array
/// @param y Output array
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Sqrt(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::sqrt(xdata[i]););
}

/// @brief Element-wise square root (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Sqrt(const Tensor& x) {
  Tensor y(x.GetShape());
  Sqrt(x, y);
  return y;
}

/// @brief Element-wise exponential function (in-place)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Exp(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::exp(xdata[i]););
}

/// @brief Element-wise exponential function (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Exp(const Tensor& x) {
  Tensor y(x.GetShape());
  Exp(x, y);
  return y;
}

/// @brief Element-wise natural logarithm (in-place)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Log(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::log(xdata[i]););
}

/// @brief Element-wise natural logarithm (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Log(const Tensor& x) {
  Tensor y(x.GetShape());
  Log(x, y);
  return y;
}

/// @brief Element-wise base-10 logarithm (in-place)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Log10(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::log10(xdata[i]););
}

/// @brief Element-wise base-10 logarithm (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Log10(const Tensor& x) {
  Tensor y(x.GetShape());
  Log10(x, y);
  return y;
}

/// @brief Element-wise sine function (in-place)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Sin(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::sin(xdata[i]););
}

/// @brief Element-wise sine function (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Sin(const Tensor& x) {
  Tensor y(x.GetShape());
  Sin(x, y);
  return y;
}

/// @brief Element-wise cosine function (in-place)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Cos(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::cos(xdata[i]););
}

/// @brief Element-wise cosine function (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Cos(const Tensor& x) {
  Tensor y(x.GetShape());
  Cos(x, y);
  return y;
}

/// @brief Element-wise tangent function (in-place)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Tan(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::tan(xdata[i]););
}

/// @brief Element-wise tangent function (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Tan(const Tensor& x) {
  Tensor y(x.GetShape());
  Tan(x, y);
  return y;
}

/// @brief Element-wise arc sine function (in-place)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Asin(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::asin(xdata[i]););
}

/// @brief Element-wise arc sine function (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Asin(const Tensor& x) {
  Tensor y(x.GetShape());
  Asin(x, y);
  return y;
}

/// @brief Element-wise arc cosine function (in-place)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Acos(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::acos(xdata[i]););
}

/// @brief Element-wise arc cosine function (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Acos(const Tensor& x) {
  Tensor y(x.GetShape());
  Acos(x, y);
  return y;
}

/// @brief Element-wise arc tangent function (in-place)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Atan(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::atan(xdata[i]););
}

/// @brief Element-wise arc tangent function (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Atan(const Tensor& x) {
  Tensor y(x.GetShape());
  Atan(x, y);
  return y;
}

/// @brief Element-wise hyperbolic sine function (in-place)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Sinh(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::sinh(xdata[i]););
}

/// @brief Element-wise hyperbolic sine function (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Sinh(const Tensor& x) {
  Tensor y(x.GetShape());
  Sinh(x, y);
  return y;
}

/// @brief Element-wise hyperbolic cosine function (in-place)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Cosh(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::cosh(xdata[i]););
}

/// @brief Element-wise hyperbolic cosine function (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Cosh(const Tensor& x) {
  Tensor y(x.GetShape());
  Cosh(x, y);
  return y;
}

/// @brief Element-wise hyperbolic tangent function (in-place)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Tanh(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::tanh(xdata[i]););
}

/// @brief Element-wise hyperbolic tangent function (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Tanh(const Tensor& x) {
  Tensor y(x.GetShape());
  Tanh(x, y);
  return y;
}

/// @brief Element-wise floor function (in-place)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Floor(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::floor(xdata[i]););
}

/// @brief Element-wise floor function (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Floor(const Tensor& x) {
  Tensor y(x.GetShape());
  Floor(x, y);
  return y;
}

/// @brief Element-wise ceiling function (in-place)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Ceil(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::ceil(xdata[i]););
}

/// @brief Element-wise ceiling function (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Ceil(const Tensor& x) {
  Tensor y(x.GetShape());
  Ceil(x, y);
  return y;
}

/// @brief Element-wise square function (in-place)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Square(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = xdata[i] * xdata[i];);
}

/// @brief Element-wise square function (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Square(const Tensor& x) {
  Tensor y(x.GetShape());
  Square(x, y);
  return y;
}

// ============================================================================
// Binary Operations - Element-wise operations on two arrays
// ============================================================================

/// @brief Element-wise maximum of two arrays (in-place)
/// @tparam T Element type
/// @tparam Shape Shape type
/// @param a First input array
/// @param b Second input array
/// @param c Output array: max(a[i], b[i])
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Max(const Tensor& a, const Tensor& b, Tensor& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize(), "array size mismatch");
  MDECPP_ASSERT(a.GetSize() == c.GetSize(), "array size mismatch");
  const int N = a.GetSize();
  T* cdata = c.ReadWrite();
  const T* adata = a.Read();
  const T* bdata = b.Read();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       cdata[i] = (adata[i] > bdata[i]) ? adata[i] : bdata[i];);
}

/// @brief Element-wise maximum of two arrays (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Max(const Tensor& a, const Tensor& b) {
  Tensor c(a.GetShape());
  Max(a, b, c);
  return c;
}

/// @brief Element-wise minimum of two arrays (in-place)
/// @tparam T Element type
/// @tparam Shape Shape type
/// @param a First input array
/// @param b Second input array
/// @param c Output array: min(a[i], b[i])
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Min(const Tensor& a, const Tensor& b, Tensor& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize(), "array size mismatch");
  MDECPP_ASSERT(a.GetSize() == c.GetSize(), "array size mismatch");
  const int N = a.GetSize();
  T* cdata = c.ReadWrite();
  const T* adata = a.Read();
  const T* bdata = b.Read();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       cdata[i] = (adata[i] < bdata[i]) ? adata[i] : bdata[i];);
}

/// @brief Element-wise minimum of two arrays (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Min(const Tensor& a, const Tensor& b) {
  Tensor c(a.GetShape());
  Min(a, b, c);
  return c;
}

/// @brief Element-wise power function (in-place)
/// @param base Base array
/// @param exp Exponent array
/// @param result Output array: pow(base[i], exp[i])
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Pow(const Tensor& base, const Tensor& exp, Tensor& result) {
  MDECPP_ASSERT(base.GetSize() == exp.GetSize(), "array size mismatch");
  MDECPP_ASSERT(base.GetSize() == result.GetSize(), "array size mismatch");
  const int N = base.GetSize();
  T* rdata = result.ReadWrite();
  const T* bdata = base.Read();
  const T* edata = exp.Read();
  const bool use_dev = base.UseDevice();
  result.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, rdata[i] = std::pow(bdata[i], edata[i]););
}

/// @brief Element-wise power function (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Pow(const Tensor& base, const Tensor& exp) {
  Tensor result(base.GetShape());
  Pow(base, exp, result);
  return result;
}

/// @brief Element-wise power with scalar exponent (in-place)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Pow(const Tensor& base, const T& exp, Tensor& result) {
  MDECPP_ASSERT(base.GetSize() == result.GetSize(), "array size mismatch");
  const int N = base.GetSize();
  T* rdata = result.ReadWrite();
  const T* bdata = base.Read();
  const bool use_dev = base.UseDevice();
  result.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, rdata[i] = std::pow(bdata[i], exp););
}

/// @brief Element-wise power with scalar exponent (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Pow(const Tensor& base, const T& exp) {
  Tensor result(base.GetShape());
  Pow(base, exp, result);
  return result;
}

// ============================================================================
// Reduction Operations - Reduce array to scalar
// ============================================================================

/// @brief Sum of all elements
/// @tparam T Element type
/// @tparam Shape Shape type
/// @param x Input array
/// @return Sum of all elements
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline T Sum(const Tensor& x) {
  const int N = x.GetSize();
  const T* data = x.Read();
  T result = static_cast<T>(0);
  for (int i = 0; i < N; ++i) {
    result += data[i];
  }
  return result;
}

/// @brief Product of all elements
/// @tparam T Element type
/// @tparam Shape Shape type
/// @param x Input array
/// @return Product of all elements
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline T Product(const Tensor& x) {
  const int N = x.GetSize();
  const T* data = x.Read();
  T result = static_cast<T>(1);
  for (int i = 0; i < N; ++i) {
    result *= data[i];
  }
  return result;
}

/// @brief Mean (average) of all elements
/// @tparam T Element type
/// @tparam Shape Shape type
/// @param x Input array
/// @return Mean value
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline T Mean(const Tensor& x) {
  return Sum(x) / static_cast<T>(x.GetSize());
}

/// @brief Maximum element value
/// @tparam T Element type
/// @tparam Shape Shape type
/// @param x Input array
/// @return Maximum value in the array
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline T Max(const Tensor& x) {
  MDECPP_ASSERT(x.GetSize() > 0, "array is empty");
  const int N = x.GetSize();
  const T* data = x.Read();
  T result = data[0];
  for (int i = 1; i < N; ++i) {
    if (data[i] > result) result = data[i];
  }
  return result;
}

/// @brief Minimum element value
/// @tparam T Element type
/// @tparam Shape Shape type
/// @param x Input array
/// @return Minimum value in the array
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline T Min(const Tensor& x) {
  MDECPP_ASSERT(x.GetSize() > 0, "array is empty");
  const int N = x.GetSize();
  const T* data = x.Read();
  T result = data[0];
  for (int i = 1; i < N; ++i) {
    if (data[i] < result) result = data[i];
  }
  return result;
}

// ============================================================================
// Norm Operations - Unified p-norm interface
// ============================================================================

/// @brief Compute p-norm of an array
/// @tparam T Element type
/// @tparam Shape Shape type
/// @param x Input array
/// @param p Norm parameter:
///          - p = 1: L1 norm (Manhattan norm, sum of absolute values)
///          - p = 2: L2 norm (Euclidean norm, default)
///          - p = -1: L-infinity norm (maximum absolute value)
///          - p > 0: General Lp norm (sum(|x[i]|^p))^(1/p)
/// @return The p-norm of the array
///
/// @par Mathematical Definition:
/// - ||x||_1 = sum(|x[i]|)
/// - ||x||_2 = sqrt(sum(x[i]^2))
/// - ||x||_p = (sum(|x[i]|^p))^(1/p) for p > 0
/// - ||x||_inf = max(|x[i]|)
///
/// @par Usage Examples:
/// @code
/// VectorXd x(100);
/// double l1 = Norm(x, 1);      // L1 norm
/// double l2 = Norm(x, 2);      // L2 norm (Euclidean)
/// double l2_default = Norm(x); // L2 norm (default)
/// double linf = Norm(x, -1);   // L-infinity norm
/// double l4 = Norm(x, 4);      // L4 norm
/// @endcode
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline T Norm(const Tensor& x, int p = 2) {
  MDECPP_ASSERT(x.GetSize() > 0, "array is empty");
  const int N = x.GetSize();
  const T* data = x.Read();

  if (p == 1) {
    // L1 norm: sum of absolute values
    T result = static_cast<T>(0);
    for (int i = 0; i < N; ++i) {
      result += std::abs(data[i]);
    }
    return result;
  } else if (p == 2) {
    // L2 norm: Euclidean norm
    T result = static_cast<T>(0);
    for (int i = 0; i < N; ++i) {
      result += data[i] * data[i];
    }
    return std::sqrt(result);
  } else if (p == -1) {
    // L-infinity norm: maximum absolute value
    T result = std::abs(data[0]);
    for (int i = 1; i < N; ++i) {
      T abs_val = std::abs(data[i]);
      if (abs_val > result) result = abs_val;
    }
    return result;
  } else if (p > 0) {
    // General Lp norm
    T result = static_cast<T>(0);
    for (int i = 0; i < N; ++i) {
      result += std::pow(std::abs(data[i]), static_cast<T>(p));
    }
    return std::pow(result, static_cast<T>(1.0) / static_cast<T>(p));
  } else {
    MDECPP_ASSERT(false, "invalid norm parameter p = " << p);
    return static_cast<T>(0);
  }
}

/// @brief Normalize array to unit p-norm
/// @tparam T Element type
/// @tparam Shape Shape type
/// @param x Input array
/// @param y Output normalized array
/// @param p Norm parameter (default: 2 for L2 norm)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline void Normalize(const Tensor& x, Tensor& y, int p = 2) {
  T norm = Norm(x, p);
  MDECPP_ASSERT(norm > static_cast<T>(0), "cannot normalize zero vector");
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");

  const int N = x.GetSize();
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = xdata[i] / norm;);
}

/// @brief Normalize array to unit p-norm (functional style)
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline Tensor Normalize(const Tensor& x, int p = 2) {
  Tensor y(x.GetShape());
  Normalize(x, y, p);
  return y;
}

/// @brief Dot product of two arrays
/// @tparam T Element type
/// @tparam Shape Shape type
/// @param a First input array
/// @param b Second input array
/// @return Dot product: sum(a[i] * b[i])
template <typename Tensor, typename T = typename Tensor::DType,
          typename Enabled = std::enable_if_t<kIsMArray<Tensor>>>
inline T Dot(const Tensor& a, const Tensor& b) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize(), "array size mismatch");
  const int N = a.GetSize();
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T result = static_cast<T>(0);
  for (int i = 0; i < N; i++) {
    result += adata[i] * bdata[i];
  }
  return result;
}

// ============================================================================
// Matrix Operations
// ============================================================================

/// @brief Matrix-matrix multiplication: C = A * B
/// @tparam T Element type
/// @param A Left matrix (M x K)
/// @param B Right matrix (K x N)
/// @param C Output matrix (M x N)
///
/// @par Example:
/// @code
/// MatrixXd A(3, 4);  // 3x4 matrix
/// MatrixXd B(4, 5);  // 4x5 matrix
/// MatrixXd C(3, 5);  // 3x5 result
/// MatMul(A, B, C);   // C = A * B
/// @endcode
template <typename Matrix, typename T = typename Matrix::DType,
          typename Enabled = std::enable_if_t<kIsMatrix<Matrix>>>
inline void MatMul(const Matrix& A, const Matrix& B, Matrix& C) {
  MDECPP_ASSERT(A.GetRank() == 2 && B.GetRank() == 2 && C.GetRank() == 2,
                "all arguments must be 2D matrices");

  const int M = A.GetExtent(0);  // rows of A
  const int K = A.GetExtent(1);  // cols of A = rows of B
  const int N = B.GetExtent(1);  // cols of B

  MDECPP_ASSERT(B.GetExtent(0) == K, "matrix dimension mismatch");
  MDECPP_ASSERT(C.GetExtent(0) == M && C.GetExtent(1) == N,
                "output matrix has wrong dimensions");

  const T* Adata = A.Read();
  const T* Bdata = B.Read();
  T* Cdata = C.ReadWrite();

  const bool use_dev = A.UseDevice();
  C.UseDevice(use_dev);

  // Column-major layout: A(i,j) = A[j*M + i]
  // Flatten 2D iteration (i, j) into 1D index
  const int total = M * N * K;
  std::memset(Cdata, 0, sizeof(T) * M * N);
  MDECPP_FORALL_SWITCH(use_dev, i, total, {
    const int i0 = i % M;
    const int i1 = (i / M) % N;
    const int i2 = i / (M * N);
    Cdata[i1 * M + i0] += Adata[i2 * M + i0] * Bdata[i1 * K + i2];
  });
}

/// @brief Matrix-matrix multiplication (functional style): returns A * B
/// @tparam T Element type
/// @param A Left matrix (M x K)
/// @param B Right matrix (K x N)
/// @return Result matrix C = A * B (M x N)
template <typename Matrix, typename T = typename Matrix::DType,
          typename Enabled = std::enable_if_t<kIsMatrix<Matrix>>>
inline Matrix MatMul(const Matrix& A, const Matrix& B) {
  MDECPP_ASSERT(A.GetRank() == 2 && B.GetRank() == 2,
                "both arguments must be 2D matrices");
  MDECPP_ASSERT(A.GetExtent(1) == B.GetExtent(0), "matrix dimension mismatch");

  const int M = A.GetExtent(0);
  const int N = B.GetExtent(1);
  Matrix C(M, N);
  MatMul(A, B, C);
  return C;
}

/// @brief Matrix-vector multiplication: y = A * x
/// @tparam Matrix Matrix type (must be 2D MArray)
/// @tparam Vector Vector type (must be 1D MArray)
/// @param A Matrix (M x N)
/// @param x Input vector (length N)
/// @param y Output vector (length M)
///
/// @par Example:
/// @code
/// MatrixXd A(3, 4);  // 3x4 matrix
/// VectorXd x(4);     // length-4 vector
/// VectorXd y(3);     // length-3 result
/// MatMul(A, x, y);   // y = A * x
/// @endcode
template <
    typename Matrix, typename Vector, typename T = typename Vector::DType,
    typename Enabled = std::enable_if_t<kIsMatrix<Matrix> && kIsVector<Vector>>>
inline void MatMul(const Matrix& A, const Vector& x, Vector& y) {
  MDECPP_ASSERT(A.GetRank() == 2, "A must be a 2D matrix");
  MDECPP_ASSERT(x.GetRank() == 1 && y.GetRank() == 1,
                "x and y must be 1D vectors");

  const int M = A.GetExtent(0);  // rows
  const int N = A.GetExtent(1);  // cols

  MDECPP_ASSERT(x.GetSize() == N, "vector dimension mismatch");
  MDECPP_ASSERT(y.GetSize() == M, "output vector has wrong dimension");

  const T* Adata = A.Read();
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();

  const bool use_dev = A.UseDevice();
  y.UseDevice(use_dev);

  // Column-major layout: A(i,j) = A[j*M + i]
  const int total = M * N;
  std::memset(ydata, 0, sizeof(T) * M);
  MDECPP_FORALL_SWITCH(use_dev, i, total, {
    const int i0 = i % M;
    const int i1 = i / M;
    ydata[i0] += Adata[i1 * M + i0] * xdata[i1];
  });
}

/// @brief Matrix-vector multiplication (functional style): returns A * x
/// @tparam Matrix Matrix type (must be 2D MArray)
/// @tparam Vector Vector type (must be 1D MArray)
/// @param A Matrix (M x N)
/// @param x Input vector (length N)
/// @return Result vector y = A * x (length M)
template <
    typename Matrix, typename Vector,
    typename Enabled = std::enable_if_t<kIsMatrix<Matrix> && kIsVector<Vector>>>
inline Vector MatMul(const Matrix& A, const Vector& x) {
  MDECPP_ASSERT(A.GetRank() == 2, "A must be a 2D matrix");
  MDECPP_ASSERT(x.GetRank() == 1, "x must be a 1D vector");
  MDECPP_ASSERT(A.GetExtent(1) == x.GetSize(), "dimension mismatch");

  const int M = A.GetExtent(0);
  Vector y(M);
  MatMul(A, x, y);
  return y;
}

}  // namespace mdecpp

#endif  // MDECPP_ALGOPS_H_
