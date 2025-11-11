// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: algebra/ops.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_ALGEBRA_OPS_H_
#define MDECPP_ALGEBRA_OPS_H_

/// @file ops.h
/// @brief Element-wise mathematical operations for MArray
///
/// This module provides element-wise mathematical operations on MArray objects:
/// - Unary operations: Abs, Sqrt, Exp, Log, Sin, Cos, Tan, etc.
/// - Binary operations: Max, Min, Pow
/// - Reduction operations: Sum, Product, Mean
/// - Norm operations: Norm (unified p-norm interface)
/// - Tensor operations: Transpose, Fold, Unfold
///
/// All operations support efficient in-place computation via output parameters
/// and heterogeneous computing (CPU/GPU execution).
///
/// @par Usage Examples:
/// @code
/// using namespace mdecpp;
///
/// // Unary operations (efficient in-place style)
/// VectorNd x(100), y(100);
/// x = 2.0;
/// Sqrt(x, y);              // y = sqrt(x), no copy
///
/// // Also supports functional style (creates result)
/// VectorNd z = Exp(x);
///
/// // Binary operations
/// VectorNd a(100), b(100), c(100);
/// a = 1.0; b = 2.0;
/// Max(a, b, c);            // c = max(a, b)
///
/// // Reduction operations
/// double sum = Sum(x);
/// double mean = Mean(x);
///
/// // Unified norm interface
/// double l1 = Norm(x, 1);      // L1 norm
/// double l2 = Norm(x, 2);      // L2 norm (Euclidean)
/// double linf = Norm(x, -1);   // L-infinity norm
///
/// // Transpose
/// MatrixNd A(3, 4), AT(4, 3);
/// Transpose(A, AT);        // AT = A^T
///
/// // Fold (dimension reduction)
/// MatrixNd M(3, 4);
/// VectorNd v(3);
/// Fold(M, v, 1);          // Sum along axis 1 (columns)
///
/// // Unfold (expand vector to matrix)
/// VectorNd x(12);
/// MatrixNd M(3, 4);
/// Unfold(x, M);           // Reshape x to 3x4 matrix
/// @endcode
///
/// @par Performance Notes:
/// - In-place operations (with output parameter) avoid memory allocation
/// - All operations use MDECPP_FORALL for automatic CPU/GPU execution
/// - Operations respect the UseDevice() setting of input arrays
///
/// @see numeric.h for scalar mathematical functions
/// @see marray.h for basic arithmetic operators (+, -, *, /)

#include <cmath>
#include <limits>
#include "generic/marray.h"
#include "generic/forall.h"
#include "generic/numeric.h"

namespace mdecpp {

// ============================================================================
// Unary Operations - Element-wise mathematical functions
// ============================================================================

/// @brief Element-wise absolute value (in-place)
/// @tparam T Element type
/// @tparam Shape Shape type
/// @tparam Layout Layout type
/// @param x Input array
/// @param y Output array (can be same as x for in-place operation)
template <typename T, typename Shape, typename Layout>
inline void Abs(const MArray<T, Shape, Layout>& x,
                MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::abs(xdata[i]););
}

/// @brief Element-wise absolute value (functional style)
/// @tparam T Element type
/// @tparam Shape Shape type
/// @tparam Layout Layout type
/// @param x Input array
/// @return New array with abs(x[i]) for each element
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Abs(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Abs(x, y);
  return y;
}

/// @brief Element-wise square root (in-place)
/// @tparam T Element type
/// @tparam Shape Shape type
/// @tparam Layout Layout type
/// @param x Input array
/// @param y Output array
template <typename T, typename Shape, typename Layout>
inline void Sqrt(const MArray<T, Shape, Layout>& x,
                 MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::sqrt(xdata[i]););
}

/// @brief Element-wise square root (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Sqrt(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Sqrt(x, y);
  return y;
}

/// @brief Element-wise exponential function (in-place)
template <typename T, typename Shape, typename Layout>
inline void Exp(const MArray<T, Shape, Layout>& x,
                MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::exp(xdata[i]););
}

/// @brief Element-wise exponential function (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Exp(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Exp(x, y);
  return y;
}

/// @brief Element-wise natural logarithm (in-place)
template <typename T, typename Shape, typename Layout>
inline void Log(const MArray<T, Shape, Layout>& x,
                MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::log(xdata[i]););
}

/// @brief Element-wise natural logarithm (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Log(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Log(x, y);
  return y;
}

/// @brief Element-wise base-10 logarithm (in-place)
template <typename T, typename Shape, typename Layout>
inline void Log10(const MArray<T, Shape, Layout>& x,
                  MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::log10(xdata[i]););
}

/// @brief Element-wise base-10 logarithm (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Log10(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Log10(x, y);
  return y;
}

/// @brief Element-wise sine function (in-place)
template <typename T, typename Shape, typename Layout>
inline void Sin(const MArray<T, Shape, Layout>& x,
                MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::sin(xdata[i]););
}

/// @brief Element-wise sine function (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Sin(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Sin(x, y);
  return y;
}

/// @brief Element-wise cosine function (in-place)
template <typename T, typename Shape, typename Layout>
inline void Cos(const MArray<T, Shape, Layout>& x,
                MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::cos(xdata[i]););
}

/// @brief Element-wise cosine function (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Cos(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Cos(x, y);
  return y;
}

/// @brief Element-wise tangent function (in-place)
template <typename T, typename Shape, typename Layout>
inline void Tan(const MArray<T, Shape, Layout>& x,
                MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::tan(xdata[i]););
}

/// @brief Element-wise tangent function (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Tan(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Tan(x, y);
  return y;
}

/// @brief Element-wise arc sine function (in-place)
template <typename T, typename Shape, typename Layout>
inline void Asin(const MArray<T, Shape, Layout>& x,
                 MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::asin(xdata[i]););
}

/// @brief Element-wise arc sine function (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Asin(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Asin(x, y);
  return y;
}

/// @brief Element-wise arc cosine function (in-place)
template <typename T, typename Shape, typename Layout>
inline void Acos(const MArray<T, Shape, Layout>& x,
                 MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::acos(xdata[i]););
}

/// @brief Element-wise arc cosine function (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Acos(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Acos(x, y);
  return y;
}

/// @brief Element-wise arc tangent function (in-place)
template <typename T, typename Shape, typename Layout>
inline void Atan(const MArray<T, Shape, Layout>& x,
                 MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::atan(xdata[i]););
}

/// @brief Element-wise arc tangent function (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Atan(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Atan(x, y);
  return y;
}

/// @brief Element-wise hyperbolic sine function (in-place)
template <typename T, typename Shape, typename Layout>
inline void Sinh(const MArray<T, Shape, Layout>& x,
                 MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::sinh(xdata[i]););
}

/// @brief Element-wise hyperbolic sine function (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Sinh(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Sinh(x, y);
  return y;
}

/// @brief Element-wise hyperbolic cosine function (in-place)
template <typename T, typename Shape, typename Layout>
inline void Cosh(const MArray<T, Shape, Layout>& x,
                 MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::cosh(xdata[i]););
}

/// @brief Element-wise hyperbolic cosine function (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Cosh(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Cosh(x, y);
  return y;
}

/// @brief Element-wise hyperbolic tangent function (in-place)
template <typename T, typename Shape, typename Layout>
inline void Tanh(const MArray<T, Shape, Layout>& x,
                 MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::tanh(xdata[i]););
}

/// @brief Element-wise hyperbolic tangent function (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Tanh(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Tanh(x, y);
  return y;
}

/// @brief Element-wise floor function (in-place)
template <typename T, typename Shape, typename Layout>
inline void Floor(const MArray<T, Shape, Layout>& x,
                  MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::floor(xdata[i]););
}

/// @brief Element-wise floor function (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Floor(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Floor(x, y);
  return y;
}

/// @brief Element-wise ceiling function (in-place)
template <typename T, typename Shape, typename Layout>
inline void Ceil(const MArray<T, Shape, Layout>& x,
                 MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::ceil(xdata[i]););
}

/// @brief Element-wise ceiling function (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Ceil(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Ceil(x, y);
  return y;
}

/// @brief Element-wise square function (in-place)
template <typename T, typename Shape, typename Layout>
inline void Square(const MArray<T, Shape, Layout>& x,
                   MArray<T, Shape, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = xdata[i] * xdata[i];);
}

/// @brief Element-wise square function (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Square(const MArray<T, Shape, Layout>& x) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Square(x, y);
  return y;
}

// ============================================================================
// Binary Operations - Element-wise operations on two arrays
// ============================================================================

/// @brief Element-wise maximum of two arrays (in-place)
/// @tparam T Element type
/// @tparam Shape Shape type
/// @tparam Layout Layout type
/// @param a First input array
/// @param b Second input array
/// @param c Output array: max(a[i], b[i])
template <typename T, typename Shape, typename Layout>
inline void Max(const MArray<T, Shape, Layout>& a,
                const MArray<T, Shape, Layout>& b,
                MArray<T, Shape, Layout>& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize(), "array size mismatch");
  MDECPP_ASSERT(a.GetSize() == c.GetSize(), "array size mismatch");
  const int N = a.GetSize();
  T* cdata = c.HostWrite();
  const T* adata = a.HostRead();
  const T* bdata = b.HostRead();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       cdata[i] = (adata[i] > bdata[i]) ? adata[i] : bdata[i];);
}

/// @brief Element-wise maximum of two arrays (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Max(const MArray<T, Shape, Layout>& a,
                                    const MArray<T, Shape, Layout>& b) {
  MArray<T, Shape, Layout> c(a.GetShape());
  Max(a, b, c);
  return c;
}

/// @brief Element-wise minimum of two arrays (in-place)
template <typename T, typename Shape, typename Layout>
inline void Min(const MArray<T, Shape, Layout>& a,
                const MArray<T, Shape, Layout>& b,
                MArray<T, Shape, Layout>& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize(), "array size mismatch");
  MDECPP_ASSERT(a.GetSize() == c.GetSize(), "array size mismatch");
  const int N = a.GetSize();
  T* cdata = c.HostWrite();
  const T* adata = a.HostRead();
  const T* bdata = b.HostRead();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       cdata[i] = (adata[i] < bdata[i]) ? adata[i] : bdata[i];);
}

/// @brief Element-wise minimum of two arrays (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Min(const MArray<T, Shape, Layout>& a,
                                    const MArray<T, Shape, Layout>& b) {
  MArray<T, Shape, Layout> c(a.GetShape());
  Min(a, b, c);
  return c;
}

/// @brief Element-wise power function (in-place)
/// @param base Base array
/// @param exp Exponent array
/// @param result Output array: pow(base[i], exp[i])
template <typename T, typename Shape, typename Layout>
inline void Pow(const MArray<T, Shape, Layout>& base,
                const MArray<T, Shape, Layout>& exp,
                MArray<T, Shape, Layout>& result) {
  MDECPP_ASSERT(base.GetSize() == exp.GetSize(), "array size mismatch");
  MDECPP_ASSERT(base.GetSize() == result.GetSize(), "array size mismatch");
  const int N = base.GetSize();
  T* rdata = result.HostWrite();
  const T* bdata = base.HostRead();
  const T* edata = exp.HostRead();
  const bool use_dev = base.UseDevice();
  result.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, rdata[i] = std::pow(bdata[i], edata[i]););
}

/// @brief Element-wise power function (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Pow(const MArray<T, Shape, Layout>& base,
                                    const MArray<T, Shape, Layout>& exp) {
  MArray<T, Shape, Layout> result(base.GetShape());
  Pow(base, exp, result);
  return result;
}

/// @brief Element-wise power with scalar exponent (in-place)
template <typename T, typename Shape, typename Layout>
inline void Pow(const MArray<T, Shape, Layout>& base, const T& exp,
                MArray<T, Shape, Layout>& result) {
  MDECPP_ASSERT(base.GetSize() == result.GetSize(), "array size mismatch");
  const int N = base.GetSize();
  T* rdata = result.HostWrite();
  const T* bdata = base.HostRead();
  const bool use_dev = base.UseDevice();
  result.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, rdata[i] = std::pow(bdata[i], exp););
}

/// @brief Element-wise power with scalar exponent (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Pow(const MArray<T, Shape, Layout>& base,
                                    const T& exp) {
  MArray<T, Shape, Layout> result(base.GetShape());
  Pow(base, exp, result);
  return result;
}

// ============================================================================
// Reduction Operations - Reduce array to scalar
// ============================================================================

/// @brief Sum of all elements
/// @tparam T Element type
/// @tparam Shape Shape type
/// @tparam Layout Layout type
/// @param x Input array
/// @return Sum of all elements
template <typename T, typename Shape, typename Layout>
inline T Sum(const MArray<T, Shape, Layout>& x) {
  const int N = x.GetSize();
  const T* data = x.HostRead();
  T result = static_cast<T>(0);
  for (int i = 0; i < N; ++i) {
    result += data[i];
  }
  return result;
}

/// @brief Product of all elements
/// @tparam T Element type
/// @tparam Shape Shape type
/// @tparam Layout Layout type
/// @param x Input array
/// @return Product of all elements
template <typename T, typename Shape, typename Layout>
inline T Product(const MArray<T, Shape, Layout>& x) {
  const int N = x.GetSize();
  const T* data = x.HostRead();
  T result = static_cast<T>(1);
  for (int i = 0; i < N; ++i) {
    result *= data[i];
  }
  return result;
}

/// @brief Mean (average) of all elements
/// @tparam T Element type
/// @tparam Shape Shape type
/// @tparam Layout Layout type
/// @param x Input array
/// @return Mean value
template <typename T, typename Shape, typename Layout>
inline T Mean(const MArray<T, Shape, Layout>& x) {
  return Sum(x) / static_cast<T>(x.GetSize());
}

/// @brief Maximum element value
/// @tparam T Element type
/// @tparam Shape Shape type
/// @tparam Layout Layout type
/// @param x Input array
/// @return Maximum value in the array
template <typename T, typename Shape, typename Layout>
inline T Max(const MArray<T, Shape, Layout>& x) {
  MDECPP_ASSERT(x.GetSize() > 0, "array is empty");
  const int N = x.GetSize();
  const T* data = x.HostRead();
  T result = data[0];
  for (int i = 1; i < N; ++i) {
    if (data[i] > result) result = data[i];
  }
  return result;
}

/// @brief Minimum element value
/// @tparam T Element type
/// @tparam Shape Shape type
/// @tparam Layout Layout type
/// @param x Input array
/// @return Minimum value in the array
template <typename T, typename Shape, typename Layout>
inline T Min(const MArray<T, Shape, Layout>& x) {
  MDECPP_ASSERT(x.GetSize() > 0, "array is empty");
  const int N = x.GetSize();
  const T* data = x.HostRead();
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
/// @tparam Layout Layout type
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
/// VectorNd x(100);
/// double l1 = Norm(x, 1);      // L1 norm
/// double l2 = Norm(x, 2);      // L2 norm (Euclidean)
/// double l2_default = Norm(x); // L2 norm (default)
/// double linf = Norm(x, -1);   // L-infinity norm
/// double l4 = Norm(x, 4);      // L4 norm
/// @endcode
template <typename T, typename Shape, typename Layout>
inline T Norm(const MArray<T, Shape, Layout>& x, int p = 2) {
  MDECPP_ASSERT(x.GetSize() > 0, "array is empty");
  const int N = x.GetSize();
  const T* data = x.HostRead();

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
/// @tparam Layout Layout type
/// @param x Input array
/// @param y Output normalized array
/// @param p Norm parameter (default: 2 for L2 norm)
template <typename T, typename Shape, typename Layout>
inline void Normalize(const MArray<T, Shape, Layout>& x,
                      MArray<T, Shape, Layout>& y, int p = 2) {
  T norm = Norm(x, p);
  MDECPP_ASSERT(norm > static_cast<T>(0), "cannot normalize zero vector");
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");

  const int N = x.GetSize();
  T* ydata = y.HostWrite();
  const T* xdata = x.HostRead();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = xdata[i] / norm;);
}

/// @brief Normalize array to unit p-norm (functional style)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> Normalize(const MArray<T, Shape, Layout>& x,
                                          int p = 2) {
  MArray<T, Shape, Layout> y(x.GetShape());
  Normalize(x, y, p);
  return y;
}

/// @brief Dot product of two arrays
/// @tparam T Element type
/// @tparam Shape Shape type
/// @tparam Layout Layout type
/// @param a First input array
/// @param b Second input array
/// @return Dot product: sum(a[i] * b[i])
template <typename T, typename Shape, typename Layout>
inline T Dot(const MArray<T, Shape, Layout>& a,
             const MArray<T, Shape, Layout>& b) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize(), "array size mismatch");
  const int N = a.GetSize();
  const T* adata = a.HostRead();
  const T* bdata = b.HostRead();
  T result = static_cast<T>(0);
  for (int i = 0; i < N; ++i) {
    result += adata[i] * bdata[i];
  }
  return result;
}

// ============================================================================
// Tensor Operations
// ============================================================================

/// @brief Transpose a 2D matrix
/// @tparam T Element type
/// @tparam Layout Layout type
/// @param A Input matrix (m x n)
/// @param AT Output transposed matrix (n x m)
///
/// @par Usage:
/// @code
/// MatrixNd A(3, 4), AT(4, 3);
/// // Fill A...
/// Transpose(A, AT);  // AT = A^T
/// @endcode
template <typename T, typename Layout>
inline void Transpose(
    const MArray<T, MShape<kDynamicExtent, kDynamicExtent>, Layout>& A,
    MArray<T, MShape<kDynamicExtent, kDynamicExtent>, Layout>& AT) {
  const int m = A.GetExtent(0);
  const int n = A.GetExtent(1);
  MDECPP_ASSERT(AT.GetExtent(0) == n && AT.GetExtent(1) == m,
                "transposed dimensions mismatch");

  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      AT(j, i) = A(i, j);
    }
  }
}

/// @brief Transpose a 2D matrix (functional style)
template <typename T, typename Layout>
inline MArray<T, MShape<kDynamicExtent, kDynamicExtent>, Layout> Transpose(
    const MArray<T, MShape<kDynamicExtent, kDynamicExtent>, Layout>& A) {
  const int m = A.GetExtent(0);
  const int n = A.GetExtent(1);
  MArray<T, MShape<kDynamicExtent, kDynamicExtent>, Layout> AT(n, m);
  Transpose(A, AT);
  return AT;
}

/// @brief Fold (reduce) a multi-dimensional array along a specified axis
/// @tparam T Element type
/// @tparam Layout Layout type
/// @param x Input array (e.g., m x n matrix)
/// @param y Output array (reduced dimension)
/// @param axis Axis along which to sum (0 or 1 for 2D arrays)
///
/// @par Usage:
/// @code
/// MatrixNd M(3, 4);  // 3x4 matrix
/// VectorNd row_sums(3);
/// VectorNd col_sums(4);
/// Fold(M, row_sums, 1);  // Sum along axis 1 (across columns) -> (3,)
/// Fold(M, col_sums, 0);  // Sum along axis 0 (across rows) -> (4,)
/// @endcode
template <typename T, typename Layout>
inline void Fold(
    const MArray<T, MShape<kDynamicExtent, kDynamicExtent>, Layout>& x,
    MArray<T, MShape<kDynamicExtent>, Layout>& y, int axis) {
  const int m = x.GetExtent(0);
  const int n = x.GetExtent(1);

  if (axis == 0) {
    // Sum along rows (result has shape (n,))
    MDECPP_ASSERT(y.GetSize() == n, "output size mismatch");
    for (int j = 0; j < n; ++j) {
      y[j] = static_cast<T>(0);
      for (int i = 0; i < m; ++i) {
        y[j] += x(i, j);
      }
    }
  } else if (axis == 1) {
    // Sum along columns (result has shape (m,))
    MDECPP_ASSERT(y.GetSize() == m, "output size mismatch");
    for (int i = 0; i < m; ++i) {
      y[i] = static_cast<T>(0);
      for (int j = 0; j < n; ++j) {
        y[i] += x(i, j);
      }
    }
  } else {
    MDECPP_ASSERT(false, "invalid axis " << axis << " for 2D array");
  }
}

/// @brief Fold (reduce) along an axis (functional style)
template <typename T, typename Layout>
inline MArray<T, MShape<kDynamicExtent>, Layout> Fold(
    const MArray<T, MShape<kDynamicExtent, kDynamicExtent>, Layout>& x,
    int axis) {
  const int m = x.GetExtent(0);
  const int n = x.GetExtent(1);
  int size = (axis == 0) ? n : m;
  MArray<T, MShape<kDynamicExtent>, Layout> y(size);
  Fold(x, y, axis);
  return y;
}

/// @brief Unfold (reshape) a 1D array to a 2D matrix
/// @tparam T Element type
/// @tparam Layout Layout type
/// @param x Input 1D array of size m*n
/// @param y Output 2D array (m x n)
///
/// @par Usage:
/// @code
/// VectorNd x(12);
/// // Fill x with values 0, 1, 2, ..., 11
/// MatrixNd M(3, 4);
/// Unfold(x, M);  // Reshape to 3x4 matrix
/// @endcode
template <typename T, typename Layout>
inline void Unfold(
    const MArray<T, MShape<kDynamicExtent>, Layout>& x,
    MArray<T, MShape<kDynamicExtent, kDynamicExtent>, Layout>& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "total size mismatch");

  const int m = y.GetExtent(0);
  const int n = y.GetExtent(1);
  int idx = 0;

  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      y(i, j) = x[idx++];
    }
  }
}

/// @brief Unfold (reshape) to specified shape (functional style)
template <typename T, typename Layout>
inline MArray<T, MShape<kDynamicExtent, kDynamicExtent>, Layout> Unfold(
    const MArray<T, MShape<kDynamicExtent>, Layout>& x, int m, int n) {
  MDECPP_ASSERT(x.GetSize() == m * n, "size mismatch for unfold");
  MArray<T, MShape<kDynamicExtent, kDynamicExtent>, Layout> y(m, n);
  Unfold(x, y);
  return y;
}

}  // namespace mdecpp

#endif  // MDECPP_ALGEBRA_OPS_H_
