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
/// - Unary mathematical functions (Abs, Sqrt, Exp, Log, Sin, Cos, etc.)
/// - Element-wise binary operations (Max, Min, Pow)
/// - Matrix operations (Dot product, MatMul)
///
/// Operations moved to generic/marray.h:
/// - Unary operator (operator-): MArray member function
/// - Binary arithmetic operators (+, -, *, /): Expression templates in expr.h
/// - Comparison operators (==, !=): MArray operators
/// - Reduction operations (Sum, Product, Mean, Max, Min, Norm): MArray member
/// functions
///
/// All operations support efficient in-place computation via output parameters
/// and heterogeneous computing (CPU/GPU execution).
///
/// @par Design Principles:
/// - Lazy evaluation for arithmetic via expression templates (see expr.h)
/// - Eager evaluation for mathematical functions (predictable, debuggable)
/// - Consistent API: in-place void Function(in, out)
/// - Generic template parameters work with arbitrary MArray types
///
/// @par Usage Examples:
/// @code
/// using namespace mdecpp;
///
/// // Arithmetic operators (lazy evaluation via expression templates)
/// VectorXr a(100), b(100), c(100);
/// a = 1.0; b = 2.0;
/// c = a + b * 2.0;          // Zero temporaries, single-pass evaluation
///
/// // Unary operator (member function)
/// VectorXr d = -a;           // Negation via MArray::operator-()
///
/// // Unary mathematical functions (in-place style)
/// VectorXr x(100), y(100);
/// x = 2.0;
/// Sqrt(x, y);                // y = sqrt(x), no allocation
///
/// // Binary operations
/// VectorXr e(100), f(100), g(100);
/// e = 1.0; f = 2.0;
/// Max(e, f, g);              // g = max(e, f), element-wise
///
/// // Reduction operations
/// double sum = Sum(x);
/// double mean = Mean(x);
/// double dot = Dot(a, b);    // Dot product
/// @endcode
///
/// @par Performance Notes:
/// - Expression templates eliminate temporaries for compound arithmetic
/// - In-place operations (with output parameter) avoid memory allocation
/// - All operations use MDECPP_FORALL for automatic CPU/GPU execution
/// - Operations respect the UseDevice() setting of input arrays
///
/// @see expr.h for expression template system (lazy arithmetic)
/// @see numeric.h for scalar mathematical functions
/// @see marray.h for member functions and compound assignment operators

#include <cmath>
#include <limits>
#include <type_traits>
#include "generic/forall.h"
#include "generic/numeric.h"
#include "generic/dsmarray.h"
#include "generic/expr.h"

namespace mdecpp {

// ============================================================================
// Comparison Operators
// ============================================================================
//
// Comparison operators (operator==, operator!=) have been moved to
// generic/marray.h as they are part of the MArray interface in the
// foundation layer (Layer 0).
//
// See generic/marray.h for operator== and operator!= implementations.
// ============================================================================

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
/// VectorXr x({1.0, -2.0, 3.0, -4.0});
/// VectorXr y(4);
/// Abs(x, y);  // y = {1.0, 2.0, 3.0, 4.0}
/// @endcode
template <TensorLike Tensor>
inline void Abs(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::abs(xdata[i]););
}

/// @brief Element-wise square root (in-place)
/// @tparam T Element type
/// @tparam Shape Shape type
/// @param x Input array
/// @param y Output array
template <TensorLike Tensor>
inline void Sqrt(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::sqrt(xdata[i]););
}

/// @brief Element-wise exponential function (in-place)
template <TensorLike Tensor>
inline void Exp(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::exp(xdata[i]););
}

/// @brief Element-wise natural logarithm (in-place)
template <TensorLike Tensor>
inline void Log(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::log(xdata[i]););
}

/// @brief Element-wise base-10 logarithm (in-place)
template <TensorLike Tensor>
inline void Log10(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::log10(xdata[i]););
}

/// @brief Element-wise sine function (in-place)
template <TensorLike Tensor>
inline void Sin(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::sin(xdata[i]););
}

/// @brief Element-wise cosine function (in-place)
template <TensorLike Tensor>
inline void Cos(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::cos(xdata[i]););
}

/// @brief Element-wise tangent function (in-place)
template <TensorLike Tensor>
inline void Tan(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::tan(xdata[i]););
}

/// @brief Element-wise arc sine function (in-place)
template <TensorLike Tensor>
inline void Asin(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::asin(xdata[i]););
}

/// @brief Element-wise arc cosine function (in-place)
template <TensorLike Tensor>
inline void Acos(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::acos(xdata[i]););
}

/// @brief Element-wise arc tangent function (in-place)
template <TensorLike Tensor>
inline void Atan(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::atan(xdata[i]););
}

/// @brief Element-wise hyperbolic sine function (in-place)
template <TensorLike Tensor>
inline void Sinh(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::sinh(xdata[i]););
}

/// @brief Element-wise hyperbolic cosine function (in-place)
template <TensorLike Tensor>
inline void Cosh(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::cosh(xdata[i]););
}

/// @brief Element-wise hyperbolic tangent function (in-place)
template <TensorLike Tensor>
inline void Tanh(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::tanh(xdata[i]););
}

/// @brief Element-wise floor function (in-place)
template <TensorLike Tensor>
inline void Floor(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::floor(xdata[i]););
}

/// @brief Element-wise ceiling function (in-place)
template <TensorLike Tensor>
inline void Ceil(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::ceil(xdata[i]););
}

/// @brief Element-wise square function (in-place)
template <TensorLike Tensor>
inline void Square(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "array size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  T* ydata = y.ReadWrite();
  const T* xdata = x.Read();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = xdata[i] * xdata[i];);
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
template <TensorLike Tensor>
inline void Max(const Tensor& a, const Tensor& b, Tensor& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize(), "array size mismatch");
  MDECPP_ASSERT(a.GetSize() == c.GetSize(), "array size mismatch");
  const int N = a.GetSize();
  using T = typename Tensor::ValueType;
  T* cdata = c.ReadWrite();
  const T* adata = a.Read();
  const T* bdata = b.Read();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       cdata[i] = (adata[i] > bdata[i]) ? adata[i] : bdata[i];);
}

/// @brief Element-wise minimum of two arrays (in-place)
/// @tparam T Element type
/// @tparam Shape Shape type
/// @param a First input array
/// @param b Second input array
/// @param c Output array: min(a[i], b[i])
template <TensorLike Tensor>
inline void Min(const Tensor& a, const Tensor& b, Tensor& c) {
  using T = typename Tensor::ValueType;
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

/// @brief Element-wise power function (in-place)
/// @param base Base array
/// @param exp Exponent array
/// @param result Output array: pow(base[i], exp[i])
template <TensorLike Tensor>
inline void Pow(const Tensor& base, const Tensor& exp, Tensor& result) {
  using T = typename Tensor::ValueType;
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

/// @brief Element-wise power with scalar exponent (in-place)
template <TensorLike Tensor, typename T = typename Tensor::ValueType>
inline void Pow(const Tensor& base, const T& exp, Tensor& result) {
  MDECPP_ASSERT(base.GetSize() == result.GetSize(), "array size mismatch");
  const int N = base.GetSize();
  T* rdata = result.ReadWrite();
  const T* bdata = base.Read();
  const bool use_dev = base.UseDevice();
  result.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, rdata[i] = std::pow(bdata[i], exp););
}

// ============================================================================
// Reduction Operations
// ============================================================================
//
// Reduction operations (Sum, Product, Mean, Max, Min) have been moved to
// generic/marray.h as member functions of the MArray class.
//
// Old standalone function syntax:
//   real_t sum = Sum(x);
//   real_t max_val = Max(x);
//
// New member function syntax:
//   real_t sum = x.Sum();
//   real_t max_val = x.Max();
//
// These operations reduce an array to a single value and are now part of
// the MArray interface in the foundation layer (Layer 0).
//
// See generic/marray.h for implementations of:
//   - MArray::Sum()     - sum of all elements
//   - MArray::Product() - product of all elements
//   - MArray::Mean()    - mean (average) of all elements
//   - MArray::Max()     - maximum element value
//   - MArray::Min()     - minimum element value
//   - MArray::Norm(p)   - p-norm of the array
// ============================================================================

// ============================================================================
// Matrix Operations
// ============================================================================

/// @brief Dot product of two arrays
/// @tparam T Element type
/// @tparam Shape Shape type
/// @param a First input array
/// @param b Second input array
/// @return Dot product: sum(a[i] * b[i])
template <typename Tensor, typename T = typename Tensor::ValueType>
inline T Dot(const Tensor& a, const Tensor& b) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize(), "array size mismatch");
  const int N = a.GetSize();
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T result = T(0);
  for (int i = 0; i < N; i++) {
    result += adata[i] * bdata[i];
  }
  return result;
}

/// @brief Matrix-matrix multiplication: C = A * B
/// @tparam T Element type
/// @param A Left matrix (M x K)
/// @param B Right matrix (K x N)
/// @param C Output matrix (M x N)
///
/// @par Example:
/// @code
/// MatrixXr A(3, 4);  // 3x4 matrix
/// MatrixXr B(4, 5);  // 4x5 matrix
/// MatrixXr C(3, 5);  // 3x5 result
/// MatMul(A, B, C);   // C = A * B
/// @endcode
template <MatrixLike Matrix>
inline void MatMul(const Matrix& A, const Matrix& B, Matrix& C) {
  MDECPP_ASSERT(A.GetRank() == 2 && B.GetRank() == 2 && C.GetRank() == 2,
                "all arguments must be 2D matrices");

  const int M = A.GetExtent(0);  // rows of A
  const int K = A.GetExtent(1);  // cols of A = rows of B
  const int N = B.GetExtent(1);  // cols of B

  MDECPP_ASSERT(B.GetExtent(0) == K, "matrix dimension mismatch");
  MDECPP_ASSERT(C.GetExtent(0) == M && C.GetExtent(1) == N,
                "output matrix has wrong dimensions");

  using T = typename Matrix::ValueType;
  const T* Adata = A.Read();
  const T* Bdata = B.Read();
  T* Cdata = C.ReadWrite();

  const bool use_dev = A.UseDevice();
  C.UseDevice(use_dev);

  // Column-major layout: A(i,j) = A[j*M + i]
  // Flatten 2D iteration (i, j) into 1D index
  const int total = M * N * K;
  std::memset(Cdata, 0, sizeof(T) * M * N);
  if constexpr (std::is_same_v<DefaultLayout, LayoutLeft>) {
    MDECPP_FORALL_SWITCH(use_dev, i, total, {
      const int i0 = i % M;
      const int i1 = (i / M) % K;
      const int i2 = i / (M * K);
      Cdata[i2 * M + i0] += Adata[i1 * M + i0] * Bdata[i2 * K + i1];
    });
  } else {
    MDECPP_FORALL_SWITCH(use_dev, i, total, {
      const int i0 = i / N;
      const int i1 = i % N;
      const int i2 = (i / (N * M)) % K;
      Cdata[i0 * N + i1] += Adata[i0 * K + i2] * Bdata[i2 * N + i1];
    });
  }
}

/// @brief Matrix-matrix multiplication (functional style): returns A * B
/// @tparam T Element type
/// @param A Left matrix (M x K)
/// @param B Right matrix (K x N)
/// @return Result matrix C = A * B (M x N)
template <MatrixLike Matrix>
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
/// MatrixXr A(3, 4);  // 3x4 matrix
/// VectorXr x(4);     // length-4 vector
/// VectorXr y(3);     // length-3 result
/// MatMul(A, x, y);   // y = A * x
/// @endcode
template <MatrixLike Matrix, VectorLike Vector>
inline void MatMul(const Matrix& A, const Vector& x, Vector& y) {
  MDECPP_ASSERT(A.GetRank() == 2, "A must be a 2D matrix");
  MDECPP_ASSERT(x.GetRank() == 1 && y.GetRank() == 1,
                "x and y must be 1D vectors");

  const int M = A.GetExtent(0);  // rows
  const int N = A.GetExtent(1);  // cols

  MDECPP_ASSERT(x.GetSize() == N, "vector dimension mismatch");
  MDECPP_ASSERT(y.GetSize() == M, "output vector has wrong dimension");

  using T = typename Matrix::ValueType;
  const T* Adata = A.Read();
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();

  const bool use_dev = A.UseDevice();
  y.UseDevice(use_dev);

  // Column-major layout: A(i,j) = A[j*M + i]
  const int total = M * N;
  std::memset(ydata, 0, sizeof(T) * M);
  if constexpr (std::is_same_v<DefaultLayout, LayoutLeft>) {
    MDECPP_FORALL_SWITCH(use_dev, i, total, {
      const int i0 = i % M;
      const int i1 = i / M;
      ydata[i0] += Adata[i1 * M + i0] * xdata[i1];
    });
  } else {
    MDECPP_FORALL_SWITCH(use_dev, i, total, {
      const int i0 = i / N;
      const int i1 = i % N;
      ydata[i0] += Adata[i0 * N + i1] * xdata[i1];
    });
  }
}

/// @brief Matrix-vector multiplication (functional style): returns A * x
/// @tparam Matrix Matrix type (must be 2D MArray)
/// @tparam Vector Vector type (must be 1D MArray)
/// @param A Matrix (M x N)
/// @param x Input vector (length N)
/// @return Result vector y = A * x (length M)
template <typename Matrix, typename Vector>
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
