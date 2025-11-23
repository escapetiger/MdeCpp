// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: algebra/blas.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_BLAS_H_
#define MDECPP_BLAS_H_

/// @file blas.h
/// @brief NumPy-style tensor operations for arbitrary-dimensional arrays
///
/// This module provides comprehensive tensor operations following NumPy's
/// design philosophy, supporting both DenseMArray and SparseMArray with
/// arbitrary dimensions.
///
/// @par Operation Categories:
/// 1. **Basic Math Operations**: Abs, Sqrt, Square, Cbrt, Reciprocal, Sign,
/// Negative
/// 2. **Exponential & Logarithmic**: Exp, Exp2, Expm1, Log, Log2, Log10,
/// Log1p
/// 3. **Trigonometric Functions**: Sin, Cos, Tan, Asin, Acos, Atan, Atan2
/// 4. **Hyperbolic Functions**: Sinh, Cosh, Tanh
/// 5. **Rounding Functions**: Floor, Ceil, Round, Trunc
/// 6. **Special Functions**: Erf, Erfc, Tgamma, Lgamma, Fabs
/// 7. **Binary Arithmetic**: Max, Min, Pow, Mod, Remainder, Hypot, Clip
/// 8. **Logical Operations**: LogicalNot, LogicalAnd, LogicalOr, LogicalXor
/// 9. **Comparison Operations**: Greater, GreaterEqual, Less, LessEqual,
/// Equal, NotEqual
/// 10. **Testing Functions**: IsNan, IsInf, IsFinite
/// 11. **Linear Algebra**: Dot, MatMul, Outer
/// 12. **Tensor Contractions**: TensorDot, Einsum, Kron, Cross
///
/// @par Design Principles:
/// - All operations work with arbitrary-dimensional tensors where applicable
/// - Support both CPU and GPU execution via MDECPP_FORALL_SWITCH
/// - Consistent API across dense and sparse arrays
/// - Efficient in-place operations
/// - Reduction operations (Sum, Mean, Norm, etc.) are member functions in
/// DenseMArray/SparseMArray
///
/// @par Usage Examples:
/// @code
/// using namespace mdecpp;
///
/// // Element-wise operations
/// VectorXr x(100), y(100);
/// x = 2.0;
/// Sqrt(x, y);  // y = sqrt(x)
///
/// // Matrix multiplication
/// MatrixXr A(3, 4), B(4, 5), C(3, 5);
/// MatMul(A, B, C);  // C = A @ B
///
/// // Dot product
/// VectorXr a(10), b(10);
/// real_t result = Dot(a, b);
///
/// // Tensor contraction
/// MatrixXr X(10, 20), Y(20, 30), Z(10, 30);
/// UArray<int> axes_x({1}), axes_y({0});
/// TensorDot(X, Y, axes_x, axes_y, Z);  // Contract axis 1 of X with axis 0
/// of Y
/// @endcode

#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#include "generic/array/dsmarray.h"
#include "generic/array/expr.h"
#include "generic/device/forall.h"
#include "generic/core/numeric.h"
#include "generic/array/spmarray.h"

namespace mdecpp {

// ============================================================================
// Category 1: Basic Math Operations
// ============================================================================

/// @brief Element-wise absolute value
template <TensorLike Tensor>
inline void Abs(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::abs(xdata[i]););
}

/// @brief Element-wise square root
template <TensorLike Tensor>
inline void Sqrt(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::sqrt(xdata[i]););
}

/// @brief Element-wise square function
template <TensorLike Tensor>
inline void Square(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, {
    const T val = xdata[i];
    ydata[i] = val * val;
  });
}

/// @brief Element-wise cube root function
template <TensorLike Tensor>
inline void Cbrt(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::cbrt(xdata[i]););
}

/// @brief Element-wise reciprocal function (1/x)
template <TensorLike Tensor>
inline void Reciprocal(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = T(1) / xdata[i];);
}

/// @brief Element-wise sign function (-1, 0, or 1)
template <TensorLike Tensor>
inline void Sign(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, {
    const T val = xdata[i];
    ydata[i] = (val > T(0)) ? T(1) : ((val < T(0)) ? T(-1) : T(0));
  });
}

/// @brief Element-wise negative (unary minus)
template <TensorLike Tensor>
inline void Negative(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = -xdata[i];);
}

/// @brief Element-wise absolute value (floating-point version)
template <TensorLike Tensor>
inline void Fabs(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::fabs(xdata[i]););
}

// ============================================================================
// Category 2: Exponential & Logarithmic Functions
// ============================================================================

/// @brief Element-wise exponential function
template <TensorLike Tensor>
inline void Exp(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::exp(xdata[i]););
}

/// @brief Element-wise base-2 exponential (2^x)
template <TensorLike Tensor>
inline void Exp2(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::exp2(xdata[i]););
}

/// @brief Element-wise exp(x) - 1 (accurate for small x)
template <TensorLike Tensor>
inline void Expm1(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::expm1(xdata[i]););
}

/// @brief Element-wise natural logarithm
template <TensorLike Tensor>
inline void Log(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::log(xdata[i]););
}

/// @brief Element-wise base-2 logarithm
template <TensorLike Tensor>
inline void Log2(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::log2(xdata[i]););
}

/// @brief Element-wise base-10 logarithm
template <TensorLike Tensor>
inline void Log10(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::log10(xdata[i]););
}

/// @brief Element-wise log(1 + x) (accurate for small x)
template <TensorLike Tensor>
inline void Log1p(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::log1p(xdata[i]););
}

// ============================================================================
// Category 3: Trigonometric Functions
// ============================================================================

/// @brief Element-wise sine function
template <TensorLike Tensor>
inline void Sin(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::sin(xdata[i]););
}

/// @brief Element-wise cosine function
template <TensorLike Tensor>
inline void Cos(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::cos(xdata[i]););
}

/// @brief Element-wise tangent function
template <TensorLike Tensor>
inline void Tan(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::tan(xdata[i]););
}

/// @brief Element-wise arc sine function
template <TensorLike Tensor>
inline void Asin(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::asin(xdata[i]););
}

/// @brief Element-wise arc cosine function
template <TensorLike Tensor>
inline void Acos(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::acos(xdata[i]););
}

/// @brief Element-wise arc tangent function
template <TensorLike Tensor>
inline void Atan(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::atan(xdata[i]););
}

/// @brief Element-wise arctangent of y/x (with correct quadrant)
template <TensorLike Tensor>
inline void Atan2(const Tensor& y, const Tensor& x, Tensor& z) {
  MDECPP_ASSERT(y.GetSize() == x.GetSize() && y.GetSize() == z.GetSize(),
                "tensor size mismatch");
  const int N = y.GetSize();
  using T = typename Tensor::ValueType;
  const T* ydata = y.Read();
  const T* xdata = x.Read();
  T* zdata = z.ReadWrite();
  const bool use_dev = y.UseDevice();
  z.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, zdata[i] = std::atan2(ydata[i], xdata[i]););
}

// ============================================================================
// Category 4: Hyperbolic Functions
// ============================================================================

/// @brief Element-wise hyperbolic sine function
template <TensorLike Tensor>
inline void Sinh(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::sinh(xdata[i]););
}

/// @brief Element-wise hyperbolic cosine function
template <TensorLike Tensor>
inline void Cosh(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::cosh(xdata[i]););
}

/// @brief Element-wise hyperbolic tangent function
template <TensorLike Tensor>
inline void Tanh(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::tanh(xdata[i]););
}

// ============================================================================
// Category 5: Rounding Functions
// ============================================================================

/// @brief Element-wise floor function
template <TensorLike Tensor>
inline void Floor(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::floor(xdata[i]););
}

/// @brief Element-wise ceiling function
template <TensorLike Tensor>
inline void Ceil(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::ceil(xdata[i]););
}

/// @brief Element-wise rounding to nearest integer
template <TensorLike Tensor>
inline void Round(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::round(xdata[i]););
}

/// @brief Element-wise truncation to integer
template <TensorLike Tensor>
inline void Trunc(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::trunc(xdata[i]););
}

// ============================================================================
// Category 6: Special Functions
// ============================================================================

/// @brief Element-wise error function
template <TensorLike Tensor>
inline void Erf(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::erf(xdata[i]););
}

/// @brief Element-wise complementary error function
template <TensorLike Tensor>
inline void Erfc(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::erfc(xdata[i]););
}

/// @brief Element-wise gamma function
template <TensorLike Tensor>
inline void Tgamma(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::tgamma(xdata[i]););
}

/// @brief Element-wise log-gamma function
template <TensorLike Tensor>
inline void Lgamma(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = std::lgamma(xdata[i]););
}

// ============================================================================
// Category 7: Binary Arithmetic Operations
// ============================================================================

/// @brief Element-wise maximum of two tensors
template <TensorLike Tensor>
inline void Max(const Tensor& a, const Tensor& b, Tensor& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize() && a.GetSize() == c.GetSize(),
                "tensor size mismatch");
  const int N = a.GetSize();
  using T = typename Tensor::ValueType;
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T* cdata = c.ReadWrite();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       cdata[i] = (adata[i] > bdata[i]) ? adata[i] : bdata[i];);
}

/// @brief Element-wise minimum of two tensors
template <TensorLike Tensor>
inline void Min(const Tensor& a, const Tensor& b, Tensor& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize() && a.GetSize() == c.GetSize(),
                "tensor size mismatch");
  const int N = a.GetSize();
  using T = typename Tensor::ValueType;
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T* cdata = c.ReadWrite();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       cdata[i] = (adata[i] < bdata[i]) ? adata[i] : bdata[i];);
}

/// @brief Element-wise power function
template <TensorLike Tensor>
inline void Pow(const Tensor& base, const Tensor& exp, Tensor& result) {
  MDECPP_ASSERT(base.GetSize() == exp.GetSize() &&
                    base.GetSize() == result.GetSize(),
                "tensor size mismatch");
  const int N = base.GetSize();
  using T = typename Tensor::ValueType;
  const T* base_data = base.Read();
  const T* exp_data = exp.Read();
  T* result_data = result.ReadWrite();
  const bool use_dev = base.UseDevice();
  result.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       result_data[i] = std::pow(base_data[i], exp_data[i]););
}

/// @brief Element-wise power with scalar exponent
template <TensorLike Tensor, typename T = typename Tensor::ValueType>
inline void Pow(const Tensor& base, const T& exp, Tensor& result) {
  MDECPP_ASSERT(base.GetSize() == result.GetSize(), "tensor size mismatch");
  const int N = base.GetSize();
  const T* base_data = base.Read();
  T* result_data = result.ReadWrite();
  const bool use_dev = base.UseDevice();
  result.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       result_data[i] = std::pow(base_data[i], exp););
}

/// @brief Element-wise modulo operation
template <TensorLike Tensor>
inline void Mod(const Tensor& a, const Tensor& b, Tensor& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize() && a.GetSize() == c.GetSize(),
                "tensor size mismatch");
  const int N = a.GetSize();
  using T = typename Tensor::ValueType;
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T* cdata = c.ReadWrite();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, cdata[i] = std::fmod(adata[i], bdata[i]););
}

/// @brief Element-wise remainder operation
template <TensorLike Tensor>
inline void Remainder(const Tensor& a, const Tensor& b, Tensor& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize() && a.GetSize() == c.GetSize(),
                "tensor size mismatch");
  const int N = a.GetSize();
  using T = typename Tensor::ValueType;
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T* cdata = c.ReadWrite();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, cdata[i] = std::remainder(adata[i], bdata[i]););
}

/// @brief Element-wise hypot: sqrt(x^2 + y^2)
template <TensorLike Tensor>
inline void Hypot(const Tensor& x, const Tensor& y, Tensor& z) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize() && x.GetSize() == z.GetSize(),
                "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  const T* ydata = y.Read();
  T* zdata = z.ReadWrite();
  const bool use_dev = x.UseDevice();
  z.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, zdata[i] = std::hypot(xdata[i], ydata[i]););
}

/// @brief Clip (limit) tensor values to a range [min_val, max_val]
template <TensorLike Tensor, typename T = typename Tensor::ValueType>
inline void Clip(const Tensor& x, const T& min_val, const T& max_val,
                 Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  MDECPP_ASSERT(min_val <= max_val, "min_val must be <= max_val");
  const int N = x.GetSize();
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, {
    const T val = xdata[i];
    ydata[i] = (val < min_val) ? min_val : ((val > max_val) ? max_val : val);
  });
}

// Note: Element-wise addition, subtraction, multiplication, and division
// are available via operator overloads (+, -, *, /) in the MObject base class.

// ============================================================================
// Category 8: Logical Operations
// ============================================================================

/// @brief Element-wise logical NOT
template <TensorLike Tensor>
inline void LogicalNot(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, ydata[i] = !xdata[i] ? T(1) : T(0););
}

/// @brief Element-wise logical AND
template <TensorLike Tensor>
inline void LogicalAnd(const Tensor& a, const Tensor& b, Tensor& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize() && a.GetSize() == c.GetSize(),
                "tensor size mismatch");
  const int N = a.GetSize();
  using T = typename Tensor::ValueType;
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T* cdata = c.ReadWrite();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       cdata[i] = (adata[i] && bdata[i]) ? T(1) : T(0););
}

/// @brief Element-wise logical OR
template <TensorLike Tensor>
inline void LogicalOr(const Tensor& a, const Tensor& b, Tensor& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize() && a.GetSize() == c.GetSize(),
                "tensor size mismatch");
  const int N = a.GetSize();
  using T = typename Tensor::ValueType;
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T* cdata = c.ReadWrite();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       cdata[i] = (adata[i] || bdata[i]) ? T(1) : T(0););
}

/// @brief Element-wise logical XOR
template <TensorLike Tensor>
inline void LogicalXor(const Tensor& a, const Tensor& b, Tensor& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize() && a.GetSize() == c.GetSize(),
                "tensor size mismatch");
  const int N = a.GetSize();
  using T = typename Tensor::ValueType;
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T* cdata = c.ReadWrite();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       cdata[i] = (static_cast<bool>(adata[i]) !=
                                   static_cast<bool>(bdata[i]))
                                      ? T(1)
                                      : T(0););
}

// ============================================================================
// Category 9: Comparison Operations
// ============================================================================

/// @brief Element-wise comparison: greater than
template <TensorLike Tensor>
inline void Greater(const Tensor& a, const Tensor& b, Tensor& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize() && a.GetSize() == c.GetSize(),
                "tensor size mismatch");
  const int N = a.GetSize();
  using T = typename Tensor::ValueType;
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T* cdata = c.ReadWrite();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       cdata[i] = (adata[i] > bdata[i]) ? T(1) : T(0););
}

/// @brief Element-wise comparison: greater than or equal
template <TensorLike Tensor>
inline void GreaterEqual(const Tensor& a, const Tensor& b, Tensor& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize() && a.GetSize() == c.GetSize(),
                "tensor size mismatch");
  const int N = a.GetSize();
  using T = typename Tensor::ValueType;
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T* cdata = c.ReadWrite();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       cdata[i] = (adata[i] >= bdata[i]) ? T(1) : T(0););
}

/// @brief Element-wise comparison: less than
template <TensorLike Tensor>
inline void Less(const Tensor& a, const Tensor& b, Tensor& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize() && a.GetSize() == c.GetSize(),
                "tensor size mismatch");
  const int N = a.GetSize();
  using T = typename Tensor::ValueType;
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T* cdata = c.ReadWrite();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       cdata[i] = (adata[i] < bdata[i]) ? T(1) : T(0););
}

/// @brief Element-wise comparison: less than or equal
template <TensorLike Tensor>
inline void LessEqual(const Tensor& a, const Tensor& b, Tensor& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize() && a.GetSize() == c.GetSize(),
                "tensor size mismatch");
  const int N = a.GetSize();
  using T = typename Tensor::ValueType;
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T* cdata = c.ReadWrite();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       cdata[i] = (adata[i] <= bdata[i]) ? T(1) : T(0););
}

/// @brief Element-wise comparison: equal
template <TensorLike Tensor>
inline void Equal(const Tensor& a, const Tensor& b, Tensor& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize() && a.GetSize() == c.GetSize(),
                "tensor size mismatch");
  const int N = a.GetSize();
  using T = typename Tensor::ValueType;
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T* cdata = c.ReadWrite();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       cdata[i] = (adata[i] == bdata[i]) ? T(1) : T(0););
}

/// @brief Element-wise comparison: not equal
template <TensorLike Tensor>
inline void NotEqual(const Tensor& a, const Tensor& b, Tensor& c) {
  MDECPP_ASSERT(a.GetSize() == b.GetSize() && a.GetSize() == c.GetSize(),
                "tensor size mismatch");
  const int N = a.GetSize();
  using T = typename Tensor::ValueType;
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T* cdata = c.ReadWrite();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       cdata[i] = (adata[i] != bdata[i]) ? T(1) : T(0););
}

// ============================================================================
// Category 10: Testing Functions
// ============================================================================

/// @brief Element-wise test for NaN
template <TensorLike Tensor>
inline void IsNan(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       ydata[i] = std::isnan(xdata[i]) ? T(1) : T(0););
}

/// @brief Element-wise test for infinity
template <TensorLike Tensor>
inline void IsInf(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       ydata[i] = std::isinf(xdata[i]) ? T(1) : T(0););
}

/// @brief Element-wise test for finite
template <TensorLike Tensor>
inline void IsFinite(const Tensor& x, Tensor& y) {
  MDECPP_ASSERT(x.GetSize() == y.GetSize(), "tensor size mismatch");
  const int N = x.GetSize();
  using T = typename Tensor::ValueType;
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = x.UseDevice();
  y.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N,
                       ydata[i] = std::isfinite(xdata[i]) ? T(1) : T(0););
}

// ============================================================================
// Category 11: Linear Algebra Operations
// ============================================================================

/// @brief Inner product / dot product (free function wrapper)
/// @param a First tensor (flattened for computation)
/// @param b Second tensor (flattened for computation)
/// @return Scalar result of inner product
///
/// @note For 1D tensors: standard dot product
/// @note For higher-D tensors: flattens both and computes dot product
/// @note Can also be called as a member function: a.Dot(b)
template <TensorLike Tensor, typename T = typename Tensor::ValueType>
inline T Dot(const Tensor& a, const Tensor& b) {
  return a.Dot(b);
}

/// @brief Matrix multiplication: C = A @ B
/// @param A Left matrix (M x K)
/// @param B Right matrix (K x N)
/// @param C Output matrix (M x N)
template <MatrixLike Matrix>
inline void MatMul(const Matrix& A, const Matrix& B, Matrix& C) {
  MDECPP_ASSERT(A.GetRank() == 2 && B.GetRank() == 2 && C.GetRank() == 2,
                "MatMul requires 2D matrices");

  const int M = A.GetExtent(0);
  const int K = A.GetExtent(1);
  const int N = B.GetExtent(1);

  MDECPP_ASSERT(B.GetExtent(0) == K, "matrix dimension mismatch");
  MDECPP_ASSERT(C.GetExtent(0) == M && C.GetExtent(1) == N,
                "output matrix has wrong dimensions");

  using T = typename Matrix::ValueType;
  const T* Adata = A.Read();
  const T* Bdata = B.Read();
  T* Cdata = C.ReadWrite();
  const bool use_dev = A.UseDevice();
  C.UseDevice(use_dev);

  // Initialize C to zero
  const int C_size = M * N;
  MDECPP_FORALL_SWITCH(use_dev, i, C_size, Cdata[i] = T(0););

  // Perform multiplication (layout-aware)
  const int total = M * N * K;
  if constexpr (std::is_same_v<DefaultLayout, LayoutLeft>) {
    // Column-major
    MDECPP_FORALL_SWITCH(use_dev, i, total, {
      const int i0 = i % M;        // row
      const int i1 = (i / M) % K;  // contraction index
      const int i2 = i / (M * K);  // column
      Cdata[i2 * M + i0] += Adata[i1 * M + i0] * Bdata[i2 * K + i1];
    });
  } else {
    // Row-major
    MDECPP_FORALL_SWITCH(use_dev, i, total, {
      const int i0 = i / (N * K);  // row
      const int i1 = (i / N) % K;  // contraction index
      const int i2 = i % N;        // column
      Cdata[i0 * N + i2] += Adata[i0 * K + i1] * Bdata[i1 * N + i2];
    });
  }
}

/// @brief Matrix-vector multiplication: y = A @ x
/// @param A Matrix (M x N)
/// @param x Vector (length N)
/// @param y Output vector (length M)
template <MatrixLike Matrix, VectorLike Vector>
inline void MatMul(const Matrix& A, const Vector& x, Vector& y) {
  MDECPP_ASSERT(A.GetRank() == 2, "A must be a 2D matrix");
  MDECPP_ASSERT(x.GetRank() == 1 && y.GetRank() == 1,
                "x and y must be 1D vectors");

  const int M = A.GetExtent(0);
  const int N = A.GetExtent(1);

  MDECPP_ASSERT(x.GetSize() == N, "vector dimension mismatch");
  MDECPP_ASSERT(y.GetSize() == M, "output vector has wrong dimension");

  using T = typename Matrix::ValueType;
  const T* Adata = A.Read();
  const T* xdata = x.Read();
  T* ydata = y.ReadWrite();
  const bool use_dev = A.UseDevice();
  y.UseDevice(use_dev);

  // Initialize y to zero
  MDECPP_FORALL_SWITCH(use_dev, i, M, ydata[i] = T(0););

  // Perform multiplication
  const int total = M * N;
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

/// @brief Outer product of two vectors: C[i,j] = a[i] * b[j]
/// @param a First vector (length M)
/// @param b Second vector (length N)
/// @param C Output matrix (M x N)
template <VectorLike Vector, MatrixLike Matrix>
inline void Outer(const Vector& a, const Vector& b, Matrix& C) {
  MDECPP_ASSERT(a.GetRank() == 1 && b.GetRank() == 1, "inputs must be vectors");
  MDECPP_ASSERT(C.GetRank() == 2, "output must be a matrix");

  const int M = a.GetSize();
  const int N = b.GetSize();

  MDECPP_ASSERT(C.GetExtent(0) == M && C.GetExtent(1) == N,
                "output matrix has wrong dimensions");

  using T = typename Vector::ValueType;
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T* Cdata = C.ReadWrite();
  const bool use_dev = a.UseDevice();
  C.UseDevice(use_dev);

  const int total = M * N;
  if constexpr (std::is_same_v<DefaultLayout, LayoutLeft>) {
    MDECPP_FORALL_SWITCH(use_dev, i, total, {
      const int i0 = i % M;
      const int i1 = i / M;
      Cdata[i1 * M + i0] = adata[i0] * bdata[i1];
    });
  } else {
    MDECPP_FORALL_SWITCH(use_dev, i, total, {
      const int i0 = i / N;
      const int i1 = i % N;
      Cdata[i0 * N + i1] = adata[i0] * bdata[i1];
    });
  }
}

// ============================================================================
// Category 12: Tensor Contraction Operations
// ============================================================================

/// @brief Tensor dot product over specified axes (generalized contraction)
/// @param A First tensor
/// @param B Second tensor
/// @param axes_a Axes to contract in tensor A
/// @param axes_b Axes to contract in tensor B
/// @param C Output tensor
///
/// @note This is a generalization of matrix multiplication to arbitrary
/// dimensions. Contracts specified axes between two tensors by summing over
/// matching indices.
///
/// @par Examples:
/// - TensorDot(A, B, {1}, {0}, C): Matrix multiplication (contract last axis
/// of A with first of B)
/// - TensorDot(A, B, {1,2}, {0,1}, C): Contract axes 1,2 of A with axes 0,1 of
/// B
///
/// @par Algorithm:
/// 1. Validate contraction axes have matching dimensions
/// 2. Compute output shape (free axes from A followed by free axes from B)
/// 3. Perform contraction via nested loops over all axes
///
/// @par Complexity:
/// O(product of all dimensions) - can be expensive for high-dimensional
/// tensors
template <TensorLike TensorA, TensorLike TensorB, TensorLike TensorC>
inline void TensorDot(const TensorA& A, const TensorB& B,
                      const UArray<int>& axes_a, const UArray<int>& axes_b,
                      TensorC& C) {
  // Validate axes
  MDECPP_ASSERT(axes_a.GetSize() == axes_b.GetSize(),
                "number of contraction axes must match");
  const int num_contract = axes_a.GetSize();
  const int rank_a = A.GetRank();
  const int rank_b = B.GetRank();

  // Validate contraction dimensions match
  const int* axes_a_data = axes_a.Read();
  const int* axes_b_data = axes_b.Read();
  for (int i = 0; i < num_contract; i++) {
    MDECPP_ASSERT(
        axes_a_data[i] >= 0 && axes_a_data[i] < rank_a,
        "contraction axis in A out of range");
    MDECPP_ASSERT(
        axes_b_data[i] >= 0 && axes_b_data[i] < rank_b,
        "contraction axis in B out of range");
    MDECPP_ASSERT(A.GetExtent(axes_a_data[i]) == B.GetExtent(axes_b_data[i]),
                  "contraction dimension mismatch");
  }

  // Compute output size and initialize to zero
  const int C_size = C.GetSize();
  using T = typename TensorC::ValueType;
  T* Cdata = C.ReadWrite();
  const bool use_dev = A.UseDevice();
  C.UseDevice(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, C_size, Cdata[i] = T(0););

  // Get input data
  const T* Adata = A.Read();
  const T* Bdata = B.Read();

  // Build free axis lists
  UArray<int> free_a(rank_a - num_contract);
  UArray<int> free_b(rank_b - num_contract);
  int* free_a_data = free_a.HostReadWrite();
  int* free_b_data = free_b.HostReadWrite();

  int free_a_idx = 0;
  for (int i = 0; i < rank_a; i++) {
    bool is_contracted = false;
    for (int j = 0; j < num_contract; j++) {
      if (i == axes_a_data[j]) {
        is_contracted = true;
        break;
      }
    }
    if (!is_contracted) {
      free_a_data[free_a_idx++] = i;
    }
  }

  int free_b_idx = 0;
  for (int i = 0; i < rank_b; i++) {
    bool is_contracted = false;
    for (int j = 0; j < num_contract; j++) {
      if (i == axes_b_data[j]) {
        is_contracted = true;
        break;
      }
    }
    if (!is_contracted) {
      free_b_data[free_b_idx++] = i;
    }
  }

  // Perform contraction (on host for simplicity)
  const int A_size = A.GetSize();
  const int B_size = B.GetSize();
  const int num_free_a = free_a.GetSize();
  const int num_free_b = free_b.GetSize();

  // For each element in output C
  for (int c_idx = 0; c_idx < C_size; c_idx++) {
    // Determine multi-index in C (column-major: first dimension varies fastest)
    UArray<int> c_multi(num_free_a + num_free_b);
    int* c_multi_data = c_multi.HostReadWrite();
    int temp = c_idx;
    for (int i = 0; i < num_free_a + num_free_b; i++) {
      int extent = (i < num_free_a) ? A.GetExtent(free_a_data[i])
                                    : B.GetExtent(free_b_data[i - num_free_a]);
      c_multi_data[i] = temp % extent;
      temp /= extent;
    }

    // Sum over contracted indices
    T sum = T(0);

    // Compute product of contracted dimensions
    int contract_size = 1;
    for (int i = 0; i < num_contract; i++) {
      contract_size *= A.GetExtent(axes_a_data[i]);
    }

    for (int k = 0; k < contract_size; k++) {
      // Build multi-index for contracted axes (column-major order)
      UArray<int> contract_multi(num_contract);
      int* contract_multi_data = contract_multi.HostReadWrite();
      int temp_k = k;
      for (int i = 0; i < num_contract; i++) {
        int extent = A.GetExtent(axes_a_data[i]);
        contract_multi_data[i] = temp_k % extent;
        temp_k /= extent;
      }

      // Build full multi-index for A
      UArray<int> a_multi(rank_a);
      int* a_multi_data = a_multi.HostReadWrite();
      for (int i = 0; i < num_free_a; i++) {
        a_multi_data[free_a_data[i]] = c_multi_data[i];
      }
      for (int i = 0; i < num_contract; i++) {
        a_multi_data[axes_a_data[i]] = contract_multi_data[i];
      }

      // Build full multi-index for B
      UArray<int> b_multi(rank_b);
      int* b_multi_data = b_multi.HostReadWrite();
      for (int i = 0; i < num_free_b; i++) {
        b_multi_data[free_b_data[i]] = c_multi_data[num_free_a + i];
      }
      for (int i = 0; i < num_contract; i++) {
        b_multi_data[axes_b_data[i]] = contract_multi_data[i];
      }

      // Convert multi-index to linear index (column-major / LayoutLeft)
      int a_idx = 0;
      int a_stride = 1;
      for (int i = 0; i < rank_a; i++) {
        a_idx += a_multi_data[i] * a_stride;
        a_stride *= A.GetExtent(i);
      }

      int b_idx = 0;
      int b_stride = 1;
      for (int i = 0; i < rank_b; i++) {
        b_idx += b_multi_data[i] * b_stride;
        b_stride *= B.GetExtent(i);
      }

      sum += Adata[a_idx] * Bdata[b_idx];
    }

    Cdata[c_idx] = sum;
  }
}

/// @brief Tensor product (Kronecker product) for 2D matrices
/// @param A First matrix (M_a x N_a)
/// @param B Second matrix (M_b x N_b)
/// @param C Output matrix (size: (M_a*M_b) x (N_a*N_b))
///
/// @note For matrices A (M_a x N_a) and B (M_b x N_b), computes:
/// C[i*M_b+k, j*N_b+l] = A[i,j] * B[k,l]
template <MatrixLike Matrix>
inline void Kron(const Matrix& A, const Matrix& B, Matrix& C) {
  MDECPP_ASSERT(A.GetRank() == 2 && B.GetRank() == 2 && C.GetRank() == 2,
                "Kron requires 2D matrices");

  const int Ma = A.GetExtent(0);
  const int Na = A.GetExtent(1);
  const int Mb = B.GetExtent(0);
  const int Nb = B.GetExtent(1);
  const int Mc = Ma * Mb;
  const int Nc = Na * Nb;

  MDECPP_ASSERT(C.GetExtent(0) == Mc && C.GetExtent(1) == Nc,
                "output matrix has wrong dimensions");

  using T = typename Matrix::ValueType;
  const T* Adata = A.Read();
  const T* Bdata = B.Read();
  T* Cdata = C.ReadWrite();
  const bool use_dev = A.UseDevice();
  C.UseDevice(use_dev);

  const int total = Mc * Nc;
  if constexpr (std::is_same_v<DefaultLayout, LayoutLeft>) {
    // Column-major layout
    MDECPP_FORALL_SWITCH(use_dev, idx, total, {
      const int i = idx % Mc;  // Row index in C
      const int j = idx / Mc;  // Column index in C
      const int ia = i / Mb;   // Row index in A
      const int ib = i % Mb;   // Row index in B
      const int ja = j / Nb;   // Column index in A
      const int jb = j % Nb;   // Column index in B
      Cdata[j * Mc + i] = Adata[ja * Ma + ia] * Bdata[jb * Mb + ib];
    });
  } else {
    // Row-major layout
    MDECPP_FORALL_SWITCH(use_dev, idx, total, {
      const int i = idx / Nc;  // Row index in C
      const int j = idx % Nc;  // Column index in C
      const int ia = i / Mb;   // Row index in A
      const int ib = i % Mb;   // Row index in B
      const int ja = j / Nb;   // Column index in A
      const int jb = j % Nb;   // Column index in B
      Cdata[i * Nc + j] = Adata[ia * Na + ja] * Bdata[ib * Nb + jb];
    });
  }
}

/// @brief Cross product for 3D vectors
/// @param a First vector (length 3)
/// @param b Second vector (length 3)
/// @param c Output vector (length 3)
///
/// @note Computes c = a × b using the standard cross product formula
template <VectorLike Vector>
inline void Cross(const Vector& a, const Vector& b, Vector& c) {
  MDECPP_ASSERT(a.GetSize() == 3 && b.GetSize() == 3 && c.GetSize() == 3,
                "Cross product requires 3D vectors");

  using T = typename Vector::ValueType;
  const T* adata = a.Read();
  const T* bdata = b.Read();
  T* cdata = c.ReadWrite();
  const bool use_dev = a.UseDevice();
  c.UseDevice(use_dev);

  // Cross product: c = a × b
  // c[0] = a[1]*b[2] - a[2]*b[1]
  // c[1] = a[2]*b[0] - a[0]*b[2]
  // c[2] = a[0]*b[1] - a[1]*b[0]

  T temp[3];
  temp[0] = adata[1] * bdata[2] - adata[2] * bdata[1];
  temp[1] = adata[2] * bdata[0] - adata[0] * bdata[2];
  temp[2] = adata[0] * bdata[1] - adata[1] * bdata[0];

  for (int i = 0; i < 3; i++) {
    cdata[i] = temp[i];
  }
}

}  // namespace mdecpp

#endif  // MDECPP_BLAS_H_
