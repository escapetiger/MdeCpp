// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: algebra/expr.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_EXPR_H_
#define MDECPP_EXPR_H_

/// @file expr.h
/// @brief Expression template system for lazy evaluation of tensor operations
///
/// This module implements a lightweight expression template system that
/// eliminates temporary allocations for compound tensor expressions. Instead
/// of eagerly evaluating each operation, expressions build an abstract syntax
/// tree (AST) that is evaluated only when assigned to a destination tensor.
///
/// @par Benefits:
/// - Zero temporaries for compound expressions like `a + b * c - d`
/// - Single-pass evaluation with automatic loop fusion
/// - Type-safe expression building at compile-time
/// - Compatible with heterogeneous computing (CPU/GPU)
/// - Memory-efficient for large tensor operations
///
/// @par Design:
/// - Expression types hold references (no ownership, lightweight)
/// - Evaluation is deferred until assignment (`operator=`)
/// - Supports arbitrary expression depth (limited only by compiler)
/// - GPU kernels fuse entire expression into single kernel launch
///
/// @par Usage Examples:
/// @code
/// using namespace mdecpp;
///
/// VectorXr a(1000), b(1000), c(1000), d(1000);
/// a = 1.0; b = 2.0; c = 3.0;
///
/// // Traditional: Creates 2 temporaries
/// // VectorXr temp1 = b * c;      // temporary 1
/// // VectorXr temp2 = a + temp1;  // temporary 2
/// // d = temp2 - 1.0;             // temporary 3
///
/// // Expression template: Zero temporaries, single loop
/// d = a + b * c - 1.0;  // Single-pass evaluation
///
/// // Works with any complexity
/// d = 2.0 * a + (b - c) / (a + 1.0);  // Still zero temps
///
/// // Explicit evaluation with Eval() member function
/// VectorXr e = (a + b * c).Eval();  // Creates new tensor
///
/// // In-place evaluation with <<= operator
/// VectorXr f(1000);
/// f <<= a + b * c;  // Evaluates into existing f
/// @endcode
///
/// @par Performance Notes:
/// - Expression building is zero-cost (happens at compile-time)
/// - Loop fusion improves cache locality and reduces memory traffic
/// - GPU kernels benefit from reduced kernel launch overhead
/// - Best for element-wise operations; use specialized routines for BLAS
///
/// @see algops.h for eager evaluation functions
/// @see marray.h for underlying tensor type

#include <type_traits>
#include <utility>

#include "generic/typedefs.h"
#include "generic/concepts.h"
#include "generic/forall.h"
#include "generic/marray.h"
#include "generic/operators.h"

namespace mdecpp {

// ============================================================================
// Base Expression Class (CRTP)
// ============================================================================

/// @brief Base class for all expression templates using CRTP
/// @tparam E Derived expression type
///
/// Provides the common interface for all expressions. The derived type E
/// must implement:
/// - `operator[](int i) const` - element access
/// - `GetSize() const` - total number of elements
/// - `UseDevice() const` - whether to use GPU
template <typename E>
class Expr {
 public:
  /// @brief Access element at linear index
  /// @param i Linear index
  /// @return Value at index i
  MDECPP_HOST_DEVICE inline auto operator[](int i) const {
    return static_cast<const E&>(*this)[i];
  }

  /// @brief Get total number of elements
  /// @return Size of expression
  inline int GetSize() const { return static_cast<const E&>(*this).GetSize(); }

  /// @brief Check if expression should use device execution
  /// @return True if GPU execution requested
  inline bool UseDevice() const {
    return static_cast<const E&>(*this).UseDevice();
  }

  /// @brief Cast to derived type
  /// @return Reference to derived expression
  inline const E& self() const { return static_cast<const E&>(*this); }

  /// @brief Evaluate expression into a new MArray
  /// @return New MArray containing evaluated result
  ///
  /// @par Usage:
  /// @code
  /// VectorXr a(10), b(10);
  /// a = 1.0; b = 2.0;
  /// VectorXr c = (a + b * 2.0).Eval();  // Member function style
  /// @endcode
  inline auto Eval() const {
    using ValueType = typename E::ValueType;
    const E& derived = self();
    const int N = derived.GetSize();
    const bool use_dev = derived.UseDevice();
    MArray<ValueType, MShape<-1>> result(N);
    result.UseDevice(use_dev);
    ValueType* dest_data = result.ReadWrite(use_dev);
    MDECPP_FORALL_SWITCH(use_dev, i, N, dest_data[i] = derived[i];);
    return result;
  }

  template <TensorLike Dest>
  inline void EvalTo(Dest& dest) const {
    using ValueType = typename E::ValueType;
    const E& derived = self();
    const int N = derived.GetSize();
    const bool use_dev = dest.UseDevice();
    ValueType* dest_data = dest.ReadWrite(use_dev);
    MDECPP_FORALL_SWITCH(use_dev, i, N, dest_data[i] = derived[i];);
  }

  /// @brief In-place evaluation operator (friend function)
  /// @tparam Dest Destination tensor type
  /// @param dest Destination tensor
  /// @param expr Expression to evaluate
  /// @return Reference to destination tensor
  ///
  /// @par Usage:
  /// @code
  /// VectorXr a(10), b(10), c(10);
  /// a = 1.0; b = 2.0;
  /// c <<= a + b * 2.0;  // In-place evaluation
  /// @endcode
  template <TensorLike Dest>
  friend inline Dest& operator<<=(Dest& dest, const Expr<E>& expr) {
    MDECPP_ASSERT(expr.GetSize() == dest.GetSize(),
                  "expression and destination size mismatch");
    expr.self().EvalTo(dest);
    return dest;
  }
};

// ============================================================================
// Terminal Expressions - Tensors and Scalars
// ============================================================================

/// @brief Tensor reference expression (wraps MTensor)
/// @tparam Tensor MTensor type
///
/// @note This class stores ONLY a pointer to the tensor data, not a reference
/// to the tensor itself. This ensures safe copying when stored in BinaryExpr.
/// The data pointer remains valid as long as the original tensor is alive.
template <TensorLike Tensor>
class TensorExpr : public Expr<TensorExpr<Tensor>> {
 public:
  using ValueType = typename Tensor::ValueType;

  /// @brief Construct from tensor reference
  /// @param tensor Tensor to wrap
  explicit TensorExpr(const Tensor& tensor)
      : data_(tensor.Read(false)),
        size_(tensor.GetSize()),
        use_dev_(tensor.UseDevice()) {}

  /// @brief Access element at linear index
  MDECPP_HOST_DEVICE inline ValueType operator[](int i) const {
    return data_[i];
  }

  /// @brief Get total size
  inline int GetSize() const { return size_; }

  /// @brief Check device usage
  inline bool UseDevice() const { return use_dev_; }

 private:
  const ValueType* data_;  // Data pointer from tensor
  int size_;               // Tensor size
  bool use_dev_;           // Device usage flag
};

/// @brief Scalar expression (broadcasts scalar to all elements)
/// @tparam T Scalar type
template <ScalarLike T>
class ScalarExpr : public Expr<ScalarExpr<T>> {
 public:
  using ValueType = T;

  /// @brief Construct from scalar value
  /// @param val Scalar value
  /// @param size Number of elements to broadcast to
  /// @param use_dev Whether to use GPU
  ScalarExpr(T val, int size, bool use_dev = false)
      : val_(val), size_(size), use_dev_(use_dev) {}

  /// @brief Access element (always returns same scalar)
  MDECPP_HOST_DEVICE inline T operator[](int i) const {
    (void)i;  // Suppress unused warning
    return val_;
  }

  /// @brief Get size
  inline int GetSize() const { return size_; }

  /// @brief Check device usage
  inline bool UseDevice() const { return use_dev_; }

 private:
  T val_;
  int size_;
  bool use_dev_;
};

// ============================================================================
// Binary Expressions
// ============================================================================

/// @brief Binary operation expression
/// @tparam Lhs Left-hand side expression type
/// @tparam Rhs Right-hand side expression type
/// @tparam Op Binary operation functor
///
/// @note This class stores operands BY VALUE to avoid dangling references
/// when building compound expressions from temporaries. This ensures that
/// expressions like `(a + b) * c` work correctly, where `(a + b)` is a
/// temporary BinaryExpr that would otherwise be destroyed.
template <typename Lhs, typename Rhs, typename Op>
class BinaryExpr : public Expr<BinaryExpr<Lhs, Rhs, Op>> {
 public:
  using ValueType =
      decltype(std::declval<Op>()(std::declval<typename Lhs::ValueType>(),
                                  std::declval<typename Rhs::ValueType>()));

  /// @brief Construct binary expression
  /// @param lhs Left operand (copied/moved)
  /// @param rhs Right operand (copied/moved)
  BinaryExpr(const Expr<Lhs>& lhs, const Expr<Rhs>& rhs)
      : lhs_(lhs.self()), rhs_(rhs.self()), op_() {}

  /// @brief Access element at index
  MDECPP_HOST_DEVICE inline ValueType operator[](int i) const {
    return op_(lhs_[i], rhs_[i]);
  }

  /// @brief Get size (uses Lhs size)
  inline int GetSize() const { return lhs_.GetSize(); }

  /// @brief Check device usage (uses Lhs setting)
  inline bool UseDevice() const { return lhs_.UseDevice(); }

 private:
  Lhs lhs_;  // Store by value, not reference
  Rhs rhs_;  // Store by value, not reference
  Op op_;
};

// ============================================================================
// Unary Expressions
// ============================================================================

/// @brief Unary operation expression
/// @tparam E Operand expression type
/// @tparam Op Unary operation functor
///
/// @note This class stores operand BY VALUE to avoid dangling references
template <typename E, typename Op>
class UnaryExpr : public Expr<UnaryExpr<E, Op>> {
 public:
  using ValueType =
      decltype(std::declval<Op>()(std::declval<typename E::ValueType>()));

  /// @brief Construct unary expression
  /// @param expr Operand expression (copied/moved)
  explicit UnaryExpr(const Expr<E>& expr) : expr_(expr.self()), op_() {}

  /// @brief Access element at index
  MDECPP_HOST_DEVICE inline ValueType operator[](int i) const {
    return op_(expr_[i]);
  }

  /// @brief Get size
  inline int GetSize() const { return expr_.GetSize(); }

  /// @brief Check device usage
  inline bool UseDevice() const { return expr_.UseDevice(); }

 private:
  E expr_;  // Store by value, not reference
  Op op_;
};

// ============================================================================
// Expression Building - Operator Overloads
// ============================================================================
//
// Note: Operation functors (AddOp, SubOp, MulOp, DivOp, NegOp) are now
// defined in generic/operators.h to eliminate code duplication between
// mtensor.h and expr.h. See generic/operators.h for implementation.
// ============================================================================

/// @brief Addition: Expr + Expr
template <typename Lhs, typename Rhs>
inline auto operator+(const Expr<Lhs>& lhs, const Expr<Rhs>& rhs) {
  using T = typename Lhs::ValueType;
  return BinaryExpr<Lhs, Rhs, AddOp<T>>(lhs, rhs);
}

/// @brief Addition: Tensor + Expr
template <TensorLike Tensor, typename E>
inline auto operator+(const Tensor& tensor, const Expr<E>& expr) {
  return TensorExpr<Tensor>(tensor) + expr;
}

/// @brief Addition: Expr + Tensor
template <typename E, TensorLike Tensor>
inline auto operator+(const Expr<E>& expr, const Tensor& tensor) {
  return expr + TensorExpr<Tensor>(tensor);
}

/// @brief Addition: Expr + Scalar
template <typename E, ScalarLike T>
inline auto operator+(const Expr<E>& expr, T scalar) {
  return expr + ScalarExpr<T>(scalar, expr.GetSize(), expr.UseDevice());
}

/// @brief Addition: Scalar + Expr
template <ScalarLike T, typename E>
inline auto operator+(T scalar, const Expr<E>& expr) {
  return ScalarExpr<T>(scalar, expr.GetSize(), expr.UseDevice()) + expr;
}

/// @brief Subtraction: Expr - Expr
template <typename Lhs, typename Rhs>
inline auto operator-(const Expr<Lhs>& lhs, const Expr<Rhs>& rhs) {
  using T = typename Lhs::ValueType;
  return BinaryExpr<Lhs, Rhs, SubOp<T>>(lhs, rhs);
}

/// @brief Subtraction: Tensor - Expr
template <TensorLike Tensor, typename E>
inline auto operator-(const Tensor& tensor, const Expr<E>& expr) {
  return TensorExpr<Tensor>(tensor) - expr;
}

/// @brief Subtraction: Expr - Tensor
template <typename E, TensorLike Tensor>
inline auto operator-(const Expr<E>& expr, const Tensor& tensor) {
  return expr - TensorExpr<Tensor>(tensor);
}

/// @brief Subtraction: Expr - Scalar
template <typename E, ScalarLike T>
inline auto operator-(const Expr<E>& expr, T scalar) {
  return expr - ScalarExpr<T>(scalar, expr.GetSize(), expr.UseDevice());
}

/// @brief Subtraction: Scalar - Expr
template <ScalarLike T, typename E>
inline auto operator-(T scalar, const Expr<E>& expr) {
  return ScalarExpr<T>(scalar, expr.GetSize(), expr.UseDevice()) - expr;
}

/// @brief Multiplication: Expr * Expr
template <typename Lhs, typename Rhs>
inline auto operator*(const Expr<Lhs>& lhs, const Expr<Rhs>& rhs) {
  using T = typename Lhs::ValueType;
  return BinaryExpr<Lhs, Rhs, MulOp<T>>(lhs, rhs);
}

/// @brief Multiplication: Tensor * Expr
template <TensorLike Tensor, typename E>
inline auto operator*(const Tensor& tensor, const Expr<E>& expr) {
  return TensorExpr<Tensor>(tensor) * expr;
}

/// @brief Multiplication: Expr * Tensor
template <typename E, TensorLike Tensor>
inline auto operator*(const Expr<E>& expr, const Tensor& tensor) {
  return expr * TensorExpr<Tensor>(tensor);
}

/// @brief Multiplication: Expr * Scalar
template <typename E, ScalarLike T>
inline auto operator*(const Expr<E>& expr, T scalar) {
  return expr * ScalarExpr<T>(scalar, expr.GetSize(), expr.UseDevice());
}

/// @brief Multiplication: Scalar * Expr
template <ScalarLike T, typename E>
inline auto operator*(T scalar, const Expr<E>& expr) {
  return ScalarExpr<T>(scalar, expr.GetSize(), expr.UseDevice()) * expr;
}

/// @brief Division: Expr / Expr
template <typename Lhs, typename Rhs>
inline auto operator/(const Expr<Lhs>& lhs, const Expr<Rhs>& rhs) {
  using T = typename Lhs::ValueType;
  return BinaryExpr<Lhs, Rhs, DivOp<T>>(lhs, rhs);
}

/// @brief Division: Tensor / Expr
template <TensorLike Tensor, typename E>
inline auto operator/(const Tensor& tensor, const Expr<E>& expr) {
  return TensorExpr<Tensor>(tensor) / expr;
}

/// @brief Division: Expr / Tensor
template <typename E, TensorLike Tensor>
inline auto operator/(const Expr<E>& expr, const Tensor& tensor) {
  return expr / TensorExpr<Tensor>(tensor);
}

/// @brief Division: Expr / Scalar
template <typename E, ScalarLike T>
inline auto operator/(const Expr<E>& expr, T scalar) {
  return expr / ScalarExpr<T>(scalar, expr.GetSize(), expr.UseDevice());
}

/// @brief Division: Scalar / Expr
template <ScalarLike T, typename E>
inline auto operator/(T scalar, const Expr<E>& expr) {
  return ScalarExpr<T>(scalar, expr.GetSize(), expr.UseDevice()) / expr;
}

/// @brief Negation: -Expr
template <typename E>
inline auto operator-(const Expr<E>& expr) {
  using T = typename E::ValueType;
  return UnaryExpr<E, NegOp<T>>(expr);
}

// ============================================================================
// MArray Bridging Operators
// ============================================================================
//
// These operators bridge MArray (TensorLike types) to the expression template
// system by wrapping operands in TensorExpr. This enables lazy evaluation:
//   VectorXr c = a + b * 2.0;  // Zero temporaries!
//
// Without these, users would need to manually wrap: TensorExpr<T>(a) + ...
// ============================================================================

/// @brief Addition: Tensor + Tensor (lazy evaluation)
template <TensorLike Lhs, TensorLike Rhs>
inline auto operator+(const Lhs& lhs, const Rhs& rhs) {
  return TensorExpr<Lhs>(lhs) + TensorExpr<Rhs>(rhs);
}

/// @brief Addition: Tensor + Scalar (lazy evaluation)
template <TensorLike Tensor, ScalarLike Scalar>
inline auto operator+(const Tensor& tensor, Scalar scalar) {
  return TensorExpr<Tensor>(tensor) + scalar;
}

/// @brief Addition: Scalar + Tensor (lazy evaluation)
template <ScalarLike Scalar, TensorLike Tensor>
inline auto operator+(Scalar scalar, const Tensor& tensor) {
  return scalar + TensorExpr<Tensor>(tensor);
}

/// @brief Subtraction: Tensor - Tensor (lazy evaluation)
template <TensorLike Lhs, TensorLike Rhs>
inline auto operator-(const Lhs& lhs, const Rhs& rhs) {
  return TensorExpr<Lhs>(lhs) - TensorExpr<Rhs>(rhs);
}

/// @brief Subtraction: Tensor - Scalar (lazy evaluation)
template <TensorLike Tensor, ScalarLike Scalar>
inline auto operator-(const Tensor& tensor, Scalar scalar) {
  return TensorExpr<Tensor>(tensor) - scalar;
}

/// @brief Subtraction: Scalar - Tensor (lazy evaluation)
template <ScalarLike Scalar, TensorLike Tensor>
inline auto operator-(Scalar scalar, const Tensor& tensor) {
  return scalar - TensorExpr<Tensor>(tensor);
}

/// @brief Multiplication: Tensor * Tensor (lazy evaluation)
template <TensorLike Lhs, TensorLike Rhs>
inline auto operator*(const Lhs& lhs, const Rhs& rhs) {
  return TensorExpr<Lhs>(lhs) * TensorExpr<Rhs>(rhs);
}

/// @brief Multiplication: Tensor * Scalar (lazy evaluation)
template <TensorLike Tensor, ScalarLike Scalar>
inline auto operator*(const Tensor& tensor, Scalar scalar) {
  return TensorExpr<Tensor>(tensor) * scalar;
}

/// @brief Multiplication: Scalar * Tensor (lazy evaluation)
template <ScalarLike Scalar, TensorLike Tensor>
inline auto operator*(Scalar scalar, const Tensor& tensor) {
  return scalar * TensorExpr<Tensor>(tensor);
}

/// @brief Division: Tensor / Tensor (lazy evaluation)
template <TensorLike Lhs, TensorLike Rhs>
inline auto operator/(const Lhs& lhs, const Rhs& rhs) {
  return TensorExpr<Lhs>(lhs) / TensorExpr<Rhs>(rhs);
}

/// @brief Division: Tensor / Scalar (lazy evaluation)
template <TensorLike Tensor, ScalarLike Scalar>
inline auto operator/(const Tensor& tensor, Scalar scalar) {
  return TensorExpr<Tensor>(tensor) / scalar;
}

/// @brief Division: Scalar / Tensor (lazy evaluation)
template <ScalarLike Scalar, TensorLike Tensor>
inline auto operator/(Scalar scalar, const Tensor& tensor) {
  return scalar / TensorExpr<Tensor>(tensor);
}

/// @brief Unary negation: -Tensor (lazy evaluation)
template <TensorLike Tensor>
inline auto operator-(const Tensor& tensor) {
  return -TensorExpr<Tensor>(tensor);
}

}  // namespace mdecpp

#endif  // MDECPP_EXPR_H_
