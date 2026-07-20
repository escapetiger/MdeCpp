// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: MdeCpp/functional/linear.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_LINEAR_H_
#define MDECPP_LINEAR_H_

#include "algebra/blas.h"
#include "functional/operator.h"

namespace mdecpp {

/// @brief Constant operator
///
/// Constant represents an operator that returns the same constant value
/// for all inputs: f(x) = c, where c is a constant vector in R^m.
///
/// @tparam T Floating point type (e.g., double, float)
template <FloatingPoint T>
class Constant : public Operator<Constant<T>> {
 public:
  using Self = Constant<T>;
  using Base = Operator<Self>;
  friend class Operator<Self>;

 public:
  /// @brief Constructor for constant operator
  ///
  /// Creates a constant operator f: R^n → R^m where f(x) = c for all x,
  /// and c = (value, value, ..., value).
  ///
  /// @param n_dims Number of input dimensions
  /// @param n_codims Number of output dimensions
  /// @param value Constant output value (default: 0)
  explicit Constant(int n_dims, int n_codims, T value = 0.)
      : Base(n_dims, n_codims), value_(value) {}

  /// @brief Destructor
  virtual ~Constant() = default;

  /// @brief Get the constant value
  T Value() const { return value_; }

  /// @brief Set the constant value
  void SetValue(T value) { value_ = value; }

  /// @brief Check if operator has analytical derivative
  bool HasDerivative() const override { return true; }

  /// @brief Check if operator has analytical Jacobian
  bool HasJacobian() const override { return true; }

  /// @brief Check if operator has analytical Forward mode
  bool HasForward() const override { return true; }

  /// @brief Check if operator has analytical Backward mode
  bool HasBackward() const override { return true; }

 protected:
  /// @brief Implementation of constant operator evaluation
  ///
  /// Fills all output values with the constant value.
  ///
  /// @param X Input tensor (unused)
  /// @param Y Output tensor
  template <DenseTensorLike Input, DenseTensorLike Output>
  void EvalImpl(const Input& X, Output& Y) const {
    (void)X;  // Unused parameter
    Y.SetConstants(value_);
  }

  /// @brief Implementation of derivative for constant operator
  ///
  /// For a constant operator f(x) = c, all derivatives are zero.
  ///
  /// @param X Input tensor (unused)
  /// @param dY Output derivative tensor
  /// @param dim Dimension index (unused)
  template <DenseTensorLike Input, DenseTensorLike Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    (void)X;    // Unused parameter
    (void)dim;  // Unused parameter
    dY.SetZeros();
  }

  /// @brief Forward mode: Jv = 0 (Jacobian is zero)
  template <DenseTensorLike Input, DenseTensorLike Tangent, DenseTensorLike Output>
  void ForwardImpl(const Input& X, const Tangent& v, Output& Jv) const {
    (void)X;  // Unused parameter
    (void)v;  // Unused parameter
    Jv.SetZeros();
  }

  /// @brief Backward mode: J^T z = 0 (Jacobian is zero)
  template <DenseTensorLike Input, DenseTensorLike Adjoint, DenseTensorLike Output>
  void BackwardImpl(const Input& X, const Adjoint& z, Output& JTz) const {
    (void)X;  // Unused parameter
    (void)z;  // Unused parameter
    JTz.SetZeros();
  }

 private:
  T value_;  ///< The constant value
};

/// @brief Linear operator (pure linear transformation)
///
/// Linear represents a pure linear operator f(x) = Ax, where:
/// - A is an m × n matrix
/// - x is the input vector in R^n
///
/// @tparam T Floating point type (e.g., double, float)
template <FloatingPoint T>
class Linear : public Operator<Linear<T>> {
 public:
  using Self = Linear<T>;
  using Base = Operator<Self>;
  friend class Operator<Self>;

 public:
  /// @brief Constructor for linear operator
  ///
  /// Creates a linear operator f: R^n → R^m with A = 0 (zero matrix).
  ///
  /// @param n_dims Number of input dimensions (n)
  /// @param n_codims Number of output dimensions (m)
  explicit Linear(int n_dims, int n_codims)
      : Base(n_dims, n_codims), A_(n_codims, n_dims) {
    A_.SetZeros();
  }

  /// @brief Destructor
  virtual ~Linear() = default;

  /// @brief Set matrix A
  /// @param A Matrix A with shape (n_codims, n_dims)
  void SetA(const DMatrix<T>& A) { A_.CopyFrom(A); }

  /// @brief Get matrix A
  /// @return Reference to matrix A
  DMatrix<T>& GetA() { return A_; }
  const DMatrix<T>& GetA() const { return A_; }

  /// @brief Set to identity transform with optional scaling
  ///
  /// Sets A = scale * I for square matrices.
  /// For non-square matrices, sets A(i,i) = scale where valid.
  ///
  /// @param scale Scaling factor (default: 1)
  void SetIdentity(T scale = T(1)) {
    A_.SetIdentity();
    A_ *= scale;
  }

  /// @brief Check if operator has analytical derivative
  bool HasDerivative() const override { return true; }

  /// @brief Check if operator has analytical Jacobian
  bool HasJacobian() const override { return true; }

  /// @brief Check if operator has analytical Forward mode
  bool HasForward() const override { return true; }

  /// @brief Check if operator has analytical Backward mode
  bool HasBackward() const override { return true; }

 protected:
  /// @brief Implementation of linear operator evaluation
  ///
  /// Computes Y = A * X for all points (pure linear transformation).
  ///
  /// @param X Input tensor with shape (n_dims, batch_size)
  /// @param Y Output tensor with shape (n_codims, batch_size)
  template <DenseTensorLike Input, DenseTensorLike Output>
  void EvalImpl(const Input& X, Output& Y) const {
    // Y = A * X where A is (n_codims × n_dims), X is (n_dims × batch_size)
    // Result Y is (n_codims × batch_size)
    MatMul(A_, X, Y);
  }

  /// @brief Implementation of derivative for linear operator
  ///
  /// For a linear operator f(x) = Ax, ∂f_i/∂x_dim = A(i, dim).
  /// The derivative is constant (independent of x).
  ///
  /// @param X Input tensor (unused)
  /// @param dY Output derivative tensor
  /// @param dim Dimension index
  template <DenseTensorLike Input, DenseTensorLike Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    (void)X;  // Unused parameter
    dY = A_.Slice(1, dim);
  }

  /// @brief Forward mode: Jv = Av
  template <DenseTensorLike Input, DenseTensorLike Tangent, DenseTensorLike Output>
  void ForwardImpl(const Input& X, const Tangent& v, Output& Jv) const {
    (void)X;            // Unused for linear operator
    MatMul(A_, v, Jv);  // Jv = A * v
  }

  /// @brief Backward mode: J^T z = A^T z
  template <DenseTensorLike Input, DenseTensorLike Adjoint, DenseTensorLike Output>
  void BackwardImpl(const Input& X, const Adjoint& z, Output& JTz) const {
    (void)X;                         // Unused for linear operator
    MatMul(A_.Transpose(), z, JTz);  // JTz = A^T * z
  }

 private:
  DMatrix<T> A_;  ///< Linear transformation matrix (n_codims × n_dims)
};

/// @brief Affine operator (linear transformation with translation)
///
/// Affine represents an affine operator f(x) = Ax + b, where:
/// - A is an m × n matrix
/// - b is a translation/bias vector in R^m
/// - x is the input vector in R^n
///
/// @tparam T Floating point type (e.g., double, float)
template <FloatingPoint T>
class Affine : public Operator<Affine<T>> {
 public:
  using Self = Affine<T>;
  using Base = Operator<Self>;
  friend class Operator<Self>;

 public:
  /// @brief Constructor for affine operator
  ///
  /// @param n_dims Number of input dimensions (n)
  /// @param n_codims Number of output dimensions (m)
  ///
  /// Creates an affine operator f: R^n → R^m with A = 0 and b = 0.
  explicit Affine(int n_dims, int n_codims)
      : Base(n_dims, n_codims), A_(n_codims, n_dims), b_(n_codims) {
    A_.SetZeros();
    b_.SetZeros();
  }

  /// @brief Destructor
  virtual ~Affine() = default;

  /// @brief Set matrix A
  void SetA(const DMatrix<T>& A) { A_.CopyFrom(A); }

  /// @brief Get matrix A
  DMatrix<T>& GetA() { return A_; }
  const DMatrix<T>& GetA() const { return A_; }

  /// @brief Set bias vector b
  void SetB(const DVector<T>& b) { b_.CopyFrom(b); }

  /// @brief Get bias vector b
  DVector<T>& GetB() { return b_; }
  const DVector<T>& GetB() const { return b_; }

  /// @brief Set to identity transform with optional scaling and translation
  void SetIdentity(T scale = T(1), T translation = T(0)) {
    A_.SetIdentity();
    A_ *= scale;
    b_.SetConstants(translation);
  }

  /// @brief Check if operator has analytical derivative
  bool HasDerivative() const override { return true; }

  /// @brief Check if operator has analytical Jacobian
  bool HasJacobian() const override { return true; }

  /// @brief Check if operator has analytical Forward mode
  bool HasForward() const override { return true; }

  /// @brief Check if operator has analytical Backward mode
  bool HasBackward() const override { return true; }

 protected:
  /// @brief Implementation of affine operator evaluation
  template <DenseTensorLike Input, DenseTensorLike Output>
  void EvalImpl(const Input& X, Output& Y) const {
    // Y = A * X + b
    MatMul(A_, X, Y);
    Y += b_;
  }

  /// @brief Implementation of derivative for affine operator
  template <DenseTensorLike Input, DenseTensorLike Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    (void)X;  // Unused parameter

    // Extract column dim from A: A[:,dim]
    // For column-major layout, Slice(1, dim) gives the dim-th column
    auto A_col = A_.Slice(1, dim);

    // Broadcast assignment: dY = A_col (broadcasts vector to all columns)
    // ∂f_i/∂x_dim = A(i, dim) for all points (bias doesn't affect derivative)
    dY = A_col;
  }

  /// @brief Forward mode: Jv = Av (bias doesn't affect Jacobian)
  template <DenseTensorLike Input, DenseTensorLike Tangent, DenseTensorLike Output>
  void ForwardImpl(const Input& X, const Tangent& v, Output& Jv) const {
    (void)X;            // Unused parameter
    MatMul(A_, v, Jv);  // Jv = A * v
  }

  /// @brief Backward mode: J^T z = A^T z (bias doesn't affect Jacobian)
  template <DenseTensorLike Input, DenseTensorLike Adjoint, DenseTensorLike Output>
  void BackwardImpl(const Input& X, const Adjoint& z, Output& JTz) const {
    (void)X;                         // Unused parameter
    MatMul(A_.Transpose(), z, JTz);  // JTz = A^T * z
  }

 private:
  DMatrix<T> A_;  ///< Linear transformation matrix (n_codims × n_dims)
  DVector<T> b_;  ///< Translation/bias vector (n_codims)
};

}  // namespace mdecpp

#endif  // MDECPP_LINEAR_H_
