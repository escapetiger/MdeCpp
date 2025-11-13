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

#include "./mfunction.h"

namespace mdecpp {

/// @brief Constant function
///
/// Constant represents a function that returns the same constant value
/// for all inputs: f(x) = c, where c is a constant vector in R^m.
///
/// @tparam T Numeric type (e.g., double, float)
template <typename T>
class Constant : public MFunction<T> {
 public:
  /// @brief Constructor for constant function
  ///
  /// @param n_dims Number of input dimensions
  /// @param n_codims Number of output dimensions
  /// @param value Constant output value (default: 0)
  ///
  /// Creates a constant function f: R^n → R^m where f(x) = c for all x,
  /// and c = (value, value, ..., value).
  explicit Constant(int n_dims, int n_codims, T value = static_cast<T>(0))
      : MFunction<T>(n_dims, n_codims), value_(value) {}

  /// @brief Destructor
  virtual ~Constant() = default;

  /// @brief Get the constant value
  T Value() const { return value_; }

  /// @brief Set the constant value
  void SetValue(T value) { value_ = value; }

  /// @brief Check if function has analytical Jacobian
  bool HasJacobian() const override { return true; }

 protected:
  /// @brief Implementation of constant function evaluation
  ///
  /// @param X Input tensor (unused)
  /// @param Y Output tensor
  ///
  /// Fills all output values with the constant value.
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> EvalImpl(
      const Input& X, Output& Y) const {
    (void)X;  // Unused parameter
    const int total_size = Y.GetSize();
    T* Y_data = Y.Write();
    for (int i = 0; i < total_size; ++i) {
      Y_data[i] = value_;
    }
  }

  /// @brief Implementation of derivative for constant function
  ///
  /// @param X Input tensor (unused)
  /// @param dY Output derivative tensor
  /// @param dim Dimension index (unused)
  ///
  /// For a constant function f(x) = c, all derivatives are zero.
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> DiffImpl(
      const Input& X, Output& dY, int dim) const {
    (void)X;    // Unused parameter
    (void)dim;  // Unused parameter
    const int total_size = dY.GetSize();
    T* dY_data = dY.Write();
    for (int i = 0; i < total_size; ++i) {
      dY_data[i] = static_cast<T>(0);
    }
  }

 private:
  T value_;  ///< The constant value
};

/// @brief Linear function (pure linear transformation)
///
/// Linear represents a pure linear function f(x) = Ax, where:
/// - A is an m × n matrix
/// - x is the input vector in R^n
///
/// @tparam T Numeric type (e.g., double, float)
template <typename T>
class Linear : public MFunction<T> {
 public:
  /// @brief Constructor for linear function
  ///
  /// @param n_dims Number of input dimensions (n)
  /// @param n_codims Number of output dimensions (m)
  ///
  /// Creates a linear function f: R^n → R^m with A = 0 (zero matrix).
  explicit Linear(int n_dims, int n_codims)
      : MFunction<T>(n_dims, n_codims), A_(n_codims, n_dims) {
    // Initialize to zero
    T* A_data = A_.Write();
    const int total_size = n_codims * n_dims;
    for (int i = 0; i < total_size; ++i) {
      A_data[i] = static_cast<T>(0);
    }
  }

  /// @brief Destructor
  virtual ~Linear() = default;

  /// @brief Set matrix element A(i, j)
  ///
  /// @param i Row index (0 to n_codims - 1)
  /// @param j Column index (0 to n_dims - 1)
  /// @param value Value to set
  ///
  /// Note: A is stored in column-major order
  void SetA(int i, int j, T value) {
    T* A_data = A_.Write();
    A_data[i + j * this->n_codims_] = value;
  }

  /// @brief Get matrix element A(i, j)
  ///
  /// @param i Row index
  /// @param j Column index
  /// @return Matrix element value
  T GetA(int i, int j) const {
    const T* A_data = A_.Read();
    return A_data[i + j * this->n_codims_];
  }

  /// @brief Set to identity transform with optional scaling
  ///
  /// @param scale Scaling factor (default: 1)
  ///
  /// Sets A = scale * I for square matrices.
  /// For non-square matrices, sets A(i,i) = scale where valid.
  void SetIdentity(T scale = static_cast<T>(1)) {
    T* A_data = A_.Write();
    for (int j = 0; j < this->n_dims_; ++j) {
      for (int i = 0; i < this->n_codims_; ++i) {
        A_data[i + j * this->n_codims_] = (i == j) ? scale : static_cast<T>(0);
      }
    }
  }

  /// @brief Check if function has analytical derivative
  bool HasDerivative() const override { return true; }

  /// @brief Check if function has analytical Jacobian
  bool HasJacobian() const override { return true; }

 protected:
  /// @brief Implementation of linear function evaluation
  ///
  /// @param X Input tensor with shape (n_dims, batch_size)
  /// @param Y Output tensor with shape (n_codims, batch_size)
  ///
  /// Computes Y = A * X for all points (pure linear transformation).
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> EvalImpl(
      const Input& X, Output& Y) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read();
    const T* A_data = A_.Read();
    T* Y_data = Y.Write();

    // Y = A * X where A is (n_codims × n_dims), X is (n_dims × batch_size)
    for (int p = 0; p < batch_size; ++p) {
      for (int i = 0; i < this->n_codims_; ++i) {
        T sum = static_cast<T>(0);
        for (int j = 0; j < this->n_dims_; ++j) {
          sum +=
              A_data[i + j * this->n_codims_] * X_data[j + p * this->n_dims_];
        }
        Y_data[i + p * this->n_codims_] = sum;
      }
    }
  }

  /// @brief Implementation of derivative for linear function
  ///
  /// @param X Input tensor (unused)
  /// @param dY Output derivative tensor
  /// @param dim Dimension index
  ///
  /// For a linear function f(x) = Ax, ∂f_i/∂x_dim = A(i, dim).
  /// The derivative is constant (independent of x).
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> DiffImpl(
      const Input& X, Output& dY, int dim) const {
    (void)X;  // Unused parameter
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* A_data = A_.Read();
    T* dY_data = dY.Write();

    // ∂f_i/∂x_dim = A(i, dim) for all points
    for (int p = 0; p < batch_size; ++p) {
      for (int i = 0; i < this->n_codims_; ++i) {
        dY_data[i + p * this->n_codims_] = A_data[i + dim * this->n_codims_];
      }
    }
  }

 private:
  DMatrix<T> A_;  ///< Linear transformation matrix (n_codims × n_dims)
};

/// @brief Affine function (linear transformation with translation)
///
/// Affine represents an affine function f(x) = Ax + b, where:
/// - A is an m × n matrix
/// - b is a translation/bias vector in R^m
/// - x is the input vector in R^n
///
/// @tparam T Numeric type (e.g., double, float)
template <typename T>
class Affine : public MFunction<T> {
 public:
  /// @brief Constructor for affine function
  ///
  /// @param n_dims Number of input dimensions (n)
  /// @param n_codims Number of output dimensions (m)
  ///
  /// Creates an affine function f: R^n → R^m with A = 0 and b = 0.
  explicit Affine(int n_dims, int n_codims)
      : MFunction<T>(n_dims, n_codims), A_(n_codims, n_dims), b_(n_codims) {
    // Initialize to zero
    T* A_data = A_.Write();
    T* b_data = b_.Write();
    for (int i = 0; i < n_codims * n_dims; ++i) {
      A_data[i] = static_cast<T>(0);
    }
    for (int i = 0; i < n_codims; ++i) {
      b_data[i] = static_cast<T>(0);
    }
  }

  /// @brief Destructor
  virtual ~Affine() = default;

  /// @brief Set matrix element A(i, j)
  ///
  /// @param i Row index (0 to n_codims - 1)
  /// @param j Column index (0 to n_dims - 1)
  /// @param value Value to set
  void SetA(int i, int j, T value) {
    T* A_data = A_.Write();
    A_data[i + j * this->n_codims_] = value;
  }

  /// @brief Get matrix element A(i, j)
  ///
  /// @param i Row index
  /// @param j Column index
  /// @return Matrix element value
  T GetA(int i, int j) const {
    const T* A_data = A_.Read();
    return A_data[i + j * this->n_codims_];
  }

  /// @brief Set bias element b[i]
  ///
  /// @param i Index (0 to n_codims - 1)
  /// @param value Value to set
  void SetB(int i, T value) {
    T* b_data = b_.Write();
    b_data[i] = value;
  }

  /// @brief Get bias element b[i]
  ///
  /// @param i Index
  /// @return Bias element value
  T GetB(int i) const {
    const T* b_data = b_.Read();
    return b_data[i];
  }

  /// @brief Set to identity transform with optional scaling and translation
  ///
  /// @param scale Scaling factor for A (default: 1)
  /// @param translation Translation for b (default: 0)
  ///
  /// Sets A = scale * I and b = translation * ones.
  /// For non-square matrices, sets A(i,i) = scale where valid.
  void SetIdentity(T scale = static_cast<T>(1),
                   T translation = static_cast<T>(0)) {
    T* A_data = A_.Write();
    T* b_data = b_.Write();
    for (int j = 0; j < this->n_dims_; ++j) {
      for (int i = 0; i < this->n_codims_; ++i) {
        A_data[i + j * this->n_codims_] = (i == j) ? scale : static_cast<T>(0);
      }
    }
    for (int i = 0; i < this->n_codims_; ++i) {
      b_data[i] = translation;
    }
  }

  /// @brief Check if function has analytical derivative
  bool HasDerivative() const override { return true; }

  /// @brief Check if function has analytical Jacobian
  bool HasJacobian() const override { return true; }

 protected:
  /// @brief Implementation of affine function evaluation
  ///
  /// @param X Input tensor with shape (n_dims, batch_size)
  /// @param Y Output tensor with shape (n_codims, batch_size)
  ///
  /// Computes Y = A * X + b for all points.
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> EvalImpl(
      const Input& X, Output& Y) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read();
    const T* A_data = A_.Read();
    const T* b_data = b_.Read();
    T* Y_data = Y.Write();

    // Y = A * X + b
    for (int p = 0; p < batch_size; ++p) {
      for (int i = 0; i < this->n_codims_; ++i) {
        T sum = b_data[i];
        for (int j = 0; j < this->n_dims_; ++j) {
          sum +=
              A_data[i + j * this->n_codims_] * X_data[j + p * this->n_dims_];
        }
        Y_data[i + p * this->n_codims_] = sum;
      }
    }
  }

  /// @brief Implementation of derivative for affine function
  ///
  /// @param X Input tensor (unused)
  /// @param dY Output derivative tensor
  /// @param dim Dimension index
  ///
  /// For an affine function f(x) = Ax + b, ∂f_i/∂x_dim = A(i, dim).
  /// The Jacobian is constant (independent of x), same as linear function.
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> DiffImpl(
      const Input& X, Output& dY, int dim) const {
    (void)X;  // Unused parameter
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* A_data = A_.Read();
    T* dY_data = dY.Write();

    // ∂f_i/∂x_dim = A(i, dim) for all points
    for (int p = 0; p < batch_size; ++p) {
      for (int i = 0; i < this->n_codims_; ++i) {
        dY_data[i + p * this->n_codims_] = A_data[i + dim * this->n_codims_];
      }
    }
  }

 private:
  DMatrix<T> A_;  ///< Linear transformation matrix (n_codims × n_dims)
  DVector<T> b_;  ///< Translation/bias vector (n_codims)
};

}  // namespace mdecpp

#endif  // MDECPP_LINEAR_H_
