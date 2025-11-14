// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: functional/operator.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_OPERATOR_H_
#define MDECPP_OPERATOR_H_

#include "generic/error.h"
#include "generic/marray.h"

namespace mdecpp {

/// @brief Base class for all operators from Euclidean space to Euclidean space
///
/// Operator represents a mathematical mapping from R^n to R^m. It provides
/// a unified interface for:
/// - Function evaluation: y = f(x)
/// - Partial derivatives: ∂f/∂x_dim
/// - Jacobian matrices: J = Df(x)
/// - Forward mode AD: Jv (Jacobian-vector product)
/// - Backward mode AD: J^T z (vector-Jacobian transpose product)
///
/// Uses CRTP (Curiously Recurring Template Pattern) to enable static
/// polymorphism for template member functions.
///
/// @tparam T Numeric type (e.g., double, float)
/// @tparam Derived The derived class type (for CRTP)
///
/// @par Design Philosophy
/// The evaluation interface is templated to accept any tensor-like type,
/// providing flexibility for different storage layouts and memory types.
/// The input tensor X has shape (n_dims, ...) and output tensor Y has
/// shape (n_codims, ...) where ... represents arbitrary batch dimensions.
///
/// @par Example Usage
/// @code
/// // Create an operator from R^3 to R^2
/// class MyOperator : public Operator<double, MyOperator> { ... };
/// MyOperator op(3, 2);
///
/// // Evaluate at multiple points (3 x 10 matrix -> 2 x 10 matrix)
/// DMatrix<double> X(3, 10);
/// DMatrix<double> Y(2, 10);
/// op.Eval(X, Y);
///
/// // Compute Jacobian (returns 2 x 3 x 10 tensor)
/// DTensor<double, 3> J(2, 3, 10);
/// op.Jacobian(X, J);
///
/// // Forward mode: Jv
/// DMatrix<double> v(3, 10);  // Tangent directions
/// DMatrix<double> Jv(2, 10);
/// op.Forward(X, v, Jv);
///
/// // Backward mode: J^T z
/// DMatrix<double> z(2, 10);  // Adjoint vectors
/// DMatrix<double> JTz(3, 10);
/// op.Backward(X, z, JTz);
/// @endcode
template <typename Derived>
class Operator {
 public:
  /// @brief Default constructor
  Operator() : n_dims_(0), n_codims_(0) {}

  /// @brief Constructor with specified dimensions
  ///
  /// @param n_dims Number of dimensions of input space
  /// @param n_codims Number of dimensions of output space
  Operator(int n_dims, int n_codims) : n_dims_(n_dims), n_codims_(n_codims) {}

  /// @brief Virtual destructor
  virtual ~Operator() = default;

  /// @brief Evaluate the operator at specified points
  ///
  /// Computes y = f(x) for all points in X.
  ///
  /// @tparam Input Input tensor type
  /// @tparam Output Output tensor type
  /// @param X Input tensor with shape (n_dims, ...)
  /// @param Y Output tensor with shape (n_codims, ...) [output]
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> Eval(
      const Input& X, Output& Y) const {
    MDECPP_VERIFY(IsWellDefined(), "Operator is not well-defined (n_dims="
                                       << n_dims_ << ", n_codims=" << n_codims_
                                       << ")");
    MDECPP_VERIFY(X.GetExtent(0) == n_dims_,
                  "Input dimension mismatch: expected "
                      << n_dims_ << " but got " << X.GetExtent(0));

    static_cast<const Derived*>(this)->EvalImpl(X, Y);

    MDECPP_VERIFY(Y.GetExtent(0) == n_codims_,
                  "Output dimension mismatch: expected "
                      << n_codims_ << " but got " << Y.GetExtent(0));
  }

  /// @brief Compute first-order partial derivative at given points
  ///
  /// Computes ∂f/∂x_dim at all points in X. By default, computes ∂f/∂x₀.
  ///
  /// @tparam Input Input tensor type
  /// @tparam Output Output tensor type
  /// @param X Input tensor with shape (n_dims, ...)
  /// @param dY Output tensor with shape (n_codims, ...) [output]
  /// @param dim Dimension index for partial derivative (default: 0)
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> Diff(
      const Input& X, Output& dY, int dim = 0) const {
    MDECPP_VERIFY(IsWellDefined(), "Operator is not well-defined");
    MDECPP_VERIFY(dim >= 0 && dim < n_dims_,
                  "Dimension index out of range: dim="
                      << dim << " (expected 0 <= dim < " << n_dims_ << ")");

    static_cast<const Derived*>(this)->DiffImpl(X, dY, dim);
  }

  /// @brief Compute Jacobian matrix at specified points
  ///
  /// The Jacobian J(i, j, k) = ∂f_i/∂x_j evaluated at point k.
  /// For an operator f: R^n → R^m, the Jacobian at each point is an m×n
  /// matrix.
  ///
  /// @tparam Input Input tensor type
  /// @tparam Output Jacobian tensor type (must be rank-3)
  /// @param X Input tensor with shape (n_dims, ...)
  /// @param J Jacobian tensor with shape (n_codims, n_dims, ...) [output]
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> Jacobian(
      const Input& X, Output& J) const {
    MDECPP_VERIFY(IsWellDefined(), "Operator is not well-defined");
    MDECPP_VERIFY(X.GetExtent(0) == n_dims_, "Input dimension mismatch");

    static_cast<const Derived*>(this)->JacobianImpl(X, J);

    MDECPP_VERIFY(J.GetExtent(0) == n_codims_ && J.GetExtent(1) == n_dims_,
                  "Jacobian dimension mismatch: expected ("
                      << n_codims_ << " x " << n_dims_ << ") but got ("
                      << J.GetExtent(0) << " x " << J.GetExtent(1) << ")");
  }

  /// @brief Forward mode automatic differentiation: Jacobian-vector product
  ///
  /// Computes Jv = J(x) * v where J(x) is the Jacobian at x and v is a
  /// tangent direction vector. This is the fundamental operation in forward
  /// mode automatic differentiation.
  ///
  /// For f: R^n → R^m, given x ∈ R^n and v ∈ R^n, computes:
  /// Jv = Df(x) · v ∈ R^m
  ///
  /// @tparam Input Input tensor type
  /// @tparam Tangent Tangent vector tensor type
  /// @tparam Output Output tensor type
  /// @param X Input tensor with shape (n_dims, batch_size)
  /// @param v Tangent direction with shape (n_dims, batch_size)
  /// @param Jv Jacobian-vector product with shape (n_codims, batch_size)
  /// [output]
  template <typename Input, typename Tangent, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Tangent> && kIsMArray<Output>>
  Forward(const Input& X, const Tangent& v, Output& Jv) const {
    MDECPP_VERIFY(IsWellDefined(), "Operator is not well-defined");
    MDECPP_VERIFY(X.GetExtent(0) == n_dims_ && v.GetExtent(0) == n_dims_,
                  "Input dimension mismatch");

    static_cast<const Derived*>(this)->ForwardImpl(X, v, Jv);

    MDECPP_VERIFY(Jv.GetExtent(0) == n_codims_,
                  "Output dimension mismatch in Forward");
  }

  /// @brief Backward mode automatic differentiation: vector-Jacobian transpose
  /// product
  ///
  /// Computes J^T z = J(x)^T * z where J(x) is the Jacobian at x and z is an
  /// adjoint (cotangent) vector. This is the fundamental operation in backward
  /// mode automatic differentiation (backpropagation).
  ///
  /// For f: R^n → R^m, given x ∈ R^n and z ∈ R^m, computes:
  /// J^T z = Df(x)^T · z ∈ R^n
  ///
  /// @tparam Input Input tensor type
  /// @tparam Adjoint Adjoint vector tensor type
  /// @tparam Output Output tensor type
  /// @param X Input tensor with shape (n_dims, batch_size)
  /// @param z Adjoint vector with shape (n_codims, batch_size)
  /// @param JTz Vector-Jacobian transpose product with shape (n_dims,
  /// batch_size) [output]
  template <typename Input, typename Adjoint, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Adjoint> && kIsMArray<Output>>
  Backward(const Input& X, const Adjoint& z, Output& JTz) const {
    MDECPP_VERIFY(IsWellDefined(), "Operator is not well-defined");
    MDECPP_VERIFY(X.GetExtent(0) == n_dims_ && z.GetExtent(0) == n_codims_,
                  "Dimension mismatch in Backward");

    static_cast<const Derived*>(this)->BackwardImpl(X, z, JTz);

    MDECPP_VERIFY(JTz.GetExtent(0) == n_dims_,
                  "Output dimension mismatch in Backward");
  }

  /// @brief Get number of input dimensions
  int GetNDims() const { return n_dims_; }

  /// @brief Get number of output dimensions
  int GetNCodims() const { return n_codims_; }

  /// @brief Check if operator is well-defined
  bool IsWellDefined() const { return (n_dims_ > 0) && (n_codims_ > 0); }

  /// @brief Check if operator has analytical derivative
  virtual bool HasDerivative() const { return false; }

  /// @brief Check if operator has analytical Jacobian
  virtual bool HasJacobian() const { return false; }

  /// @brief Check if operator has analytical Forward mode
  virtual bool HasForward() const { return false; }

  /// @brief Check if operator has analytical Backward mode
  virtual bool HasBackward() const { return false; }

 protected:
  /// @brief Implementation of operator evaluation (to be overridden)
  ///
  /// @tparam Input Input tensor type
  /// @tparam Output Output tensor type
  /// @param X Input tensor with shape (n_dims, ...)
  /// @param Y Output tensor with shape (n_codims, ...) [output]
  template <typename Input, typename Output>
  void EvalImpl(const Input& X, Output& Y) const {
    (void)X;
    (void)Y;
    MDECPP_ABORT("EvalImpl not implemented for class " << typeid(*this).name());
  }

  /// @brief Implementation of first-order partial derivative (to be overridden)
  ///
  /// Derived classes with analytical derivatives should override this method.
  ///
  /// @tparam Input Input tensor type
  /// @tparam Output Output tensor type
  /// @param X Input tensor with shape (n_dims, ...)
  /// @param dY Output tensor with shape (n_codims, ...) [output]
  /// @param dim Dimension index for partial derivative
  template <typename Input, typename Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    (void)X;
    (void)dY;
    (void)dim;
    MDECPP_ABORT("DiffImpl not implemented for class " << typeid(*this).name());
  }

  /// @brief Implementation of Jacobian computation (to be overridden)
  ///
  /// Default implementation computes Jacobian by calling DiffImpl for each
  /// partial derivative. Derived classes with analytical Jacobians should
  /// override this method for better performance.
  ///
  /// @tparam Input Input tensor type
  /// @tparam Output Jacobian tensor type
  /// @param X Input tensor with shape (n_dims, ...)
  /// @param J Jacobian tensor with shape (n_codims, n_dims, ...) [output]
  template <typename Input, typename Output>
  void JacobianImpl(const Input& X, Output& J) const {
    // Default implementation: compute Jacobian by calling DiffImpl for each
    // partial derivative
    using T = typename Output::DType;
    const int batch_size = X.GetSize() / n_dims_;

    // Allocate temporary storage for derivatives
    DMatrix<T> dY(n_codims_, batch_size);

    // For each input dimension j, compute ∂f/∂x_j
    for (int j = 0; j < n_dims_; ++j) {
      // Compute ∂f/∂x_j
      static_cast<const Derived*>(this)->DiffImpl(X, dY, j);

      // Copy into Jacobian: J(i, j, k) = ∂f_i/∂x_j at point k
      const T* dY_data = dY.Read();
      T* J_data = J.Write();
      for (int i = 0; i < n_codims_; ++i) {
        for (int k = 0; k < batch_size; ++k) {
          // J is (n_codims, n_dims, batch_size) in column-major
          // J(i, j, k) at index: i + j * n_codims_ + k * n_codims_ * n_dims_
          // dY is (n_codims, batch_size), dY(i, k) at index: i + k * n_codims_
          J_data[i + n_codims_ * (j + k * n_dims_)] =
              dY_data[i + k * n_codims_];
        }
      }
    }
  }

  /// @brief Implementation of Forward mode (to be overridden)
  ///
  /// Default implementation computes Jv using the Jacobian. Derived classes
  /// can override this for more efficient implementation.
  ///
  /// @tparam Input Input tensor type
  /// @tparam Tangent Tangent vector type
  /// @tparam Output Output tensor type
  /// @param X Input tensor with shape (n_dims, batch_size)
  /// @param v Tangent direction with shape (n_dims, batch_size)
  /// @param Jv Output Jv with shape (n_codims, batch_size) [output]
  template <typename Input, typename Tangent, typename Output>
  void ForwardImpl(const Input& X, const Tangent& v, Output& Jv) const {
    using T = typename Output::DType;
    const int batch_size = X.GetSize() / n_dims_;

    // Compute Jv = Σ_j (∂f/∂x_j) * v_j
    T* Jv_data = Jv.Write();
    const T* v_data = v.Read();

    // Initialize Jv to zero
    for (int i = 0; i < n_codims_ * batch_size; ++i) {
      Jv_data[i] = static_cast<T>(0);
    }

    // Allocate temporary storage for partial derivatives
    DMatrix<T> dY(n_codims_, batch_size);

    // Sum over all input dimensions
    for (int j = 0; j < n_dims_; ++j) {
      // Compute ∂f/∂x_j
      static_cast<const Derived*>(this)->DiffImpl(X, dY, j);

      const T* dY_data = dY.Read();

      // Accumulate: Jv += (∂f/∂x_j) * v_j
      for (int i = 0; i < n_codims_; ++i) {
        for (int k = 0; k < batch_size; ++k) {
          Jv_data[i + k * n_codims_] +=
              dY_data[i + k * n_codims_] * v_data[j + k * n_dims_];
        }
      }
    }
  }

  /// @brief Implementation of Backward mode (to be overridden)
  ///
  /// Default implementation computes J^T z using the Jacobian. Derived classes
  /// can override this for more efficient implementation.
  ///
  /// @tparam Input Input tensor type
  /// @tparam Adjoint Adjoint vector type
  /// @tparam Output Output tensor type
  /// @param X Input tensor with shape (n_dims, batch_size)
  /// @param z Adjoint vector with shape (n_codims, batch_size)
  /// @param JTz Output J^T z with shape (n_dims, batch_size) [output]
  template <typename Input, typename Adjoint, typename Output>
  void BackwardImpl(const Input& X, const Adjoint& z, Output& JTz) const {
    using T = typename Output::DType;
    const int batch_size = X.GetSize() / n_dims_;

    T* JTz_data = JTz.Write();
    const T* z_data = z.Read();

    // Initialize JTz to zero
    for (int j = 0; j < n_dims_ * batch_size; ++j) {
      JTz_data[j] = static_cast<T>(0);
    }

    // Allocate temporary storage for partial derivatives
    DMatrix<T> dY(n_codims_, batch_size);

    // For each input dimension j, compute J^T z
    // J^T z = Σ_i (∂f_i/∂x_j) * z_i
    for (int j = 0; j < n_dims_; ++j) {
      // Compute ∂f/∂x_j
      static_cast<const Derived*>(this)->DiffImpl(X, dY, j);

      const T* dY_data = dY.Read();

      // Accumulate: JTz_j += Σ_i (∂f_i/∂x_j) * z_i
      for (int k = 0; k < batch_size; ++k) {
        T sum = static_cast<T>(0);
        for (int i = 0; i < n_codims_; ++i) {
          sum += dY_data[i + k * n_codims_] * z_data[i + k * n_codims_];
        }
        JTz_data[j + k * n_dims_] = sum;
      }
    }
  }

  int n_dims_;    ///< Number of input dimensions
  int n_codims_;  ///< Number of output dimensions
};

/// @brief Composition of two operators: (f ∘ g)(x) = f(g(x))
///
/// Composition represents the composition of two operators where the output
/// dimension of the inner operator (rhs) must match the input dimension of
/// the outer operator (lhs).
///
/// @tparam T Numeric type (e.g., double, float)
template <typename Lhs, typename Rhs>
class Composition : public Operator<Composition<Lhs, Rhs>> {
 public:
  using Self = Composition<Lhs, Rhs>;
  using Base = Operator<Self>;
  friend class Operator<Self>;

 public:
  /// @brief Constructor for operator composition
  ///
  /// Creates (f ∘ g)(x) = f(g(x))
  ///
  /// @param lhs Outer operator f
  /// @param rhs Inner operator g
  Composition(const Operator<Lhs>* lhs, const Operator<Rhs>* rhs)
      : Base(rhs->GetNDims(), lhs->GetNCodims()), lhs_(lhs), rhs_(rhs) {
    MDECPP_VERIFY(rhs->GetNCodims() == lhs->GetNDims(),
                  "Composition dimension mismatch: output of g ("
                      << rhs->GetNCodims() << ") must match input of f ("
                      << lhs->GetNDims() << ")");
  }

  /// @brief Destructor
  virtual ~Composition() = default;

  /// @brief Check if composition has analytical derivative
  bool HasDerivative() const override {
    return lhs_->HasDerivative() && rhs_->HasDerivative();
  }

  /// @brief Check if composition has analytical Jacobian
  bool HasJacobian() const override {
    return lhs_->HasJacobian() && rhs_->HasJacobian();
  }

  /// @brief Check if composition has analytical Forward mode
  bool HasForward() const override {
    return lhs_->HasForward() && rhs_->HasForward();
  }

  /// @brief Check if composition has analytical Backward mode
  bool HasBackward() const override {
    return lhs_->HasBackward() && rhs_->HasBackward();
  }

 protected:
  /// @brief Evaluate composition: f(g(X))
  template <typename Input, typename Output>
  void EvalImpl(const Input& X, Output& Y) const {
    using T = typename Output::DType;
    const int batch_size = X.GetSize() / this->n_dims_;

    // Allocate temporary storage for g(X)
    DMatrix<T> G(rhs_->GetNCodims(), batch_size);

    // Evaluate inner operator: G = g(X)
    rhs_->Eval(X, G);

    // Evaluate outer operator: Y = f(G)
    lhs_->Eval(G, Y);
  }

  /// @brief Compute derivative using chain rule
  template <typename Input, typename Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    using T = typename Output::DType;
    const int batch_size = X.GetSize() / this->n_dims_;
    const int n_inner = rhs_->GetNCodims();

    // Allocate temporary storage
    DMatrix<T> G(n_inner, batch_size);
    DMatrix<T> dG(n_inner, batch_size);
    DMatrix<T> tmp(this->n_codims_, batch_size);

    // Step 1: G = g(X)
    rhs_->Eval(X, G);

    // Step 2: dG = ∂g/∂x_dim
    rhs_->Diff(X, dG, dim);

    // Step 3: Chain rule: dY = Σ_k (∂f/∂g_k)(g(X)) · (∂g_k/∂x_dim)
    T* dY_data = dY.Write();
    const T* dG_data = dG.Read();

    // Initialize dY to zero
    for (int i = 0; i < this->n_codims_ * batch_size; ++i) {
      dY_data[i] = T(0);
    }

    for (int k = 0; k < n_inner; ++k) {
      lhs_->Diff(G, tmp, k);
      const T* temp_data = tmp.Read();

      for (int i = 0; i < this->n_codims_; ++i) {
        for (int p = 0; p < batch_size; ++p) {
          dY_data[i + p * this->n_codims_] +=
              temp_data[i + p * this->n_codims_] * dG_data[k + p * n_inner];
        }
      }
    }
  }

  /// @brief Forward mode for composition using chain rule
  template <typename Input, typename Tangent, typename Output>
  void ForwardImpl(const Input& X, const Tangent& v, Output& Jv) const {
    using T = typename Output::DType;
    const int batch_size = X.GetSize() / this->n_dims_;
    const int n_inner = rhs_->GetNCodims();

    // Compute dg = Dg(x) * v
    DMatrix<T> G(n_inner, batch_size);
    DMatrix<T> dg(n_inner, batch_size);

    rhs_->Eval(X, G);
    rhs_->Forward(X, v, dg);

    // Compute Jv = Df(g(x)) * dg
    lhs_->Forward(G, dg, Jv);
  }

  /// @brief Backward mode for composition using chain rule
  template <typename Input, typename Adjoint, typename Output>
  void BackwardImpl(const Input& X, const Adjoint& z, Output& JTz) const {
    using T = typename Output::DType;
    const int batch_size = X.GetSize() / this->n_dims_;
    const int n_inner = rhs_->GetNCodims();

    // Compute G = g(x)
    DMatrix<T> G(n_inner, batch_size);
    rhs_->Eval(X, G);

    // Compute z_inner = Df(g(x))^T * z
    DMatrix<T> z_inner(n_inner, batch_size);
    lhs_->Backward(G, z, z_inner);

    // Compute JTz = Dg(x)^T * z_inner
    rhs_->Backward(X, z_inner, JTz);
  }

 private:
  const Operator<Lhs>* lhs_;  ///< Outer operator f
  const Operator<Rhs>* rhs_;  ///< Inner operator g
};

/// @brief Element-wise product of two operators
template <typename Lhs, typename Rhs>
class Multiply : public Operator<Multiply<Lhs, Rhs>> {
 public:
  using Self = Multiply<Lhs, Rhs>;
  using Base = Operator<Self>;
  friend class Operator<Self>;

 public:
  Multiply(const Operator<Lhs>* lhs, const Operator<Rhs>* rhs)
      : Base(lhs->GetNDims(), lhs->GetNCodims()), lhs_(lhs), rhs_(rhs) {
    MDECPP_VERIFY(lhs->GetNDims() == rhs->GetNDims() &&
                      lhs->GetNCodims() == rhs->GetNCodims(),
                  "Multiply dimension mismatch");
  }

  virtual ~Multiply() = default;

  /// @brief Check if product has analytical derivative
  bool HasDerivative() const override {
    return lhs_->HasDerivative() && rhs_->HasDerivative();
  }

  /// @brief Check if product has analytical Jacobian
  bool HasJacobian() const override {
    return lhs_->HasJacobian() && rhs_->HasJacobian();
  }

  /// @brief Check if product has analytical Forward mode
  bool HasForward() const override {
    return lhs_->HasForward() && rhs_->HasForward();
  }

  /// @brief Check if product has analytical Backward mode
  bool HasBackward() const override {
    return lhs_->HasBackward() && rhs_->HasBackward();
  }

 protected:
  template <typename Input, typename Output>
  void EvalImpl(const Input& X, Output& Y) const {
    using T = typename Output::DType;
    const int batch_size = X.GetSize() / this->n_dims_;
    DMatrix<T> F(this->n_codims_, batch_size);
    DMatrix<T> G(this->n_codims_, batch_size);

    lhs_->Eval(X, F);
    rhs_->Eval(X, G);

    T* Y_data = Y.Write();
    const T* F_data = F.Read();
    const T* G_data = G.Read();

    const int total_size = this->n_codims_ * batch_size;
    for (int i = 0; i < total_size; ++i) {
      Y_data[i] = F_data[i] * G_data[i];
    }
  }

  template <typename Input, typename Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    using T = typename Output::DType;
    const int batch_size = X.GetSize() / this->n_dims_;
    DMatrix<T> F(this->n_codims_, batch_size);
    DMatrix<T> G(this->n_codims_, batch_size);
    DMatrix<T> dF(this->n_codims_, batch_size);
    DMatrix<T> dG(this->n_codims_, batch_size);

    lhs_->Eval(X, F);
    rhs_->Eval(X, G);
    lhs_->Diff(X, dF, dim);
    rhs_->Diff(X, dG, dim);

    T* dY_data = dY.Write();
    const T* F_data = F.Read();
    const T* G_data = G.Read();
    const T* dF_data = dF.Read();
    const T* dG_data = dG.Read();

    const int total_size = this->n_codims_ * batch_size;
    for (int i = 0; i < total_size; ++i) {
      dY_data[i] = dF_data[i] * G_data[i] + F_data[i] * dG_data[i];
    }
  }

 private:
  const Operator<Lhs>* lhs_;
  const Operator<Rhs>* rhs_;
};

/// @brief Element-wise sum of two operators
template <typename Lhs, typename Rhs>
class Add : public Operator<Add<Lhs, Rhs>> {
 public:
  using Self = Add<Lhs, Rhs>;
  using Base = Operator<Self>;
  friend class Operator<Self>;

 public:
  Add(const Operator<Lhs>* lhs, const Operator<Rhs>* rhs)
      : Base(lhs->GetNDims(), lhs->GetNCodims()), lhs_(lhs), rhs_(rhs) {
    MDECPP_VERIFY(lhs->GetNDims() == rhs->GetNDims() &&
                      lhs->GetNCodims() == rhs->GetNCodims(),
                  "Add dimension mismatch");
  }

  virtual ~Add() = default;

  /// @brief Check if sum has analytical derivative
  bool HasDerivative() const override {
    return lhs_->HasDerivative() && rhs_->HasDerivative();
  }

  /// @brief Check if sum has analytical Jacobian
  bool HasJacobian() const override {
    return lhs_->HasJacobian() && rhs_->HasJacobian();
  }

  /// @brief Check if sum has analytical Forward mode
  bool HasForward() const override {
    return lhs_->HasForward() && rhs_->HasForward();
  }

  /// @brief Check if sum has analytical Backward mode
  bool HasBackward() const override {
    return lhs_->HasBackward() && rhs_->HasBackward();
  }

 protected:
  template <typename Input, typename Output>
  void EvalImpl(const Input& X, Output& Y) const {
    using T = typename Output::DType;
    const int batch_size = X.GetSize() / this->n_dims_;
    DMatrix<T> F(this->n_codims_, batch_size);
    DMatrix<T> G(this->n_codims_, batch_size);

    lhs_->Eval(X, F);
    rhs_->Eval(X, G);

    T* Y_data = Y.Write();
    const T* F_data = F.Read();
    const T* G_data = G.Read();

    const int total_size = this->n_codims_ * batch_size;
    for (int i = 0; i < total_size; ++i) {
      Y_data[i] = F_data[i] + G_data[i];
    }
  }

  template <typename Input, typename Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    using T = typename Output::DType;
    const int batch_size = X.GetSize() / this->n_dims_;
    DMatrix<T> dF(this->n_codims_, batch_size);
    DMatrix<T> dG(this->n_codims_, batch_size);

    lhs_->Diff(X, dF, dim);
    rhs_->Diff(X, dG, dim);

    T* dY_data = dY.Write();
    const T* dF_data = dF.Read();
    const T* dG_data = dG.Read();

    const int total_size = this->n_codims_ * batch_size;
    for (int i = 0; i < total_size; ++i) {
      dY_data[i] = dF_data[i] + dG_data[i];
    }
  }

 private:
  const Operator<Lhs>* lhs_;
  const Operator<Rhs>* rhs_;
};

}  // namespace mdecpp

#endif  // MDECPP_OPERATOR_H_
