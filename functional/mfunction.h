// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: functional/mfunction.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_MFUNCTION_H_
#define MDECPP_MFUNCTION_H_

#include "generic/error.h"
#include "generic/marray.h"

namespace mdecpp {

/// @brief Base class for all functions from Euclidean space to Euclidean space
///
/// MFunction represents a mathematical mapping from R^n to R^m, which can be
/// evaluated at specified points using modern tensor interfaces. This class
/// defines the interface for all function types in the system.
///
/// @tparam T Numeric type (e.g., double, float)
///
/// @par Design Philosophy
/// The evaluation interface is templated to accept any tensor-like type,
/// providing flexibility for different storage layouts and memory types.
/// The input tensor X has shape (n_dims, ...) and output tensor Y has
/// shape (n_codims, ...) where ... represents arbitrary batch dimensions.
///
/// @par Example Usage
/// @code
/// // Create a function from R^3 to R^2
/// MyFunction<double> func(3, 2);
///
/// // Evaluate at multiple points (3 x 10 matrix -> 2 x 10 matrix)
/// DMatrix<double> X(3, 10);
/// DMatrix<double> Y(2, 10);
/// func.Eval(X, Y);
///
/// // Compute Jacobian (returns 2 x 3 x 10 tensor)
/// DTensor<double, 3> J(2, 3, 10);
/// func.Jacobian(X, J);
/// @endcode
template <typename T>
class MFunction {
 public:
  /// @brief Default constructor
  MFunction() : n_dims_(0), n_codims_(0) {}

  /// @brief Constructor with specified dimensions
  ///
  /// @param n_dims Number of dimensions of input space
  /// @param n_codims Number of dimensions of output space
  MFunction(int n_dims, int n_codims) : n_dims_(n_dims), n_codims_(n_codims) {}

  /// @brief Virtual destructor
  virtual ~MFunction() = default;

  /// @brief Evaluate the function at specified points
  ///
  /// The first dimension of X must equal n_dims and the first dimension
  /// of Y must equal n_codims. The remaining dimensions (batch dimensions)
  /// must be compatible.
  ///
  /// @tparam Input Input tensor type (must support operator() access)
  /// @tparam Output Output tensor type (must support operator() access)
  /// @param X Input tensor with shape (n_dims, ...)
  /// @param Y Output tensor with shape (n_codims, ...) [output]
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> Eval(
      const Input& X, Output& Y) const {
    MDECPP_VERIFY(IsWellDefined(), "Function is not well-defined (n_dims="
                                       << n_dims_ << ", n_codims=" << n_codims_
                                       << ")");
    MDECPP_VERIFY(X.GetExtent(0) == n_dims_,
                  "Input dimension mismatch: expected "
                      << n_dims_ << " but got " << X.GetExtent(0));

    EvalImpl(X, Y);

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
    MDECPP_VERIFY(IsWellDefined(), "Function is not well-defined");
    MDECPP_VERIFY(dim >= 0 && dim < n_dims_,
                  "Dimension index out of range: dim="
                      << dim << " (expected 0 <= dim < " << n_dims_ << ")");

    DiffImpl(X, dY, dim);
  }

  /// @brief Compute Jacobian matrix at specified points
  ///
  /// The Jacobian J(i, j, k) = ∂f_i/∂x_j evaluated at point k.
  /// For a function f: R^n → R^m, the Jacobian at each point is an m×n matrix.
  ///
  /// @tparam Input Input tensor type
  /// @tparam Output Jacobian tensor type (must be rank-3)
  /// @param X Input tensor with shape (n_dims, ...)
  /// @param J Jacobian tensor with shape (n_codims, n_dims, ...) [output]
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> Jacobian(
      const Input& X, Output& J) const {
    MDECPP_VERIFY(IsWellDefined(), "Function is not well-defined");
    MDECPP_VERIFY(X.GetExtent(0) == n_dims_, "Input dimension mismatch");

    JacobianImpl(X, J);

    MDECPP_VERIFY(J.GetExtent(0) == n_codims_ && J.GetExtent(1) == n_dims_,
                  "Jacobian dimension mismatch: expected ("
                      << n_codims_ << " x " << n_dims_ << ") but got ("
                      << J.GetExtent(0) << " x " << J.GetExtent(1) << ")");
  }

  /// @brief Get number of input dimensions
  int GetNDims() const { return n_dims_; }

  /// @brief Get number of output dimensions
  int GetNCodims() const { return n_codims_; }

  /// @brief Check if function is well-defined
  bool IsWellDefined() const { return (n_dims_ > 0) && (n_codims_ > 0); }

  /// @brief Check if function has analytical Jacobian
  virtual bool HasJacobian() const { return false; }

  /// @brief Check if function has analytical derivative
  virtual bool HasDerivative() const { return false; }

 protected:
  /// @brief Implementation of function evaluation (to be overridden)
  ///
  /// @tparam TensorX Input tensor type
  /// @tparam TensorY Output tensor type
  /// @param X Input tensor with shape (n_dims, ...)
  /// @param Y Output tensor with shape (n_codims, ...) [output]
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> EvalImpl(
      const Input& X, Output& Y) const {
    (void)X;
    (void)Y;
    MDECPP_ABORT("EvalImpl not implemented for class " << typeid(*this).name());
  }

  /// @brief Implementation of first-order partial derivative (to be overridden)
  ///
  /// Derived classes with analytical derivatives should override this method.
  /// If not overridden, the default behavior is to abort.
  ///
  /// @tparam Input Input tensor type
  /// @tparam Output Output tensor type
  /// @param X Input tensor with shape (n_dims, ...)
  /// @param dY Output tensor with shape (n_codims, ...) [output]
  /// @param dim Dimension index for partial derivative
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> DiffImpl(
      const Input& X, Output& dY, int dim) const {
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
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> JacobianImpl(
      const Input& X, Output& J) const {
    // Default implementation: compute Jacobian by calling DiffImpl for each
    // partial derivative
    const int batch_size = X.GetSize() / n_dims_;

    // Allocate temporary storage for derivatives
    DMatrix<T> dY(n_codims_, batch_size);

    // For each input dimension j, compute ∂f/∂x_j
    for (int j = 0; j < n_dims_; ++j) {
      // Compute ∂f/∂x_j
      DiffImpl(X, dY, j);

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

  int n_dims_;    ///< Number of input dimensions
  int n_codims_;  ///< Number of output dimensions
};

/// @brief Function composition: (f ∘ g)(x) = f(g(x))
///
/// Composition represents the mathematical composition of two functions
/// where the output dimension of the inner function (rhs) must match
/// the input dimension of the outer function (lhs).
///
/// @tparam T Numeric type (e.g., double, float)
template <typename T>
class Composition : public MFunction<T> {
 public:
  /// @brief Constructor for function composition
  ///
  /// Creates (f ∘ g)(x) = f(g(x))
  ///
  /// @param lhs Outer function f
  /// @param rhs Inner function g
  Composition(const MFunction<T>* lhs, const MFunction<T>* rhs)
      : MFunction<T>(rhs->GetNDims(), lhs->GetNCodims()), lhs_(lhs), rhs_(rhs) {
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

 protected:
  /// @brief Evaluate composition: f(g(X))
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> EvalImpl(
      const Input& X, Output& Y) const {
    // Determine batch size
    const int batch_size = X.GetSize() / this->n_dims_;

    // Allocate temporary storage for g(X)
    DMatrix<T> G(rhs_->GetNCodims(), batch_size);

    // Evaluate inner function: G = g(X)
    rhs_->Eval(X, G);

    // Evaluate outer function: Y = f(G)
    lhs_->Eval(G, Y);
  }

  /// @brief Compute derivative using chain rule: D(f∘g) = Df(g(x)) · Dg(x)
  /// For composition h = f∘g, the chain rule states:
  /// ∂h/∂x_j = Σ_k (∂f/∂g_k)(g(x)) · (∂g_k/∂x_j)
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> DiffImpl(
      const Input& X, Output& dY, int dim) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const int n_inner = rhs_->GetNCodims();

    // Allocate temporary storage
    DMatrix<T> G(n_inner, batch_size);            // g(X)
    DMatrix<T> dG(n_inner, batch_size);           // ∂g/∂x_dim
    DMatrix<T> tmp(this->n_codims_, batch_size);  // ∂f/∂g_k(g(X))

    // Step 1: Evaluate G = g(X)
    rhs_->Eval(X, G);

    // Step 2: Compute dG = ∂g/∂x_dim
    rhs_->Diff(X, dG, dim);

    // Step 3: Apply chain rule: dY = Σ_k (∂f/∂g_k)(g(X)) · (∂g_k/∂x_dim)
    T* dY_data = dY.Write();
    const T* dG_data = dG.Read();

    // Initialize dY to zero
    for (int i = 0; i < this->n_codims_ * batch_size; ++i) {
      dY_data[i] = T(0);
    }

    // Sum over intermediate dimensions
    for (int k = 0; k < n_inner; ++k) {
      // Compute ∂f/∂g_k evaluated at g(X)
      lhs_->Diff(G, tmp, k);

      const T* temp_data = tmp.Read();

      // Accumulate: dY += (∂f/∂g_k) · (∂g_k/∂x_dim)
      for (int i = 0; i < this->n_codims_; ++i) {
        for (int p = 0; p < batch_size; ++p) {
          // tmp(i, p) and dG(k, p)
          dY_data[i + p * this->n_codims_] +=
              temp_data[i + p * this->n_codims_] * dG_data[k + p * n_inner];
        }
      }
    }
  }

 private:
  const MFunction<T>* lhs_;  ///< Outer function f
  const MFunction<T>* rhs_;  ///< Inner function g
};

/// @brief Element-wise product of two functions: (f * g)(x) = f(x) ⊙ g(x)
///
/// Product represents the element-wise multiplication of two functions.
/// Both functions must have the same input and output dimensions.
///
/// @tparam T Numeric type (e.g., double, float)
template <typename T>
class Product : public MFunction<T> {
 public:
  /// @brief Constructor for product of functions
  ///
  /// Creates f(x) ⊙ g(x)
  ///
  /// @param lhs First function f
  /// @param rhs Second function g
  Product(const MFunction<T>* lhs, const MFunction<T>* rhs)
      : MFunction<T>(lhs->GetNDims(), lhs->GetNCodims()), lhs_(lhs), rhs_(rhs) {
    MDECPP_VERIFY(lhs->GetNDims() == rhs->GetNDims() &&
                      lhs->GetNCodims() == rhs->GetNCodims(),
                  "Product dimension mismatch: lhs ("
                      << lhs->GetNDims() << "→" << lhs->GetNCodims()
                      << ") vs rhs (" << rhs->GetNDims() << "→"
                      << rhs->GetNCodims() << ")");
  }

  /// @brief Destructor
  virtual ~Product() = default;

  /// @brief Check if product has analytical derivative
  bool HasDerivative() const override {
    return lhs_->HasDerivative() && rhs_->HasDerivative();
  }

 protected:
  /// @brief Evaluate product: f(X) ⊙ g(X)
  ///
  /// @tparam Input Input tensor type
  /// @tparam Output Output tensor type
  /// @param X Input tensor with shape (n_dims, ...)
  /// @param Y Output tensor with shape (n_codims, ...)
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> EvalImpl(
      const Input& X, Output& Y) const {
    const int batch_size = X.GetSize() / this->n_dims_;

    // Allocate temporary storage
    DMatrix<T> F(this->n_codims_, batch_size);
    DMatrix<T> G(this->n_codims_, batch_size);

    // Evaluate both functions
    lhs_->Eval(X, F);
    rhs_->Eval(X, G);

    // Element-wise multiplication
    T* Y_data = Y.Write();
    const T* F_data = F.Read();
    const T* G_data = G.Read();

    const int total_size = this->n_codims_ * batch_size;
    for (int i = 0; i < total_size; ++i) {
      Y_data[i] = F_data[i] * G_data[i];
    }
  }

  /// @brief Compute derivative using product rule: D(f·g) = Df·g + f·Dg
  ///
  /// For product h = f·g, the product rule states:
  /// ∂h/∂x_dim = (∂f/∂x_dim)·g + f·(∂g/∂x_dim)
  ///
  /// @tparam Input Input tensor type
  /// @tparam Output Output tensor type
  /// @param X Input tensor with shape (n_dims, ...)
  /// @param dY Output tensor with shape (n_codims, ...)
  /// @param dim Dimension index for partial derivative
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> DiffImpl(
      const Input& X, Output& dY, int dim) const {
    const int batch_size = X.GetSize() / this->n_dims_;

    // Allocate temporary storage
    DMatrix<T> F(this->n_codims_, batch_size);   // f(X)
    DMatrix<T> G(this->n_codims_, batch_size);   // g(X)
    DMatrix<T> dF(this->n_codims_, batch_size);  // Df(X)
    DMatrix<T> dG(this->n_codims_, batch_size);  // Dg(X)

    // Evaluate functions
    lhs_->Eval(X, F);
    rhs_->Eval(X, G);

    // Evaluate derivatives
    lhs_->Diff(X, dF, dim);
    rhs_->Diff(X, dG, dim);

    // Apply product rule: dY = dF·G + F·dG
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
  const MFunction<T>* lhs_;  ///< First function f
  const MFunction<T>* rhs_;  ///< Second function g
};

/// @brief Element-wise sum of two functions: (f + g)(x) = f(x) + g(x)
///
/// Sum represents the element-wise addition of two functions.
/// Both functions must have the same input and output dimensions.
///
/// @tparam T Numeric type (e.g., double, float)
template <typename T>
class Sum : public MFunction<T> {
 public:
  /// @brief Constructor for sum of functions
  ///
  /// Creates f(x) + g(x)
  ///
  /// @param lhs First function f
  /// @param rhs Second function g
  Sum(const MFunction<T>* lhs, const MFunction<T>* rhs)
      : MFunction<T>(lhs->GetNDims(), lhs->GetNCodims()), lhs_(lhs), rhs_(rhs) {
    MDECPP_VERIFY(lhs->GetNDims() == rhs->GetNDims() &&
                      lhs->GetNCodims() == rhs->GetNCodims(),
                  "Sum dimension mismatch: lhs ("
                      << lhs->GetNDims() << "→" << lhs->GetNCodims()
                      << ") vs rhs (" << rhs->GetNDims() << "→"
                      << rhs->GetNCodims() << ")");
  }

  /// @brief Destructor
  virtual ~Sum() = default;

  /// @brief Check if sum has analytical derivative
  bool HasDerivative() const override {
    return lhs_->HasDerivative() && rhs_->HasDerivative();
  }

 protected:
  /// @brief Evaluate sum: f(X) + g(X)
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> EvalImpl(
      const Input& X, Output& Y) const {
    const int batch_size = X.GetSize() / this->n_dims_;

    // Allocate temporary storage
    DMatrix<T> F(this->n_codims_, batch_size);
    DMatrix<T> G(this->n_codims_, batch_size);

    // Evaluate both functions
    lhs_->Eval(X, F);
    rhs_->Eval(X, G);

    // Element-wise addition
    T* Y_data = Y.Write();
    const T* F_data = F.Read();
    const T* G_data = G.Read();

    const int total_size = this->n_codims_ * batch_size;
    for (int i = 0; i < total_size; ++i) {
      Y_data[i] = F_data[i] + G_data[i];
    }
  }

  /// @brief Compute derivative using sum rule: D(f+g) = Df + Dg
  ///
  /// For sum h = f+g, the sum rule states:
  /// ∂h/∂x_dim = ∂f/∂x_dim + ∂g/∂x_dim
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> DiffImpl(
      const Input& X, Output& dY, int dim) const {
    const int batch_size = X.GetSize() / this->n_dims_;

    // Allocate temporary storage
    DMatrix<T> dF(this->n_codims_, batch_size);  // Df(X)
    DMatrix<T> dG(this->n_codims_, batch_size);  // Dg(X)

    // Evaluate derivatives
    lhs_->Diff(X, dF, dim);
    rhs_->Diff(X, dG, dim);

    // Apply sum rule: dY = dF + dG
    T* dY_data = dY.Write();
    const T* dF_data = dF.Read();
    const T* dG_data = dG.Read();

    const int total_size = this->n_codims_ * batch_size;
    for (int i = 0; i < total_size; ++i) {
      dY_data[i] = dF_data[i] + dG_data[i];
    }
  }

 private:
  const MFunction<T>* lhs_;  ///< First function f
  const MFunction<T>* rhs_;  ///< Second function g
};

}  // namespace mdecpp

#endif  // MDECPP_MFUNCTION_H_
