// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: MdeCpp/functional/basis.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_BASIS_H_
#define MDECPP_BASIS_H_

#include <cmath>
#include <functional>
#include "functional/operator.h"

namespace mdecpp {

/// @brief Abstract base class for all basis functions (CRTP)
///
/// Basis extends Operator with additional functionality for basis-specific
/// operations. This provides a unified interface for evaluating basis
/// functions using pure CRTP for zero-overhead static polymorphism.
///
/// Derived classes should override EvalImpl and DiffImpl:
/// - template<TensorLike Input, TensorLike Output>
///   void EvalImpl(const Input& X, Output& Y) const
/// - template<TensorLike Input, TensorLike Output>
///   void DiffImpl(const Input& X, Output& dY, int dim) const
///
/// This design is layout-agnostic: Input/Output can have LayoutLeft or
/// LayoutRight, and implementations should use MIndex/MIterator for access.
/// batch_size can be computed as X.GetSize() / n_dims_.
///
/// @tparam Derived The derived class type (CRTP pattern)
template <typename Derived>
class Basis : public Operator<Basis<Derived>> {
 public:
  using Self = Basis<Derived>;
  using Base = Operator<Self>;
  friend class Operator<Self>;

 public:
  /// @brief Constructor
  ///
  /// @param n_dims Number of input dimensions
  /// @param n_codims Number of basis functions (output dimensions)
  Basis(int n_dims, int n_codims) : Base(n_dims, n_codims) {}

  /// @brief Destructor
  ~Basis() = default;

 protected:
  /// @brief Forward EvalImpl to derived class via CRTP
  template <TensorLike Input, TensorLike Output>
  void EvalImpl(const Input& X, Output& Y) const {
    static_cast<const Derived*>(this)->EvalImpl(X, Y);
  }

  /// @brief Forward DiffImpl to derived class via CRTP
  template <TensorLike Input, TensorLike Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    static_cast<const Derived*>(this)->DiffImpl(X, dY, dim);
  }
};

/// @brief Base class for orthogonal basis functions with mass matrix (CRTP)
///
/// OrthogonalBasis extends Basis with functionality specific to orthogonal
/// basis functions. It stores a mass diagonal matrix and supports runtime
/// configuration of normalization.
///
/// @tparam Derived The derived class type (CRTP pattern)
template <FloatingPoint T, typename Derived>
class OrthogonalBasis : public Basis<Derived> {
 public:
  using Self = OrthogonalBasis<T, Derived>;
  using Base = Basis<Derived>;
  friend class Basis<Derived>;

 public:
  /// @brief Constructor
  ///
  /// @param n_dims Number of input dimensions
  /// @param n_codims Number of basis functions
  /// @param is_normalized Whether the basis is orthonormal (default: false)
  OrthogonalBasis(int n_dims, int n_codims, bool is_normalized = false)
      : Base(n_dims, n_codims), mass_(n_codims), is_normalized_(is_normalized) {
    // Initialize mass matrix to ones
    T* mass_data = mass_.Write();
    for (int i = 0; i < n_codims; ++i) {
      mass_data[i] = T(1);
    }
  }

  /// @brief Destructor
  ~OrthogonalBasis() = default;

  /// @brief Get mass matrix diagonal
  const DVector<T>& GetMass() const { return mass_; }

  /// @brief Check if the basis is orthonormal
  bool IsOrthonormal() const { return is_normalized_; }

  /// @brief Set normalization and update mass matrix
  ///
  /// When normalization changes, derived classes should override
  /// UpdateMassMatrix() to recompute mass matrix values.
  void SetNormalized(bool is_normalized) {
    if (is_normalized_ != is_normalized) {
      is_normalized_ = is_normalized;
      static_cast<Derived*>(this)->UpdateMassMatrix();
    }
  }

 protected:
  DVector<T> mass_;     ///< Diagonal mass matrix
  bool is_normalized_;  ///< Whether basis is orthonormal
};

/// @brief Abstract base class for 1D orthogonal polynomial basis functions
/// (CRTP)
///
/// OrthogonalPolynomialBasis provides a unified framework for generating
/// orthogonal polynomial basis functions using three-term recurrence relations.
/// Concrete subclasses implement specific polynomial families such as Legendre,
/// Chebyshev, and Hermite polynomials.
///
/// The three-term recurrence relation has the general form:
/// P_{n+1}(x) = (a_n * x + b_n) * P_n(x) + c_n * P_{n-1}(x)
///
/// The Derived class must implement:
/// - template<FloatingPoint T> T FirstImpl(T x) const
/// - template<FloatingPoint T> void CalcCoefsImpl(int n, T& a, T& b,
/// T& c) const
/// - void UpdateMassMatrix() - to recompute mass when normalization changes
///
/// @tparam Derived The derived class type (CRTP pattern)
template <FloatingPoint T, typename Derived>
class OrthogonalPolynomialBasis : public OrthogonalBasis<T, Derived> {
 public:
  using Self = OrthogonalPolynomialBasis<T, Derived>;
  using Base = OrthogonalBasis<T, Derived>;
  friend class OrthogonalBasis<T, Derived>;
  friend class Basis<Derived>;

 public:
  /// @brief Constructor for orthogonal polynomial basis
  ///
  /// @param max_degree Maximum polynomial degree
  /// @param is_normalized Whether the basis is orthonormal (default: false)
  explicit OrthogonalPolynomialBasis(int max_degree, bool is_normalized = false)
      : Base(1, max_degree + 1, is_normalized), max_degree_(max_degree) {}

  /// @brief Destructor
  ~OrthogonalPolynomialBasis() = default;

  /// @brief Get maximum polynomial degree
  int GetMaxDegree() const { return max_degree_; }

 protected:
  /// @brief Evaluation implementation (layout-agnostic)
  ///
  /// @tparam Input Input array type (MArray/MSpan with any layout)
  /// @tparam Output Output array type (MArray/MSpan with any layout)
  /// @param X Input array (n_dims × batch_size)
  /// @param Y Output array (n_codims × batch_size)
  ///
  /// Evaluates the basis values via three-term recurrence formula.
  /// Uses raw pointers for now (layout-agnostic access with MIndex/MIterator
  /// can be added later).
  template <TensorLike Input, TensorLike Output>
  void EvalImpl(const Input& X, Output& Y) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read(X.UseDevice());
    T* Y_data = Y.Write(Y.UseDevice());

    // TODO(generic/marray.h): subview support to avoid raw pointer arithmetic
    // First term: Y[0][:] = First(X[0][:])
    for (int i = 0; i < batch_size; ++i) {
      Y_data[i * this->n_codims_] = First(X_data[i * this->n_dims_]);
    }

    if (this->n_codims_ == 1) return;

    // Second term: Y[1][:] = a * X[0][:] + b
    T a, b, c;
    CalcCoefs(0, a, b, c);
    for (int i = 0; i < batch_size; ++i) {
      Y_data[1 + i * this->n_codims_] = a * X_data[i * this->n_dims_] + b;
    }

    if (this->n_codims_ == 2) return;

    // Recurrence formula for k = 2, 3, ..., max_degree
    for (int k = 2; k <= max_degree_; ++k) {
      CalcCoefs(k - 1, a, b, c);
      for (int i = 0; i < batch_size; ++i) {
        Y_data[k + i * this->n_codims_] =
            (a * X_data[i * this->n_dims_] + b) *
                Y_data[(k - 1) + i * this->n_codims_] +
            c * Y_data[(k - 2) + i * this->n_codims_];
      }
    }
  }

  /// @brief Derivative implementation (layout-agnostic)
  ///
  /// @tparam Input Input array type (MArray/MSpan with any layout)
  /// @tparam Output Output array type (MArray/MSpan with any layout)
  /// @param X Input array (n_dims × batch_size)
  /// @param dY Output derivative array (n_codims × batch_size)
  /// @param dim Dimension index for partial derivative
  ///
  /// Computes the derivatives of the basis functions using the recurrence
  /// relation for derivatives: P'_n(x) can be computed from P_{n-1}(x).
  template <TensorLike Input, TensorLike Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read(X.UseDevice());
    T* dY_data = dY.Write(dY.UseDevice());

    if (dim != 0) {
      // For 1D basis, derivatives with respect to other dimensions are zero
      for (int i = 0; i < this->n_codims_ * batch_size; ++i) {
        dY_data[i] = T(0);
      }
      return;
    }

    // First derivative: dP_0/dx = 0
    for (int i = 0; i < batch_size; ++i) {
      dY_data[i * this->n_codims_] = T(0);
    }

    if (this->n_codims_ == 1) return;

    // For higher order derivatives, we need the basis values
    // Allocate temporary storage for basis values
    DMatrix<T> Y_temp(this->n_codims_, batch_size);
    T* Y_data = Y_temp.Write(Y_temp.UseDevice());
    EvalImpl(X, Y_temp);

    // Use derivative recurrence relation
    // For most orthogonal polynomials: P'_n(x) = relation involving P_{n-1}(x)
    // We'll compute using the formula derived from the recurrence relation
    T a, b, c;
    for (int k = 1; k <= this->max_degree_; ++k) {
      CalcDiffCoefs(k, a, b, c, X_data, Y_data, batch_size, dY_data);
    }
  }

  /// @brief Compute derivative coefficients via static dispatch (CRTP)
  ///
  /// Default implementation uses finite differences
  void CalcDiffCoefs(int n, T& a, T& b, T& c, const T* X_data, const T* Y_data,
                     int batch_size, T* dY_data) const {
    // Default: use relationship P'_n involves P_{n-1}
    // For Legendre: P'_n(x) = n*P_{n-1}(x) + x*P'_{n-1}(x)
    // Simplified computation for most cases
    for (int i = 0; i < batch_size; ++i) {
      if (n == 1) {
        CalcCoefs(0, a, b, c);
        dY_data[1 + i * this->n_codims_] = a;
      } else {
        dY_data[n + i * this->n_codims_] =
            T(n) * Y_data[(n - 1) + i * this->n_codims_];
      }
    }
  }

  /// @brief Compute first term via static dispatch (CRTP)
  ///
  /// @tparam T Value type
  /// @param x Input value
  /// @return First term value
  T First(T x) const { return static_cast<const Derived*>(this)->FirstImpl(x); }

  /// @brief Compute coefficients for three-term recurrence relation (CRTP)
  ///
  /// @tparam T Value type
  /// @param n Degree index
  /// @param a Output coefficient for x term
  /// @param b Output coefficient for constant term
  /// @param c Output coefficient for previous term
  ///
  /// Returns the coefficients a, b, and c for the three-term recurrence
  /// relation at degree n. The recurrence relation is:
  /// P_{n+1}(x) = (a*x + b)*P_n(x) + c*P_{n-1}(x)
  void CalcCoefs(int n, T& a, T& b, T& c) const {
    static_cast<const Derived*>(this)->CalcCoefsImpl(n, a, b, c);
  }

  int max_degree_;  ///< Maximum polynomial degree
};

/// @brief Legendre orthogonal basis functions (CRTP)
///
/// LegendreBasis generates Legendre polynomial basis functions up to
/// a specified maximum degree. The basis functions are orthogonal on
/// the interval [low, high] with uniform weight function.
///
/// The Legendre polynomials on [-1, 1] satisfy the three-term recurrence
/// relation: P_{n+1}(x) = ((2n+1)*x * P_n(x) - n * P_{n-1}(x)) / (n+1)
template <FloatingPoint T>
class LegendreBasis : public OrthogonalPolynomialBasis<T, LegendreBasis<T>> {
 public:
  using Self = LegendreBasis<T>;
  using Base = OrthogonalPolynomialBasis<T, Self>;
  friend class OrthogonalPolynomialBasis<T, Self>;

 public:
  /// @brief Constructor
  ///
  /// @param max_degree Maximum polynomial degree
  /// @param low Lower bound of interval (default: -1)
  /// @param high Upper bound of interval (default: 1)
  /// @param is_normalized Flag indicating if basis is orthonormal
  explicit LegendreBasis(int max_degree, T low = T(-1), T high = T(1),
                         bool is_normalized = false)
      : Base(max_degree, is_normalized),
        low_(low),
        high_(high),
        scale_(T(2) / (high - low)),
        shift_((high + low) / (high - low)) {
    UpdateMassMatrix();
  }

  /// @brief Destructor
  ~LegendreBasis() = default;

  /// @brief Get interval bounds
  T GetLow() const { return low_; }
  T GetHigh() const { return high_; }

  /// @brief Compute k-th order derivative of Legendre basis
  ///
  /// @tparam Input Input array type
  /// @tparam Output Output array type
  /// @param X Input array (n_dims × batch_size)
  /// @param dY Output k-th derivative array (n_codims × batch_size)
  /// @param k Order of derivative (k >= 0)
  ///
  /// Computes the k-th derivative using the derivative recurrence relation:
  /// For standard Legendre polynomials on [-1, 1]:
  /// - (n-k)P^{(k)}_n = (2n-1)*x*P^{(k)}_{n-1} - (n+k-1)*P^{(k)}_{n-2}
  /// - P^{(k)}_n = 0 for n < k
  /// - P^{(k)}_k = (2k-1)!! (double factorial)
  ///
  /// For transformed interval [low, high], derivatives are scaled by
  /// (2/(high-low))^k
  template <TensorLike Input, TensorLike Output>
  void DiffK(const Input& X, Output& dY, int k) const {
    MDECPP_VERIFY(k >= 0, "Derivative order must be non-negative");

    const int batch_size = X.GetSize() / this->n_dims_;
    T* dY_data = dY.Write(dY.UseDevice());

    if (k == 0) {
      // Zero-th derivative is just evaluation
      this->EvalImpl(X, dY);
      return;
    }

    // All derivatives of order k for polynomials of degree < k are zero
    const int total_size = this->n_codims_ * batch_size;
    for (int i = 0; i < total_size; ++i) {
      dY_data[i] = T(0);
    }

    if (k > this->max_degree_) {
      // All derivatives are zero
      return;
    }

    const T* X_data = X.Read(X.UseDevice());
    const T deriv_scale = std::pow(scale_, k);  // Scale factor for derivatives

    // P^{(k)}_k(x) = (2k-1)!! * scale^k for standard polynomials
    // For normalized: multiply by normalization constant
    T double_factorial = T(1);
    for (int i = 1; i <= k; ++i) {
      double_factorial *= T(2 * i - 1);
    }

    T pk_k_value = double_factorial * deriv_scale;
    if (this->is_normalized_) {
      pk_k_value *= std::sqrt(T(2 * k + 1) / T(2));
    }

    // Set P^{(k)}_k = (2k-1)!! * scale^k for all points
    for (int i = 0; i < batch_size; ++i) {
      dY_data[k + i * this->n_codims_] = pk_k_value;
    }

    if (k + 1 > this->max_degree_) return;

    // P^{(k)}_{k+1}(x) using the recurrence or direct formula
    // For k-th derivative: P^{(k)}_{k+1}(x) = (2k+1)*x*P^{(k)}_k
    for (int i = 0; i < batch_size; ++i) {
      T x_transformed = scale_ * X_data[i * this->n_dims_] - shift_;
      T pk_kp1_value = T(2 * k + 1) * x_transformed * pk_k_value;

      if (this->is_normalized_) {
        pk_kp1_value *= std::sqrt(T(2 * k + 3) / T(2 * k + 1));
      }

      dY_data[(k + 1) + i * this->n_codims_] = pk_kp1_value;
    }

    if (k + 2 > this->max_degree_) return;

    // Use recurrence relation for n >= k+2:
    // (n-k)*P^{(k)}_n = (2n-1)*x*P^{(k)}_{n-1} - (n+k-1)*P^{(k)}_{n-2}
    for (int n = k + 2; n <= this->max_degree_; ++n) {
      for (int i = 0; i < batch_size; ++i) {
        T x_transformed = scale_ * X_data[i * this->n_dims_] - shift_;

        if (this->is_normalized_) {
          // Normalized recurrence
          T factor1 = T(2 * n - 1) * std::sqrt(T(2 * n + 1) / T(2 * n - 1));
          T factor2 = std::sqrt(T(2 * n + 1) / T(2 * n - 3));
          dY_data[n + i * this->n_codims_] =
              (factor1 * x_transformed *
                   dY_data[(n - 1) + i * this->n_codims_] -
               T(n + k - 1) * factor2 *
                   dY_data[(n - 2) + i * this->n_codims_]) /
              T(n - k);
        } else {
          // Standard recurrence
          dY_data[n + i * this->n_codims_] =
              (T(2 * n - 1) * x_transformed *
                   dY_data[(n - 1) + i * this->n_codims_] -
               T(n + k - 1) * dY_data[(n - 2) + i * this->n_codims_]) /
              T(n - k);
        }
      }
    }
  }

  /// @brief Update mass matrix when normalization changes
  void UpdateMassMatrix() {
    T* mass_data = this->mass_.Write(this->mass_.UseDevice());
    const T interval_scale = (high_ - low_) / T(2);
    for (int n = 0; n <= this->max_degree_; ++n) {
      if (this->is_normalized_) {
        mass_data[n] = T(1);
      } else {
        mass_data[n] = interval_scale * T(2) / T(2 * n + 1);
      }
    }
  }

 protected:
  /// @brief Compute first term (CRTP implementation)
  ///
  /// @tparam T Value type
  /// @param x Input value in [low, high]
  /// @return First term value
  T FirstImpl(T x) const {
    (void)x;  // Unused parameter (constant term)
    if (this->is_normalized_) {
      return T(1) / std::sqrt(T(2));
    } else {
      return T(1);
    }
  }

  /// @brief Compute Legendre recurrence coefficients (CRTP implementation)
  ///
  /// @tparam T Value type
  /// @param n Degree index
  /// @param a Output coefficient for x term
  /// @param b Output coefficient for constant term
  /// @param c Output coefficient for previous term
  void CalcCoefsImpl(int n, T& a, T& b, T& c) const {
    if (this->is_normalized_) {
      a = std::sqrt(T(2 * n + 1) / T(2 * n + 3)) * T(scale_);
      b = -a * T(shift_);
      c = -std::sqrt(T(2 * n - 1) / T(2 * n + 1));
    } else {
      a = T(2 * n + 1) / T(n + 1) * T(scale_);
      b = -a * T(shift_);
      c = -T(n) / T(n + 1);
    }
  }

 private:
  T low_;    ///< Lower bound of interval
  T high_;   ///< Upper bound of interval
  T scale_;  ///< Scaling factor for interval transformation: 2/(high-low)
  T shift_;  ///< Shift factor for interval transformation:
             ///< (high+low)/(high-low)
};

/// @brief Hermite orthogonal basis functions (CRTP)
///
/// HermiteBasis generates probabilist's Hermite polynomial basis functions
/// up to a specified maximum degree. The basis functions are orthogonal
/// on the interval (-∞, ∞) with weight function exp(-x²/2)/sqrt(2π).
///
/// The probabilist's Hermite polynomials satisfy the recurrence:
/// H_{n+1}(x) = x * H_n(x) - n * H_{n-1}(x)
template <FloatingPoint T>
class HermiteBasis : public OrthogonalPolynomialBasis<T, HermiteBasis<T>> {
 public:
  using Self = HermiteBasis<T>;
  using Base = OrthogonalPolynomialBasis<T, Self>;
  friend class OrthogonalPolynomialBasis<T, Self>;

 public:
  /// @brief Constructor
  ///
  /// @param max_degree Maximum polynomial degree
  /// @param is_normalized Flag indicating if basis is orthonormal
  explicit HermiteBasis(int max_degree, bool is_normalized = false)
      : Base(max_degree, is_normalized) {
    UpdateMassMatrix();
  }

  /// @brief Destructor
  ~HermiteBasis() = default;

  /// @brief Update mass matrix when normalization changes
  void UpdateMassMatrix() {
    T* mass_data = this->mass_.Write(this->mass_.UseDevice());
    for (int n = 0; n <= this->max_degree_; ++n) {
      if (this->is_normalized_) {
        mass_data[n] = T(1);
      } else {
        mass_data[n] = std::tgamma(T(n + 1));
      }
    }
  }

 protected:
  /// @brief Compute first term (CRTP implementation)
  ///
  /// @tparam T Value type
  /// @param x Input value
  /// @return First term value (always 1)
  T FirstImpl(T x) const {
    (void)x;  // Unused parameter
    return T(1);
  }

  /// @brief Compute Hermite recurrence coefficients (CRTP implementation)
  ///
  /// @tparam T Value type
  /// @param n Degree index
  /// @param a Output coefficient for x term
  /// @param b Output coefficient for constant term
  /// @param c Output coefficient for previous term
  void CalcCoefsImpl(int n, T& a, T& b, T& c) const {
    if (this->is_normalized_) {
      a = T(1) / std::sqrt(T(n + 1));
      b = T(0);
      c = -std::sqrt(T(n) / T(n + 1));
    } else {
      a = T(1);
      b = T(0);
      c = -T(n);
    }
  }
};

/// @brief Chebyshev orthogonal basis functions (CRTP)
///
/// ChebyshevBasis generates Chebyshev polynomial basis functions of the
/// first kind up to a specified maximum degree. The basis functions are
/// orthogonal on the interval [low, high] with weight function 1/sqrt(1-x²).
///
/// The Chebyshev polynomials of the first kind on [-1, 1] satisfy the
/// recurrence: T_{n+1}(x) = 2x * T_n(x) - T_{n-1}(x)
template <FloatingPoint T>
class ChebyshevBasis : public OrthogonalPolynomialBasis<T, ChebyshevBasis<T>> {
 public:
  using Self = ChebyshevBasis<T>;
  using Base = OrthogonalPolynomialBasis<T, Self>;
  friend class OrthogonalPolynomialBasis<T, Self>;

 public:
  /// @brief Constructor
  ///
  /// @param max_degree Maximum polynomial degree
  /// @param low Lower bound of interval (default: -1)
  /// @param high Upper bound of interval (default: 1)
  /// @param is_normalized Flag indicating if basis is orthonormal
  explicit ChebyshevBasis(int max_degree, T low = T(-1), T high = T(1),
                          bool is_normalized = false)
      : Base(max_degree, is_normalized),
        low_(low),
        high_(high),
        scale_(T(2) / (high - low)),
        shift_((high + low) / (high - low)) {
    UpdateMassMatrix();
  }

  /// @brief Destructor
  ~ChebyshevBasis() = default;

  /// @brief Get interval bounds
  T GetLow() const { return low_; }
  T GetHigh() const { return high_; }

  /// @brief Update mass matrix when normalization changes
  void UpdateMassMatrix() {
    T* mass_data = this->mass_.Write(this->mass_.UseDevice());
    const T interval_scale = (high_ - low_) / T(2);
    for (int n = 0; n <= this->max_degree_; ++n) {
      if (this->is_normalized_) {
        if (n == 0) {
          mass_data[n] = T(1) / T(2);
        } else {
          mass_data[n] = T(1);
        }
      } else {
        if (n == 0) {
          mass_data[n] = interval_scale * T(M_PI) / T(2);
        } else {
          mass_data[n] = interval_scale * T(M_PI);
        }
      }
    }
  }

 protected:
  /// @brief Compute first term (CRTP implementation)
  ///
  /// @tparam T Value type
  /// @param x Input value in [low, high]
  /// @return First term value
  T FirstImpl(T x) const {
    (void)x;  // Unused parameter (constant term)
    if (this->is_normalized_) {
      return T(1) / std::sqrt(T(M_PI));
    } else {
      return T(1);
    }
  }

  /// @brief Compute Chebyshev recurrence coefficients (CRTP implementation)
  ///
  /// @tparam T Value type
  /// @param n Degree index
  /// @param a Output coefficient for x term
  /// @param b Output coefficient for constant term
  /// @param c Output coefficient for previous term
  void CalcCoefsImpl(int n, T& a, T& b, T& c) const {
    if (this->is_normalized_) {
      if (n == 0) {
        T norm = T(1) / std::sqrt(T(2));
        a = norm * T(scale_);
        b = -norm * T(shift_);
        c = T(0);
      } else {
        a = std::sqrt(T(2)) * T(scale_);
        b = -a * T(shift_);
        c = -T(1) / std::sqrt(T(2));
      }
    } else {
      if (n == 0) {
        a = T(scale_);
        b = -T(shift_);
        c = T(0);
      } else {
        a = T(2) * T(scale_);
        b = -a * T(shift_);
        c = -T(1);
      }
    }
  }

 private:
  T low_;    ///< Lower bound of interval
  T high_;   ///< Upper bound of interval
  T scale_;  ///< Scaling factor for interval transformation: 2/(high-low)
  T shift_;  ///< Shift factor for interval transformation:
             ///< (high+low)/(high-low)
};

/// @brief Fourier basis functions (CRTP)
///
/// FourierBasis generates trigonometric basis functions consisting of
/// sine and cosine terms up to a specified maximum frequency. The basis
/// functions are {1, cos(ω*x), sin(ω*x), cos(2ω*x), sin(2ω*x), ..., cos(kω*x),
/// sin(kω*x)} where ω = 2π/(high-low).
///
/// For max_freq = k, the number of basis functions is 2k + 1.
template <FloatingPoint T>
class FourierBasis : public OrthogonalBasis<T, FourierBasis<T>> {
 public:
  using Self = FourierBasis<T>;
  using Base = OrthogonalBasis<T, Self>;
  friend class OrthogonalBasis<T, Self>;
  friend class Basis<Self>;

 public:
  /// @brief Constructor
  ///
  /// @param max_freq Maximum frequency k
  /// @param low Lower bound of interval (default: 0)
  /// @param high Upper bound of interval (default: 2π)
  /// @param is_normalized Flag indicating if basis is orthonormal
  explicit FourierBasis(int max_freq, T low = T(0), T high = T(2) * T(M_PI),
                        bool is_normalized = false)
      : Base(1, 2 * max_freq + 1, is_normalized),
        max_freq_(max_freq),
        low_(low),
        high_(high),
        omega_(T(2) * T(M_PI) / (high - low)),
        shift_(low) {
    UpdateMassMatrix();
  }

  /// @brief Destructor
  ~FourierBasis() = default;

  /// @brief Get maximum frequency
  int GetMaxFreq() const { return max_freq_; }

  /// @brief Get interval bounds
  T GetLow() const { return low_; }
  T GetHigh() const { return high_; }

  /// @brief Update mass matrix when normalization changes
  void UpdateMassMatrix() {
    T* mass_data = this->mass_.Write(this->mass_.UseDevice());
    const T interval_length = high_ - low_;
    for (int n = 0; n <= max_freq_; ++n) {
      if (this->is_normalized_) {
        if (n == 0) {
          mass_data[0] = T(1);
        } else {
          mass_data[2 * n - 1] = T(1) / T(2);
          mass_data[2 * n] = T(1) / T(2);
        }
      } else {
        if (n == 0) {
          mass_data[0] = interval_length;
        } else {
          mass_data[2 * n - 1] = interval_length / T(2);
          mass_data[2 * n] = interval_length / T(2);
        }
      }
    }
  }

 protected:
  /// @brief Evaluation implementation via static dispatch (CRTP)
  ///
  /// @tparam Input Input array type
  /// @tparam Output Output array type
  /// @param X Input data (n_dims × batch_size)
  /// @param Y Output data (n_codims × batch_size)
  ///
  /// Evaluates: Y[0][i] = 1, Y[2k-1][i] = cos(kω(x-shift)), Y[2k][i] =
  /// sin(kω(x-shift))
  template <TensorLike Input, TensorLike Output>
  void EvalImpl(const Input& X, Output& Y) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read(X.UseDevice());
    T* Y_data = Y.Write(Y.UseDevice());

    // Constant term
    for (int i = 0; i < batch_size; ++i) {
      Y_data[i * this->n_codims_] = T(1);
    }

    // Sine and cosine terms
    for (int k = 1; k <= max_freq_; ++k) {
      for (int i = 0; i < batch_size; ++i) {
        T arg = T(k) * T(omega_) * (X_data[i * this->n_dims_] - T(shift_));
        Y_data[(2 * k - 1) + i * this->n_codims_] =
            std::cos(arg);  // cos(kω(x-shift))
        Y_data[(2 * k) + i * this->n_codims_] =
            std::sin(arg);  // sin(kω(x-shift))
      }
    }
  }

  /// @brief Derivative implementation via static dispatch (CRTP)
  ///
  /// @tparam Input Input array type
  /// @tparam Output Output array type
  /// @param X Input data (n_dims × batch_size)
  /// @param dY Output derivative data (n_codims × batch_size)
  /// @param dim Dimension index for partial derivative
  ///
  /// Computes derivatives: dY[0]/dx = 0, dY[2k-1]/dx = -kω*sin(kω(x-shift)),
  /// dY[2k]/dx = kω*cos(kω(x-shift))
  template <TensorLike Input, TensorLike Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read(X.UseDevice());
    T* dY_data = dY.Write(dY.UseDevice());

    if (dim != 0) {
      // For 1D basis, derivatives with respect to other dimensions are zero
      for (int i = 0; i < this->n_codims_ * batch_size; ++i) {
        dY_data[i] = T(0);
      }
      return;
    }

    // Constant term derivative is zero
    for (int i = 0; i < batch_size; ++i) {
      dY_data[i * this->n_codims_] = T(0);
    }

    // Derivatives of sine and cosine terms
    for (int k = 1; k <= max_freq_; ++k) {
      for (int i = 0; i < batch_size; ++i) {
        T arg = T(k) * T(omega_) * (X_data[i * this->n_dims_] - T(shift_));
        T k_omega = T(k) * T(omega_);
        dY_data[(2 * k - 1) + i * this->n_codims_] =
            -k_omega * std::sin(arg);  // d(cos(kω(x-shift)))/dx
        dY_data[(2 * k) + i * this->n_codims_] =
            k_omega * std::cos(arg);  // d(sin(kω(x-shift)))/dx
      }
    }
  }

 private:
  int max_freq_;  ///< Maximum frequency
  T low_;         ///< Lower bound of interval
  T high_;        ///< Upper bound of interval
  T omega_;       ///< Angular frequency: 2π/(high-low)
  T shift_;       ///< Interval shift: low
};

/// @brief Spherical harmonic basis functions
///
/// SphericalHarmonicBasis generates real spherical harmonic basis functions
/// up to a specified maximum degree. Input is 2D (θ, φ) where θ ∈ [0, π]
/// is the polar angle and φ ∈ [0, 2π) is the azimuthal angle.
///
/// For max_degree = l, the number of basis functions is (l+1)².
/// The basis includes all Y_l^m for l = 0, ..., max_degree and m = -l, ...,
/// l.
template <FloatingPoint T>
class SphericalHarmonicBasis
    : public OrthogonalBasis<T, SphericalHarmonicBasis<T>> {
 public:
  using Self = SphericalHarmonicBasis<T>;
  using Base = OrthogonalBasis<T, Self>;
  friend class OrthogonalBasis<T, Self>;
  friend class Basis<Self>;

 public:
  /// @brief Constructor
  ///
  /// @param max_degree Maximum degree l
  /// @param is_normalized Flag indicating if basis is orthonormal
  explicit SphericalHarmonicBasis(int max_degree, bool is_normalized = false)
      : Base(2, (max_degree + 1) * (max_degree + 1), is_normalized),
        max_degree_(max_degree) {
    UpdateMassMatrix();
  }

  /// @brief Destructor
  ~SphericalHarmonicBasis() = default;

  /// @brief Get maximum degree
  int GetMaxDegree() const { return max_degree_; }

  /// @brief Update mass matrix when normalization changes
  void UpdateMassMatrix() {
    T* mass_data = this->mass_.Write();
    for (int l = 0; l <= max_degree_; ++l) {
      for (int m = -l; m <= l; ++m) {
        int idx = l * l + l + m;  // Index mapping
        if (this->is_normalized_) {
          mass_data[idx] = T(1);
        } else {
          mass_data[idx] = (T(4) * T(M_PI)) / T(2 * l + 1);
        }
      }
    }
  }

 protected:
  /// @brief Evaluation implementation via static dispatch (CRTP)
  ///
  /// @tparam Input Input array type
  /// @tparam Output Output array type
  /// @param X Input data where X[0][i] = θ, X[1][i] = φ
  /// @param Y Output data (n_codims × batch_size)
  ///
  /// Evaluates real spherical harmonics Y_l^m(θ, φ)
  template <TensorLike Input, TensorLike Output>
  void EvalImpl(const Input& X, Output& Y) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read(X.UseDevice());
    T* Y_data = Y.Write(Y.UseDevice());

    for (int i = 0; i < batch_size; ++i) {
      T theta = X_data[0 + i * this->n_dims_];
      T phi = X_data[1 + i * this->n_dims_];
      T cos_theta = std::cos(theta);

      int idx = 0;

      // Loop over degrees l = 0, 1, 2, ..., max_degree
      DVector<T> P_lm(max_degree_ + 1);
      for (int l = 0; l <= max_degree_; ++l) {
        // Compute associated Legendre polynomials P_l^m(cos(θ))
        // for m = 0, 1, ..., l
        CalcAssociatedLegendre(l, cos_theta, P_lm.Write(P_lm.UseDevice()));

        // m = 0 (zonal harmonics)
        Y_data[idx + i * this->n_codims_] =
            CalcNormalizationFactor(l, 0) * P_lm[0];
        idx++;

        // m > 0 (tesseral and sectoral harmonics)
        for (int m = 1; m <= l; ++m) {
          T norm = CalcNormalizationFactor(l, m);
          Y_data[idx + i * this->n_codims_] =
              norm * P_lm[m] * std::cos(T(m) * phi);
          idx++;
          Y_data[idx + i * this->n_codims_] =
              norm * P_lm[m] * std::sin(T(m) * phi);
          idx++;
        }
      }
    }
  }

  // /// @brief Derivative implementation via static dispatch (CRTP)
  // ///
  // /// @tparam Input Input array type
  // /// @tparam Output Output array type
  // /// @param X Input data (n_dims × batch_size)
  // /// @param dY Output derivative data (n_codims × batch_size)
  // /// @param dim Dimension index for partial derivative (0 for θ, 1 for φ)
  // ///
  // /// Stub implementation - uses numerical differentiation
  // template <TensorLike Input, TensorLike Output>
  // void DiffImpl(const Input& X, Output& dY, int dim) const {
  //   const int batch_size = X.GetSize() / this->n_dims_;
  //   T* dY_data = dY.Write(dY.UseDevice());

  //   // Stub: set derivatives to zero (should be implemented properly)
  //   for (int i = 0; i < this->n_codims_ * batch_size; ++i) {
  //     dY_data[i] = T(0);
  //   }
  // }

 private:
  int max_degree_;  ///< Maximum degree

  /// @brief Compute associated Legendre polynomials P_l^m(x) for m = 0, ...,
  /// l
  ///
  /// @param l Degree
  /// @param x Argument (cos(θ))
  /// @param P_lm Output array of size l+1
  void CalcAssociatedLegendre(int l, T x, T* P_lm) const {
    // P_l^l(x) = (-1)^l * (2l-1)!! * (1-x²)^(l/2)
    T sin_theta_sq = T(1) - x * x;
    T P_ll = T(1);
    T fact = T(1);

    for (int m = 1; m <= l; ++m) {
      P_ll *= -fact * std::sqrt(sin_theta_sq);
      fact += T(2);
    }
    P_lm[l] = P_ll;

    if (l == 0) return;

    // P_l^(l-1)(x) = x * (2l-1) * P_(l-1)^(l-1)(x)
    T P_lm1 = x * T(2 * l - 1) * P_ll;
    if (l > 1) {
      T P_lm2 = P_ll;
      for (int m = l - 2; m >= 0; --m) {
        P_lm[m + 1] = P_lm1;
        // P_l^m(x) = [(2l-1)*x*P_(l-1)^m(x) - (l+m-1)*P_(l-2)^m(x)] / (l-m)
        T P_current =
            (x * T(2 * l - 1) * P_lm1 - T(l + m + 1) * P_lm2) / (T(l - m - 1));
        P_lm2 = P_lm1;
        P_lm1 = P_current;
      }
    }
    P_lm[0] = P_lm1;
  }

  /// @brief Compute normalization factor for Y_l^m
  ///
  /// @param l Degree
  /// @param m Order
  /// @return Normalization factor
  T CalcNormalizationFactor(int l, int m) const {
    // N_l^m = sqrt[(2l+1)/(4π) * (l-m)!/(l+m)!]
    T factor = T(2 * l + 1) / (T(4) * T(M_PI));

    // Compute (l-m)!/(l+m)! = 1/[(l-m+1)*(l-m+2)*...*(l+m)]
    for (int k = l - m + 1; k <= l + m; ++k) {
      factor /= T(k);
    }

    return std::sqrt(factor);
  }
};

/// @brief Base class for interpolation-based basis functions (CRTP)
///
/// InterpolateBasis provides common infrastructure for basis functions
/// defined at a set of prescribed nodes/centers. This includes storage
/// and management of node locations.
///
/// @tparam T Numeric type (e.g., double, float)
/// @tparam Derived The derived class type (CRTP pattern)
template <FloatingPoint T, typename Derived>
class InterpolateBasis : public Basis<Derived> {
 public:
  using Self = InterpolateBasis<T, Derived>;
  using Base = Basis<Derived>;

 protected:
  /// @brief Constructor
  ///
  /// @param nodes Matrix of node locations (n_dims × n_codims)
  template <typename Matrix>
  explicit InterpolateBasis(const Matrix& nodes)
      : Base(nodes.GetExtent(0), nodes.GetExtent(1)),
        nodes_(nodes.GetExtent(0), nodes.GetExtent(1)) {
    // Copy nodes
    T* nodes_data = nodes_.Write();
    const T* input_nodes = nodes.Read();
    const int total_size = nodes.GetSize();
    for (int i = 0; i < total_size; ++i) {
      nodes_data[i] = input_nodes[i];
    }
  }

  /// @brief Destructor
  ~InterpolateBasis() = default;

 public:
  /// @brief Get nodes
  const DMatrix<T>& GetNodes() const { return nodes_; }

  /// @brief Set new nodes
  ///
  /// @param nodes New node locations (n_dims × n_codims)
  template <typename Matrix>
  void SetNodes(const Matrix& nodes) {
    MDECPP_VERIFY(nodes.GetExtent(0) == this->n_dims_,
                  "Node dimension must match n_dims");
    MDECPP_VERIFY(nodes.GetExtent(1) == this->n_codims_,
                  "Number of nodes must match n_codims");

    T* nodes_data = nodes_.Write();
    const T* input_nodes = nodes.Read();
    const int total_size = nodes.GetSize();
    for (int i = 0; i < total_size; ++i) {
      nodes_data[i] = input_nodes[i];
    }
  }

 protected:
  DMatrix<T> nodes_;  ///< Node locations (n_dims × n_codims)
};

/// @brief Radial basis function (RBF) (CRTP)
///
/// RadialBasis generates radial basis functions centered at specified
/// locations. Common kernels include Gaussian, multiquadric, and inverse
/// multiquadric. Input dimension is arbitrary.
///
/// @tparam T Numeric type (e.g., double, float)
template <FloatingPoint T>
class RadialBasis : public InterpolateBasis<T, RadialBasis<T>> {
 public:
  using Self = RadialBasis<T>;
  using Base = InterpolateBasis<T, Self>;
  friend class InterpolateBasis<T, Self>;
  friend class Basis<Self>;

 public:
  /// @brief RBF kernel types
  enum class Kernel {
    kGaussian,             ///< exp(-ε²r²)
    kMultiquadric,         ///< sqrt(1 + ε²r²)
    kInverseMultiquadric,  ///< 1/sqrt(1 + ε²r²)
    kThinPlateSpline       ///< r² log(r)
  };

  /// @brief Constructor
  ///
  /// @param nodes Matrix of node locations (n_dims × n_codims)
  /// @param epsilon Shape parameter
  /// @param kernel Kernel type
  template <typename Matrix>
  explicit RadialBasis(const Matrix& nodes, T epsilon = T(1),
                       Kernel kernel = Kernel::kGaussian)
      : Base(nodes), epsilon_(epsilon), kernel_(kernel) {}

  /// @brief Destructor
  ~RadialBasis() = default;

  /// @brief Get shape parameter
  T Epsilon() const { return epsilon_; }

  /// @brief Get kernel type
  Kernel GetKernel() const { return kernel_; }

 protected:
  /// @brief Evaluation implementation via static dispatch (CRTP)
  ///
  /// @tparam Input Input array type
  /// @tparam Output Output array type
  /// @param X Input data (n_dims × batch_size)
  /// @param Y Output data (n_codims × batch_size)
  ///
  /// Evaluates RBF kernel φ(||x - c_i||) for each center c_i
  template <TensorLike Input, TensorLike Output>
  void EvalImpl(const Input& X, Output& Y) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read(X.UseDevice());
    T* Y_data = Y.Write(Y.UseDevice());
    const T* nodes_data = this->nodes_.Read();

    for (int i = 0; i < batch_size; ++i) {
      for (int j = 0; j < this->n_codims_; ++j) {
        // Compute distance r = ||X[:][i] - nodes_[j]||
        T r_sq = T(0);
        for (int k = 0; k < this->n_dims_; ++k) {
          T diff =
              X_data[k + i * this->n_dims_] - nodes_data[k + j * this->n_dims_];
          r_sq += diff * diff;
        }
        T r = std::sqrt(r_sq);

        // Evaluate kernel
        Y_data[j + i * this->n_codims_] = CalcKernel(r);
      }
    }
  }

  // /// @brief Derivative implementation via static dispatch (CRTP)
  // ///
  // /// @tparam Input Input array type
  // /// @tparam Output Output array type
  // /// @param X Input data (n_dims × batch_size)
  // /// @param dY Output derivative data (n_codims × batch_size)
  // /// @param dim Dimension index for partial derivative
  // ///
  // /// Stub implementation - sets derivatives to zero (should be implemented)
  // template <TensorLike Input, TensorLike Output>
  // void DiffImpl(const Input& X, Output& dY, int dim) const {
  //   (void)X;
  //   (void)dim;
  //   const int batch_size = X.GetSize() / this->n_dims_;
  //   T* dY_data = dY.Write(Y.UseDevice());

  //   // Stub: set derivatives to zero (should be implemented properly)
  //   for (int i = 0; i < this->n_codims_ * batch_size; ++i) {
  //     dY_data[i] = T(0);
  //   }
  // }

 private:
  T epsilon_;      ///< Shape parameter
  Kernel kernel_;  ///< Kernel type

  /// @brief Evaluate RBF kernel at distance r
  ///
  /// @param r Distance from center
  /// @return Kernel value
  T CalcKernel(T r) const {
    T eps_r = epsilon_ * r;
    T eps_r_sq = eps_r * eps_r;

    switch (kernel_) {
      case Kernel::kGaussian:
        return std::exp(-eps_r_sq);

      case Kernel::kMultiquadric:
        return std::sqrt(T(1) + eps_r_sq);

      case Kernel::kInverseMultiquadric:
        return T(1) / std::sqrt(T(1) + eps_r_sq);

      case Kernel::kThinPlateSpline:
        if (r < T(1e-10)) {
          return T(0);
        }
        return r * r * std::log(r);

      default:
        return T(0);
    }
  }
};

/// @brief Cardinal basis using barycentric interpolation (CRTP)
///
/// CardinalBasis provides cardinal interpolation basis functions
/// using barycentric coordinates for efficient evaluation. Given a set of
/// node points, this basis produces functions that are 1 at their corresponding
/// node and 0 at all other nodes.
///
/// The barycentric formula provides numerically stable and efficient
/// evaluation: For basis function i at point x:
///   φ_i(x) = (w_i / ||x - x_i||) / Σ_j (w_j / ||x - x_j||)
/// where w_i are barycentric weights computed from inter-node distances.
///
/// @tparam T Numeric type (e.g., double, float)
template <FloatingPoint T>
class CardinalBasis : public InterpolateBasis<T, CardinalBasis<T>> {
 public:
  using Self = CardinalBasis<T>;
  using Base = InterpolateBasis<T, Self>;
  friend class InterpolateBasis<T, Self>;
  friend class Basis<Self>;

 public:
  /// @brief Constructor
  ///
  /// @param nodes Matrix of node locations (n_dims × n_nodes)
  template <typename Matrix>
  explicit CardinalBasis(const Matrix& nodes)
      : Base(nodes), weights_(this->n_codims_) {
    // Compute barycentric weights
    UpdateWeights();
  }

  /// @brief Destructor
  ~CardinalBasis() = default;

  /// @brief Get barycentric weights
  const DVector<T>& GetWeights() const { return weights_; }

  /// @brief Set new nodes and update weights
  ///
  /// @param nodes New node locations (n_dims × n_codims)
  template <MatrixLike Matrix>
  void SetNodes(const Matrix& nodes) {
    MDECPP_VERIFY(nodes.GetSize() == this->n_dims_ * this->n_codims_,
                  "Node array size must match n_dims * n_codims");

    this->nodes_.CopyFrom(nodes);
    UpdateWeights();
  }

 protected:
  /// @brief Evaluation implementation via static dispatch (CRTP)
  ///
  /// @tparam Input Input array type
  /// @tparam Output Output array type
  /// @param X Input data (n_dims × batch_size)
  /// @param Y Output data (n_codims × batch_size)
  ///
  /// Evaluates cardinal basis functions using barycentric formula:
  /// φ_i(x) = (w_i / ||x - x_i||) / Σ_j (w_j / ||x - x_j||)
  /// When x coincides with node i, φ_i(x) = 1 and all others are 0.
  template <TensorLike Input, TensorLike Output>
  void EvalImpl(const Input& X, Output& Y) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read(X.UseDevice());
    T* Y_data = Y.Write(Y.UseDevice());
    const T* nodes_data = this->nodes_.Read(this->nodes_.UseDevice());
    const T* weights_data = weights_.Read(weights_.UseDevice());

    // For each evaluation point
    for (int i = 0; i < batch_size; ++i) {
      // Compute distances to all nodes and apply barycentric formula
      T sum_P = T(0);
      bool exact_match = false;
      int match_idx = -1;

      // First pass: compute P_j = w_j / ||x - x_j|| and check for exact matches
      for (int j = 0; j < this->n_codims_; ++j) {
        T dist_sq = T(0);
        for (int k = 0; k < this->n_dims_; ++k) {
          T diff =
              X_data[k + i * this->n_dims_] - nodes_data[k + j * this->n_dims_];
          dist_sq += diff * diff;
        }

        if (dist_sq < T(1e-14)) {
          // Exact match with node j
          exact_match = true;
          match_idx = j;
          break;
        }

        T dist = std::sqrt(dist_sq);
        T P_j = weights_data[j] / dist;
        Y_data[j + i * this->n_codims_] = P_j;
        sum_P += P_j;
      }

      if (exact_match) {
        // Set basis function to 1 at matching node, 0 elsewhere
        for (int j = 0; j < this->n_codims_; ++j) {
          Y_data[j + i * this->n_codims_] = (j == match_idx) ? T(1) : T(0);
        }
      } else {
        // Normalize: φ_j = P_j / Σ P_k
        for (int j = 0; j < this->n_codims_; ++j) {
          Y_data[j + i * this->n_codims_] /= sum_P;
        }
      }
    }
  }

  // /// @brief Derivative implementation via static dispatch (CRTP)
  // ///
  // /// @tparam Input Input array type
  // /// @tparam Output Output array type
  // /// @param X Input data (n_dims × batch_size)
  // /// @param dY Output derivative data (n_codims × batch_size)
  // /// @param dim Dimension index for partial derivative
  // ///
  // /// Stub implementation - sets derivatives to zero (should be implemented)
  // template <TensorLike Input, TensorLike Output>
  // void DiffImpl(const Input& X, Output& dY, int dim) const {
  //   (void)X;
  //   (void)dim;
  //   const int batch_size = X.GetSize() / this->n_dims_;
  //   T* dY_data = dY.Write(Y.UseDevice());

  //   // Stub: set derivatives to zero (should be implemented properly)
  //   for (int i = 0; i < this->n_codims_ * batch_size; ++i) {
  //     dY_data[i] = T(0);
  //   }
  // }

 private:
  DVector<T> weights_;  ///< Barycentric weights (n_nodes)

  /// @brief Compute barycentric weights for interpolation
  ///
  /// Weights are computed as reciprocals of products of inter-node distances:
  /// w_i = 1 / Π_{j≠i} ||x_i - x_j||
  ///
  /// This computation is O(n²) in the number of nodes.
  void UpdateWeights() {
    const T* nodes_data = this->nodes_.Read(this->nodes_.UseDevice());
    T* weights_data = weights_.Write(this->weights_.UseDevice());

    for (int i = 0; i < this->n_codims_; ++i) {
      T weight_product = T(1);

      for (int j = 0; j < this->n_codims_; ++j) {
        if (i == j) continue;

        // Compute distance ||x_i - x_j||
        T dist_sq = T(0);
        for (int k = 0; k < this->n_dims_; ++k) {
          T diff = nodes_data[k + i * this->n_dims_] -
                   nodes_data[k + j * this->n_dims_];
          dist_sq += diff * diff;
        }

        T dist = std::sqrt(dist_sq);
        MDECPP_VERIFY(dist > T(1e-14),
                      "Duplicate nodes detected - nodes must be distinct");
        weight_product *= dist;
      }

      weights_data[i] = T(1) / weight_product;
    }
  }
};

}  // namespace mdecpp

#endif  // MDECPP_BASIS_H_
