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
#include "./operator.h"

namespace mdecpp {

/// @brief Abstract base class for all basis functions (CRTP)
///
/// Basis extends Operator with additional functionality for basis-specific
/// operations. This provides a unified interface for evaluating basis
/// functions using pure CRTP for zero-overhead static polymorphism.
///
/// Derived classes should override EvalImpl and DiffImpl:
/// - template<typename Input, typename Output>
///   void EvalImpl(const Input& X, Output& Y) const
/// - template<typename Input, typename Output>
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
};

/// @brief Base class for orthogonal basis functions with mass matrix (CRTP)
///
/// OrthogonalBasis extends Basis with functionality specific to orthogonal
/// basis functions. It stores a mass diagonal matrix and supports runtime
/// configuration of normalization.
///
/// @tparam Derived The derived class type (CRTP pattern)
template <typename T, typename Derived>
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
/// - template<typename T> T FirstImpl(T x) const
/// - template<typename T> void CalcCoefsImpl(int n, T& a, T& b,
/// T& c) const
/// - void UpdateMassMatrix() - to recompute mass when normalization changes
///
/// @tparam Derived The derived class type (CRTP pattern)
template <typename T, typename Derived>
class OrthogonalPolynomialBasis : public OrthogonalBasis<T, Derived> {
 public:
  using Self = OrthogonalPolynomialBasis<T, Derived>;
  using Base = OrthogonalBasis<T, Derived>;
  friend class OrthogonalBasis<T, Derived>;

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
  template <typename Input, typename Output>
  void EvalImpl(const Input& X, Output& Y) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read();
    T* Y_data = Y.Write();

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
  template <typename Input, typename Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read();
    T* dY_data = dY.Write();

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
    T* Y_data = Y_temp.Write();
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
template <typename T>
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

  /// @brief Update mass matrix when normalization changes
  void UpdateMassMatrix() {
    T* mass_data = this->mass_.Write();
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
template <typename T>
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
    T* mass_data = this->mass_.Write();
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
template <typename T>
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
    T* mass_data = this->mass_.Write();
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
template <typename T>
class FourierBasis : public OrthogonalBasis<T, FourierBasis<T>> {
 public:
  using Self = FourierBasis<T>;
  using Base = OrthogonalBasis<T, Self>;
  friend class OrthogonalBasis<T, Self>;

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
    T* mass_data = this->mass_.Write();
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
  template <typename Input, typename Output>
  void EvalImpl(const Input& X, Output& Y) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read();
    T* Y_data = Y.Write();

    // Constant term
    for (int i = 0; i < batch_size; ++i) {
      Y_data[i * this->n_codims_] = T(1);
    }

    // Sine and cosine terms
    for (int k = 1; k <= max_freq_; ++k) {
      for (int i = 0; i < batch_size; ++i) {
        T arg = static_cast<T>(k) * T(omega_) *
                (X_data[i * this->n_dims_] - T(shift_));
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
  template <typename Input, typename Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read();
    T* dY_data = dY.Write();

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
template <typename T>
class SphericalHarmonicBasis
    : public OrthogonalBasis<T, SphericalHarmonicBasis<T>> {
 public:
  using Self = SphericalHarmonicBasis<T>;
  using Base = OrthogonalBasis<T, Self>;
  friend class OrthogonalBasis<T, Self>;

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
  template <typename Input, typename Output>
  void EvalImpl(const Input& X, Output& Y) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read();
    T* Y_data = Y.Write();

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

  /// @brief Derivative implementation via static dispatch (CRTP)
  ///
  /// @tparam Input Input array type
  /// @tparam Output Output array type
  /// @param X Input data (n_dims × batch_size)
  /// @param dY Output derivative data (n_codims × batch_size)
  /// @param dim Dimension index for partial derivative (0 for θ, 1 for φ)
  ///
  /// Stub implementation - uses numerical differentiation
  template <typename Input, typename Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    T* dY_data = dY.Write();

    // Stub: set derivatives to zero (should be implemented properly)
    for (int i = 0; i < this->n_codims_ * batch_size; ++i) {
      dY_data[i] = T(0);
    }
  }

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

/// @brief Radial basis function (RBF) (CRTP)
///
/// RadialBasis generates radial basis functions centered at specified
/// locations. Common kernels include Gaussian, multiquadric, and inverse
/// multiquadric. Input dimension is arbitrary.
///
/// @tparam T Numeric type (e.g., double, float)
template <typename T>
class RadialBasis : public Basis<RadialBasis<T>> {
 public:
  using Self = RadialBasis<T>;
  using Base = Basis<Self>;
  friend class Basis<Self>;

 public:
  /// @brief RBF kernel types
  enum class KernelType {
    kGaussian,             ///< exp(-ε²r²)
    kMultiquadric,         ///< sqrt(1 + ε²r²)
    kInverseMultiquadric,  ///< 1/sqrt(1 + ε²r²)
    kThinPlateSpline       ///< r² log(r)
  };

  /// @brief Constructor
  ///
  /// @param n_dims Input dimension
  /// @param n_centers Number of RBF centers
  /// @param centers Matrix of center locations (n_centers × n_dims)
  /// @param epsilon Shape parameter
  /// @param kernel Kernel type
  template <typename CenterArray>
  RadialBasis(int n_dims, int n_centers, const CenterArray& centers,
              T epsilon = T(1), KernelType kernel = KernelType::kGaussian)
      : Base(n_dims, n_centers),
        n_centers_(n_centers),
        epsilon_(epsilon),
        kernel_type_(kernel),
        centers_(n_centers, n_dims) {
    // Copy centers
    T* centers_data = centers_.Write();
    const T* input_centers = centers.Read();
    const int total_size = n_centers * n_dims;
    for (int i = 0; i < total_size; ++i) {
      centers_data[i] = input_centers[i];
    }
  }

  /// @brief Destructor
  ~RadialBasis() = default;

  /// @brief Get number of centers
  int NCenters() const { return n_centers_; }

  /// @brief Get shape parameter
  T Epsilon() const { return epsilon_; }

  /// @brief Get kernel type
  KernelType GetKernel() const { return kernel_type_; }

 protected:
  /// @brief Evaluation implementation via static dispatch (CRTP)
  ///
  /// @param X_data Pointer to input data (n_dims × batch_size)
  /// @param Y_data Pointer to output data (n_codims × batch_size)
  /// @param batch_size Number of points to evaluate
  ///
  /// Evaluates RBF kernel φ(||x - c_i||) for each center c_i
  void DoEvalImpl(const T* X_data, T* Y_data, int batch_size) const {
    const T* centers_data = centers_.Read();

    for (int i = 0; i < batch_size; ++i) {
      for (int j = 0; j < n_centers_; ++j) {
        // Compute distance r = ||X[:][i] - centers_[j]||
        T r_sq = T(0);
        for (int k = 0; k < this->n_dims_; ++k) {
          T diff = X_data[k + i * this->n_dims_] -
                   centers_data[k + j * this->n_dims_];
          r_sq += diff * diff;
        }
        T r = std::sqrt(r_sq);

        // Evaluate kernel
        Y_data[j + i * this->n_codims_] = CalcKernel(r);
      }
    }
  }

  /// @brief Derivative implementation via static dispatch (CRTP)
  ///
  /// @param X_data Pointer to input data (n_dims × batch_size)
  /// @param dY_data Pointer to output derivative data (n_codims × batch_size)
  /// @param batch_size Number of points to evaluate
  /// @param dim Dimension index for partial derivative
  ///
  /// Stub implementation - sets derivatives to zero (should be implemented)
  void DoDiffImpl(const T* X_data, T* dY_data, int batch_size, int dim) const {
    // Stub: set derivatives to zero (should be implemented properly)
    for (int i = 0; i < this->n_codims_ * batch_size; ++i) {
      dY_data[i] = T(0);
    }
  }

 private:
  int n_centers_;           ///< Number of RBF centers
  T epsilon_;               ///< Shape parameter
  KernelType kernel_type_;  ///< Kernel type
  DMatrix<T> centers_;      ///< Center locations (n_centers × n_dims)

  /// @brief Evaluate RBF kernel at distance r
  ///
  /// @param r Distance from center
  /// @return Kernel value
  T CalcKernel(T r) const {
    T eps_r = epsilon_ * r;
    T eps_r_sq = eps_r * eps_r;

    switch (kernel_type_) {
      case KernelType::kGaussian:
        return std::exp(-eps_r_sq);

      case KernelType::kMultiquadric:
        return std::sqrt(T(1) + eps_r_sq);

      case KernelType::kInverseMultiquadric:
        return T(1) / std::sqrt(T(1) + eps_r_sq);

      case KernelType::kThinPlateSpline:
        if (r < T(1e-10)) {
          return T(0);
        }
        return r * r * std::log(r);

      default:
        return T(0);
    }
  }
};

}  // namespace mdecpp

#endif  // MDECPP_BASIS_H_
