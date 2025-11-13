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
#include "./mfunction.h"

namespace mdecpp {

/// @brief Abstract base class for all basis functions
///
/// Basis extends MFunction with additional functionality for basis-specific
/// operations. This provides a unified interface for evaluating basis
/// functions.
///
/// @tparam T Numeric type (e.g., double, float)
template <typename T>
class Basis : public MFunction<T> {
 public:
  /// @brief Constructor
  ///
  /// @param n_dims Number of input dimensions
  /// @param n_codims Number of basis functions (output dimensions)
  Basis(int n_dims, int n_codims) : MFunction<T>(n_dims, n_codims) {}

  /// @brief Virtual destructor
  virtual ~Basis() = default;
};

/// @brief Base class for orthogonal basis functions with mass matrix
///
/// OrthogonalBasis extends Basis with functionality specific to orthogonal
/// basis functions. It stores a mass diagonal matrix.
///
/// @tparam T Numeric type (e.g., double, float)
/// @tparam IsNormalized Flag indicating if basis is orthonormal
template <typename T, bool IsNormalized = false>
class OrthogonalBasis : public Basis<T> {
 public:
  /// @brief Constructor
  ///
  /// @param n_dims Number of input dimensions
  /// @param n_codims Number of basis functions
  OrthogonalBasis(int n_dims, int n_codims)
      : Basis<T>(n_dims, n_codims), mass_(n_codims) {
    // Initialize mass matrix to ones
    T* mass_data = mass_.Write();
    for (int i = 0; i < n_codims; ++i) {
      mass_data[i] = static_cast<T>(1);
    }
  }

  /// @brief Destructor
  virtual ~OrthogonalBasis() = default;

  /// @brief Get mass matrix diagonal
  const DVector<T>& Mass() const { return mass_; }

  /// @brief Check if the basis is orthonormal
  static constexpr bool IsOrthonormal() { return IsNormalized; }

 protected:
  DVector<T> mass_;  ///< Diagonal mass matrix
};

/// @brief Abstract base class for 1D orthogonal polynomial basis functions
///
/// OrthogonalPolynomialBasis provides a unified framework for generating
/// orthogonal polynomial basis functions using three-term recurrence relations.
/// Concrete subclasses implement specific polynomial families such as Legendre,
/// Chebyshev, and Hermite polynomials.
///
/// The three-term recurrence relation has the general form:
/// P_{n+1}(x) = (a_n * x + b_n) * P_n(x) + c_n * P_{n-1}(x)
///
/// @tparam T Numeric type (e.g., double, float)
template <typename T, bool IsNormalized = false>
class OrthogonalPolynomialBasis : public OrthogonalBasis<T, IsNormalized> {
 public:
  /// @brief Constructor for orthogonal polynomial basis
  ///
  /// @param max_degree Maximum polynomial degree
  explicit OrthogonalPolynomialBasis(int max_degree)
      : OrthogonalBasis<T, IsNormalized>(1, max_degree + 1),
        max_degree_(max_degree) {}

  /// @brief Virtual destructor
  virtual ~OrthogonalPolynomialBasis() = default;

  /// @brief Get maximum polynomial degree
  int MaxDegree() const { return max_degree_; }

 protected:
  /// @brief Implementation of basis function evaluation
  ///
  /// @param X Input tensor with shape (n_dims, batch_size)
  /// @param Y Output tensor with shape (n_codims, batch_size)
  ///
  /// Evaluates the basis values via three-term recurrence formula.
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> EvalImpl(
      const Input& X, Output& Y) const {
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
    ComputeCoefficients(0, a, b, c);
    for (int i = 0; i < batch_size; ++i) {
      Y_data[1 + i * this->n_codims_] = a * X_data[i * this->n_dims_] + b;
    }

    if (this->n_codims_ == 2) return;

    // Recurrence formula for k = 2, 3, ..., max_degree
    for (int k = 2; k <= max_degree_; ++k) {
      ComputeCoefficients(k - 1, a, b, c);
      for (int i = 0; i < batch_size; ++i) {
        Y_data[k + i * this->n_codims_] =
            (a * X_data[i * this->n_dims_] + b) *
                Y_data[(k - 1) + i * this->n_codims_] +
            c * Y_data[(k - 2) + i * this->n_codims_];
      }
    }
  }

  /// @brief Compute first term (to be overridden by subclasses)
  ///
  /// @param x Input value
  /// @return First term value
  virtual T First(T x) const = 0;

  /// @brief Compute coefficients for three-term recurrence relation
  ///
  /// @param n Degree index
  /// @param a Output coefficient for x term
  /// @param b Output coefficient for constant term
  /// @param c Output coefficient for previous term
  ///
  /// Returns the coefficients a, b, and c for the three-term recurrence
  /// relation at degree n. The recurrence relation is:
  /// P_{n+1}(x) = (a*x + b)*P_n(x) + c*P_{n-1}(x)
  virtual void ComputeCoefficients(int n, T& a, T& b, T& c) const = 0;

  int max_degree_;  ///< Maximum polynomial degree
};

/// @brief Legendre orthogonal basis functions
///
/// LegendreBasis generates Legendre polynomial basis functions up to
/// a specified maximum degree. The basis functions are orthogonal on
/// the interval [Low, High] with uniform weight function.
///
/// The Legendre polynomials on [-1, 1] satisfy the three-term recurrence
/// relation: P_{n+1}(x) = ((2n+1)*x * P_n(x) - n * P_{n-1}(x)) / (n+1)
///
/// @tparam T Numeric type (e.g., double, float)
/// @tparam IsNormalized Flag indicating if basis is orthonormal
/// @tparam Low Lower bound of interval (default: -1)
/// @tparam High Upper bound of interval (default: 1)
template <typename T, bool IsNormalized = false, int Low = -1, int High = 1>
class LegendreBasis : public OrthogonalPolynomialBasis<T, IsNormalized> {
 public:
  /// @brief Constructor
  ///
  /// @param max_degree Maximum polynomial degree
  explicit LegendreBasis(int max_degree)
      : OrthogonalPolynomialBasis<T, IsNormalized>(max_degree),
        scale_(static_cast<T>(2) / static_cast<T>(High - Low)),
        shift_(static_cast<T>(High + Low) / static_cast<T>(High - Low)) {
    T* mass_data = this->mass_.Write();
    const T interval_scale = static_cast<T>(High - Low) / static_cast<T>(2);
    for (int n = 0; n <= max_degree; ++n) {
      if constexpr (IsNormalized) {
        mass_data[n] = static_cast<T>(1);
      } else {
        mass_data[n] =
            interval_scale * static_cast<T>(2) / static_cast<T>(2 * n + 1);
      }
    }
  }

  /// @brief Destructor
  virtual ~LegendreBasis() = default;

 protected:
  /// @brief Compute first term
  ///
  /// @param x Input value in [Low, High]
  /// @return First term value
  T First(T x) const override {
    (void)x;  // Unused parameter (constant term)
    if constexpr (IsNormalized) {
      return static_cast<T>(1) / std::sqrt(static_cast<T>(2));
    } else {
      return static_cast<T>(1);
    }
  }

  /// @brief Compute Legendre recurrence coefficients
  ///
  /// @param n Degree index
  /// @param a Output coefficient for x term
  /// @param b Output coefficient for constant term
  /// @param c Output coefficient for previous term
  void ComputeCoefficients(int n, T& a, T& b, T& c) const override {
    if constexpr (IsNormalized) {
      a = std::sqrt(static_cast<T>(2 * n + 1) / static_cast<T>(2 * n + 3)) *
          scale_;
      b = -a * shift_;
      c = -std::sqrt(static_cast<T>(2 * n - 1) / static_cast<T>(2 * n + 1));
    } else {
      a = static_cast<T>(2 * n + 1) / static_cast<T>(n + 1) * scale_;
      b = -a * shift_;
      c = -static_cast<T>(n) / static_cast<T>(n + 1);
    }
  }

 private:
  T scale_;  ///< Scaling factor for interval transformation: 2/(High-Low)
  T shift_;  ///< Shift factor for interval transformation:
             ///< (High+Low)/(High-Low)
};

/// @brief Hermite orthogonal basis functions
///
/// HermiteBasis generates probabilist's Hermite polynomial basis functions
/// up to a specified maximum degree. The basis functions are orthogonal
/// on the interval (-∞, ∞) with weight function exp(-x²/2)/sqrt(2π).
///
/// The probabilist's Hermite polynomials satisfy the recurrence:
/// H_{n+1}(x) = x * H_n(x) - n * H_{n-1}(x)
///
/// @tparam T Numeric type (e.g., double, float)
template <typename T, bool IsNormalized = false>
class HermiteBasis : public OrthogonalPolynomialBasis<T, IsNormalized> {
 public:
  /// @brief Constructor
  ///
  /// @param max_degree Maximum polynomial degree
  explicit HermiteBasis(int max_degree)
      : OrthogonalPolynomialBasis<T, IsNormalized>(max_degree) {
    T* mass_data = this->mass_.Write();
    for (int n = 0; n <= max_degree; ++n) {
      if constexpr (IsNormalized) {
        mass_data[n] = static_cast<T>(1);
      } else {
        mass_data[n] = std::tgamma(static_cast<T>(n + 1));
      }
    }
  }

  /// @brief Destructor
  virtual ~HermiteBasis() = default;

 protected:
  /// @brief Compute first term
  ///
  /// @param x Input value
  /// @return First term value (always 1)
  T First(T x) const override {
    (void)x;  // Unused parameter
    return static_cast<T>(1);
  }

  /// @brief Compute Hermite recurrence coefficients
  ///
  /// @param n Degree index
  /// @param a Output coefficient for x term
  /// @param b Output coefficient for constant term
  /// @param c Output coefficient for previous term
  void ComputeCoefficients(int n, T& a, T& b, T& c) const override {
    if constexpr (IsNormalized) {
      a = static_cast<T>(1) / std::sqrt(static_cast<T>(n + 1));
      b = static_cast<T>(0);
      c = -std::sqrt(static_cast<T>(n) / static_cast<T>(n + 1));
    } else {
      a = static_cast<T>(1);
      b = static_cast<T>(0);
      c = -static_cast<T>(n);
    }
  }
};

/// @brief Chebyshev orthogonal basis functions
///
/// ChebyshevBasis generates Chebyshev polynomial basis functions of the
/// first kind up to a specified maximum degree. The basis functions are
/// orthogonal on the interval [Low, High] with weight function 1/sqrt(1-x²).
///
/// The Chebyshev polynomials of the first kind on [-1, 1] satisfy the
/// recurrence: T_{n+1}(x) = 2x * T_n(x) - T_{n-1}(x)
///
/// @tparam T Numeric type (e.g., double, float)
/// @tparam IsNormalized Flag indicating if basis is orthonormal
/// @tparam Low Lower bound of interval (default: -1)
/// @tparam High Upper bound of interval (default: 1)
template <typename T, bool IsNormalized = false, int Low = -1, int High = 1>
class ChebyshevBasis : public OrthogonalPolynomialBasis<T, IsNormalized> {
 public:
  /// @brief Constructor
  ///
  /// @param max_degree Maximum polynomial degree
  explicit ChebyshevBasis(int max_degree)
      : OrthogonalPolynomialBasis<T, IsNormalized>(max_degree),
        scale_(static_cast<T>(2) / static_cast<T>(High - Low)),
        shift_(static_cast<T>(High + Low) / static_cast<T>(High - Low)) {
    T* mass_data = this->mass_.Write();
    const T interval_scale = static_cast<T>(High - Low) / static_cast<T>(2);
    for (int n = 0; n <= max_degree; ++n) {
      if constexpr (IsNormalized) {
        if (n == 0) {
          mass_data[n] = static_cast<T>(1) / static_cast<T>(2);
        } else {
          mass_data[n] = static_cast<T>(1);
        }
      } else {
        if (n == 0) {
          mass_data[n] =
              interval_scale * static_cast<T>(M_PI) / static_cast<T>(2);
        } else {
          mass_data[n] = interval_scale * static_cast<T>(M_PI);
        }
      }
    }
  }

  /// @brief Destructor
  virtual ~ChebyshevBasis() = default;

 protected:
  /// @brief Compute first term
  ///
  /// @param x Input value in [Low, High]
  /// @return First term value
  T First(T x) const override {
    (void)x;  // Unused parameter (constant term)
    if constexpr (IsNormalized) {
      constexpr T pi = static_cast<T>(M_PI);
      return static_cast<T>(1) / std::sqrt(pi);
    } else {
      return static_cast<T>(1);
    }
  }

  /// @brief Compute Chebyshev recurrence coefficients
  ///
  /// @param n Degree index
  /// @param a Output coefficient for x term
  /// @param b Output coefficient for constant term
  /// @param c Output coefficient for previous term
  void ComputeCoefficients(int n, T& a, T& b, T& c) const override {
    if constexpr (IsNormalized) {
      if (n == 0) {
        a = static_cast<T>(1) / std::sqrt(static_cast<T>(2)) * scale_;
        b = -a * shift_;
        c = static_cast<T>(0);
      } else {
        a = std::sqrt(static_cast<T>(2)) * scale_;
        b = -a * shift_;
        c = -static_cast<T>(1) / std::sqrt(static_cast<T>(2));
      }
    } else {
      if (n == 0) {
        a = scale_;
        b = -a * shift_;
        c = static_cast<T>(0);
      } else {
        a = static_cast<T>(2) * scale_;
        b = -a * shift_;
        c = static_cast<T>(-1);
      }
    }
  }

 private:
  T scale_;  ///< Scaling factor for interval transformation: 2/(High-Low)
  T shift_;  ///< Shift factor for interval transformation:
             ///< (High+Low)/(High-Low)
};

/// @brief Fourier basis functions
///
/// FourierBasis generates trigonometric basis functions consisting of
/// sine and cosine terms up to a specified maximum frequency. The basis
/// functions are {1, cos(ω*x), sin(ω*x), cos(2ω*x), sin(2ω*x), ..., cos(kω*x),
/// sin(kω*x)} where ω = 2π/(High-Low).
///
/// For max_freq = k, the number of basis functions is 2k + 1.
///
/// @tparam T Numeric type (e.g., double, float)
/// @tparam IsNormalized Flag indicating if basis is orthonormal
/// @tparam Low Lower bound of interval (default: 0)
/// @tparam High Upper bound of interval (default: 2π)
template <typename T, bool IsNormalized = false, int Low = 0, int High = 6>
class FourierBasis : public OrthogonalBasis<T, IsNormalized> {
 public:
  /// @brief Constructor
  ///
  /// @param max_freq Maximum frequency k
  explicit FourierBasis(int max_freq)
      : OrthogonalBasis<T, IsNormalized>(1, 2 * max_freq + 1),
        max_freq_(max_freq),
        omega_(static_cast<T>(2 * M_PI) / static_cast<T>(High - Low)),
        shift_(static_cast<T>(Low)) {
    T* mass_data = this->mass_.Write();
    const T interval_length = static_cast<T>(High - Low);
    for (int n = 0; n <= max_freq_; ++n) {
      if constexpr (IsNormalized) {
        if (n == 0) {
          mass_data[0] = static_cast<T>(1);
        } else {
          mass_data[2 * n - 1] = static_cast<T>(0.5);
          mass_data[2 * n] = static_cast<T>(0.5);
        }
      } else {
        if (n == 0) {
          mass_data[0] = interval_length;
        } else {
          mass_data[2 * n - 1] = interval_length / static_cast<T>(2);
          mass_data[2 * n] = interval_length / static_cast<T>(2);
        }
      }
    }
  }

  /// @brief Destructor
  virtual ~FourierBasis() = default;

  /// @brief Get maximum frequency
  int MaxFreq() const { return max_freq_; }

 protected:
  /// @brief Implementation of Fourier basis evaluation
  ///
  /// @param X Input tensor with shape (n_dims, batch_size)
  /// @param Y Output tensor with shape (n_codims, batch_size)
  ///
  /// Evaluates: Y[0][i] = 1, Y[2k-1][i] = cos(kω(x-shift)), Y[2k][i] =
  /// sin(kω(x-shift))
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> EvalImpl(
      const Input& X, Output& Y) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read();
    T* Y_data = Y.Write();

    // Constant term
    for (int i = 0; i < batch_size; ++i) {
      Y_data[i * this->n_codims_] = static_cast<T>(1);
    }

    // Sine and cosine terms
    for (int k = 1; k <= max_freq_; ++k) {
      for (int i = 0; i < batch_size; ++i) {
        T arg =
            static_cast<T>(k) * omega_ * (X_data[i * this->n_dims_] - shift_);
        Y_data[(2 * k - 1) + i * this->n_codims_] =
            std::cos(arg);  // cos(kω(x-shift))
        Y_data[(2 * k) + i * this->n_codims_] =
            std::sin(arg);  // sin(kω(x-shift))
      }
    }
  }

 private:
  int max_freq_;  ///< Maximum frequency
  T omega_;       ///< Angular frequency: 2π/(High-Low)
  T shift_;       ///< Interval shift: Low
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
///
/// @tparam T Numeric type (e.g., double, float)
template <typename T, bool IsNormalized = false>
class SphericalHarmonicBasis : public OrthogonalBasis<T, IsNormalized> {
 public:
  /// @brief Constructor
  ///
  /// @param max_degree Maximum degree l
  explicit SphericalHarmonicBasis(int max_degree)
      : OrthogonalBasis<T, IsNormalized>(2,
                                         (max_degree + 1) * (max_degree + 1)),
        max_degree_(max_degree) {
    T* mass_data = this->mass_.Write();
    for (int l = 0; l <= max_degree_; ++l) {
      for (int m = -l; m <= l; ++m) {
        int idx = l * l + l + m;  // Index mapping
        if constexpr (IsNormalized) {
          mass_data[idx] = static_cast<T>(1);
        } else {
          mass_data[idx] =
              static_cast<T>(4 * M_PI) / static_cast<T>((2 * l + 1));
        }
      }
    }
  }

  /// @brief Destructor
  virtual ~SphericalHarmonicBasis() = default;

  /// @brief Get maximum degree
  int MaxDegree() const { return max_degree_; }

 protected:
  /// @brief Implementation of spherical harmonic basis evaluation
  ///
  /// @param X Input tensor with shape (n_dims, batch_size) where X[0][i] = θ,
  /// X[1][i] = φ
  /// @param Y Output tensor with shape (n_codims, batch_size)
  ///
  /// Evaluates real spherical harmonics Y_l^m(θ, φ)
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> EvalImpl(
      const Input& X, Output& Y) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read();
    T* Y_data = Y.Write();

    for (int i = 0; i < batch_size; ++i) {
      T theta = X_data[0 + i * this->n_dims_];
      T phi = X_data[1 + i * this->n_dims_];
      T cos_theta = std::cos(theta);

      int idx = 0;

      // Loop over degrees l = 0, 1, 2, ..., max_degree
      for (int l = 0; l <= max_degree_; ++l) {
        // Compute associated Legendre polynomials P_l^m(cos(θ))
        // for m = 0, 1, ..., l
        T* P_lm = new T[l + 1];
        ComputeAssociatedLegendre(l, cos_theta, P_lm);

        // m = 0 (zonal harmonics)
        Y_data[idx + i * this->n_codims_] = NormalizationFactor(l, 0) * P_lm[0];
        idx++;

        // m > 0 (tesseral and sectoral harmonics)
        for (int m = 1; m <= l; ++m) {
          T norm = NormalizationFactor(l, m);
          Y_data[idx + i * this->n_codims_] =
              norm * P_lm[m] * std::cos(static_cast<T>(m) * phi);
          idx++;
          Y_data[idx + i * this->n_codims_] =
              norm * P_lm[m] * std::sin(static_cast<T>(m) * phi);
          idx++;
        }

        delete[] P_lm;
      }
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
  void ComputeAssociatedLegendre(int l, T x, T* P_lm) const {
    // P_l^l(x) = (-1)^l * (2l-1)!! * (1-x²)^(l/2)
    T sin_theta_sq = static_cast<T>(1) - x * x;
    T P_ll = static_cast<T>(1);
    T fact = static_cast<T>(1);

    for (int m = 1; m <= l; ++m) {
      P_ll *= -fact * std::sqrt(sin_theta_sq);
      fact += static_cast<T>(2);
    }
    P_lm[l] = P_ll;

    if (l == 0) return;

    // P_l^(l-1)(x) = x * (2l-1) * P_(l-1)^(l-1)(x)
    T P_lm1 = x * (static_cast<T>(2 * l - 1)) * P_ll;
    if (l > 1) {
      T P_lm2 = P_ll;
      for (int m = l - 2; m >= 0; --m) {
        P_lm[m + 1] = P_lm1;
        // P_l^m(x) = [(2l-1)*x*P_(l-1)^m(x) - (l+m-1)*P_(l-2)^m(x)] / (l-m)
        T P_current = (x * (static_cast<T>(2 * l - 1)) * P_lm1 -
                       (static_cast<T>(l + m + 1)) * P_lm2) /
                      static_cast<T>(l - m - 1);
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
  T NormalizationFactor(int l, int m) const {
    // N_l^m = sqrt[(2l+1)/(4π) * (l-m)!/(l+m)!]
    constexpr T pi = static_cast<T>(3.14159265358979323846);
    T factor = (static_cast<T>(2 * l + 1)) / (static_cast<T>(4) * pi);

    // Compute (l-m)!/(l+m)! = 1/[(l-m+1)*(l-m+2)*...*(l+m)]
    for (int k = l - m + 1; k <= l + m; ++k) {
      factor /= static_cast<T>(k);
    }

    return std::sqrt(factor);
  }
};

/// @brief Radial basis function (RBF)
///
/// RadialBasis generates radial basis functions centered at specified
/// locations. Common kernels include Gaussian, multiquadric, and inverse
/// multiquadric. Input dimension is arbitrary.
///
/// @tparam T Numeric type (e.g., double, float)
template <typename T>
class RadialBasis : public Basis<T> {
 public:
  /// @brief RBF kernel types
  enum class KernelType {
    Gaussian,             ///< exp(-ε²r²)
    Multiquadric,         ///< sqrt(1 + ε²r²)
    InverseMultiquadric,  ///< 1/sqrt(1 + ε²r²)
    ThinPlateSpline       ///< r² log(r)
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
              T epsilon = static_cast<T>(1),
              KernelType kernel = KernelType::Gaussian)
      : Basis<T>(n_dims, n_centers),
        n_centers_(n_centers),
        epsilon_(epsilon),
        kernel_(kernel),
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
  virtual ~RadialBasis() = default;

  /// @brief Get number of centers
  int NCenters() const { return n_centers_; }

  /// @brief Get shape parameter
  T Epsilon() const { return epsilon_; }

  /// @brief Get kernel type
  KernelType GetKernel() const { return kernel_; }

 protected:
  /// @brief Implementation of RBF kernel basis evaluation
  ///
  /// @param X Input tensor with shape (n_dims, batch_size)
  /// @param Y Output tensor with shape (n_codims, batch_size)
  ///
  /// Evaluates RBF kernel φ(||x - c_i||) for each center c_i
  template <typename Input, typename Output>
  std::enable_if_t<kIsMArray<Input> && kIsMArray<Output>> EvalImpl(
      const Input& X, Output& Y) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    const T* X_data = X.Read();
    const T* centers_data = centers_.Read();
    T* Y_data = Y.Write();

    for (int i = 0; i < batch_size; ++i) {
      for (int j = 0; j < n_centers_; ++j) {
        // Compute distance r = ||X[:][i] - centers_[j]||
        T r_sq = static_cast<T>(0);
        for (int k = 0; k < this->n_dims_; ++k) {
          T diff = X_data[k + i * this->n_dims_] -
                   centers_data[k + j * this->n_dims_];
          r_sq += diff * diff;
        }
        T r = std::sqrt(r_sq);

        // Evaluate kernel
        Y_data[j + i * this->n_codims_] = EvaluateKernel(r);
      }
    }
  }

 private:
  int n_centers_;       ///< Number of RBF centers
  T epsilon_;           ///< Shape parameter
  KernelType kernel_;   ///< Kernel type
  DMatrix<T> centers_;  ///< Center locations (n_centers × n_dims)

  /// @brief Evaluate RBF kernel at distance r
  ///
  /// @param r Distance from center
  /// @return Kernel value
  T EvaluateKernel(T r) const {
    T eps_r = epsilon_ * r;
    T eps_r_sq = eps_r * eps_r;

    switch (kernel_) {
      case KernelType::Gaussian:
        return std::exp(-eps_r_sq);

      case KernelType::Multiquadric:
        return std::sqrt(static_cast<T>(1) + eps_r_sq);

      case KernelType::InverseMultiquadric:
        return static_cast<T>(1) / std::sqrt(static_cast<T>(1) + eps_r_sq);

      case KernelType::ThinPlateSpline:
        if (r < static_cast<T>(1e-10)) {
          return static_cast<T>(0);
        }
        return r * r * std::log(r);

      default:
        return static_cast<T>(0);
    }
  }
};

}  // namespace mdecpp

#endif  // MDECPP_BASIS_H_
