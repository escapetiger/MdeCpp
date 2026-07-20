// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: functional/nonlinear.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_NONLINEAR_H_
#define MDECPP_NONLINEAR_H_

#include <cmath>

#include "functional/operator.h"
#include "generic/core/error.h"
#include "generic/array/marray.h"

namespace mdecpp {

/// @brief Shifted Maxwell-Boltzmann distribution function (CRTP)
///
/// Maxwellian represents a shifted Maxwell-Boltzmann (Gaussian) distribution:
///
///   f(x; center, T) = (1/(2πT)^{d/2}) exp(-||x-center||²/(2T))
///
/// where:
/// - T is the temperature parameter
/// - center is the center point (d-dimensional vector)
/// - d is the dimension (n_dims)
///
/// This represents a Gaussian distribution centered at the given point
/// with isotropic covariance matrix T*I.
///
/// @tparam T Numeric type (e.g., double, float)
template <typename T>
class Maxwellian : public Operator<Maxwellian<T>> {
 public:
  using Self = Maxwellian<T>;
  using Base = Operator<Self>;
  friend class Operator<Self>;

 public:
  /// @brief Constructor
  ///
  /// @param n_dims Input dimension
  /// @param temperature Temperature parameter T (default: 1.0)
  /// @param center Center point (n_dims-dimensional vector, default: origin)
  explicit Maxwellian(int n_dims, T temperature = T(1),
                      const DVector<T>* center = nullptr)
      : Base(n_dims, 1), temperature_(temperature), center_(n_dims) {
    MDECPP_VERIFY(temperature > T(0), "Temperature must be positive");

    if (center != nullptr) {
      center_.CopyFrom(*center);
    } else {
      center_.SetZeros();
    }

    // Precompute normalization constant: 1 / (2πT)^{d/2}
    const T two_pi_T = T(2) * T(M_PI) * temperature_;
    normalization_ = T(1) / std::pow(two_pi_T, T(n_dims) / T(2));
  }

  /// @brief Destructor
  ~Maxwellian() = default;

  /// @brief Get temperature
  T GetTemperature() const { return temperature_; }

  /// @brief Set temperature and update normalization
  void SetTemperature(T temperature) {
    MDECPP_VERIFY(temperature > T(0), "Temperature must be positive");
    temperature_ = temperature;

    // Update normalization constant
    const T two_pi_T = T(2) * T(M_PI) * temperature_;
    normalization_ = T(1) / std::pow(two_pi_T, T(this->n_dims_) / T(2));
  }

  /// @brief Get center point
  const DVector<T>& GetCenter() const { return center_; }

  /// @brief Set center point
  template <typename Vector>
  void SetCenter(const Vector& center) {
    MDECPP_VERIFY(center.GetSize() == this->n_dims_,
                  "Center dimension must match n_dims");
    center_ = center;
  }

 protected:
  /// @brief Evaluation implementation via static dispatch (CRTP)
  ///
  /// @tparam Input Input array type
  /// @tparam Output Output array type
  /// @param X Input data (n_dims × batch_size)
  /// @param Y Output data (1 × batch_size)
  ///
  /// Evaluates f(x) = (1/(2πT)^{d/2}) exp(-||x-center||²/(2T))
  template <DenseTensorLike Input, DenseTensorLike Output>
  void EvalImpl(const Input& X, Output& Y) const {
    const int batch_size = X.GetSize() / this->n_dims_;
    T* Y_data = Y.Write();

    // Allocate once; reused across batch iterations
    DVector<T> diff(this->n_dims_);
    for (int i = 0; i < batch_size; ++i) {
      diff = X.Slice(1, i) - center_;  // diff = X[:,i] - center
      T dist_sq = diff.Dot(diff);
      Y_data[i] = normalization_ * std::exp(-dist_sq / (T(2) * temperature_));
    }
  }

  /// @brief Derivative implementation via static dispatch (CRTP)
  ///
  /// @tparam Input Input array type
  /// @tparam Output Output array type
  /// @param X Input data (n_dims × batch_size)
  /// @param dY Output derivative data (1 × batch_size)
  /// @param dim Dimension index for partial derivative
  ///
  /// Computes ∂f/∂x_dim = -(x_dim - center_dim)/T · f(x)
  template <DenseTensorLike Input, DenseTensorLike Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    MDECPP_VERIFY(dim >= 0 && dim < this->n_dims_,
                  "Dimension index out of range");

    const int batch_size = X.GetSize() / this->n_dims_;
    T* dY_data = dY.Write();

    // Allocate once; reused across batch iterations
    DVector<T> diff(this->n_dims_);
    for (int i = 0; i < batch_size; ++i) {
      diff = X.Slice(1, i) - center_;  // diff = X[:,i] - center
      T dist_sq = diff.Dot(diff);
      T f_val = normalization_ * std::exp(-dist_sq / (T(2) * temperature_));
      // ∂f/∂x_dim = -(x_dim - center_dim)/T · f(x); diff[dim] gives x_dim - center_dim
      dY_data[i] = -(diff[dim] / temperature_) * f_val;
    }
  }

 private:
  T temperature_;      ///< Temperature parameter T
  DVector<T> center_;  ///< Center point (n_dims)
  T normalization_;    ///< Precomputed normalization constant
};

}  // namespace mdecpp

#endif  // MDECPP_NONLINEAR_H_
