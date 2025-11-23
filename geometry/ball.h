// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: geometry/ball.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_BALL_H_
#define MDECPP_BALL_H_

/// @file ball.h
/// @brief N-dimensional ball (filled hypersphere) geometry
///
/// This module provides the Ball class representing a generalized geometric
/// domain that extends the concept of filled circles and solid spheres to
/// arbitrary dimensions. A ball represents the region enclosed by an
/// (n-1)-dimensional sphere in n-dimensional Euclidean space.
///
/// @par Dimensional representations:
/// - 1-ball: A line segment
/// - 2-ball: A disk (filled circle)
/// - 3-ball: A solid ball
/// - n-ball: A solid region in n-dimensional space
///
/// @par Example - Creating and using a 2D disk:
/// @code
/// // Create a disk of radius 1.0 centered at origin
/// DVector<double> center = {0.0, 0.0};
/// mde::Ball<double> disk(center.data(), 2, 1.0);
///
/// // Test if point is inside
/// DVector<double> point = {0.5, 0.5};
/// Scalar<bool> result;
/// disk.IsInside(point, result);  // result = true
///
/// // Calculate area
/// double area = disk.Magnitude();  // area ≈ 3.14159
/// @endcode
///
/// @par Example - 3D solid ball:
/// @code
/// double center[] = {1.0, 2.0, 3.0};
/// mde::Ball<double> ball(center, 3, 2.0);
///
/// double volume = ball.Magnitude();  // volume ≈ 33.51
/// @endcode

#include <utility>
#include "generic/core/numeric.h"
#include "generic/array/marray.h"
#include "geometry/geometry.h"

namespace mdecpp {

template <typename T>
class Ball : public Geometry<Ball<T>> {
 public:
  using Self = Ball<T>;
  using Base = Geometry<Self>;
  friend class Geometry<Self>;

 public:
  /// @brief Default constructor for Ball
  Ball() : Base() {}

  /// @brief Constructor for Ball
  /// @param center Center of the ball
  /// @param radius Radius of the ball
  Ball(const DVector<T>& center, T radius)
      : Base(center.GetExtent(0)), center_(center), radius_(radius) {}

  /// @brief Destructor
  virtual ~Ball() = default;

  /// @brief Calculate the magnitude (measure) of the ball
  /// @return Volume of the ball
  T Magnitude() const override {
    const int n = this->n_dims_;
    T volume;
    if (n % 2 == 0) {
      // Even dimensions
      int k = n / 2;
      volume = std::pow(M_PI, k);
      volume *= std::pow(radius_, n);
      volume /= T(std::tgamma(k + 1));
    } else {
      // Odd dimensions
      int k = (n - 1) / 2;
      volume = std::pow(2, n);
      volume *= std::pow(M_PI, k);
      volume *= std::pow(radius_, n);
      volume *= T(std::tgamma(k + 1));
      volume /= T(std::tgamma(n + 1));
    }
    return volume;
  }

  /// @brief Set center of the ball
  /// @param center New center vector
  void SetCenter(const DVector<T>& center) { center_ = center; }

  /// @brief Set radius of the ball
  void SetRadius(T radius) { radius_ = radius; }

  /// @brief Get center of the ball
  DVector<T>& GetCenter() { return center_; }
  const DVector<T>& GetCenter() const { return center_; }

  /// @brief Get radius of the ball
  T GetRadius() const { return radius_; }

  /// @brief Get bounding box of the ball
  /// @return Pair of (lower bounds, upper bounds)
  std::pair<DVector<T>, DVector<T>> GetBBox() const {
    DVector<T> low(this->n_dims_);
    DVector<T> high(this->n_dims_);
    low = center_;
    low -= radius_;
    high = center_;
    high += radius_;
    return {low, high};
  }

  /// @brief Convert Cartesian to spherical coordinates
  ///
  /// Converts points from Cartesian coordinates to spherical coordinates
  /// using standard mathematical convention where the first coordinate is
  /// the radius, followed by (n-1) angles.
  ///
  /// @tparam Input Input tensor type
  /// @tparam Output Output tensor type
  /// @param C Cartesian coordinates (n_dims, batch_size)
  /// @param S Spherical coordinates (n_dims, batch_size)
  template <typename Input, typename Output>
  void CartesianToSpherical(const Input& C, Output& S) const;

  /// @brief Convert spherical to Cartesian coordinates
  ///
  /// Converts points from spherical coordinates to Cartesian coordinates.
  /// This is the inverse of CartesianToSpherical.
  ///
  /// @param S Spherical coordinates (n_dims, batch_size)
  /// @param C Cartesian coordinates (n_dims, batch_size)
  template <typename Input, typename Output>
  void SphericalToCartesian(const Input& S, Output& C) const;

  /// @brief Create a unit ball in n-dimensional space
  /// @param n_dims Number of dimensions
  /// @return Ball representing the unit ball
  static Ball<T> Unit(int n_dims) {
    DVector<T> center(n_dims);
    center.SetZeros();
    T radius = T(1);
    return Ball<T>(center, radius);
  }

 protected:
  DVector<T> center_;  ///< Center of the ball
  T radius_;           ///< Radius of the ball

  /// @brief Implementation of IsInside
  /// @tparam Input Input tensor type
  /// @tparam Output Output tensor type
  template <typename Input, typename Output>
  void IsInsideImpl(const Input& X, Output& Y) const {
    const int np = X.GetExtent(1);
    for (int i = 0; i < np; ++i) {
      T dist_sq = T(0);
      for (int d = 0; d < this->n_dims_; ++d) {
        T diff = X(d, i) - center_(d);
        dist_sq += diff * diff;
      }
      Y(i) = FuzzyLT(dist_sq, Square(radius_)) ? T(1) : T(0);
    }
  }

  /// @brief Implementation of IsOnBoundary
  /// @tparam Input Input tensor type
  /// @tparam Output Output tensor type
  template <typename Input, typename Output>
  void IsOnBoundaryImpl(const Input& X, Output& Y) const {
    const int np = X.GetExtent(1);
    for (int i = 0; i < np; ++i) {
      T dist_sq = T(0);
      for (int d = 0; d < this->n_dims_; ++d) {
        T diff = X(d, i) - center_(d);
        dist_sq += diff * diff;
      }
      Y(i) = FuzzyEQ(dist_sq, Square(radius_)) ? T(1) : T(0);
    }
  }
};

template <typename T>
template <typename Input, typename Output>
void Ball<T>::CartesianToSpherical(const Input& C, Output& S) const {
  const int nd = this->n_dims_;

  if (nd == 1) {
    S.CopyFrom(C);
    return;
  }

  const int np = C.GetExtent(1);

  // Translate to ball-centered coordinates
  Input Ct(C);
  for (int j = 0; j < np; ++j) {
    for (int i = 0; i < nd; ++i) {
      Ct(i, j) = C(i, j) - center_(i);
    }
  }

  S.SetZeros();
  for (int j = 0; j < np; ++j) {
    // Compute radius
    T r = T(0);
    for (int i = 0; i < nd; ++i) {
      r += Ct(i, j) * Ct(i, j);
    }
    r = std::sqrt(r);
    S(0, j) = r;

    if (r > T(0)) {
      // Compute angles (polar and azimuthal)
      for (int i = 1; i < nd - 1; ++i) {
        T p = T(0);
        for (int k = i - 1; k < nd; ++k) {
          p += Ct(k, j) * Ct(k, j);
        }
        p = std::sqrt(p);

        if (p > T(0)) {
          S(i, j) = std::acos(Ct(i - 1, j) / p);
        }
      }

      // Last angle (azimuthal in 2D plane)
      T angle = std::atan2(Ct(nd - 1, j), Ct(nd - 2, j));
      if (angle < T(0)) {
        angle += T(2 * M_PI);
      }
      S(nd - 1, j) = angle;
    }
  }
}

template <typename T>
template <typename Input, typename Output>
void Ball<T>::SphericalToCartesian(const Input& S, Output& C) const {
  const int np = S.GetExtent(1);
  const int nd = this->n_dims_;

  if (nd == 1) {
    C.CopyFrom(S);
    return;
  }

  // Validate input
  for (int j = 0; j < np; ++j) {
    MDECPP_VERIFY(S(0, j) >= T(0), "Radius must be non-negative");
  }

  // Convert to Cartesian
  for (int j = 0; j < np; ++j) {
    const T r = S(0, j);

    for (int i = 0; i < nd - 1; ++i) {
      T u = T(1);
      for (int k = 0; k < i; ++k) {
        u *= std::sin(S(k + 1, j));
      }
      C(i, j) = r * u * std::cos(S(i + 1, j));
    }

    // Last coordinate
    T u = T(1);
    for (int k = 0; k < nd - 1; ++k) {
      u *= std::sin(S(k + 1, j));
    }
    C(nd - 1, j) = r * u;

    // Translate from ball-centered to global coordinates
    for (int i = 0; i < nd; ++i) {
      C(i, j) += center_(i);
    }
  }
}

}  // namespace mdecpp

#endif  // MDECPP_BALL_H_
