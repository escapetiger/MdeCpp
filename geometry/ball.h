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

#include <cmath>
#include <limits>
#include <utility>

#include "generic/array/marray.h"
#include "generic/core/numeric.h"
#include "geometry/gobject.h"
#include "geometry/sphere.h"

namespace mdecpp {

template <FloatingPoint T>
class Ball : public GShape<T, Ball<T>> {
 public:
  using Self = Ball<T>;
  using Base = GShape<T, Self>;
  friend class GShape<T, Self>;

 public:
  /// @brief Default constructor for Ball
  Ball() : Base() {}

  /// @brief Constructor for Ball
  /// @param center Center of the ball
  /// @param radius Radius of the ball
  Ball(const DVector<T>& center, T radius)
      : Base(center.GetExtent(0)), center_(center), radius_(radius) {
    MDECPP_VERIFY(center.GetSize() > 0, "Ball dimension must be positive");
    MDECPP_VERIFY(radius >= T(0), "Ball radius must be non-negative");
  }

  /// @brief Destructor
  ~Ball() = default;

  /// @brief Calculate the magnitude (measure) of the ball
  /// @return Volume of the ball
  T MagnitudeImpl() const {
    const int n = this->n_dims_;
    const T half_n = T(n) / T(2);
    return std::pow(Pi(), half_n) * std::pow(radius_, n) /
           std::tgamma(half_n + T(1));
  }

  /// @brief Set center of the ball
  /// @param center New center vector
  void SetCenter(const DVector<T>& center) {
    MDECPP_VERIFY(center.GetSize() == this->n_dims_,
                  "Center dimension mismatch");
    center_ = center;
  }

  /// @brief Set radius of the ball
  void SetRadius(T radius) {
    MDECPP_VERIFY(radius >= T(0), "Ball radius must be non-negative");
    radius_ = radius;
  }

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

  /// @brief Get the boundary sphere of the ball.
  Sphere<T> GetBoundary() const { return Sphere<T>(center_, radius_); }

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
    MDECPP_VERIFY(n_dims >= 1, "Dimension must be a positive integer");
    DVector<T> center(n_dims);
    center.SetZeros();
    T radius = T(1);
    return Ball<T>(center, radius);
  }

 protected:
  DVector<T> center_;  ///< Center of the ball
  T radius_;           ///< Radius of the ball

  static T Pi() { return std::acos(T(-1)); }

  T BoundaryTolerance() const {
    return GObject<T>::Tolerance();
  }

  /// @brief Implementation of IsInside
  /// @tparam Input Input tensor type
  /// @tparam Output Output tensor type
  template <DenseTensorLike Input, DenseTensorLike Output>
  void IsInsideImpl(const Input& X, Output& Y) const {
    const int np = X.GetExtent(1);
    const auto& x_map = X.GetMap();
    const auto& y_map = Y.GetMap();
    const T* x_data = X.HostRead();
    const T* center_data = center_.HostRead();
    using OutT = typename Output::ValueType;
    OutT* y_data = Y.HostWrite();
    const T radius_sq = Square(radius_);
    for (int i = 0; i < np; ++i) {
      T dist_sq = T(0);
      for (int d = 0; d < this->n_dims_; ++d) {
        const T diff = x_data[x_map(d, i)] - center_data[d];
        dist_sq += diff * diff;
      }
      y_data[y_map(i)] = (dist_sq < radius_sq) ? OutT(1) : OutT(0);
    }
  }

  /// @brief Implementation of IsOnBoundary
  /// @tparam Input Input tensor type
  /// @tparam Output Output tensor type
  template <DenseTensorLike Input, DenseTensorLike Output>
  void IsOnBoundaryImpl(const Input& X, Output& Y) const {
    const int np = X.GetExtent(1);
    const auto& x_map = X.GetMap();
    const auto& y_map = Y.GetMap();
    const T* x_data = X.HostRead();
    const T* center_data = center_.HostRead();
    using OutT = typename Output::ValueType;
    OutT* y_data = Y.HostWrite();
    const T radius_sq = Square(radius_);
    const T tol = BoundaryTolerance();
    for (int i = 0; i < np; ++i) {
      T dist_sq = T(0);
      for (int d = 0; d < this->n_dims_; ++d) {
        const T diff = x_data[x_map(d, i)] - center_data[d];
        dist_sq += diff * diff;
      }
      y_data[y_map(i)] =
          (std::abs(dist_sq - radius_sq) <= tol) ? OutT(1) : OutT(0);
    }
  }
};

template <FloatingPoint T>
template <typename Input, typename Output>
void Ball<T>::CartesianToSpherical(const Input& C, Output& S) const {
  const int nd = this->n_dims_;
  const int np = C.GetExtent(1);
  MDECPP_VERIFY(C.GetRank() == 2 && S.GetRank() == 2,
                "Coordinate arrays must have rank 2");
  MDECPP_VERIFY(C.GetExtent(0) == nd && S.GetExtent(0) == nd,
                "Coordinate dimension mismatch");
  MDECPP_VERIFY(S.GetExtent(1) == np, "Point count mismatch");

  const auto& c_map = C.GetMap();
  const auto& s_map = S.GetMap();
  const T* c_data = C.HostRead();
  const T* center_data = center_.HostRead();
  T* s_data = S.HostWrite();

  if (nd == 1) {
    for (int j = 0; j < np; ++j) {
      s_data[s_map(0, j)] = c_data[c_map(0, j)];
    }
    return;
  }

  DMatrix<T> local(nd, np);
  T* local_data = local.HostWrite();
  const auto& local_map = local.GetMap();
  for (int j = 0; j < np; ++j) {
    for (int i = 0; i < nd; ++i) {
      local_data[local_map(i, j)] = c_data[c_map(i, j)] - center_data[i];
    }
  }

  for (int j = 0; j < np; ++j) {
    for (int i = 0; i < nd; ++i) {
      s_data[s_map(i, j)] = T(0);
    }
  }
  for (int j = 0; j < np; ++j) {
    // Compute radius
    T r = T(0);
    for (int i = 0; i < nd; ++i) {
      const T value = local_data[local_map(i, j)];
      r += value * value;
    }
    r = std::sqrt(r);
    MDECPP_VERIFY(r <= radius_ + BoundaryTolerance(),
                  "Input points must be inside or on the boundary");
    s_data[s_map(0, j)] = r;

    if (r > T(0)) {
      // Compute angles (polar and azimuthal)
      for (int i = 1; i < nd - 1; ++i) {
        T p = T(0);
        for (int k = i - 1; k < nd; ++k) {
          const T value = local_data[local_map(k, j)];
          p += value * value;
        }
        p = std::sqrt(p);

        if (p > T(0)) {
          s_data[s_map(i, j)] =
              std::acos(local_data[local_map(i - 1, j)] / p);
        }
      }

      // Last angle (azimuthal in 2D plane)
      T angle = std::atan2(local_data[local_map(nd - 1, j)],
                           local_data[local_map(nd - 2, j)]);
      if (angle < T(0)) {
        angle += T(2) * Pi();
      }
      s_data[s_map(nd - 1, j)] = angle;
    }
  }
}

template <FloatingPoint T>
template <typename Input, typename Output>
void Ball<T>::SphericalToCartesian(const Input& S, Output& C) const {
  const int np = S.GetExtent(1);
  const int nd = this->n_dims_;
  MDECPP_VERIFY(S.GetRank() == 2 && C.GetRank() == 2,
                "Coordinate arrays must have rank 2");
  MDECPP_VERIFY(S.GetExtent(0) == nd && C.GetExtent(0) == nd,
                "Coordinate dimension mismatch");
  MDECPP_VERIFY(C.GetExtent(1) == np, "Point count mismatch");

  const auto& s_map = S.GetMap();
  const auto& c_map = C.GetMap();
  const T* s_data = S.HostRead();
  const T* center_data = center_.HostRead();
  T* c_data = C.HostWrite();

  if (nd == 1) {
    for (int j = 0; j < np; ++j) {
      c_data[c_map(0, j)] = s_data[s_map(0, j)];
    }
    return;
  }

  // Validate input
  for (int j = 0; j < np; ++j) {
    MDECPP_VERIFY(s_data[s_map(0, j)] >= T(0),
                  "Radius must be non-negative");
    for (int a = 1; a < nd - 1; ++a) {
      const T angle = s_data[s_map(a, j)];
      MDECPP_VERIFY(angle >= T(0) && angle <= Pi(),
                    "First n-2 angles must be in the range [0, pi]");
    }
    const T azimuth = s_data[s_map(nd - 1, j)];
    MDECPP_VERIFY(azimuth >= T(0) && azimuth <= T(2) * Pi(),
                  "Last angle must be in the range [0, 2*pi]");
  }

  // Convert to Cartesian
  for (int j = 0; j < np; ++j) {
    const T r = s_data[s_map(0, j)];

    for (int i = 0; i < nd - 1; ++i) {
      T u = T(1);
      for (int k = 0; k < i; ++k) {
        u *= std::sin(s_data[s_map(k + 1, j)]);
      }
      c_data[c_map(i, j)] = r * u * std::cos(s_data[s_map(i + 1, j)]);
    }

    // Last coordinate
    T u = T(1);
    for (int k = 0; k < nd - 1; ++k) {
      u *= std::sin(s_data[s_map(k + 1, j)]);
    }
    c_data[c_map(nd - 1, j)] = r * u;

    // Translate from ball-centered to global coordinates
    for (int i = 0; i < nd; ++i) {
      c_data[c_map(i, j)] += center_data[i];
    }
  }
}

}  // namespace mdecpp

#endif  // MDECPP_BALL_H_
