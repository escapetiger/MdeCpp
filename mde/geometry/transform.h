/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-07-30
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-07-30
 */

#ifndef MDE_GEOMETRY_TRANSFORM_H_
#define MDE_GEOMETRY_TRANSFORM_H_

#include <array>
#include <cmath>

#include "../utils/meta.h"

namespace mde {

namespace geometry {

template <internal::scalar _T, int _Dimension> struct CoordinateTransform {
  using Coordinate = std::array<_T, _Dimension>;
};

template <internal::scalar _T>
struct PolarTransform : CoordinateTransform<_T, 2> {
  using Base = CoordinateTransform<_T, 2>;
  using Coordinate = typename Base::Coordinate;

  // Convert Cartesian (x, y) to Polar (r, θ)
  Coordinate Forward(const Coordinate &coordinate) {
    const auto &[x, y] = coordinate;
    _T r = std::sqrt(x * x + y * y);
    _T theta = std::atan2(y, x);
    return {r, theta};
  }

  // Convert Polar (r, θ) to Cartesian (x, y)
  Coordinate Backward(const Coordinate &coordinate) {
    const auto &[r, theta] = coordinate;
    _T x = r * std::cos(theta);
    _T y = r * std::sin(theta);
    return {x, y};
  }
};

template <internal::scalar _T>
struct SphericalTransform : CoordinateTransform<_T, 3> {
  using Base = CoordinateTransform<_T, 3>;
  using Coordinate = typename Base::Coordinate;

  // Convert Cartesian (x, y, z) to Spherical (ρ, θ, φ)
  // ρ: radial; θ: azimuthal; φ: polar;
  Coordinate Forward(const Coordinate &coordinate) {
    const auto &[x, y, z] = coordinate;
    _T rho = std::sqrt(x * x + y * y + z * z);
    _T theta = std::atan2(y, x);
    _T phi = std::acos(z / rho);
    return {rho, theta, phi};
  }

  // Convert Spherical (ρ, θ, φ) to Cartesian (x, y, z)
  // ρ: radial; θ: azimuthal; φ: polar;
  Coordinate Backward(const Coordinate &coordinate) {
    const auto &[rho, theta, phi] = coordinate;
    _T x = rho * std::sin(phi) * std::cos(theta);
    _T y = rho * std::sin(phi) * std::sin(theta);
    _T z = rho * std::cos(phi);
    return {x, y, z};
  }
};

template <internal::scalar _T>
struct CylindricalTransform : CoordinateTransform<_T, 3> {
  using Base = CoordinateTransform<_T, 3>;
  using Coordinate = typename Base::Coordinate;

  // Convert Cartesian (x, y, z) to Cylindrical (r, θ, z)
  Coordinate Forward(const Coordinate &coordinate) {
    const auto &[x, y, z] = coordinate;
    _T r = std::sqrt(x * x + y * y);
    _T theta = std::atan2(y, x);
    return {r, theta, z};
  }

  // Convert Cylindrical (r, θ, z) to Cartesian (x, y, z)
  Coordinate Backward(const Coordinate &coordinate) {
    const auto &[r, theta, z] = coordinate;
    _T x = r * std::cos(theta);
    _T y = r * std::sin(theta);
    return {x, y, z};
  }
};

}  // namespace geometry

}  // namespace mde

#endif  // MDE_GEOMETRY_TRANSFORM_H_
