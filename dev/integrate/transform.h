// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: integrate/transform.h
// Author: Yi Cai
// Date: 2025-11-10
// ============================================================================

#ifndef INTEGRATE_TRANSFORM_H_
#define INTEGRATE_TRANSFORM_H_

#include <cmath>

namespace mde {

template <typename Real>
struct PolarTransform {
  // Convert Cartesian (x, y) to Polar (r, θ)
  static void Forward(const Real* input, Real* output) {
    Real x = input[0], y = input[1];
    output[0] = std::sqrt(x * x + y * y);
    output[1] = std::atan2(y, x);
  }

  // Convert Polar (r, θ) to Cartesian (x, y)
  static void Backward(const Real* input, Real* output) {
    Real r = input[0], theta = input[1];
    output[0] = r * std::cos(theta);
    output[1] = r * std::sin(theta);
  }
};

template <typename Real>
struct SphericalTransform {
  // Convert Cartesian (x, y, z) to Spherical (ρ, θ, φ)
  // ρ: radial; θ: azimuthal; φ: polar;
  static void Forward(const Real* input, Real* output) {
    Real x = input[0], y = input[1], z = input[2];
    output[0] = std::sqrt(x * x + y * y + z * z);
    output[1] = std::atan2(y, x);
    output[2] = std::acos(z / output[0]);
  }

  // Convert Spherical (ρ, θ, φ) to Cartesian (x, y, z)
  // ρ: radial; θ: azimuthal; φ: polar;
  static void Backward(const Real* input, Real* output) {
    Real rho = input[0], theta = input[1], phi = input[2];
    output[0] = rho * std::sin(phi) * std::cos(theta);
    output[1] = rho * std::sin(phi) * std::sin(theta);
    output[2] = rho * std::cos(phi);
  }
};

template <typename Real>
struct CylindricalTransform {
  // Convert Cartesian (x, y, z) to Cylindrical (r, θ, z)
  static void Forward(const Real* input, Real* output) {
    Real x = input[0], y = input[1], z = input[2];
    output[0] = std::sqrt(x * x + y * y);
    output[1] = std::atan2(y, x);
    output[2] = z;
  }

  // Convert Cylindrical (r, θ, z) to Cartesian (x, y, z)
  static void Backward(const Real* input, Real* output) {
    Real r = input[0], theta = input[1], z = input[2];
    output[0] = r * std::cos(theta);
    output[1] = r * std::sin(theta);
    output[2] = z;
  }
};

}  // namespace mde

#endif  // INTEGRATE_TRANSFORM_H_
