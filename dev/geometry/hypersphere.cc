// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: geometry/hypersphere.cc
// Author: Yi Cai
// Date: 2025-07-06
// ============================================================================

#include "hypersphere.h"

namespace mde {

real_t Hypersphere::Magnitude() const {
  int n = ndims_ - 1;
  real_t r = radius_;
  if (n == 0) {
    return 2. * FuzzyVanish<real_t>{}(r);
  } else if (n == 1) {
    return 2. * M_PI * r;
  } else if (n == 2) {
    return 4. * M_PI * r * r;
  } else {
    real_t m = (n + 1.) / 2.;
    return 2. * Pow<real_t>{}(M_PI, m) / tgamma(m) * Pow<Real>{}(r, n);
  }
}

bool Hypersphere::IsInside(const std::vector<real_t> &x) const {
  real_t s = 0, r = radius_;
  for (int d = 0; d < ndims_; ++d) {
    s += x[d] * x[d];
  }
  return FuzzyLess<real_t>{}(s, r * r);
}

bool Hypersphere::IsOnBoundary(const std::vector<real_t> &x) const {
  real_t s = 0, r = radius_;
  for (int d = 0; d < ndims_; ++d) {
    s += x[d] * x[d];
  }
  return FuzzyEqual<real_t>{}(s, r * r);
}

std::vector<real_t> Hypersphere::SphericalToCartesian(
    const std::vector<real_t> &x) const {
  int d = ndims_;
  if (d == 1) return x;

  real_t r = radius_;
  std::vector<real_t> y(d);
  for (int i = 0; i < d - 1; ++i) {
    real_t u = 1.;
    for (int j = 0; j < i - 1; ++j) {
      u *= std::sin(x[j]);
    }
    y[i] = r * u * std::cos(x[i]);
  }

  real_t v = 1.;
  for (int i = 0; i < d - 1; ++i) {
    v *= std::sin(x[i]);
  }
  y[d - 1] = r * v;

  for (int i = 0; i < d; ++i) {
    y[i] += centroid_[i];
  }
  return y;
}

std::vector<real_t> Hypersphere::CartesianToSpherical(
    const std::vector<real_t> &x) const {
  int d = ndims_;
  if (d == 1) return x;

  std::vector<real_t> y(d - 1), z = x;
  for (int i = 0; i < d; ++i) {
    z[i] -= centroid_[i];
  }

  for (int i = 1; i < d - 1; ++i) {
    real_t p = 0;
    for (int j = i - 1; j < d; ++j) {
      p += z[j] * z[j];
    }
    p = std::sqrt(p);
    y[i - 1] = acos(z[i - 1] / p);
  }
  y[d - 2] = atan2(z[d - 1], z[d - 2]);
  if (y[d - 2] < 0) y[d - 2] += 2. * M_PI;
  return y;
}

void Hypersphere::Print(std::ostream &os) const {
  os << ndims_ << "D Hypersphere information:\n";
  os << "  Centroid: ";
  MdePrint(os, centroid_);
  os << '\n';
  os << "  Radius: ";
  MdePrint(os, radius_);
  os << '\n';
}

}  // namespace mde
