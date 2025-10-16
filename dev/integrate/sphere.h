// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: integrate/sphere.h
// Author: Yi Cai
// Date: 2025-11-10
// ============================================================================

#ifndef INTEGRATE_SPHERE_H_
#define INTEGRATE_SPHERE_H_

#include <cmath>

#include "utilities/memory.h"

namespace mde {

template <typename Real, int Dimension>
class Hypersphere {
 public:
  static constexpr int kRank = (Dimension > 0) ? Dimension : 1;

  Hypersphere();

  Hypersphere(const Real *center, Real radius);

  Real *Min() noexcept { return min_; }

  const Real *Min() const noexcept { return min_; }

  Real *Max() noexcept { return max_; }

  const Real *Max() const noexcept { return max_; }

  Real *Center() noexcept { return center_; }

  const Real *Center() const noexcept { return center_; }

  Real Diameter() const noexcept { return 2. * radius_; }

  Real Radius() const noexcept { return radius_; }

  Real Area() const;

 protected:
  Real center_[kRank];
  Real min_[kRank];
  Real max_[kRank];
  Real radius_;
};

template <typename Real, int Dimension>
Hypersphere<Real, Dimension>::Hypersphere()
    : center_(), min_(), max_(), radius_(1.) {
  MemoryManager<Real>::Fill(kRank, 0., center_);
  for (int d = 0; d < kRank; ++d) {
    min_[d] = center_[d] - radius_;
    max_[d] = center_[d] + radius_;
  }
}

template <typename Real, int Dimension>
Hypersphere<Real, Dimension>::Hypersphere(const Real *center, Real radius)
    : center_(), min_(), max_(), radius_(radius) {
  MemoryManager<Real>::Copy(kRank, center, center_);
  for (int d = 0; d < kRank; ++d) {
    min_[d] = center_[d] - radius_;
    max_[d] = center_[d] + radius_;
  }
}

template <typename Real, int Dimension>
Real Hypersphere<Real, Dimension>::Area() const {
  if constexpr (Dimension > 0) {
    Real d = static_cast<Real>(Dimension);
    return 2. * std::pow(M_PI, d / 2.) / std::tgamma(d / 2.) *
           std::pow(radius_, d - 1.);
  } else {
    return 0.;
  }
}
}  // namespace mde

#endif  // INTEGRATE_SPHERE_H_
