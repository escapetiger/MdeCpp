// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: integrate/orthotope.h
// Author: Yi Cai
// Date: 2025-11-10
// ============================================================================

#ifndef INTEGRATE_ORTHOTOPE_H_
#define INTEGRATE_ORTHOTOPE_H_

#include <cmath>

#include "utilities/numeric.h"
#include "utilities/memory.h"

namespace mde {

template <typename Real, int Dimension>
class Orthotope {
 public:
  static constexpr int kRank = (Dimension > 0) ? Dimension : 1;

  explicit Orthotope(Real min = 0., Real max = 1.);

  Orthotope(const Real* min, const Real* max);

  Real* Min() noexcept { return min_; }

  const Real* Min() const noexcept { return min_; }

  Real* Max() noexcept { return max_; }

  const Real* Max() const noexcept { return max_; }

  Real* Length() noexcept { return length_; }

  const Real* Length() const noexcept { return length_; }

  Real* Center() noexcept { return center_; }

  const Real* Center() const noexcept { return center_; }

  Real Diameter() const;

  Real Volume() const;

  void BoundingBox(Real (&bbox)[2][kRank]) const;

 private:
  Real min_[kRank];
  Real max_[kRank];
  Real length_[kRank];
  Real center_[kRank];
};

template <typename Real, int Dimension>
Orthotope<Real, Dimension>::Orthotope(Real min, Real max) {
  MemoryManager<Real>::Fill(kRank, min, min_);
  MemoryManager<Real>::Fill(kRank, max, max_);
  MemoryManager<Real>::Fill(kRank, max - min, length_);
  MemoryManager<Real>::Fill(kRank, (max + min) / 2., center_);
}

template <typename Real, int Dimension>
Orthotope<Real, Dimension>::Orthotope(const Real* min, const Real* max) {
  MemoryManager<Real>::Copy(kRank, min, min_);
  MemoryManager<Real>::Copy(kRank, max, max_);
  for (int d = 0; d < kRank; ++d) {
    length_[d] = max_[d] - min_[d];
    center_[d] = (max_[d] + min_[d]) / 2.;
  }
}

template <typename Real, int Dimension>
Real Orthotope<Real, Dimension>::Diameter() const {
  Real result = 0.;
  for (int d = 0; d < kRank; ++d) {
    result += length_[d] * length_[d];
  }
  return std::sqrt(result);
}

template <typename Real, int Dimension>
Real Orthotope<Real, Dimension>::Volume() const {
  Real result = 1.;
  for (int d = 0; d < kRank; ++d) {
    result *= length_[d];
  }
  return result;
}

template <typename Real, int Dimension>
void Orthotope<Real, Dimension>::BoundingBox(Real (&bbox)[2][kRank]) const {
  for (int d = 0; d < kRank; ++d) {
    bbox[0][d] = min_[d];
    bbox[1][d] = max_[d];
  }
}

}  // namespace mde

#endif  // INTEGRATE_ORTHOTOPE_H_
