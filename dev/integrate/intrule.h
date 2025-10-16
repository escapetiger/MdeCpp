// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: integrate/intrule.h
// Author: Yi Cai
// Date: 2025-11-10
// ============================================================================

#ifndef INTEGRATE_INTRULE_H_
#define INTEGRATE_INTRULE_H_

#include "utilities/error.h"
#include "integrate/orthotope.h"
#include "integrate/sphere.h"

namespace mde {

template <typename Real, int Dimension>
struct IntegrationPoint {
  Real data[Dimension + 1];
};

template <typename Real>
struct IntegrationPoint<Real, 1> {
  union {
    struct {
      Real x, w;
    };
    Real data[2];
  };
};

template <typename Real>
struct IntegrationPoint<Real, 2> {
  union {
    struct {
      Real x, y, w;
    };
    Real data[3];
  };
};

template <typename Real>
struct IntegrationPoint<Real, 3> {
  union {
    struct {
      Real x, y, z, w;
    };
    Real data[4];
  };
};

template <typename Real, int Dimension>
class IntegrationRule {
 public:
  static constexpr int kRank = Dimension + 1;

  explicit IntegrationRule(int size = 0) { SetSize(size); }

  int Size() const noexcept { return size_; }

  IntegrationPoint<Real, Dimension>* Data() noexcept { return data_.Data(); }

  const IntegrationPoint<Real, Dimension>* Data() const noexcept {
    return data_.Data();
  }

 protected:
  int size_;
  Memory<IntegrationPoint<Real, Dimension>> data_;

  void SetSize(int size);
};

template <typename Real, int Dimension>
void IntegrationRule<Real, Dimension>::SetSize(int size) {
  size_ = size;
  data_.New(size);
}

}  // namespace mde

#endif  // INTEGRATE_INTRULE_H_
