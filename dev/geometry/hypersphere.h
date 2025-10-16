// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: geometry/hypersphere.h
// Author: Yi Cai
// Date: 2025-07-06
// ============================================================================

#ifndef GEOMETRY_HYPERSPHERE_H_
#define GEOMETRY_HYPERSPHERE_H_

#include <vector>
#include "utils/numerics.h"
#include "geometry/geometry.h"

namespace mde {

class Hypersphere : public Geometry {
 public:
  static Hypersphere Unit(const int ndims) {
    return Hypersphere(std::vector<real_t>(ndims, 0.), 1.);
  }

 public:
  explicit Hypersphere(const std::vector<real_t> &centroid,
                       const real_t radius = 1.)
      : Geometry(centroid.size()), centroid_(centroid), radius_(radius) {}

  real_t Magnitude() const override;

  bool IsInside(const std::vector<real_t> &x) const override;

  bool IsOnBoundary(const std::vector<real_t> &x) const override;

  std::vector<real_t> SphericalToCartesian(const std::vector<real_t> &x) const;

  std::vector<real_t> CartesianToSpherical(const std::vector<real_t> &x) const;

  void Print(std::ostream &os = mde::mout) const;

 protected:
  std::vector<real_t> centroid_;
  real_t radius_;
};

}  // namespace mde

#endif  // GEOMETRY_HYPERSPHERE_H_
