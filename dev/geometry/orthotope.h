// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: geometry/orthotope.h
// Author: Yi Cai
// Date: 2025-07-05
// ============================================================================

#ifndef GEOMETRY_ORTHOTOPE_H_
#define GEOMETRY_ORTHOTOPE_H_

#include <vector>
#include "utils/numerics.h"
#include "geometry/polytope.h"

namespace mde {

class Orthotope : public Polytope {
 public:
  static Orthotope Unit(const int ndims) {
    std::vector<real_t> bbox(2 * ndims);
    for (int d = 0; d < ndims; ++d) {
      bbox[2 * d] = 0.;
      bbox[2 * d + 1] = 1.;
    }
    return Orthotope(bbox);
  }

  static Orthotope SymUnit(const int ndims) {
    std::vector<real_t> bbox(2 * ndims);
    for (int d = 0; d < ndims; ++d) {
      bbox[2 * d] = -.5;
      bbox[2 * d + 1] = .5;
    }
    return Orthotope(bbox);
  }

 public:
  explicit Orthotope(const std::vector<real_t> &bbox)
      : Polytope(bbox.size() / 2, Pow<int>{}(2, bbox.size() / 2), bbox.size()),
        bbox_(bbox),
        outer_normals_(bbox.size()) {
    UpdateVertices();
    UpdateFaces();
    UpdateOuterNormals();
  }

  std::vector<real_t> &BBox() { return bbox_; }
  const std::vector<real_t> &BBox() const { return bbox_; }

  std::vector<real_t> &OuterNormal(int i) { return outer_normals_[i]; }
  const std::vector<real_t> &OuterNormal(int i) const {
    return outer_normals_[i];
  }

  real_t Magnitude() const override;

  bool IsInside(const std::vector<real_t> &x) const override;

  bool IsOnBoundary(const std::vector<real_t> &x) const override;

  void Print(std::ostream &os = mde::mout) const override;

 protected:
  std::vector<real_t> bbox_;
  std::vector<std::vector<real_t>> outer_normals_;

  void UpdateVertices();
  void UpdateFaces();
  void UpdateOuterNormals();
};

}  // namespace mde

#endif  // GEOMETRY_ORTHOTOPE_H_
