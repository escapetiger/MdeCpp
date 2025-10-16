// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: geometry/simplex.h
// Author: Yi Cai
// Date: 2025-07-06
// ============================================================================

#ifndef GEOMETRY_SIMPLEX_H_
#define GEOMETRY_SIMPLEX_H_

#include <vector>
#include "geometry/polytope.h"

namespace mde {

class Simplex : Polytope {
 public:
  static Simplex Unit(const int ndims) {
    std::vector<std::vector<real_t>> vertices(ndims + 1);
    for (int i = 1; i < ndims + 1; ++i) {
      vertices.resize(ndims);
      vertices[i][i - 1] = 1.;
    }
    return Simplex(vertices);
  }

 public:
  explicit Simplex(const std::vector<std::vector<real_t>> &vertices)
      : Polytope(vertices, vertices[0].size() + 1) {
    UpdateFaces();
  }

  real_t Magnitude() const override;

  bool IsInside(const std::vector<real_t> &x) const override;

  bool IsOnBoundary(const std::vector<real_t> &x) const override;

  void Print(std::ostream &os = mde::mout) const override;

 protected:
  void UpdateFaces();
};

}  // namespace mde

#endif  // GEOMETRY_SIMPLEX_H_
