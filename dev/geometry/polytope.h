// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: geometry/polytope.h
// Author: Yi Cai
// Date: 2025-07-06
// ============================================================================

#ifndef GEOMETRY_POLYTOPE_H_
#define GEOMETRY_POLYTOPE_H_

#include <vector>
#include "geometry/geometry.h"

namespace mde {

class Polytope : public Geometry {
 public:
  explicit Polytope(const int ndims, const int nverts = 0, const int nfaces = 0)
      : Geometry(ndims), vertices_(nverts), faces_(nfaces) {}

  explicit Polytope(const std::vector<std::vector<real_t>> &vertices, const int nfaces = 0)
      : Geometry(vertices[0].size()), vertices_(vertices), faces_(nfaces) {}

  std::vector<real_t> &Vertex(int i) { return vertices_[i]; }
  const std::vector<real_t> &Vertex(int i) const { return vertices_[i]; }

  std::vector<int> &Face(int i) { return faces_[i]; }
  const std::vector<int> &Face(int i) const { return faces_[i]; }

  int NVertices() const { return vertices_.size(); }

  int NFaces() const { return faces_.size(); }

  virtual real_t Magnitude() const = 0;

  virtual bool IsInside(const std::vector<real_t> &x) const = 0;

  virtual bool IsOnBoundary(const std::vector<real_t> &x) const = 0;

  virtual void Print(std::ostream &os = mde::mout) const = 0;

 protected:
  std::vector<std::vector<real_t>> vertices_;
  std::vector<std::vector<int>> faces_;
};

}  // namespace mde

#endif  // GEOMETRY_POLYTOPE_H_
