// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: geometry/geometry.h
// Author: Yi Cai
// Date: 2025-07-05
// ============================================================================

#ifndef GEOMETRY_GEOMETRY_H_
#define GEOMETRY_GEOMETRY_H_

#include <vector>
#include "utils/globals.h"

namespace mde {

class Geometry {
 public:
  explicit Geometry(const int ndims) : ndims_(ndims) {}

  int NDims() const { return ndims_; }

  virtual real_t Magnitude() const = 0;

  virtual bool IsInside(const std::vector<real_t> &x) const = 0;

  virtual bool IsOnBoundary(const std::vector<real_t> &x) const = 0;

 protected:
  int ndims_;
};

}  // namespace mde

#endif  // GEOMETRY_GEOMETRY_H_
