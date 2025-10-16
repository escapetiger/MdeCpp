// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: geometry/simplex.cc
// Author: Yi Cai
// Date: 2025-07-06
// ============================================================================

#include "simplex.h"

namespace mde {

void Simplex::UpdateFaces() {
  for (int i = 0; i < NFaces(); ++i) {
    faces_[i].resize(ndims_);
    for (int j = 0; j < NVertices(); ++j) {
      if (j != i) faces_[i][j] = j;
    }
  }
}

real_t Simplex::Magnitude() const {}

bool Simplex::IsInside(const std::vector<real_t> &x) const {}

bool Simplex::IsOnBoundary(const std::vector<real_t> &x) const {}

void Simplex::Print(std::ostream &os) const {}

}  // namespace mde
