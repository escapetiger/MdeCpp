// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: geometry/orthotope.cc
// Author: Yi Cai
// Date: 2025-07-06
// ============================================================================

#include "orthotope.h"

namespace mde {

real_t Orthotope::Magnitude() const {
  real_t result = 1;
  for (int d = 0; d < ndims_; ++d) {
    result *= bbox_[2 * d + 1] - bbox_[2 * d];
  }
  return result;
}

bool Orthotope::IsInside(const std::vector<real_t> &x) const {
  for (int d = 0; d < ndims_; ++d) {
    if (FuzzyLess<real_t>{}(x[d], bbox_[2 * d]) ||
        FuzzyGreater<Real>{}(x[d], bbox_[2 * d + 1])) {
      return false;
    }
  }
  return true;
}

bool Orthotope::IsOnBoundary(const std::vector<real_t> &x) const {
  for (int d = 0; d < ndims_; ++d) {
    if (FuzzyNotEqual<real_t>{}(x[d], bbox_[2 * d]) &&
        FuzzyNotEqual<Real>{}(x[d], bbox_[2 * d + 1])) {
      return false;
    }
  }
  return true;
}

void Orthotope::Print(std::ostream &os) const {
  os << ndims_ << "D Orthotope Information:\n";
  os << "  Vertices: ";
  MdePrint(os, vertices_);
  os << '\n';
  os << "  Faces: ";
  MdePrint(os, faces_);
  os << '\n';
  os << "  BBox: ";
  MdePrint(os, bbox_);
  os << '\n';
  os << "  Outer normals: ";
  MdePrint(os, outer_normals_);
  os << '\n';
}

void Orthotope::UpdateVertices() {
  for (int i = 0; i < NVertices(); ++i) {
    vertices_[i].resize(ndims_);
    for (int j = 0; j < ndims_; ++j) {
      if (((i >> j) & 1) == 0) {
        vertices_[i][j] = bbox_[2 * j];
      } else {
        vertices_[i][j] = bbox_[2 * j + 1];
      }
    }
  }
}

void Orthotope::UpdateFaces() {
  for (int i = 0; i < ndims_; ++i) {
    faces_[2 * i].resize(Pow<int>{}(2, ndims_ - 1));
    faces_[2 * i + 1].resize(Pow<int>{}(2, ndims_ - 1));
    real_t k1 = 0, k2 = 0;
    for (int j = 0; j < NVertices(); ++j) {
      if (((j >> i) & 1) == 0) {
        faces_[2 * i][k1++] = j;
      } else {
        faces_[2 * i + 1][k2++] = j;
      }
    }
  }
}

void Orthotope::UpdateOuterNormals() {
  for (int d = 0; d < ndims_; ++d) {
    outer_normals_[2 * d].resize(ndims_);
    outer_normals_[2 * d + 1].resize(ndims_);
    outer_normals_[2 * d][d] = -1.;
    outer_normals_[2 * d + 1][d] = 1.;
  }
}

}  // namespace mde
