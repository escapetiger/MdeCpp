// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: integrate/quadrature.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_INTEGRATE_QUADRATURE_H_
#define MDECPP_INTEGRATE_QUADRATURE_H_

#include "generic/array/marray.h"

namespace mdecpp {

/// @brief Integration nodes and weights.
///
/// Nodes are stored as columns with shape `(n_dims, n_points)`, and weights
/// have shape `(n_points)`.
template <FloatingPoint T>
struct Quadrature {
  DMatrix<T> nodes;
  DVector<T> weights;

  Quadrature() = default;

  Quadrature(const DMatrix<T>& in_nodes, const DVector<T>& in_weights)
      : nodes(in_nodes), weights(in_weights) {}

  int GetNDims() const { return nodes.GetRank() == 2 ? nodes.GetExtent(0) : 0; }
  int GetNPoints() const { return weights.GetSize(); }
};

/// @brief One-dimensional quadrature nodes and weights.
template <FloatingPoint T>
struct Quadrature1D {
  DVector<T> nodes;
  DVector<T> weights;

  Quadrature1D() = default;

  explicit Quadrature1D(int n_points, MemoryType mt = MemoryType::kHost)
      : nodes(mt, n_points), weights(mt, n_points) {}
};

}  // namespace mdecpp

#endif  // MDECPP_INTEGRATE_QUADRATURE_H_
