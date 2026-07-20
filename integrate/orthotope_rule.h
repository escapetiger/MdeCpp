// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: integrate/orthotope_rule.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_INTEGRATE_ORTHOTOPE_RULE_H_
#define MDECPP_INTEGRATE_ORTHOTOPE_RULE_H_

#include <algorithm>
#include <cmath>
#include <limits>

#include "algebra/lapack.h"
#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"
#include "geometry/orthotope.h"
#include "integrate/integration_rule.h"
#include "integrate/quadrature.h"

namespace mdecpp {

template <FloatingPoint T, typename Derived>
class OrthotopeRuleBase : public IntegrationRuleBase<T> {
 public:
  using Base = IntegrationRuleBase<T>;

  explicit OrthotopeRuleBase(int n_dims) : Base(n_dims) {}

  Quadrature<T> Generate(const Orthotope<T>& geometry, int n_points,
                         MemoryType mt = MemoryType::kHost) const {
    MDECPP_VERIFY(n_points > 0, "Number of integration points must be positive");
    DVector<int> n_points_per_dim(this->n_dims_);
    int* data = n_points_per_dim.HostWrite();
    for (int d = 0; d < this->n_dims_; ++d) data[d] = n_points;
    return Generate(geometry, n_points_per_dim, mt);
  }

  Quadrature<T> Generate(const Orthotope<T>& geometry,
                         const DVector<int>& n_points_per_dim,
                         MemoryType mt = MemoryType::kHost) const {
    this->ValidateGeometry(geometry);
    MDECPP_VERIFY(n_points_per_dim.GetSize() == this->n_dims_,
                  "Point-count vector dimension mismatch");

    const int nd = this->n_dims_;
    const int* np_data = n_points_per_dim.HostRead();
    int total_points = 1;
    int total_1d_points = 0;
    for (int d = 0; d < nd; ++d) {
      MDECPP_VERIFY(np_data[d] > 0,
                    "Number of integration points must be positive");
      total_points *= np_data[d];
      total_1d_points += np_data[d];
    }

    DVector<int> offsets(nd + 1);
    int* offsets_data = offsets.HostWrite();
    offsets_data[0] = 0;
    for (int d = 0; d < nd; ++d) offsets_data[d + 1] = offsets_data[d] + np_data[d];

    DVector<T> nodes_1d(total_1d_points);
    DVector<T> weights_1d(total_1d_points);
    T* nodes_1d_data = nodes_1d.HostWrite();
    T* weights_1d_data = weights_1d.HostWrite();
    const T* low_data = geometry.GetLow().HostRead();
    const T* high_data = geometry.GetHigh().HostRead();
    for (int d = 0; d < nd; ++d) {
      Quadrature1D<T> rule =
          derived().Generate1D(np_data[d], low_data[d], high_data[d]);
      const T* x = rule.nodes.HostRead();
      const T* w = rule.weights.HostRead();
      for (int i = 0; i < np_data[d]; ++i) {
        nodes_1d_data[offsets_data[d] + i] = x[i];
        weights_1d_data[offsets_data[d] + i] = w[i];
      }
    }

    Quadrature<T> quadrature;
    quadrature.nodes.SetShape(DShape<2>(nd, total_points), mt);
    quadrature.weights.SetShape(DShape<1>(total_points), mt);
    T* node_data = quadrature.nodes.HostWrite();
    T* weight_data = quadrature.weights.HostWrite();
    const auto& node_map = quadrature.nodes.GetMap();
    const auto& weight_map = quadrature.weights.GetMap();

    for (int p = 0; p < total_points; ++p) {
      int stride = 1;
      T weight = T(1);
      for (int d = 0; d < nd; ++d) {
        const int local_index = (p / stride) % np_data[d];
        const int offset = offsets_data[d] + local_index;
        node_data[node_map(d, p)] = nodes_1d_data[offset];
        weight *= weights_1d_data[offset];
        stride *= np_data[d];
      }
      weight_data[weight_map(p)] = weight;
    }

    return quadrature;
  }

 protected:
  const Derived& derived() const { return static_cast<const Derived&>(*this); }
};

template <FloatingPoint T>
class PeriodicTrapezoidalRule
    : public OrthotopeRuleBase<T, PeriodicTrapezoidalRule<T>> {
 public:
  using Base = OrthotopeRuleBase<T, PeriodicTrapezoidalRule<T>>;
  explicit PeriodicTrapezoidalRule(int n_dims) : Base(n_dims) {}

  Quadrature1D<T> Generate1D(int n_points, T lower, T upper) const {
    MDECPP_VERIFY(lower <= upper, "lower <= upper is required");
    Quadrature1D<T> rule(n_points);
    T* x = rule.nodes.HostWrite();
    T* w = rule.weights.HostWrite();

    if (lower == upper) {
      for (int i = 0; i < n_points; ++i) {
        x[i] = lower;
        w[i] = T(0);
      }
      return rule;
    }

    const T length = upper - lower;
    for (int i = 0; i < n_points; ++i) {
      x[i] = lower + length * T(i) / T(n_points);
      w[i] = length / T(n_points);
    }
    return rule;
  }
};

template <FloatingPoint T>
class ClosedNewtonCotesRule
    : public OrthotopeRuleBase<T, ClosedNewtonCotesRule<T>> {
 public:
  using Base = OrthotopeRuleBase<T, ClosedNewtonCotesRule<T>>;
  explicit ClosedNewtonCotesRule(int n_dims) : Base(n_dims) {}

  Quadrature1D<T> Generate1D(int n_points, T lower, T upper) const {
    MDECPP_VERIFY(lower <= upper, "lower <= upper is required");
    Quadrature1D<T> rule(n_points);
    T* x = rule.nodes.HostWrite();
    T* w = rule.weights.HostWrite();

    if (lower == upper) {
      for (int i = 0; i < n_points; ++i) {
        x[i] = lower;
        w[i] = T(0);
      }
      return rule;
    }

    if (n_points == 1) {
      x[0] = lower;
      w[0] = upper - lower;
      return rule;
    }

    DMatrix<T> moments(n_points, n_points);
    DVector<T> rhs(n_points);
    T* moment_data = moments.HostWrite();
    T* rhs_data = rhs.HostWrite();
    const auto& moment_map = moments.GetMap();
    for (int k = 0; k < n_points; ++k) {
      rhs_data[k] = T(1) / T(k + 1);
      for (int i = 0; i < n_points; ++i) {
        const T xi = T(i) / T(n_points - 1);
        moment_data[moment_map(k, i)] = std::pow(xi, k);
      }
    }

    DVector<T> weights_ref = LinearSolve(moments, rhs);
    const T length = upper - lower;
    const T* weights_ref_data = weights_ref.HostRead();
    for (int i = 0; i < n_points; ++i) {
      const T xi = T(i) / T(n_points - 1);
      x[i] = lower + length * xi;
      w[i] = length * weights_ref_data[i];
    }
    return rule;
  }
};

template <FloatingPoint T>
class GaussLegendreRule : public OrthotopeRuleBase<T, GaussLegendreRule<T>> {
 public:
  using Base = OrthotopeRuleBase<T, GaussLegendreRule<T>>;
  explicit GaussLegendreRule(int n_dims) : Base(n_dims) {}

  Quadrature1D<T> Generate1D(int n_points, T lower, T upper) const {
    MDECPP_VERIFY(lower <= upper, "lower <= upper is required");
    Quadrature1D<T> rule(n_points);
    T* x = rule.nodes.HostWrite();
    T* w = rule.weights.HostWrite();

    if (lower == upper) {
      for (int i = 0; i < n_points; ++i) {
        x[i] = lower;
        w[i] = T(0);
      }
      return rule;
    }

    DMatrix<T> jacobi(n_points, n_points);
    jacobi.SetZeros();
    T* jacobi_data = jacobi.HostWrite();
    const auto& jacobi_map = jacobi.GetMap();
    for (int i = 1; i < n_points; ++i) {
      const T two_i = T(2 * i);
      const T beta = T(0.5) / std::sqrt(T(1) - T(1) / (two_i * two_i));
      jacobi_data[jacobi_map(i - 1, i)] = beta;
      jacobi_data[jacobi_map(i, i - 1)] = beta;
    }

    SymmetricEigenResult<T> eig = SymmetricEigenDecompose(jacobi);
    const T length = upper - lower;
    const T* values = eig.values.HostRead();
    const T* vectors = eig.vectors.HostRead();
    const auto& vector_map = eig.vectors.GetMap();
    for (int i = 0; i < n_points; ++i) {
      x[i] = lower + length * (values[i] + T(1)) / T(2);
      w[i] = length * vectors[vector_map(0, i)] * vectors[vector_map(0, i)];
    }
    return rule;
  }
};

template <FloatingPoint T>
class GaussLobattoRule : public OrthotopeRuleBase<T, GaussLobattoRule<T>> {
 public:
  using Base = OrthotopeRuleBase<T, GaussLobattoRule<T>>;
  explicit GaussLobattoRule(int n_dims) : Base(n_dims) {}

  Quadrature1D<T> Generate1D(int n_points, T lower, T upper) const {
    MDECPP_VERIFY(lower <= upper, "lower <= upper is required");
    Quadrature1D<T> rule(n_points);
    T* x = rule.nodes.HostWrite();
    T* w = rule.weights.HostWrite();

    if (lower == upper) {
      for (int i = 0; i < n_points; ++i) {
        x[i] = lower;
        w[i] = T(0);
      }
      return rule;
    }

    const T length = upper - lower;
    if (n_points == 1) {
      x[0] = (lower + upper) / T(2);
      w[0] = length;
      return rule;
    }

    DVector<T> reference_nodes(n_points);
    T* xr = reference_nodes.HostWrite();
    const T pi = std::acos(T(-1));
    for (int i = 0; i < n_points; ++i) {
      xr[i] = std::cos(pi * T(n_points - 1 - i) / T(n_points - 1));
    }

    const int degree = n_points - 1;
    const T tol = T(16) * std::numeric_limits<T>::epsilon();
    for (int iter = 0; iter < 100; ++iter) {
      T max_delta = T(0);
      for (int i = 0; i < n_points; ++i) {
        T p_degree = T(0);
        T p_previous = T(0);
        EvalLegendrePair(degree, xr[i], p_degree, p_previous);
        const T delta =
            (xr[i] * p_degree - p_previous) / (T(n_points) * p_degree);
        xr[i] -= delta;
        max_delta = std::max(max_delta, std::abs(delta));
      }
      if (max_delta <= tol) break;
    }

    for (int i = 0; i < n_points; ++i) {
      T p_degree = T(0);
      T p_previous = T(0);
      EvalLegendrePair(degree, xr[i], p_degree, p_previous);
      x[i] = lower + length * (xr[i] + T(1)) / T(2);
      w[i] = length / (T(n_points) * T(n_points - 1) * p_degree * p_degree);
    }
    return rule;
  }

 private:
  static void EvalLegendrePair(int degree, T x, T& p_degree, T& p_previous) {
    if (degree == 0) {
      p_degree = T(1);
      p_previous = T(1);
      return;
    }
    T p0 = T(1);
    T p1 = x;
    if (degree == 1) {
      p_degree = p1;
      p_previous = p0;
      return;
    }
    for (int k = 2; k <= degree; ++k) {
      const T pk =
          (T(2 * k - 1) * x * p1 - T(k - 1) * p0) / T(k);
      p0 = p1;
      p1 = pk;
    }
    p_degree = p1;
    p_previous = p0;
  }
};

template <FloatingPoint T>
class GaussHermiteRule : public OrthotopeRuleBase<T, GaussHermiteRule<T>> {
 public:
  using Base = OrthotopeRuleBase<T, GaussHermiteRule<T>>;
  explicit GaussHermiteRule(int n_dims) : Base(n_dims) {}

  Quadrature1D<T> Generate1D(int n_points, T, T) const {
    Quadrature1D<T> rule(n_points);
    T* x = rule.nodes.HostWrite();
    T* w = rule.weights.HostWrite();

    if (n_points == 1) {
      x[0] = T(0);
      w[0] = T(1);
      return rule;
    }

    DMatrix<T> jacobi(n_points, n_points);
    jacobi.SetZeros();
    T* jacobi_data = jacobi.HostWrite();
    const auto& jacobi_map = jacobi.GetMap();
    for (int i = 1; i < n_points; ++i) {
      const T beta = std::sqrt(T(i));
      jacobi_data[jacobi_map(i - 1, i)] = beta;
      jacobi_data[jacobi_map(i, i - 1)] = beta;
    }

    SymmetricEigenResult<T> eig = SymmetricEigenDecompose(jacobi);
    const T* values = eig.values.HostRead();
    const T* vectors = eig.vectors.HostRead();
    const auto& vector_map = eig.vectors.GetMap();
    for (int i = 0; i < n_points; ++i) {
      x[i] = values[i];
      w[i] = vectors[vector_map(0, i)] * vectors[vector_map(0, i)];
    }
    return rule;
  }
};

}  // namespace mdecpp

#endif  // MDECPP_INTEGRATE_ORTHOTOPE_RULE_H_
