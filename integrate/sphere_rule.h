// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: integrate/sphere_rule.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_INTEGRATE_SPHERE_RULE_H_
#define MDECPP_INTEGRATE_SPHERE_RULE_H_

#include <algorithm>
#include <cmath>

#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"
#include "geometry/sphere.h"
#include "integrate/integration_rule.h"
#include "integrate/orthotope_rule.h"
#include "integrate/quadrature.h"

namespace mdecpp {

enum class SphereCoordinateSystem {
  kCartesian,
  kStandardSpherical,
  kCosineSpherical,
};

template <FloatingPoint T>
class SphereRuleBase : public IntegrationRuleBase<T> {
 public:
  using Base = IntegrationRuleBase<T>;

  explicit SphereRuleBase(
      int n_dims,
      SphereCoordinateSystem coord = SphereCoordinateSystem::kCartesian)
      : Base(n_dims), coord_(coord) {}

  SphereCoordinateSystem GetCoordinateSystem() const { return coord_; }

 protected:
  SphereCoordinateSystem coord_;

  int GetOutputNDims() const {
    return coord_ == SphereCoordinateSystem::kCartesian ? this->n_dims_
                                                        : this->n_dims_ - 1;
  }

  void ValidateSphere(const Sphere<T>& sphere) const {
    this->ValidateGeometry(sphere);
  }

  void ConvertStandardToCosineSpherical(DMatrix<T>& nodes) const {
    T* data = nodes.HostReadWrite();
    const auto& map = nodes.GetMap();
    const int n_points = nodes.GetExtent(1);
    for (int p = 0; p < n_points; ++p) {
      for (int d = 0; d < this->n_dims_ - 2; ++d) {
        data[map(d, p)] = -std::cos(data[map(d, p)]);
      }
    }
  }
};

template <FloatingPoint T>
class GaussTrapezoidalRule : public SphereRuleBase<T> {
 public:
  using Base = SphereRuleBase<T>;

  explicit GaussTrapezoidalRule(
      int n_dims,
      SphereCoordinateSystem coord = SphereCoordinateSystem::kCartesian)
      : Base(n_dims, coord) {}

  Quadrature<T> Generate(const Sphere<T>& sphere, int n_points,
                         MemoryType mt = MemoryType::kHost) const {
    MDECPP_VERIFY(n_points > 0, "Number of integration points must be positive");
    DVector<int> n_points_per_dim(std::max(1, sphere.GetNSphDims()));
    int* data = n_points_per_dim.HostWrite();
    for (int d = 0; d < n_points_per_dim.GetSize(); ++d) data[d] = n_points;
    return Generate(sphere, n_points_per_dim, mt);
  }

  Quadrature<T> Generate(const Sphere<T>& sphere,
                         const DVector<int>& n_points_per_sph_dim,
                         MemoryType mt = MemoryType::kHost) const {
    this->ValidateSphere(sphere);

    if (this->n_dims_ == 1) {
      return GenerateZeroSphere(sphere, n_points_per_sph_dim, mt);
    }

    const int nsd = sphere.GetNSphDims();
    MDECPP_VERIFY(n_points_per_sph_dim.GetSize() == nsd,
                  "Point-count vector dimension mismatch");

    const int* np_data = n_points_per_sph_dim.HostRead();
    int total_points = 1;
    int total_1d_points = 0;
    for (int d = 0; d < nsd; ++d) {
      MDECPP_VERIFY(np_data[d] > 0,
                    "Number of integration points must be positive");
      total_points *= np_data[d];
      total_1d_points += np_data[d];
    }

    DVector<int> offsets(nsd + 1);
    int* offsets_data = offsets.HostWrite();
    offsets_data[0] = 0;
    for (int d = 0; d < nsd; ++d) {
      offsets_data[d + 1] = offsets_data[d] + np_data[d];
    }

    DVector<T> nodes_1d(total_1d_points);
    DVector<T> weights_1d(total_1d_points);
    T* nodes_1d_data = nodes_1d.HostWrite();
    T* weights_1d_data = weights_1d.HostWrite();

    GaussLobattoRule<T> lobatto(1);
    for (int d = 0; d < nsd - 1; ++d) {
      Quadrature1D<T> rule = lobatto.Generate1D(np_data[d], T(-1), T(1));
      CopyRule1D(rule, offsets_data[d], np_data[d], nodes_1d_data,
                 weights_1d_data);
    }

    PeriodicTrapezoidalRule<T> periodic(1);
    Quadrature1D<T> azimuth =
        periodic.Generate1D(np_data[nsd - 1], T(0), T(2) * Pi());
    CopyRule1D(azimuth, offsets_data[nsd - 1], np_data[nsd - 1],
               nodes_1d_data, weights_1d_data);

    DMatrix<T> angular_nodes(nsd, total_points);
    T* angular_data = angular_nodes.HostWrite();
    const auto& angular_map = angular_nodes.GetMap();

    Quadrature<T> quadrature;
    quadrature.nodes.SetShape(DShape<2>(this->GetOutputNDims(), total_points),
                              mt);
    quadrature.weights.SetShape(DShape<1>(total_points), mt);
    T* node_data = quadrature.nodes.HostWrite();
    T* weight_data = quadrature.weights.HostWrite();
    const auto& node_map = quadrature.nodes.GetMap();
    const auto& weight_map = quadrature.weights.GetMap();

    const T radius = sphere.GetRadius();
    const T radius_scale = radius > T(0) ? std::pow(radius, nsd) : T(0);
    for (int p = 0; p < total_points; ++p) {
      int stride = 1;
      T weight = radius_scale;
      for (int d = 0; d < nsd; ++d) {
        const int local_index = (p / stride) % np_data[d];
        const int offset = offsets_data[d] + local_index;
        const T raw = nodes_1d_data[offset];
        const T angular =
            d == nsd - 1 ? raw : std::acos(std::clamp(-raw, T(-1), T(1)));
        angular_data[angular_map(d, p)] = angular;

        if (this->coord_ == SphereCoordinateSystem::kCosineSpherical) {
          node_data[node_map(d, p)] = raw;
        } else if (this->coord_ == SphereCoordinateSystem::kStandardSpherical) {
          node_data[node_map(d, p)] = angular;
        }

        T jacobian_factor = T(1);
        if (d < nsd - 1) {
          const T exponent = T(nsd - 2 - d) / T(2);
          if (exponent > T(0)) {
            jacobian_factor =
                std::pow(std::max(T(0), T(1) - raw * raw), exponent);
          }
        }
        weight *= weights_1d_data[offset] * jacobian_factor;
        stride *= np_data[d];
      }
      weight_data[weight_map(p)] = weight;
    }

    if (this->coord_ == SphereCoordinateSystem::kCartesian) {
      sphere.SphericalToCartesian(angular_nodes, quadrature.nodes);
    }

    return quadrature;
  }

 private:
  static T Pi() { return std::acos(T(-1)); }

  static void CopyRule1D(const Quadrature1D<T>& rule, int offset, int n_points,
                         T* nodes_data, T* weights_data) {
    const T* x = rule.nodes.HostRead();
    const T* w = rule.weights.HostRead();
    for (int i = 0; i < n_points; ++i) {
      nodes_data[offset + i] = x[i];
      weights_data[offset + i] = w[i];
    }
  }

  Quadrature<T> GenerateZeroSphere(const Sphere<T>& sphere,
                                   const DVector<int>& n_points_per_sph_dim,
                                   MemoryType mt) const {
    MDECPP_VERIFY(n_points_per_sph_dim.GetSize() == 1,
                  "Point-count vector dimension mismatch");
    MDECPP_VERIFY(n_points_per_sph_dim.HostRead()[0] == 2,
                  "For a zero-sphere, the point count must be 2");

    Quadrature<T> quadrature;
    quadrature.nodes.SetShape(DShape<2>(1, 2), mt);
    quadrature.weights.SetShape(DShape<1>(2), mt);

    const T center = sphere.GetCenter().HostRead()[0];
    const T radius = sphere.GetRadius();
    T* node_data = quadrature.nodes.HostWrite();
    T* weight_data = quadrature.weights.HostWrite();
    const auto& node_map = quadrature.nodes.GetMap();
    node_data[node_map(0, 0)] = center - radius;
    node_data[node_map(0, 1)] = center + radius;
    weight_data[0] = radius > T(0) ? T(1) : T(0);
    weight_data[1] = radius > T(0) ? T(1) : T(0);
    return quadrature;
  }
};

}  // namespace mdecpp

#endif  // MDECPP_INTEGRATE_SPHERE_RULE_H_
