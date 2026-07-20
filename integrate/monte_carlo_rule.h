// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: integrate/monte_carlo_rule.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_INTEGRATE_MONTE_CARLO_RULE_H_
#define MDECPP_INTEGRATE_MONTE_CARLO_RULE_H_

#include <cmath>
#include <cstdint>

#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"
#include "geometry/orthotope.h"
#include "geometry/sphere.h"
#include "integrate/integration_rule.h"
#include "integrate/quadrature.h"
#include "integrate/sphere_rule.h"
#include "random/generator.h"

namespace mdecpp {

template <FloatingPoint T>
class MonteCarloOrthotopeRule : public IntegrationRuleBase<T> {
 public:
  using Base = IntegrationRuleBase<T>;

  explicit MonteCarloOrthotopeRule(int n_dims) : Base(n_dims) {}

  MonteCarloOrthotopeRule(int n_dims, uint64_t seed)
      : Base(n_dims), has_seed_(true), seed_(seed) {}

  void SetSeed(uint64_t seed) {
    has_seed_ = true;
    seed_ = seed;
  }

  void ClearSeed() { has_seed_ = false; }

  bool HasSeed() const { return has_seed_; }
  uint64_t GetSeed() const { return seed_; }

  Quadrature<T> Generate(const Orthotope<T>& geometry, int n_points,
                         MemoryType mt = MemoryType::kHost) const {
    this->ValidateGeometry(geometry);
    MDECPP_VERIFY(n_points > 0, "Number of integration points must be positive");

    Quadrature<T> quadrature;
    quadrature.nodes.SetShape(DShape<2>(this->n_dims_, n_points), mt);
    quadrature.weights.SetShape(DShape<1>(n_points), mt);

    UniformGenerator<T> generator(T(0), T(1));
    PrepareGenerator(generator);

    const T* low = geometry.GetLow().HostRead();
    const T* high = geometry.GetHigh().HostRead();
    T* x = quadrature.nodes.HostWrite();
    T* w = quadrature.weights.HostWrite();
    const auto& x_map = quadrature.nodes.GetMap();
    const T weight = geometry.Magnitude() / T(n_points);

    for (int p = 0; p < n_points; ++p) {
      for (int d = 0; d < this->n_dims_; ++d) {
        const T u = generator.Next();
        x[x_map(d, p)] = low[d] + (high[d] - low[d]) * u;
      }
      w[p] = weight;
    }

    return quadrature;
  }

 private:
  bool has_seed_ = false;
  uint64_t seed_ = 0;

  template <typename Generator>
  void PrepareGenerator(Generator& generator) const {
    if (has_seed_) {
      generator.SetSeed(seed_);
    } else {
      generator.Reset();
    }
  }
};

template <FloatingPoint T>
class MonteCarloSphereRule : public SphereRuleBase<T> {
 public:
  using Base = SphereRuleBase<T>;

  explicit MonteCarloSphereRule(
      int n_dims,
      SphereCoordinateSystem coord = SphereCoordinateSystem::kCartesian)
      : Base(n_dims, coord) {}

  MonteCarloSphereRule(
      int n_dims, uint64_t seed,
      SphereCoordinateSystem coord = SphereCoordinateSystem::kCartesian)
      : Base(n_dims, coord), has_seed_(true), seed_(seed) {}

  void SetSeed(uint64_t seed) {
    has_seed_ = true;
    seed_ = seed;
  }

  void ClearSeed() { has_seed_ = false; }

  bool HasSeed() const { return has_seed_; }
  uint64_t GetSeed() const { return seed_; }

  Quadrature<T> Generate(const Sphere<T>& sphere, int n_points,
                         MemoryType mt = MemoryType::kHost) const {
    this->ValidateSphere(sphere);
    MDECPP_VERIFY(n_points > 0, "Number of integration points must be positive");

    Quadrature<T> quadrature;
    const bool output_cartesian =
        this->coord_ == SphereCoordinateSystem::kCartesian ||
        this->n_dims_ == 1;
    const int output_dims = output_cartesian ? this->n_dims_ : this->n_dims_ - 1;
    quadrature.nodes.SetShape(DShape<2>(output_dims, n_points), mt);
    quadrature.weights.SetShape(DShape<1>(n_points), mt);

    DMatrix<T> cartesian;
    T* cartesian_data = nullptr;
    if (output_cartesian) {
      cartesian_data = quadrature.nodes.HostWrite();
    } else {
      cartesian.SetShape(DShape<2>(this->n_dims_, n_points));
      cartesian_data = cartesian.HostWrite();
    }

    FillCartesianNodes(sphere, n_points, cartesian_data,
                       output_cartesian ? quadrature.nodes.GetMap()
                                        : cartesian.GetMap());

    T* weights = quadrature.weights.HostWrite();
    const T weight = sphere.Magnitude() / T(n_points);
    for (int p = 0; p < n_points; ++p) weights[p] = weight;

    if (!output_cartesian) {
      sphere.CartesianToSpherical(cartesian, quadrature.nodes);
      if (this->coord_ == SphereCoordinateSystem::kCosineSpherical) {
        this->ConvertStandardToCosineSpherical(quadrature.nodes);
      }
    }

    return quadrature;
  }

 private:
  bool has_seed_ = false;
  uint64_t seed_ = 0;

  template <typename Generator>
  void PrepareGenerator(Generator& generator) const {
    if (has_seed_) {
      generator.SetSeed(seed_);
    } else {
      generator.Reset();
    }
  }

  template <typename Map>
  void FillCartesianNodes(const Sphere<T>& sphere, int n_points, T* cartesian,
                          const Map& map) const {
    NormalGenerator<T> generator(T(0), T(1));
    PrepareGenerator(generator);

    const T* center = sphere.GetCenter().HostRead();
    const T radius = sphere.GetRadius();
    DVector<T> direction(this->n_dims_);
    T* direction_data = direction.HostWrite();

    for (int p = 0; p < n_points; ++p) {
      T norm_sq = T(0);
      do {
        norm_sq = T(0);
        for (int d = 0; d < this->n_dims_; ++d) {
          const T z = generator.Next();
          direction_data[d] = z;
          norm_sq += z * z;
        }
      } while (norm_sq <= T(0));

      const T scale = radius / std::sqrt(norm_sq);
      for (int d = 0; d < this->n_dims_; ++d) {
        cartesian[map(d, p)] = center[d] + scale * direction_data[d];
      }
    }
  }
};

}  // namespace mdecpp

#endif  // MDECPP_INTEGRATE_MONTE_CARLO_RULE_H_
