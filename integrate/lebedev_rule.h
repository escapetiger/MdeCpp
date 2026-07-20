// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: integrate/lebedev_rule.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_INTEGRATE_LEBEDEV_RULE_H_
#define MDECPP_INTEGRATE_LEBEDEV_RULE_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"
#include "geometry/sphere.h"
#include "integrate/lebedev_tables.h"
#include "integrate/quadrature.h"
#include "integrate/sphere_rule.h"

namespace mdecpp {

template <FloatingPoint T>
class LebedevRule : public SphereRuleBase<T> {
 public:
  using Base = SphereRuleBase<T>;

  explicit LebedevRule(
      SphereCoordinateSystem coord = SphereCoordinateSystem::kCartesian)
      : Base(3, coord) {}

  static DVector<int> AvailablePointCounts() {
    DVector<int> result(
        static_cast<int>(lebedev_detail::kLebedevTables.size()));
    int* data = result.HostWrite();
    for (int i = 0; i < result.GetSize(); ++i) {
      data[i] =
          lebedev_detail::kLebedevTables[static_cast<std::size_t>(i)].n_points;
    }
    return result;
  }

  static constexpr bool IsAvailable(int n_points) {
    for (const auto& table : lebedev_detail::kLebedevTables) {
      if (table.n_points == n_points) return true;
    }
    return false;
  }

  static constexpr int Precision(int n_points) {
    const auto* table = FindTable(n_points);
    return table == nullptr ? -1 : table->precision;
  }

  static int SelectPointCountForPrecision(int min_precision) {
    MDECPP_VERIFY(min_precision >= 0,
                  "Lebedev precision must be nonnegative");
    for (const auto& table : lebedev_detail::kLebedevTables) {
      if (table.precision >= min_precision) return table.n_points;
    }
    MDECPP_VERIFY(false,
                  "No available Lebedev rule reaches precision "
                      << min_precision);
    return 0;
  }

  Quadrature<T> Generate(const Sphere<T>& sphere, int n_points,
                         MemoryType mt = MemoryType::kHost) const {
    this->ValidateSphere(sphere);
    MDECPP_VERIFY(n_points > 0, "Number of integration points must be positive");
    MDECPP_VERIFY(IsAvailable(n_points),
                  "Unsupported Lebedev point count: " << n_points);

    Quadrature<T> quadrature;
    const bool output_cartesian =
        this->coord_ == SphereCoordinateSystem::kCartesian;
    quadrature.nodes.SetShape(DShape<2>(this->GetOutputNDims(), n_points), mt);
    quadrature.weights.SetShape(DShape<1>(n_points), mt);

    DMatrix<T> cartesian;
    T* cartesian_data = nullptr;
    if (output_cartesian) {
      cartesian_data = quadrature.nodes.HostWrite();
    } else {
      cartesian.SetShape(DShape<2>(this->n_dims_, n_points));
      cartesian_data = cartesian.HostWrite();
    }

    T* weights = quadrature.weights.HostWrite();
    int generated = 0;
    if (output_cartesian) {
      FillCartesianRule(sphere, n_points, cartesian_data, weights,
                        quadrature.nodes.GetMap(), &generated);
    } else {
      FillCartesianRule(sphere, n_points, cartesian_data, weights,
                        cartesian.GetMap(), &generated);
      sphere.CartesianToSpherical(cartesian, quadrature.nodes);
      if (this->coord_ == SphereCoordinateSystem::kCosineSpherical) {
        this->ConvertStandardToCosineSpherical(quadrature.nodes);
      }
    }

    MDECPP_VERIFY(generated == n_points,
                  "Lebedev generator produced "
                      << generated << " points instead of " << n_points);
    return quadrature;
  }

 private:
  static constexpr const lebedev_detail::LebedevTableSpec* FindTable(
      int n_points) {
    for (const auto& table : lebedev_detail::kLebedevTables) {
      if (table.n_points == n_points) return &table;
    }
    return nullptr;
  }

  template <typename Map>
  void FillCartesianRule(const Sphere<T>& sphere, int n_points, T* nodes,
                         T* weights, const Map& map, int* generated) const {
    const T* center = sphere.GetCenter().HostRead();
    const T radius = sphere.GetRadius();
    const T weight_scale = sphere.Magnitude();

    const auto* table = FindTable(n_points);
    MDECPP_VERIFY(table != nullptr,
                  "Unsupported Lebedev point count: " << n_points);
    for (int i = 0; i < table->n_orbits; ++i) {
      const auto& orbit = table->orbits[i];
      AddOrbit(orbit.code, T(orbit.a), T(orbit.b), T(orbit.weight), center,
               radius, weight_scale, nodes, weights, map, generated);
    }
  }

  template <typename Map>
  void AddOrbit(int code, T a, T b, T normalized_weight, const T* center,
                T radius, T weight_scale, T* nodes, T* weights,
                const Map& map, int* generated) const {
    std::array<T, 3> base = OrbitBase(code, a, b);
    constexpr std::array<std::array<int, 3>, 6> perms = {{
        {{0, 1, 2}},
        {{0, 2, 1}},
        {{1, 0, 2}},
        {{1, 2, 0}},
        {{2, 0, 1}},
        {{2, 1, 0}},
    }};

    std::array<std::array<T, 3>, 48> seen{};
    int n_seen = 0;
    for (const auto& perm : perms) {
      for (int sx : {-1, 1}) {
        for (int sy : {-1, 1}) {
          for (int sz : {-1, 1}) {
            std::array<T, 3> point = {
                T(sx) * base[perm[0]],
                T(sy) * base[perm[1]],
                T(sz) * base[perm[2]],
            };
            if (ContainsPoint(seen, n_seen, point)) continue;

            seen[n_seen++] = point;
            for (int d = 0; d < 3; ++d) {
              nodes[map(d, *generated)] = center[d] + radius * point[d];
            }
            weights[*generated] = normalized_weight * weight_scale;
            ++(*generated);
          }
        }
      }
    }
  }

  std::array<T, 3> OrbitBase(int code, T a, T b) const {
    switch (code) {
      case 1:
        return {T(1), T(0), T(0)};
      case 2: {
        const T s = std::sqrt(T(0.5));
        return {T(0), s, s};
      }
      case 3: {
        const T s = std::sqrt(T(1) / T(3));
        return {s, s, s};
      }
      case 4:
        return {a, a, std::sqrt(std::max(T(0), T(1) - T(2) * a * a))};
      case 5:
        return {a, std::sqrt(std::max(T(0), T(1) - a * a)), T(0)};
      case 6:
        return {a, b, std::sqrt(std::max(T(0), T(1) - a * a - b * b))};
      default:
        MDECPP_VERIFY(false, "Invalid Lebedev orbit code: " << code);
        return {T(0), T(0), T(0)};
    }
  }

  static bool ContainsPoint(const std::array<std::array<T, 3>, 48>& points,
                            int n_points,
                            const std::array<T, 3>& point) {
    for (int i = 0; i < n_points; ++i) {
      if (points[i][0] == point[0] && points[i][1] == point[1] &&
          points[i][2] == point[2]) {
        return true;
      }
    }
    return false;
  }
};

}  // namespace mdecpp

#endif  // MDECPP_INTEGRATE_LEBEDEV_RULE_H_
