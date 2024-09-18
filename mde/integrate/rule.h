/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-07-21 00:17:39
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-07-21 00:17:39
 */

#ifndef MDE_INTEGRATE_RULE_H_
#define MDE_INTEGRATE_RULE_H_

#include <array>
#include <vector>

#include "../geometry/orthotope.h"
#include "../geometry/sphere.h"
#include "../utils/cast.h"
#include "../utils/error.h"

namespace mde {

namespace integrate {

template <std::floating_point _T, int _Dimension> class IntegrateRule {
 public:
  using IntegratePoint = std::array<_T, _Dimension + 1>;

 protected:
  std::vector<IntegratePoint> points_;

 public:
  explicit IntegrateRule(int size) : points_(size) {}

  virtual ~IntegrateRule() = default;

  int Size() const { return SizeToInt::Map(points_.size()); }

  constexpr int FullDimension() const MDE_NOEXCEPT { return (_Dimension + 1); }

  constexpr int Dimension() const MDE_NOEXCEPT { return _Dimension; }

  std::vector<IntegratePoint>& operator()() MDE_NOEXCEPT { return points_; }

  const std::vector<IntegratePoint>& operator()() const MDE_NOEXCEPT {
    return points_;
  }

  IntegratePoint& operator()(int offset) MDE_NOEXCEPT {
    return points_[offset];
  }

  const IntegratePoint& operator()(int offset) const MDE_NOEXCEPT {
    return points_[offset];
  }

  _T& operator()(int offset, int dim) MDE_NOEXCEPT {
    return points_[offset][dim];
  }

  const _T& operator()(int offset, int dim) const MDE_NOEXCEPT {
    return points_[offset][dim];
  }

  void SetPointFromTranspose(
      const std::array<std::vector<_T>, _Dimension + 1>& transpose) {
    for (int j = 0; j < FullDimension(); ++j) {
      MDE_THROW(SizeToInt::Map(transpose[j].size()) != Size(),
                std::runtime_error("invalid integrate point"));
    }

    for (int i = 0; i < Size(); ++i) {
      for (int j = 0; j < FullDimension(); ++j) {
        points_[i][j] = transpose[j][i];
      }
    }
  }
};

template <std::floating_point _T, int _Dimension>
class UnitCubeRule : public IntegrateRule<_T, _Dimension> {
 protected:
  using Geometry = mde::geometry::Hypercube<_T, _Dimension>;

 public:
  explicit UnitCubeRule(int size, _T center = 0.)
      : IntegrateRule<_T, _Dimension>(size), geometry_(center) {}

  Geometry& GetGeometry() MDE_NOEXCEPT { return geometry_; }

  const Geometry& GetGeometry() const MDE_NOEXCEPT { return geometry_; }

 private:
  Geometry geometry_;
};

template <std::floating_point _T, int _Dimension>
class UnitSphereRule : public IntegrateRule<_T, _Dimension> {
 protected:
  using Geometry = mde::geometry::Hypersphere<_T, _Dimension>;

 public:
  explicit UnitSphereRule(int size)
      : IntegrateRule<_T, _Dimension>(size), geometry_() {}

  Geometry& GetGeometry() MDE_NOEXCEPT { return geometry_; }

  const Geometry& GetGeometry() const MDE_NOEXCEPT { return geometry_; }

 private:
  Geometry geometry_;
};

}  // namespace integrate

}  // namespace mde

#endif  // MDE_INTEGRATE_RULE_H_
