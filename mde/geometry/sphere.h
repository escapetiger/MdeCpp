/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-07-22 09:59:01
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-07-22 09:59:01
 */

#ifndef MDE_GEOMETRY_SPHERE_H_
#define MDE_GEOMETRY_SPHERE_H_

#include <algorithm>
#include <cmath>
#include <utility>

#include "../utils/macros.h"
#include "../utils/meta.h"

namespace mde {

namespace geometry {

template <internal::scalar _T, int _Dimension> class Hypersphere {
 public:
  using Coordinate = std::array<_T, _Dimension>;

 protected:
  Coordinate center_;
  _T radius_;

 public:
  Hypersphere() : center_(), radius_(1.) {}
  Hypersphere(const Coordinate& center, _T radius)
      : center_(center), radius_(radius) {}
  std::pair<Coordinate, Coordinate> BoundingBox() const {
    Coordinate min, max;
    std::transform(center_.cbegin(), center_.cend(), min.begin(),
                   [=, this](_T c) { return c - this->radius_; });
    std::transform(center_.cbegin(), center_.cend(), max.begin(),
                   [=, this](_T c) { return c + this->radius_; });
    return std::make_pair(min, max);
  }
  Coordinate& Center() MDE_NOEXCEPT { return center_; }
  const Coordinate& Center() const MDE_NOEXCEPT { return center_; }
  _T Diameter() const MDE_NOEXCEPT { return 2. * radius_; }
  _T Radius() const MDE_NOEXCEPT { return radius_; }
  _T Area() const {
    return 2. * std::pow(M_PI, static_cast<_T>(_Dimension) / 2.) /
           std::tgamma(static_cast<_T>(_Dimension) / 2.) *
           std::pow(radius_, static_cast<_T>(_Dimension) - 1.);
  }
};

template <internal::scalar _T> using Circle = Hypersphere<_T, 2>;

template <internal::scalar _T> using Sphere = Hypersphere<_T, 3>;

}  // namespace geometry

}  // namespace mde

#endif  // MDE_GEOMETRY_SPHERE_H_
