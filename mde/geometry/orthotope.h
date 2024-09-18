/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-07-21 23:09:06
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-07-21 23:09:06
 */

#ifndef MDE_GEOMETRY_ORTHOTOPE_H_
#define MDE_GEOMETRY_ORTHOTOPE_H_

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <utility>

#include "../utils/macros.h"
#include "../utils/meta.h"

namespace mde {

namespace geometry {

template <internal::scalar _T, int _Dimension> class Orthotope {
 public:
  using Coordinate = std::array<_T, _Dimension>;

 protected:
  Coordinate min_;
  Coordinate max_;
  Coordinate length_;
  Coordinate center_;

 public:
  Orthotope() = default;
  Orthotope(const Coordinate& min, const Coordinate& max)
      : min_(min), max_(max) {
    std::transform(max_.cbegin(), max_.cend(), min_.cbegin(), length_.begin(),
                   std::minus<>());
    std::transform(max_.cbegin(), max_.cend(), min_.cbegin(), center_.begin(),
                   [](_T a, _T b) { return (a + b) / 2.; });
  }
  std::pair<Coordinate, Coordinate> BoundingBox() const {
    return std::make_pair(min_, max_);
  }
  _T Diameter() const {
    return std::sqrt(std::inner_product(length_.begin(), length_.end(),
                                        length_.begin(), 0.));
  }
  Coordinate& Min() MDE_NOEXCEPT { return min_; }
  Coordinate& Max() MDE_NOEXCEPT { return max_; }
  Coordinate& Length() MDE_NOEXCEPT { return length_; }
  Coordinate& Center() MDE_NOEXCEPT { return center_; }
  const Coordinate& Min() const MDE_NOEXCEPT { return min_; }
  const Coordinate& Max() const MDE_NOEXCEPT { return max_; }
  const Coordinate& Length() const MDE_NOEXCEPT { return length_; }
  const Coordinate& Center() const MDE_NOEXCEPT { return center_; }
  _T Volume() const {
    return std::accumulate(length_.cbegin(), length_.cend(), 1.,
                           std::multiplies<_T>());
  }
};

template <internal::scalar _T, int _Dimension>
class Hypercube : public Orthotope<_T, _Dimension> {
 protected:
  using Base = Orthotope<_T, _Dimension>;

 public:
  explicit Hypercube(_T center = 0., _T length = 1.) : Base() {
    std::fill(this->min_.begin(), this->min_.end(), center - length / 2.);
    std::fill(this->max_.begin(), this->max_.end(), center + length / 2.);
    std::fill(this->length_.begin(), this->length_.end(), length);
    std::fill(this->center_.begin(), this->center_.end(), center);
  }
};

template <internal::scalar _T> using Square = Hypercube<_T, 2>;

template <internal::scalar _T> using Cube = Hypercube<_T, 3>;

}  // namespace geometry

}  // namespace mde

#endif  // MDE_GEOMETRY_ORTHOTOPE_H_
