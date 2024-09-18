/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-07-21 00:11:32
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-07-21 00:11:54
 */

#ifndef MDE_MESH_VERTEX_H_
#define MDE_MESH_VERTEX_H_

#include <algorithm>
#include <array>
#include <memory>

#include "../utils/macros.h"
#include "../utils/meta.h"

namespace mde {

namespace mesh {

template <internal::scalar _T, int _Dimension> class Vertex {
 public:
  using Coordinate = std::array<_T, _Dimension>;

  Vertex() = default;

  Vertex(const Vertex &) = default;

  Vertex &operator=(const Vertex &) = default;

  Vertex(std::initializer_list<_T> x) {
    std::copy(x.begin(), x.end(), coordinates_.begin());
  }

  Vertex(int dim, _T *x) { std::copy(x, x + dim, coordinates_); }

  explicit Vertex(const Coordinate &x) { coordinates_ = x; }

  _T &operator[](int i) MDE_NOEXCEPT { return coordinates_[i]; }

  const _T &operator[](int i) const MDE_NOEXCEPT { return coordinates_[i]; }

  _T &operator()(int i) { return coordinates_.at(i); }

  const _T &operator()(int i) const { return coordinates_.at(i); }

  _T &At(int i) { return coordinates_.at(i); }

  const _T &At(int i) const { return coordinates_.at(i); }

  void SetCoordinates(int dim, const _T *p) {
    std::copy(p, p + dim, coordinates_);
  }

  void SetCoordinates(const Coordinate &p) { coordinates_ = p; }

 protected:
  Coordinate coordinates_;
};

}  // namespace mesh

}  // namespace mde

#endif  // MDE_MESH_VERTEX_H_
