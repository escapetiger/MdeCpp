/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-07-21 00:09:31
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-07-21 00:09:31
 */

#ifndef MDE_MESH_GRID_H_
#define MDE_MESH_GRID_H_

#include <array>
#include <functional>
#include <stdexcept>
#include <vector>

#include "../utils/macros.h"
#include "../utils/meta.h"

namespace mde {

namespace mesh {

template <internal::scalar _T, int _Dimension> class Grid {
 public:
  Grid(const std::array<_T, _Dimension>& min,
       const std::array<_T, _Dimension>& max,
       const std::array<int, _Dimension>& partition)
      : partition_(partition) {
    for (int d = 0; d < _Dimension; ++d) {
      coordinates_[d].reserve(partition_[d] + 1);
      spacing_[d] = (max[d] - min[d]) / partition_[d];
      for (int i = 0; i <= partition_[d]; ++i) {
        _T x = min[d] + static_cast<_T>(i) * spacing_[d];
        coordinates_[d].push_back(x);
      }
    }
  }

  int Count(int dim) const MDE_NOEXCEPT { return partition_[dim] + 1; }

  int Partition(int dim) const MDE_NOEXCEPT { return partition_[dim]; }

  std::array<int, _Dimension>& Partition() MDE_NOEXCEPT { return partition_; }

  const std::array<int, _Dimension>& Partition() const MDE_NOEXCEPT {
    return partition_;
  }

  _T Spacing(int dim) const MDE_NOEXCEPT { return spacing_[dim]; }

  std::array<_T, _Dimension>& Spacing() MDE_NOEXCEPT { return spacing_; }

  const std::array<_T, _Dimension>& Spacing() const MDE_NOEXCEPT {
    return spacing_;
  }

  std::vector<_T>& Coordinate(int dim) MDE_NOEXCEPT {
    return coordinates_[dim];
  }

  const std::vector<_T>& Coordinate(int dim) const MDE_NOEXCEPT {
    return coordinates_[dim];
  }

  std::array<std::vector<_T>, _Dimension>& Coordinate() MDE_NOEXCEPT {
    return coordinates_;
  }

  const std::array<std::vector<_T>, _Dimension>& Coordinate() const
      MDE_NOEXCEPT {
    return coordinates_;
  }

 protected:
  std::array<int, _Dimension> partition_;
  std::array<_T, _Dimension> spacing_;
  std::array<std::vector<_T>, _Dimension> coordinates_;
};

}  // namespace mesh

}  // namespace mde

#endif  // MDE_MESH_GRID_H_
