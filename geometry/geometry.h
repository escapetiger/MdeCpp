// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: geometry/geometry.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_GEOMETRY_H_
#define MDECPP_GEOMETRY_H_

namespace mdecpp {

template <typename Derived>
class Geometry {
 public:
  /// @brief Default constructor
  Geometry() = default;

  /// @brief Constructor with number of dimensions
  /// @param n_dims Number of dimensions
  explicit Geometry(int n_dims) : n_dims_(n_dims) {}

  /// @brief Destructor
  virtual ~Geometry() = default;

  /// @brief Get the number of dimensions
  /// @return Number of dimensions
  int GetNDims() const { return n_dims_; }

  /// @brief Calculate the magnitude (measure) of the geometry
  ///
  /// Returns the measure of the geometric domain:
  /// - 1D: length
  /// - 2D: area
  /// - 3D: volume
  /// - nD: hypervolume
  ///
  /// @return Magnitude of the geometry
  virtual T Magnitude() const = 0;

  /// @brief Test if points are inside the geometry
  ///
  /// Determines whether points lie strictly within the interior of the
  /// geometry, excluding the boundary.
  ///
  /// @tparam Input Input tensor type
  /// @tparam Output Output tensor type
  /// @param X Input tensor with shape (n_dims, np)
  /// @param Y Output tensor with shape (np,) [output]
  template <typename Input, typename Output>
  void IsInside(const Input& X, Output& Y) const {
    MDECPP_VERIFY(X.GetExtent(0) == n_dims_,
                  "Input dimension mismatch: expected "
                      << n_dims_ << " but got " << X.GetExtent(0));

    static_cast<const Derived*>(this)->IsInsideImpl(X, Y);
  }

  /// @brief Test if points are on the boundary of the geometry
  ///
  /// Determines whether points lie exactly on the boundary surface of
  /// the geometry.
  ///
  /// @tparam Input Input tensor type
  /// @tparam Output Output tensor type
  /// @param X Input tensor with shape (n_dims, np)
  /// @param Y Output tensor with shape (np,) [output]
  template <typename Input, typename Output>
  void IsOnBoundary(const Input& X, Output& Y) const {
    MDECPP_VERIFY(X.GetExtent(0) == n_dims_,
                  "Input dimension mismatch: expected "
                      << n_dims_ << " but got " << X.GetExtent(0));

    static_cast<const Derived*>(this)->IsOnBoundaryImpl(X, Y);
  }

 protected:
  int n_dims_;
};

}  // namespace mdecpp

#endif  // MDECPP_GEOMETRY_H_
