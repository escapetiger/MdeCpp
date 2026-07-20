// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: geometry/gobject.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_GOBJECT_H_
#define MDECPP_GOBJECT_H_

#include <limits>

#include "generic/core/globals.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"

namespace mdecpp {

/// @brief Base class for geometric objects with an ambient dimension.
///
/// This base stores only the dimension shared by domains, surfaces, and
/// algorithms such as intersectors. Domain-specific operations live in
/// GShape.
///
/// @tparam T Numeric value type
template <FloatingPoint T>
class GObject {
 public:
  using ValueType = T;

  /// @brief Default constructor
  GObject() : n_dims_(0) {}

  /// @brief Constructor with number of dimensions
  /// @param n_dims Number of dimensions
  explicit GObject(int n_dims) : n_dims_(n_dims) {}

  /// @brief Destructor
  ~GObject() = default;

  /// @brief Default geometric tolerance for floating-point predicates.
  static constexpr T Tolerance() {
    return Sqrt(std::numeric_limits<T>::epsilon());
  }

  /// @brief Get the number of dimensions
  /// @return Number of dimensions
  int GetNDims() const { return n_dims_; }

  /// @brief Check if the geometry has a valid positive dimension.
  bool IsWellDefined() const { return n_dims_ > 0; }

 protected:
  int n_dims_;
};

/// @brief CRTP base class for geometric shapes with measure and point queries.
///
/// Point arrays are expected to have shape `(n_dims, n_points)`, and indicator
/// outputs are expected to have shape `(n_points)`.
///
/// @tparam T Numeric value type
/// @tparam Derived Derived domain type
template <FloatingPoint T, typename Derived>
class GShape : public GObject<T> {
 public:
  using Base = GObject<T>;
  using ValueType = T;

  /// @brief Get reference to derived class.
  Derived& derived() { return static_cast<Derived&>(*this); }

  /// @brief Get const reference to derived class.
  const Derived& derived() const { return static_cast<const Derived&>(*this); }

  /// @brief Default constructor
  GShape() : Base() {}

  /// @brief Constructor with number of dimensions
  /// @param n_dims Number of dimensions
  explicit GShape(int n_dims) : Base(n_dims) {}

  /// @brief Destructor
  ~GShape() = default;

  /// @brief Calculate the magnitude (measure) of the geometry
  ///
  /// Returns the measure of the geometric domain:
  /// - 1D: length
  /// - 2D: area
  /// - 3D: volume
  /// - nD: hypervolume
  ///
  /// @return Magnitude of the geometry
  T Magnitude() const {
    MDECPP_VERIFY(this->IsWellDefined(), "Geometric object is not well-defined");
    return derived().MagnitudeImpl();
  }

  /// @brief Test if points are inside the geometry
  ///
  /// Determines whether points lie strictly within the interior of the
  /// geometry, excluding the boundary.
  ///
  /// @tparam Input Input tensor type
  /// @tparam Output Output tensor type
  /// @param X Input tensor with shape (n_dims, np)
  /// @param Y Output tensor with shape (np,) [output]
  template <DenseTensorLike Input, DenseTensorLike Output>
  void IsInside(const Input& X, Output& Y) const {
    ValidatePointQuery(X, Y, "IsInside");
    derived().IsInsideImpl(X, Y);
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
  template <DenseTensorLike Input, DenseTensorLike Output>
  void IsOnBoundary(const Input& X, Output& Y) const {
    ValidatePointQuery(X, Y, "IsOnBoundary");
    derived().IsOnBoundaryImpl(X, Y);
  }

 private:
  template <DenseTensorLike Input, DenseTensorLike Output>
  void ValidatePointQuery(const Input& X, const Output& Y,
                          const char* name) const {
    MDECPP_VERIFY(this->IsWellDefined(), "Geometric object is not well-defined");
    MDECPP_VERIFY(X.GetRank() == 2,
                  name << ": point array must have rank 2, got rank "
                       << X.GetRank());
    MDECPP_VERIFY(X.GetExtent(0) == this->n_dims_,
                  name << ": input dimension mismatch, expected "
                       << this->n_dims_ << " but got " << X.GetExtent(0));
    MDECPP_VERIFY(Y.GetRank() == 1,
                  name << ": output indicator array must have rank 1, got rank "
                       << Y.GetRank());
    MDECPP_VERIFY(Y.GetSize() == X.GetExtent(1),
                  name << ": output size mismatch, expected " << X.GetExtent(1)
                       << " but got " << Y.GetSize());
  }
};

}  // namespace mdecpp

#endif  // MDECPP_GOBJECT_H_
