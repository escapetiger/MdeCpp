// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: geometry/orthotope.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_ORTHOTOPE_H_
#define MDECPP_ORTHOTOPE_H_

#include <utility>
#include "generic/array/marray.h"
#include "geometry/geometry.h"

namespace mdecpp {

/// @brief Orthotope geometry in n-dimensional space
///
/// An orthotope (hyperrectangle) is defined by its lower and upper bounds
/// in each dimension. This class provides methods to compute its magnitude
/// (volume) and to test point inclusion and boundary conditions.
//// @tparam T Numeric type (e.g., double, float)
template <typename T>
class Orthotope : public Geometry<Orthotope<T>> {
 public:
  using Self = Orthotope<T>;
  using Base = Geometry<Self>;
  friend class Geometry<Self>;

 public:
  /// @brief Default constructor for Orthotope
  Orthotope() : Base() {}

  /// @brief Constructor for Orthotope
  /// @param n_dims Number of dimensions
  /// @param lower_bounds Lower bounds for each dimension (size n_dims)
  /// @param upper_bounds Upper bounds for each dimension (size n_dims)
  Orthotope(const DVector<T>& low, const DVector<T>& high)
      : Base(low.GetExtent(0)), low_(low), high_(high) {}

  /// @brief Destructor
  virtual ~Orthotope() = default;

  /// @brief Calculate the magnitude (measure) of the orthotope
  /// @return Volume of the orthotope
  T Magnitude() const override {
    T volume = T(1);
    for (int i = 0; i < this->n_dims_; ++i) {
      volume *= (high_[i] - low_[i]);
    }
    return volume;
  }

  /// @brief Set lower bounds
  /// @param low New lower bounds vector
  void SetLow(const DVector<T>& low) { low_ = low; }

  /// @brief Set upper bounds
  /// @param high New upper bounds vector
  void SetHigh(const DVector<T>& high) { high_ = high; }

  /// @brief Get lower bounds
  /// @return Lower bounds vector
  DVector<T>& GetLow() { return low_; }
  const DVector<T>& GetLow() const { return low_; }

  /// @brief Get upper bounds
  /// @return Upper bounds vector
  DVector<T>& GetHigh() { return high_; }
  const DVector<T>& GetHigh() const { return high_; }

  /// @brief Get bounding box
  /// @return Pair of (lower bounds, upper bounds)
  std::pair<DVector<T>, DVector<T>> GetBBox() const { return {low_, high_}; }

  /// @brief Get number of faces
  /// @return Number of faces (2 * n_dims)
  int GetNFaces() const { return 2 * this->n_dims_; }

  /// @brief Create a unit box orthotope in n-dimensional space
  /// @param n_dims Number of dimensions
  /// @return Orthotope representing the unit box
  static Orthotope<T> Unit(int n_dims) {
    DVector<T> low(n_dims);
    DVector<T> high(n_dims);
    low.SetZeros();
    high.SetOnes();
    return Orthotope<T>(low, high);
  }

 protected:
  DVector<T> low_;   ///< Lower bounds for each dimension
  DVector<T> high_;  ///< Upper bounds for each dimension

  /// @brief Implementation of IsInside
  template <typename Input, typename Output>
  void IsInsideImpl(const Input& X, Output& Y) const {
    const int n_pts = X.GetExtent(1);
    for (int p = 0; p < n_pts; ++p) {
      bool inside = true;
      for (int d = 0; d < this->n_dims_; ++d) {
        const T x = X(d, p);
        if (x <= low_[d] || x >= high_[d]) {
          inside = false;
          break;
        }
      }
      Y(p) = inside;
    }
  }

  /// @brief Implementation of IsOnBoundary
  template <typename Input, typename Output>
  void IsOnBoundaryImpl(const Input& X, Output& Y) const {
    const int n_pts = X.GetExtent(1);
    for (int p = 0; p < n_pts; ++p) {
      bool on_boundary = false;
      for (int d = 0; d < this->n_dims_; ++d) {
        const T x = X(d, p);
        if (x == low_[d] || x == high_[d]) {
          on_boundary = true;
          break;
        }
      }
      Y(p) = on_boundary;
    }
  }
};

}  // namespace mdecpp

#endif  // MDECPP_ORTHOTOPE_H_
