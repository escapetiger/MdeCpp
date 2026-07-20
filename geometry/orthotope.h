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

#include <cmath>
#include <limits>
#include <utility>

#include "generic/array/marray.h"
#include "generic/core/numeric.h"
#include "geometry/polytope.h"

namespace mdecpp {

/// @brief Orthotope geometry in n-dimensional space
///
/// An orthotope (hyperrectangle) is defined by its lower and upper bounds
/// in each dimension. This class provides methods to compute its magnitude
/// (volume) and to test point inclusion and boundary conditions.
//// @tparam T Numeric type (e.g., double, float)
template <FloatingPoint T>
class Orthotope : public PolytopeBase<T, Orthotope<T>> {
 public:
  using Self = Orthotope<T>;
  using Base = PolytopeBase<T, Self>;
  friend class GShape<T, Self>;

 private:
  struct OrthotopeData {
    DVector<T> low;
    DVector<T> high;
    DMatrix<T> vertices;
    geometry_detail::FaceTopology faces;
  };

  explicit Orthotope(const OrthotopeData& data)
      : Base(data.vertices, data.faces), low_(data.low), high_(data.high) {
    ValidateBounds(low_, high_);
  }

 public:
  /// @brief Default constructor for Orthotope
  Orthotope() : Base() {}

  /// @brief Constructor from MATLAB-style bounding box [a1, b1, a2, b2, ...].
  explicit Orthotope(const DVector<T>& bbox) : Orthotope(BuildFromBBox(bbox)) {}

  /// @brief Constructor for Orthotope
  /// @param n_dims Number of dimensions
  /// @param lower_bounds Lower bounds for each dimension (size n_dims)
  /// @param upper_bounds Upper bounds for each dimension (size n_dims)
  Orthotope(const DVector<T>& low, const DVector<T>& high)
      : Orthotope(BuildFromBounds(low, high)) {}

  /// @brief Destructor
  ~Orthotope() = default;

  /// @brief Calculate the magnitude (measure) of the orthotope
  /// @return Volume of the orthotope
  T MagnitudeImpl() const {
    T volume = T(1);
    const T* low_data = low_.HostRead();
    const T* high_data = high_.HostRead();
    for (int i = 0; i < this->n_dims_; ++i) {
      volume *= (high_data[i] - low_data[i]);
    }
    return volume;
  }

  /// @brief Set lower bounds
  /// @param low New lower bounds vector
  void SetLow(const DVector<T>& low) {
    const OrthotopeData data = BuildFromBounds(low, high_);
    low_ = data.low;
    high_ = data.high;
    this->ResetPolytopeData(data.vertices, data.faces);
  }

  /// @brief Set upper bounds
  /// @param high New upper bounds vector
  void SetHigh(const DVector<T>& high) {
    const OrthotopeData data = BuildFromBounds(low_, high);
    low_ = data.low;
    high_ = data.high;
    this->ResetPolytopeData(data.vertices, data.faces);
  }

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

  /// @brief Get bounding box in alternating format [a1, b1, a2, b2, ...].
  DVector<T> GetBBoxAlternating() const {
    DVector<T> bbox(2 * this->n_dims_);
    T* bbox_data = bbox.HostWrite();
    const T* low_data = low_.HostRead();
    const T* high_data = high_.HostRead();
    for (int d = 0; d < this->n_dims_; ++d) {
      bbox_data[2 * d] = low_data[d];
      bbox_data[2 * d + 1] = high_data[d];
    }
    return bbox;
  }

  /// @brief Get number of faces
  /// @return Number of faces (2 * n_dims)
  int GetNFaces() const { return 2 * this->n_dims_; }

  /// @brief Get outward face normals as columns.
  DMatrix<T> GetOutNormals() const {
    DMatrix<T> normals(this->n_dims_, GetNFaces());
    normals.SetZeros();
    T* n_data = normals.HostWrite();
    const auto& n_map = normals.GetMap();
    for (int d = 0; d < this->n_dims_; ++d) {
      n_data[n_map(d, 2 * d)] = T(-1);
      n_data[n_map(d, 2 * d + 1)] = T(1);
    }
    return normals;
  }

  DMatrix<T> GetOuterNormals() const { return GetOutNormals(); }

  /// @brief Create a unit box orthotope in n-dimensional space
  /// @param n_dims Number of dimensions
  /// @return Orthotope representing the unit box
  static Orthotope<T> Unit(int n_dims) {
    MDECPP_VERIFY(n_dims >= 1, "Dimension must be a positive integer");
    DVector<T> low(n_dims);
    DVector<T> high(n_dims);
    low = T(-0.5);
    high = T(0.5);
    return Orthotope<T>(low, high);
  }

 protected:
  DVector<T> low_;   ///< Lower bounds for each dimension
  DVector<T> high_;  ///< Upper bounds for each dimension

  static OrthotopeData BuildFromBBox(const DVector<T>& bbox) {
    MDECPP_VERIFY(bbox.GetSize() >= 2,
                  "Bounding box must contain at least two entries");
    MDECPP_VERIFY(bbox.GetSize() % 2 == 0,
                  "Bounding box must have an even number of entries");
    const int nd = bbox.GetSize() / 2;
    DVector<T> low(nd);
    DVector<T> high(nd);
    T* low_data = low.HostWrite();
    T* high_data = high.HostWrite();
    const T* bbox_data = bbox.HostRead();
    for (int d = 0; d < nd; ++d) {
      low_data[d] = bbox_data[2 * d];
      high_data[d] = bbox_data[2 * d + 1];
    }
    return BuildFromBounds(low, high);
  }

  static OrthotopeData BuildFromBounds(const DVector<T>& low,
                                       const DVector<T>& high) {
    ValidateBounds(low, high);
    const int nd = low.GetSize();
    const int n_vertices = 1 << nd;
    DMatrix<T> vertices(nd, n_vertices);
    T* v_data = vertices.HostWrite();
    const auto& v_map = vertices.GetMap();
    const T* low_data = low.HostRead();
    const T* high_data = high.HostRead();
    for (int vertex = 0; vertex < n_vertices; ++vertex) {
      for (int d = 0; d < nd; ++d) {
        const bool upper = ((vertex >> (nd - 1 - d)) & 1) != 0;
        v_data[v_map(d, vertex)] = upper ? high_data[d] : low_data[d];
      }
    }

    geometry_detail::FaceTopology faces;
    faces.offsets.SetShape(DShape<1>(2 * nd + 1));
    faces.indices.SetShape(DShape<1>(nd * n_vertices));
    int* offsets = faces.offsets.HostWrite();
    int* indices = faces.indices.HostWrite();
    int cursor = 0;
    for (int d = 0; d < nd; ++d) {
      offsets[2 * d] = cursor;
      for (int vertex = 0; vertex < n_vertices; ++vertex) {
        const bool upper = ((vertex >> (nd - 1 - d)) & 1) != 0;
        if (!upper) indices[cursor++] = vertex;
      }
      offsets[2 * d + 1] = cursor;
      for (int vertex = 0; vertex < n_vertices; ++vertex) {
        const bool upper = ((vertex >> (nd - 1 - d)) & 1) != 0;
        if (upper) indices[cursor++] = vertex;
      }
    }
    offsets[2 * nd] = cursor;
    return OrthotopeData{low, high, vertices, faces};
  }

  static void ValidateBounds(const DVector<T>& low, const DVector<T>& high) {
    MDECPP_VERIFY(low.GetSize() > 0, "Orthotope dimension must be positive");
    MDECPP_VERIFY(low.GetSize() == high.GetSize(),
                  "Lower and upper bounds must have the same dimension");
    const T* low_data = low.HostRead();
    const T* high_data = high.HostRead();
    for (int i = 0; i < low.GetSize(); ++i) {
      MDECPP_VERIFY(high_data[i] >= low_data[i],
                    "Upper bound must be greater than or equal to lower bound");
    }
  }

  T BoundaryTolerance() const {
    return T(0);
  }

  /// @brief Implementation of IsInside
  template <DenseTensorLike Input, DenseTensorLike Output>
  void IsInsideImpl(const Input& X, Output& Y) const {
    const int n_pts = X.GetExtent(1);
    const auto& x_map = X.GetMap();
    const auto& y_map = Y.GetMap();
    const T* x_data = X.HostRead();
    const T* low_data = low_.HostRead();
    const T* high_data = high_.HostRead();
    using OutT = typename Output::ValueType;
    OutT* y_data = Y.HostWrite();
    for (int p = 0; p < n_pts; ++p) {
      bool inside = true;
      for (int d = 0; d < this->n_dims_; ++d) {
        const T x = x_data[x_map(d, p)];
        if (x <= low_data[d] || x >= high_data[d]) {
          inside = false;
          break;
        }
      }
      y_data[y_map(p)] = inside ? OutT(1) : OutT(0);
    }
  }

  /// @brief Implementation of IsOnBoundary
  template <DenseTensorLike Input, DenseTensorLike Output>
  void IsOnBoundaryImpl(const Input& X, Output& Y) const {
    const int n_pts = X.GetExtent(1);
    const auto& x_map = X.GetMap();
    const auto& y_map = Y.GetMap();
    const T* x_data = X.HostRead();
    const T* low_data = low_.HostRead();
    const T* high_data = high_.HostRead();
    using OutT = typename Output::ValueType;
    OutT* y_data = Y.HostWrite();
    for (int p = 0; p < n_pts; ++p) {
      bool in_closure = true;
      bool on_boundary = false;
      for (int d = 0; d < this->n_dims_; ++d) {
        const T x = x_data[x_map(d, p)];
        if (x < low_data[d] || x > high_data[d]) {
          in_closure = false;
          break;
        }
        if (x == low_data[d] || x == high_data[d]) {
          on_boundary = true;
        }
      }
      y_data[y_map(p)] = (in_closure && on_boundary) ? OutT(1) : OutT(0);
    }
  }
};

}  // namespace mdecpp

#endif  // MDECPP_ORTHOTOPE_H_
