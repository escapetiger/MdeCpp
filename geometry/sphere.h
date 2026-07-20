// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: geometry/sphere.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_SPHERE_H_
#define MDECPP_SPHERE_H_

#include <cmath>
#include <utility>

#include "generic/array/marray.h"
#include "generic/core/numeric.h"
#include "geometry/gobject.h"

namespace mdecpp {

template <FloatingPoint T>
class Sphere : public GShape<T, Sphere<T>> {
 public:
  using Self = Sphere<T>;
  using Base = GShape<T, Self>;
  friend class GShape<T, Self>;

  Sphere() : Base(), radius_(T(0)) {}

  Sphere(const DVector<T>& center, T radius)
      : Base(center.GetExtent(0)), center_(center), radius_(radius) {
    MDECPP_VERIFY(center.GetSize() > 0, "Sphere dimension must be positive");
    MDECPP_VERIFY(radius >= T(0), "Sphere radius must be non-negative");
  }

  int GetNSphDims() const { return this->n_dims_ - 1; }

  DVector<T>& GetCenter() { return center_; }
  const DVector<T>& GetCenter() const { return center_; }

  T GetRadius() const { return radius_; }

  void SetCenter(const DVector<T>& center) {
    MDECPP_VERIFY(center.GetSize() == this->n_dims_,
                  "Center dimension mismatch");
    center_ = center;
  }

  void SetRadius(T radius) {
    MDECPP_VERIFY(radius >= T(0), "Sphere radius must be non-negative");
    radius_ = radius;
  }

  std::pair<DVector<T>, DVector<T>> GetBBox() const {
    DVector<T> low(this->n_dims_);
    DVector<T> high(this->n_dims_);
    low = center_;
    high = center_;
    low -= radius_;
    high += radius_;
    return {low, high};
  }

  T MagnitudeImpl() const {
    const int nsd = GetNSphDims();
    if (nsd == 0) {
      return (std::abs(radius_) > GObject<T>::Tolerance())
                 ? T(2)
                 : T(0);
    }
    const T pi = Pi();
    return T(2) * std::pow(pi, T(nsd + 1) / T(2)) *
           std::pow(radius_, nsd) / std::tgamma(T(nsd + 1) / T(2));
  }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void CartesianToSpherical(const Input& C, Output& S) const;

  template <DenseTensorLike Input, DenseTensorLike Output>
  void SphericalToCartesian(const Input& S, Output& C) const;

  static Sphere<T> Unit(int n_dims) {
    MDECPP_VERIFY(n_dims >= 1, "Dimension must be a positive integer");
    DVector<T> center(n_dims);
    center.SetZeros();
    return Sphere<T>(center, T(1));
  }

 protected:
  DVector<T> center_;
  T radius_;

  static T Pi() { return std::acos(T(-1)); }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void IsInsideImpl(const Input& X, Output& Y) const {
    const int np = X.GetExtent(1);
    const auto& y_map = Y.GetMap();
    using OutT = typename Output::ValueType;
    OutT* y_data = Y.HostWrite();
    for (int p = 0; p < np; ++p) y_data[y_map(p)] = OutT(0);
  }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void IsOnBoundaryImpl(const Input& X, Output& Y) const {
    const int np = X.GetExtent(1);
    const auto& x_map = X.GetMap();
    const auto& y_map = Y.GetMap();
    const T* x_data = X.HostRead();
    const T* center_data = center_.HostRead();
    using OutT = typename Output::ValueType;
    OutT* y_data = Y.HostWrite();
    const T radius_sq = Square(radius_);
    const T tol = GObject<T>::Tolerance();
    for (int p = 0; p < np; ++p) {
      T dist_sq = T(0);
      for (int d = 0; d < this->n_dims_; ++d) {
        const T diff = x_data[x_map(d, p)] - center_data[d];
        dist_sq += diff * diff;
      }
      y_data[y_map(p)] =
          (std::abs(dist_sq - radius_sq) <= tol) ? OutT(1) : OutT(0);
    }
  }
};

template <FloatingPoint T>
template <DenseTensorLike Input, DenseTensorLike Output>
void Sphere<T>::CartesianToSpherical(const Input& C, Output& S) const {
  const int nd = this->n_dims_;
  const int np = C.GetExtent(1);
  MDECPP_VERIFY(C.GetRank() == 2 && S.GetRank() == 2,
                "Coordinate arrays must have rank 2");
  MDECPP_VERIFY(C.GetExtent(0) == nd, "Coordinate dimension mismatch");

  const auto& c_map = C.GetMap();
  const auto& s_map = S.GetMap();
  const T* c_data = C.HostRead();
  const T* center_data = center_.HostRead();
  T* s_data = S.HostWrite();

  if (nd == 1) {
    MDECPP_VERIFY(S.GetExtent(0) == 1 && S.GetExtent(1) == np,
                  "Coordinate dimension mismatch");
    for (int p = 0; p < np; ++p) s_data[s_map(0, p)] = c_data[c_map(0, p)];
    return;
  }

  MDECPP_VERIFY(S.GetExtent(0) == nd - 1 && S.GetExtent(1) == np,
                "Spherical coordinate dimension mismatch");
  const T radius_sq = Square(radius_);
  const T tol = GObject<T>::Tolerance();

  for (int p = 0; p < np; ++p) {
    DVector<T> local(nd);
    T* local_data = local.HostWrite();
    T dist_sq = T(0);
    for (int d = 0; d < nd; ++d) {
      local_data[d] = c_data[c_map(d, p)] - center_data[d];
      dist_sq += local_data[d] * local_data[d];
    }
    MDECPP_VERIFY(std::abs(dist_sq - radius_sq) <= tol,
                  "Input points must be on the sphere surface");

    for (int d = 0; d < nd - 1; ++d) s_data[s_map(d, p)] = T(0);
    const T r = std::sqrt(dist_sq);
    if (r == T(0)) continue;

    for (int a = 0; a < nd - 2; ++a) {
      T tail = T(0);
      for (int k = a; k < nd; ++k) tail += local_data[k] * local_data[k];
      tail = std::sqrt(tail);
      if (tail > T(0)) s_data[s_map(a, p)] = std::acos(local_data[a] / tail);
    }

    T angle = std::atan2(local_data[nd - 1], local_data[nd - 2]);
    if (angle < T(0)) angle += T(2) * Pi();
    s_data[s_map(nd - 2, p)] = angle;
  }
}

template <FloatingPoint T>
template <DenseTensorLike Input, DenseTensorLike Output>
void Sphere<T>::SphericalToCartesian(const Input& S, Output& C) const {
  const int nd = this->n_dims_;
  const int np = S.GetExtent(1);
  MDECPP_VERIFY(S.GetRank() == 2 && C.GetRank() == 2,
                "Coordinate arrays must have rank 2");
  MDECPP_VERIFY(C.GetExtent(0) == nd && C.GetExtent(1) == np,
                "Coordinate dimension mismatch");

  const auto& s_map = S.GetMap();
  const auto& c_map = C.GetMap();
  const T* s_data = S.HostRead();
  const T* center_data = center_.HostRead();
  T* c_data = C.HostWrite();

  if (nd == 1) {
    MDECPP_VERIFY(S.GetExtent(0) == 1, "Coordinate dimension mismatch");
    for (int p = 0; p < np; ++p) c_data[c_map(0, p)] = s_data[s_map(0, p)];
    return;
  }

  MDECPP_VERIFY(S.GetExtent(0) == nd - 1,
                "Spherical coordinate dimension mismatch");
  for (int p = 0; p < np; ++p) {
    for (int a = 0; a < nd - 2; ++a) {
      const T angle = s_data[s_map(a, p)];
      MDECPP_VERIFY(angle >= T(0) && angle <= Pi(),
                    "First n-2 angles must be in the range [0, pi]");
    }
    const T azimuth = s_data[s_map(nd - 2, p)];
    MDECPP_VERIFY(azimuth >= T(0) && azimuth <= T(2) * Pi(),
                  "Last angle must be in the range [0, 2*pi]");

    for (int d = 0; d < nd - 1; ++d) {
      T factor = T(1);
      for (int a = 0; a < d; ++a) factor *= std::sin(s_data[s_map(a, p)]);
      c_data[c_map(d, p)] =
          radius_ * factor * std::cos(s_data[s_map(d, p)]);
    }

    T factor = T(1);
    for (int a = 0; a < nd - 1; ++a) factor *= std::sin(s_data[s_map(a, p)]);
    c_data[c_map(nd - 1, p)] = radius_ * factor;

    for (int d = 0; d < nd; ++d) c_data[c_map(d, p)] += center_data[d];
  }
}

}  // namespace mdecpp

#endif  // MDECPP_SPHERE_H_
